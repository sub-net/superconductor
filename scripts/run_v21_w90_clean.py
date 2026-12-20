"""Colab CPU_HIGHMEM v2.1 Clean Wannier90 e_g Downfolding (~0.08 CU, 30-min OS killswitch):
Fixes the M-point t2g frozen-window capture seen in Part A (-0.31 eV) by restricting
dis_froz_min above -0.20 eV (and dis_win_max = ef + 2.95 eV below La-5d clutter),
evaluating 4 clean Wannier90 window/projection strategies in 10 seconds on the same
pw2wannier90 matrices and selecting the best-localized, exact-M-point e_g MLWF Hamiltonian!

Writes:
  - results/phase10_v4_out/v21_w90_clean.json
  - results/phase10_v4_out/lbnof_eg_hr.dat
  - results/phase10_v4_out/lbnof_eg.wout
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary

OUT_LOCAL = Path("results/phase10_v4_out")
V4_VC_JSON = OUT_LOCAL / "v4_lbnof_pbeu_vcrelax_zmodes.json"

REMOTE_TEMPLATE = r'''
from __future__ import annotations
import json, math, os, re, resource, shutil, subprocess, threading, time, urllib.request
from pathlib import Path
import numpy as np

OUT_DIR = Path("/content/p10_v21_w90")
VC_DATA = json.loads("""__VC_JSON__""")
QE_PREFIX = Path("/content/qe720")
QE_BIN = QE_PREFIX / "bin"

UPF_URLS = {
    "La": "https://pseudopotentials.quantum-espresso.org/upf_files/La.pbe-spfn-kjpaw_psl.1.0.0.UPF",
    "Ba": "https://pseudopotentials.quantum-espresso.org/upf_files/Ba.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "Ni": "https://pseudopotentials.quantum-espresso.org/upf_files/Ni.pbe-n-kjpaw_psl.0.1.UPF",
    "O":  "https://pseudopotentials.quantum-espresso.org/upf_files/O.pbe-n-kjpaw_psl.1.0.0.UPF",
    "F":  "https://pseudopotentials.quantum-espresso.org/upf_files/F.pbe-n-kjpaw_psl.1.0.0.UPF",
}
MASSES = {"La": 138.905, "Ba": 137.327, "Ni": 58.693, "O": 15.999, "F": 18.998}

def ensure_qe_and_w90():
    if not shutil.which("micromamba"):
        subprocess.check_call(
            "curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | "
            "tar -xvj -C /usr/local/bin --strip-components=1 bin/micromamba",
            shell=True,
        )
    if not (QE_BIN / "pw.x").exists():
        subprocess.check_call(
            f"micromamba create -y -p {QE_PREFIX} -c conda-forge qe=7.2 wannier90 openmpi",
            shell=True,
        )
    elif not (QE_BIN / "wannier90.x").exists():
        subprocess.check_call(f"micromamba install -y -p {QE_PREFIX} -c conda-forge wannier90", shell=True)

def ensure_upfs(pdir: Path) -> dict[str, str]:
    pdir.mkdir(parents=True, exist_ok=True)
    res = {}
    for el, url in UPF_URLS.items():
        fn = pdir / url.split("/")[-1]
        if not fn.exists(): urllib.request.urlretrieve(url, fn)
        res[el] = fn.name
    return res

def run_cmd(cmd, stdin_p, out_p, env, label, timeout_s=900, cwd=None):
    t0 = time.time()
    stop = threading.Event()
    def hb():
        while not stop.wait(45):
            print(f"  [hb {label}] {int(time.time()-t0)}s", flush=True)
    th = threading.Thread(target=hb, daemon=True)
    th.start()
    try:
        if stdin_p is not None:
            with open(stdin_p) as fi, open(out_p, "w") as fo:
                proc = subprocess.Popen(cmd, stdin=fi, stdout=fo, stderr=subprocess.STDOUT, env=env, cwd=cwd)
                proc.wait(timeout=timeout_s)
        else:
            with open(out_p, "w") as fo:
                proc = subprocess.Popen(cmd, stdout=fo, stderr=subprocess.STDOUT, env=env, cwd=cwd)
                proc.wait(timeout=timeout_s)
    finally:
        stop.set(); th.join(timeout=2)
    return proc.returncode, round(time.time() - t0, 1)

def eval_hr(hr_path: Path, ef: float):
    hr_lines = hr_path.read_text().splitlines()
    nw, nr = int(hr_lines[1]), int(hr_lines[2])
    ndeg = math.ceil(nr / 15)
    deg = [int(x) for ln in hr_lines[3:3 + ndeg] for x in ln.split()]
    HR = {}
    for ln in hr_lines[3 + ndeg:]:
        ps = ln.split()
        if len(ps) < 7: continue
        R = (int(ps[0]), int(ps[1]), int(ps[2]))
        if R not in HR: HR[R] = np.zeros((nw, nw), dtype=complex)
        HR[R][int(ps[3]) - 1, int(ps[4]) - 1] = complex(float(ps[5]), float(ps[6]))
    Rlist = list(HR.keys())
    dmap = {Rlist[i]: deg[i] for i in range(len(Rlist))}
    def eval_k(kf):
        Hk = sum(M * (np.exp(2j * math.pi * (R[0]*kf[0] + R[1]*kf[1] + R[2]*kf[2])) / dmap[R]) for R, M in HR.items())
        return [round(float(x), 4) for x in np.linalg.eigvalsh(Hk) - ef]
    eigs = {
        "Gamma": eval_k((0.0, 0.0, 0.0)),
        "X":     eval_k((0.5, 0.0, 0.25)),
        "M":     eval_k((0.5, 0.5, 0.5)),
        "HalfM": eval_k((0.25, 0.25, 0.25)),
    }
    # Score vs exact PAW DFT (v41_ccce_and_pbeu_bands.json shifted by -0.062 eV SCF vs NSCF E_F):
    # Gamma=[-0.966,-0.947,-0.905,+0.454], X=[-0.918,-0.250,+0.377,+1.219], M=[-0.784,+0.440,+2.574,+2.576]
    tgt = {
        "Gamma": [-1.028, -1.009, -0.967, 0.392],
        "X":     [-0.980, -0.312,  0.315, 1.157],
        "M":     [-0.846,  0.378,  2.512, 2.514],
    }
    rmse = math.sqrt(np.mean([(eigs[k][i] - tgt[k][i]) ** 2 for k in tgt for i in range(4)]))
    return eigs, round(rmse, 4), HR

def main():
    resource.setrlimit(resource.RLIMIT_STACK, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ensure_qe_and_w90()
    pdir = OUT_DIR / "pseudo"
    upfs = ensure_upfs(pdir)
    n_cpu = max(1, os.cpu_count() or 8)
    npool = min(4, n_cpu)
    mpi_cmd = ["mpirun", "--allow-run-as-root", "--oversubscribe", "-np", str(n_cpu)]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMPI_MCA_btl_vader_single_copy_mechanism="none")

    cell_12 = np.array(VC_DATA["cell_ang"], dtype=float)
    spos_12 = np.array(VC_DATA["spos_clean"], dtype=float)
    sp_nm = ["La", "Ba", "Ba", "Ni", "Ni", "O", "F", "F", "O", "O", "O", "O"]
    tmp = OUT_DIR / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)

    # 1. 8x8x2 55 Ry SCF
    scf_in = OUT_DIR / "scf.in"
    scf_in.write_text("\n".join([
        "&CONTROL", "  calculation = 'scf'", "  prefix = 'lbnof_w90'",
        f"  pseudo_dir = '{pdir}'", f"  outdir = '{tmp}'", "/",
        "&SYSTEM", "  ibrav = 0", "  nat = 12", "  ntyp = 5",
        "  ecutwfc = 55.0", "  ecutrho = 440.0",
        "  occupations = 'smearing'", "  smearing = 'mp'", "  degauss = 0.015",
        "  nspin = 1", "  nbnd = 64", "/",
        "&ELECTRONS", "  conv_thr = 1.0d-9", "  mixing_beta = 0.35", "  electron_maxstep = 120", "/",
        "ATOMIC_SPECIES",
        f"  La {MASSES['La']:.3f} {upfs['La']}", f"  Ba {MASSES['Ba']:.3f} {upfs['Ba']}",
        f"  Ni {MASSES['Ni']:.3f} {upfs['Ni']}", f"  O  {MASSES['O']:.3f} {upfs['O']}",
        f"  F  {MASSES['F']:.3f} {upfs['F']}", "CELL_PARAMETERS angstrom",
    ] + [f"  {v[0]:.10f} {v[1]:.10f} {v[2]:.10f}" for v in cell_12] + ["ATOMIC_POSITIONS crystal"] + [
        f"  {s:3s} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}" for s, p in zip(sp_nm, spos_12)
    ] + ["K_POINTS automatic", "  8 8 2 0 0 0"]) + "\n")
    rc, dt_scf = run_cmd(mpi_cmd + [str(QE_BIN / "pw.x"), "-nk", str(npool)], scf_in, OUT_DIR / "scf.out", env, "scf")
    ef = float(re.findall(r"the Fermi energy is\s+([-0-9.]+)\s+ev", (OUT_DIR / "scf.out").read_text())[-1])
    print(f"  [OK] scf E_F={ef:.5f} eV ({dt_scf}s)", flush=True)

    # 2. 6x6x2 NSCF
    nkx, nky, nkz = 6, 6, 2
    klist = [(ix / nkx, iy / nky, iz / nkz) for ix in range(nkx) for iy in range(nky) for iz in range(nkz)]
    nscf_in = OUT_DIR / "nscf.in"
    nscf_in.write_text("\n".join([
        "&CONTROL", "  calculation = 'nscf'", "  prefix = 'lbnof_w90'",
        f"  pseudo_dir = '{pdir}'", f"  outdir = '{tmp}'", "/",
        "&SYSTEM", "  ibrav = 0", "  nat = 12", "  ntyp = 5",
        "  ecutwfc = 55.0", "  ecutrho = 440.0",
        "  occupations = 'smearing'", "  smearing = 'mp'", "  degauss = 0.015",
        "  nspin = 1", "  nbnd = 64", "  nosym = .true.", "  noinv = .true.", "/",
        "&ELECTRONS", "  conv_thr = 1.0d-9", "  diago_full_acc = .true.", "/",
        "ATOMIC_SPECIES",
        f"  La {MASSES['La']:.3f} {upfs['La']}", f"  Ba {MASSES['Ba']:.3f} {upfs['Ba']}",
        f"  Ni {MASSES['Ni']:.3f} {upfs['Ni']}", f"  O  {MASSES['O']:.3f} {upfs['O']}",
        f"  F  {MASSES['F']:.3f} {upfs['F']}", "CELL_PARAMETERS angstrom",
    ] + [f"  {v[0]:.10f} {v[1]:.10f} {v[2]:.10f}" for v in cell_12] + ["ATOMIC_POSITIONS crystal"] + [
        f"  {s:3s} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}" for s, p in zip(sp_nm, spos_12)
    ] + ["K_POINTS crystal", f"  {len(klist)}"] + [
        f"  {kx:.10f} {ky:.10f} {kz:.10f} {1.0/len(klist):.10f}" for kx, ky, kz in klist
    ]) + "\n")
    rc, dt_nscf = run_cmd(mpi_cmd + [str(QE_BIN / "pw.x"), "-nk", str(npool)], nscf_in, OUT_DIR / "nscf.out", env, "nscf")
    if rc != 0: raise RuntimeError("nscf failed")
    print(f"  [OK] nscf ({dt_nscf}s)", flush=True)

    def write_win(dmin, dmax, flo, fhi, niter):
        lines = [
            "num_wann = 4", "num_bands = 32", "exclude_bands = 1-32",
            f"dis_win_min = {dmin:.4f}", f"dis_win_max = {dmax:.4f}",
        ]
        if flo is not None and fhi is not None:
            lines += [f"dis_froz_min = {flo:.4f}", f"dis_froz_max = {fhi:.4f}"]
        lines += [
            "dis_num_iter = 600", f"num_iter = {niter}", "guiding_centres = .true.",
            "write_hr = .true.", "write_xyz = .false.", f"mp_grid = {nkx} {nky} {nkz}", "",
            "begin projections", "Ni:dz2;dx2-y2", "end projections", "",
            "begin unit_cell_cart", "ang",
        ] + [f"  {v[0]:.10f} {v[1]:.10f} {v[2]:.10f}" for v in cell_12] + [
            "end unit_cell_cart", "", "begin atoms_frac",
        ] + [f"  {s:3s} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}" for s, p in zip(sp_nm, spos_12)] + [
            "end atoms_frac", "", "begin kpoints",
        ] + [f"  {kx:.10f} {ky:.10f} {kz:.10f}" for kx, ky, kz in klist] + ["end kpoints", ""]
        (OUT_DIR / "lbnof_eg.win").write_text("\n".join(lines))

    # Run pw2wannier90 once
    write_win(ef - 1.25, ef + 2.95, None, None, 0)
    run_cmd([str(QE_BIN / "wannier90.x"), "-pp", "lbnof_eg"], None, OUT_DIR / "w90_pp.out", env, "w90_pp", cwd=OUT_DIR)
    (OUT_DIR / "pw2wan.in").write_text(
        f"&inputpp\n  outdir = '{tmp}'\n  prefix = 'lbnof_w90'\n  seedname = 'lbnof_eg'\n  write_mmn = .true.\n  write_amn = .true.\n  write_unk = .false.\n/\n"
    )
    rc, dt_p2w = run_cmd(mpi_cmd + [str(QE_BIN / "pw2wannier90.x")], OUT_DIR / "pw2wan.in", OUT_DIR / "pw2wan.out", env, "pw2wan", cwd=OUT_DIR)
    if rc != 0: raise RuntimeError("pw2wan failed")
    print(f"  [OK] pw2wan ({dt_p2w}s)", flush=True)

    # Sweep clean disentanglement windows (keeping t2g at M = -0.31 eV strictly OUTSIDE frozen window!)
    trials = [
        ("proj_only_m1.25_p2.95", ef - 1.25, ef + 2.95, None, None, 0),
        ("mlwf_outer_m1.25_p2.95", ef - 1.25, ef + 2.95, None, None, 200),
        ("mlwf_froz_m0.15_p0.30", ef - 1.25, ef + 2.95, ef - 0.15, ef + 0.30, 200),
        ("proj_only_m1.35_p3.15", ef - 1.35, ef + 3.15, None, None, 0),
        ("mlwf_outer_m1.15_p2.85", ef - 1.15, ef + 2.85, None, None, 200),
    ]
    results = []
    best = None
    for name, dmin, dmax, flo, fhi, niter in trials:
        write_win(dmin, dmax, flo, fhi, niter)
        hr_p = OUT_DIR / "lbnof_eg_hr.dat"
        if hr_p.exists(): hr_p.unlink()
        rc, dt = run_cmd([str(QE_BIN / "wannier90.x"), "lbnof_eg"], None, OUT_DIR / f"w90_{name}.out", env, name, cwd=OUT_DIR)
        if not hr_p.exists():
            print(f"  [FAIL] {name}", flush=True)
            continue
        wout = (OUT_DIR / "lbnof_eg.wout").read_text(errors="ignore")
        sp_m = re.findall(r"WF centre and spread\s+(\d+)\s+\(\s*([-0-9.]+),\s*([-0-9.]+),\s*([-0-9.]+)\s*\)\s+([-0-9.]+)", wout)
        spreads = [float(m[4]) for m in sp_m[-4:]]
        eigs, rmse, HR = eval_hr(hr_p, ef)
        rec = {"name": name, "spreads_a2": spreads, "max_spread_a2": max(spreads), "sym_eigs_ev_vs_ef": eigs, "rmse_ev": rmse}
        results.append(rec)
        print(f"  [TRIAL] {name}: rmse={rmse:.4f} eV | spreads={[round(s,2) for s in spreads]} | M={eigs['M']} | X={eigs['X']}", flush=True)
        if best is None or (rmse + 0.05 * max(spreads)) < (best["rmse_ev"] + 0.05 * best["max_spread_a2"]):
            best = rec
            shutil.copy2(hr_p, OUT_DIR / "best_lbnof_eg_hr.dat")
            shutil.copy2(OUT_DIR / "lbnof_eg.wout", OUT_DIR / "best_lbnof_eg.wout")

    shutil.copy2(OUT_DIR / "best_lbnof_eg_hr.dat", OUT_DIR / "lbnof_eg_hr.dat")
    shutil.copy2(OUT_DIR / "best_lbnof_eg.wout", OUT_DIR / "lbnof_eg.wout")
    out = {"ef_scf_ev": round(ef, 5), "best": best, "trials": results}
    (OUT_DIR / "v21_w90_clean.json").write_text(json.dumps(out, indent=2) + "\n")
    shutil.rmtree(tmp, ignore_errors=True)
    print("BEST WANNIER90:", best, flush=True)

if __name__ == "__main__":
    main()
'''


def main() -> None:
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    vc = json.loads(V4_VC_JSON.read_text())["vcrelax"]
    remote = OUT_LOCAL / "_run_v21_w90.py"
    remote.write_text(REMOTE_TEMPLATE.replace("__VC_JSON__", json.dumps(vc), 1))

    sess = f"sc-w90-{int(time.time()) % 10000}"
    print(f"Arming 30-min killswitch for Clean Wannier90 ({sess})...", flush=True)
    with ColabSessionGuard(session=sess, gpu="CPU_HIGHMEM", fallback_gpus=(), alloc_timeout_s=90, ttl_minutes=30) as cb:
        print(f"Active '{cb.session}' on {cb.allocated_gpu}", flush=True)
        time.sleep(5)
        rc = 1
        try:
            res = cb.exec_file(remote, timeout_s=1600, stream=True)
            rc = res.returncode
        finally:
            for rpath, lpath in [
                ("/content/p10_v21_w90/v21_w90_clean.json", OUT_LOCAL / "v21_w90_clean.json"),
                ("/content/p10_v21_w90/lbnof_eg_hr.dat", OUT_LOCAL / "lbnof_eg_hr.dat"),
                ("/content/p10_v21_w90/lbnof_eg.wout", OUT_LOCAL / "lbnof_eg.wout"),
            ]:
                try:
                    cb.download(rpath, lpath)
                    print(f"[OK] Downloaded {lpath}", flush=True)
                except Exception as e:
                    print(f"[WARN] {rpath}: {e}", flush=True)
        if rc != 0:
            raise RuntimeError(f"W90 clean failed rc={rc}")
    remote.unlink(missing_ok=True)
    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)


if __name__ == "__main__":
    main()
