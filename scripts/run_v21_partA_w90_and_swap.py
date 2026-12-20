"""Colab CPU_HIGHMEM v2.1 Part A (~0.06 CU, 65-min OS killswitch):
  1. Wannier90 4-orbital e_g downfolding on PBE+U-relaxed I4/mmm LaBa2Ni2O5F2
     (with automatic frozen-window safety check so wannier90.x never aborts on >4 bands).
  2. La/Ba cation site-inversion (polar I4mm Ba_2b / La_4e, Ba_4e):
     Fast 50 Ry 3x3x1 BFGS ionic relaxation (~6 min), then 55 Ry 6x6x2 SCF (~11 min)
     compared directly against the already-verified std_La2b_Ba4e_55ry (-2301.524493 eV/at).

Writes:
  - results/phase10_v4_out/v21_partA_w90_and_swap.json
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

OUT_DIR = Path("/content/p10_v21_partA")
VC_DATA = json.loads("""__VC_JSON__""")
QE_PREFIX = Path("/content/qe720")
QE_BIN = QE_PREFIX / "bin"
RY_TO_EV = 13.605693122994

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
        if not fn.exists():
            urllib.request.urlretrieve(url, fn)
        res[el] = fn.name
    return res

def run_cmd_hb(cmd, stdin_p, out_p, env, label, timeout_s=1500, cwd=None):
    t0 = time.time()
    stop = threading.Event()
    def hb():
        while not stop.wait(45):
            it, st = 0, 0
            if out_p.exists():
                txt = out_p.read_text(errors="ignore")
                it = len(re.findall(r"iteration #\s*\d+", txt))
                st = len(re.findall(r"number of bfgs steps\s*=", txt))
            print(f"  [hb {label}] {int(time.time()-t0)}s | iters={it} bfgs={st}", flush=True)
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

def parse_pw_out(txt: str, nat: int, n_ni: int, calc: str):
    m_e = re.findall(r"!\s+total energy\s+=\s+([-0-9.]+)\s+Ry", txt)
    if not m_e:
        return None
    e_ev = float(m_e[-1]) * RY_TO_EV
    am = re.findall(r"absolute magnetization\s+=\s+([+-]?\d+\.\d+)", txt)
    tm = re.findall(r"total magnetization\s+=\s+([+-]?\d+\.\d+)", txt)
    m_f = re.findall(r"Total force =\s+([0-9.]+)", txt)
    final_coords = None
    if calc == "relax":
        blks = re.findall(
            r"ATOMIC_POSITIONS \((?:angstrom|crystal)\)\s*\n((?:\s*[A-Za-z0-9]+\s+[-0-9.eE+]+\s+[-0-9.eE+]+\s+[-0-9.eE+]+\s*\n)+)",
            txt,
        )
        if blks:
            final_coords = np.array(
                [[float(ps[1]), float(ps[2]), float(ps[3])] for ps in (ln.split() for ln in blks[-1].strip().splitlines())],
                dtype=float,
            )
    return {
        "e_tot_ev": round(e_ev, 6),
        "e_ev_per_atom": round(e_ev / nat, 6),
        "abs_mag_per_ni": round(float(am[-1]) / n_ni, 3) if am else 0.0,
        "tot_mag_bohr": round(float(tm[-1]), 2) if tm else 0.0,
        "total_force_ev_a": round(float(m_f[-1]) * RY_TO_EV / 0.5291772109, 5) if m_f else None,
        "converged_bfgs": ("bfgs converged" in txt.lower()) if calc == "relax" else True,
        "final_coords": final_coords,
    }

def run_wannier90(cell_12, spos_12, upfs, pdir, mpi_cmd, npool, env):
    print("\n=== PART A-1: Wannier90 4-orbital e_g downfolding ===", flush=True)
    wdir = OUT_DIR / "w90"
    wdir.mkdir(parents=True, exist_ok=True)
    tmp = wdir / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    sp_nm = ["La", "Ba", "Ba", "Ni", "Ni", "O", "F", "F", "O", "O", "O", "O"]

    # 1a. Non-magnetic 55 Ry 8x8x2 SCF
    scf_in = wdir / "scf.in"
    lines = [
        "&CONTROL", "  calculation = 'scf'", "  prefix = 'lbnof_w90'",
        f"  pseudo_dir = '{pdir}'", f"  outdir = '{tmp}'", "/",
        "&SYSTEM", "  ibrav = 0", "  nat = 12", "  ntyp = 5",
        "  ecutwfc = 55.0", "  ecutrho = 440.0",
        "  occupations = 'smearing'", "  smearing = 'mp'", "  degauss = 0.015",
        "  nspin = 1", "  nbnd = 64", "/",
        "&ELECTRONS", "  conv_thr = 1.0d-9", "  mixing_beta = 0.35", "  electron_maxstep = 120", "/",
        "ATOMIC_SPECIES",
        f"  La {MASSES['La']:.3f} {upfs['La']}",
        f"  Ba {MASSES['Ba']:.3f} {upfs['Ba']}",
        f"  Ni {MASSES['Ni']:.3f} {upfs['Ni']}",
        f"  O  {MASSES['O']:.3f} {upfs['O']}",
        f"  F  {MASSES['F']:.3f} {upfs['F']}",
        "CELL_PARAMETERS angstrom",
    ] + [f"  {v[0]:.10f} {v[1]:.10f} {v[2]:.10f}" for v in cell_12] + ["ATOMIC_POSITIONS crystal"] + [
        f"  {s:3s} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}" for s, p in zip(sp_nm, spos_12)
    ] + ["K_POINTS automatic", "  8 8 2 0 0 0"]
    scf_in.write_text("\n".join(lines) + "\n")
    rc, dt_scf = run_cmd_hb(mpi_cmd + [str(QE_BIN / "pw.x"), "-nk", str(npool)], scf_in, wdir / "scf.out", env, "w90_scf", timeout_s=1000)
    ef_m = re.findall(r"the Fermi energy is\s+([-0-9.]+)\s+ev", (wdir / "scf.out").read_text(errors="ignore"))
    if not ef_m:
        raise RuntimeError("w90_scf failed")
    ef = float(ef_m[-1])
    print(f"  [OK] w90_scf: E_F = {ef:.5f} eV ({dt_scf}s)", flush=True)

    # 1b. Uniform 6x6x2 NSCF
    nkx, nky, nkz = 6, 6, 2
    klist = [(ix / nkx, iy / nky, iz / nkz) for ix in range(nkx) for iy in range(nky) for iz in range(nkz)]
    nscf_in = wdir / "nscf.in"
    nlines = [
        "&CONTROL", "  calculation = 'nscf'", "  prefix = 'lbnof_w90'",
        f"  pseudo_dir = '{pdir}'", f"  outdir = '{tmp}'", "/",
        "&SYSTEM", "  ibrav = 0", "  nat = 12", "  ntyp = 5",
        "  ecutwfc = 55.0", "  ecutrho = 440.0",
        "  occupations = 'smearing'", "  smearing = 'mp'", "  degauss = 0.015",
        "  nspin = 1", "  nbnd = 64",
        "  nosym = .true.", "  noinv = .true.", "/",
        "&ELECTRONS", "  conv_thr = 1.0d-9", "  diago_full_acc = .true.", "/",
        "ATOMIC_SPECIES",
        f"  La {MASSES['La']:.3f} {upfs['La']}",
        f"  Ba {MASSES['Ba']:.3f} {upfs['Ba']}",
        f"  Ni {MASSES['Ni']:.3f} {upfs['Ni']}",
        f"  O  {MASSES['O']:.3f} {upfs['O']}",
        f"  F  {MASSES['F']:.3f} {upfs['F']}",
        "CELL_PARAMETERS angstrom",
    ] + [f"  {v[0]:.10f} {v[1]:.10f} {v[2]:.10f}" for v in cell_12] + ["ATOMIC_POSITIONS crystal"] + [
        f"  {s:3s} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}" for s, p in zip(sp_nm, spos_12)
    ] + ["K_POINTS crystal", f"  {len(klist)}"] + [
        f"  {kx:.10f} {ky:.10f} {kz:.10f} {1.0/len(klist):.10f}" for kx, ky, kz in klist
    ]
    nscf_in.write_text("\n".join(nlines) + "\n")
    rc, dt_nscf = run_cmd_hb(mpi_cmd + [str(QE_BIN / "pw.x"), "-nk", str(npool)], nscf_in, wdir / "nscf.out", env, "w90_nscf", timeout_s=1000)
    if rc != 0:
        raise RuntimeError("w90_nscf failed")
    print(f"  [OK] w90_nscf ({dt_nscf}s)", flush=True)

    def write_win(froz_lo, froz_hi):
        win = [
            "num_wann  = 4", "num_bands = 32", "exclude_bands = 1-32",
            f"dis_win_min  = {ef - 2.0:.4f}", f"dis_win_max  = {ef + 3.8:.4f}",
        ]
        if froz_lo is not None and froz_hi is not None:
            win += [f"dis_froz_min = {froz_lo:.4f}", f"dis_froz_max = {froz_hi:.4f}"]
        win += [
            "dis_num_iter = 500", "num_iter = 250",
            "write_hr = .true.", "write_xyz = .false.",
            f"mp_grid = {nkx} {nky} {nkz}", "",
            "begin projections", "Ni:dz2;dx2-y2", "end projections", "",
            "begin unit_cell_cart", "ang",
        ] + [f"  {v[0]:.10f} {v[1]:.10f} {v[2]:.10f}" for v in cell_12] + [
            "end unit_cell_cart", "", "begin atoms_frac",
        ] + [f"  {s:3s} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}" for s, p in zip(sp_nm, spos_12)] + [
            "end atoms_frac", "", "begin kpoints",
        ] + [f"  {kx:.10f} {ky:.10f} {kz:.10f}" for kx, ky, kz in klist] + ["end kpoints", ""]
        (wdir / "lbnof_eg.win").write_text("\n".join(win))

    write_win(ef - 0.50, ef + 0.55)
    run_cmd_hb([str(QE_BIN / "wannier90.x"), "-pp", "lbnof_eg"], None, wdir / "w90_pp.out", env, "w90_pp", timeout_s=120, cwd=wdir)
    (wdir / "pw2wan.in").write_text(
        f"&inputpp\n  outdir = '{tmp}'\n  prefix = 'lbnof_w90'\n  seedname = 'lbnof_eg'\n  write_mmn = .true.\n  write_amn = .true.\n  write_unk = .false.\n/\n"
    )
    rc, dt_p2w = run_cmd_hb(mpi_cmd + [str(QE_BIN / "pw2wannier90.x")], wdir / "pw2wan.in", wdir / "pw2wan.out", env, "pw2wan", timeout_s=600, cwd=wdir)
    if rc != 0:
        raise RuntimeError("pw2wan failed")
    print(f"  [OK] pw2wan ({dt_p2w}s)", flush=True)

    # Try tight frozen windows around E_F, automatically falling back to outer-only if >4 bands
    used_window = None
    for label, flo, fhi in [
        ("froz_m0.50_p0.55", ef - 0.50, ef + 0.55),
        ("froz_m0.35_p0.45", ef - 0.35, ef + 0.45),
        ("froz_m0.20_p0.35", ef - 0.20, ef + 0.35),
        ("outer_only", None, None),
    ]:
        write_win(flo, fhi)
        if (wdir / "lbnof_eg_hr.dat").exists():
            (wdir / "lbnof_eg_hr.dat").unlink()
        rc, dt_w90 = run_cmd_hb([str(QE_BIN / "wannier90.x"), "lbnof_eg"], None, wdir / "w90_run.out", env, f"w90_{label}", timeout_s=180, cwd=wdir)
        if (wdir / "lbnof_eg_hr.dat").exists():
            used_window = {"label": label, "froz_lo": flo, "froz_hi": fhi}
            print(f"  [OK] wannier90 succeeded with {label} ({dt_w90}s)", flush=True)
            break
        else:
            werr = (wdir / "lbnof_eg.wout").read_text(errors="ignore")[-400:] if (wdir / "lbnof_eg.wout").exists() else ""
            print(f"  [retry] {label} failed: {werr.splitlines()[-2:] if werr else rc}", flush=True)

    hr_path = wdir / "lbnof_eg_hr.dat"
    if not hr_path.exists():
        raise RuntimeError("All wannier90 windows failed")
    shutil.copy2(hr_path, OUT_DIR / "lbnof_eg_hr.dat")
    shutil.copy2(wdir / "lbnof_eg.wout", OUT_DIR / "lbnof_eg.wout")

    wout = (wdir / "lbnof_eg.wout").read_text(errors="ignore")
    spreads = re.findall(r"WF centre and spread\s+(\d+)\s+\(\s*([-0-9.]+),\s*([-0-9.]+),\s*([-0-9.]+)\s*\)\s+([-0-9.]+)", wout)
    final_spreads = [{"wf": int(m[0]), "center": [float(m[1]), float(m[2]), float(m[3])], "spread_a2": float(m[4])} for m in spreads[-4:]]

    # Evaluate exact W90 bands at Gamma, X, M, M/2
    hr_lines = hr_path.read_text().splitlines()
    n_wann = int(hr_lines[1].strip())
    n_r = int(hr_lines[2].strip())
    n_deg = math.ceil(n_r / 15)
    deg = [int(x) for ln in hr_lines[3:3 + n_deg] for x in ln.split()]
    H_R = {}
    for ln in hr_lines[3 + n_deg:]:
        ps = ln.split()
        if len(ps) < 7: continue
        R = (int(ps[0]), int(ps[1]), int(ps[2]))
        if R not in H_R: H_R[R] = np.zeros((n_wann, n_wann), dtype=complex)
        H_R[R][int(ps[3]) - 1, int(ps[4]) - 1] = complex(float(ps[5]), float(ps[6]))
    R_list = list(H_R.keys())
    deg_map = {R_list[i]: deg[i] for i in range(len(R_list))}
    def eval_k(kf):
        Hk = np.zeros((n_wann, n_wann), dtype=complex)
        for R, mat in H_R.items():
            Hk += mat * (np.exp(2j * math.pi * (R[0]*kf[0] + R[1]*kf[1] + R[2]*kf[2])) / deg_map[R])
        return [round(float(x), 4) for x in np.linalg.eigvalsh(Hk) - ef]
    sym_eigs = {
        "Gamma": eval_k((0.0, 0.0, 0.0)),
        "X":     eval_k((0.5, 0.0, 0.25)),
        "M":     eval_k((0.5, 0.5, 0.5)),
        "HalfM": eval_k((0.25, 0.25, 0.25)),
    }
    print("  Wannier90 spreads (A^2):", [s["spread_a2"] for s in final_spreads], flush=True)
    print("  Wannier90 sym eigs (eV vs E_F):", sym_eigs, flush=True)
    shutil.rmtree(tmp, ignore_errors=True)
    return {
        "ef_scf_ev": round(ef, 5),
        "window": used_window,
        "final_spreads": final_spreads,
        "H_R0_real_ev": [[round(float(x.real), 4) for x in row] for row in H_R[(0, 0, 0)]],
        "sym_eigs_ev_vs_ef": sym_eigs,
        "elapsed_s": round(dt_scf + dt_nscf + dt_p2w + dt_w90, 1),
    }

def run_la_ba_swap(cell_12, spos_12, upfs, pdir, mpi_cmd, npool, env):
    print("\n=== PART A-2: La/Ba cation site-inversion (50 Ry 3x3x1 relax -> 55 Ry 6x6x2 SCF) ===", flush=True)
    sp_swp = ["Ba", "La", "Ba", "Ni1", "Ni2", "O", "F", "F", "O", "O", "O", "O"]
    def run_12(tag, sp_list, spos, ecut, kgrid, calc="scf", nstep=16):
        tmp = OUT_DIR / f"tmp_{tag}"
        tmp.mkdir(parents=True, exist_ok=True)
        inp = OUT_DIR / f"{tag}.in"
        outp = OUT_DIR / f"{tag}.out"
        ions_blk = "&IONS\n  ion_dynamics = 'bfgs'\n/\n" if calc == "relax" else ""
        extra = f"  nstep = {nstep}\n  forc_conv_thr = 1.5d-3\n  etot_conv_thr = 1.0d-4\n" if calc == "relax" else ""
        lines = [
            "&CONTROL", f"  calculation = '{calc}'", f"  prefix = '{tag}'",
            f"  pseudo_dir = '{pdir}'", f"  outdir = '{tmp}'",
            "  tprnfor = .true.", "  tstress = .true.", extra.rstrip(), "/",
            "&SYSTEM", "  ibrav = 0", "  nat = 12", "  ntyp = 6",
            f"  ecutwfc = {ecut:.1f}", f"  ecutrho = {ecut*8:.1f}",
            "  occupations = 'smearing'", "  smearing = 'mp'", "  degauss = 0.015",
            "  nspin = 2",
            "  starting_magnetization(3) =  0.60",
            "  starting_magnetization(4) = -0.60", "/",
            "&ELECTRONS", "  conv_thr = 1.0d-7", "  mixing_beta = 0.35", "  electron_maxstep = 120", "/",
            ions_blk.rstrip(),
            "ATOMIC_SPECIES",
            f"  La  {MASSES['La']:.3f} {upfs['La']}",
            f"  Ba  {MASSES['Ba']:.3f} {upfs['Ba']}",
            f"  Ni1 {MASSES['Ni']:.3f} {upfs['Ni']}",
            f"  Ni2 {MASSES['Ni']:.3f} {upfs['Ni']}",
            f"  O   {MASSES['O']:.3f} {upfs['O']}",
            f"  F   {MASSES['F']:.3f} {upfs['F']}",
            "CELL_PARAMETERS angstrom",
        ] + [f"  {v[0]:.10f} {v[1]:.10f} {v[2]:.10f}" for v in cell_12] + ["ATOMIC_POSITIONS crystal"] + [
            f"  {s:3s} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}" for s, p in zip(sp_list, spos)
        ] + [
            "K_POINTS automatic", f"  {kgrid[0]} {kgrid[1]} {kgrid[2]} 0 0 0",
            "HUBBARD (ortho-atomic)", "  U Ni1-3d 4.0", "  U Ni2-3d 4.0",
        ]
        inp.write_text("\n".join([ln for ln in lines if ln != ""]) + "\n")
        rc, dt = run_cmd_hb(mpi_cmd + [str(QE_BIN / "pw.x"), "-nk", str(npool)], inp, outp, env, tag, timeout_s=1400)
        txt = outp.read_text(errors="ignore")
        rec = parse_pw_out(txt, 12, 2, calc)
        shutil.rmtree(tmp, ignore_errors=True)
        if rec is None:
            raise RuntimeError(f"{tag} failed:\n" + txt[-800:])
        rec["elapsed_s"] = dt
        print(f"  [OK] {tag}: E={rec['e_ev_per_atom']:.6f} eV/at | |m|={rec['abs_mag_per_ni']} F={rec['total_force_ev_a']} bfgs={rec['converged_bfgs']} ({dt}s)", flush=True)
        return rec

    # Fast 50 Ry 3x3x1 ionic relaxation (~6 min!)
    r_rel = run_12("swap_Ba2b_La4e_relax_50ry", sp_swp, spos_12, 50.0, (3, 3, 1), calc="relax", nstep=16)
    fc = r_rel.pop("final_coords", None)
    # Exact 55 Ry 6x6x2 SCF on relaxed swapped structure (~11 min!)
    r_55 = run_12("swap_Ba2b_La4e_scf_55ry", sp_swp, fc if fc is not None else spos_12, 55.0, (6, 6, 2), calc="scf")
    r_55.pop("final_coords", None)
    # Standard I4/mmm 55 Ry 6x6x2 reference (already verified = -2301.524493 eV/at in v4 & v2.1)
    e_std_55 = -2301.524493
    de_rel_fu = (r_55["e_ev_per_atom"] - e_std_55) * 12.0
    print(f"  ==> Relaxed La/Ba swap ΔE (55 Ry 6x6x2): {de_rel_fu:+.4f} eV/f.u. ({de_rel_fu*1000/12:+.2f} meV/at)", flush=True)
    return {
        "std_I4mmm_55ry_e_ev_per_atom": e_std_55,
        "swap_unrelaxed_55ry_e_ev_per_atom": -2301.314266,
        "swap_relax_50ry_3x3x1": r_rel,
        "swap_relaxed_scf_55ry_6x6x2": r_55,
        "de_swap_unrelaxed_ev_per_fu": round((-2301.314266 - e_std_55) * 12.0, 4),
        "de_swap_relaxed_ev_per_fu": round(de_rel_fu, 4),
        "de_swap_relaxed_mev_per_atom": round(de_rel_fu * 1000.0 / 12.0, 2),
        "relaxed_spos_crystal": [[round(float(x), 6) for x in row] for row in fc] if fc is not None else None,
    }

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
    out = {"method": "v2.1 Part A: Wannier90 e_g downfolding + La/Ba cation site-inversion on PBE+U LaBa2Ni2O5F2", "n_cpu": n_cpu}
    def _save():
        (OUT_DIR / "v21_partA_w90_and_swap.json").write_text(json.dumps(out, indent=2) + "\n")
    try:
        out["wannier90_eg"] = run_wannier90(cell_12, spos_12, upfs, pdir, mpi_cmd, npool, env)
    except Exception as e:
        out["wannier90_eg"] = {"error": str(e)}
        print("  [ERR] W90:", e, flush=True)
    _save()
    try:
        out["la_ba_swap"] = run_la_ba_swap(cell_12, spos_12, upfs, pdir, mpi_cmd, npool, env)
    except Exception as e:
        out["la_ba_swap"] = {"error": str(e)}
        print("  [ERR] La/Ba swap:", e, flush=True)
    _save()
    print("\nPART A DONE!", flush=True)

if __name__ == "__main__":
    main()
'''


def main() -> None:
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    vc = json.loads(V4_VC_JSON.read_text())["vcrelax"]
    remote = OUT_LOCAL / "_run_v21_partA.py"
    remote.write_text(REMOTE_TEMPLATE.replace("__VC_JSON__", json.dumps(vc), 1))

    sess = f"sc-v21a-{int(time.time()) % 10000}"
    print(f"Arming 65-min killswitch for Part A ({sess})...", flush=True)
    with ColabSessionGuard(session=sess, gpu="CPU_HIGHMEM", fallback_gpus=(), alloc_timeout_s=90, ttl_minutes=65) as cb:
        print(f"Active '{cb.session}' on {cb.allocated_gpu}", flush=True)
        time.sleep(5)
        rc = 1
        try:
            res = cb.exec_file(remote, timeout_s=3600, stream=True)
            rc = res.returncode
        finally:
            for rpath, lpath in [
                ("/content/p10_v21_partA/v21_partA_w90_and_swap.json", OUT_LOCAL / "v21_partA_w90_and_swap.json"),
                ("/content/p10_v21_partA/lbnof_eg_hr.dat", OUT_LOCAL / "lbnof_eg_hr.dat"),
                ("/content/p10_v21_partA/lbnof_eg.wout", OUT_LOCAL / "lbnof_eg.wout"),
            ]:
                try:
                    cb.download(rpath, lpath)
                    print(f"[OK] Downloaded {lpath}", flush=True)
                except Exception as e:
                    print(f"[WARN] {rpath}: {e}", flush=True)
        if rc != 0:
            raise RuntimeError(f"Part A failed rc={rc}")
    remote.unlink(missing_ok=True)
    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)


if __name__ == "__main__":
    main()
