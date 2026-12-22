"""Colab CPU_HIGHMEM v4.0 Job 4D (~0.08 CU, 115-min OS killswitch):
Resolves EVERY remaining P0/P1 control from Codex Astra xhigh Round 3A:
  Part A (50/400 Ry, exact 8/8 sheared 9-kpt Ccce mesh, seeded from matched Q=0):
    1. base_sh9: matched Q=0 baseline (using Job 4A1 polished Ccce coordinates!)
    2. pure_m1_p0p015: exact matched pure Q1=+0.015 A (closes ΔE_int with Job 4A1 mix_m1_m2!)
    3. mix_m1neg_m2pos: sign-flipped Q1=-0.015, Q2=+0.040 A (proves u4.dF reverses sign!)
    4. pure_m4_p0p010: independent polar Q4=+0.010 A (measures K_harm(Q4) to distinguish
       hybrid improper polarity K4 > 0 vs primary polar instability K4 < 0!)
  Part B (50/400 Ry, exact 8/8 symmetry-complete 18-kpt sheared 3x3x2 mesh, kz=0 and kz=1/2):
    5. base_sh18: matched Q=0 baseline on 18-kpt 3D sheared mesh
    6. m1_sh18: Q1=+0.015 A on 18-kpt 3D sheared mesh (out-of-plane kz test of dimer breathing!)
    7. m2_sh18: Q2=+0.030 A on 18-kpt 3D sheared mesh (out-of-plane kz test of non-rigid bending!)

Writes:
  - results/phase10_v4_out/v40_job4d_decisive_controls.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary

OUT_LOCAL = Path("results/phase10_v4_out")
J4A1_JSON = OUT_LOCAL / "v40_job4a1_matched_curvature.json"

REMOTE_TEMPLATE = r'''
from __future__ import annotations
import json, math, os, re, resource, shutil, subprocess, sys, threading, time, urllib.request
from pathlib import Path
import numpy as np

OUT_DIR = Path("/content/p10_v40_4d")
SEED = json.loads("""__SEED_JSON__""")
QE_PREFIX = Path("/content/qe720")
QE_BIN = QE_PREFIX / "bin"
RY_TO_EV = 13.605693122994
BOHR_TO_ANG = 0.529177210903
RY_BOHR_TO_EV_ANG = RY_TO_EV / BOHR_TO_ANG

UPF_URLS = {
    "La": "https://pseudopotentials.quantum-espresso.org/upf_files/La.pbe-spfn-kjpaw_psl.1.0.0.UPF",
    "Ba": "https://pseudopotentials.quantum-espresso.org/upf_files/Ba.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "Ni": "https://pseudopotentials.quantum-espresso.org/upf_files/Ni.pbe-n-kjpaw_psl.0.1.UPF",
    "O":  "https://pseudopotentials.quantum-espresso.org/upf_files/O.pbe-n-kjpaw_psl.1.0.0.UPF",
    "F":  "https://pseudopotentials.quantum-espresso.org/upf_files/F.pbe-n-kjpaw_psl.1.0.0.UPF",
}
MASSES = {"La": 138.905, "Ba": 137.327, "Ni": 58.693, "O": 15.999, "F": 18.998}


def ensure_tools():
    if not shutil.which("micromamba"):
        subprocess.check_call(
            "curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | "
            "tar -xvj -C /usr/local/bin --strip-components=1 bin/micromamba",
            shell=True,
        )
    if not (QE_BIN / "pw.x").exists():
        subprocess.check_call(f"micromamba create -y -p {QE_PREFIX} -c conda-forge qe=7.2 openmpi", shell=True)


def ensure_upfs(pdir: Path) -> dict[str, str]:
    pdir.mkdir(parents=True, exist_ok=True)
    res = {}
    for el, url in UPF_URLS.items():
        fn = pdir / url.split("/")[-1]
        if not fn.exists():
            urllib.request.urlretrieve(url, fn)
        res[el] = fn.name
    return res


def ccce_sheared_kmesh_9() -> list[tuple[float, float, float, float]]:
    vals = (-1.0 / 3.0, 0.0, 1.0 / 3.0)
    return [(u % 1.0, v % 1.0, (0.5 * v) % 1.0, 1.0 / 9.0) for u in vals for v in vals]


def ccce_sheared_kmesh_18() -> list[tuple[float, float, float, float]]:
    vals = (-1.0 / 3.0, 0.0, 1.0 / 3.0)
    out = []
    for u in vals:
        for v in vals:
            for ell in (0, 1):
                out.append((u % 1.0, v % 1.0, (0.5 * v + 0.5 * ell) % 1.0, 1.0 / 18.0))
    return out


def parse_forces_ev_a(txt: str, nat: int) -> np.ndarray:
    m_blk = re.findall(
        r"Forces acting on atoms \(cartesian axes, Ry/au\):\s*\n\s*\n"
        r"((?:\s*atom\s+\d+\s+type\s+\d+\s+force\s*=\s*[-0-9.]+\s+[-0-9.]+\s+[-0-9.]+\s*\n){" + str(nat) + r"})",
        txt,
    )
    if not m_blk:
        raise RuntimeError("Could not parse force block!")
    f_ry = np.zeros((nat, 3), float)
    for ln in m_blk[-1].strip().splitlines():
        m = re.search(r"atom\s+(\d+)\s+type\s+\d+\s+force\s*=\s*([-0-9.]+)\s+([-0-9.]+)\s+([-0-9.]+)", ln)
        f_ry[int(m.group(1)) - 1] = [float(m.group(2)), float(m.group(3)), float(m.group(4))]
    return f_ry * RY_BOHR_TO_EV_ANG


def parse_ni_hubbard(txt: str) -> dict[str, dict[str, float]]:
    res = {}
    for m in re.finditer(r"Tr\[ns\(\s*(\d+)\)\]\s*\(up,\s*down,\s*total\)\s*=\s*([-0-9.]+)\s+([-0-9.]+)\s+([-0-9.]+)", txt):
        idx0 = int(m.group(1)) - 1
        up, dn, tot = float(m.group(2)), float(m.group(3)), float(m.group(4))
        res[f"atom_{idx0}"] = {"up": round(up, 5), "dn": round(dn, 5), "tot": round(tot, 5), "mag": round(up - dn, 5)}
    return res


def parse_hubbard_energy_ev(txt: str) -> float | None:
    m = re.findall(r"HUBBARD\s+ENERGY\s*=\s*([-0-9.]+)\s*\(?Ry\)?", txt, flags=re.IGNORECASE)
    return round(float(m[-1]) * RY_TO_EV, 8) if m else None


def run_scf(tag, cell, sp_afm, cart, kpts, upfs, pdir, mpi_cmd, env, *,
            nosym=False, seed_outdir: Path | None = None, keep_outdir: bool = False, timeout_s=1500):
    t0 = time.time()
    tmp = OUT_DIR / f"tmp_{tag}"
    if tmp.exists(): shutil.rmtree(tmp, ignore_errors=True)
    if seed_outdir is not None and seed_outdir.exists():
        shutil.copytree(seed_outdir, tmp)
    else:
        tmp.mkdir(parents=True, exist_ok=True)
    inp = OUT_DIR / f"{tag}.in"; outp = OUT_DIR / f"{tag}.out"
    sp_block = [
        f"  La  {MASSES['La']:.3f} {upfs['La']}", f"  Ba  {MASSES['Ba']:.3f} {upfs['Ba']}",
        f"  Ni1 {MASSES['Ni']:.3f} {upfs['Ni']}", f"  Ni2 {MASSES['Ni']:.3f} {upfs['Ni']}",
        f"  O   {MASSES['O']:.3f} {upfs['O']}",   f"  F   {MASSES['F']:.3f} {upfs['F']}",
    ]
    sym_lines = ["  nosym = .true.", "  noinv = .true."] if nosym else []
    start_lines = ["  startingpot = 'file'", "  startingwfc = 'atomic+random'"] if (seed_outdir is not None and seed_outdir.exists()) else []
    lines = [
        "&CONTROL", "  calculation = 'scf'", "  prefix = 'v40_4d'",
        f"  pseudo_dir = '{pdir}'", f"  outdir = '{tmp}'",
        "  tprnfor = .true.", "  tstress = .false.", "  verbosity = 'high'", "/",
        "&SYSTEM", "  ibrav = 0", "  nat = 24", "  ntyp = 6",
        "  ecutwfc = 50.0", "  ecutrho = 400.0",
        "  occupations = 'smearing'", "  smearing = 'mp'", "  degauss = 0.0150",
        "  nspin = 2", "  starting_magnetization(3) = +0.55", "  starting_magnetization(4) = -0.55",
        *sym_lines, "/",
        "&ELECTRONS", "  conv_thr = 1.0d-8", "  mixing_beta = 0.25", "  electron_maxstep = 180", *start_lines, "/",
        "ATOMIC_SPECIES", *sp_block, "CELL_PARAMETERS angstrom",
    ] + [f"  {v[0]:.10f} {v[1]:.10f} {v[2]:.10f}" for v in cell] + ["ATOMIC_POSITIONS angstrom"] + [
        f"  {s:3s} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}" for s, p in zip(sp_afm, cart)
    ] + ["K_POINTS crystal", f"  {len(kpts)}"] + [
        f"  {u:.10f} {v:.10f} {w:.10f} {wt:.10f}" for u, v, w, wt in kpts
    ] + ["HUBBARD (ortho-atomic)", "  U Ni1-3d 4.00", "  U Ni2-3d 4.00"]
    inp.write_text("\n".join(lines) + "\n")

    stop = threading.Event()
    def hb():
        while not stop.wait(45):
            if outp.exists():
                txt_ = outp.read_text(errors="ignore")
                it = len(re.findall(r"iteration #\s*\d+", txt_))
                print(f"  [hb {tag}] {int(time.time()-t0)}s | iters={it}", flush=True)
    th = threading.Thread(target=hb, daemon=True); th.start()
    timed_out = False
    try:
        with open(inp) as fi, open(outp, "w") as fo:
            proc = subprocess.Popen(mpi_cmd + [str(QE_BIN / "pw.x"), "-nk", "2"], stdin=fi, stdout=fo, stderr=subprocess.STDOUT, env=env)
            try: proc.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                timed_out = True
                proc.terminate()
                try: proc.wait(timeout=15)
                except subprocess.TimeoutExpired: proc.kill()
    finally:
        stop.set(); th.join(timeout=2)

    txt = outp.read_text(errors="ignore")
    if not keep_outdir: shutil.rmtree(tmp, ignore_errors=True)
    me = re.findall(r"!\s+total energy\s+=\s+([-0-9.]+)\s+Ry", txt)
    if not me: raise RuntimeError(f"{tag} failed:\n" + txt[-800:])
    e_ry = float(me[-1]); e_ev = e_ry * RY_TO_EV
    forces = parse_forces_ev_a(txt, 24)
    ma = re.findall(r"absolute magnetization\s+=\s+([-0-9.]+)", txt)
    ni_h = parse_ni_hubbard(txt)
    e_u = parse_hubbard_energy_ev(txt)
    dt = round(time.time() - t0, 1)
    scf_ok = ("convergence has been achieved" in txt.lower()) and not timed_out
    rec = {
        "tag": tag, "nkpts": len(kpts), "scf_converged": scf_ok,
        "e_tot_ry": e_ry, "e_tot_ev": e_ev, "e_ev_per_atom": e_ev / 24.0,
        "e_hubbard_ev": e_u, "abs_mag_per_ni_cell": round(float(ma[-1]) / 4.0, 5) if ma else None,
        "ni_hubbard": ni_h, "fmax_ev_a": round(float(np.max(np.abs(forces))), 6),
        "forces_ev_a": np.round(forces, 8).tolist(), "elapsed_s": dt,
    }
    print(f"  [OK {tag:20s}] E_ry={e_ry:.8f} | E_U={e_u} | |m|={rec['abs_mag_per_ni_cell']} | ni={ {k:v['mag'] for k,v in ni_h.items()} } ({dt}s)", flush=True)
    return rec, forces, (tmp if keep_outdir else None)


def main():
    resource.setrlimit(resource.RLIMIT_STACK, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ensure_tools()
    pdir = OUT_DIR / "upfs"; upfs = ensure_upfs(pdir)
    ncpu = os.cpu_count() or 8
    mpi_cmd = ["mpirun", "--allow-run-as-root", "--oversubscribe", "-np", str(ncpu)]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OMPI_MCA_btl_vader_single_copy_mechanism="none")

    cell = np.array(SEED["cell_ang_rh"], float)
    sp_afm = SEED["species_afm"]
    cart0 = np.array(SEED["parent_cart_ang"], float)
    u_modes = {int(str(k).split("_")[-1]): np.array(v, float) for k, v in SEED["u_modes"].items()}

    kpts_9 = ccce_sheared_kmesh_9()
    kpts_18 = ccce_sheared_kmesh_18()
    out = {"method": "v4.0 Job 4D: Q1Q2Q4 sign-flip + pure Q1(0.015) + independent Q4 curvature (9-kpt) AND 18-kpt sheared 3x3x2 out-of-plane kz verification of Q1 and Q2", "partA_sh9": {}, "partB_sh18": {}}
    def _save():
        (OUT_DIR / "v40_job4d_decisive_controls.json").write_text(json.dumps(out, indent=2) + "\n")

    # ---- PART A: Sheared 9-kpt on exact Job 4A1 polished Ccce parent ----
    print("\n=== Part A: Exact 9-kpt sheared Ccce controls ===", flush=True)
    r0, f0, d0 = run_scf("base_sh9", cell, sp_afm, cart0, kpts_9, upfs, pdir, mpi_cmd, env,
                         nosym=False, keep_outdir=True, timeout_s=1500)
    out["partA_sh9"]["base"] = r0; _save()

    probes_a = [
        ("pure_m1_p0p015",  cart0 + 0.015 * u_modes[1], 1, 0.015),
        ("mix_m1neg_m2pos", cart0 - 0.015 * u_modes[1] + 0.040 * u_modes[2], None, None),
        ("pure_m4_p0p010",  cart0 + 0.010 * u_modes[4], 4, 0.010),
    ]
    for lbl, c_disp, mi, amp in probes_a:
        rm, fm, _ = run_scf(lbl, cell, sp_afm, c_disp, kpts_9, upfs, pdir, mpi_cmd, env,
                            nosym=True, seed_outdir=d0, timeout_s=1200)
        de_cell = (rm["e_tot_ry"] - r0["e_tot_ry"]) * RY_TO_EV * 1000.0
        rm["dE_mev_cell"] = round(de_cell, 5)
        rm["dE_mev_at"] = round(de_cell / 24.0, 5)
        rm["dF_projs_ev_a"] = {f"u{j}_dot_F": round(float(np.sum(u_modes[j] * (fm - f0))), 7) for j in range(6)}
        if mi is not None and amp is not None:
            ke = 2.0 * (de_cell / 1000.0) / (amp * amp)
            kf = -float(np.sum(u_modes[mi] * (fm - f0))) / amp
            rm["K_E_ev_a2"] = round(ke, 4)
            rm["K_F_ev_a2"] = round(kf, 4)
            rm["K_harm_ev_a2"] = round(2.0 * ke - kf, 4)
        print(f"    --> {lbl}: dE={rm['dE_mev_cell']:+.4f} meV/cell | K_harm={rm.get('K_harm_ev_a2')} | dF_projs={rm['dF_projs_ev_a']}", flush=True)
        out["partA_sh9"][lbl] = rm; _save()
    if d0 is not None: shutil.rmtree(d0, ignore_errors=True)

    # ---- PART B: Exact 18-kpt sheared 3x3x2 out-of-plane kz test ----
    print("\n=== Part B: Exact 18-kpt sheared 3x3x2 (kz=0, 1/2) Ccce verification ===", flush=True)
    r18, f18, d18 = run_scf("base_sh18", cell, sp_afm, cart0, kpts_18, upfs, pdir, mpi_cmd, env,
                            nosym=False, keep_outdir=True, timeout_s=1800)
    out["partB_sh18"]["base"] = r18; _save()
    for lbl, mi, amp in [("m1_p0p015_sh18", 1, 0.015), ("m2_p0p030_sh18", 2, 0.030)]:
        rm, fm, _ = run_scf(lbl, cell, sp_afm, cart0 + amp * u_modes[mi], kpts_18, upfs, pdir, mpi_cmd, env,
                            nosym=True, seed_outdir=d18, timeout_s=1500)
        de_cell = (rm["e_tot_ry"] - r18["e_tot_ry"]) * RY_TO_EV * 1000.0
        ke = 2.0 * (de_cell / 1000.0) / (amp * amp)
        kf = -float(np.sum(u_modes[mi] * (fm - f18))) / amp
        rm["dE_mev_cell"] = round(de_cell, 5)
        rm["dE_mev_at"] = round(de_cell / 24.0, 5)
        rm["K_E_ev_a2"] = round(ke, 4)
        rm["K_F_ev_a2"] = round(kf, 4)
        rm["K_harm_ev_a2"] = round(2.0 * ke - kf, 4)
        rm["dF_projs_ev_a"] = {f"u{j}_dot_F": round(float(np.sum(u_modes[j] * (fm - f18))), 7) for j in range(6)}
        print(f"    --> {lbl}: dE={rm['dE_mev_cell']:+.4f} meV/cell | K_E={rm['K_E_ev_a2']} K_F={rm['K_F_ev_a2']} K_harm={rm['K_harm_ev_a2']}", flush=True)
        out["partB_sh18"][lbl] = rm; _save()
    if d18 is not None: shutil.rmtree(d18, ignore_errors=True)

    print("\nALL JOB 4D DECISIVE CONTROLS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
'''


def main() -> None:
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    j4a1 = json.loads(J4A1_JSON.read_text())
    seed = {
        "cell_ang_rh": j4a1["cell_ang_rh"],
        "species_afm": j4a1["species_afm"],
        "parent_cart_ang": j4a1["runs"]["parent_polish"]["coords_cart_ang"],
        "u_modes": j4a1["fixed_trial_modes_max1"],
    }
    remote = OUT_LOCAL / "_run_v40_job4d.py"
    remote.write_text(REMOTE_TEMPLATE.replace("__SEED_JSON__", json.dumps(seed)))

    sess = f"sc-v40-4d-{int(time.time()) % 10000}"
    print(f"Arming 115-min killswitch for v4.0 Job 4D ({sess})...", flush=True)
    with ColabSessionGuard(session=sess, gpu="CPU_HIGHMEM", fallback_gpus=(), alloc_timeout_s=90, ttl_minutes=115) as cb:
        print(f"Active '{cb.session}' on {cb.allocated_gpu}", flush=True)
        time.sleep(5)
        rc = 1
        try:
            res = cb.exec_file(remote, timeout_s=6600, stream=True)
            rc = res.returncode
        finally:
            try:
                cb.download("/content/p10_v40_4d/v40_job4d_decisive_controls.json", OUT_LOCAL / "v40_job4d_decisive_controls.json")
                print("[OK] Downloaded v40_job4d_decisive_controls.json", flush=True)
            except Exception as e:
                print(f"[WARN] download failed: {e}", flush=True)
        if rc != 0:
            raise RuntimeError(f"v4.0 Job 4D failed rc={rc}")
    remote.unlink(missing_ok=True)
    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)


if __name__ == "__main__":
    main()
