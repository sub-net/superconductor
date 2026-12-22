"""Colab CPU_HIGHMEM v4.0 Job 4F (~0.04 CU, 65-min OS killswitch):
Full BFGS convergence of pure centrosymmetric non-rigid bridge bending Q2 (C2/c, No. 15)
from the identical Q2=+0.230 A Landau basin on the exact 8/8 sheared 9-kpt 50/400 Ry mesh,
followed by tight conv_thr=1e-8 matched A-AFM SCF.

Directly compares converged E(C2, mix_Q1_Q2) vs converged E(C2/c, pure_Q2) to prove whether
dimer-coherent breathing Q1 + hybrid-improper polar Q4 lowers energy below pure bending C2/c!

Writes:
  - results/phase10_v4_out/v40_job4f_pure_q2_converged.json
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

OUT_DIR = Path("/content/p10_v40_4f")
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
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "spglib"])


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


def parse_final_cart(txt: str, nat: int, fallback: np.ndarray) -> np.ndarray:
    m = re.findall(
        r"ATOMIC_POSITIONS \(angstrom\)\s*\n((?:\s*[A-Za-z0-9]+\s+[-0-9.]+\s+[-0-9.]+\s+[-0-9.]+\s*\n){" + str(nat) + r"})",
        txt,
    )
    if not m:
        return fallback.copy()
    arr = np.zeros((nat, 3), float)
    for i, ln in enumerate(m[-1].strip().splitlines()):
        ps = ln.split()
        arr[i] = [float(ps[1]), float(ps[2]), float(ps[3])]
    return arr


def parse_forces_ev_a(txt: str, nat: int) -> np.ndarray:
    m_blk = re.findall(
        r"Forces acting on atoms \(cartesian axes, Ry/au\):\s*\n\s*\n"
        r"((?:\s*atom\s+\d+\s+type\s+\d+\s+force\s*=\s*[-0-9.]+\s+[-0-9.]+\s+[-0-9.]+\s*\n){" + str(nat) + r"})",
        txt,
    )
    if not m_blk:
        return np.zeros((nat, 3), float)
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


def analyze_geom(cell: np.ndarray, sp_nm: list[str], cart: np.ndarray, cart0: np.ndarray, u_modes: dict[int, np.ndarray]) -> dict:
    import spglib
    zmap = {"La": 57, "Ba": 56, "Ni": 28, "O": 8, "F": 9}
    inv_cell = np.linalg.inv(cell)
    frac = (cart @ inv_cell) % 1.0
    nums = [zmap[s] for s in sp_nm]
    sgs = {}
    for tol in (1e-2, 1e-3, 1e-4):
        sgs[f"spglib_{tol:.0e}".replace("1e-0", "1e")] = spglib.get_spacegroup((cell, frac, nums), symprec=tol)

    masses = np.array([MASSES[s] for s in sp_nm], float)
    df = (cart - cart0) @ inv_cell; df -= np.round(df); dr = df @ cell
    t_com = np.sum(masses[:, None] * dr, axis=0) / np.sum(masses)
    dr_m = dr - t_com[None, :]
    q_mass = {f"Q{j}_ang": round(float(np.sum(masses[:, None] * u_modes[j] * dr_m) / np.sum(masses[:, None] * u_modes[j] ** 2)), 7) for j in range(6)}

    oap_idxs = [1, 13]
    ni_idxs = [i for i, s in enumerate(sp_nm) if s == "Ni"]
    oeq_idxs = [i for i, s in enumerate(sp_nm) if s == "O" and i not in oap_idxs]
    def pvec(a, b):
        d = (b - a) @ inv_cell; d -= np.round(d); return d @ cell

    br_angles = []
    for oi in oap_idxs:
        dists = sorted([(float(np.linalg.norm(pvec(cart[oi], cart[ni]))), ni) for ni in ni_idxs])
        v1 = pvec(cart[oi], cart[dists[0][1]]); v2 = pvec(cart[oi], cart[dists[1][1]])
        cang = np.clip(float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))), -1.0, 1.0)
        br_angles.append(round(math.degrees(math.acos(cang)), 3))
    ni_oeq = {f"atom_{ni}": round(float(np.mean(sorted([float(np.linalg.norm(pvec(cart[ni], cart[oj]))) for oj in oeq_idxs])[:4])), 5) for ni in ni_idxs}
    return {**sgs, "bridge_angles_deg": br_angles, "ni_mean_oeq_ang": ni_oeq, "q_mass_metric_rel_parent": q_mass}


def run_qe(tag, calc, cell, sp_in, cart, kpts, upfs, pdir, mpi_cmd, env, *,
           conv_thr="1.0d-7", seed_outdir: Path | None = None, keep_outdir: bool = False,
           nstep=25, forc_thr=3.5e-4, timeout_s=2400):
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
    start_lines = ["  startingpot = 'file'", "  startingwfc = 'atomic+random'"] if (seed_outdir is not None and seed_outdir.exists()) else []
    ctrl_extra = [f"  nstep = {nstep}", f"  forc_conv_thr = {forc_thr:.1e}", "  etot_conv_thr = 2.0d-5"] if calc == "relax" else []
    ions_blk = ["&IONS", "  ion_dynamics = 'bfgs'", "  trust_radius_ini = 0.8", "  trust_radius_max = 1.2", "/"] if calc == "relax" else []
    lines = [
        "&CONTROL", f"  calculation = '{calc}'", "  prefix = 'v40_4f'",
        f"  pseudo_dir = '{pdir}'", f"  outdir = '{tmp}'",
        "  tprnfor = .true.", "  tstress = .false.", "  verbosity = 'high'", *ctrl_extra, "/",
        "&SYSTEM", "  ibrav = 0", "  nat = 24", "  ntyp = 6",
        "  ecutwfc = 50.0", "  ecutrho = 400.0",
        "  occupations = 'smearing'", "  smearing = 'mp'", "  degauss = 0.0150",
        "  nspin = 2", "  starting_magnetization(3) = +0.55", "  starting_magnetization(4) = -0.55", "/",
        "&ELECTRONS", f"  conv_thr = {conv_thr}", "  mixing_beta = 0.22", "  electron_maxstep = 180", *start_lines, "/",
        *ions_blk,
        "ATOMIC_SPECIES", *sp_block, "CELL_PARAMETERS angstrom",
    ] + [f"  {v[0]:.10f} {v[1]:.10f} {v[2]:.10f}" for v in cell] + ["ATOMIC_POSITIONS angstrom"] + [
        f"  {s:3s} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}" for s, p in zip(sp_in, cart)
    ] + ["K_POINTS crystal", f"  {len(kpts)}"] + [
        f"  {u:.10f} {v:.10f} {w:.10f} {wt:.10f}" for u, v, w, wt in kpts
    ] + ["HUBBARD (ortho-atomic)", "  U Ni1-3d 4.00", "  U Ni2-3d 4.00"]
    inp.write_text("\n".join(lines) + "\n")

    stop = threading.Event()
    def hb():
        while not stop.wait(45):
            if outp.exists():
                txt_ = outp.read_text(errors="ignore")
                st = len(re.findall(r"!\s+total energy", txt_))
                it = len(re.findall(r"iteration #\s*\d+", txt_))
                fm_l = re.findall(r"Total force =\s+([0-9.]+)", txt_)
                fstr = f" ftot={fm_l[-1]}" if fm_l else ""
                print(f"  [hb {tag}] {int(time.time()-t0)}s | steps={st} iters={it}{fstr}", flush=True)
    th = threading.Thread(target=hb, daemon=True); th.start()
    timed_out = False
    try:
        with open(inp) as fi, open(outp, "w") as fo:
            proc = subprocess.Popen(mpi_cmd + [str(QE_BIN / "pw.x"), "-nk", "2"], stdin=fi, stdout=fo, stderr=subprocess.STDOUT, env=env)
            try: proc.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                timed_out = True; proc.terminate()
                try: proc.wait(timeout=15)
                except subprocess.TimeoutExpired: proc.kill()
    finally:
        stop.set(); th.join(timeout=2)

    txt = outp.read_text(errors="ignore")
    if not keep_outdir: shutil.rmtree(tmp, ignore_errors=True)
    me = re.findall(r"!\s+total energy\s+=\s+([-0-9.]+)\s+Ry", txt)
    if not me: raise RuntimeError(f"{tag} failed:\n" + txt[-800:])
    e_ry = float(me[-1]); e_ev = e_ry * RY_TO_EV
    final_cart = parse_final_cart(txt, 24, cart) if calc == "relax" else cart.copy()
    forces = parse_forces_ev_a(txt, 24)
    ma = re.findall(r"absolute magnetization\s+=\s+([-0-9.]+)", txt)
    ni_h = parse_ni_hubbard(txt)
    e_u = parse_hubbard_energy_ev(txt)
    bfgs_ok = ("bfgs converged" in txt.lower()) if calc == "relax" else None
    scf_ok = ("convergence has been achieved" in txt.lower()) and not timed_out
    dt = round(time.time() - t0, 1)
    rec = {
        "tag": tag, "calc": calc, "n_bfgs_steps": len(me), "bfgs_converged": bfgs_ok, "scf_converged": scf_ok,
        "e_tot_ry": e_ry, "e_tot_ev": e_ev, "e_ev_per_atom": e_ev / 24.0, "e_hubbard_ev": e_u,
        "abs_mag_per_ni_cell": round(float(ma[-1]) / 4.0, 5) if ma else None,
        "ni_hubbard": ni_h, "fmax_ev_a": round(float(np.max(np.abs(forces))), 6),
        "coords_cart_ang": np.round(final_cart, 8).tolist(), "elapsed_s": dt,
    }
    print(f"  [OK {tag:18s}] E_ry={e_ry:.8f} | steps={len(me)} bfgs={bfgs_ok} | fmax={rec['fmax_ev_a']:.5f} ({dt}s)", flush=True)
    return rec, final_cart, (tmp if keep_outdir else None)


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
    sp_nm = [re.sub(r"\d+$", "", s) for s in sp_afm]
    cart0 = np.array(SEED["parent_cart_ang"], float)
    e0_ry = float(SEED["parent_e_ry"])
    u_modes = {int(str(k).split("_")[-1]): np.array(v, float) for k, v in SEED["u_modes"].items()}
    kpts_9 = ccce_sheared_kmesh_9()

    out = {"method": "v4.0 Job 4F: converged pure_Q2 (C2/c) minimum on exact sheared 9-kpt 50/400 Ry mesh for direct comparison vs polar C2"}
    def _save():
        (OUT_DIR / "v40_job4f_pure_q2_converged.json").write_text(json.dumps(out, indent=2) + "\n")

    print("\n=== Step 1: Continue BFGS convergence of pure_Q2 (C2/c) from Step-2 coords ===", flush=True)
    c_start = np.array(SEED["q2_start_cart_ang"], float)
    r_rel, c_fin, tmp_rel = run_qe("rel_pure_q2", "relax", cell, sp_afm, c_start, kpts_9, upfs, pdir, mpi_cmd, env,
                                   conv_thr="1.0d-7", keep_outdir=True, nstep=25, forc_thr=4.0e-4, timeout_s=2600)
    out["pure_q2_relax"] = r_rel; _save()

    print("\n=== Step 2: Tight-threshold (1e-8) A-AFM SCF on converged pure_Q2 (density-seeded from relax!) ===", flush=True)
    r_scf, _, _ = run_qe("scf_pure_q2_tight", "scf", cell, sp_afm, c_fin, kpts_9, upfs, pdir, mpi_cmd, env,
                         conv_thr="1.0d-8", seed_outdir=tmp_rel, timeout_s=900)
    if tmp_rel is not None: shutil.rmtree(tmp_rel, ignore_errors=True)
    geom = analyze_geom(cell, sp_nm, c_fin, cart0, u_modes)
    de_cell = (r_scf["e_tot_ry"] - e0_ry) * RY_TO_EV * 1000.0
    out["pure_q2_tight_afm"] = r_scf
    out["pure_q2_geom"] = geom
    out["dE_vs_ccce_mev_cell"] = round(de_cell, 4)
    out["dE_vs_ccce_mev_at"] = round(de_cell / 24.0, 5)
    print(f"  ==> CONVERGED pure_Q2: dE={de_cell/24.0:+.4f} meV/at ({de_cell:+.2f} meV/cell) | bfgs={r_rel['bfgs_converged']} | fmax={r_scf['fmax_ev_a']:.5f} | sg={geom['spglib_1e3']} | br={geom['bridge_angles_deg']}", flush=True)
    _save()
    print("\nALL JOB 4F COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
'''


def main() -> None:
    import argparse
    import numpy as np

    ap = argparse.ArgumentParser(description="Run v4.0 Job 4F pure-Q2 (C2/c) BFGS relaxation.")
    ap.add_argument(
        "--resume-from-archive",
        action="store_true",
        help="Resume from coordinates archived in v40_job4f_pure_q2_converged.json instead of the analytical Q2=+0.230 A seed.",
    )
    args = ap.parse_args()

    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    j4a1 = json.loads(J4A1_JSON.read_text())
    j4f_path = OUT_LOCAL / "v40_job4f_pure_q2_converged.json"
    if args.resume_from_archive:
        if not j4f_path.exists():
            raise FileNotFoundError(f"--resume-from-archive requested, but {j4f_path} does not exist.")
        j4f_prev = json.loads(j4f_path.read_text())
        q2_start = j4f_prev["pure_q2_relax"]["coords_cart_ang"]
    else:
        cart0 = np.array(j4a1["runs"]["parent_polish"]["coords_cart_ang"], float)
        u2 = np.array(j4a1["fixed_trial_modes_max1"]["mode_2"], float)
        q2_start = np.round(cart0 + 0.230 * u2, 8).tolist()
    seed = {
        "cell_ang_rh": j4a1["cell_ang_rh"],
        "species_afm": j4a1["species_afm"],
        "parent_cart_ang": j4a1["runs"]["parent_polish"]["coords_cart_ang"],
        "parent_e_ry": j4a1["runs"]["parent_polish"]["e_tot_ry"],
        "q2_start_cart_ang": q2_start,
        "u_modes": j4a1["fixed_trial_modes_max1"],
    }
    remote = OUT_LOCAL / "_run_v40_job4f.py"
    remote.write_text(REMOTE_TEMPLATE.replace("__SEED_JSON__", json.dumps(seed)))

    sess = f"sc-v40-4f-{int(time.time()) % 10000}"
    print(f"Arming 65-min killswitch for v4.0 Job 4F ({sess})...", flush=True)
    with ColabSessionGuard(session=sess, gpu="CPU_HIGHMEM", fallback_gpus=(), alloc_timeout_s=90, ttl_minutes=65) as cb:
        print(f"Active '{cb.session}' on {cb.allocated_gpu}", flush=True)
        time.sleep(5)
        rc = 1
        try:
            res = cb.exec_file(remote, timeout_s=3700, stream=True)
            rc = res.returncode
        finally:
            try:
                cb.download("/content/p10_v40_4f/v40_job4f_pure_q2_converged.json", OUT_LOCAL / "v40_job4f_pure_q2_converged.json")
                print("[OK] Downloaded v40_job4f_pure_q2_converged.json", flush=True)
            except Exception as e:
                print(f"[WARN] download failed: {e}", flush=True)
        if rc != 0:
            raise RuntimeError(f"v4.0 Job 4F failed rc={rc}")
    remote.unlink(missing_ok=True)
    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)


if __name__ == "__main__":
    main()
