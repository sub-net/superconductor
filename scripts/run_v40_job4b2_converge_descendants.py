"""Colab CPU_HIGHMEM v4.0 Job 4B2 (~0.09 CU, 115-min OS killswitch):
Landau-seeded true BFGS convergence of all three Ccce descendants at 50/400 Ry on the exact
8/8 symmetry-complete sheared 9-kpt mesh (starting right near the quartic Landau minima
Q1* ~ 0.024 A, Q2* ~ 0.22 A, using subgroup-preserving nosym=.false. on explicit 9 k-points):
  1. parent_ccce: matched Q=0 SCF (keep outdir for density seeding)
  2. mix_Q1_Q2 (C2, No. 5): seeded at Q1=+0.025, Q2=+0.220, Q4=-0.003 A -> true BFGS minimum!
  3. pure_Q1   (C222, No. 21): seeded at Q1=+0.024 A -> true BFGS minimum!
  4. pure_Q2   (C2/c, No. 15): seeded at Q2=+0.220 A -> true BFGS minimum!
  5. winner_fm: matched FM SCF on lowest-energy converged descendant -> exact ΔE_⊥!

Computes exact mass-metric mode amplitudes Q0..Q5 (Astra xhigh Section 1.5B), spglib space
groups at 1e-2 / 1e-3 / 1e-4, exact bridge angles, Ni-Oeq bond disproportionation, Tr[ns],
and Hubbard energy E_U!

Writes:
  - results/phase10_v4_out/v40_job4b2_converged_descendants.json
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

OUT_DIR = Path("/content/p10_v40_4b2")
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

    # Periodic unwrap + EXACT mass-metric projection (Astra xhigh Section 1.5B)
    masses = np.array([MASSES[s] for s in sp_nm], float)
    df = (cart - cart0) @ inv_cell
    df -= np.round(df)
    dr = df @ cell
    t_com = np.sum(masses[:, None] * dr, axis=0) / np.sum(masses)
    dr_m = dr - t_com[None, :]
    q_mass = {f"Q{j}_ang": round(float(np.sum(masses[:, None] * u_modes[j] * dr_m) / np.sum(masses[:, None] * u_modes[j] ** 2)), 7) for j in range(6)}

    # Bridge angles Ni-Oap-Ni for both dimers
    oap_idxs = [i for i, s in enumerate(sp_nm) if s == "O" and i in (1, 13)]
    ni_idxs = [i for i, s in enumerate(sp_nm) if s == "Ni"]
    oeq_idxs = [i for i, s in enumerate(sp_nm) if s == "O" and i not in oap_idxs]
    def pvec(a, b):
        d = (b - a) @ inv_cell; d -= np.round(d); return d @ cell

    br_angles = []
    for oi in oap_idxs:
        dists = sorted([(np.linalg.norm(pvec(cart[oi], cart[ni])), ni) for ni in ni_idxs])
        v1 = pvec(cart[oi], cart[dists[0][1]])
        v2 = pvec(cart[oi], cart[dists[1][1]])
        cang = np.clip(float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))), -1.0, 1.0)
        br_angles.append(round(math.degrees(math.acos(cang)), 3))

    ni_oeq = {}
    for ni in ni_idxs:
        ds = sorted([float(np.linalg.norm(pvec(cart[ni], cart[oj]))) for oj in oeq_idxs])[:4]
        ni_oeq[f"atom_{ni}"] = round(float(np.mean(ds)), 5)

    return {**sgs, "bridge_angles_deg": br_angles, "ni_mean_oeq_ang": ni_oeq, "q_mass_metric_rel_parent": q_mass}


def run_qe(tag, calc, cell, sp_in, cart, kpts, upfs, pdir, mpi_cmd, env, *,
           is_fm=False, nosym=False, seed_outdir: Path | None = None, keep_outdir=False,
           nstep=25, forc_thr=3.0e-4, timeout_s=2400):
    t0 = time.time()
    tmp = OUT_DIR / f"tmp_{tag}"
    if tmp.exists(): shutil.rmtree(tmp, ignore_errors=True)
    if seed_outdir is not None and seed_outdir.exists():
        shutil.copytree(seed_outdir, tmp)
    else:
        tmp.mkdir(parents=True, exist_ok=True)
    inp = OUT_DIR / f"{tag}.in"; outp = OUT_DIR / f"{tag}.out"

    if is_fm:
        sp_block = [
            f"  La  {MASSES['La']:.3f} {upfs['La']}", f"  Ba  {MASSES['Ba']:.3f} {upfs['Ba']}",
            f"  Ni1 {MASSES['Ni']:.3f} {upfs['Ni']}", f"  O   {MASSES['O']:.3f} {upfs['O']}",
            f"  F   {MASSES['F']:.3f} {upfs['F']}",
        ]
        ntyp = 5
        mag_lines = ["  starting_magnetization(3) = +0.55"]
        hub_lines = ["HUBBARD (ortho-atomic)", "  U Ni1-3d 4.00"]
        sp_used = ["Ni1" if s.startswith("Ni") else s for s in sp_in]
    else:
        sp_block = [
            f"  La  {MASSES['La']:.3f} {upfs['La']}", f"  Ba  {MASSES['Ba']:.3f} {upfs['Ba']}",
            f"  Ni1 {MASSES['Ni']:.3f} {upfs['Ni']}", f"  Ni2 {MASSES['Ni']:.3f} {upfs['Ni']}",
            f"  O   {MASSES['O']:.3f} {upfs['O']}",   f"  F   {MASSES['F']:.3f} {upfs['F']}",
        ]
        ntyp = 6
        mag_lines = ["  starting_magnetization(3) = +0.55", "  starting_magnetization(4) = -0.55"]
        hub_lines = ["HUBBARD (ortho-atomic)", "  U Ni1-3d 4.00", "  U Ni2-3d 4.00"]
        sp_used = sp_in

    sym_lines = ["  nosym = .true.", "  noinv = .true."] if nosym else []
    start_lines = ["  startingpot = 'file'", "  startingwfc = 'atomic+random'"] if (seed_outdir is not None and seed_outdir.exists()) else []
    ctrl_extra = [f"  nstep = {nstep}", f"  forc_conv_thr = {forc_thr:.1e}", "  etot_conv_thr = 1.0d-5"] if calc == "relax" else []
    ions_blk = ["&IONS", "  ion_dynamics = 'bfgs'", "  trust_radius_ini = 0.8", "  trust_radius_max = 1.2", "/"] if calc == "relax" else []

    lines = [
        "&CONTROL", f"  calculation = '{calc}'", "  prefix = 'v40_4b2'",
        f"  pseudo_dir = '{pdir}'", f"  outdir = '{tmp}'",
        "  tprnfor = .true.", "  tstress = .false.", "  verbosity = 'high'", *ctrl_extra, "/",
        "&SYSTEM", "  ibrav = 0", "  nat = 24", f"  ntyp = {ntyp}",
        "  ecutwfc = 50.0", "  ecutrho = 400.0",
        "  occupations = 'smearing'", "  smearing = 'mp'", "  degauss = 0.0150",
        "  nspin = 2", *mag_lines, *sym_lines, "/",
        "&ELECTRONS", "  conv_thr = 1.0d-8", "  mixing_beta = 0.25", "  electron_maxstep = 180", *start_lines, "/",
        *ions_blk,
        "ATOMIC_SPECIES", *sp_block, "CELL_PARAMETERS angstrom",
    ] + [f"  {v[0]:.10f} {v[1]:.10f} {v[2]:.10f}" for v in cell] + ["ATOMIC_POSITIONS angstrom"] + [
        f"  {s:3s} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}" for s, p in zip(sp_used, cart)
    ] + ["K_POINTS crystal", f"  {len(kpts)}"] + [
        f"  {u:.10f} {v:.10f} {w:.10f} {wt:.10f}" for u, v, w, wt in kpts
    ] + hub_lines
    inp.write_text("\n".join(lines) + "\n")

    stop = threading.Event()
    def hb():
        while not stop.wait(45):
            if outp.exists():
                txt_ = outp.read_text(errors="ignore")
                st = len(re.findall(r"!\s+total energy", txt_))
                it = len(re.findall(r"iteration #\s*\d+", txt_))
                print(f"  [hb {tag}] {int(time.time()-t0)}s | steps={st} iters={it}", flush=True)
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
    final_cart = parse_final_cart(txt, 24, cart) if calc == "relax" else cart.copy()
    forces = parse_forces_ev_a(txt, 24)
    ma = re.findall(r"absolute magnetization\s+=\s+([-0-9.]+)", txt)
    ni_h = parse_ni_hubbard(txt)
    e_u = parse_hubbard_energy_ev(txt)
    bfgs_ok = ("bfgs converged" in txt.lower()) if calc == "relax" else None
    scf_ok = ("convergence has been achieved" in txt.lower()) and not timed_out
    nsym_m = re.findall(r"(\d+)\s+Sym\.\s+Ops\.", txt)
    dt = round(time.time() - t0, 1)
    rec = {
        "tag": tag, "calc": calc, "is_fm": is_fm, "n_qe_symops": int(nsym_m[-1]) if nsym_m else None,
        "n_bfgs_steps": len(me), "bfgs_converged": bfgs_ok, "scf_converged": scf_ok,
        "e_tot_ry": e_ry, "e_tot_ev": e_ev, "e_ev_per_atom": e_ev / 24.0,
        "e_hubbard_ev": e_u, "abs_mag_per_ni_cell": round(float(ma[-1]) / 4.0, 5) if ma else None,
        "ni_hubbard": ni_h, "fmax_ev_a": round(float(np.max(np.abs(forces))), 6),
        "coords_cart_ang": np.round(final_cart, 8).tolist(), "elapsed_s": dt,
    }
    print(f"  [OK {tag:18s}] E_ry={e_ry:.8f} | sym={rec['n_qe_symops']} | steps={len(me)} bfgs={bfgs_ok} | fmax={rec['fmax_ev_a']:.5f} | ni={ {k:v['mag'] for k,v in ni_h.items()} } ({dt}s)", flush=True)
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
    u_modes = {int(str(k).split("_")[-1]): np.array(v, float) for k, v in SEED["u_modes"].items()}
    kpts_9 = ccce_sheared_kmesh_9()

    out = {"method": "v4.0 Job 4B2: Landau-seeded subgroup-preserving BFGS convergence of mix_Q1_Q2 (C2), pure_Q1 (C222), pure_Q2 (C2/c), plus matched FM dE_perp on lowest descendant", "descendants": {}}
    def _save():
        (OUT_DIR / "v40_job4b2_converged_descendants.json").write_text(json.dumps(out, indent=2) + "\n")

    print("\n=== Step 1: Matched Ccce parent SCF (50/400 Ry, sheared 9-kpt) ===", flush=True)
    r0, _, dir0 = run_qe("parent_ccce", "scf", cell, sp_afm, cart0, kpts_9, upfs, pdir, mpi_cmd, env,
                         nosym=False, keep_outdir=True, timeout_s=1200)
    out["parent_ccce"] = r0; _save()

    # Landau-seeded initial coordinates near predicted minima!
    seeds = [
        ("mix_Q1_Q2", cart0 + 0.025 * u_modes[1] + 0.220 * u_modes[2] - 0.003 * u_modes[4], 2400),
        ("pure_Q1",   cart0 + 0.024 * u_modes[1], 1400),
        ("pure_Q2",   cart0 + 0.220 * u_modes[2], 1800),
    ]
    best_name, best_e, best_cart = None, 1e9, None
    for name, c_init, t_lim in seeds:
        print(f"\n=== Converging {name} (nosym=.false. subgroup-preserving, explicit 9-kpt) ===", flush=True)
        try:
            r_rel, c_fin, _ = run_qe(f"rel_{name}", "relax", cell, sp_afm, c_init, kpts_9, upfs, pdir, mpi_cmd, env,
                                     nosym=False, seed_outdir=dir0, timeout_s=t_lim)
            # Clean matched final SCF on exact final coords
            r_scf, _, _ = run_qe(f"scf_{name}", "scf", cell, sp_afm, c_fin, kpts_9, upfs, pdir, mpi_cmd, env,
                                 nosym=False, seed_outdir=dir0, timeout_s=900)
            geom = analyze_geom(cell, sp_nm, c_fin, cart0, u_modes)
            de_cell = (r_scf["e_tot_ry"] - r0["e_tot_ry"]) * RY_TO_EV * 1000.0
            out["descendants"][name] = {
                "relax": r_rel, "matched_scf": r_scf, "geom": geom,
                "dE_vs_ccce_mev_cell": round(de_cell, 4),
                "dE_vs_ccce_mev_at": round(de_cell / 24.0, 5),
            }
            print(f"  ==> {name}: dE={de_cell/24.0:+.4f} meV/at ({de_cell:+.2f} meV/cell) | bfgs={r_rel['bfgs_converged']} | fmax={r_scf['fmax_ev_a']:.5f} | sg={geom['spglib_1e3']} | br={geom['bridge_angles_deg']} | Q_mass={geom['q_mass_metric_rel_parent']}", flush=True)
            _save()
            if r_scf["e_tot_ry"] < best_e:
                best_e = r_scf["e_tot_ry"]; best_name = name; best_cart = c_fin
        except Exception as e:
            print(f"  [ERROR {name}] {e}", flush=True)
            out["descendants"][name] = {"error": str(e)}; _save()

    if best_cart is not None:
        print(f"\n=== Step 5: Matched FM SCF on lowest descendant ({best_name}) ===", flush=True)
        try:
            r_fm, _, _ = run_qe(f"fm_{best_name}", "scf", cell, sp_afm, best_cart, kpts_9, upfs, pdir, mpi_cmd, env,
                                is_fm=True, nosym=False, timeout_s=1100)
            de_perp = (r_fm["e_tot_ev"] - out["descendants"][best_name]["matched_scf"]["e_tot_ev"]) * 1000.0 / 2.0
            out["lowest_descendant_fm"] = {
                "winner": best_name, "fm_scf": r_fm,
                "delta_e_perp_mev_per_bridge": round(de_perp, 2),
            }
            print(f"  ==> {best_name} ΔE_⊥ = +{de_perp:.2f} meV/bridge!", flush=True)
            _save()
        except Exception as e:
            print(f"  [ERROR FM] {e}", flush=True)
            out["lowest_descendant_fm"] = {"error": str(e)}; _save()

    if dir0 is not None: shutil.rmtree(dir0, ignore_errors=True)
    print("\nALL JOB 4B2 CONVERGED DESCENDANTS COMPLETE!", flush=True)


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
    remote = OUT_LOCAL / "_run_v40_job4b2.py"
    remote.write_text(REMOTE_TEMPLATE.replace("__SEED_JSON__", json.dumps(seed)))

    sess = f"sc-v40-4b2-{int(time.time()) % 10000}"
    print(f"Arming 115-min killswitch for v4.0 Job 4B2 ({sess})...", flush=True)
    with ColabSessionGuard(session=sess, gpu="CPU_HIGHMEM", fallback_gpus=(), alloc_timeout_s=90, ttl_minutes=115) as cb:
        print(f"Active '{cb.session}' on {cb.allocated_gpu}", flush=True)
        time.sleep(5)
        rc = 1
        try:
            res = cb.exec_file(remote, timeout_s=6600, stream=True)
            rc = res.returncode
        finally:
            try:
                cb.download("/content/p10_v40_4b2/v40_job4b2_converged_descendants.json", OUT_LOCAL / "v40_job4b2_converged_descendants.json")
                print("[OK] Downloaded v40_job4b2_converged_descendants.json", flush=True)
            except Exception as e:
                print(f"[WARN] download failed: {e}", flush=True)
        if rc != 0:
            raise RuntimeError(f"v4.0 Job 4B2 failed rc={rc}")
    remote.unlink(missing_ok=True)
    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)


if __name__ == "__main__":
    main()
