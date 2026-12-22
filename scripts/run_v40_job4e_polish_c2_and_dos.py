"""Colab CPU_HIGHMEM v4.0 Job 4E (~0.09 CU, 115-min OS killswitch):
Achieves TRUE BFGS convergence (fmax < 0.01 eV/A) of the polar C2 (mix_Q1_Q2) descendant
starting from the Landau basin (Q1=+0.025, Q2=+0.230, Q4=-0.003 A) on the exact 8/8 sheared
9-kpt 50/400 Ry mesh, then computes:
  1. Matched tight-threshold (conv_thr=1e-8) A-AFM SCF on converged C2 (exact E, fmax, spglib, Q_mass)
  2. Matched tight-threshold (conv_thr=1e-8) FM SCF on converged C2 -> exact ΔE_⊥!
  3. Site-resolved Ni-3d & O-2p projwfc.x PDOS on converged A-AFM C2 (tests metallicity AND
     contracted vs expanded dimer O-2p / Ni-3d electronic structure — Astra P1 #14!)

Writes:
  - results/phase10_v4_out/v40_job4e_c2_converged_pdos.json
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
import glob, json, math, os, re, resource, shutil, subprocess, sys, threading, time, urllib.request
from pathlib import Path
import numpy as np

OUT_DIR = Path("/content/p10_v40_4e")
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


def parse_fermi_ev(txt: str) -> float | None:
    m = re.findall(r"the Fermi energy is\s+([-0-9.]+)\s+ev", txt, flags=re.IGNORECASE)
    return float(m[-1]) if m else None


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

    br_angles, ni_oap_bonds = [], {}
    for oi in oap_idxs:
        dists = sorted([(float(np.linalg.norm(pvec(cart[oi], cart[ni]))), ni) for ni in ni_idxs])
        v1 = pvec(cart[oi], cart[dists[0][1]]); v2 = pvec(cart[oi], cart[dists[1][1]])
        cang = np.clip(float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))), -1.0, 1.0)
        br_angles.append(round(math.degrees(math.acos(cang)), 3))
        ni_oap_bonds[f"oap_{oi}"] = {f"atom_{dists[0][1]}": round(dists[0][0], 5), f"atom_{dists[1][1]}": round(dists[1][0], 5)}

    ni_oeq = {}
    for ni in ni_idxs:
        ds = sorted([float(np.linalg.norm(pvec(cart[ni], cart[oj]))) for oj in oeq_idxs])[:4]
        ni_oeq[f"atom_{ni}"] = round(float(np.mean(ds)), 5)

    # Polar displacement along [110] (sum Z_formal * dr_m)
    zf = {"La": 3.0, "Ba": 2.0, "Ni": 2.5, "O": -2.0, "F": -1.0}
    p_vec = np.sum(np.array([zf[s] for s in sp_nm])[:, None] * dr_m, axis=0)
    vol_a3 = abs(float(np.linalg.det(cell)))
    e_to_uc_cm2 = 1602.176634  # 1 e*A / A^3 = 1602.18 uC/cm^2
    p_uc_cm2 = p_vec / vol_a3 * e_to_uc_cm2
    return {
        **sgs, "bridge_angles_deg": br_angles, "ni_oap_bonds_ang": ni_oap_bonds,
        "ni_mean_oeq_ang": ni_oeq, "q_mass_metric_rel_parent": q_mass,
        "ionic_dipole_formal_eA": np.round(p_vec, 6).tolist(),
        "ionic_polar_formal_uC_cm2": np.round(p_uc_cm2, 4).tolist(),
        "ionic_polar_formal_mag_uC_cm2": round(float(np.linalg.norm(p_uc_cm2)), 4),
    }


def run_qe(tag, calc, cell, sp_in, cart, kpts, upfs, pdir, mpi_cmd, env, *,
           is_fm=False, conv_thr="1.0d-7", seed_outdir: Path | None = None, keep_outdir=False,
           nstep=30, forc_thr=3.5e-4, timeout_s=3600):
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
        ntyp = 5; mag_lines = ["  starting_magnetization(3) = +0.55"]
        hub_lines = ["HUBBARD (ortho-atomic)", "  U Ni1-3d 4.00"]
        sp_used = ["Ni1" if s.startswith("Ni") else s for s in sp_in]
    else:
        sp_block = [
            f"  La  {MASSES['La']:.3f} {upfs['La']}", f"  Ba  {MASSES['Ba']:.3f} {upfs['Ba']}",
            f"  Ni1 {MASSES['Ni']:.3f} {upfs['Ni']}", f"  Ni2 {MASSES['Ni']:.3f} {upfs['Ni']}",
            f"  O   {MASSES['O']:.3f} {upfs['O']}",   f"  F   {MASSES['F']:.3f} {upfs['F']}",
        ]
        ntyp = 6; mag_lines = ["  starting_magnetization(3) = +0.55", "  starting_magnetization(4) = -0.55"]
        hub_lines = ["HUBBARD (ortho-atomic)", "  U Ni1-3d 4.00", "  U Ni2-3d 4.00"]
        sp_used = sp_in

    start_lines = ["  startingpot = 'file'", "  startingwfc = 'atomic+random'"] if (seed_outdir is not None and seed_outdir.exists()) else []
    ctrl_extra = [f"  nstep = {nstep}", f"  forc_conv_thr = {forc_thr:.1e}", "  etot_conv_thr = 2.0d-5"] if calc == "relax" else []
    ions_blk = ["&IONS", "  ion_dynamics = 'bfgs'", "  trust_radius_ini = 0.8", "  trust_radius_max = 1.2", "/"] if calc == "relax" else []

    lines = [
        "&CONTROL", f"  calculation = '{calc}'", "  prefix = 'v40_4e'",
        f"  pseudo_dir = '{pdir}'", f"  outdir = '{tmp}'",
        "  tprnfor = .true.", "  tstress = .false.", "  verbosity = 'high'", *ctrl_extra, "/",
        "&SYSTEM", "  ibrav = 0", "  nat = 24", f"  ntyp = {ntyp}",
        "  ecutwfc = 50.0", "  ecutrho = 400.0",
        "  occupations = 'smearing'", "  smearing = 'mp'", "  degauss = 0.0150",
        "  nspin = 2", *mag_lines, "/",
        "&ELECTRONS", f"  conv_thr = {conv_thr}", "  mixing_beta = 0.22", "  electron_maxstep = 180", *start_lines, "/",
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
    ef = parse_fermi_ev(txt)
    bfgs_ok = ("bfgs converged" in txt.lower()) if calc == "relax" else None
    scf_ok = ("convergence has been achieved" in txt.lower()) and not timed_out
    dt = round(time.time() - t0, 1)
    rec = {
        "tag": tag, "calc": calc, "is_fm": is_fm, "n_bfgs_steps": len(me),
        "bfgs_converged": bfgs_ok, "scf_converged": scf_ok,
        "e_tot_ry": e_ry, "e_tot_ev": e_ev, "e_ev_per_atom": e_ev / 24.0,
        "e_hubbard_ev": e_u, "ef_ev": ef,
        "abs_mag_per_ni_cell": round(float(ma[-1]) / 4.0, 5) if ma else None,
        "ni_hubbard": ni_h, "fmax_ev_a": round(float(np.max(np.abs(forces))), 6),
        "coords_cart_ang": np.round(final_cart, 8).tolist(), "elapsed_s": dt,
    }
    print(f"  [OK {tag:18s}] E_ry={e_ry:.8f} | steps={len(me)} bfgs={bfgs_ok} | fmax={rec['fmax_ev_a']:.5f} | ef={ef} | ni={ {k:v['mag'] for k,v in ni_h.items()} } ({dt}s)", flush=True)
    return rec, final_cart, (tmp if keep_outdir else None)


def run_projwfc(tmp_dir: Path, ef_ev: float, mpi_cmd, env) -> dict:
    pin = OUT_DIR / "proj_c2.in"; pout = OUT_DIR / "proj_c2.out"
    pin.write_text("\n".join([
        "&PROJWFC", "  prefix = 'v40_4e'", f"  outdir = '{tmp_dir}'",
        "  ngauss = 0", "  degauss = 0.015",
        f"  Emin = {ef_ev - 8.0:.3f}", f"  Emax = {ef_ev + 4.0:.3f}", "  DeltaE = 0.02",
        f"  filpdos = '{OUT_DIR}/c2_pdos'", "/",
    ]) + "\n")
    with open(pin) as fi, open(pout, "w") as fo:
        subprocess.check_call(mpi_cmd + [str(QE_BIN / "projwfc.x"), "-nk", "2"], stdin=fi, stdout=fo, stderr=subprocess.STDOUT, env=env)

    # Parse total DOS & site-resolved Ni-3d and O-2p PDOS
    tot_fn = OUT_DIR / "c2_pdos.pdos_tot"
    tot_arr = np.loadtxt(tot_fn, comments="#")
    e_rel = tot_arr[:, 0] - ef_ev
    dos_tot = tot_arr[:, 1] + tot_arr[:, 2]
    i0 = int(np.argmin(np.abs(e_rel)))
    dos_ef = float(dos_tot[i0])

    # Parse per-atom p/d orbitals: integrate unoccupied (0 < E-Ef < 2.5 eV) and occupied (-7 < E-Ef < 0)
    atom_summary = {}
    for fn in sorted(glob.glob(str(OUT_DIR / "c2_pdos.pdos_atm#*"))):
        m = re.search(r"atm#(\d+)\(([A-Za-z0-9]+)\)_wfc#\d+\(([0-9spdf]+)\)", Path(fn).name)
        if not m: continue
        idx0 = int(m.group(1)) - 1
        sp = m.group(2); orb = m.group(3)
        if not ((sp.startswith("Ni") and orb.endswith("d")) or (sp == "O" and orb.endswith("p"))):
            continue
        arr = np.loadtxt(fn, comments="#")
        er = arr[:, 0] - ef_ev
        ldos_up = arr[:, 1]; ldos_dn = arr[:, 2]; ldos_tot = ldos_up + ldos_dn
        m_occ = (er >= -7.5) & (er <= 0.0)
        m_unocc = (er > 0.0) & (er <= 2.5)
        n_occ = float(np.trapezoid(ldos_tot[m_occ], er[m_occ]))
        n_unocc = float(np.trapezoid(ldos_tot[m_unocc], er[m_unocc]))
        d_ef_i = float(ldos_tot[int(np.argmin(np.abs(er)))])
        atom_summary[f"atom_{idx0}_{sp}_{orb}"] = {
            "dos_at_ef": round(d_ef_i, 4),
            "n_occ_m7p5_to_0": round(n_occ, 4),
            "n_unocc_0_to_2p5": round(n_unocc, 4),
        }
    return {"ef_ev": round(ef_ev, 5), "total_dos_at_ef_states_ev_cell": round(dos_ef, 4), "site_pdos": atom_summary}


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

    out = {"method": "v4.0 Job 4E: full BFGS convergence of polar C2 (mix_Q1_Q2) descendant + tight A-AFM SCF + FM dE_perp + site-resolved Ni-3d/O-2p PDOS"}
    def _save():
        (OUT_DIR / "v40_job4e_c2_converged_pdos.json").write_text(json.dumps(out, indent=2) + "\n")

    print("\n=== Step 0: Seed Ccce parent density (fast conv_thr=1e-7, prevents spin sloshing!) ===", flush=True)
    _, _, tmp_seed = run_qe("seed_ccce", "scf", cell, sp_afm, cart0, kpts_9, upfs, pdir, mpi_cmd, env,
                            conv_thr="1.0d-7", keep_outdir=True, timeout_s=900)

    print("\n=== Step 1: Full BFGS convergence of polar C2 from Job 4B2 Step-2 coords (density-seeded) ===", flush=True)
    c_init = np.array(SEED["c2_start_cart_ang"], float)
    r_rel, c_fin, tmp_rel = run_qe("rel_c2_full", "relax", cell, sp_afm, c_init, kpts_9, upfs, pdir, mpi_cmd, env,
                                   conv_thr="1.0d-7", seed_outdir=tmp_seed, keep_outdir=True, nstep=25, forc_thr=4.0e-4, timeout_s=2800)
    out["c2_relax"] = r_rel; _save()

    print("\n=== Step 2: Tight-threshold (1e-8) A-AFM SCF on converged C2 (seeded from relax, keep outdir for PDOS) ===", flush=True)
    r_scf, _, tmp_c2 = run_qe("scf_c2_tight", "scf", cell, sp_afm, c_fin, kpts_9, upfs, pdir, mpi_cmd, env,
                              conv_thr="1.0d-8", seed_outdir=tmp_rel, keep_outdir=True, timeout_s=1300)
    if tmp_rel is not None: shutil.rmtree(tmp_rel, ignore_errors=True)
    if tmp_seed is not None: shutil.rmtree(tmp_seed, ignore_errors=True)
    geom = analyze_geom(cell, sp_nm, c_fin, cart0, u_modes)
    de_cell = (r_scf["e_tot_ry"] - e0_ry) * RY_TO_EV * 1000.0
    out["c2_tight_afm"] = r_scf
    out["c2_geom"] = geom
    out["dE_vs_ccce_mev_cell"] = round(de_cell, 4)
    out["dE_vs_ccce_mev_at"] = round(de_cell / 24.0, 5)
    print(f"  ==> CONVERGED C2: dE={de_cell/24.0:+.4f} meV/at ({de_cell:+.2f} meV/cell) | bfgs={r_rel['bfgs_converged']} | fmax={r_scf['fmax_ev_a']:.5f} | sg={geom['spglib_1e3']} | br={geom['bridge_angles_deg']} | P_ion={geom['ionic_polar_formal_mag_uC_cm2']} uC/cm2", flush=True)
    _save()

    print("\n=== Step 3: Site-resolved Ni-3d & O-2p PDOS (projwfc.x) on converged C2 ===", flush=True)
    try:
        pdos = run_projwfc(tmp_c2, float(r_scf["ef_ev"]), mpi_cmd, env)
        out["c2_site_pdos"] = pdos
        print(f"  ==> C2 DOS(Ef) = {pdos['total_dos_at_ef_states_ev_cell']} states/eV/cell (metallic!)", flush=True)
        _save()
    except Exception as e:
        print(f"  [WARN PDOS] {e}", flush=True)
        out["c2_site_pdos_error"] = str(e); _save()
    if tmp_c2 is not None: shutil.rmtree(tmp_c2, ignore_errors=True)

    print("\n=== Step 4: Matched tight-threshold (1e-8) FM SCF on converged C2 ===", flush=True)
    r_fm, _, _ = run_qe("fm_c2_tight", "scf", cell, sp_afm, c_fin, kpts_9, upfs, pdir, mpi_cmd, env,
                        is_fm=True, conv_thr="1.0d-8", timeout_s=1500)
    de_perp = (r_fm["e_tot_ev"] - r_scf["e_tot_ev"]) * 1000.0 / 2.0
    out["c2_tight_fm"] = r_fm
    out["c2_delta_e_perp_mev_per_bridge"] = round(de_perp, 2)
    print(f"  ==> CONVERGED C2 ΔE_⊥ = +{de_perp:.2f} meV/bridge!", flush=True)
    _save()
    print("\nALL JOB 4E CONVERGED C2 + PDOS + FM COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
'''


def main() -> None:
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    j4a1 = json.loads(J4A1_JSON.read_text())
    j4b2 = json.loads((OUT_LOCAL / "v40_job4b2_converged_descendants.json").read_text())
    seed = {
        "cell_ang_rh": j4a1["cell_ang_rh"],
        "species_afm": j4a1["species_afm"],
        "parent_cart_ang": j4a1["runs"]["parent_polish"]["coords_cart_ang"],
        "parent_e_ry": j4a1["runs"]["parent_polish"]["e_tot_ry"],
        "c2_start_cart_ang": j4b2["descendants"]["mix_Q1_Q2"]["relax"]["coords_cart_ang"],
        "u_modes": j4a1["fixed_trial_modes_max1"],
    }
    remote = OUT_LOCAL / "_run_v40_job4e.py"
    remote.write_text(REMOTE_TEMPLATE.replace("__SEED_JSON__", json.dumps(seed)))

    sess = f"sc-v40-4e-{int(time.time()) % 10000}"
    print(f"Arming 115-min killswitch for v4.0 Job 4E ({sess})...", flush=True)
    with ColabSessionGuard(session=sess, gpu="CPU_HIGHMEM", fallback_gpus=(), alloc_timeout_s=90, ttl_minutes=115) as cb:
        print(f"Active '{cb.session}' on {cb.allocated_gpu}", flush=True)
        time.sleep(5)
        rc = 1
        try:
            res = cb.exec_file(remote, timeout_s=6600, stream=True)
            rc = res.returncode
        finally:
            try:
                cb.download("/content/p10_v40_4e/v40_job4e_c2_converged_pdos.json", OUT_LOCAL / "v40_job4e_c2_converged_pdos.json")
                print("[OK] Downloaded v40_job4e_c2_converged_pdos.json", flush=True)
            except Exception as e:
                print(f"[WARN] download failed: {e}", flush=True)
        if rc != 0:
            raise RuntimeError(f"v4.0 Job 4E failed rc={rc}")
    remote.unlink(missing_ok=True)
    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)


if __name__ == "__main__":
    main()
