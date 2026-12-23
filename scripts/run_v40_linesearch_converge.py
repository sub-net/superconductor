"""Colab L4/CPU_HIGHMEM v4.0 Stage-2 line-search + full BFGS convergence runner (ttl=115 min):
Overcomes QE's stiff default BFGS Hessian along the soft Q2 octahedral-tilt valley by:
  1. Evaluating 2-4 density-seeded SCF+force points along the exact prior BFGS descent vector
     dr = c_curr - c_prev (which preserves exact C2 / C2/c / C222 symmetry),
  2. Stopping immediately once the projected force F(alpha).dr crosses zero (or extrapolating
     the secant root alpha* = alpha_2 - f_2 * (alpha_2 - alpha_1) / (f_2 - f_1)),
  3. Jumping directly to c(alpha*) and running QE BFGS to forc_conv_thr = 3.0d-4 Ry/au
     (0.00771 eV/A), followed by tight conv_thr = 1.0d-8 matched A-AFM SCF
     (plus tight FM SCF and projwfc.x PDOS for C2).

Usage:
  PYTHONPATH=src python3 -u scripts/run_v40_linesearch_converge.py --target c2
  PYTHONPATH=src python3 -u scripts/run_v40_linesearch_converge.py --target c2c
  PYTHONPATH=src python3 -u scripts/run_v40_linesearch_converge.py --target c222

Writes:
  - results/phase10_v4_out/v40_job4g2_c2_converged.json
  - results/phase10_v4_out/v40_job4h2_c2c_converged.json
  - results/phase10_v4_out/v40_job4i2_c222_converged.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary

OUT_LOCAL = Path("results/phase10_v4_out")
J4A1_JSON = OUT_LOCAL / "v40_job4a1_matched_curvature.json"

TARGET_SPECS = {
    "c2": {
        "job_id": "4g2",
        "out_name": "v40_job4g2_c2_converged.json",
        "alphas": [],
        "direct_alpha": 4.0,
        "max_alpha": 16.0,
        "need_parent_seed": True,
        "do_fm_pdos": True,
        "desc": "Direct jump to alpha=4.0 (verified E=-109.5 meV/cell) + full BFGS convergence (<0.008 eV/A) of polar C2 + tight AFM/FM SCF + projwfc PDOS",
    },
    "c2c": {
        "job_id": "4h2",
        "out_name": "v40_job4h2_c2c_converged.json",
        "alphas": [],
        "direct_alpha": 0.33,
        "max_alpha": 2.0,
        "need_parent_seed": False,
        "do_fm_pdos": False,
        "desc": "Parabolic jump (alpha=0.33, bracketed by E(alpha=2)=+9.7 meV/cell) + full BFGS convergence (<0.008 eV/A) of centrosymmetric C2/c + tight AFM SCF",
    },
    "c222": {
        "job_id": "4i2",
        "out_name": "v40_job4i2_c222_converged.json",
        "alphas": [],
        "direct_alpha": 0.55,
        "max_alpha": 1.0,
        "need_parent_seed": False,
        "do_fm_pdos": False,
        "desc": "Newton jump (alpha=0.55) + full BFGS convergence (<0.008 eV/A) of pure-Q1 C222 + tight AFM SCF",
    },
}

REMOTE_TEMPLATE = r'''
from __future__ import annotations
import glob, json, math, os, re, resource, shutil, subprocess, sys, threading, time, urllib.request
from pathlib import Path
import numpy as np

SEED = json.loads("""__SEED_JSON__""")
TARGET = SEED["target"]
OUT_NAME = SEED["out_name"]
DO_FM_PDOS = bool(SEED["do_fm_pdos"])
NEED_PARENT_SEED = bool(SEED["need_parent_seed"])
OUT_DIR = Path(f"/content/p10_v40_ls_{TARGET}")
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
    m = re.findall(r"the Fermi energy is\s+([-0-9.]+)\s+ev", txt)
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
    q_mass = {
        f"Q{j}_ang": round(float(np.sum(masses[:, None] * u_modes[j] * dr_m) / np.sum(masses[:, None] * u_modes[j] ** 2)), 7)
        for j in range(6)
    }

    oap_idxs = [1, 13]
    ni_idxs = [i for i, s in enumerate(sp_nm) if s == "Ni"]
    oeq_idxs = [i for i, s in enumerate(sp_nm) if s == "O" and i not in oap_idxs]
    f_idxs = [i for i, s in enumerate(sp_nm) if s == "F"]

    def pvec(a, b):
        d = (b - a) @ inv_cell; d -= np.round(d); return d @ cell

    br_angles = []
    for oi in oap_idxs:
        dists = sorted([(float(np.linalg.norm(pvec(cart[oi], cart[ni]))), ni) for ni in ni_idxs])
        v1 = pvec(cart[oi], cart[dists[0][1]]); v2 = pvec(cart[oi], cart[dists[1][1]])
        cang = np.clip(float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))), -1.0, 1.0)
        br_angles.append(round(math.degrees(math.acos(cang)), 3))

    ni_oeq = {
        f"atom_{ni}": round(float(np.mean(sorted([float(np.linalg.norm(pvec(cart[ni], cart[oj]))) for oj in oeq_idxs])[:4])), 5)
        for ni in ni_idxs
    }
    ni_oap = {
        f"atom_{ni}": round(float(min(np.linalg.norm(pvec(cart[ni], cart[oi])) for oi in oap_idxs)), 5)
        for ni in ni_idxs
    }
    ni_f = {
        f"atom_{ni}": round(float(min(np.linalg.norm(pvec(cart[ni], cart[fi])) for fi in f_idxs)), 5)
        for ni in ni_idxs
    }

    q_formal = {"La": 3.0, "Ba": 2.0, "Ni": 2.5, "O": -2.0, "F": -1.0}
    vol_a3 = abs(float(np.linalg.det(cell)))
    p_vec = np.sum(np.array([q_formal[s] for s in sp_nm])[:, None] * dr_m, axis=0)
    p_uc_cm2 = float(np.linalg.norm(p_vec) / vol_a3 * 1602.176634)

    return {
        **sgs,
        "bridge_angles_deg": br_angles,
        "ni_mean_oeq_ang": ni_oeq,
        "ni_oap_ang": ni_oap,
        "ni_f_ang": ni_f,
        "formal_dipole_uC_cm2": round(p_uc_cm2, 5),
        "formal_dipole_vec_e_ang": np.round(p_vec, 6).tolist(),
        "q_mass_metric_rel_parent": q_mass,
    }


def run_qe(tag, calc, cell, sp_in, cart, kpts, upfs, pdir, mpi_cmd, nk, env, *,
           is_fm=False, conv_thr="1.0d-7", seed_outdir: Path | None = None,
           keep_outdir: bool = False, nstep=45, forc_thr=3.0e-4, timeout_s=3400):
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
    ctrl_extra = [f"  nstep = {nstep}", f"  forc_conv_thr = {forc_thr:.1e}", "  etot_conv_thr = 1.0d-5"] if calc == "relax" else []
    ions_blk = [
        "&IONS",
        "  ion_dynamics = 'bfgs'",
        "  bfgs_ndim = 3",
        "  pot_extrapolation = 'second_order'",
        "  wfc_extrapolation = 'second_order'",
        "  trust_radius_ini = 0.60",
        "  trust_radius_max = 1.20",
        "/",
    ] if calc == "relax" else []

    lines = [
        "&CONTROL", f"  calculation = '{calc}'", f"  prefix = 'v40_{TARGET}'",
        f"  pseudo_dir = '{pdir}'", f"  outdir = '{tmp}'",
        "  tprnfor = .true.", "  tstress = .false.", "  verbosity = 'high'", *ctrl_extra, "/",
        "&SYSTEM", "  ibrav = 0", "  nat = 24", f"  ntyp = {ntyp}",
        "  ecutwfc = 50.0", "  ecutrho = 400.0",
        "  occupations = 'smearing'", "  smearing = 'mp'", "  degauss = 0.0150",
        "  nspin = 2", *mag_lines, "/",
        "&ELECTRONS", f"  conv_thr = {conv_thr}", "  mixing_beta = 0.25", "  electron_maxstep = 180", *start_lines, "/",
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
            proc = subprocess.Popen(mpi_cmd + [str(QE_BIN / "pw.x"), "-nk", str(nk)], stdin=fi, stdout=fo, stderr=subprocess.STDOUT, env=env)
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
    nsym_m = re.findall(r"(\d+)\s+Sym\.\s+Ops\.", txt)
    nsym = int(nsym_m[-1]) if nsym_m else None
    dt = round(time.time() - t0, 1)
    rec = {
        "tag": tag, "calc": calc, "is_fm": is_fm, "n_qe_symops": nsym,
        "n_bfgs_steps": len(me), "bfgs_converged": bfgs_ok, "scf_converged": scf_ok,
        "e_tot_ry": e_ry, "e_tot_ev": e_ev, "e_ev_per_atom": e_ev / 24.0,
        "e_hubbard_ev": e_u, "ef_ev": ef,
        "abs_mag_per_ni_cell": round(float(ma[-1]) / 4.0, 5) if ma else None,
        "ni_hubbard": ni_h, "fmax_ev_a": round(float(np.max(np.abs(forces))), 6),
        "coords_cart_ang": np.round(final_cart, 8).tolist(), "elapsed_s": dt,
    }
    print(f"  [OK {tag:18s}] E_ry={e_ry:.8f} | steps={len(me)} bfgs={bfgs_ok} | fmax={rec['fmax_ev_a']:.5f} | sym={nsym} ({dt}s)", flush=True)
    return rec, final_cart, forces, (tmp if keep_outdir else None)


def run_projwfc(tmp_dir: Path, ef_ev: float, mpi_cmd, nk: int, env) -> dict:
    pin = OUT_DIR / "proj.in"; pout = OUT_DIR / "proj.out"
    pin.write_text("\n".join([
        "&PROJWFC", f"  prefix = 'v40_{TARGET}'", f"  outdir = '{tmp_dir}'",
        "  ngauss = 0", "  degauss = 0.015",
        f"  Emin = {ef_ev - 8.0:.3f}", f"  Emax = {ef_ev + 4.0:.3f}", "  DeltaE = 0.02",
        f"  filpdos = '{OUT_DIR}/pdos'", "/",
    ]) + "\n")
    with open(pin) as fi, open(pout, "w") as fo:
        subprocess.check_call(mpi_cmd + [str(QE_BIN / "projwfc.x"), "-nk", str(nk)], stdin=fi, stdout=fo, stderr=subprocess.STDOUT, env=env)

    tot_arr = np.loadtxt(OUT_DIR / "pdos.pdos_tot", comments="#")
    e_rel = tot_arr[:, 0] - ef_ev
    dos_tot = tot_arr[:, 1] + tot_arr[:, 2]
    i0 = int(np.argmin(np.abs(e_rel)))
    dos_ef = float(dos_tot[i0])

    _trap = getattr(np, "trapezoid", getattr(np, "trapz", None))
    atom_summary = {}
    for fn in sorted(glob.glob(str(OUT_DIR / "pdos.pdos_atm#*"))):
        m = re.search(r"atm#(\d+)\(([A-Za-z0-9]+)\)_wfc#\d+\(([0-9spdf]+)\)", Path(fn).name)
        if not m: continue
        idx0 = int(m.group(1)) - 1
        sp = m.group(2); orb = m.group(3)
        if not ((sp.startswith("Ni") and orb.endswith("d")) or (sp == "O" and orb.endswith("p"))):
            continue
        arr = np.loadtxt(fn, comments="#")
        er = arr[:, 0] - ef_ev
        ldos_tot = arr[:, 1] + arr[:, 2]
        m_unocc = (er >= 0.0) & (er <= 2.5)
        m_occ = (er >= -7.0) & (er <= 0.0)
        unocc_int = float(_trap(ldos_tot[m_unocc], er[m_unocc]))
        occ_int = float(_trap(ldos_tot[m_occ], er[m_occ]))
        ef_val = float(ldos_tot[int(np.argmin(np.abs(er)))])
        atom_summary[f"atom_{idx0}_{sp}_{orb}"] = {
            "ef_dos": round(ef_val, 5),
            "unocc_0_2p5_ev": round(unocc_int, 5),
            "occ_m7_0_ev": round(occ_int, 5),
        }
    return {
        "ef_ev": round(ef_ev, 5),
        "dos_at_ef_states_per_ev_cell": round(dos_ef, 5),
        "dos_at_ef_states_per_ev_fu": round(dos_ef / 2.0, 5),
        "atom_pdos": atom_summary,
    }


def main():
    t_global = time.time()
    resource.setrlimit(resource.RLIMIT_STACK, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ensure_tools()
    pdir = OUT_DIR / "upfs"; upfs = ensure_upfs(pdir)
    ncpu = os.cpu_count() or 8
    if ncpu >= 18:
        nk, nranks = 9, 18
    elif ncpu >= 6:
        nk = 3
        nranks = (ncpu // 3) * 3
    else:
        nk, nranks = 1, ncpu
    print(f"=== Runtime: target={TARGET} | ncpu={ncpu} | mpirun -np {nranks} pw.x -nk {nk} ===", flush=True)
    mpi_cmd = ["mpirun", "--allow-run-as-root", "--oversubscribe", "-np", str(nranks)]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OMPI_MCA_btl_vader_single_copy_mechanism="none")

    cell = np.array(SEED["cell_ang_rh"], float)
    sp_afm = SEED["species_afm"]
    sp_nm = [re.sub(r"\d+$", "", s) for s in sp_afm]
    cart0 = np.array(SEED["parent_cart_ang"], float)
    e0_ry = float(SEED["parent_e_ry"])
    c_base = np.array(SEED["base_cart_ang"], float)
    dr_vec = np.array(SEED["dr_vec_ang"], float)
    dr_norm = float(np.linalg.norm(dr_vec))
    dr_hat = dr_vec / max(dr_norm, 1e-12)
    u_modes = {int(str(k).split("_")[-1]): np.array(v, float) for k, v in SEED["u_modes"].items()}
    kpts_9 = ccce_sheared_kmesh_9()

    out = {"method": SEED["desc"], "target": TARGET, "ncpu": ncpu, "nranks": nranks, "nk": nk, "line_search": []}
    def _save():
        (OUT_DIR / OUT_NAME).write_text(json.dumps(out, indent=2) + "\n")

    seed_tmp: Path | None = None
    if NEED_PARENT_SEED:
        print("\n=== Step 0: Parent Ccce SCF density seed (prevents spin sloshing in C2) ===", flush=True)
        r_par, _, _, seed_tmp = run_qe("parent_seed", "scf", cell, sp_afm, cart0, kpts_9, upfs, pdir, mpi_cmd, nk, env,
                                       conv_thr="1.0d-7", keep_outdir=True, timeout_s=1500)
        out["parent_ccce_seed"] = r_par; _save()

    alphas = list(SEED["alphas"])
    if alphas:
        print(f"\n=== Step 1: Adaptive line search along exact descent vector (alphas={alphas}) ===", flush=True)
        ls_pts = []
        best_tmp = seed_tmp
        for a in alphas:
            c_try = c_base + a * dr_vec
            r_try, _, f_try, tmp_try = run_qe(f"ls_a{a:.1f}", "scf", cell, sp_afm, c_try, kpts_9, upfs, pdir, mpi_cmd, nk, env,
                                              conv_thr="1.0d-7", seed_outdir=best_tmp, keep_outdir=True, timeout_s=900)
            f_proj = float(np.sum(f_try * dr_hat))
            de_mev = (r_try["e_tot_ry"] - e0_ry) * RY_TO_EV * 1000.0
            print(f"  [LS alpha={a:4.1f}] dE={de_mev:+.2f} meV/cell | fmax={r_try['fmax_ev_a']:.5f} | F.dr_hat={f_proj:+.5f} eV/A | ni={ {k:v['mag'] for k,v in r_try['ni_hubbard'].items()} }", flush=True)
            ls_pts.append({"alpha": a, "dE_mev_cell": round(de_mev, 4), "fmax_ev_a": r_try["fmax_ev_a"],
                           "f_proj_ev_a": round(f_proj, 6), "e_tot_ry": r_try["e_tot_ry"], "ni_hubbard": r_try["ni_hubbard"]})
            out["line_search"] = ls_pts; _save()
            # Keep latest tmp as density seed for next alpha (delete older tmp)
            if best_tmp is not None and best_tmp != tmp_try:
                shutil.rmtree(best_tmp, ignore_errors=True)
            best_tmp = tmp_try
            if f_proj <= 0.0:
                print(f"  --> Crossed zero-force minimum at alpha={a} (F.dr_hat={f_proj:+.5f} <= 0)!", flush=True)
                break

        # Compute optimal jump alpha_star
        if len(ls_pts) >= 2:
            p1, p2 = ls_pts[-2], ls_pts[-1]
            f1, f2 = p1["f_proj_ev_a"], p2["f_proj_ev_a"]
            if abs(f2 - f1) > 1e-6 and (f2 - f1) < 0.0:
                a_star = p2["alpha"] - f2 * (p2["alpha"] - p1["alpha"]) / (f2 - f1)
            else:
                a_star = min(ls_pts, key=lambda x: x["dE_mev_cell"])["alpha"]
        else:
            # First point already crossed <= 0! Bracket between 0 (positive) and ls_pts[0]
            a1, f1 = ls_pts[0]["alpha"], ls_pts[0]["f_proj_ev_a"]
            f0_est = max(0.05, abs(f1))
            a_star = a1 * f0_est / (f0_est - f1)
        a_star = float(np.clip(a_star, 0.0, float(SEED["max_alpha"])))
        out["alpha_star"] = round(a_star, 4)
        c_jump = c_base + a_star * dr_vec
        print(f"  ==> Jumping directly to alpha* = {a_star:.3f}!", flush=True)
        seed_tmp = best_tmp
    else:
        a_star = float(SEED.get("direct_alpha", 0.0))
        out["alpha_star"] = a_star
        c_jump = c_base + a_star * dr_vec
        print(f"\n=== Direct Newton jump to alpha* = {a_star:.3f} ===", flush=True)

    # Budget remaining time safely: reserve 1500s for tight AFM (+ FM + PDOS for C2)
    reserve_s = 2000 if DO_FM_PDOS else 1100
    rem_relax_s = max(1200, int(6200 - (time.time() - t_global) - reserve_s))
    print(f"\n=== Step 2: Full BFGS convergence of {TARGET} from alpha*={a_star:.3f} (budget={rem_relax_s}s) ===", flush=True)
    r_rel, c_fin, _, tmp_rel = run_qe(f"rel_{TARGET}", "relax", cell, sp_afm, c_jump, kpts_9, upfs, pdir, mpi_cmd, nk, env,
                                      conv_thr="1.0d-7", seed_outdir=seed_tmp, keep_outdir=True,
                                      nstep=45, forc_thr=3.0e-4, timeout_s=rem_relax_s)
    if seed_tmp is not None: shutil.rmtree(seed_tmp, ignore_errors=True)
    out["relax"] = r_rel; _save()

    print(f"\n=== Step 3: Tight conv_thr=1.0d-8 matched A-AFM SCF on converged {TARGET} ===", flush=True)
    r_afm, _, _, tmp_afm = run_qe(f"scf_{TARGET}_afm", "scf", cell, sp_afm, c_fin, kpts_9, upfs, pdir, mpi_cmd, nk, env,
                                  conv_thr="1.0d-8", seed_outdir=tmp_rel, keep_outdir=DO_FM_PDOS, timeout_s=1400)
    if tmp_rel is not None: shutil.rmtree(tmp_rel, ignore_errors=True)
    geom = analyze_geom(cell, sp_nm, c_fin, cart0, u_modes)
    de_cell = (r_afm["e_tot_ry"] - e0_ry) * RY_TO_EV * 1000.0
    out["tight_afm"] = r_afm
    out["geom"] = geom
    out["dE_vs_ccce_mev_cell"] = round(de_cell, 4)
    out["dE_vs_ccce_mev_at"] = round(de_cell / 24.0, 5)
    print(f"  ==> CONVERGED {TARGET}: dE={de_cell:+.2f} meV/cell ({de_cell/24.0:+.4f} meV/at) | bfgs={r_rel['bfgs_converged']} | fmax={r_afm['fmax_ev_a']:.5f} | sg={geom['spglib_1e3']} | br={geom['bridge_angles_deg']}", flush=True)
    _save()

    if DO_FM_PDOS:
        print("\n=== Step 4: projwfc.x PDOS on converged C2 ===", flush=True)
        pdos = run_projwfc(tmp_afm, float(r_afm["ef_ev"]), mpi_cmd, nk, env)
        if tmp_afm is not None: shutil.rmtree(tmp_afm, ignore_errors=True)
        out["pdos"] = pdos
        print(f"  ==> C2 DOS(Ef) = {pdos['dos_at_ef_states_per_ev_cell']} states/eV/cell", flush=True)
        _save()

        print("\n=== Step 5: Tight conv_thr=1.0d-8 FM SCF on converged C2 (Delta E_perp) ===", flush=True)
        r_fm, _, _, _ = run_qe(f"scf_{TARGET}_fm", "scf", cell, sp_afm, c_fin, kpts_9, upfs, pdir, mpi_cmd, nk, env,
                               is_fm=True, conv_thr="1.0d-8", timeout_s=1100)
        de_perp = (r_fm["e_tot_ry"] - r_afm["e_tot_ry"]) * RY_TO_EV * 1000.0 / 2.0
        out["tight_fm"] = r_fm
        out["delta_e_perp_mev_per_bridge"] = round(de_perp, 4)
        print(f"  ==> Converged C2 Delta E_perp = {de_perp:+.2f} meV/bridge", flush=True)
        _save()

    print(f"\nALL STAGE-2 JOB {TARGET.upper()} COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
'''


def load_pair(target: str, cell: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    inv_cell = np.linalg.inv(cell)
    if target == "c2":
        c_prev = np.array(json.loads((OUT_LOCAL / "v40_job4e_c2_converged_pdos.json").read_text())["c2_relax"]["coords_cart_ang"], float)
        c_curr = np.array(json.loads((OUT_LOCAL / "v40_job4g_c2_full_conv.json").read_text())["relax"]["coords_cart_ang"], float)
    elif target == "c2c":
        c_prev = np.array(json.loads((OUT_LOCAL / "v40_job4f_pure_q2_converged.json").read_text())["pure_q2_relax"]["coords_cart_ang"], float)
        c_curr = np.array(json.loads((OUT_LOCAL / "v40_job4h_c2c_full_conv.json").read_text())["relax"]["coords_cart_ang"], float)
    elif target == "c222":
        c_prev = np.array(json.loads((OUT_LOCAL / "v40_job4b2_converged_descendants.json").read_text())["descendants"]["pure_Q1"]["relax"]["coords_cart_ang"], float)
        c_curr = np.array(json.loads((OUT_LOCAL / "v40_job4i_c222_full_conv.json").read_text())["relax"]["coords_cart_ang"], float)
    else:
        raise ValueError(target)
    df = (c_curr - c_prev) @ inv_cell
    df -= np.round(df)
    dr = df @ cell
    return c_curr, dr


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage-2 line-search + full BFGS convergence for C2, C2/c, C222.")
    ap.add_argument("--target", choices=("c2", "c2c", "c222"), required=True)
    ap.add_argument("--gpu", default="L4", help="Primary Colab machine shape (default L4, fallback CPU_HIGHMEM)")
    args = ap.parse_args()

    spec = TARGET_SPECS[args.target]
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    j4a1 = json.loads(J4A1_JSON.read_text())
    cell = np.array(j4a1["cell_ang_rh"], float)
    c_base, dr_vec = load_pair(args.target, cell)
    seed = {
        "target": args.target,
        "out_name": spec["out_name"],
        "desc": spec["desc"],
        "alphas": spec["alphas"],
        "direct_alpha": spec.get("direct_alpha", 0.0),
        "max_alpha": spec["max_alpha"],
        "need_parent_seed": spec["need_parent_seed"],
        "do_fm_pdos": spec["do_fm_pdos"],
        "cell_ang_rh": j4a1["cell_ang_rh"],
        "species_afm": j4a1["species_afm"],
        "parent_cart_ang": j4a1["runs"]["parent_polish"]["coords_cart_ang"],
        "parent_e_ry": j4a1["runs"]["parent_polish"]["e_tot_ry"],
        "base_cart_ang": np.round(c_base, 8).tolist(),
        "dr_vec_ang": np.round(dr_vec, 8).tolist(),
        "u_modes": j4a1["fixed_trial_modes_max1"],
    }

    remote = OUT_LOCAL / f"_run_v40_ls_{args.target}.py"
    remote.write_text(REMOTE_TEMPLATE.replace("__SEED_JSON__", json.dumps(seed)))

    sess = f"sc-v40-{spec['job_id']}-{int(time.time()) % 10000}"
    print(f"Arming 115-min killswitch for v4.0 Stage-2 Job {spec['job_id'].upper()} ({args.target}, {sess})...", flush=True)
    fallbacks = ("CPU_HIGHMEM",) if args.gpu != "CPU_HIGHMEM" else ()
    with ColabSessionGuard(session=sess, gpu=args.gpu, fallback_gpus=fallbacks, alloc_timeout_s=75, ttl_minutes=115) as cb:
        print(f"Active '{cb.session}' on {cb.allocated_gpu}", flush=True)
        time.sleep(5)
        rc = 1
        try:
            res = cb.exec_file(remote, timeout_s=6500, stream=True)
            rc = res.returncode
        finally:
            try:
                cb.download(f"/content/p10_v40_ls_{args.target}/{spec['out_name']}", OUT_LOCAL / spec["out_name"])
                print(f"[OK] Downloaded {spec['out_name']}", flush=True)
            except Exception as e:
                print(f"[WARN] download failed: {e}", flush=True)
        if rc != 0:
            raise RuntimeError(f"v4.0 Stage-2 Job {spec['job_id']} ({args.target}) failed rc={rc}")
    remote.unlink(missing_ok=True)
    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)


if __name__ == "__main__":
    main()
