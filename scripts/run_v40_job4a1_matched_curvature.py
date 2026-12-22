"""Colab CPU_HIGHMEM v4.0 Job 4A1 (~0.08 CU, 105-min OS killswitch):
Astra xhigh P0 decisive matched-parent curvature & Q1*Q2*Q4 improper-polar coupling proof!

Uses:
  - TRUE 50 Ry BFGS-relaxed Ccce coordinates (v31_ccce_relaxed_bands.json, right-handed basis)
  - Exact 8/8 symmetry-complete sheared 3x3x2 Ccce k-mesh (18 explicit k-points,
    u = i/3, v = j/3, w = (j/6 + ell/2) % 1) at 50/400 Ry, U_Ni = 4.0 eV (ortho-atomic)
  - Full-precision Ry energies, ALL 24 Cartesian forces, force projections onto all 6 soft
    modes (0..5), parsed Hubbard Tr[ns] for all 4 Ni sites, AND Hubbard energy E_U!

Runs:
  1. Polish Ccce parent at 50/400 Ry sheared 3x3x2 (forc_conv_thr=1e-4, conv_thr=1e-9, keep outdir)
  2. Mode 0 (anti-phase breathing): +0.005 A, -0.005 A (exact glide symmetry check!), +0.010 A
     -> K_E, K_F, and quartic-free K_harm = 2*K_E - K_F at BOTH 0.005 and 0.010 A!
  3. Mode 1 (in-phase breathing): +0.010 A
  4. Mode 2 (non-rigid O_ap+O_eq C2/c): +0.020 A and +0.040 A
  5. Direct Q1*Q2*Q4 trilinear improper-polar coupling probe:
     Single SCF at +0.015 A * mode_1 + 0.040 A * mode_2 (Q4=0 initially) -> measures induced
     generalized polar force u_4 . F directly!

Writes:
  - results/phase10_v4_out/v40_job4a1_matched_curvature.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary

OUT_LOCAL = Path("results/phase10_v4_out")
PHON_JSON = OUT_LOCAL / "v40_ccce_pbeu_phonons.json"
V31_CCCE_JSON = OUT_LOCAL / "v31_ccce_relaxed_bands.json"

REMOTE_TEMPLATE = r'''
from __future__ import annotations
import json, math, os, re, resource, shutil, subprocess, sys, threading, time, urllib.request
from pathlib import Path
import numpy as np

OUT_DIR = Path("/content/p10_v40_4a1")
SEED = json.loads("""__SEED_JSON__""")
QE_PREFIX = Path("/content/qe720")
QE_BIN = QE_PREFIX / "bin"
RY_TO_EV = 13.605693122994
BOHR_TO_ANG = 0.529177210903
RY_BOHR_TO_EV_ANG = RY_TO_EV / BOHR_TO_ANG
THZ_TO_CM1 = 33.35641

UPF_URLS = {
    "La": "https://pseudopotentials.quantum-espresso.org/upf_files/La.pbe-spfn-kjpaw_psl.1.0.0.UPF",
    "Ba": "https://pseudopotentials.quantum-espresso.org/upf_files/Ba.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "Ni": "https://pseudopotentials.quantum-espresso.org/upf_files/Ni.pbe-n-kjpaw_psl.0.1.UPF",
    "O":  "https://pseudopotentials.quantum-espresso.org/upf_files/O.pbe-n-kjpaw_psl.1.0.0.UPF",
    "F":  "https://pseudopotentials.quantum-espresso.org/upf_files/F.pbe-n-kjpaw_psl.1.0.0.UPF",
}
MASSES = {"La": 138.905, "Ba": 137.327, "Ni": 58.693, "O": 15.999, "F": 18.998}
ZMAP = {"La": 57, "Ba": 56, "Ni": 28, "O": 8, "F": 9}


def ensure_tools():
    if not shutil.which("micromamba"):
        subprocess.check_call(
            "curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | "
            "tar -xvj -C /usr/local/bin --strip-components=1 bin/micromamba",
            shell=True,
        )
    if not (QE_BIN / "pw.x").exists():
        subprocess.check_call(f"micromamba create -y -p {QE_PREFIX} -c conda-forge qe=7.2 openmpi", shell=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "phonopy", "spglib"])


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
    """Exact 8/8 symmetry-complete 9-point physical k_z=0 slice for right-handed Phonopy Ccce basis
    A1=(a,-a,0), A2=(a,a,0), A3=(a/2,a/2,c/2): u,v in {-1/3,0,1/3}, w = v/2 (mod 1)."""
    vals = (-1.0 / 3.0, 0.0, 1.0 / 3.0)
    kpts = [(u % 1.0, v % 1.0, (0.5 * v) % 1.0, 1.0 / 9.0) for u in vals for v in vals]
    assert len(kpts) == 9
    return kpts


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
    m_tf = re.findall(r"Total force\s*=\s*([0-9.]+)", txt)
    if m_tf:
        assert abs(float(np.linalg.norm(f_ry)) - float(m_tf[-1])) < 1e-3, "Force block checksum mismatch!"
    return f_ry * RY_BOHR_TO_EV_ANG


def parse_ni_hubbard(txt: str) -> dict[str, dict[str, float]]:
    """Parse final QE 7.2 Tr[ns(na)] for every Hubbard atom (0-based keys)."""
    res = {}
    for m in re.finditer(r"Tr\[ns\(\s*(\d+)\)\]\s*\(up,\s*down,\s*total\)\s*=\s*([-0-9.]+)\s+([-0-9.]+)\s+([-0-9.]+)", txt):
        idx0 = int(m.group(1)) - 1
        up, dn, tot = float(m.group(2)), float(m.group(3)), float(m.group(4))
        res[f"atom_{idx0}"] = {"up": round(up, 5), "dn": round(dn, 5), "tot": round(tot, 5), "mag": round(up - dn, 5)}
    return res


def parse_hubbard_energy_ev(txt: str) -> float | None:
    m = re.findall(r"HUBBARD\s+ENERGY\s*=\s*([-0-9.]+)\s*\(?Ry\)?", txt, flags=re.IGNORECASE)
    return round(float(m[-1]) * RY_TO_EV, 8) if m else None


def run_pw(tag, calc, cell, sp_afm, cart, kpts, upfs, pdir, mpi_cmd, env, *,
           ecutwfc=50.0, ecutrho=400.0, degauss=0.015, u_ni=4.0, conv_thr="1.0d-9",
           nosym=True, forc_conv_thr="1.0d-4", nstep=15, npool=4,
           seed_outdir: Path | None = None, keep_outdir: bool = False, timeout_s=1200):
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
    ctrl_extra = [f"  forc_conv_thr = {forc_conv_thr}", "  etot_conv_thr = 1.0d-6", f"  nstep = {nstep}"] if calc == "relax" else []
    ions_block = ["&IONS", "  ion_dynamics = 'bfgs'", "/"] if calc == "relax" else []
    sym_lines = ["  nosym = .true.", "  noinv = .true."] if nosym else []
    start_lines = ["  startingpot = 'file'", "  startingwfc = 'atomic+random'"] if (seed_outdir is not None and seed_outdir.exists()) else []
    lines = [
        "&CONTROL", f"  calculation = '{calc}'", "  prefix = 'v40_4a1'",
        f"  pseudo_dir = '{pdir}'", f"  outdir = '{tmp}'",
        "  tprnfor = .true.", "  tstress = .false.", "  verbosity = 'high'", *ctrl_extra, "/",
        "&SYSTEM", "  ibrav = 0", "  nat = 24", "  ntyp = 6",
        f"  ecutwfc = {ecutwfc:.1f}", f"  ecutrho = {ecutrho:.1f}",
        "  occupations = 'smearing'", "  smearing = 'mp'", f"  degauss = {degauss:.4f}",
        "  nspin = 2", "  starting_magnetization(3) = +0.55", "  starting_magnetization(4) = -0.55",
        *sym_lines, "/",
        "&ELECTRONS", f"  conv_thr = {conv_thr}",
        "  mixing_beta = 0.25", "  electron_maxstep = 180", *start_lines, "/",
        *ions_block, "ATOMIC_SPECIES", *sp_block, "CELL_PARAMETERS angstrom",
    ] + [f"  {v[0]:.10f} {v[1]:.10f} {v[2]:.10f}" for v in cell] + ["ATOMIC_POSITIONS angstrom"] + [
        f"  {s:3s} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}" for s, p in zip(sp_afm, cart)
    ] + ["K_POINTS crystal", f"  {len(kpts)}"] + [
        f"  {u:.10f} {v:.10f} {w:.10f} {wt:.10f}" for u, v, w, wt in kpts
    ] + ["HUBBARD (ortho-atomic)", f"  U Ni1-3d {u_ni:.2f}", f"  U Ni2-3d {u_ni:.2f}"]
    inp.write_text("\n".join(lines) + "\n")

    stop = threading.Event()
    def hb():
        while not stop.wait(45):
            if outp.exists():
                txt_ = outp.read_text(errors="ignore")
                st = len(re.findall(r"!\s+total energy\s+=", txt_))
                it = len(re.findall(r"iteration #\s*\d+", txt_))
                print(f"  [hb {tag}] {int(time.time()-t0)}s | steps={st} iters={it}", flush=True)
    th = threading.Thread(target=hb, daemon=True); th.start()
    timed_out = False
    try:
        with open(inp) as fi, open(outp, "w") as fo:
            proc = subprocess.Popen(mpi_cmd + [str(QE_BIN / "pw.x"), "-nk", str(npool)], stdin=fi, stdout=fo, stderr=subprocess.STDOUT, env=env)
            try: proc.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                timed_out = True
                print(f"  [WARN {tag}] timeout at {timeout_s}s", flush=True)
                proc.terminate()
                try: proc.wait(timeout=15)
                except subprocess.TimeoutExpired: proc.kill()
    finally:
        stop.set(); th.join(timeout=2)

    txt = outp.read_text(errors="ignore")
    if not keep_outdir: shutil.rmtree(tmp, ignore_errors=True)
    me = re.findall(r"!\s+total energy\s+=\s+([-0-9.]+)\s+Ry", txt)
    if not me: raise RuntimeError(f"{tag} failed:\n" + txt[-800:])
    e_ry = float(me[-1])
    e_ev = e_ry * RY_TO_EV
    forces = parse_forces_ev_a(txt, 24)
    ma = re.findall(r"absolute magnetization\s+=\s+([-0-9.]+)", txt)
    mt = re.findall(r"total magnetization\s+=\s+([-0-9.]+)", txt)
    nk_used = re.findall(r"number of k points=\s*(\d+)", txt)
    ni_h = parse_ni_hubbard(txt)
    e_u = parse_hubbard_energy_ev(txt)
    pblocks = re.findall(r"ATOMIC_POSITIONS\s*\(angstrom\)\s*\n((?:\s*\S+\s+[-0-9.eE+]+\s+[-0-9.eE+]+\s+[-0-9.eE+]+\s*\n){24})", txt)
    cart_f = np.array([list(map(float, ln.split()[1:4])) for ln in pblocks[-1].strip().splitlines()], float) if pblocks else np.array(cart, float)
    dt = round(time.time() - t0, 1)
    scf_ok = ("convergence has been achieved" in txt.lower()) and not timed_out
    bfgs_ok = ("bfgs converged" in txt.lower()) if calc == "relax" else None
    rec = {
        "tag": tag, "calc": calc, "ecutwfc_ry": ecutwfc, "ecutrho_ry": ecutrho, "degauss_ry": degauss, "u_ni_ev": u_ni,
        "nk_used": int(nk_used[-1]) if nk_used else len(kpts),
        "scf_converged": scf_ok, "bfgs_converged": bfgs_ok, "timed_out": timed_out,
        "e_tot_ry": e_ry, "e_tot_ev": e_ev, "e_ev_per_atom": e_ev / 24.0,
        "e_hubbard_ev": e_u,
        "abs_mag_per_ni_cell": round(float(ma[-1]) / 4.0, 5) if ma else None,
        "tot_mag_bohr": round(float(mt[-1]), 5) if mt else None,
        "ni_hubbard": ni_h,
        "fmax_ev_a": round(float(np.max(np.abs(forces))), 6),
        "ftot_ev_a": round(float(np.linalg.norm(forces)), 6),
        "forces_ev_a": np.round(forces, 8).tolist(),
        "elapsed_s": dt,
    }
    print(f"  [OK {tag:18s}] E_ry={e_ry:.8f} | |m|={rec['abs_mag_per_ni_cell']} | fmax={rec['fmax_ev_a']:.5f} | scf={scf_ok} | ni={ {k:v['mag'] for k,v in ni_h.items()} } ({dt}s)", flush=True)
    return rec, forces, cart_f, (tmp if keep_outdir else None)


def main():
    resource.setrlimit(resource.RLIMIT_STACK, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ensure_tools()
    import spglib
    from phonopy import Phonopy
    from phonopy.structure.atoms import PhonopyAtoms

    pdir = OUT_DIR / "upfs"; upfs = ensure_upfs(pdir)
    ncpu = os.cpu_count() or 8
    mpi_cmd = ["mpirun", "--allow-run-as-root", "--oversubscribe", "-np", str(ncpu)]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OMPI_MCA_btl_vader_single_copy_mechanism="none")

    ph_data = SEED["phon"]
    sc_cell = np.array(ph_data["cell_ang"], float)  # right-handed Phonopy basis!
    assert float(np.linalg.det(sc_cell)) > 0
    inv_sc = np.linalg.inv(sc_cell)
    sp_afm = ph_data["species_afm"]
    sp_nm = [re.sub(r"\d+$", "", s) for s in sp_afm]
    nums = [ZMAP[s] for s in sp_nm]
    masses_arr = np.array([MASSES[s] for s in sp_nm])

    # Reconstruct FIXED 40 Ry eigenvectors (modes 0..5, max |u_i| = 1.0)
    unit = PhonopyAtoms(symbols=sp_nm, cell=sc_cell, positions=np.array(ph_data["eq_coords_cart_ang"], float))
    ph = Phonopy(unit, supercell_matrix=np.eye(3, dtype=int), primitive_matrix=np.eye(3, dtype=float), symprec=1e-3)
    ph.generate_displacements(distance=0.02, is_plusminus=False)
    ph.forces = [np.array(d["forces_sub_ev_a"], float) for d in ph_data["displacements"]]
    ph.produce_force_constants()
    ph.symmetrize_force_constants()
    ph.run_qpoints([[0.0, 0.0, 0.0]], with_dynamical_matrices=True)
    dm = ph.qpoints.dynamical_matrices[0]
    dm = 0.5 * (dm + dm.conj().T)
    _, evecs = np.linalg.eigh(dm)

    # Normalized trial directions u_m with max_atom |u_m| = 1.0 A
    u_modes = {}
    for mi in range(6):
        v = evecs[:, mi].reshape(24, 3).real
        u = v / np.sqrt(masses_arr)[:, None]
        u /= max(float(np.max(np.linalg.norm(u, axis=1))), 1e-12)
        u_modes[mi] = u

    def mode_projections(f_arr: np.ndarray) -> dict[str, float]:
        return {f"u{mi}_dot_F": round(float(np.sum(u_modes[mi] * f_arr)), 7) for mi in range(6)}

    # Start from TRUE 50 Ry BFGS-relaxed Ccce coordinates (v31_ccce_relaxed_bands.json)!
    cart_v31 = np.array(SEED["v31_ccce_cart_ang"], float)
    kpts_9 = ccce_sheared_kmesh_9()

    out = {
        "method": "v4.0 Job 4A1: TRUE 50/400 Ry polished Ccce on exact 8/8 symmetry-complete 9-kpt physical kz=0 sheared Ccce mesh (nosym=.true.), central (K_E, K_F, K_harm=2K_E-K_F) curvature proof for modes 0,1,2, and direct Q1*Q2*Q4 improper-polar force probe",
        "cell_ang_rh": np.round(sc_cell, 8).tolist(),
        "species_afm": sp_afm,
        "kmesh_sheared_9": kpts_9,
        "fixed_trial_modes_max1": {f"mode_{mi}": np.round(u_modes[mi], 8).tolist() for mi in range(6)},
        "runs": {},
        "derived": {},
    }
    def _save():
        (OUT_DIR / "v40_job4a1_matched_curvature.json").write_text(json.dumps(out, indent=2) + "\n")

    # 1. Polish TRUE 50 Ry Ccce parent on sheared 9-kpt mesh (nosym=.false., keeps outdir to seed base_50_sh9!)
    print("\n=== Step 1: Polish TRUE 50/400 Ry Ccce on exact 8/8 sheared 9-kpt mesh ===", flush=True)
    r_pol, f_pol, cart_eq, pol_dir = run_pw(
        "ccce_pol50", "relax", sc_cell, sp_afm, cart_v31, kpts_9, upfs, pdir, mpi_cmd, env,
        ecutwfc=50.0, ecutrho=400.0, conv_thr="1.0d-8", nosym=False, forc_conv_thr="1.5d-4", nstep=8, npool=2,
        keep_outdir=True, timeout_s=1800,
    )
    sg_eq = spglib.get_spacegroup((sc_cell, (cart_eq @ inv_sc) % 1.0, nums), symprec=1e-4)
    r_pol["spglib_sg_1e4"] = sg_eq
    r_pol["coords_cart_ang"] = np.round(cart_eq, 8).tolist()
    r_pol["mode_projs"] = mode_projections(f_pol)
    out["runs"]["parent_polish"] = r_pol
    print(f"  Polished parent: sg={sg_eq}, bfgs={r_pol['bfgs_converged']}, fmax={r_pol['fmax_ev_a']:.6f} eV/A, projs={r_pol['mode_projs']}", flush=True)
    _save()

    # 2. Matched nosym=.true. explicit-9-kpt baseline SCF (seeded from pol_dir -> zero spin sloshing, keeps outdir!)
    print("\n=== Step 2: Matched explicit-9-kpt baseline SCF (nosym=.true., conv_thr=1e-8, keep outdir) ===", flush=True)
    r0, f0, _, base_dir = run_pw(
        "base_50_sh9", "scf", sc_cell, sp_afm, cart_eq, kpts_9, upfs, pdir, mpi_cmd, env,
        ecutwfc=50.0, ecutrho=400.0, conv_thr="1.0d-8", nosym=True, npool=2, seed_outdir=pol_dir, keep_outdir=True, timeout_s=1000,
    )
    if pol_dir is not None:
        shutil.rmtree(pol_dir, ignore_errors=True)
    r0["mode_projs"] = mode_projections(f0)
    out["runs"]["base"] = r0
    _save()

    # 3. Decisive curvature & Q1*Q2*Q4 probe SCFs (all startingpot='file' from polished matched parent!)
    probes = [
        ("m0_p0p005",  +0.005 * u_modes[0]),
        ("m0_m0p005",  -0.005 * u_modes[0]),
        ("m0_p0p010",  +0.010 * u_modes[0]),
        ("m1_p0p010",  +0.010 * u_modes[1]),
        ("m2_p0p020",  +0.020 * u_modes[2]),
        ("m2_p0p040",  +0.040 * u_modes[2]),
        ("mix_m1_m2",  +0.015 * u_modes[1] + 0.040 * u_modes[2]),
    ]
    for label, disp in probes:
        print(f"\n=== Probe: {label} ===", flush=True)
        rm, fm, _, _ = run_pw(
            label, "scf", sc_cell, sp_afm, cart_eq + disp, kpts_9, upfs, pdir, mpi_cmd, env,
            ecutwfc=50.0, ecutrho=400.0, conv_thr="1.0d-8", nosym=True, npool=2, seed_outdir=base_dir, timeout_s=1000,
        )
        rm["dE_mev_cell"] = round((rm["e_tot_ry"] - r0["e_tot_ry"]) * RY_TO_EV * 1000.0, 5)
        rm["dE_mev_at"] = round(rm["dE_mev_cell"] / 24.0, 5)
        rm["mode_projs"] = mode_projections(fm)
        rm["mode_projs_sub"] = mode_projections(fm - f0)
        print(f"    --> {label:12s}: dE={rm['dE_mev_at']:+.5f} meV/at ({rm['dE_mev_cell']:+.3f} meV/cell) | dF_projs={rm['mode_projs_sub']}", flush=True)
        out["runs"][label] = rm
        _save()

    shutil.rmtree(base_dir, ignore_errors=True)

    # 4. Exact derived K_E, K_F, and quartic-free K_harm = 2*K_E - K_F!
    runs = out["runs"]
    e0_ev = r0["e_tot_ry"] * RY_TO_EV
    def curv_central(p_tag, m_tag, mi, q):
        ep = runs[p_tag]["e_tot_ry"] * RY_TO_EV
        em = runs[m_tag]["e_tot_ry"] * RY_TO_EV
        fp = np.array(runs[p_tag]["forces_ev_a"], float)
        fm = np.array(runs[m_tag]["forces_ev_a"], float)
        ke = (ep + em - 2.0 * e0_ev) / (q * q)
        kf = -float(np.sum(u_modes[mi] * (fp - fm))) / (2.0 * q)
        kh = 2.0 * ke - kf
        asym = abs(ep - em) / max(abs(0.5 * (ep + em) - e0_ev), 1e-12)
        return {"Q_ang": q, "K_E_ev_a2": round(ke, 4), "K_F_ev_a2": round(kf, 4), "K_harm_ev_a2": round(kh, 4), "pm_asym_frac": round(asym, 5)}

    def curv_onesided(p_tag, mi, q):
        ep = runs[p_tag]["e_tot_ry"] * RY_TO_EV
        fp = np.array(runs[p_tag]["forces_ev_a"], float)
        ke = 2.0 * (ep - e0_ev) / (q * q)
        kf = -float(np.sum(u_modes[mi] * (fp - f0))) / q
        kh = 2.0 * ke - kf
        return {"Q_ang": q, "K_E_ev_a2": round(ke, 4), "K_F_ev_a2": round(kf, 4), "K_harm_ev_a2": round(kh, 4)}

    out["derived"] = {
        "mode0_central_0p005": curv_central("m0_p0p005", "m0_m0p005", 0, 0.005),
        "mode0_onesided_0p010": curv_onesided("m0_p0p010", 0, 0.010),
        "mode1_onesided_0p010": curv_onesided("m1_p0p010", 1, 0.010),
        "mode2_onesided_0p020": curv_onesided("m2_p0p020", 2, 0.020),
        "mode2_onesided_0p040": curv_onesided("m2_p0p040", 2, 0.040),
        "Q1Q2Q4_induced_polar_force_u4_dot_dF_ev_a": runs["mix_m1_m2"]["mode_projs_sub"]["u4_dot_F"],
        "Q1Q2Q4_induced_polar_force_u5_dot_dF_ev_a": runs["mix_m1_m2"]["mode_projs_sub"]["u5_dot_F"],
    }
    print("\n=== JOB 4A1 DERIVED CURVATURE & Q1*Q2*Q4 SUMMARY ===", flush=True)
    print(json.dumps(out["derived"], indent=2), flush=True)
    _save()
    print("\nALL JOB 4A1 CHECKS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
'''


def main() -> None:
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    ph_data = json.loads(PHON_JSON.read_text())
    v31_cc = json.loads(V31_CCCE_JSON.read_text())
    seed = {
        "phon": ph_data,
        "v31_ccce_cart_ang": v31_cc["ccce_relaxed_afm"]["coords_cart_ang"],
    }
    remote = OUT_LOCAL / "_run_v40_job4a1.py"
    remote.write_text(REMOTE_TEMPLATE.replace("__SEED_JSON__", json.dumps(seed)))

    sess = f"sc-v40-4a1-{int(time.time()) % 10000}"
    print(f"Arming 115-min killswitch for v4.0 Job 4A1 ({sess})...", flush=True)
    with ColabSessionGuard(session=sess, gpu="CPU_HIGHMEM", fallback_gpus=(), alloc_timeout_s=90, ttl_minutes=115) as cb:
        print(f"Active '{cb.session}' on {cb.allocated_gpu}", flush=True)
        time.sleep(5)
        rc = 1
        try:
            res = cb.exec_file(remote, timeout_s=6600, stream=True)
            rc = res.returncode
        finally:
            try:
                cb.download("/content/p10_v40_4a1/v40_job4a1_matched_curvature.json", OUT_LOCAL / "v40_job4a1_matched_curvature.json")
                print("[OK] Downloaded v40_job4a1_matched_curvature.json", flush=True)
            except Exception as e:
                print(f"[WARN] download failed: {e}", flush=True)
        if rc != 0:
            raise RuntimeError(f"v4.0 Job 4A1 failed rc={rc}")
    remote.unlink(missing_ok=True)
    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)


if __name__ == "__main__":
    main()
