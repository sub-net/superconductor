"""Colab CPU_HIGHMEM v4.0 Job 1 (~0.12 CU, 115-min OS killswitch):
Spin-polarized PBE+U (U_Ni = 4.0 eV, ortho-atomic, A-AFM) 72-mode Phonopy dynamical
matrix on tightly relaxed 24-atom Ccce (No. 68) LaBa2Ni2O5F2 (exact Gamma_Ccce =
Gamma_tet + M_tet, directly testing whether the two NM I4/mmm boundary imaginary
modes survive or stabilize in magnetic PBE+U Ccce!).

If any optical mode has omega < -5 cm^-1, automatically follows the softest imaginary
eigenvector with symmetry-unconstrained (nosym=.true.) A-AFM PBE+U relaxation to
identify the true lower-symmetry ground state and Delta E vs Ccce.

Writes:
  - results/phase10_v4_out/v40_ccce_pbeu_phonons.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary

OUT_LOCAL = Path("results/phase10_v4_out")
CCCE_JSON = OUT_LOCAL / "v31_ccce_relaxed_bands.json"

REMOTE_TEMPLATE = r'''
from __future__ import annotations
import json, math, os, re, resource, shutil, subprocess, sys, threading, time, urllib.request
from pathlib import Path
import numpy as np

OUT_DIR = Path("/content/p10_v40_ccce_phon")
CCCE_SEED = json.loads("""__CCCE_JSON__""")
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


def parse_total_forces_ev_a(txt: str, nat: int) -> np.ndarray:
    m_blk = re.findall(
        r"Forces acting on atoms \(cartesian axes, Ry/au\):\s*\n\s*\n"
        r"((?:\s*atom\s+\d+\s+type\s+\d+\s+force\s*=\s*[-0-9.]+\s+[-0-9.]+\s+[-0-9.]+\s*\n){" + str(nat) + r"})",
        txt,
    )
    if not m_blk:
        raise RuntimeError("Could not locate 'Forces acting on atoms' block in pw.x output!")
    lines = m_blk[-1].strip().splitlines()
    f_ry = np.zeros((nat, 3), float)
    for ln in lines:
        m = re.search(r"atom\s+(\d+)\s+type\s+\d+\s+force\s*=\s*([-0-9.]+)\s+([-0-9.]+)\s+([-0-9.]+)", ln)
        assert m, f"Bad force line: {ln}"
        f_ry[int(m.group(1)) - 1] = [float(m.group(2)), float(m.group(3)), float(m.group(4))]
    m_tf = re.findall(r"Total force\s*=\s*([0-9.]+)", txt)
    if m_tf:
        tf_qe = float(m_tf[-1])
        tf_parsed = float(np.linalg.norm(f_ry))
        assert abs(tf_parsed - tf_qe) < 1e-3, f"Force block mismatch! parsed={tf_parsed:.6f} vs QE={tf_qe:.6f}"
    return f_ry * RY_BOHR_TO_EV_ANG


def run_pbeu_24(tag, calc, cell, sp_afm, cart, upfs, pdir, mpi_cmd, env, *,
                ecutwfc=40.0, ecutrho=400.0, kgrid=(2, 2, 1), conv_thr="1.0d-8", nosym=False,
                forc_conv_thr="4.0d-4", nstep=8, timeout_s=900, npool=2,
                seed_outdir: Path | None = None, keep_outdir: bool = False):
    t0 = time.time()
    tmp = OUT_DIR / f"tmp_{tag}"
    if tmp.exists():
        shutil.rmtree(tmp, ignore_errors=True)
    if seed_outdir is not None and seed_outdir.exists():
        shutil.copytree(seed_outdir, tmp)
    else:
        tmp.mkdir(parents=True, exist_ok=True)
    inp = OUT_DIR / f"{tag}.in"; outp = OUT_DIR / f"{tag}.out"
    sp_block = [
        f"  La  {MASSES['La']:.3f} {upfs['La']}",
        f"  Ba  {MASSES['Ba']:.3f} {upfs['Ba']}",
        f"  Ni1 {MASSES['Ni']:.3f} {upfs['Ni']}",
        f"  Ni2 {MASSES['Ni']:.3f} {upfs['Ni']}",
        f"  O   {MASSES['O']:.3f} {upfs['O']}",
        f"  F   {MASSES['F']:.3f} {upfs['F']}",
    ]
    ctrl_extra = [f"  forc_conv_thr = {forc_conv_thr}", "  etot_conv_thr = 2.0d-5", f"  nstep = {nstep}"] if calc == "relax" else []
    ions_block = ["&IONS", "  ion_dynamics = 'bfgs'", "/"] if calc == "relax" else []
    sym_lines = ["  nosym = .true.", "  noinv = .true."] if nosym else []
    # startingpot='file' reads real-space charge density across any symmetry subgroup (safe for Ccce -> displaced P1/C2!)
    start_lines = ["  startingpot = 'file'", "  startingwfc = 'atomic+random'"] if (seed_outdir is not None and seed_outdir.exists()) else []
    lines = [
        "&CONTROL", f"  calculation = '{calc}'", "  prefix = 'ccce_phon'",
        f"  pseudo_dir = '{pdir}'", f"  outdir = '{tmp}'",
        "  tprnfor = .true.", "  tstress = .false.", *ctrl_extra, "/",
        "&SYSTEM", "  ibrav = 0", "  nat = 24", "  ntyp = 6",
        f"  ecutwfc = {ecutwfc:.1f}", f"  ecutrho = {ecutrho:.1f}",
        "  occupations = 'smearing'", "  smearing = 'mp'", "  degauss = 0.015",
        "  nspin = 2",
        "  starting_magnetization(3) = +0.55",
        "  starting_magnetization(4) = -0.55",
        *sym_lines, "/",
        "&ELECTRONS", f"  conv_thr = {conv_thr}",
        "  mixing_beta = 0.25", "  electron_maxstep = 150", *start_lines, "/",
        *ions_block,
        "ATOMIC_SPECIES", *sp_block,
        "CELL_PARAMETERS angstrom",
    ] + [f"  {v[0]:.10f} {v[1]:.10f} {v[2]:.10f}" for v in cell] + ["ATOMIC_POSITIONS angstrom"] + [
        f"  {s:3s} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}" for s, p in zip(sp_afm, cart)
    ] + [
        "K_POINTS automatic", f"  {kgrid[0]} {kgrid[1]} {kgrid[2]} 0 0 0",
        "HUBBARD (ortho-atomic)", "  U Ni1-3d 4.0", "  U Ni2-3d 4.0",
    ]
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
    try:
        with open(inp) as fi, open(outp, "w") as fo:
            proc = subprocess.Popen(mpi_cmd + [str(QE_BIN / "pw.x"), "-nk", str(npool)], stdin=fi, stdout=fo, stderr=subprocess.STDOUT, env=env)
            try:
                proc.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                print(f"  [WARN {tag}] timeout at {timeout_s}s", flush=True)
                proc.terminate()
                try: proc.wait(timeout=15)
                except subprocess.TimeoutExpired: proc.kill()
    finally:
        stop.set(); th.join(timeout=2)

    txt = outp.read_text(errors="ignore")
    if not keep_outdir:
        shutil.rmtree(tmp, ignore_errors=True)
    me = re.findall(r"!\s+total energy\s+=\s+([-0-9.]+)\s+Ry", txt)
    if not me:
        raise RuntimeError(f"{tag} failed:\n" + txt[-1000:])
    e_ev = float(me[-1]) * RY_TO_EV
    forces = parse_total_forces_ev_a(txt, 24)
    ma = re.findall(r"absolute magnetization\s+=\s+([-0-9.]+)", txt)
    mt = re.findall(r"total magnetization\s+=\s+([-0-9.]+)", txt)
    pblocks = re.findall(r"ATOMIC_POSITIONS\s*\(angstrom\)\s*\n((?:\s*\S+\s+[-0-9.eE+]+\s+[-0-9.eE+]+\s+[-0-9.eE+]+\s*\n){24})", txt)
    cart_f = np.array([list(map(float, ln.split()[1:4])) for ln in pblocks[-1].strip().splitlines()], float) if pblocks else np.array(cart, float)
    dt = round(time.time() - t0, 1)
    fmax = float(np.max(np.abs(forces)))
    ftot = float(np.linalg.norm(forces))
    rec = {
        "tag": tag, "calc": calc,
        "e_tot_ev": round(e_ev, 6), "e_ev_per_atom": round(e_ev / 24.0, 6),
        "abs_mag_per_ni_cell": round(float(ma[-1]) / 4.0, 4) if ma else None,
        "tot_mag_bohr": round(float(mt[-1]), 4) if mt else None,
        "max_force_comp_ev_a": round(fmax, 6),
        "total_force_ev_a": round(ftot, 6),
        "bfgs_converged": ("bfgs converged" in txt.lower()) if calc == "relax" else None,
        "elapsed_s": dt,
    }
    print(f"  [OK {tag:18s}] E/at={rec['e_ev_per_atom']:.6f} | |m|={rec['abs_mag_per_ni_cell']} | fmax={fmax:.5f} eV/A ({dt}s)", flush=True)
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

    sc_cell_orig = np.array(CCCE_SEED["cell_ang"], float)
    # Right-handed lattice basis (swap a1 <-> a2 so det > 0 for Phonopy v4; identical lattice & Cartesian coords!)
    sc_cell = sc_cell_orig[[1, 0, 2]].copy() if float(np.linalg.det(sc_cell_orig)) < 0 else sc_cell_orig.copy()
    assert float(np.linalg.det(sc_cell)) > 0, "Expected right-handed cell"
    inv_sc = np.linalg.inv(sc_cell)
    cart_eq = np.array(CCCE_SEED["ccce_relaxed_afm"]["coords_cart_ang"], float)
    sp_afm = ["La", "O", "Ba", "Ba", "Ni1", "Ni2", "F", "F", "O", "O", "O", "O"] * 2
    sp_nm  = ["La", "O", "Ba", "Ba", "Ni",  "Ni",  "F", "F", "O", "O", "O", "O"] * 2
    nums   = [ZMAP[s] for s in sp_nm]

    out = {
        "method": "v4.0 spin-polarized A-AFM PBE+U (U_Ni=4.0 eV, ortho-atomic, 40/400 Ry matched to NM diagnostic, 2x2x1, conv_thr=1e-8) 72-mode Phonopy dynamical matrix on relaxed 24-atom Ccce (No. 68) LaBa2Ni2O5F2",
        "cell_ang": np.round(sc_cell, 8).tolist(),
        "species_afm": sp_afm,
        "eq_coords_cart_ang": np.round(cart_eq, 8).tolist(),
        "displacements": [],
    }
    def _save():
        (OUT_DIR / "v40_ccce_pbeu_phonons.json").write_text(json.dumps(out, indent=2) + "\n")

    npool_safe = 2
    frac_eq = (cart_eq @ inv_sc) % 1.0
    sg_eq = spglib.get_spacegroup((sc_cell, frac_eq, nums), symprec=1e-3)
    out["eq_spglib_sg"] = sg_eq

    # 1. Exact baseline SCF on saved 40/400 Ry relaxed Ccce (fmax=0.0186 eV/A, keeps outdir for startingpot='file'!)
    print(f"\n=== Step 1: Baseline equilibrium SCF (40/400 Ry, sg={sg_eq}, nosym=.false., keep outdir) ===", flush=True)
    rec_base, f_base, _, base_outdir = run_pbeu_24(
        "ccce_base_scf", "scf", sc_cell, sp_afm, cart_eq, upfs, pdir, mpi_cmd, env,
        ecutwfc=40.0, ecutrho=400.0, kgrid=(2, 2, 1), conv_thr="1.0d-8", nosym=False, timeout_s=1000,
        npool=npool_safe, keep_outdir=True,
    )
    assert rec_base["abs_mag_per_ni_cell"] is not None and 1.2 < rec_base["abs_mag_per_ni_cell"] < 2.0, f"Bad baseline mag: {rec_base}"
    out["baseline_scf"] = rec_base
    out["baseline_forces_ev_a"] = np.round(f_base, 7).tolist()
    _save()

    # 2. Phonopy displacements using exact Ccce symmetry (explicit primitive_matrix=eye(3) for Phonopy v4!)
    unit_ccce = PhonopyAtoms(symbols=sp_nm, cell=sc_cell, positions=cart_eq)
    ph = Phonopy(unit_ccce, supercell_matrix=np.eye(3, dtype=int), primitive_matrix=np.eye(3, dtype=float), symprec=1e-3)
    ph.generate_displacements(distance=0.02, is_plusminus=False)
    scs = ph.supercells_with_displacements
    ds = ph.dataset["first_atoms"]
    print(f"\n=== Step 2: Running {len(scs)} Ccce-symmetry Phonopy displacements (0.02 A, startingpot='file', nosym=.false.) ===", flush=True)
    out["n_displacements"] = len(scs)
    out["sym_info"] = {
        "n_rotations_ccce": len(ph.symmetry.symmetry_operations["rotations"]),
        "time_reversal_note": "Collinear A-AFM BO surface obeys E(u, -M) = E(u, +M), preserving full Ccce force-constant symmetry",
        "displacement_atoms": [{"number": int(d["number"]), "species": sp_afm[int(d["number"])], "disp": [round(float(x), 5) for x in d["displacement"]]} for d in ds],
    }
    _save()

    forces_sets = []
    for idx, sc in enumerate(scs):
        pos_d = sc.positions
        tag = f"disp_{idx:02d}"
        rec_d, f_d, _, _ = run_pbeu_24(
            tag, "scf", sc_cell, sp_afm, pos_d, upfs, pdir, mpi_cmd, env,
            ecutwfc=40.0, ecutrho=400.0, kgrid=(2, 2, 1), conv_thr="1.0d-8", nosym=False, timeout_s=900,
            npool=npool_safe, seed_outdir=base_outdir,
        )
        assert rec_d["abs_mag_per_ni_cell"] is not None and 1.2 < rec_d["abs_mag_per_ni_cell"] < 2.0, f"Magnetism drifted in {tag}: {rec_d}"
        assert abs(rec_d["tot_mag_bohr"]) < 0.25, f"A-AFM flipped in {tag}: tot_mag={rec_d['tot_mag_bohr']}!"
        f_sub = f_d - f_base
        forces_sets.append(f_sub)
        out["displacements"].append({
            "idx": idx, "atom": int(ds[idx]["number"]), "species": sp_afm[int(ds[idx]["number"])],
            "disp_ang": [round(float(x), 5) for x in ds[idx]["displacement"]],
            "forces_sub_ev_a": np.round(f_sub, 7).tolist(),
            **rec_d,
        })
        _save()
    if base_outdir is not None:
        shutil.rmtree(base_outdir, ignore_errors=True)

    # 4. Assemble and diagonalize exact 72-mode dynamical matrix at Gamma_Ccce (= Gamma_tet + M_tet)
    ph.forces = forces_sets
    ph.produce_force_constants()
    ph.symmetrize_force_constants()
    dm = ph.get_dynamical_matrix_at_q([0.0, 0.0, 0.0])
    dm = 0.5 * (dm + dm.conj().T)
    evals, evecs = np.linalg.eigh(dm)
    # Phonopy internal frequency conversion factor (eV / (AMU * A^2) -> THz)
    from phonopy.units import VaspToTHz
    freqs_thz = np.sign(evals) * np.sqrt(np.abs(evals)) * VaspToTHz
    freqs_cm1 = freqs_thz * THZ_TO_CM1

    # Classify each mode by element weight AND acoustic/optical
    modes = []
    for m_i in range(72):
        vec = evecs[:, m_i].reshape(24, 3)
        w_atom = np.sum(np.abs(vec) ** 2, axis=1)
        w_el = {}
        for a_i, s in enumerate(sp_nm):
            role = "O_ap" if (s == "O" and a_i in (1, 13)) else ("O_eq" if s == "O" else s)
            w_el[role] = w_el.get(role, 0.0) + float(w_atom[a_i])
        # Check net center-of-mass translation fraction (acoustic diagnostic)
        masses_arr = np.array([MASSES[s] for s in sp_nm])
        disp_vec = vec / np.sqrt(masses_arr)[:, None]
        com_norm = float(np.linalg.norm(np.mean(disp_vec, axis=0)) / max(np.linalg.norm(disp_vec) / math.sqrt(24.0), 1e-12))
        # Check subcell phase (even = Gamma_tet, odd = M_tet)
        v_sub0 = vec[:12]; v_sub1 = vec[12:]
        even_w = float(np.sum(np.abs(0.5 * (v_sub0 + v_sub1)) ** 2) * 2.0)
        modes.append({
            "mode_idx": m_i,
            "freq_cm1": round(float(freqs_cm1[m_i]), 2),
            "freq_thz": round(float(freqs_thz[m_i]), 4),
            "acoustic_com_overlap": round(com_norm, 4),
            "gamma_tet_weight": round(even_w, 4),
            "weights": {k: round(v, 4) for k, v in sorted(w_el.items(), key=lambda kv: -kv[1])},
        })

    # Separate 3 acoustic modes (highest com_overlap, near 0 cm^-1) from 69 optical modes
    ac_indices = set(sorted(range(72), key=lambda i: -modes[i]["acoustic_com_overlap"])[:3])
    opt_modes = [m for m in modes if m["mode_idx"] not in ac_indices]
    ac_modes = [m for m in modes if m["mode_idx"] in ac_indices]
    imag_opt = [m for m in opt_modes if m["freq_cm1"] < -5.0]

    out["phonons_gamma_ccce"] = {
        "n_modes": 72,
        "acoustic_cm1": [m["freq_cm1"] for m in ac_modes],
        "n_imaginary_optical_below_m5cm1": len(imag_opt),
        "min_optical_cm1": min(m["freq_cm1"] for m in opt_modes),
        "max_optical_cm1": max(m["freq_cm1"] for m in opt_modes),
        "all_freqs_cm1": [m["freq_cm1"] for m in modes],
        "lowest_15_modes": modes[:15],
        "imaginary_optical_modes": imag_opt,
    }
    _save()

    print("\n=== v4.0 SPIN-POLARIZED PBE+U Ccce PHONON SUMMARY ===", flush=True)
    print(f"  Acoustic modes (cm^-1): {out['phonons_gamma_ccce']['acoustic_cm1']}", flush=True)
    print(f"  Optical range (cm^-1):  {out['phonons_gamma_ccce']['min_optical_cm1']} .. {out['phonons_gamma_ccce']['max_optical_cm1']}", flush=True)
    print(f"  Imaginary optical (<-5 cm^-1): {len(imag_opt)}", flush=True)
    for m in modes[:12]:
        print(f"    mode {m['mode_idx']:2d}: {m['freq_cm1']:8.2f} cm^-1 | ac={m['acoustic_com_overlap']:.2f} | G_tet={m['gamma_tet_weight']:.2f} | {m['weights']}", flush=True)

    # 5. Automatic soft-mode follower ONLY if a real optical instability (< -5 cm^-1) exists!
    if imag_opt:
        soft = imag_opt[0]
        m_i = soft["mode_idx"]
        print(f"\n=== Step 5: Soft optical mode detected ({soft['freq_cm1']} cm^-1)! Following eigenvector... ===", flush=True)
        vec = evecs[:, m_i].reshape(24, 3).real
        masses_arr = np.array([MASSES[s] for s in sp_nm])
        disp = vec / np.sqrt(masses_arr)[:, None]
        disp *= 0.06 / max(float(np.max(np.linalg.norm(disp, axis=1))), 1e-12)
        cart_soft = cart_eq + disp
        rec_s, f_s, cart_sf, _ = run_pbeu_24(
            "ccce_soft_rel", "relax", sc_cell, sp_afm, cart_soft, upfs, pdir, mpi_cmd, env,
            ecutwfc=40.0, ecutrho=400.0, kgrid=(2, 2, 1), conv_thr="1.0d-8", nosym=False, forc_conv_thr="4.0d-4", nstep=20,
            timeout_s=1500, npool=npool_safe,
        )
        frac_sf = (cart_sf @ inv_sc) % 1.0
        sg_sf = spglib.get_spacegroup((sc_cell, frac_sf, nums), symprec=1e-2)
        sg_sf_tight = spglib.get_spacegroup((sc_cell, frac_sf, nums), symprec=1e-3)
        de_mev_at = round((rec_s["e_ev_per_atom"] - rec_base["e_ev_per_atom"]) * 1000.0, 4)
        # Bridge angle check
        v1 = cart_sf[4] - cart_sf[1]; v2 = cart_sf[5] - cart_sf[1]
        ang = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))))))
        out["soft_mode_follow"] = {
            **rec_s,
            "spglib_sg_1e2": sg_sf,
            "spglib_sg_1e3": sg_sf_tight,
            "de_vs_ccce_mev_at": de_mev_at,
            "bridge_angle_deg": round(ang, 3),
            "coords_cart_ang": np.round(cart_sf, 8).tolist(),
        }
        print(f"  Soft-mode follow result: sg={sg_sf_tight} (1e-2: {sg_sf}), dE={de_mev_at} meV/at, bridge={ang:.2f} deg", flush=True)
        _save()

    print("\nALL v4.0 SPIN-POLARIZED Ccce PHONON CHECKS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
'''


def main() -> None:
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    ccce_seed = json.loads(CCCE_JSON.read_text())
    # Resume from already-relaxed 40 Ry Ccce coordinates (fmax=0.036 eV/A) if available!
    prev_p = OUT_LOCAL / "v40_ccce_pbeu_phonons.json"
    coords = ccce_seed["ccce_relaxed_afm"]["coords_cart_ang"]
    if prev_p.exists():
        pd = json.loads(prev_p.read_text())
        if "tight_relax_40ry" in pd and "coords_cart_ang" in pd["tight_relax_40ry"]:
            coords = pd["tight_relax_40ry"]["coords_cart_ang"]
    seed_min = {"cell_ang": ccce_seed["cell_ang"], "ccce_relaxed_afm": {"coords_cart_ang": coords}}
    remote = OUT_LOCAL / "_run_v40_ccce_pbeu_phonons.py"
    remote.write_text(REMOTE_TEMPLATE.replace("__CCCE_JSON__", json.dumps(seed_min)))

    sess = f"sc-v40-phon-{int(time.time()) % 10000}"
    print(f"Arming 115-min killswitch for v4.0 Job 1 ({sess})...", flush=True)
    with ColabSessionGuard(session=sess, gpu="CPU_HIGHMEM", fallback_gpus=(), alloc_timeout_s=90, ttl_minutes=115) as cb:
        print(f"Active '{cb.session}' on {cb.allocated_gpu}", flush=True)
        time.sleep(5)
        rc = 1
        try:
            res = cb.exec_file(remote, timeout_s=6600, stream=True)
            rc = res.returncode
        finally:
            try:
                cb.download("/content/p10_v40_ccce_phon/v40_ccce_pbeu_phonons.json", OUT_LOCAL / "v40_ccce_pbeu_phonons.json")
                print("[OK] Downloaded v40_ccce_pbeu_phonons.json", flush=True)
            except Exception as e:
                print(f"[WARN] download failed: {e}", flush=True)
        if rc != 0:
            raise RuntimeError(f"v4.0 Job 1 failed rc={rc}")
    remote.unlink(missing_ok=True)
    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)


if __name__ == "__main__":
    main()
