"""Colab CPU_HIGHMEM v4.0 Job 4B1 (~0.10 CU, 115-min OS killswitch):
Unconstrained (nosym=.true.) BFGS relaxations of the true unstable Ccce descendants
on the exact 8/8 symmetry-complete sheared 9-kpt mesh at 50/400 Ry (U_Ni=4.0 eV, ortho-atomic):
  1. Matched Ccce parent baseline SCF (seeded -> keeps outdir for startingpot='file'!)
  2. Pure Q1 descendant (in-phase dimer-coherent breathing, seed +0.015 A * u1)
  3. Pure Q2 descendant (non-rigid O_ap+O_eq bridge bending, seed +0.040 A * u2)
  4. Mixed Q1 + Q2 descendant (seed +0.015 A * u1 + 0.040 A * u2, Q4=0 initially!)
     -> directly tests Q1*Q2*Q4 hybrid improper-polar metallic ground state!
  5. Matched 50/400 Ry FM SCF on the lowest-energy descendant to measure Delta E_perp!

Saves full-precision Ry energies, relaxed 24-atom coords, spglib space groups (1e-3 & 1e-4),
exact mode projections (Q0..Q5 amplitudes in Angstroms relative to parent!), bridge angle,
per-Ni bond lengths, Hubbard Tr[ns] for all 4 Ni sites, and Hubbard energy E_U!

Writes:
  - results/phase10_v4_out/v40_job4b1_descendants.json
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

OUT_DIR = Path("/content/p10_v40_4b1")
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
    vals = (-1.0 / 3.0, 0.0, 1.0 / 3.0)
    return [(u % 1.0, v % 1.0, (0.5 * v) % 1.0, 1.0 / 9.0) for u in vals for v in vals]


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


def analyze_geometry(cell, cart, sp_nm, nums, cart_parent, u_modes, spglib):
    inv_c = np.linalg.inv(cell)
    frac = (cart @ inv_c) % 1.0
    sg_1e3 = spglib.get_spacegroup((cell, frac, nums), symprec=1e-3)
    sg_1e4 = spglib.get_spacegroup((cell, frac, nums), symprec=1e-4)
    sg_1e2 = spglib.get_spacegroup((cell, frac, nums), symprec=1e-2)
    # Bridge angles for both dimers: (Ni4-O1-Ni5) and (Ni16-O13-Ni17)
    def br_ang(ni_a, o_ap, ni_b):
        v1 = cart[ni_a] - cart[o_ap]; v2 = cart[ni_b] - cart[o_ap]
        c = max(-1.0, min(1.0, float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))))
        return round(math.degrees(math.acos(c)), 3)
    # Mean equatorial Ni-O bond lengths for each of the 4 Ni atoms (4, 5, 16, 17)
    o_eq_idx = [8, 9, 10, 11, 20, 21, 22, 23]
    ni_mean_oeq = {}
    for ni in (4, 5, 16, 17):
        ds = []
        for oi in o_eq_idx:
            df = frac[oi] - frac[ni]
            best = 99.0
            for ix in (-1, 0, 1):
                for iy in (-1, 0, 1):
                    for iz in (-1, 0, 1):
                        d = float(np.linalg.norm((df + [ix, iy, iz]) @ cell))
                        if d < best: best = d
            if best < 2.4:
                ds.append(best)
        ni_mean_oeq[f"atom_{ni}"] = round(float(np.mean(ds)), 5) if ds else None
    # Project (cart - cart_parent) onto the 6 normalized mass-weighted eigenvectors (after removing COM shift)
    du = cart - cart_parent
    du = du - np.mean(du, axis=0, keepdims=True)
    # Use least-squares / inner product with u_modes (which are max|u|=1, convert to unit Euclidean for amplitude)
    mode_amps = {}
    for mi, um in u_modes.items():
        # amplitude Q such that du ~ Q * um => Q = (du . um) / (um . um)
        q_amp = float(np.sum(du * um) / np.sum(um * um))
        mode_amps[f"Q{mi}_ang"] = round(q_amp, 5)
    return {
        "spglib_1e2": sg_1e2, "spglib_1e3": sg_1e3, "spglib_1e4": sg_1e4,
        "bridge_angles_deg": [br_ang(4, 1, 5), br_ang(16, 13, 17)],
        "ni_mean_oeq_ang": ni_mean_oeq,
        "mode_amplitudes_rel_parent": mode_amps,
    }


def run_pw(tag, calc, cell, sp_afm, cart, kpts, upfs, pdir, mpi_cmd, env, *,
           mag_mode="afm", nosym=True, forc_conv_thr="2.0d-4", nstep=18,
           seed_outdir: Path | None = None, keep_outdir: bool = False, timeout_s=1500):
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
    m3, m4 = (+0.55, -0.55) if mag_mode == "afm" else (+0.55, +0.55)
    ctrl_extra = [f"  forc_conv_thr = {forc_conv_thr}", "  etot_conv_thr = 2.0d-6", f"  nstep = {nstep}"] if calc == "relax" else []
    ions_block = ["&IONS", "  ion_dynamics = 'bfgs'", "/"] if calc == "relax" else []
    sym_lines = ["  nosym = .true.", "  noinv = .true."] if nosym else []
    start_lines = ["  startingpot = 'file'", "  startingwfc = 'atomic+random'"] if (seed_outdir is not None and seed_outdir.exists()) else []
    lines = [
        "&CONTROL", f"  calculation = '{calc}'", "  prefix = 'v40_4b1'",
        f"  pseudo_dir = '{pdir}'", f"  outdir = '{tmp}'",
        "  tprnfor = .true.", "  tstress = .false.", "  verbosity = 'high'", *ctrl_extra, "/",
        "&SYSTEM", "  ibrav = 0", "  nat = 24", "  ntyp = 6",
        "  ecutwfc = 50.0", "  ecutrho = 400.0",
        "  occupations = 'smearing'", "  smearing = 'mp'", "  degauss = 0.015",
        "  nspin = 2", f"  starting_magnetization(3) = {m3:+.2f}", f"  starting_magnetization(4) = {m4:+.2f}",
        *sym_lines, "/",
        "&ELECTRONS", "  conv_thr = 1.0d-8", "  mixing_beta = 0.25", "  electron_maxstep = 180", *start_lines, "/",
        *ions_block, "ATOMIC_SPECIES", *sp_block, "CELL_PARAMETERS angstrom",
    ] + [f"  {v[0]:.10f} {v[1]:.10f} {v[2]:.10f}" for v in cell] + ["ATOMIC_POSITIONS angstrom"] + [
        f"  {s:3s} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}" for s, p in zip(sp_afm, cart)
    ] + ["K_POINTS crystal", f"  {len(kpts)}"] + [
        f"  {u:.10f} {v:.10f} {w:.10f} {wt:.10f}" for u, v, w, wt in kpts
    ] + ["HUBBARD (ortho-atomic)", "  U Ni1-3d 4.0", "  U Ni2-3d 4.0"]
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
            proc = subprocess.Popen(mpi_cmd + [str(QE_BIN / "pw.x"), "-nk", "2"], stdin=fi, stdout=fo, stderr=subprocess.STDOUT, env=env)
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
    e_ry = float(me[-1]); e_ev = e_ry * RY_TO_EV
    forces = parse_forces_ev_a(txt, 24)
    ma = re.findall(r"absolute magnetization\s+=\s+([-0-9.]+)", txt)
    mt = re.findall(r"total magnetization\s+=\s+([-0-9.]+)", txt)
    ni_h = parse_ni_hubbard(txt)
    e_u = parse_hubbard_energy_ev(txt)
    pblocks = re.findall(r"ATOMIC_POSITIONS\s*\(angstrom\)\s*\n((?:\s*\S+\s+[-0-9.eE+]+\s+[-0-9.eE+]+\s+[-0-9.eE+]+\s*\n){24})", txt)
    cart_f = np.array([list(map(float, ln.split()[1:4])) for ln in pblocks[-1].strip().splitlines()], float) if pblocks else np.array(cart, float)
    dt = round(time.time() - t0, 1)
    scf_ok = ("convergence has been achieved" in txt.lower()) and not timed_out
    bfgs_ok = ("bfgs converged" in txt.lower()) if calc == "relax" else None
    rec = {
        "tag": tag, "calc": calc, "mag_mode": mag_mode,
        "scf_converged": scf_ok, "bfgs_converged": bfgs_ok, "timed_out": timed_out,
        "e_tot_ry": e_ry, "e_tot_ev": e_ev, "e_ev_per_atom": e_ev / 24.0,
        "e_hubbard_ev": e_u, "abs_mag_per_ni_cell": round(float(ma[-1]) / 4.0, 5) if ma else None,
        "tot_mag_bohr": round(float(mt[-1]), 5) if mt else None, "ni_hubbard": ni_h,
        "fmax_ev_a": round(float(np.max(np.abs(forces))), 6),
        "coords_cart_ang": np.round(cart_f, 8).tolist(), "elapsed_s": dt,
    }
    print(f"  [OK {tag:18s}] E_ry={e_ry:.8f} | bfgs={bfgs_ok} | fmax={rec['fmax_ev_a']:.5f} | ni={ {k:v['mag'] for k,v in ni_h.items()} } ({dt}s)", flush=True)
    return rec, cart_f, (tmp if keep_outdir else None)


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
    sc_cell = np.array(ph_data["cell_ang"], float)
    sp_afm = ph_data["species_afm"]
    sp_nm = [re.sub(r"\d+$", "", s) for s in sp_afm]
    nums = [ZMAP[s] for s in sp_nm]
    masses_arr = np.array([MASSES[s] for s in sp_nm])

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

    u_modes = {}
    for mi in range(6):
        v = evecs[:, mi].reshape(24, 3).real
        u = v / np.sqrt(masses_arr)[:, None]
        u /= max(float(np.max(np.linalg.norm(u, axis=1))), 1e-12)
        u_modes[mi] = u

    cart_p = np.array(SEED["v31_ccce_cart_ang"], float)
    kpts_9 = ccce_sheared_kmesh_9()

    out = {
        "method": "v4.0 Job 4B1: unconstrained (nosym=.true.) BFGS relaxations of Q1 (in-phase breathing), Q2 (non-rigid O_ap+O_eq), and mixed Q1+Q2 (testing Q1*Q2*Q4 improper polarity!) at 50/400 Ry on exact 8/8 sheared 9-kpt mesh + matched FM exchange on winning descendant",
        "cell_ang_rh": np.round(sc_cell, 8).tolist(),
        "descendants": {},
    }
    def _save():
        (OUT_DIR / "v40_job4b1_descendants.json").write_text(json.dumps(out, indent=2) + "\n")

    # 1. Matched parent SCF (nosym=.false., keeps outdir for startingpot='file'!)
    print("\n=== Step 1: Matched Ccce parent SCF (50/400 Ry, sheared 9-kpt, keep outdir) ===", flush=True)
    r_p, _, base_dir = run_pw("parent_ccce", "scf", sc_cell, sp_afm, cart_p, kpts_9, upfs, pdir, mpi_cmd, env,
                              nosym=False, keep_outdir=True, timeout_s=1600)
    r_p["geom"] = analyze_geometry(sc_cell, cart_p, sp_nm, nums, cart_p, u_modes, spglib)
    out["parent_ccce"] = r_p
    _save()

    # 2. Unconstrained BFGS relaxations: Mixed Q1+Q2 FIRST (highest scientific value!), then pure Q1, then pure Q2!
    seeds = [
        ("mix_Q1_Q2", +0.015 * u_modes[1] + 0.040 * u_modes[2], 1800),
        ("pure_Q1",   +0.015 * u_modes[1],                      1500),
        ("pure_Q2",   +0.040 * u_modes[2],                      1500),
    ]
    best_name, best_e, best_cart = "parent_ccce", r_p["e_tot_ry"], cart_p
    for name, disp, tmax in seeds:
        print(f"\n=== Relaxing {name} (nosym=.true., seeded from Ccce) ===", flush=True)
        try:
            r_rel, cart_f, _ = run_pw(f"rel_{name}", "relax", sc_cell, sp_afm, cart_p + disp, kpts_9, upfs, pdir, mpi_cmd, env,
                                      nosym=True, forc_conv_thr="2.0d-4", nstep=18, seed_outdir=base_dir, timeout_s=tmax)
            # Run clean matched final SCF at relaxed coords so energy/forces are strictly matched!
            r_scf, _, _ = run_pw(f"scf_{name}", "scf", sc_cell, sp_afm, cart_f, kpts_9, upfs, pdir, mpi_cmd, env,
                                 nosym=True, seed_outdir=base_dir, timeout_s=1000)
            geom = analyze_geometry(sc_cell, cart_f, sp_nm, nums, cart_p, u_modes, spglib)
            de_cell = (r_scf["e_tot_ry"] - r_p["e_tot_ry"]) * RY_TO_EV * 1000.0
            de_at = de_cell / 24.0
            entry = {
                "relax": r_rel, "matched_scf": r_scf, "geom": geom,
                "dE_vs_ccce_mev_cell": round(de_cell, 4), "dE_vs_ccce_mev_at": round(de_at, 5),
            }
            out["descendants"][name] = entry
            print(f"  ==> {name}: dE={de_at:+.4f} meV/at ({de_cell:+.2f} meV/cell) | sg(1e-3)={geom['spglib_1e3']} | br={geom['bridge_angles_deg']} | amps={geom['mode_amplitudes_rel_parent']}", flush=True)
            if r_scf["e_tot_ry"] < best_e:
                best_e, best_name, best_cart = r_scf["e_tot_ry"], name, cart_f
            _save()
        except Exception as e:
            print(f"  [ERROR {name}] {e}", flush=True)
            out["descendants"][name] = {"error": str(e)}
            _save()

    # 3. Matched FM SCF on the winning descendant to verify interlayer exchange Delta E_perp!
    if best_name != "parent_ccce":
        print(f"\n=== Step 3: Matched FM SCF on winning descendant ({best_name}) ===", flush=True)
        try:
            r_fm, _, _ = run_pw(f"fm_{best_name}", "scf", sc_cell, sp_afm, best_cart, kpts_9, upfs, pdir, mpi_cmd, env,
                                mag_mode="fm", nosym=True, timeout_s=1400)
            de_perp = (r_fm["e_tot_ry"] - best_e) * RY_TO_EV * 1000.0 / 2.0
            out["winning_fm_exchange"] = {
                "winner": best_name, "fm_scf": r_fm,
                "dE_perp_mev_per_bridge": round(de_perp, 3),
            }
            print(f"  ==> Winning {best_name} Delta E_perp = {de_perp:+.3f} meV/bridge!", flush=True)
            _save()
        except Exception as e:
            print(f"  [ERROR FM] {e}", flush=True)
            out["winning_fm_exchange"] = {"error": str(e)}
            _save()

    if base_dir is not None: shutil.rmtree(base_dir, ignore_errors=True)
    print("\nALL JOB 4B1 DESCENDANT RELAXATIONS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
'''


def main() -> None:
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    seed = {
        "phon": json.loads(PHON_JSON.read_text()),
        "v31_ccce_cart_ang": json.loads(V31_CCCE_JSON.read_text())["ccce_relaxed_afm"]["coords_cart_ang"],
    }
    remote = OUT_LOCAL / "_run_v40_job4b1.py"
    remote.write_text(REMOTE_TEMPLATE.replace("__SEED_JSON__", json.dumps(seed)))

    sess = f"sc-v40-4b1-{int(time.time()) % 10000}"
    print(f"Arming 115-min killswitch for v4.0 Job 4B1 ({sess})...", flush=True)
    with ColabSessionGuard(session=sess, gpu="CPU_HIGHMEM", fallback_gpus=(), alloc_timeout_s=90, ttl_minutes=115) as cb:
        print(f"Active '{cb.session}' on {cb.allocated_gpu}", flush=True)
        time.sleep(5)
        rc = 1
        try:
            res = cb.exec_file(remote, timeout_s=6600, stream=True)
            rc = res.returncode
        finally:
            try:
                cb.download("/content/p10_v40_4b1/v40_job4b1_descendants.json", OUT_LOCAL / "v40_job4b1_descendants.json")
                print("[OK] Downloaded v40_job4b1_descendants.json", flush=True)
            except Exception as e:
                print(f"[WARN] download failed: {e}", flush=True)
        if rc != 0:
            raise RuntimeError(f"v4.0 Job 4B1 failed rc={rc}")
    remote.unlink(missing_ok=True)
    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)


if __name__ == "__main__":
    main()
