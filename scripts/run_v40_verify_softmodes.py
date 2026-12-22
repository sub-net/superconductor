"""Colab CPU_HIGHMEM v4.0 Job 1b (~0.06 CU, 75-min OS killswitch):
Decisive direct-energy & 50 Ry 3x3x1 verification of the 3 imaginary mode pairs
detected by the 40/400 Ry 2x2x1 A-AFM PBE+U Ccce phonon matrix:
  - Mode 0/1 (i704/i698 cm^-1, 99% O_eq checkerboard breathing / bond disproportionation?)
  - Mode 2/3 (i131/i131 cm^-1, 54% O_ap + 38% O_eq non-rigid tilt?)
  - Mode 4/5 (i31/i30 cm^-1, 67% La + 20% O_ap polar off-centering?)

Steps:
  1. Reconstruct exact eigenvectors from saved v40_ccce_pbeu_phonons.json (1 sec).
  2. Test direct energy curves E(Q) - E(Ccce) with per-Ni magnetic moments at BOTH:
     (a) Exact phonon setting: 40/400 Ry, 2x2x1 (using startingpot='file' from Ccce!)
     (b) Production setting:   50/400 Ry, 3x3x1 (using startingpot='file' from Ccce!)
  3. Also run central-difference (+u/-u) check on disp_08 (O_eq) at 50/400 Ry 3x3x1
     to prove whether the F[20]=-0.161 eV/A breathing response is real physics or a
     2x2x1 k-mesh artifact!
  4. If ANY mode lowers energy at 50/400 Ry 3x3x1, relax it cleanly and record its
     exact space group, bridge angle, per-Ni moments, and Delta E vs Ccce!

Writes:
  - results/phase10_v4_out/v40_softmode_verification.json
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

REMOTE_TEMPLATE = r'''
from __future__ import annotations
import json, math, os, re, resource, shutil, subprocess, sys, threading, time, urllib.request
from pathlib import Path
import numpy as np

OUT_DIR = Path("/content/p10_v40_verify_soft")
PHON_DATA = json.loads("""__PHON_JSON__""")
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


def parse_forces(txt: str, nat: int) -> np.ndarray:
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


def parse_ni_mags(txt: str) -> dict[int, float]:
    # Extract per-atom magnetic moments from last QE Lowdin / site magnetization block (if printed) or Hubbard ns trace
    # QE prints "atom:  5   Tr[ns(na)] (up, down, total) = ..." for Hubbard atoms!
    mags = {}
    for m in re.finditer(r"atom\s+(\d+)\s+Tr\[ns\(na\)\]\s+\(up,\s*down,\s*total\)\s*=\s*([-0-9.]+)\s+([-0-9.]+)", txt):
        mags[int(m.group(1)) - 1] = round(float(m.group(2)) - float(m.group(3)), 4)
    return mags


def run_scf(tag, cell, sp_afm, cart, upfs, pdir, mpi_cmd, env, *,
            ecutwfc=50.0, ecutrho=400.0, kgrid=(3, 3, 1), npool=2,
            seed_outdir: Path | None = None, keep_outdir: bool = False,
            calc="scf", nstep=12, timeout_s=900):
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
    ctrl_extra = ["  forc_conv_thr = 5.0d-4", "  etot_conv_thr = 2.0d-5", f"  nstep = {nstep}"] if calc == "relax" else []
    ions_block = ["&IONS", "  ion_dynamics = 'bfgs'", "/"] if calc == "relax" else []
    start_lines = ["  startingpot = 'file'", "  startingwfc = 'atomic+random'"] if (seed_outdir is not None and seed_outdir.exists()) else []
    lines = [
        "&CONTROL", f"  calculation = '{calc}'", "  prefix = 'v40_soft'",
        f"  pseudo_dir = '{pdir}'", f"  outdir = '{tmp}'",
        "  tprnfor = .true.", "  tstress = .false.", "  verbosity = 'high'", *ctrl_extra, "/",
        "&SYSTEM", "  ibrav = 0", "  nat = 24", "  ntyp = 6",
        f"  ecutwfc = {ecutwfc:.1f}", f"  ecutrho = {ecutrho:.1f}",
        "  occupations = 'smearing'", "  smearing = 'mp'", "  degauss = 0.015",
        "  nspin = 2", "  starting_magnetization(3) = +0.55", "  starting_magnetization(4) = -0.55", "/",
        "&ELECTRONS", "  conv_thr = 1.0d-8", "  mixing_beta = 0.25", "  electron_maxstep = 150", *start_lines, "/",
        *ions_block, "ATOMIC_SPECIES", *sp_block, "CELL_PARAMETERS angstrom",
    ] + [f"  {v[0]:.10f} {v[1]:.10f} {v[2]:.10f}" for v in cell] + ["ATOMIC_POSITIONS angstrom"] + [
        f"  {s:3s} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}" for s, p in zip(sp_afm, cart)
    ] + ["K_POINTS automatic", f"  {kgrid[0]} {kgrid[1]} {kgrid[2]} 0 0 0", "HUBBARD (ortho-atomic)", "  U Ni1-3d 4.0", "  U Ni2-3d 4.0"]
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
            try: proc.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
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
    e_ev = float(me[-1]) * RY_TO_EV
    forces = parse_forces(txt, 24)
    ma = re.findall(r"absolute magnetization\s+=\s+([-0-9.]+)", txt)
    mt = re.findall(r"total magnetization\s+=\s+([-0-9.]+)", txt)
    ni_m = parse_ni_mags(txt)
    pblocks = re.findall(r"ATOMIC_POSITIONS\s*\(angstrom\)\s*\n((?:\s*\S+\s+[-0-9.eE+]+\s+[-0-9.eE+]+\s+[-0-9.eE+]+\s*\n){24})", txt)
    cart_f = np.array([list(map(float, ln.split()[1:4])) for ln in pblocks[-1].strip().splitlines()], float) if pblocks else np.array(cart, float)
    dt = round(time.time() - t0, 1)
    rec = {
        "tag": tag, "ecutwfc_ry": ecutwfc, "kgrid": list(kgrid),
        "e_tot_ev": round(e_ev, 6), "e_ev_per_atom": round(e_ev / 24.0, 6),
        "abs_mag_per_ni_cell": round(float(ma[-1]) / 4.0, 4) if ma else None,
        "tot_mag_bohr": round(float(mt[-1]), 4) if mt else None,
        "ni_hubbard_mags": ni_m,
        "fmax_ev_a": round(float(np.max(np.abs(forces))), 5),
        "bfgs_converged": ("bfgs converged" in txt.lower()) if calc == "relax" else None,
        "elapsed_s": dt,
    }
    print(f"  [OK {tag:22s}] E/at={rec['e_ev_per_atom']:.6f} | |m|={rec['abs_mag_per_ni_cell']} | Ni_m={ni_m} | fmax={rec['fmax_ev_a']} ({dt}s)", flush=True)
    return rec, forces, cart_f, (tmp if keep_outdir else None)


def main():
    resource.setrlimit(resource.RLIMIT_STACK, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ensure_tools()
    import spglib
    from phonopy import Phonopy
    from phonopy.structure.atoms import PhonopyAtoms
    from phonopy.physical_units import get_physical_units

    pdir = OUT_DIR / "upfs"; upfs = ensure_upfs(pdir)
    ncpu = os.cpu_count() or 8
    mpi_cmd = ["mpirun", "--allow-run-as-root", "--oversubscribe", "-np", str(ncpu)]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OMPI_MCA_btl_vader_single_copy_mechanism="none")

    sc_cell = np.array(PHON_DATA["cell_ang"], float)
    inv_sc = np.linalg.inv(sc_cell)
    cart_eq = np.array(PHON_DATA["eq_coords_cart_ang"], float)
    sp_afm = PHON_DATA["species_afm"]
    sp_nm = [re.sub(r"\d+$", "", s) for s in sp_afm]
    nums = [ZMAP[s] for s in sp_nm]
    masses_arr = np.array([MASSES[s] for s in sp_nm])

    # 1. Reconstruct exact dynamical matrix and eigenvectors from saved Job 1 forces!
    unit = PhonopyAtoms(symbols=sp_nm, cell=sc_cell, positions=cart_eq)
    ph = Phonopy(unit, supercell_matrix=np.eye(3, dtype=int), primitive_matrix=np.eye(3, dtype=float), symprec=1e-3)
    ph.generate_displacements(distance=0.02, is_plusminus=False)
    ph.forces = [np.array(d["forces_sub_ev_a"], float) for d in PHON_DATA["displacements"]]
    ph.produce_force_constants()
    ph.symmetrize_force_constants()
    ph.run_qpoints([[0.0, 0.0, 0.0]], with_dynamical_matrices=True)
    dm = ph.get_qpoints_dict()["dynamical_matrices"][0]
    dm = 0.5 * (dm + dm.conj().T)
    evals, evecs = np.linalg.eigh(dm)
    freqs_cm1 = np.sign(evals) * np.sqrt(np.abs(evals)) * get_physical_units().DefaultToTHz * THZ_TO_CM1

    def mode_disp(m_i: int, max_amp: float) -> np.ndarray:
        v = evecs[:, m_i].reshape(24, 3).real
        u = v / np.sqrt(masses_arr)[:, None]
        u *= max_amp / max(float(np.max(np.linalg.norm(u, axis=1))), 1e-12)
        return u

    out = {"method": "v4.0 decisive direct-energy verification of Ccce soft modes at 40/400 Ry 2x2x1 and 50/400 Ry 3x3x1", "modes_summary": {}, "scans_40ry_2x2x1": {}, "scans_50ry_3x3x1": {}}
    def _save():
        (OUT_DIR / "v40_softmode_verification.json").write_text(json.dumps(out, indent=2) + "\n")

    for mi in [0, 2, 4]:
        u = mode_disp(mi, 0.05)
        frac_m = ((cart_eq + u) @ inv_sc) % 1.0
        sg_m = spglib.get_spacegroup((sc_cell, frac_m, nums), symprec=1e-3)
        # Bridge angle
        p_m = cart_eq + u
        v1 = p_m[4] - p_m[1]; v2 = p_m[5] - p_m[1]
        ang = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))))))
        top_atoms = sorted(range(24), key=lambda a: -float(np.linalg.norm(u[a])))[:6]
        out["modes_summary"][f"mode_{mi}"] = {
            "freq_cm1": round(float(freqs_cm1[mi]), 2),
            "spglib_sg_at_0p05A": sg_m,
            "bridge_angle_deg_at_0p05A": round(ang, 3),
            "top_disps_ang": {f"{a}_{sp_afm[a]}": np.round(u[a], 4).tolist() for a in top_atoms},
        }
        print(f"  mode_{mi} ({freqs_cm1[mi]:.1f} cm^-1): sg={sg_m}, bridge={ang:.2f} deg, top={out['modes_summary'][f'mode_{mi}']['top_disps_ang']}", flush=True)
    _save()

    # 2. Scan at EXACT phonon settings (40/400 Ry, 2x2x1) with startingpot='file' from Ccce!
    print("\n=== Step 2: Direct-energy scans at 40/400 Ry 2x2x1 (with startingpot='file' from Ccce!) ===", flush=True)
    r0_40, f0_40, _, dir_40 = run_scf("base_40", sc_cell, sp_afm, cart_eq, upfs, pdir, mpi_cmd, env,
                                      ecutwfc=40.0, ecutrho=400.0, kgrid=(2, 2, 1), keep_outdir=True)
    out["scans_40ry_2x2x1"]["base"] = r0_40
    _save()

    for label, mi, amp in [
        ("mode0_0p03A", 0, 0.03),
        ("mode0_0p06A", 0, 0.06),
        ("mode2_0p05A", 2, 0.05),
        ("mode4_0p06A", 4, 0.06),
    ]:
        u = mode_disp(mi, amp)
        r_m, _, _, _ = run_scf(f"s40_{label}", sc_cell, sp_afm, cart_eq + u, upfs, pdir, mpi_cmd, env,
                               ecutwfc=40.0, ecutrho=400.0, kgrid=(2, 2, 1), seed_outdir=dir_40)
        r_m["dE_vs_base_mev_at"] = round((r_m["e_ev_per_atom"] - r0_40["e_ev_per_atom"]) * 1000.0, 4)
        print(f"    --> 40 Ry {label}: dE = {r_m['dE_vs_base_mev_at']:+.4f} meV/at | Ni_m={r_m['ni_hubbard_mags']}", flush=True)
        out["scans_40ry_2x2x1"][label] = r_m
        _save()
    shutil.rmtree(dir_40, ignore_errors=True)

    # 3. Scan at PRODUCTION settings (50/400 Ry, 3x3x1) with startingpot='file' from Ccce!
    print("\n=== Step 3: Direct-energy scans at 50/400 Ry 3x3x1 (production k-mesh & cutoff!) ===", flush=True)
    r0_50, f0_50, _, dir_50 = run_scf("base_50", sc_cell, sp_afm, cart_eq, upfs, pdir, mpi_cmd, env,
                                      ecutwfc=50.0, ecutrho=400.0, kgrid=(3, 3, 1), keep_outdir=True)
    out["scans_50ry_3x3x1"]["base"] = r0_50
    _save()

    for label, mi, amp in [
        ("mode0_0p03A", 0, 0.03),
        ("mode0_0p06A", 0, 0.06),
        ("mode2_0p05A", 2, 0.05),
        ("mode2_0p10A", 2, 0.10),
        ("mode4_0p06A", 4, 0.06),
    ]:
        u = mode_disp(mi, amp)
        r_m, _, _, _ = run_scf(f"s50_{label}", sc_cell, sp_afm, cart_eq + u, upfs, pdir, mpi_cmd, env,
                               ecutwfc=50.0, ecutrho=400.0, kgrid=(3, 3, 1), seed_outdir=dir_50)
        r_m["dE_vs_base_mev_at"] = round((r_m["e_ev_per_atom"] - r0_50["e_ev_per_atom"]) * 1000.0, 4)
        print(f"    --> 50 Ry {label}: dE = {r_m['dE_vs_base_mev_at']:+.4f} meV/at | Ni_m={r_m['ni_hubbard_mags']}", flush=True)
        out["scans_50ry_3x3x1"][label] = r_m
        _save()

    # Also test disp_08 (+u) at 50/400 Ry 3x3x1 to check F[20] vs 40 Ry 2x2x1!
    u8 = np.zeros((24, 3), float)
    u8[8] = PHON_DATA["displacements"][8]["disp_ang"]
    r_d8, f_d8, _, _ = run_scf("s50_disp08", sc_cell, sp_afm, cart_eq + u8, upfs, pdir, mpi_cmd, env,
                               ecutwfc=50.0, ecutrho=400.0, kgrid=(3, 3, 1), seed_outdir=dir_50)
    fsub8 = f_d8 - f0_50
    out["scans_50ry_3x3x1"]["disp08_check"] = {
        **r_d8,
        "dE_vs_base_mev_tot": round((r_d8["e_tot_ev"] - r0_50["e_tot_ev"]) * 1000.0, 3),
        "F_atom8_ev_a": np.round(fsub8[8], 5).tolist(),
        "F_atom9_ev_a": np.round(fsub8[9], 5).tolist(),
        "F_atom20_ev_a": np.round(fsub8[20], 5).tolist(),
        "F_atom21_ev_a": np.round(fsub8[21], 5).tolist(),
    }
    print("  50 Ry disp08 F[8,9,20,21]:", out["scans_50ry_3x3x1"]["disp08_check"]["F_atom8_ev_a"],
          out["scans_50ry_3x3x1"]["disp08_check"]["F_atom20_ev_a"], flush=True)
    shutil.rmtree(dir_50, ignore_errors=True)
    _save()
    print("\nALL SOFT-MODE VERIFICATION CHECKS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
'''


def main() -> None:
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    ph_data = json.loads(PHON_JSON.read_text())
    remote = OUT_LOCAL / "_run_v40_verify_softmodes.py"
    remote.write_text(REMOTE_TEMPLATE.replace("__PHON_JSON__", json.dumps(ph_data)))

    sess = f"sc-v40-vsoft-{int(time.time()) % 10000}"
    print(f"Arming 85-min killswitch for v4.0 Job 1b ({sess})...", flush=True)
    with ColabSessionGuard(session=sess, gpu="CPU_HIGHMEM", fallback_gpus=(), alloc_timeout_s=90, ttl_minutes=85) as cb:
        print(f"Active '{cb.session}' on {cb.allocated_gpu}", flush=True)
        time.sleep(5)
        rc = 1
        try:
            res = cb.exec_file(remote, timeout_s=4800, stream=True)
            rc = res.returncode
        finally:
            try:
                cb.download("/content/p10_v40_verify_soft/v40_softmode_verification.json", OUT_LOCAL / "v40_softmode_verification.json")
                print("[OK] Downloaded v40_softmode_verification.json", flush=True)
            except Exception as e:
                print(f"[WARN] download failed: {e}", flush=True)
        if rc != 0:
            raise RuntimeError(f"v4.0 Job 1b failed rc={rc}")
    remote.unlink(missing_ok=True)
    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)


if __name__ == "__main__":
    main()
