"""Colab CPU_HIGHMEM v4.0 Job 4A2-v2 (~0.09 CU, 120-min OS killswitch):
Astra xhigh Section 2.4 controlled sensitivity sequence on TRUE v31 50 Ry Ccce geometry
using exact 8/8 symmetry-complete sheared 9-kpt Ccce mesh (nosym=.true., startingpot='file'
seeded from each matched Q=0), targeting the two confirmed unstable modes (mode_1 and mode_2):
  1. Pure smearing check (50/400 Ry, degauss=0.008 Ry, U=4.0 eV): Q=0, mode_1(+0.015 A)
  2. Pure U-sensitivity  (50/400 Ry, degauss=0.008 Ry, U=3.0 eV): Q=0 (seeded from U=4), mode_1(+0.015 A), mode_2(+0.030 A)
  3. Pure cutoff + 55 Ry hull check (55/440 Ry, degauss=0.015 Ry, U=4.0 eV): Q=0, mode_1(+0.015 A)

Saves full-precision Ry energies, ALL 24 Cartesian forces, force projections onto modes 0..5,
parsed Tr[ns] for all 4 Ni sites, AND Hubbard energy E_U!

Writes:
  - results/phase10_v4_out/v40_job4a2_sensitivity.json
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

OUT_DIR = Path("/content/p10_v40_4a2")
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
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "phonopy"])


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
            ecutwfc=50.0, ecutrho=400.0, degauss=0.008, u_ni=4.0, nosym=False,
            seed_outdir: Path | None = None, keep_outdir: bool = False, timeout_s=1000):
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
        "&CONTROL", "  calculation = 'scf'", "  prefix = 'v40_4a2'",
        f"  pseudo_dir = '{pdir}'", f"  outdir = '{tmp}'",
        "  tprnfor = .true.", "  tstress = .false.", "  verbosity = 'high'", "/",
        "&SYSTEM", "  ibrav = 0", "  nat = 24", "  ntyp = 6",
        f"  ecutwfc = {ecutwfc:.1f}", f"  ecutrho = {ecutrho:.1f}",
        "  occupations = 'smearing'", "  smearing = 'mp'", f"  degauss = {degauss:.4f}",
        "  nspin = 2", "  starting_magnetization(3) = +0.55", "  starting_magnetization(4) = -0.55",
        *sym_lines, "/",
        "&ELECTRONS", "  conv_thr = 1.0d-8", "  mixing_beta = 0.25", "  electron_maxstep = 180", *start_lines, "/",
        "ATOMIC_SPECIES", *sp_block, "CELL_PARAMETERS angstrom",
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
    mt = re.findall(r"total magnetization\s+=\s+([-0-9.]+)", txt)
    ni_h = parse_ni_hubbard(txt)
    e_u = parse_hubbard_energy_ev(txt)
    dt = round(time.time() - t0, 1)
    scf_ok = ("convergence has been achieved" in txt.lower()) and not timed_out
    rec = {
        "tag": tag, "ecutwfc_ry": ecutwfc, "ecutrho_ry": ecutrho, "degauss_ry": degauss, "u_ni_ev": u_ni,
        "scf_converged": scf_ok, "e_tot_ry": e_ry, "e_tot_ev": e_ev, "e_ev_per_atom": e_ev / 24.0,
        "e_hubbard_ev": e_u, "abs_mag_per_ni_cell": round(float(ma[-1]) / 4.0, 5) if ma else None,
        "tot_mag_bohr": round(float(mt[-1]), 5) if mt else None, "ni_hubbard": ni_h,
        "fmax_ev_a": round(float(np.max(np.abs(forces))), 6),
        "forces_ev_a": np.round(forces, 8).tolist(), "elapsed_s": dt,
    }
    print(f"  [OK {tag:22s}] E_ry={e_ry:.8f} | E_U={e_u} | |m|={rec['abs_mag_per_ni_cell']} | ni={ {k:v['mag'] for k,v in ni_h.items()} } ({dt}s)", flush=True)
    return rec, forces, (tmp if keep_outdir else None)


def main():
    resource.setrlimit(resource.RLIMIT_STACK, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ensure_tools()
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

    cart_v31 = np.array(SEED["v31_ccce_cart_ang"], float)
    kpts_9 = ccce_sheared_kmesh_9()

    out = {"method": "v4.0 Job 4A2: controlled smearing (0.008 Ry), U (3.0 eV), and cutoff (55/440 Ry) sensitivity on TRUE 50 Ry Ccce using exact 8/8 sheared 9-kpt mesh", "suites": {}}
    def _save():
        (OUT_DIR / "v40_job4a2_sensitivity.json").write_text(json.dumps(out, indent=2) + "\n")

    suites = [
        ("smear_0p008_U4_50ry", 50.0, 400.0, 0.008, 4.0, False, [("m1_0p015", 1, 0.015)]),
        ("smear_0p008_U3_50ry", 50.0, 400.0, 0.008, 3.0, True,  [("m1_0p015", 1, 0.015), ("m2_0p030", 2, 0.030)]),
        ("cutoff_55ry_U4_0p015", 55.0, 440.0, 0.015, 4.0, False, [("m1_0p015", 1, 0.015)]),
    ]
    prev_dir0 = None
    for sname, ecut, erho, deg, uni, seed_from_prev, probes in suites:
        print(f"\n=== Suite: {sname} (ecut={ecut}, degauss={deg}, U={uni}) ===", flush=True)
        srec = {}
        try:
            bseed = prev_dir0 if (seed_from_prev and prev_dir0 is not None and prev_dir0.exists()) else None
            r0, f0, dir0 = run_scf(f"{sname}_base", sc_cell, sp_afm, cart_v31, kpts_9, upfs, pdir, mpi_cmd, env,
                                   ecutwfc=ecut, ecutrho=erho, degauss=deg, u_ni=uni, nosym=False,
                                   seed_outdir=bseed, keep_outdir=True, timeout_s=2100)
            if prev_dir0 is not None and prev_dir0 != dir0:
                shutil.rmtree(prev_dir0, ignore_errors=True)
            prev_dir0 = dir0
            srec["base"] = r0
            out["suites"][sname] = srec
            _save()
            for plbl, mi, amp in probes:
                rm, fm, _ = run_scf(f"{sname}_{plbl}", sc_cell, sp_afm, cart_v31 + amp * u_modes[mi], kpts_9, upfs, pdir, mpi_cmd, env,
                                    ecutwfc=ecut, ecutrho=erho, degauss=deg, u_ni=uni, nosym=True, seed_outdir=dir0, timeout_s=1300)
                de_cell = (rm["e_tot_ry"] - r0["e_tot_ry"]) * RY_TO_EV * 1000.0
                de_at = de_cell / 24.0
                df_proj = -float(np.sum(u_modes[mi] * (fm - f0))) / amp
                ke = 2.0 * (de_cell / 1000.0) / (amp * amp)
                rm["dE_mev_at"] = round(de_at, 5)
                rm["dE_mev_cell"] = round(de_cell, 4)
                rm["K_E_ev_a2"] = round(ke, 4)
                rm["K_F_ev_a2"] = round(df_proj, 4)
                rm["K_harm_ev_a2"] = round(2.0 * ke - df_proj, 4)
                rm["dE_hubbard_mev_cell"] = round((rm["e_hubbard_ev"] - r0["e_hubbard_ev"]) * 1000.0, 4) if (rm["e_hubbard_ev"] is not None and r0["e_hubbard_ev"] is not None) else None
                rm["dF_projs_ev_a"] = {f"u{j}_dot_F": round(float(np.sum(u_modes[j] * (fm - f0))), 7) for j in range(6)}
                print(f"    --> {sname}/{plbl}: dE={rm['dE_mev_at']:+.4f} meV/at | K_E={rm['K_E_ev_a2']} K_F={rm['K_F_ev_a2']} K_harm={rm['K_harm_ev_a2']} | dE_U={rm['dE_hubbard_mev_cell']} meV", flush=True)
                srec[plbl] = rm
                _save()
        except Exception as e:
            print(f"  [ERROR {sname}] {e}", flush=True)
            srec["error"] = str(e)
            out["suites"][sname] = srec
            _save()
    if prev_dir0 is not None:
        shutil.rmtree(prev_dir0, ignore_errors=True)

    print("\nALL JOB 4A2 SENSITIVITY SUITES COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
'''


def main() -> None:
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    seed = {
        "phon": json.loads(PHON_JSON.read_text()),
        "v31_ccce_cart_ang": json.loads(V31_CCCE_JSON.read_text())["ccce_relaxed_afm"]["coords_cart_ang"],
    }
    remote = OUT_LOCAL / "_run_v40_job4a2.py"
    remote.write_text(REMOTE_TEMPLATE.replace("__SEED_JSON__", json.dumps(seed)))

    sess = f"sc-v40-4a2-{int(time.time()) % 10000}"
    print(f"Arming 120-min killswitch for v4.0 Job 4A2-v2 ({sess})...", flush=True)
    with ColabSessionGuard(session=sess, gpu="CPU_HIGHMEM", fallback_gpus=(), alloc_timeout_s=90, ttl_minutes=120) as cb:
        print(f"Active '{cb.session}' on {cb.allocated_gpu}", flush=True)
        time.sleep(5)
        rc = 1
        try:
            res = cb.exec_file(remote, timeout_s=6900, stream=True)
            rc = res.returncode
        finally:
            try:
                cb.download("/content/p10_v40_4a2/v40_job4a2_sensitivity.json", OUT_LOCAL / "v40_job4a2_sensitivity.json")
                print("[OK] Downloaded v40_job4a2_sensitivity.json", flush=True)
            except Exception as e:
                print(f"[WARN] download failed: {e}", flush=True)
        if rc != 0:
            raise RuntimeError(f"v4.0 Job 4A2 failed rc={rc}")
    remote.unlink(missing_ok=True)
    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)


if __name__ == "__main__":
    main()
