"""Colab CPU_HIGHMEM v4.0 Job 1c (~0.04 CU, 65-min OS killswitch):
Completes the 50/400 Ry 3x3x1 soft-mode verification (merging into v40_softmode_verification.json):
  - base_50 (exact 50 Ry 3x3x1 Ccce reference, keeps outdir)
  - s50_mode0_0p03A (O_eq checkerboard breathing + exact per-Ni Hubbard Tr[ns] charge & spin disproportionation!)
  - s50_mode2_0p05A (non-rigid O_ap + O_eq C2/c bridge bending 177.2 deg at 50 Ry 3x3x1!)
  - s50_mode4_0p06A (polar Aea2 La + O_ap off-centering at 50 Ry 3x3x1!)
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
VSOFT_JSON = OUT_LOCAL / "v40_softmode_verification.json"

REMOTE_TEMPLATE = r'''
from __future__ import annotations
import json, math, os, re, resource, shutil, subprocess, sys, threading, time, urllib.request
from pathlib import Path
import numpy as np

OUT_DIR = Path("/content/p10_v40_vsoft50")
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


def parse_ni_hubbard(txt: str) -> dict[str, dict[str, float]]:
    # QE 7.2 format: "atom    5   Tr[ns(na)] (up, down, total) =   4.86485  3.25711  8.12196"
    # or "atom    5   Tr[ns(na)] =  ..."
    res = {}
    # Find last Hubbard occupation block
    blocks = re.split(r"--- exit write_ns ---|Tr\[ns\(na\)\]", txt)
    lines = [ln for ln in txt.splitlines() if "Tr[ns(" in ln or "magn=" in ln or "atom:" in ln]
    for ln in lines[-30:]:
        m = re.search(r"atom\s*:?\s*(\d+)\s+Tr\[ns\(na\)\][^\d-]*([-0-9.]+)\s+([-0-9.]+)\s+([-0-9.]+)", ln)
        if m:
            up, dn, tot = float(m.group(2)), float(m.group(3)), float(m.group(4))
            res[f"atom_{int(m.group(1))-1}"] = {"up": round(up, 4), "dn": round(dn, 4), "tot": round(tot, 4), "mag": round(up - dn, 4)}
    return res


def run_scf(tag, cell, sp_afm, cart, upfs, pdir, mpi_cmd, env, *, seed_outdir=None, keep_outdir=False, timeout_s=1000):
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
    lines = [
        "&CONTROL", "  calculation = 'scf'", "  prefix = 'v40_s50'",
        f"  pseudo_dir = '{pdir}'", f"  outdir = '{tmp}'",
        "  tprnfor = .true.", "  tstress = .false.", "  verbosity = 'high'", "/",
        "&SYSTEM", "  ibrav = 0", "  nat = 24", "  ntyp = 6",
        "  ecutwfc = 50.0", "  ecutrho = 400.0",
        "  occupations = 'smearing'", "  smearing = 'mp'", "  degauss = 0.015",
        "  nspin = 2", "  starting_magnetization(3) = +0.55", "  starting_magnetization(4) = -0.55", "/",
        "&ELECTRONS", "  conv_thr = 1.0d-8", "  mixing_beta = 0.25", "  electron_maxstep = 150", *start_lines, "/",
        "ATOMIC_SPECIES", *sp_block, "CELL_PARAMETERS angstrom",
    ] + [f"  {v[0]:.10f} {v[1]:.10f} {v[2]:.10f}" for v in cell] + ["ATOMIC_POSITIONS angstrom"] + [
        f"  {s:3s} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}" for s, p in zip(sp_afm, cart)
    ] + ["K_POINTS automatic", "  3 3 1 0 0 0", "HUBBARD (ortho-atomic)", "  U Ni1-3d 4.0", "  U Ni2-3d 4.0"]
    inp.write_text("\n".join(lines) + "\n")

    stop = threading.Event()
    def hb():
        while not stop.wait(45):
            if outp.exists():
                txt_ = outp.read_text(errors="ignore")
                it = len(re.findall(r"iteration #\s*\d+", txt_))
                print(f"  [hb {tag}] {int(time.time()-t0)}s | iters={it}", flush=True)
    th = threading.Thread(target=hb, daemon=True); th.start()
    try:
        with open(inp) as fi, open(outp, "w") as fo:
            proc = subprocess.Popen(mpi_cmd + [str(QE_BIN / "pw.x"), "-nk", "2"], stdin=fi, stdout=fo, stderr=subprocess.STDOUT, env=env)
            proc.wait(timeout=timeout_s)
    finally:
        stop.set(); th.join(timeout=2)

    txt = outp.read_text(errors="ignore")
    if not keep_outdir: shutil.rmtree(tmp, ignore_errors=True)
    me = re.findall(r"!\s+total energy\s+=\s+([-0-9.]+)\s+Ry", txt)
    if not me: raise RuntimeError(f"{tag} failed:\n" + txt[-800:])
    e_ev = float(me[-1]) * RY_TO_EV
    ma = re.findall(r"absolute magnetization\s+=\s+([-0-9.]+)", txt)
    mt = re.findall(r"total magnetization\s+=\s+([-0-9.]+)", txt)
    mf = re.findall(r"Total force\s+=\s+([0-9.]+)", txt)
    ni_h = parse_ni_hubbard(txt)
    if not ni_h:
        # Grab any raw Hubbard ns lines for diagnostic visibility
        ns_raw = [ln.strip() for ln in txt.splitlines() if "ns(" in ln or "Hubbard" in ln][-12:]
        print("  [diag ns lines]", ns_raw[:6], flush=True)
    dt = round(time.time() - t0, 1)
    rec = {
        "tag": tag, "ecutwfc_ry": 50.0, "kgrid": [3, 3, 1],
        "e_tot_ev": round(e_ev, 6), "e_ev_per_atom": round(e_ev / 24.0, 6),
        "abs_mag_per_ni_cell": round(float(ma[-1]) / 4.0, 4) if ma else None,
        "tot_mag_bohr": round(float(mt[-1]), 4) if mt else None,
        "total_force_ev_a": round(float(mf[-1]) * RY_BOHR_TO_EV_ANG, 5) if mf else None,
        "ni_hubbard": ni_h,
        "elapsed_s": dt,
    }
    print(f"  [OK {tag:18s}] E/at={rec['e_ev_per_atom']:.6f} | |m|={rec['abs_mag_per_ni_cell']} | ni_h={ni_h} ({dt}s)", flush=True)
    return rec, (tmp if keep_outdir else None)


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

    sc_cell = np.array(PHON_DATA["cell_ang"], float)
    cart_eq = np.array(PHON_DATA["eq_coords_cart_ang"], float)
    sp_afm = PHON_DATA["species_afm"]
    sp_nm = [re.sub(r"\d+$", "", s) for s in sp_afm]
    masses_arr = np.array([MASSES[s] for s in sp_nm])

    unit = PhonopyAtoms(symbols=sp_nm, cell=sc_cell, positions=cart_eq)
    ph = Phonopy(unit, supercell_matrix=np.eye(3, dtype=int), primitive_matrix=np.eye(3, dtype=float), symprec=1e-3)
    ph.generate_displacements(distance=0.02, is_plusminus=False)
    ph.forces = [np.array(d["forces_sub_ev_a"], float) for d in PHON_DATA["displacements"]]
    ph.produce_force_constants()
    ph.symmetrize_force_constants()
    ph.run_qpoints([[0.0, 0.0, 0.0]], with_dynamical_matrices=True)
    dm = ph.qpoints.dynamical_matrices[0]
    dm = 0.5 * (dm + dm.conj().T)
    _, evecs = np.linalg.eigh(dm)

    def mode_disp(m_i: int, max_amp: float) -> np.ndarray:
        v = evecs[:, m_i].reshape(24, 3).real
        u = v / np.sqrt(masses_arr)[:, None]
        u *= max_amp / max(float(np.max(np.linalg.norm(u, axis=1))), 1e-12)
        return u

    out = {"scans_50ry_3x3x1": {}}
    def _save():
        (OUT_DIR / "v40_vsoft50.json").write_text(json.dumps(out, indent=2) + "\n")

    r0, dir_50 = run_scf("base_50", sc_cell, sp_afm, cart_eq, upfs, pdir, mpi_cmd, env, keep_outdir=True)
    out["scans_50ry_3x3x1"]["base"] = r0
    _save()

    for label, mi, amp in [
        ("mode0_0p03A", 0, 0.03),
        ("mode2_0p05A", 2, 0.05),
        ("mode4_0p06A", 4, 0.06),
    ]:
        u = mode_disp(mi, amp)
        rm, _ = run_scf(f"s50_{label}", sc_cell, sp_afm, cart_eq + u, upfs, pdir, mpi_cmd, env, seed_outdir=dir_50)
        rm["dE_vs_base_mev_at"] = round((rm["e_ev_per_atom"] - r0["e_ev_per_atom"]) * 1000.0, 4)
        print(f"    --> 50 Ry {label}: dE = {rm['dE_vs_base_mev_at']:+.4f} meV/at | ni_h={rm['ni_hubbard']}", flush=True)
        out["scans_50ry_3x3x1"][label] = rm
        _save()

    shutil.rmtree(dir_50, ignore_errors=True)
    print("\nALL 50 Ry SOFT-MODE CHECKS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
'''


def main() -> None:
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    ph_data = json.loads(PHON_JSON.read_text())
    remote = OUT_LOCAL / "_run_v40_vsoft50.py"
    remote.write_text(REMOTE_TEMPLATE.replace("__PHON_JSON__", json.dumps(ph_data)))

    sess = f"sc-v40-vs50-{int(time.time()) % 10000}"
    print(f"Arming 65-min killswitch for v4.0 Job 1c ({sess})...", flush=True)
    with ColabSessionGuard(session=sess, gpu="CPU_HIGHMEM", fallback_gpus=(), alloc_timeout_s=90, ttl_minutes=65) as cb:
        print(f"Active '{cb.session}' on {cb.allocated_gpu}", flush=True)
        time.sleep(5)
        rc = 1
        try:
            res = cb.exec_file(remote, timeout_s=3600, stream=True)
            rc = res.returncode
        finally:
            tmp_p = OUT_LOCAL / "_tmp_vsoft50.json"
            try:
                cb.download("/content/p10_v40_vsoft50/v40_vsoft50.json", tmp_p)
                prev = json.loads(VSOFT_JSON.read_text()) if VSOFT_JSON.exists() else {}
                newd = json.loads(tmp_p.read_text())
                prev.setdefault("scans_50ry_3x3x1", {}).update(newd.get("scans_50ry_3x3x1", {}))
                VSOFT_JSON.write_text(json.dumps(prev, indent=2) + "\n")
                tmp_p.unlink(missing_ok=True)
                print("[OK] Merged Job 1c into v40_softmode_verification.json", flush=True)
            except Exception as e:
                print(f"[WARN] download failed: {e}", flush=True)
        if rc != 0:
            raise RuntimeError(f"v4.0 Job 1c failed rc={rc}")
    remote.unlink(missing_ok=True)
    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)


if __name__ == "__main__":
    main()
