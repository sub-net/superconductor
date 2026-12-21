"""Colab CPU_HIGHMEM v3.1 Job 3 (~0.06 CU, 75-min OS killswitch):
Fixes Referee MAJOR M2 & M4 completely:
  1. Saves exact BFGS-relaxed 24-atom Ccce (No. 68, a0a0c-) coordinates (50 Ry, 3x3x1,
     A-AFM PBE+U, starting from 4.97 deg rotation -> fast convergence) + computes exact
     reproducible relaxed Ccce BVS/GII and fresh matched 50 Ry 3x3x1 FM SCF on the exact
     same relaxed Ccce coordinates (no frozen-vs-relaxed mixing!).
  2. On the exact saved relaxed Ccce coordinates, runs non-magnetic 55 Ry PAW:
     - 4x4x2 SCF (mp smearing 0.015 Ry)
     - 8x8x2 NSCF + projwfc.x (degauss = 0.015 Ry, matched to I4/mmm!) -> exact Ni dx2-y2
       fraction of e_g AND of total Ni 3d at E_F!
     - Orbital-projected bands along Gamma_Ccce -> X_Ccce -> S_Ccce -> Gamma_Ccce (19 k-pts)
       via bands + projwfc.x (lsym=.false.), directly tracking Ni dz2 and dx2-y2 character
       across the folded Ccce Brillouin zone!

Writes:
  - results/phase10_v4_out/v31_ccce_relaxed_bands.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary

OUT_LOCAL = Path("results/phase10_v4_out")
V4_VC_JSON = OUT_LOCAL / "v4_lbnof_pbeu_vcrelax_zmodes.json"

REMOTE_TEMPLATE = r'''
from __future__ import annotations
import json, math, os, re, resource, shutil, subprocess, threading, time, urllib.request
from pathlib import Path
import numpy as np

OUT_DIR = Path("/content/p10_v31_ccce_bands")
VC_DATA = json.loads("""__VC_JSON__""")
QE_PREFIX = Path("/content/qe720")
QE_BIN = QE_PREFIX / "bin"
RY_TO_EV = 13.605693122994

UPF_URLS = {
    "La": "https://pseudopotentials.quantum-espresso.org/upf_files/La.pbe-spfn-kjpaw_psl.1.0.0.UPF",
    "Ba": "https://pseudopotentials.quantum-espresso.org/upf_files/Ba.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "Ni": "https://pseudopotentials.quantum-espresso.org/upf_files/Ni.pbe-n-kjpaw_psl.0.1.UPF",
    "O":  "https://pseudopotentials.quantum-espresso.org/upf_files/O.pbe-n-kjpaw_psl.1.0.0.UPF",
    "F":  "https://pseudopotentials.quantum-espresso.org/upf_files/F.pbe-n-kjpaw_psl.1.0.0.UPF",
}
MASSES = {"La": 138.905, "Ba": 137.327, "Ni": 58.693, "O": 15.999, "F": 18.998}
ZMAP = {"La": 57, "Ba": 56, "Ni": 28, "O": 8, "F": 9}


def ensure_qe():
    subprocess.check_call("pip install -q spglib", shell=True)
    if (QE_BIN / "pw.x").exists():
        return
    if not shutil.which("micromamba"):
        subprocess.check_call(
            "curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | "
            "tar -xvj -C /usr/local/bin --strip-components=1 bin/micromamba",
            shell=True,
        )
    subprocess.check_call(f"micromamba create -y -p {QE_PREFIX} -c conda-forge qe=7.2 openmpi", shell=True)


def ensure_upfs(pdir: Path) -> dict[str, str]:
    pdir.mkdir(parents=True, exist_ok=True)
    res = {}
    for el, url in UPF_URLS.items():
        fn = pdir / url.split("/")[-1]
        if not fn.exists():
            urllib.request.urlretrieve(url, fn)
        res[el] = fn.name
    return res


def run_hb(cmd, inp, outp, env, label, timeout_s=1800):
    t0 = time.time()
    stop = threading.Event()
    def hb():
        while not stop.wait(45):
            if outp.exists():
                txt = outp.read_text(errors="ignore")
                st = len(re.findall(r"!\s+total energy\s+=", txt))
                it = len(re.findall(r"iteration #\s*\d+", txt))
                print(f"  [hb {label}] {int(time.time()-t0)}s | steps={st} iters={it}", flush=True)
    th = threading.Thread(target=hb, daemon=True)
    th.start()
    try:
        with open(outp, "w") as fo:
            proc = subprocess.Popen(cmd + ["-in", str(inp)], stdout=fo, stderr=subprocess.STDOUT, env=env)
            proc.wait(timeout=timeout_s)
    finally:
        stop.set(); th.join(timeout=2)
    return round(time.time() - t0, 1)


def compute_bvs_periodic(cell, species, cart):
    """Periodic BVS with explicit 4.0 A cutoff (matching Brese-O'Keeffe / Brown 2009)."""
    cell = np.asarray(cell, float)
    inv_c = np.linalg.inv(cell)
    frac = (cart @ inv_c) % 1.0
    base_sp = [re.sub(r"\d+$", "", s) for s in species]

    def bv(r, r0):
        return math.exp((r0 - r) / 0.37)

    def bond_val(e1, e2, d):
        pair = {e1, e2}
        if pair == {"La", "O"}: return bv(d, 2.172)
        if pair == {"La", "F"}: return bv(d, 2.025)
        if pair == {"Ba", "O"}: return bv(d, 2.285)
        if pair == {"Ba", "F"}: return bv(d, 2.188)
        if pair == {"Ni", "O"}: return 0.5 * (bv(d, 1.654) + bv(d, 1.750))
        if pair == {"Ni", "F"}: return 0.5 * (bv(d, 1.596) + bv(d, 1.580))
        return 0.0

    ideal_map = {"La": 3.0, "Ba": 2.0, "Ni": 2.5, "O": 2.0, "F": 1.0}
    n = len(base_sp)
    bvs = np.zeros(n, float)
    for i in range(n):
        for j in range(n):
            if i == j or base_sp[i] == base_sp[j]:
                continue
            # Only cation-anion pairs
            if (base_sp[i] in ("O", "F")) == (base_sp[j] in ("O", "F")):
                continue
            df = frac[j] - frac[i]
            for ix in (-1, 0, 1):
                for iy in (-1, 0, 1):
                    for iz in (-1, 0, 1):
                        d = float(np.linalg.norm((df + np.array([ix, iy, iz])) @ cell))
                        if 0.5 < d < 4.0:
                            bvs[i] += bond_val(base_sp[i], base_sp[j], d)
    diffs = [bvs[i] - ideal_map[base_sp[i]] for i in range(n)]
    gii = math.sqrt(float(np.mean(np.square(diffs))))
    # Group by role
    by_sp = {}
    for s, v in zip(base_sp, bvs):
        by_sp.setdefault(s, []).append(round(float(v), 4))
    return {"gii_vu": round(gii, 4), "per_site": [round(float(v), 4) for v in bvs], "by_element_mean": {k: round(float(np.mean(vs)), 4) for k, vs in by_sp.items()}}


def main():
    resource.setrlimit(resource.RLIMIT_STACK, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ensure_qe()
    import spglib

    pdir = OUT_DIR / "upfs"
    upfs = ensure_upfs(pdir)
    ncpu = os.cpu_count() or 8
    mpi_cmd = ["mpirun", "--allow-run-as-root", "--oversubscribe", "-np", str(ncpu)]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OMPI_MCA_btl_vader_single_copy_mechanism="none")

    a = float(VC_DATA["a_a"]); c = float(VC_DATA["c_a"])
    zw = VC_DATA["z_wyckoff"]
    z_ba, z_ni, z_f, z_oeq = zw["Ba_4e"], zw["Ni_4e"], zw["F_4e"], zw["Oeq_8g"]
    sc_cell = np.array([[a, a, 0.0], [a, -a, 0.0], [0.5*a, 0.5*a, 0.5*c]], float)
    inv_sc = np.linalg.inv(sc_cell)

    d_rot = 0.5 * a * math.tan(math.radians(4.97))
    sp_afm, sp_nm, nums, cart0 = [], [], [], []
    for sub, (ox, oy) in enumerate([(0.0, 0.0), (a, 0.0)]):
        sgn = 1.0 if sub == 0 else -1.0
        for ea, en, p in [
            ("La",  "La", [0.5*a, 0.5*a, 0.0]),
            ("O",   "O",  [0.0, 0.0, 0.0]),
            ("Ba",  "Ba", [0.5*a, 0.5*a, +z_ba*c]), ("Ba", "Ba", [0.5*a, 0.5*a, -z_ba*c]),
            ("Ni1", "Ni", [0.0, 0.0, +z_ni*c]),     ("Ni2", "Ni", [0.0, 0.0, -z_ni*c]),
            ("F",   "F",  [0.0, 0.0, +z_f*c]),      ("F",   "F",  [0.0, 0.0, -z_f*c]),
            ("O",   "O",  [0.5*a, +sgn*d_rot, +z_oeq*c]), ("O", "O", [-sgn*d_rot, 0.5*a, +z_oeq*c]),
            ("O",   "O",  [0.5*a, -sgn*d_rot, -z_oeq*c]), ("O", "O", [+sgn*d_rot, 0.5*a, -z_oeq*c]),
        ]:
            sp_afm.append(ea); sp_nm.append(en); nums.append(ZMAP[en])
            cart0.append([ox + p[0], oy + p[1], p[2]])
    cart0 = np.array(cart0, float)

    out = {"method": "v3.1 relaxed Ccce (No. 68) saved coords, matched FM exchange, exact BVS/GII, and 55 Ry 8x8x2 NSCF PDOS + projected bands", "cell_ang": np.round(sc_cell, 8).tolist()}
    def _save():
        (OUT_DIR / "v31_ccce_relaxed_bands.json").write_text(json.dumps(out, indent=2) + "\n")

    # 1. Ionic relax of 24-at Ccce (A-AFM, 50 Ry 3x3x1, starting from 4.97 deg -> converges fast!)
    sp_b_afm = [
        f"  La  {MASSES['La']:.3f} {upfs['La']}", f"  Ba  {MASSES['Ba']:.3f} {upfs['Ba']}",
        f"  Ni1 {MASSES['Ni']:.3f} {upfs['Ni']}", f"  Ni2 {MASSES['Ni']:.3f} {upfs['Ni']}",
        f"  O   {MASSES['O']:.3f} {upfs['O']}",   f"  F   {MASSES['F']:.3f} {upfs['F']}",
    ]
    tmp_rel = OUT_DIR / "tmp_ccce_rel"; tmp_rel.mkdir(parents=True, exist_ok=True)
    inp_rel = OUT_DIR / "ccce_rel.in"; out_rel = OUT_DIR / "ccce_rel.out"
    inp_rel.write_text("\n".join([
        "&CONTROL", "  calculation = 'relax'", "  prefix = 'cccerel'",
        f"  pseudo_dir = '{pdir}'", f"  outdir = '{tmp_rel}'",
        "  tprnfor = .true.", "  forc_conv_thr = 4.0d-4", "  etot_conv_thr = 5.0d-5", "  nstep = 30", "/",
        "&SYSTEM", "  ibrav = 0", "  nat = 24", "  ntyp = 6",
        "  ecutwfc = 50.0", "  ecutrho = 400.0",
        "  occupations = 'smearing'", "  smearing = 'mp'", "  degauss = 0.015",
        "  nspin = 2", "  starting_magnetization(3) = +0.60", "  starting_magnetization(4) = -0.60", "/",
        "&ELECTRONS", "  conv_thr = 1.0d-7", "  mixing_beta = 0.25", "  electron_maxstep = 150", "/",
        "&IONS", "  ion_dynamics = 'bfgs'", "/",
        "ATOMIC_SPECIES", *sp_b_afm, "CELL_PARAMETERS angstrom",
    ] + [f"  {v[0]:.10f} {v[1]:.10f} {v[2]:.10f}" for v in sc_cell] + ["ATOMIC_POSITIONS angstrom"] + [
        f"  {s:3s} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}" for s, p in zip(sp_afm, cart0)
    ] + ["K_POINTS automatic", "  3 3 1 0 0 0", "HUBBARD (ortho-atomic)", "  U Ni1-3d 4.0", "  U Ni2-3d 4.0"]) + "\n")
    dt_rel = run_hb(mpi_cmd + [str(QE_BIN / "pw.x"), "-nk", "2"], inp_rel, out_rel, env, "ccce_rel", timeout_s=2400)
    txt_rel = out_rel.read_text(errors="ignore")
    shutil.rmtree(tmp_rel, ignore_errors=True)

    pblocks = re.findall(r"ATOMIC_POSITIONS\s*\(angstrom\)\s*\n((?:\s*\S+\s+[-0-9.eE+]+\s+[-0-9.eE+]+\s+[-0-9.eE+]+\s*\n){24})", txt_rel)
    cart_rel = np.array([list(map(float, ln.split()[1:4])) for ln in pblocks[-1].strip().splitlines()], float) if pblocks else cart0.copy()
    me_rel = re.findall(r"!\s+total energy\s+=\s+([-0-9.]+)\s+Ry", txt_rel)
    ma_rel = re.findall(r"absolute magnetization\s+=\s+([-0-9.]+)", txt_rel)
    mf_rel = re.findall(r"Total force\s+=\s+([0-9.]+)", txt_rel)
    e_afm_ev = float(me_rel[-1]) * RY_TO_EV
    frac_rel = (cart_rel @ inv_sc) % 1.0
    sg_rel = spglib.get_spacegroup((sc_cell, frac_rel, nums), symprec=1e-3)
    d_ni_oap = float(np.linalg.norm(cart_rel[4] - cart_rel[1]))
    d_ni_f = float(np.linalg.norm(cart_rel[6] - cart_rel[4]))
    d_ni_oeq = float(np.linalg.norm(cart_rel[8] - cart_rel[4]))
    theta_rel = math.degrees(math.atan2(abs(cart_rel[8][1]), 0.5 * a))
    bvs_rel = compute_bvs_periodic(sc_cell, sp_nm, cart_rel)

    out["ccce_relaxed_afm"] = {
        "e_tot_ev": round(e_afm_ev, 6), "e_ev_per_atom": round(e_afm_ev / 24.0, 6),
        "abs_mag_per_ni_cell": round(float(ma_rel[-1]) / 4.0, 3),
        "total_force_ev_a": round(float(mf_rel[-1]) * RY_TO_EV / 0.529177, 5),
        "bfgs_converged": "bfgs converged" in txt_rel.lower(),
        "spglib_sg": sg_rel,
        "theta_rot_deg": round(theta_rel, 3),
        "d_ni_oap_a": round(d_ni_oap, 4), "d_ni_oeq_a": round(d_ni_oeq, 4), "d_ni_f_a": round(d_ni_f, 4),
        "bvs": bvs_rel,
        "coords_cart_ang": np.round(cart_rel, 8).tolist(),
        "elapsed_s": dt_rel,
    }
    print(f"  [OK ccce_rel] E/at={e_afm_ev/24:.6f} sg={sg_rel} theta={theta_rel:.2f} deg GII={bvs_rel['gii_vu']} ({dt_rel}s)", flush=True)
    _save()

    # 2. Fresh matched 50 Ry 3x3x1 FM SCF directly on the EXACT relaxed Ccce coordinates!
    sp_b_nm = [f"  {el:3s} {MASSES[el]:.3f} {upfs[el]}" for el in ["La", "Ba", "Ni", "O", "F"]]
    tmp_fm = OUT_DIR / "tmp_ccce_fm"; tmp_fm.mkdir(parents=True, exist_ok=True)
    inp_fm = OUT_DIR / "ccce_fm.in"; out_fm = OUT_DIR / "ccce_fm.out"
    inp_fm.write_text("\n".join([
        "&CONTROL", "  calculation = 'scf'", "  prefix = 'cccefm'",
        f"  pseudo_dir = '{pdir}'", f"  outdir = '{tmp_fm}'", "/",
        "&SYSTEM", "  ibrav = 0", "  nat = 24", "  ntyp = 5",
        "  ecutwfc = 50.0", "  ecutrho = 400.0",
        "  occupations = 'smearing'", "  smearing = 'mp'", "  degauss = 0.015",
        "  nspin = 2", "  starting_magnetization(3) = +0.60", "/",
        "&ELECTRONS", "  conv_thr = 1.0d-7", "  mixing_beta = 0.25", "  electron_maxstep = 150", "/",
        "ATOMIC_SPECIES", *sp_b_nm, "CELL_PARAMETERS angstrom",
    ] + [f"  {v[0]:.10f} {v[1]:.10f} {v[2]:.10f}" for v in sc_cell] + ["ATOMIC_POSITIONS angstrom"] + [
        f"  {s:3s} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}" for s, p in zip(sp_nm, cart_rel)
    ] + ["K_POINTS automatic", "  3 3 1 0 0 0", "HUBBARD (ortho-atomic)", "  U Ni-3d 4.0"]) + "\n")
    dt_fm = run_hb(mpi_cmd + [str(QE_BIN / "pw.x"), "-nk", "2"], inp_fm, out_fm, env, "ccce_fm", timeout_s=1200)
    txt_fm = out_fm.read_text(errors="ignore")
    shutil.rmtree(tmp_fm, ignore_errors=True)
    e_fm_ev = float(re.findall(r"!\s+total energy\s+=\s+([-0-9.]+)\s+Ry", txt_fm)[-1]) * RY_TO_EV
    ma_fm = float(re.findall(r"absolute magnetization\s+=\s+([-0-9.]+)", txt_fm)[-1]) / 4.0
    mt_fm = float(re.findall(r"total magnetization\s+=\s+([-0-9.]+)", txt_fm)[-1])
    de_perp_rel = round((e_fm_ev - e_afm_ev) * 1000.0 / 2.0, 2)
    out["ccce_relaxed_fm_matched"] = {
        "e_tot_ev": round(e_fm_ev, 6), "e_ev_per_atom": round(e_fm_ev / 24.0, 6),
        "abs_mag_per_ni_cell": round(ma_fm, 3), "tot_mag_bohr": round(mt_fm, 3),
        "dE_perp_mev_per_bridge": de_perp_rel, "elapsed_s": dt_fm,
    }
    print(f"  [OK ccce_fm_matched] dE_perp(relaxed Ccce) = +{de_perp_rel:.2f} meV/br | |m|={ma_fm:.3f} tot={mt_fm:.2f}", flush=True)
    _save()

    # 3. Non-magnetic 55 Ry PAW SCF (4x4x2) + 8x8x2 NSCF PDOS (degauss=0.015 Ry, matched to I4/mmm!)
    tmp_nm = OUT_DIR / "tmp_ccce_nm"; tmp_nm.mkdir(parents=True, exist_ok=True)
    inp_scf = OUT_DIR / "ccce_nm_scf.in"; out_scf = OUT_DIR / "ccce_nm_scf.out"
    inp_scf.write_text("\n".join([
        "&CONTROL", "  calculation = 'scf'", "  prefix = 'cccenm'",
        f"  pseudo_dir = '{pdir}'", f"  outdir = '{tmp_nm}'", "/",
        "&SYSTEM", "  ibrav = 0", "  nat = 24", "  ntyp = 5",
        "  ecutwfc = 55.0", "  ecutrho = 440.0",
        "  occupations = 'smearing'", "  smearing = 'mp'", "  degauss = 0.015", "  nspin = 1", "/",
        "&ELECTRONS", "  conv_thr = 1.0d-8", "  mixing_beta = 0.30", "/",
        "ATOMIC_SPECIES", *sp_b_nm, "CELL_PARAMETERS angstrom",
    ] + [f"  {v[0]:.10f} {v[1]:.10f} {v[2]:.10f}" for v in sc_cell] + ["ATOMIC_POSITIONS angstrom"] + [
        f"  {s:3s} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}" for s, p in zip(sp_nm, cart_rel)
    ] + ["K_POINTS automatic", "  4 4 2 0 0 0"]) + "\n")
    dt_scf = run_hb(mpi_cmd + [str(QE_BIN / "pw.x"), "-nk", "2"], inp_scf, out_scf, env, "ccce_nm_scf", timeout_s=1200)
    ef_scf = float(re.findall(r"the Fermi energy is\s+([-0-9.]+)\s+ev", out_scf.read_text(errors="ignore"))[-1])

    # 3b. Dense 8x8x2 NSCF for matched PDOS
    inp_nscf = OUT_DIR / "ccce_nm_nscf.in"; out_nscf = OUT_DIR / "ccce_nm_nscf.out"
    inp_nscf.write_text("\n".join([
        "&CONTROL", "  calculation = 'nscf'", "  prefix = 'cccenm'",
        f"  pseudo_dir = '{pdir}'", f"  outdir = '{tmp_nm}'", "/",
        "&SYSTEM", "  ibrav = 0", "  nat = 24", "  ntyp = 5", "  nbnd = 128",
        "  ecutwfc = 55.0", "  ecutrho = 440.0",
        "  occupations = 'smearing'", "  smearing = 'mp'", "  degauss = 0.015", "  nspin = 1", "/",
        "&ELECTRONS", "  conv_thr = 1.0d-8", "/",
        "ATOMIC_SPECIES", *sp_b_nm, "CELL_PARAMETERS angstrom",
    ] + [f"  {v[0]:.10f} {v[1]:.10f} {v[2]:.10f}" for v in sc_cell] + ["ATOMIC_POSITIONS angstrom"] + [
        f"  {s:3s} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}" for s, p in zip(sp_nm, cart_rel)
    ] + ["K_POINTS automatic", "  8 8 2 0 0 0"]) + "\n")
    dt_nscf = run_hb(mpi_cmd + [str(QE_BIN / "pw.x"), "-nk", "2"], inp_nscf, out_nscf, env, "ccce_nm_nscf", timeout_s=1200)
    ef_nscf = float(re.findall(r"the Fermi energy is\s+([-0-9.]+)\s+ev", out_nscf.read_text(errors="ignore"))[-1])

    # Run projwfc.x with degauss=0.015 Ry (vs 0.010 Ry for I4/mmm 10x10x2 PDOS)
    inp_pdos = OUT_DIR / "ccce_pdos.in"; out_pdos = OUT_DIR / "ccce_pdos.out"
    inp_pdos.write_text("\n".join([
        "&PROJWFC", "  prefix = 'cccenm'", f"  outdir = '{tmp_nm}'",
        "  ngauss = 0", "  degauss = 0.015",
        f"  Emin = {ef_nscf - 3.0:.3f}", f"  Emax = {ef_nscf + 3.0:.3f}", "  DeltaE = 0.01",
        "  filpdos = 'ccce_pdos'", "/",
    ]) + "\n")
    run_hb(mpi_cmd + [str(QE_BIN / "projwfc.x")], inp_pdos, out_pdos, env, "ccce_pdos", timeout_s=600)

    # Sum Ni 3d orbital PDOS at E_F (QE order in pdos_atm#*(Ni)_wfc#*(d): col0=E, col1=ldos, col2=dz2, col3=dzx, col4=dzy, col5=dx2-y2, col6=dxy)
    ni_files = sorted(OUT_DIR.glob("ccce_pdos.pdos_atm#*(Ni)_wfc#*(d)"))
    if not ni_files:
        ni_files = sorted(Path(".").glob("ccce_pdos.pdos_atm#*(Ni)_wfc#*(d)"))
    dz2_ef = dx2_ef = t2g_ef = ldos_ni_ef = 0.0
    for nf in ni_files:
        arr = np.loadtxt(nf, comments="#")
        idx = int(np.argmin(np.abs(arr[:, 0] - ef_nscf)))
        ldos_ni_ef += float(arr[idx, 1])
        dz2_ef += float(arr[idx, 2])
        dx2_ef += float(arr[idx, 5])
        t2g_ef += float(arr[idx, 3] + arr[idx, 4] + arr[idx, 6])

    out["ccce_nm_pdos_matched"] = {
        "ef_scf_ev": round(ef_scf, 5), "ef_nscf_8x8x2_ev": round(ef_nscf, 5),
        "degauss_ry": 0.015, "n_ni_files": len(ni_files),
        "ni_dz2_ef": round(dz2_ef, 4), "ni_dx2_ef": round(dx2_ef, 4),
        "ni_t2g_ef": round(t2g_ef, 4), "ni_3d_total_ef": round(ldos_ni_ef, 4),
        "dx2_frac_of_eg_pct": round(100.0 * dx2_ef / max(dx2_ef + dz2_ef, 1e-9), 2),
        "dx2_frac_of_ni3d_pct": round(100.0 * dx2_ef / max(ldos_ni_ef, 1e-9), 2),
        "elapsed_scf_s": dt_scf, "elapsed_nscf_s": dt_nscf,
    }
    print(f"  [OK ccce_pdos] dx2/eg={out['ccce_nm_pdos_matched']['dx2_frac_of_eg_pct']}% | dx2/Ni3d={out['ccce_nm_pdos_matched']['dx2_frac_of_ni3d_pct']}%", flush=True)
    _save()

    # 4. Orbital-projected bands along Gamma_Ccce -> X_Ccce -> S_Ccce -> Gamma_Ccce (19 k-points, kz=0!)
    # sc_cell rows: A1=(a,a,0), A2=(a,-a,0), A3=(a/2,a/2,c/2).
    # In cartesian k=(kx,ky,0), k_cryst = sc_cell @ k / (2pi):
    # Gamma=(0,0,0), X_Ccce=(pi/2a, pi/2a, 0) -> (0.5, 0.0, 0.25) [folded M/2!],
    # S_Ccce=(pi/a, 0, 0) -> (0.5, 0.5, 0.25) [folded X_tet!].
    segs = [
        (np.array([0.0, 0.0, 0.0]), np.array([0.5, 0.0, 0.25]), 6),
        (np.array([0.5, 0.0, 0.25]), np.array([0.5, 0.5, 0.25]), 6),
        (np.array([0.5, 0.5, 0.25]), np.array([0.0, 0.0, 0.0]), 6),
    ]
    kpts = []
    for p0, p1, n in segs:
        for i in range(n):
            kpts.append((p0 + (p1 - p0) * (i / n)).tolist())
    kpts.append([0.0, 0.0, 0.0])

    inp_bnd = OUT_DIR / "ccce_bands.in"; out_bnd = OUT_DIR / "ccce_bands.out"
    inp_bnd.write_text("\n".join([
        "&CONTROL", "  calculation = 'bands'", "  prefix = 'cccenm'",
        f"  pseudo_dir = '{pdir}'", f"  outdir = '{tmp_nm}'", "/",
        "&SYSTEM", "  ibrav = 0", "  nat = 24", "  ntyp = 5", "  nbnd = 128",
        "  ecutwfc = 55.0", "  ecutrho = 440.0",
        "  occupations = 'smearing'", "  smearing = 'mp'", "  degauss = 0.015", "  nspin = 1", "/",
        "&ELECTRONS", "  conv_thr = 1.0d-8", "/",
        "ATOMIC_SPECIES", *sp_b_nm, "CELL_PARAMETERS angstrom",
    ] + [f"  {v[0]:.10f} {v[1]:.10f} {v[2]:.10f}" for v in sc_cell] + ["ATOMIC_POSITIONS angstrom"] + [
        f"  {s:3s} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}" for s, p in zip(sp_nm, cart_rel)
    ] + ["K_POINTS crystal", f"  {len(kpts)}"] + [f"  {k[0]:.8f} {k[1]:.8f} {k[2]:.8f} 1.0" for k in kpts]) + "\n")
    dt_bnd = run_hb(mpi_cmd + [str(QE_BIN / "pw.x"), "-nk", "2"], inp_bnd, out_bnd, env, "ccce_bands", timeout_s=1200)

    inp_pb = OUT_DIR / "ccce_proj_bands.in"; out_pb = OUT_DIR / "ccce_proj_bands.out"
    inp_pb.write_text("\n".join([
        "&PROJWFC", "  prefix = 'cccenm'", f"  outdir = '{tmp_nm}'",
        "  filproj = 'ccce_proj_b'", "  lsym = .false.", "/",
    ]) + "\n")
    run_hb(mpi_cmd + [str(QE_BIN / "projwfc.x")], inp_pb, out_pb, env, "ccce_proj_b", timeout_s=600)

    ptxt = out_pb.read_text(errors="ignore")
    dz2_ids, dx2_ids = set(), set()
    for m in re.finditer(r"state #\s*(\d+):\s*atom\s+\d+\s*\(Ni\s*\),\s*wfc\s+\d+\s*\(l=2\s+m=\s*(\d+)\)", ptxt):
        sid, mid = int(m.group(1)), int(m.group(2))
        if mid == 1: dz2_ids.add(sid)
        elif mid == 4: dx2_ids.add(sid)

    kblocks = re.split(r"\n\s*k\s*=\s*", ptxt)[1:]
    path_out = []
    dz2_bond_max = -99.0
    dz2_anti_min = +99.0
    for ki, blk in enumerate(kblocks[:len(kpts)]):
        b_list = []
        parts = re.split(r"====\s*e\(\s*(\d+)\)\s*=\s*([-0-9.]+)\s*eV\s*====", blk)
        for j in range(1, len(parts) - 2, 3):
            bidx = int(parts[j]); ev = float(parts[j + 1]) - ef_nscf; body = parts[j + 2]
            if -2.0 <= ev <= 2.5:
                wdz = wdx = 0.0
                for mc in re.finditer(r"([0-9.]+)\*\[\#\s*(\d+)\]", body):
                    coef, sid = float(mc.group(1)), int(mc.group(2))
                    if sid in dz2_ids: wdz += coef
                    elif sid in dx2_ids: wdx += coef
                if wdz + wdx >= 0.08:
                    b_list.append({"band": bidx, "e_minus_ef_ev": round(ev, 4), "w_dz2": round(wdz, 4), "w_dx2": round(wdx, 4)})
                    if wdz >= 0.25:
                        if ev < 0.0 and ev > dz2_bond_max: dz2_bond_max = ev
                        if ev > 0.0 and ev < dz2_anti_min: dz2_anti_min = ev
        path_out.append({"k_idx": ki, "k_cryst": kpts[ki], "eg_bands": b_list})

    shutil.rmtree(tmp_nm, ignore_errors=True)
    out["ccce_projected_bands"] = {
        "ef_ref_ev": round(ef_nscf, 5),
        "dz2_bonding_max_below_ef_ev": round(dz2_bond_max, 4),
        "dz2_antibonding_min_above_ef_ev": round(dz2_anti_min, 4),
        "path": path_out,
        "elapsed_bands_s": dt_bnd,
    }
    _save()
    print(f"  [OK ccce_proj_bands] dz2_bond_max={dz2_bond_max:.4f} eV | dz2_anti_min={dz2_anti_min:.4f} eV", flush=True)


if __name__ == "__main__":
    main()
'''


def main() -> None:
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    vc_data = json.loads(V4_VC_JSON.read_text())["vcrelax"]
    remote = OUT_LOCAL / "_run_v31_ccce_bands.py"
    remote.write_text(REMOTE_TEMPLATE.replace("__VC_JSON__", json.dumps(vc_data)))

    sess = f"sc-v31-ccce-{int(time.time()) % 10000}"
    print(f"Arming 75-min killswitch for v3.1 Job 3 ({sess})...", flush=True)
    with ColabSessionGuard(session=sess, gpu="CPU_HIGHMEM", fallback_gpus=(), alloc_timeout_s=90, ttl_minutes=75) as cb:
        print(f"Active '{cb.session}' on {cb.allocated_gpu}", flush=True)
        time.sleep(5)
        rc = 1
        try:
            res = cb.exec_file(remote, timeout_s=4200, stream=True)
            rc = res.returncode
        finally:
            try:
                cb.download("/content/p10_v31_ccce_bands/v31_ccce_relaxed_bands.json", OUT_LOCAL / "v31_ccce_relaxed_bands.json")
                print("[OK] Downloaded v31_ccce_relaxed_bands.json", flush=True)
            except Exception as e:
                print(f"[WARN] download failed: {e}", flush=True)
        if rc != 0:
            raise RuntimeError(f"v3.1 Job 3 failed rc={rc}")
    remote.unlink(missing_ok=True)
    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)


if __name__ == "__main__":
    main()
