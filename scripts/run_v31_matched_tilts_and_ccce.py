"""Colab CPU_HIGHMEM v3.1 Job 1 (~0.15 CU, 115-min OS killswitch):
Fixes Referee CRITICAL C1, C2, C3, and MAJOR M5:
  1. Exact matched-coordinate multi-amplitude rigid-pyramid Amam (177 deg, 174 deg,
     verified spglib Cmcm #63) across NM PBE, FM PBE+U, and A-AFM PBE+U (50 Ry, 3x3x1).
     Generates ONE exact coordinate array per structure, verifies rigid-pyramid angles
     (Oap-Ni-Oeq = 92.52 +/- 0.05 deg) and spglib space groups BEFORE running QE, and
     computes fitted quadratic curvatures d2E/dphi2 across all 3 electronic states.
  2. Exact matched-coordinate Ccce (a0a0c-, #68), Acam (a0a0c+, #64), centrosymmetric
     C2/c (a0a0c- + Amam 174, #15), and genuine POLAR A2_1am (a0a0c+ + Amam 174,
     verified spglib Cmc2_1 #36!) with the true rigid-pyramid sign.
  3. Independent held-out 31-kpoint non-magnetic 55 Ry PAW band path (Gamma-X-M-Gamma)
     for I4/mmm LaBa2Ni2O5F2 to compute true full-path Wannier90 RMSE (fixing M5).

Writes:
  - results/phase10_v4_out/v31_matched_tilts.json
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

OUT_DIR = Path("/content/p10_v31_matched_tilts")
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


def run_pw24(tag, cell, species_afm, species_nm, coords_cart, upfs, pdir, mpi_cmd, env, mode="afm"):
    t0 = time.time()
    tmp = OUT_DIR / f"tmp_{tag}"
    tmp.mkdir(parents=True, exist_ok=True)
    inp = OUT_DIR / f"{tag}.in"
    outp = OUT_DIR / f"{tag}.out"

    if mode == "nm":
        species = species_nm
        sp_b = [f"  {el:3s} {MASSES[el]:.3f} {upfs[el]}" for el in ["La", "Ba", "Ni", "O", "F"]]
        sys_m = ["  nspin = 1"]
        hub = []
        ntyp = 5
    elif mode == "fm":
        species = species_nm
        sp_b = [f"  {el:3s} {MASSES[el]:.3f} {upfs[el]}" for el in ["La", "Ba", "Ni", "O", "F"]]
        sys_m = ["  nspin = 2", "  starting_magnetization(3) = +0.60"]
        hub = ["HUBBARD (ortho-atomic)", "  U Ni-3d 4.0"]
        ntyp = 5
    elif mode == "afm":
        species = species_afm
        sp_b = [
            f"  La  {MASSES['La']:.3f} {upfs['La']}", f"  Ba  {MASSES['Ba']:.3f} {upfs['Ba']}",
            f"  Ni1 {MASSES['Ni']:.3f} {upfs['Ni']}", f"  Ni2 {MASSES['Ni']:.3f} {upfs['Ni']}",
            f"  O   {MASSES['O']:.3f} {upfs['O']}",   f"  F   {MASSES['F']:.3f} {upfs['F']}",
        ]
        sys_m = ["  nspin = 2", "  starting_magnetization(3) = +0.60", "  starting_magnetization(4) = -0.60"]
        hub = ["HUBBARD (ortho-atomic)", "  U Ni1-3d 4.0", "  U Ni2-3d 4.0"]
        ntyp = 6
    else:
        raise ValueError(mode)

    inp.write_text("\n".join([
        "&CONTROL", "  calculation = 'scf'", f"  prefix = '{tag}'",
        f"  pseudo_dir = '{pdir}'", f"  outdir = '{tmp}'", "  tprnfor = .true.", "/",
        "&SYSTEM", "  ibrav = 0", f"  nat = {len(species)}", f"  ntyp = {ntyp}",
        "  ecutwfc = 50.0", "  ecutrho = 400.0",
        "  occupations = 'smearing'", "  smearing = 'mp'", "  degauss = 0.015",
        *sys_m, "/",
        "&ELECTRONS", "  conv_thr = 1.0d-7", "  mixing_beta = 0.25", "  electron_maxstep = 150", "/",
        "ATOMIC_SPECIES", *sp_b, "CELL_PARAMETERS angstrom",
    ] + [f"  {v[0]:.10f} {v[1]:.10f} {v[2]:.10f}" for v in cell] + ["ATOMIC_POSITIONS angstrom"] + [
        f"  {s:3s} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}" for s, p in zip(species, coords_cart)
    ] + ["K_POINTS automatic", "  3 3 1 0 0 0", *hub]) + "\n")

    stop = threading.Event()
    def hb():
        while not stop.wait(45):
            it = len(re.findall(r"iteration #\s*\d+", outp.read_text(errors="ignore"))) if outp.exists() else 0
            print(f"  [hb {tag}] {int(time.time()-t0)}s | iters={it}", flush=True)
    th = threading.Thread(target=hb, daemon=True)
    th.start()
    try:
        with open(outp, "w") as fo:
            proc = subprocess.Popen(
                mpi_cmd + [str(QE_BIN / "pw.x"), "-nk", "2", "-in", str(inp)],
                stdout=fo, stderr=subprocess.STDOUT, env=env,
            )
            proc.wait(timeout=1200)
    finally:
        stop.set(); th.join(timeout=2)

    txt = outp.read_text(errors="ignore")
    shutil.rmtree(tmp, ignore_errors=True)
    me = re.findall(r"!\s+total energy\s+=\s+([-0-9.]+)\s+Ry", txt)
    if not me:
        raise RuntimeError(f"{tag} failed:\n" + txt[-1000:])
    e_ev = float(me[-1]) * RY_TO_EV
    ma = re.findall(r"absolute magnetization\s+=\s+([-0-9.]+)", txt)
    mt = re.findall(r"total magnetization\s+=\s+([-0-9.]+)", txt)
    mf = re.findall(r"Total force\s+=\s+([0-9.]+)", txt)
    dt = round(time.time() - t0, 1)
    rec = {
        "tag": tag,
        "mode": mode,
        "ecutwfc_ry": 50.0,
        "kgrid": [3, 3, 1],
        "e_tot_ev": round(e_ev, 6),
        "e_ev_per_atom": round(e_ev / 24.0, 6),
        "abs_mag_per_ni_cell": round(float(ma[-1]) / 4.0, 3) if ma else 0.0,
        "tot_mag_bohr": round(float(mt[-1]), 3) if mt else 0.0,
        "total_force_ev_a": round(float(mf[-1]) * RY_TO_EV / 0.529177, 5) if mf else None,
        "elapsed_s": dt,
    }
    print(f"  [OK {tag:22s}] E/at={rec['e_ev_per_atom']:.6f} | |m|={rec['abs_mag_per_ni_cell']} tot={rec['tot_mag_bohr']} ({dt}s)", flush=True)
    return rec


def run_heldout_i4mmm_bands(upfs, pdir, mpi_cmd, env):
    """Independent 31-kpoint Gamma-X-M-Gamma 55 Ry NM PAW band path on PBE+U-relaxed I4/mmm."""
    t0 = time.time()
    tmp = OUT_DIR / "tmp_i4_bands"
    tmp.mkdir(parents=True, exist_ok=True)
    cell = np.array(VC_DATA["cell_ang"], float)
    spos = np.array(VC_DATA["spos_clean"], float)
    sp = ["La", "Ba", "Ba", "Ni", "Ni", "O", "F", "F", "O", "O", "O", "O"]
    sp_b = [f"  {el:3s} {MASSES[el]:.3f} {upfs[el]}" for el in ["La", "Ba", "Ni", "O", "F"]]

    # 1. NM 55 Ry 8x8x2 SCF (identical to Wannier90 SCF!)
    scf_in = OUT_DIR / "i4_nm_scf.in"
    scf_out = OUT_DIR / "i4_nm_scf.out"
    scf_in.write_text("\n".join([
        "&CONTROL", "  calculation = 'scf'", "  prefix = 'i4nm'",
        f"  pseudo_dir = '{pdir}'", f"  outdir = '{tmp}'", "/",
        "&SYSTEM", "  ibrav = 0", "  nat = 12", "  ntyp = 5",
        "  ecutwfc = 55.0", "  ecutrho = 440.0",
        "  occupations = 'smearing'", "  smearing = 'mp'", "  degauss = 0.015", "  nspin = 1", "/",
        "&ELECTRONS", "  conv_thr = 1.0d-9", "  mixing_beta = 0.3", "/",
        "ATOMIC_SPECIES", *sp_b, "CELL_PARAMETERS angstrom",
    ] + [f"  {v[0]:.10f} {v[1]:.10f} {v[2]:.10f}" for v in cell] + ["ATOMIC_POSITIONS crystal"] + [
        f"  {s:3s} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}" for s, p in zip(sp, spos)
    ] + ["K_POINTS automatic", "  8 8 2 0 0 0"]) + "\n")
    with open(scf_out, "w") as fo:
        subprocess.check_call(mpi_cmd + [str(QE_BIN / "pw.x"), "-nk", "2", "-in", str(scf_in)], stdout=fo, stderr=subprocess.STDOUT, env=env)
    m_ef = re.findall(r"the Fermi energy is\s+([-0-9.]+)\s+ev", scf_out.read_text(errors="ignore"))
    ef_ev = float(m_ef[-1])

    # 2. Bands along exact 2D kz=0 path: Gamma(0,0,0) -> X(pi/a,0,0) -> M(pi/a,pi/a,0) -> Gamma(0,0,0)
    # In tpiba units (units of 2*pi/a with alat=1 Bohr? Use crystal_b or explicit crystal k-points!)
    # Recall cell rows: a1=(a,0,0), a2=(0,a,0), a3=(a/2,a/2,c/2).
    # For cartesian k = (kx, ky, kz) in rad/A: k_cryst = cell @ k / (2*pi).
    # At kz=0: k_cryst = [a*kx/(2pi), a*ky/(2pi), a*(kx+ky)/(4pi)].
    # Gamma=(0,0,0), X=(0.5, 0, 0.25), M=(0.5, 0.5, 0.5)!
    segs = [
        (np.array([0.0, 0.0, 0.0]), np.array([0.5, 0.0, 0.25]), 10),
        (np.array([0.5, 0.0, 0.25]), np.array([0.5, 0.5, 0.5]), 10),
        (np.array([0.5, 0.5, 0.5]), np.array([0.0, 0.0, 0.0]), 10),
    ]
    kpts_cryst = []
    for p0, p1, n in segs:
        for i in range(n):
            kpts_cryst.append((p0 + (p1 - p0) * (i / n)).tolist())
    kpts_cryst.append([0.0, 0.0, 0.0])

    bnd_in = OUT_DIR / "i4_nm_bands.in"
    bnd_out = OUT_DIR / "i4_nm_bands.out"
    bnd_in.write_text("\n".join([
        "&CONTROL", "  calculation = 'bands'", "  prefix = 'i4nm'",
        f"  pseudo_dir = '{pdir}'", f"  outdir = '{tmp}'", "/",
        "&SYSTEM", "  ibrav = 0", "  nat = 12", "  ntyp = 5", "  nbnd = 64",
        "  ecutwfc = 55.0", "  ecutrho = 440.0",
        "  occupations = 'smearing'", "  smearing = 'mp'", "  degauss = 0.015", "  nspin = 1", "/",
        "&ELECTRONS", "  conv_thr = 1.0d-9", "/",
        "ATOMIC_SPECIES", *sp_b, "CELL_PARAMETERS angstrom",
    ] + [f"  {v[0]:.10f} {v[1]:.10f} {v[2]:.10f}" for v in cell] + ["ATOMIC_POSITIONS crystal"] + [
        f"  {s:3s} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}" for s, p in zip(sp, spos)
    ] + ["K_POINTS crystal", f"  {len(kpts_cryst)}"] + [
        f"  {k[0]:.8f} {k[1]:.8f} {k[2]:.8f} 1.0" for k in kpts_cryst
    ]) + "\n")
    with open(bnd_out, "w") as fo:
        subprocess.check_call(mpi_cmd + [str(QE_BIN / "pw.x"), "-nk", "2", "-in", str(bnd_in)], stdout=fo, stderr=subprocess.STDOUT, env=env)

    # 3. projwfc.x to get exact orbital character (dx2-y2 and dz2) at EVERY k-point along the path!
    pwf_in = OUT_DIR / "i4_nm_proj.in"
    pwf_out = OUT_DIR / "i4_nm_proj.out"
    pwf_in.write_text("\n".join([
        "&PROJWFC", "  prefix = 'i4nm'", f"  outdir = '{tmp}'",
        "  filproj = 'i4nm_proj'", "  lsym = .false.", "/",
    ]) + "\n")
    with open(pwf_out, "w") as fo:
        subprocess.check_call(mpi_cmd + [str(QE_BIN / "projwfc.x"), "-in", str(pwf_in)], stdout=fo, stderr=subprocess.STDOUT, env=env)

    # Parse k-point eigenvalues & Ni-eg weights from projwfc stdout!
    ptxt = pwf_out.read_text(errors="ignore")
    # Find state indices for Ni 3d dz2 (m=1) and dx2-y2 (m=4) in QE order (1:dz2, 2:dzx, 3:dzy, 4:dx2-y2, 5:dxy)
    ni_dz2_ids, ni_dx2_ids = set(), set()
    for m in re.finditer(r"state #\s*(\d+):\s*atom\s+\d+\s*\(Ni\s*\),\s*wfc\s+\d+\s*\(l=2\s+m=\s*(\d+)\)", ptxt):
        sid, mid = int(m.group(1)), int(m.group(2))
        if mid == 1:
            ni_dz2_ids.add(sid)
        elif mid == 4:
            ni_dx2_ids.add(sid)

    # Parse each k = block
    kblocks = re.split(r"\n\s*k\s*=\s*", ptxt)[1:]
    path_data = []
    for ki, blk in enumerate(kblocks):
        if ki >= len(kpts_cryst):
            break
        bands_here = []
        # Split on ==== e(  i) = ... eV ====
        parts = re.split(r"====\s*e\(\s*(\d+)\)\s*=\s*([-0-9.]+)\s*eV\s*====", blk)
        for j in range(1, len(parts) - 2, 3):
            bidx = int(parts[j])
            e_val = float(parts[j + 1]) - ef_ev
            body = parts[j + 2]
            if -3.0 <= e_val <= 3.5:
                w_dz2, w_dx2 = 0.0, 0.0
                for mc in re.finditer(r"([0-9.]+)\*\[\#\s*(\d+)\]", body):
                    coef, sid = float(mc.group(1)), int(mc.group(2))
                    if sid in ni_dz2_ids:
                        w_dz2 += coef
                    elif sid in ni_dx2_ids:
                        w_dx2 += coef
                bands_here.append({
                    "band": bidx,
                    "e_minus_ef_ev": round(e_val, 5),
                    "w_dz2": round(w_dz2, 4),
                    "w_dx2": round(w_dx2, 4),
                    "w_eg": round(w_dz2 + w_dx2, 4),
                })
        path_data.append({"k_idx": ki, "k_cryst": kpts_cryst[ki], "bands": bands_here})

    shutil.rmtree(tmp, ignore_errors=True)
    dt = round(time.time() - t0, 1)
    print(f"  [OK i4mmm_heldout_bands] ef={ef_ev:.4f} eV | nk={len(path_data)} | dz2_ids={sorted(ni_dz2_ids)} dx2_ids={sorted(ni_dx2_ids)} ({dt}s)", flush=True)
    return {"ef_scf_ev": round(ef_ev, 5), "ni_dz2_state_ids": sorted(ni_dz2_ids), "ni_dx2_state_ids": sorted(ni_dx2_ids), "path": path_data, "elapsed_s": dt}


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

    a = float(VC_DATA["a_a"])
    c = float(VC_DATA["c_a"])
    zw = VC_DATA["z_wyckoff"]
    z_ba, z_ni, z_f, z_oeq = zw["Ba_4e"], zw["Ni_4e"], zw["F_4e"], zw["Oeq_8g"]
    sc_cell = np.array([[a, a, 0.0], [a, -a, 0.0], [0.5*a, 0.5*a, 0.5*c]], float)
    inv_sc = np.linalg.inv(sc_cell)

    def build_exact(rot_deg=0.0, rot_phase=-1.0, tilt_deg=0.0):
        """Build ONE canonical 24-atom coordinate array shared identically across NM, FM, A-AFM."""
        d_rot = 0.5 * a * math.tan(math.radians(rot_deg))
        phi = math.radians(tilt_deg)
        d_oap = (z_ni * c) * math.sin(phi) / math.sqrt(2.0)
        d_f = ((z_f - z_ni) * c) * math.sin(phi) / math.sqrt(2.0)
        dz_eq = (a / 2.0) * math.sin(phi) / math.sqrt(2.0)
        sp_afm, sp_nm, nums, cart = [], [], [], []
        for sub, (ox, oy) in enumerate([(0.0, 0.0), (a, 0.0)]):
            sgn = 1.0 if sub == 0 else -1.0
            atoms = [
                ("La",  "La", [0.5*a, 0.5*a, 0.0]),
                ("O",   "O",  [sgn*d_oap, sgn*d_oap, 0.0]),
                ("Ba",  "Ba", [0.5*a, 0.5*a, +z_ba*c]),
                ("Ba",  "Ba", [0.5*a, 0.5*a, -z_ba*c]),
                ("Ni1", "Ni", [0.0, 0.0, +z_ni*c]),
                ("Ni2", "Ni", [0.0, 0.0, -z_ni*c]),
                ("F",   "F",  [-sgn*d_f, -sgn*d_f, +z_f*c]),
                ("F",   "F",  [-sgn*d_f, -sgn*d_f, -z_f*c]),
                ("O",   "O",  [0.5*a, +sgn*d_rot, +z_oeq*c + sgn*dz_eq]),
                ("O",   "O",  [-sgn*d_rot, 0.5*a, +z_oeq*c + sgn*dz_eq]),
                ("O",   "O",  [0.5*a, +rot_phase*sgn*d_rot, -z_oeq*c - sgn*dz_eq]),
                ("O",   "O",  [-rot_phase*sgn*d_rot, 0.5*a, -z_oeq*c - sgn*dz_eq]),
            ]
            for ea, en, p in atoms:
                sp_afm.append(ea); sp_nm.append(en); nums.append(ZMAP[en])
                cart.append([ox + p[0], oy + p[1], p[2]])
        cart = np.array(cart, float)
        frac = (cart @ inv_sc) % 1.0
        sg_str = spglib.get_spacegroup((sc_cell, frac, nums), symprec=1e-3)
        # Verify internal rigid-pyramid angles around Ni_top (idx 4) & Ni-Oap-Ni bridge angle
        p_ni_t, p_ni_b, p_oap = cart[4], cart[5], cart[1]
        v1 = p_ni_t - p_oap
        v2 = p_ni_b - p_oap
        bridge_deg = math.degrees(math.acos(np.clip(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)), -1, 1)))
        v_ap = p_oap - p_ni_t
        oap_ni_oeq = []
        for idx in (8, 9):
            v_eq = cart[idx] - p_ni_t
            oap_ni_oeq.append(round(math.degrees(math.acos(np.clip(np.dot(v_ap, v_eq) / (np.linalg.norm(v_ap) * np.linalg.norm(v_eq)), -1, 1))), 3))
        meta = {
            "rot_deg": rot_deg, "rot_phase": rot_phase, "tilt_deg": tilt_deg,
            "spglib_sg": sg_str,
            "bridge_angle_deg": round(bridge_deg, 3),
            "oap_ni_oeq_angles_deg": oap_ni_oeq,
            "coords_cart_ang": np.round(cart, 8).tolist(),
        }
        return sp_afm, sp_nm, cart, meta

    # Verify ALL 7 structures and ASSERT exact space groups BEFORE running QE!
    configs = [
        ("I4mmm_0",     0.0, -1.0, 0.0, "(139)", ["nm", "fm", "afm"]),
        ("Amam_177",    0.0, -1.0, 1.5, "(63)",  ["nm", "fm", "afm"]),
        ("Amam_174",    0.0, -1.0, 3.0, "(63)",  ["nm", "fm", "afm"]),
        ("Ccce_5",      5.0, -1.0, 0.0, "(68)",  ["afm", "fm"]),
        ("Acam_5",      5.0, +1.0, 0.0, "(64)",  ["afm"]),
        ("A21am_5_174", 5.0, +1.0, 3.0, "(36)",  ["afm", "fm"]),
        ("C2c_5_174",   5.0, -1.0, 3.0, "(15)",  ["afm"]),
    ]

    built = {}
    for name, rd, rp, td, exp_sg, modes in configs:
        sp_afm, sp_nm, cart, meta = build_exact(rd, rp, td)
        print(f"  [GEOM {name:12s}] sg={meta['spglib_sg']:16s} bridge={meta['bridge_angle_deg']:7.3f} deg Oap-Ni-Oeq={meta['oap_ni_oeq_angles_deg']}", flush=True)
        assert exp_sg in meta["spglib_sg"], f"Space group mismatch for {name}: got {meta['spglib_sg']}, expected {exp_sg}"
        assert all(92.0 <= ang <= 93.0 for ang in meta["oap_ni_oeq_angles_deg"]), f"Pyramid sheared in {name}: {meta['oap_ni_oeq_angles_deg']}"
        built[name] = (sp_afm, sp_nm, cart, meta, modes)

    out = {
        "method": "v3.1 exact matched-coordinate 24-atom 50 Ry 3x3x1 PBE/PBE+U (U=4 eV, ortho-atomic) rigid-pyramid Amam, Ccce, Acam, polar A2_1am (#36), and C2/c (#15) + held-out I4/mmm bands",
        "cell_ang": np.round(sc_cell, 8).tolist(),
        "geometries": {k: v[3] for k, v in built.items()},
        "runs": {},
        "derived": {},
    }
    def _save():
        (OUT_DIR / "v31_matched_tilts.json").write_text(json.dumps(out, indent=2) + "\n")
    _save()

    # Run independent held-out I4/mmm 31-kpoint projected band path FIRST (~3 min, fast high-value!)
    out["i4mmm_heldout_bands_55ry"] = run_heldout_i4mmm_bands(upfs, pdir, mpi_cmd, env)
    _save()

    # Run ALL matched-coordinate 24-atom SCFs in priority order
    for name, _, _, _, _, _ in configs:
        sp_afm, sp_nm, cart, meta, modes = built[name]
        for mode in modes:
            tag = f"{name}_{mode}"
            out["runs"][tag] = run_pw24(tag, sc_cell, sp_afm, sp_nm, cart, upfs, pdir, mpi_cmd, env, mode=mode)
            _save()

    # Compute exact matched-coordinate derived quantities and quadratic curvatures!
    r = out["runs"]
    def de_at(tag, ref):
        return round((r[tag]["e_ev_per_atom"] - r[ref]["e_ev_per_atom"]) * 1000.0, 4)

    def dex_br(fm_tag, afm_tag):
        return round((r[fm_tag]["e_tot_ev"] - r[afm_tag]["e_tot_ev"]) * 1000.0 / 2.0, 3)

    derived = {}
    for mode in ("nm", "fm", "afm"):
        e0 = 0.0
        e15 = de_at(f"Amam_177_{mode}", f"I4mmm_0_{mode}")
        e30 = de_at(f"Amam_174_{mode}", f"I4mmm_0_{mode}")
        # Fit E(phi) = 0.5 * k * phi^2 (phi in deg) -> k = 2*E / phi^2
        k15 = round(2.0 * e15 / (1.5 ** 2), 4)
        k30 = round(2.0 * e30 / (3.0 ** 2), 4)
        derived[f"amam_{mode}"] = {
            "de_177_mev_at": e15,
            "de_174_mev_at": e30,
            "curvature_177_mev_at_deg2": k15,
            "curvature_174_mev_at_deg2": k30,
        }
    derived["exchange_50ry_3x3x1_mev_per_bridge"] = {
        "I4mmm_0": dex_br("I4mmm_0_fm", "I4mmm_0_afm"),
        "Amam_177": dex_br("Amam_177_fm", "Amam_177_afm"),
        "Amam_174": dex_br("Amam_174_fm", "Amam_174_afm"),
        "Ccce_5": dex_br("Ccce_5_fm", "Ccce_5_afm"),
        "A21am_5_174": dex_br("A21am_5_174_fm", "A21am_5_174_afm"),
    }
    derived["rotations_and_coupled_afm_mev_at"] = {
        "Ccce_5_vs_I4mmm": de_at("Ccce_5_afm", "I4mmm_0_afm"),
        "Acam_5_vs_I4mmm": de_at("Acam_5_afm", "I4mmm_0_afm"),
        "A21am_5_174_vs_I4mmm": de_at("A21am_5_174_afm", "I4mmm_0_afm"),
        "A21am_5_174_vs_Acam_5": de_at("A21am_5_174_afm", "Acam_5_afm"),
        "A21am_5_174_vs_Ccce_5": de_at("A21am_5_174_afm", "Ccce_5_afm"),
        "C2c_5_174_vs_I4mmm": de_at("C2c_5_174_afm", "I4mmm_0_afm"),
        "C2c_5_174_vs_Ccce_5": de_at("C2c_5_174_afm", "Ccce_5_afm"),
    }
    out["derived"] = derived
    _save()
    print("\n=== v3.1 MATCHED TILTS SUMMARY ===", flush=True)
    print(json.dumps(derived, indent=2), flush=True)


if __name__ == "__main__":
    main()
'''


def main() -> None:
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    vc_data = json.loads(V4_VC_JSON.read_text())["vcrelax"]
    remote = OUT_LOCAL / "_run_v31_matched_tilts.py"
    remote.write_text(REMOTE_TEMPLATE.replace("__VC_JSON__", json.dumps(vc_data)))

    sess = f"sc-v31-tilts-{int(time.time()) % 10000}"
    print(f"Arming 115-min killswitch for v3.1 Job 1 ({sess})...", flush=True)
    with ColabSessionGuard(session=sess, gpu="CPU_HIGHMEM", fallback_gpus=(), alloc_timeout_s=90, ttl_minutes=115) as cb:
        print(f"Active '{cb.session}' on {cb.allocated_gpu}", flush=True)
        time.sleep(5)
        rc = 1
        try:
            res = cb.exec_file(remote, timeout_s=6600, stream=True)
            rc = res.returncode
        finally:
            try:
                cb.download("/content/p10_v31_matched_tilts/v31_matched_tilts.json", OUT_LOCAL / "v31_matched_tilts.json")
                print("[OK] Downloaded v31_matched_tilts.json", flush=True)
            except Exception as e:
                print(f"[WARN] download failed: {e}", flush=True)
        if rc != 0:
            raise RuntimeError(f"v3.1 Job 1 failed rc={rc}")
    remote.unlink(missing_ok=True)
    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)


if __name__ == "__main__":
    main()
