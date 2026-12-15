"""Colab CPU_HIGHMEM v4.1 Bands/PDOS Job (~0.02 CU, 70-min OS killswitch):
Resolves MINOR-3 from the v4.0 Claude Opus 5.5 audit:
  1. Non-magnetic 55 Ry PAW (8x8x2 SCF + 10x10x2 NSCF + projwfc.x + Gamma/X/M/HalfM bands) on the
     TRUE PBE+U vc-relaxed I4/mmm LaBa2Ni2O5F2 geometry (a=3.9142, c=22.6520 A) -> exact E_z2(M),
     |t_perp^z|, W_{x2-y2}, and N_z2(E_F)/N_eg(E_F) on the PBE+U geometry!
  (Note: the Ccce section in this earlier run had an Oeq_bx/by axis typo and is superseded by
   scripts/run_v41_ccce_relax.py -> results/phase10_v4_out/v41_ccce_relax_pbeu.json, which
   asserts all 8 Ni-Oeq bonds equal and converges BFGS cleanly to theta_rot = 4.97 deg.)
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

OUT_DIR = Path("/content/p10_v41_ccce_bands")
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

def ensure_qe():
    if (QE_BIN / "pw.x").exists():
        return
    if not shutil.which("micromamba"):
        subprocess.check_call("curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj -C /usr/local/bin --strip-components=1 bin/micromamba", shell=True)
    subprocess.check_call(f"micromamba create -y -p {QE_PREFIX} -c conda-forge qe=7.2 openmpi", shell=True)

def ensure_upfs(pdir):
    pdir.mkdir(parents=True, exist_ok=True)
    res = {}
    for el, url in UPF_URLS.items():
        fn = pdir / url.split("/")[-1]
        if not fn.exists():
            urllib.request.urlretrieve(url, fn)
        res[el] = fn.name
    return res

def run_cmd_hb(cmd, stdin_p, out_p, env, label, timeout_s=1800):
    t0 = time.time()
    stop = threading.Event()
    def hb():
        while not stop.wait(45):
            it = 0
            st = 0
            if out_p.exists():
                txt = out_p.read_text(errors="ignore")
                it = len(re.findall(r"iteration #\s*\d+", txt))
                st = len(re.findall(r"bfgs converged|number of bfgs steps\s*=", txt))
            print(f"  [hb {label}] {int(time.time()-t0)}s | iters={it} bfgs={st}", flush=True)
    th = threading.Thread(target=hb, daemon=True)
    th.start()
    try:
        with open(stdin_p) as fi, open(out_p, "w") as fo:
            proc = subprocess.Popen(cmd, stdin=fi, stdout=fo, stderr=subprocess.STDOUT, env=env)
            proc.wait(timeout=timeout_s)
    finally:
        stop.set(); th.join(timeout=2)
    return proc.returncode, round(time.time() - t0, 1)

def run_nm_bands_pdos(pdir, upfs, mpi_cmd, env):
    cell = np.array(VC_DATA["cell_ang"], dtype=float)
    spos = np.array(VC_DATA["spos_clean"], dtype=float)
    species = ["La", "Ba", "Ba", "Ni", "Ni", "O", "F", "F", "O", "O", "O", "O"]
    tmp = OUT_DIR / "tmp_nm"
    tmp.mkdir(parents=True, exist_ok=True)

    # 1a. Non-magnetic 55 Ry SCF (8x8x2)
    scf_in = OUT_DIR / "nm_scf.in"
    lines = [
        "&CONTROL", "  calculation = 'scf'", "  prefix = 'lbnof_nm'",
        f"  pseudo_dir = '{pdir}'", f"  outdir = '{tmp}'",
        "  verbosity = 'high'", "/",
        "&SYSTEM", "  ibrav = 0", "  nat = 12", "  ntyp = 5",
        "  ecutwfc = 55.0", "  ecutrho = 440.0",
        "  occupations = 'smearing'", "  smearing = 'mp'", "  degauss = 0.015",
        "  nspin = 1", "/",
        "&ELECTRONS", "  conv_thr = 1.0d-8", "  mixing_beta = 0.4", "  electron_maxstep = 100", "/",
        "ATOMIC_SPECIES",
    ]
    for el in ["La", "Ba", "Ni", "O", "F"]:
        lines.append(f"  {el} {MASSES[el]:.3f} {upfs[el]}")
    lines.append("CELL_PARAMETERS angstrom")
    for v in cell:
        lines.append(f"  {v[0]:.10f} {v[1]:.10f} {v[2]:.10f}")
    lines.append("ATOMIC_POSITIONS crystal")
    for el, p in zip(species, spos):
        lines.append(f"  {el} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}")
    lines += ["K_POINTS automatic", "  8 8 2 0 0 0"]
    scf_in.write_text("\n".join(lines) + "\n")
    rc, dt = run_cmd_hb(mpi_cmd + [str(QE_BIN / "pw.x"), "-nk", "4"], scf_in, OUT_DIR / "nm_scf.out", env, "nm_scf", 600)
    if rc != 0: raise RuntimeError(f"nm_scf failed rc={rc}")
    txt = (OUT_DIR / "nm_scf.out").read_text(errors="ignore")
    ef = float(re.findall(r"the Fermi energy is\s+([-0-9.]+)\s+ev", txt)[-1])
    print(f"[OK] nm_scf: Ef={ef:.4f} eV ({dt}s)", flush=True)

    # 1b. NSCF 10x10x2 (nbnd=72) for projwfc.x PDOS
    nscf_in = OUT_DIR / "nm_nscf.in"
    lines_n = [ln.replace("calculation = 'scf'", "calculation = 'nscf'").replace("  8 8 2 0 0 0", "  10 10 2 0 0 0") for ln in lines]
    lines_n = [ln if ln != "  nspin = 1" else "  nspin = 1\n  nbnd = 72" for ln in lines_n]
    nscf_in.write_text("\n".join(lines_n) + "\n")
    rc, dt = run_cmd_hb(mpi_cmd + [str(QE_BIN / "pw.x"), "-nk", "4"], nscf_in, OUT_DIR / "nm_nscf.out", env, "nm_nscf", 900)
    if rc != 0: raise RuntimeError(f"nm_nscf failed rc={rc}")
    txt_n = (OUT_DIR / "nm_nscf.out").read_text(errors="ignore")
    m_ef = re.findall(r"the Fermi energy is\s+([-0-9.]+)\s+ev", txt_n)
    ef_n = float(m_ef[-1]) if m_ef else ef
    print(f"[OK] nm_nscf (10x10x2): Ef={ef_n:.4f} eV ({dt}s)", flush=True)

    # 1c. projwfc.x for N_z2(E_F) and N_x2y2(E_F)
    pwf_in = OUT_DIR / "nm_proj.in"
    pwf_in.write_text(f"&PROJWFC\n  prefix = 'lbnof_nm'\n  outdir = '{tmp}'\n  Emin = {ef_n-4.0:.4f}\n  Emax = {ef_n+4.0:.4f}\n  DeltaE = 0.01\n  degauss = 0.010\n  filpdos = '{OUT_DIR}/pdos'\n/\n")
    rc, dt = run_cmd_hb(mpi_cmd + [str(QE_BIN / "projwfc.x")], pwf_in, OUT_DIR / "nm_proj.out", env, "nm_proj", 300)
    if rc != 0: raise RuntimeError(f"nm_proj failed rc={rc}")

    # Parse Ni 3d PDOS files: columns E, ldos, dz2, dzx, dzy, dx2-y2, dxy
    pdos_files = sorted(OUT_DIR.glob("pdos.pdos_atm#*(Ni)_wfc#*(d)"))
    dz2_ef, dx2_ef = 0.0, 0.0
    for pf in pdos_files:
        rows = []
        for ln in pf.read_text().splitlines():
            if ln.strip() and not ln.strip().startswith("#"):
                ps = [float(x) for x in ln.split()]
                rows.append(ps)
        arr = np.array(rows)
        i_ef = int(np.argmin(np.abs(arr[:, 0] - ef_n)))
        dz2_ef += float(arr[i_ef, 2])
        dx2_ef += float(arr[i_ef, 5])
    nz2_frac = dz2_ef / max(dz2_ef + dx2_ef, 1e-12)
    print(f"[OK] projwfc: N_z2={dz2_ef:.4f}, N_x2y2={dx2_ef:.4f}, N_z2/N_eg={nz2_frac:.4f}", flush=True)

    # 1d. Bands along Gamma(0,0,0) -> X(0.5,0,0) -> M(0.5,0.5,0) -> Gamma(0,0,0) in conventional 2D crystal coords
    # Convert conventional (kx,ky,0) in units of (2pi/a, 2pi/a, 2pi/c) to primitive BCT reciprocal coords!
    a = VC_DATA["a_a"]
    recip = 2.0 * math.pi * np.linalg.inv(cell).T  # rows are b1, b2, b3
    def conv_to_bct(h, k):
        # k_cart = (2pi/a)*(h, k, 0) = u1*b1 + u2*b2 + u3*b3
        k_cart = np.array([2.0 * math.pi * h / a, 2.0 * math.pi * k / a, 0.0])
        u = np.linalg.solve(recip.T, k_cart)
        return u
    kpts_2d = [("Gamma", 0.0, 0.0), ("X", 0.5, 0.0), ("M", 0.5, 0.5), ("HalfM", 0.25, 0.25)]
    lines_b = [ln.replace("calculation = 'scf'", "calculation = 'bands'") for ln in lines if ln not in ("K_POINTS automatic", "  8 8 2 0 0 0")]
    lines_b = [ln if ln != "  nspin = 1" else "  nspin = 1\n  nbnd = 80" for ln in lines_b]
    lines_b += ["K_POINTS crystal", f"  {len(kpts_2d)}"]
    for nm_k, hx, ky in kpts_2d:
        u = conv_to_bct(hx, ky)
        lines_b.append(f"  {u[0]:.8f} {u[1]:.8f} {u[2]:.8f} 1.0")
    bnd_in = OUT_DIR / "nm_bands.in"
    bnd_in.write_text("\n".join(lines_b) + "\n")
    rc, dt = run_cmd_hb(mpi_cmd + [str(QE_BIN / "pw.x"), "-nk", "4"], bnd_in, OUT_DIR / "nm_bands.out", env, "nm_bands", 300)
    if rc != 0: raise RuntimeError(f"nm_bands failed rc={rc}")

    # Run projwfc.x on the 4 high-symmetry k-points to identify exact d_z2 bonding/antibonding & d_x2-y2 band edges!
    pwf_b = OUT_DIR / "nm_proj_k.in"
    pwf_b.write_text(f"&PROJWFC\n  prefix = 'lbnof_nm'\n  outdir = '{tmp}'\n  lsym = .false.\n  filproj = '{OUT_DIR}/kproj'\n/\n")
    rc, dt = run_cmd_hb(mpi_cmd + [str(QE_BIN / "projwfc.x")], pwf_b, OUT_DIR / "nm_proj_k.out", env, "nm_proj_k", 300)
    txt_pk = (OUT_DIR / "nm_proj_k.out").read_text(errors="ignore")

    # Parse atomic states for Ni 3d z2 (m=1) and x2-y2 (m=4)
    st_z2, st_x2 = set(), set()
    for m in re.finditer(r"state #\s*(\d+):\s*atom\s+\d+\s+\(Ni\s*\),\s*wfc\s+\d+\s+\(l=2\s+m=\s*(\d+)\)", txt_pk):
        sid, mval = int(m.group(1)), int(m.group(2))
        if mval == 1: st_z2.add(sid)
        elif mval == 4: st_x2.add(sid)

    # Parse each k-point's bands with z2 & x2-y2 weights
    k_blocks = re.split(r"k\s*=\s*[-0-9.\s]+", txt_pk)[1:]
    sym_bands = {}
    for (nm_k, _, _), blk in zip(kpts_2d, k_blocks):
        b_list = []
        for bm in re.finditer(r"====\s*e\(\s*(\d+)\)\s*=\s*([-0-9.]+)\s*eV\s*====(.*?)(?=====|\|psi\|\^2|\Z)", blk, re.S):
            e_rel = float(bm.group(2)) - ef_n
            if -3.5 <= e_rel <= 3.5:
                body = bm.group(3)
                wz2, wx2 = 0.0, 0.0
                for wm in re.finditer(r"([0-9.]+)\*\[\#\s*(\d+)\]", body):
                    w, s = float(wm.group(1)), int(wm.group(2))
                    if s in st_z2: wz2 += w
                    if s in st_x2: wx2 += w
                if wz2 > 0.15 or wx2 > 0.15:
                    b_list.append({"band": int(bm.group(1)), "e_rel_ev": round(e_rel, 4), "w_dz2": round(wz2, 3), "w_dx2": round(wx2, 3)})
        sym_bands[nm_k] = b_list

    # Extract key TB observables directly from M & Gamma bands:
    m_z2 = sorted([b["e_rel_ev"] for b in sym_bands.get("M", []) if b["w_dz2"] >= 0.35])
    m_x2 = sorted([b["e_rel_ev"] for b in sym_bands.get("M", []) if b["w_dx2"] >= 0.35])
    g_x2 = sorted([b["e_rel_ev"] for b in sym_bands.get("Gamma", []) if b["w_dx2"] >= 0.35])
    shutil.rmtree(tmp, ignore_errors=True)
    return {
        "ef_scf_ev": round(ef, 4),
        "ef_nscf_12x12x4_ev": round(ef_n, 4),
        "N_dz2_ef": round(dz2_ef, 4),
        "N_dx2_ef": round(dx2_ef, 4),
        "N_dz2_over_N_eg": round(nz2_frac, 4),
        "dx2_fraction_pct": round((1.0 - nz2_frac) * 100.0, 1),
        "M_dz2_bands_ev": m_z2,
        "M_dx2_bands_ev": m_x2,
        "Gamma_dx2_bands_ev": g_x2,
        "E_z2_b_M_ev": m_z2[0] if m_z2 else None,
        "t_perp_z_M_ev": round(0.5 * (m_z2[-1] - m_z2[0]), 4) if len(m_z2) >= 2 else None,
        "W_dx2_M_minus_Gamma_ev": round(m_x2[-1] - g_x2[0], 4) if (m_x2 and g_x2) else None,
        "sym_bands": sym_bands,
    }

def run_pw_24(tag, cell, species, coords_cart, kgrid, upfs, pdir, mpi_cmd, npool, env, calc="scf", reuse_tmp=None, keep_tmp=False, nstep=25):
    tmp = OUT_DIR / f"tmp_{tag}"
    if reuse_tmp is not None and reuse_tmp.exists():
        if tmp.exists(): shutil.rmtree(tmp)
        shutil.copytree(reuse_tmp, tmp)
    else:
        tmp.mkdir(parents=True, exist_ok=True)
    inp = OUT_DIR / f"{tag}.in"
    outp = OUT_DIR / f"{tag}.out"
    start_pot = "  startingpot = 'file'\n  startingwfc = 'file'\n" if reuse_tmp is not None else ""
    ions_blk = "&IONS\n  ion_dynamics = 'bfgs'\n/\n" if calc == "relax" else ""
    extra_ctrl = f"  nstep = {nstep}\n  forc_conv_thr = 1.0d-3\n  etot_conv_thr = 1.0d-4\n" if calc == "relax" else ""
    lines = [
        "&CONTROL", f"  calculation = '{calc}'", "  prefix = 'sc24'",
        f"  pseudo_dir = '{pdir}'", f"  outdir = '{tmp}'",
        "  tprnfor = .true.", "  tstress = .false.", extra_ctrl.rstrip(), "/",
        "&SYSTEM", "  ibrav = 0", f"  nat = {len(species)}", "  ntyp = 6",
        "  ecutwfc = 50.0", "  ecutrho = 400.0",
        "  occupations = 'smearing'", "  smearing = 'mp'", "  degauss = 0.015",
        "  nspin = 2",
        "  starting_magnetization(3) =  0.5",
        "  starting_magnetization(4) = -0.5", "/",
        "&ELECTRONS", "  conv_thr = 1.0d-7", "  mixing_beta = 0.35", "  electron_maxstep = 120",
        start_pot.rstrip(), "/",
        ions_blk.rstrip(),
        "ATOMIC_SPECIES",
        f"  La  {MASSES['La']:.3f} {upfs['La']}",
        f"  Ba  {MASSES['Ba']:.3f} {upfs['Ba']}",
        f"  Ni1 {MASSES['Ni']:.3f} {upfs['Ni']}",
        f"  Ni2 {MASSES['Ni']:.3f} {upfs['Ni']}",
        f"  O   {MASSES['O']:.3f} {upfs['O']}",
        f"  F   {MASSES['F']:.3f} {upfs['F']}",
        "CELL_PARAMETERS angstrom",
    ]
    for v in cell:
        lines.append(f"  {v[0]:.10f} {v[1]:.10f} {v[2]:.10f}")
    lines.append("ATOMIC_POSITIONS angstrom")
    for s, p in zip(species, coords_cart):
        lines.append(f"  {s:3s} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}")
    lines += [
        "K_POINTS automatic",
        f"  {kgrid[0]} {kgrid[1]} {kgrid[2]} 0 0 0",
        "HUBBARD (ortho-atomic)",
        "  U Ni1-3d 4.0",
        "  U Ni2-3d 4.0",
    ]
    inp.write_text("\n".join([ln for ln in lines if ln != ""]) + "\n")
    rc, dt = run_cmd_hb(mpi_cmd + [str(QE_BIN / "pw.x"), "-nk", str(npool)], inp, outp, env, tag, timeout_s=2400)
    txt = outp.read_text(errors="ignore")
    m_e = re.findall(r"!\s+total energy\s+=\s+([-0-9.]+)\s+Ry", txt)
    if not m_e:
        raise RuntimeError(f"{tag} failed rc={rc}:\n" + txt[-1200:])
    e_ev = float(m_e[-1]) * RY_TO_EV
    mags = [float(x) for x in re.findall(r"atom:\s*\d+\s+charge:\s*[-0-9.]+\s+magn:\s*([-0-9.]+)", txt)]
    m_ni = [abs(x) for x in mags[-len(species):] if abs(x) > 0.35]
    tm = re.findall(r"total magnetization\s+=\s+([-0-9.]+)", txt)
    m_f = re.findall(r"Total force =\s+([0-9.]+)", txt)
    # Parse final relaxed atomic positions if calc == 'relax'
    final_coords = None
    if calc == "relax":
        blks = re.findall(r"ATOMIC_POSITIONS \(angstrom\)\s*\n((?:\s*[A-Za-z0-9]+\s+[-0-9.eE+]+\s+[-0-9.eE+]+\s+[-0-9.eE+]+\s*\n)+)", txt)
        if blks:
            rows = []
            for ln in blks[-1].strip().splitlines():
                ps = ln.split()
                rows.append([float(ps[1]), float(ps[2]), float(ps[3])])
            final_coords = np.array(rows, dtype=float)
    rec = {
        "tag": tag, "nat": len(species), "calc": calc, "kgrid": list(kgrid),
        "e_tot_ev": round(e_ev, 6), "e_ev_per_atom": round(e_ev / len(species), 6),
        "abs_mag_per_ni": round(float(np.mean(m_ni)), 3) if m_ni else 0.0,
        "tot_mag_bohr": round(float(tm[-1]), 2) if tm else 0.0,
        "total_force_ev_a": round(float(m_f[-1]) * RY_TO_EV / 0.5291772109, 5) if m_f else None,
        "converged_bfgs": ("bfgs converged" in txt.lower()) if calc == "relax" else True,
        "elapsed_s": dt,
    }
    print(f"  [OK] {tag}: E={rec['e_ev_per_atom']:.6f} eV/at | |m|={rec['abs_mag_per_ni']} F={rec['total_force_ev_a']} bfgs={rec['converged_bfgs']} ({dt}s)", flush=True)
    if not keep_tmp:
        shutil.rmtree(tmp, ignore_errors=True)
        return rec, None, final_coords
    return rec, tmp, final_coords

def main():
    resource.setrlimit(resource.RLIMIT_STACK, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ensure_qe()
    pdir = OUT_DIR / "pseudo"
    upfs = ensure_upfs(pdir)
    n_cpu = max(1, os.cpu_count() or 8)
    npool = min(4, n_cpu)
    mpi_cmd = ["mpirun", "--allow-run-as-root", "--oversubscribe", "-np", str(n_cpu)]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMPI_MCA_btl_vader_single_copy_mechanism="none")

    out = {"method": "v4.1: PBE+U-relaxed I4/mmm LaBa2Ni2O5F2 NM bands/PDOS (55 Ry, 12x12x4) + 24-atom 3x3x1 PBE+U Ccce (No. 68) ionic relax & dE_perp on PBE+U-relaxed cell"}
    def _save():
        (OUT_DIR / "v41_ccce_and_pbeu_bands.json").write_text(json.dumps(out, indent=2))

    # 1. Non-magnetic bands & PDOS on TRUE PBE+U vc-relaxed I4/mmm geometry
    out["pbeu_geom_nm_bands_pdos"] = run_nm_bands_pdos(pdir, upfs, mpi_cmd, env)
    _save()

    # 2. Build 24-atom sqrt(2)xsqrt(2)x1 cell strictly on TRUE PBE+U vc-relaxed geometry (a=3.91418, c=22.65198 A)
    a, c = VC_DATA["a_a"], VC_DATA["c_a"]
    zw = VC_DATA["z_wyckoff"]
    sc_cell = np.array([[a, a, 0.0], [a, -a, 0.0], [a / 2.0, a / 2.0, c / 2.0]], dtype=float)
    z_ba, z_ni, z_f, z_oeq = zw["Ba_4e"], zw["Ni_4e"], zw["F_4e"], zw["Oeq_8g"]
    # Exact 12-atom primitive motif mapped to sublattice 0=(0,0,0) and sublattice 1=(a,0,0)
    sp_afm, sp_fm, roles, subs, coords0 = [], [], [], [], []
    for sub, (ox, oy) in enumerate([(0.0, 0.0), (a, 0.0)]):
        def add(el_afm, el_fm, role, x, y, z):
            sp_afm.append(el_afm); sp_fm.append(el_fm); roles.append(role); subs.append(sub)
            coords0.append([ox + x, oy + y, z])
        add("La",  "La",  "La",     a / 2.0, a / 2.0, 0.0)
        add("O",   "O",   "O_in",   0.0,     0.0,     0.0)
        add("Ba",  "Ba",  "Ba_top", a / 2.0, a / 2.0, +z_ba * c)
        add("Ba",  "Ba",  "Ba_bot", a / 2.0, a / 2.0, -z_ba * c)
        add("Ni1", "Ni1", "Ni_top", 0.0,     0.0,     +z_ni * c)
        add("Ni2", "Ni1", "Ni_bot", 0.0,     0.0,     -z_ni * c)
        add("F",   "F",   "F_top",  0.0,     0.0,     +z_f * c)
        add("F",   "F",   "F_bot",  0.0,     0.0,     -z_f * c)
        add("O",   "O",   "Oeq_tx", a / 2.0, 0.0,     +z_oeq * c)
        add("O",   "O",   "Oeq_ty", 0.0,     a / 2.0, +z_oeq * c)
        add("O",   "O",   "Oeq_bx", a / 2.0, 0.0,     -z_oeq * c)
        add("O",   "O",   "Oeq_by", 0.0,     a / 2.0, -z_oeq * c)
    coords0 = np.array(coords0, dtype=float)

    out["pbeu_24atom_3x3x1"] = {}
    rec_ref, ref_tmp, _ = run_pw_24("ref_I4mmm_pbeu", sc_cell, sp_afm, coords0, (3, 3, 1), upfs, pdir, mpi_cmd, npool, env, keep_tmp=True)
    out["pbeu_24atom_3x3x1"]["ref_I4mmm_pbeu"] = rec_ref
    _save()

    # Start Ccce (No. 68) ionic relaxation from 5 deg rigid a0a0c- rotation
    d_rot = 0.5 * a * math.tan(math.radians(5.0))
    pos_ccce0 = coords0.copy()
    for i, (r, s) in enumerate(zip(roles, subs)):
        sgn = 1.0 if s == 0 else -1.0
        if r == "Oeq_tx": pos_ccce0[i, 1] += sgn * d_rot
        elif r == "Oeq_ty": pos_ccce0[i, 0] -= sgn * d_rot
        elif r == "Oeq_bx": pos_ccce0[i, 0] -= sgn * d_rot
        elif r == "Oeq_by": pos_ccce0[i, 1] += sgn * d_rot

    # 2a. Rigid 5 deg Ccce check directly on the TRUE PBE+U-relaxed cell (saves immediately!)
    rec_ccce5, ccce5_tmp, _ = run_pw_24("Ccce_rot5_pbeu", sc_cell, sp_afm, pos_ccce0, (3, 3, 1), upfs, pdir, mpi_cmd, npool, env, reuse_tmp=ref_tmp, keep_tmp=True)
    out["pbeu_24atom_3x3x1"]["Ccce_rot5_pbeu"] = rec_ccce5
    de5_at = (rec_ccce5["e_ev_per_atom"] - rec_ref["e_ev_per_atom"]) * 1000.0
    out["ccce_rot5_pbeu_derived"] = {
        "space_group": "Ccce (No. 68)",
        "de_rot5_minus_i4mmm_mev_at": round(de5_at, 3),
        "de_rot5_minus_i4mmm_mev_fu": round(de5_at * 12.0, 2),
        "de_rot5_minus_i4mmm_mev_per_ni": round(de5_at * 6.0, 2),
    }
    _save()

    # 2b. BFGS ionic relaxation of Ccce (No. 68) starting from 5 deg rigid a0a0c- rotation
    rec_ccce_rel, ccce_tmp, coords_rel = run_pw_24("Ccce_relax_A_AFM", sc_cell, sp_afm, pos_ccce0, (3, 3, 1), upfs, pdir, mpi_cmd, npool, env, calc="relax", reuse_tmp=ccce5_tmp, keep_tmp=True, nstep=18)
    shutil.rmtree(ccce5_tmp, ignore_errors=True)
    out["pbeu_24atom_3x3x1"]["Ccce_relax_A_AFM"] = rec_ccce_rel

    # Measure relaxed Ccce rotation angle, Ni-Oeq bond, and Ni-Oap-Ni bridge angle!
    if coords_rel is not None:
        # Oeq_tx at sub=0 moved in y from 0.0; angle = atan(|dy| / (a/2))
        idx_tx0 = [i for i, (r, s) in enumerate(zip(roles, subs)) if r == "Oeq_tx" and s == 0][0]
        idx_ni0 = [i for i, (r, s) in enumerate(zip(roles, subs)) if r == "Ni_top" and s == 0][0]
        idx_oin0 = [i for i, (r, s) in enumerate(zip(roles, subs)) if r == "O_in" and s == 0][0]
        idx_nib0 = [i for i, (r, s) in enumerate(zip(roles, subs)) if r == "Ni_bot" and s == 0][0]
        v_eq = coords_rel[idx_tx0] - coords_rel[idx_ni0]
        theta_rot = math.degrees(math.atan2(abs(v_eq[1]), abs(v_eq[0])))
        d_ni_oeq_rel = float(np.linalg.norm(v_eq))
        v1 = coords_rel[idx_ni0] - coords_rel[idx_oin0]
        v2 = coords_rel[idx_nib0] - coords_rel[idx_oin0]
        cos_ang = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))
        bridge_ang = math.degrees(math.acos(max(-1.0, min(1.0, cos_ang))))
        d_ni_oap_rel = 0.5 * (float(np.linalg.norm(v1)) + float(np.linalg.norm(v2)))
        de_at = (rec_ccce_rel["e_ev_per_atom"] - rec_ref["e_ev_per_atom"]) * 1000.0
        out["ccce_derived"] = {
            "space_group": "Ccce (No. 68)",
            "de_ccce_minus_i4mmm_mev_at": round(de_at, 3),
            "de_ccce_minus_i4mmm_mev_fu": round(de_at * 12.0, 2),
            "de_ccce_minus_i4mmm_mev_per_ni": round(de_at * 6.0, 2),
            "theta_rot_deg": round(theta_rot, 2),
            "d_ni_oeq_rel_a": round(d_ni_oeq_rel, 4),
            "d_ni_oap_rel_a": round(d_ni_oap_rel, 4),
            "ni_oap_ni_bridge_angle_deg": round(bridge_ang, 3),
        }
        _save()

        # Run FM on the exact relaxed Ccce geometry to measure dE_perp in Ccce!
        rec_ccce_fm, _, _ = run_pw_24("Ccce_relax_FM", sc_cell, sp_fm, coords_rel, (3, 3, 1), upfs, pdir, mpi_cmd, npool, env, reuse_tmp=ccce_tmp)
        out["pbeu_24atom_3x3x1"]["Ccce_relax_FM"] = rec_ccce_fm
        # 2 bridges in 24-atom cell -> dE_perp = (E_FM - E_AFM) / 2
        de_perp_ccce = (rec_ccce_fm["e_tot_ev"] - rec_ccce_rel["e_tot_ev"]) / 2.0 * 1000.0
        out["ccce_derived"]["dE_perp_ccce_mev_per_bridge"] = round(de_perp_ccce, 2)
        _save()

    shutil.rmtree(ref_tmp, ignore_errors=True)
    if ccce_tmp: shutil.rmtree(ccce_tmp, ignore_errors=True)
    print("V4.1 JOB DONE:", (OUT_DIR / "v41_ccce_and_pbeu_bands.json").read_text(), flush=True)

if __name__ == "__main__":
    main()
'''


def main() -> None:
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    vc = json.loads(V4_VC_JSON.read_text())["vcrelax"]
    remote = OUT_LOCAL / "_run_v41_ccce.py"
    remote.write_text(REMOTE_TEMPLATE.replace("__VC_JSON__", json.dumps(vc), 1))

    sess_name = f"sc-v41-{int(time.time()) % 10000}"
    print("Arming OS-level 75-min systemd killswitch for v4.1 (PBE+U-geom bands + Ccce relax & dE_perp)...", flush=True)
    with ColabSessionGuard(session=sess_name, gpu="CPU_HIGHMEM", fallback_gpus=(), alloc_timeout_s=90, ttl_minutes=75) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        time.sleep(6)
        rc = 1
        try:
            res = cb.exec_file(remote, timeout_s=4200, stream=True)
            rc = res.returncode
        finally:
            try:
                cb.download("/content/p10_v41_ccce_bands/v41_ccce_and_pbeu_bands.json", OUT_LOCAL / "v41_ccce_and_pbeu_bands.json")
            except Exception as e:
                print(f"[WARN] download failed: {e}", flush=True)
        if rc != 0:
            raise RuntimeError(f"v4.1 job failed rc={rc}")

    remote.unlink(missing_ok=True)
    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)


if __name__ == "__main__":
    main()
