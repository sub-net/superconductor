"""Colab CPU_HIGHMEM v3.0 Job 4 (~0.10 CU, 95-min OS killswitch):
Fast cleanup closing the remaining 4 items:
  1. BaNiF4 (Cmc2_1, 12-at AFM): 45 Ry vc-relax -> 55 Ry 3x3x3 SCF (mixing_beta=0.15)
  2. La2NiO4 (sqrt2xsqrt2 BCT AFM, 14-at): 45 Ry vc-relax -> 55 Ry 3x3x2 SCF
  3. La2BaNiO5 (Immm 1D-AFM, 18-at): 45 Ry vc-relax -> 55 Ry 3x3x2 SCF
  4. Ccce (4.97 deg, 24-at NM): 55 Ry 4x4x2 SCF + 4x4x2 NSCF + projwfc PDOS + 3-kpt bands (Gamma, X_cc, M_cc)

Writes:
  - results/phase10_v4_out/v30_cleanup_finish.json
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

OUT_DIR = Path("/content/p10_v30_cleanup")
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

def min_dist_check(cell, spos):
    cell = np.asarray(cell, float); spos = np.asarray(spos, float); dmin = 99.0
    for i in range(len(spos)):
        for j in range(i + 1, len(spos)):
            df = spos[j] - spos[i]
            for ix in (-1, 0, 1):
                for iy in (-1, 0, 1):
                    for iz in (-1, 0, 1):
                        d = float(np.linalg.norm((df + np.array([ix, iy, iz])) @ cell))
                        if d < dmin:
                            dmin = d
    return round(dmin, 4)

def run_cmd_hb(cmd, stdin_p, out_p, env, label, timeout_s=900):
    t0 = time.time()
    stop = threading.Event()
    def hb():
        while not stop.wait(45):
            if out_p.exists():
                txt = out_p.read_text(errors="ignore")
                bfgs = len(re.findall(r"!\s+total energy\s+=", txt))
                it = len(re.findall(r"iteration #\s*\d+", txt))
                print(f"  [hb {label}] {int(time.time()-t0)}s | scf={bfgs} iters={it}", flush=True)
    th = threading.Thread(target=hb, daemon=True)
    th.start()
    try:
        with open(stdin_p) as fi, open(out_p, "w") as fo:
            proc = subprocess.Popen(cmd, stdin=fi, stdout=fo, stderr=subprocess.STDOUT, env=env)
            try:
                proc.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                print(f"  [WARN {label}] timeout at {timeout_s}s; terminating", flush=True)
                proc.terminate()
                try: proc.wait(timeout=15)
                except subprocess.TimeoutExpired: proc.kill()
                return -15, round(time.time() - t0, 1)
    finally:
        stop.set(); th.join(timeout=2)
    return proc.returncode, round(time.time() - t0, 1)

def parse_final(txt: str, nat: int, f_cell, f_spos):
    cb = re.findall(r"CELL_PARAMETERS\s*\(angstrom\)\s*\n((?:\s*[-0-9.eE+]+\s+[-0-9.eE+]+\s+[-0-9.eE+]+\s*\n){3})", txt)
    pb = re.findall(r"ATOMIC_POSITIONS\s*\(crystal\)\s*\n((?:\s*\S+\s+[-0-9.eE+]+\s+[-0-9.eE+]+\s+[-0-9.eE+]+\s*\n){" + str(nat) + r"})", txt)
    cell = np.array([list(map(float, ln.split()[:3])) for ln in cb[-1].strip().splitlines()], float) if cb else f_cell
    spos = (np.array([list(map(float, ln.split()[1:4])) for ln in pb[-1].strip().splitlines()], float) % 1.0) if pb else f_spos
    return cell, spos

def run_pw(tag, calc, cell, species, spos, kgrid, ecutwfc, upfs, pdir, mpi_cmd, env, mag_mode="afm", use_u=True, beta=0.25, keep_tmp=False, timeout_s=800):
    tmp = OUT_DIR / f"tmp_{tag}"
    tmp.mkdir(parents=True, exist_ok=True)
    inp = OUT_DIR / f"{tag}.in"; outp = OUT_DIR / f"{tag}.out"
    uniq = []
    for s in species:
        if s not in uniq: uniq.append(s)
    sp_lines, mag_lines, hub_lines = [], [], []
    for idx, s in enumerate(uniq, 1):
        b = re.sub(r"\d+$", "", s)
        sp_lines.append(f"  {s:4s} {MASSES[b]:.3f} {upfs[b]}")
        if b == "Ni":
            if use_u: hub_lines.append(f"  U {s}-3d 4.0")
            if mag_mode == "afm":
                mag_lines.append(f"  starting_magnetization({idx}) = {'+0.65' if s=='Ni1' else '-0.65'}")
    nspin = 1 if mag_mode == "nm" else 2
    ctrl_ex = ["  forc_conv_thr = 1.0d-3", "  etot_conv_thr = 1.0d-4", "  nstep = 15"] if calc == "vc-relax" else []
    ic_blk = ["&IONS", "  ion_dynamics = 'bfgs'", "/", "&CELL", "  cell_dynamics = 'bfgs'", "  press = 0.0", "  press_conv_thr = 0.5", "/"] if calc == "vc-relax" else []
    lines = [
        "&CONTROL", f"  calculation = '{calc}'", f"  prefix = '{tag}'",
        f"  pseudo_dir = '{pdir}'", f"  outdir = '{tmp}'",
        "  tprnfor = .true.", "  tstress = .true.", *ctrl_ex, "/",
        "&SYSTEM", "  ibrav = 0", f"  nat = {len(species)}", f"  ntyp = {len(uniq)}",
        f"  ecutwfc = {ecutwfc:.1f}", f"  ecutrho = {ecutwfc*8.0:.1f}",
        "  occupations = 'smearing'", "  smearing = 'mp'", "  degauss = 0.015",
        f"  nspin = {nspin}", *mag_lines, "/",
        "&ELECTRONS", f"  conv_thr = {'1.0d-6' if calc=='vc-relax' else '1.0d-7'}",
        f"  mixing_beta = {beta:.2f}", "  electron_maxstep = 180", "/",
        *ic_blk, "ATOMIC_SPECIES", *sp_lines, "CELL_PARAMETERS angstrom",
    ] + [f"  {v[0]:.10f} {v[1]:.10f} {v[2]:.10f}" for v in cell] + ["ATOMIC_POSITIONS crystal"] + [
        f"  {s:4s} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}" for s, p in zip(species, spos)
    ] + ["K_POINTS automatic", f"  {kgrid[0]} {kgrid[1]} {kgrid[2]} 0 0 0"]
    if hub_lines:
        lines += ["HUBBARD (ortho-atomic)", *hub_lines]
    inp.write_text("\n".join(lines) + "\n")
    rc, dt = run_cmd_hb(mpi_cmd + [str(QE_BIN / "pw.x"), "-nk", "2"], inp, outp, env, tag, timeout_s=timeout_s)
    txt = outp.read_text(errors="ignore")
    if not keep_tmp:
        shutil.rmtree(tmp, ignore_errors=True)
    m_e = re.findall(r"!\s+total energy\s+=\s+([-0-9.]+)\s+Ry", txt)
    if not m_e:
        raise RuntimeError(f"{tag} failed rc={rc}:\n" + txt[-1000:])
    e_ev = float(m_e[-1]) * RY_TO_EV
    m_f = re.findall(r"Total force\s+=\s+([0-9.]+)", txt)
    m_p = re.findall(r"P=\s*([-0-9.]+)", txt)
    m_abs = re.findall(r"absolute magnetization\s+=\s+([-0-9.]+)", txt)
    m_ef = re.findall(r"the Fermi energy is\s+([-0-9.]+)\s+ev", txt)
    n_ni = sum(1 for s in species if s.startswith("Ni"))
    cell_f, spos_f = parse_final(txt, len(species), np.asarray(cell, float), np.asarray(spos, float))
    counts = {}
    for s in species:
        b = re.sub(r"\d+$", "", s); counts[b] = counts.get(b, 0) + 1
    res = {
        "tag": tag, "calc": calc, "nat": len(species), "counts": counts,
        "ecutwfc_ry": ecutwfc, "kgrid": list(kgrid), "mag_mode": mag_mode,
        "e_tot_ev": round(e_ev, 6), "e_ev_per_atom": round(e_ev / len(species), 6),
        "e_fermi_ev": round(float(m_ef[-1]), 5) if m_ef else None,
        "abs_mag_per_ni": round(float(m_abs[-1]) / n_ni, 3) if (m_abs and n_ni) else 0.0,
        "total_force_ev_a": round(float(m_f[-1]) * RY_TO_EV / 0.529177, 5) if m_f else None,
        "pressure_kbar": round(float(m_p[-1]), 2) if m_p else None,
        "min_dist_a": min_dist_check(cell_f, spos_f),
        "cell_ang": np.round(cell_f, 7).tolist(), "spos": np.round(spos_f, 7).tolist(),
        "elapsed_s": dt,
    }
    print(f"  [DONE {tag}] E/at={res['e_ev_per_atom']:.6f} | |m|={res['abs_mag_per_ni']} | P={res['pressure_kbar']} | dmin={res['min_dist_a']} | {dt}s", flush=True)
    return res, cell_f, spos_f

def build_c(a, b, c, ops, wyck):
    Lc = np.diag([a, b, c])
    cp = np.array([[0.5*a, 0.5*b, 0.0], [0.5*a, -0.5*b, 0.0], [0.0, 0.0, c]], float)
    ip = np.linalg.inv(cp)
    atoms = []
    for sp, (x0, y0, z0) in wyck:
        pts = []
        for op in ops:
            pp = ((np.array(op(x0, y0, z0), float) @ Lc) @ ip) % 1.0
            if not any(np.linalg.norm(((pp - q + 0.5) % 1.0) - 0.5) < 1e-3 for q in pts): pts.append(pp)
        for p in pts: atoms.append((sp, p))
    return cp, [s for s, _ in atoms], np.array([p for _, p in atoms], float)

def main():
    resource.setrlimit(resource.RLIMIT_STACK, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ensure_qe()
    pdir = OUT_DIR / "upfs"; upfs = ensure_upfs(pdir)
    ncpu = os.cpu_count() or 8
    mpi_cmd = ["mpirun", "--allow-run-as-root", "--oversubscribe", "-np", str(ncpu)]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

    out = {"runs": {}, "ccce_electronic": {}}
    def _save():
        (OUT_DIR / "v30_cleanup_finish.json").write_text(json.dumps(out, indent=2))

    # 1. Ccce 24-at NM PDOS + 3-kpt bands FIRST (~12 min, guaranteed to finish!)
    print("\n=== 1. Ccce (4.97 deg) 24-at non-magnetic PAW PDOS & bands ===", flush=True)
    a_b, c_b = float(VC_DATA["a_a"]), float(VC_DATA["c_a"])
    zw = VC_DATA["z_wyckoff"]
    z_ba, z_ni, z_f, z_oeq = zw["Ba_4e"], zw["Ni_4e"], zw["F_4e"], zw["Oeq_8g"]
    sc_cell = np.array([[a_b, a_b, 0.0], [a_b, -a_b, 0.0], [0.5*a_b, 0.5*a_b, 0.5*c_b]], float)
    inv_sc = np.linalg.inv(sc_cell)
    d_rot = 0.5 * a_b * math.tan(math.radians(4.97))
    sp_24, coords_24 = [], []
    for sub, (ox, oy) in enumerate([(0.0, 0.0), (a_b, 0.0)]):
        sgn = 1.0 if sub == 0 else -1.0
        for el, x, y, z in [
            ("La", 0.5*a_b, 0.5*a_b, 0.0), ("O", 0.0, 0.0, 0.0),
            ("Ba", 0.5*a_b, 0.5*a_b, +z_ba*c_b), ("Ba", 0.5*a_b, 0.5*a_b, -z_ba*c_b),
            ("Ni", 0.0, 0.0, +z_ni*c_b), ("Ni", 0.0, 0.0, -z_ni*c_b),
            ("F",  0.0, 0.0, +z_f*c_b),  ("F",  0.0, 0.0, -z_f*c_b),
            ("O",  0.5*a_b, +sgn*d_rot, +z_oeq*c_b), ("O", -sgn*d_rot, 0.5*a_b, +z_oeq*c_b),
            ("O",  0.5*a_b, -sgn*d_rot, -z_oeq*c_b), ("O", +sgn*d_rot, 0.5*a_b, -z_oeq*c_b),
        ]:
            sp_24.append(el); coords_24.append([ox + x, oy + y, z])
    pos_24 = (np.array(coords_24, float) @ inv_sc) % 1.0
    r_cc, _, _ = run_pw("ccce24_nm_scf", "scf", sc_cell, sp_24, pos_24, (4, 4, 2), 55.0, upfs, pdir, mpi_cmd, env, mag_mode="nm", use_u=False, keep_tmp=True, timeout_s=900)
    ef_scf = r_cc["e_fermi_ev"]
    tmp_cc = OUT_DIR / "tmp_ccce24_nm_scf"
    sp_lines_cc = [f"  {el:4s} {MASSES[el]:.3f} {upfs[el]}" for el in ["La", "Ba", "Ni", "O", "F"]]

    # Fast projwfc directly on the converged 4x4x2 SCF wavefunctions (saves 10 min NSCF!)
    proj_in = OUT_DIR / "ccce24_proj.in"; proj_out = OUT_DIR / "ccce24_proj.out"
    proj_in.write_text(f"&PROJWFC\n  prefix = 'ccce24_nm_scf'\n  outdir = '{tmp_cc}'\n  degauss = 0.015\n  DeltaE = 0.01\n  Emin = {ef_scf - 4.0:.2f}\n  Emax = {ef_scf + 4.0:.2f}\n  filpdos = '{OUT_DIR}/ccce_pdos'\n/\n")
    run_cmd_hb(mpi_cmd + [str(QE_BIN / "projwfc.x"), "-nk", "2"], proj_in, proj_out, env, "ccce24_proj", timeout_s=600)
    dz2_ef, dx2_ef, tot_d_ef = 0.0, 0.0, 0.0
    for pfile in sorted(OUT_DIR.glob("ccce_pdos.pdos_atm#*(Ni)_wfc#*(d)")):
        arr = np.loadtxt(pfile, comments="#")
        idx_ef = int(np.argmin(np.abs(arr[:, 0] - ef_scf)))
        dz2_ef += float(arr[idx_ef, 2]); dx2_ef += float(arr[idx_ef, 5]); tot_d_ef += float(arr[idx_ef, 1])
    frac_x2 = dx2_ef / (dz2_ef + dx2_ef) if (dz2_ef + dx2_ef) > 0 else 0.0

    # Exact 3-kpt bands: Gamma=(0,0,0) [folded I4/mmm Gamma+M], X_cc=(0.5,0,0), M_cc=(0.5,0.5,0) [I4/mmm X]
    b_in = OUT_DIR / "ccce24_bands.in"; b_out = OUT_DIR / "ccce24_bands.out"
    b_in.write_text("\n".join([
        "&CONTROL", "  calculation = 'bands'", "  prefix = 'ccce24_nm_scf'",
        f"  pseudo_dir = '{pdir}'", f"  outdir = '{tmp_cc}'", "/",
        "&SYSTEM", "  ibrav = 0", "  nat = 24", "  ntyp = 5",
        "  ecutwfc = 55.0", "  ecutrho = 440.0", "  nbnd = 128",
        "  occupations = 'smearing'", "  smearing = 'mp'", "  degauss = 0.015", "  nspin = 1", "/",
        "&ELECTRONS", "  conv_thr = 1.0d-7", "/",
        "ATOMIC_SPECIES", *sp_lines_cc, "CELL_PARAMETERS angstrom",
    ] + [f"  {v[0]:.10f} {v[1]:.10f} {v[2]:.10f}" for v in sc_cell] + ["ATOMIC_POSITIONS crystal"] + [
        f"  {s:4s} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}" for s, p in zip(sp_24, pos_24)
    ] + ["K_POINTS {crystal}", "  3", "  0.0 0.0 0.0 1.0", "  0.5 0.0 0.0 1.0", "  0.5 0.5 0.0 1.0"]) + "\n")
    run_cmd_hb(mpi_cmd + [str(QE_BIN / "pw.x"), "-nk", "2"], b_in, b_out, env, "ccce24_bands3", timeout_s=600)
    btxt = b_out.read_text(errors="ignore")
    kblocks = re.findall(r"k\s*=\s*([-0-9.]+)\s+([-0-9.]+)\s+([-0-9.]+)\s*\([^)]+\)\s*bands \(ev\):\s*\n((?:\s*[-0-9.]+\s*\n?)+)", btxt)
    kpts_e = [{"k": [float(kx), float(ky), float(kz)], "e_near_ef": [round(float(x) - ef_scf, 4) for x in eblk.split() if -1.5 <= float(x) - ef_scf <= 2.5]} for kx, ky, kz, eblk in kblocks]
    shutil.rmtree(tmp_cc, ignore_errors=True)
    out["ccce_electronic"] = {
        "e_fermi_scf_ev": round(ef_scf, 5),
        "pdos_at_ef": {
            "ni_dz2_per_ev_cell": round(dz2_ef, 4),
            "ni_dx2y2_per_ev_cell": round(dx2_ef, 4),
            "ni_d_total_per_ev_cell": round(tot_d_ef, 4),
            "dx2y2_fraction_of_eg_pct": round(frac_x2 * 100.0, 2),
        },
        "bands_3k": kpts_e,
    }
    print(f"  ==> Ccce (4.97 deg) PDOS at E_F: dx2-y2={frac_x2*100:.2f}% (dz2={dz2_ef:.3f}, dx2={dx2_ef:.3f})", flush=True)
    _save()

    # 2. BaNiF4 (Cmc2_1, 12-at AFM): 45 Ry vc-relax -> 55 Ry 3x3x3 SCF with mixing_beta=0.15!
    print("\n=== 2. BaNiF4 (Cmc2_1, 12-at AFM) ===", flush=True)
    try:
        ops_cmc21 = [lambda x,y,z:(x,y,z), lambda x,y,z:(-x,y,z), lambda x,y,z:(-x,-y,z+0.5), lambda x,y,z:(x,-y,z+0.5)]
        wyck_b = [("Ba",(0,0.14581,0.75583)),("Ni",(0,0.41216,0.7195)),("F",(0,0.3020,0.5174)),("F",(0,0.3329,0.9893)),("F",(0,0.5243,0.9061)),("F",(0,-0.0798,0.7147))]
        c_b4, sp_b4, pos_b4 = build_c(4.1591, 14.492, 5.8078, ops_cmc21, wyck_b)
        ni_b = [i for i, s in enumerate(sp_b4) if s == "Ni"]; sp_b4[ni_b[0]] = "Ni1"; sp_b4[ni_b[1]] = "Ni2"
        r_rel, c_r, s_r = run_pw("BaNiF4_vcrel", "vc-relax", c_b4, sp_b4, pos_b4, (2, 2, 2), 45.0, upfs, pdir, mpi_cmd, env, beta=0.18, timeout_s=800)
        r_scf, _, _ = run_pw("BaNiF4_55ry", "scf", c_r, sp_b4, s_r, (3, 3, 3), 55.0, upfs, pdir, mpi_cmd, env, beta=0.15, timeout_s=800)
        out["runs"]["BaNiF4_Cmc21_AFM"] = {"vcrelax_45ry": r_rel, "scf_55ry": r_scf}
        _save()
    except Exception as e:
        out["runs"]["BaNiF4_Cmc21_AFM"] = {"error": str(e)}; _save()

    # 3. La2NiO4 (sqrt2xsqrt2 BCT AFM, 14-at)
    print("\n=== 3. La2NiO4 (14-at AFM) ===", flush=True)
    try:
        a4, c4 = 3.862, 12.683
        c_l2n = np.array([[a4, a4, 0.0], [-a4, a4, 0.0], [0.5*a4, 0.5*a4, 0.5*c4]], float)
        inv_l2n = np.linalg.inv(c_l2n); cart = []
        for k_ni, (ox, oy) in enumerate([(0.0, 0.0), (a4, 0.0)]):
            nt = "Ni1" if k_ni == 0 else "Ni2"
            cart += [(nt,[ox,oy,0]),("La",[ox,oy,0.361*c4]),("La",[ox,oy,-0.361*c4]),("O",[ox,oy,0.176*c4]),("O",[ox,oy,-0.176*c4]),("O",[ox+0.5*a4,oy,0]),("O",[ox,oy+0.5*a4,0])]
        sp_l2n = [s for s,_ in cart]; pos_l2n = np.array([(np.array(p)@inv_l2n)%1.0 for _,p in cart], float)
        r_rel, c_r, s_r = run_pw("La2NiO4_vcrel", "vc-relax", c_l2n, sp_l2n, pos_l2n, (2, 2, 1), 45.0, upfs, pdir, mpi_cmd, env, beta=0.25, timeout_s=750)
        r_scf, _, _ = run_pw("La2NiO4_55ry", "scf", c_r, sp_l2n, s_r, (3, 3, 2), 55.0, upfs, pdir, mpi_cmd, env, beta=0.25, timeout_s=750)
        out["runs"]["La2NiO4_I4mmm_AFM"] = {"vcrelax_45ry": r_rel, "scf_55ry": r_scf}
        _save()
    except Exception as e:
        out["runs"]["La2NiO4_I4mmm_AFM"] = {"error": str(e)}; _save()

    # 4. La2BaNiO5 (Immm 18-at 1D-AFM)
    print("\n=== 4. La2BaNiO5 (Immm 18-at 1D-AFM) ===", flush=True)
    try:
        a5, b5, c5 = 3.822, 5.915, 11.716
        c5m = np.array([[2*a5,0,0],[0,b5,0],[0.5*a5,0.5*b5,0.5*c5]], float); inv5 = np.linalg.inv(c5m); cart5 = []
        for k_ni, ox in enumerate([0.0, a5]):
            nt = "Ni1" if k_ni == 0 else "Ni2"
            cart5 += [(nt,[ox,0,0]),("Ba",[ox+0.5*a5,0.5*b5,0]),("O",[ox+0.5*a5,0,0]),("La",[ox+0.5*a5,0,0.202*c5]),("La",[ox+0.5*a5,0,-0.202*c5]),
                      ("O",[ox,0.241*b5,0.148*c5]),("O",[ox,-0.241*b5,0.148*c5]),("O",[ox,0.241*b5,-0.148*c5]),("O",[ox,-0.241*b5,-0.148*c5])]
        sp5 = [s for s,_ in cart5]; pos5 = np.array([(np.array(p)@inv5)%1.0 for _,p in cart5], float)
        r_rel, c_r, s_r = run_pw("La2BaNiO5_vcrel", "vc-relax", c5m, sp5, pos5, (2, 2, 1), 45.0, upfs, pdir, mpi_cmd, env, beta=0.25, timeout_s=750)
        r_scf, _, _ = run_pw("La2BaNiO5_55ry", "scf", c_r, sp5, s_r, (3, 3, 2), 55.0, upfs, pdir, mpi_cmd, env, beta=0.25, timeout_s=750)
        out["runs"]["La2BaNiO5_Immm_AFM"] = {"vcrelax_45ry": r_rel, "scf_55ry": r_scf}
        _save()
    except Exception as e:
        out["runs"]["La2BaNiO5_Immm_AFM"] = {"error": str(e)}; _save()

    print("\nCLEANUP JOB 4 COMPLETE!", flush=True)

if __name__ == "__main__":
    main()
'''


def main() -> None:
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    vc = json.loads(V4_VC_JSON.read_text())["vcrelax"]
    remote = OUT_LOCAL / "_run_v30_cleanup.py"
    remote.write_text(REMOTE_TEMPLATE.replace("__VC_JSON__", json.dumps(vc), 1))

    sess = f"sc-v30-cln-{int(time.time()) % 10000}"
    print(f"Arming 95-min killswitch for Job 4 ({sess})...", flush=True)
    with ColabSessionGuard(session=sess, gpu="CPU_HIGHMEM", fallback_gpus=(), alloc_timeout_s=90, ttl_minutes=95) as cb:
        print(f"Active '{cb.session}' on {cb.allocated_gpu}", flush=True)
        time.sleep(5)
        rc = 1
        try:
            res = cb.exec_file(remote, timeout_s=5400, stream=True)
            rc = res.returncode
        finally:
            try:
                cb.download("/content/p10_v30_cleanup/v30_cleanup_finish.json", OUT_LOCAL / "v30_cleanup_finish.json")
                print("[OK] Downloaded v30_cleanup_finish.json", flush=True)
            except Exception as e:
                print(f"[WARN] download failed: {e}", flush=True)
        if rc != 0:
            raise RuntimeError(f"Job 4 failed rc={rc}")
    remote.unlink(missing_ok=True)
    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)


if __name__ == "__main__":
    main()
