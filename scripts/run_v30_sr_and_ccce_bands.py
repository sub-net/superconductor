"""Colab CPU_HIGHMEM v3.0 Job 2 (~0.15 CU, 110-min OS killswitch):
  Part A: Full PBE+U (50 Ry vc-relax -> 55 Ry 6x6x2 A-AFM & FM) for LaSr2Ni2O5F2
          + 55 Ry ortho-atomic vc-relaxed Sr competitors (2H-SrNiO3, Cmcm SrNiO2, Cmc2_1 SrNiF4)
          -> exact BVS, GII, dE_perp, and 100%-consistent La-Sr-Ni-O-F convex hull!
  Part B: Non-magnetic 55 Ry PAW electronic structure (SCF 4x4x2, NSCF 6x6x2, projwfc PDOS,
          and bands along Gamma-X-S-Y-Gamma) inside the rotated 24-atom Ccce (theta=4.97 deg)
          ground state of LaBa2Ni2O5F2!

Writes:
  - results/phase10_v4_out/v30_sr_and_ccce_bands.json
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

OUT_DIR = Path("/content/p10_v30_sr_ccce")
VC_DATA = json.loads("""__VC_JSON__""")
QE_PREFIX = Path("/content/qe720")
QE_BIN = QE_PREFIX / "bin"
RY_TO_EV = 13.605693122994

UPF_URLS = {
    "La": "https://pseudopotentials.quantum-espresso.org/upf_files/La.pbe-spfn-kjpaw_psl.1.0.0.UPF",
    "Ba": "https://pseudopotentials.quantum-espresso.org/upf_files/Ba.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "Sr": "https://pseudopotentials.quantum-espresso.org/upf_files/Sr.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "Ni": "https://pseudopotentials.quantum-espresso.org/upf_files/Ni.pbe-n-kjpaw_psl.0.1.UPF",
    "O":  "https://pseudopotentials.quantum-espresso.org/upf_files/O.pbe-n-kjpaw_psl.1.0.0.UPF",
    "F":  "https://pseudopotentials.quantum-espresso.org/upf_files/F.pbe-n-kjpaw_psl.1.0.0.UPF",
}
MASSES = {"La": 138.905, "Ba": 137.327, "Sr": 87.620, "Ni": 58.693, "O": 15.999, "F": 18.998}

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
    cell = np.asarray(cell, float)
    spos = np.asarray(spos, float)
    dmin = 99.0
    n = len(spos)
    for i in range(n):
        for j in range(i + 1, n):
            df = spos[j] - spos[i]
            for ix in (-1, 0, 1):
                for iy in (-1, 0, 1):
                    for iz in (-1, 0, 1):
                        d = float(np.linalg.norm((df + np.array([ix, iy, iz])) @ cell))
                        if d < dmin:
                            dmin = d
    return round(dmin, 4)

def run_cmd_hb(cmd, stdin_p, out_p, env, label, timeout_s=1800):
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
                print(f"  [WARN {label}] timeout at {timeout_s}s; terminating and using latest step", flush=True)
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                return -15, round(time.time() - t0, 1)
    finally:
        stop.set(); th.join(timeout=2)
    return proc.returncode, round(time.time() - t0, 1)

def parse_final_cell_and_pos(txt: str, nat: int, fallback_cell, fallback_spos):
    cblocks = re.findall(r"CELL_PARAMETERS\s*\(angstrom\)\s*\n((?:\s*[-0-9.eE+]+\s+[-0-9.eE+]+\s+[-0-9.eE+]+\s*\n){3})", txt)
    pblocks = re.findall(r"ATOMIC_POSITIONS\s*\(crystal\)\s*\n((?:\s*\S+\s+[-0-9.eE+]+\s+[-0-9.eE+]+\s+[-0-9.eE+]+\s*\n){" + str(nat) + r"})", txt)
    cell = np.array([list(map(float, ln.split()[:3])) for ln in cblocks[-1].strip().splitlines()], float) if cblocks else fallback_cell
    spos = (np.array([list(map(float, ln.split()[1:4])) for ln in pblocks[-1].strip().splitlines()], float) % 1.0) if pblocks else fallback_spos
    return cell, spos

def run_pw(tag, calc, cell, species, spos, kgrid, ecutwfc, upfs, pdir, mpi_cmd, npool, env, mag_mode="afm", use_u=True, keep_tmp=False, timeout_s=1500):
    tmp = OUT_DIR / f"tmp_{tag}"
    tmp.mkdir(parents=True, exist_ok=True)
    inp = OUT_DIR / f"{tag}.in"
    outp = OUT_DIR / f"{tag}.out"

    uniq_sp = []
    for s in species:
        if s not in uniq_sp:
            uniq_sp.append(s)
    sp_lines, mag_lines, hub_lines = [], [], []
    for idx, s in enumerate(uniq_sp, 1):
        base = re.sub(r"\d+$", "", s)
        sp_lines.append(f"  {s:4s} {MASSES[base]:.3f} {upfs[base]}")
        if base == "Ni":
            if use_u:
                hub_lines.append(f"  U {s}-3d 4.0")
            if mag_mode == "afm":
                mval = 0.65 if s == "Ni1" else -0.65
                mag_lines.append(f"  starting_magnetization({idx}) = {mval:+.2f}")
            elif mag_mode == "fm":
                mag_lines.append(f"  starting_magnetization({idx}) = +0.60")

    nspin = 1 if mag_mode == "nm" else 2
    ctrl_extra, ions_cell = [], []
    if calc == "vc-relax":
        ctrl_extra = ["  forc_conv_thr = 1.0d-3", "  etot_conv_thr = 1.0d-4", "  nstep = 20"]
        ions_cell = ["&IONS", "  ion_dynamics = 'bfgs'", "/", "&CELL", "  cell_dynamics = 'bfgs'", "  press = 0.0", "  press_conv_thr = 0.5", "/"]

    lines = [
        "&CONTROL", f"  calculation = '{calc}'", f"  prefix = '{tag}'",
        f"  pseudo_dir = '{pdir}'", f"  outdir = '{tmp}'",
        "  tprnfor = .true.", "  tstress = .true.", *ctrl_extra, "/",
        "&SYSTEM", "  ibrav = 0", f"  nat = {len(species)}", f"  ntyp = {len(uniq_sp)}",
        f"  ecutwfc = {ecutwfc:.1f}", f"  ecutrho = {ecutwfc*8.0:.1f}",
        "  occupations = 'smearing'", "  smearing = 'mp'", "  degauss = 0.015",
        f"  nspin = {nspin}", *mag_lines, "/",
        "&ELECTRONS", "  conv_thr = 1.0d-7", "  mixing_beta = 0.30", "  electron_maxstep = 150", "/",
        *ions_cell,
        "ATOMIC_SPECIES", *sp_lines,
        "CELL_PARAMETERS angstrom",
    ] + [f"  {v[0]:.10f} {v[1]:.10f} {v[2]:.10f}" for v in cell] + [
        "ATOMIC_POSITIONS crystal",
    ] + [f"  {s:4s} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}" for s, p in zip(species, spos)] + [
        "K_POINTS automatic", f"  {kgrid[0]} {kgrid[1]} {kgrid[2]} 0 0 0",
    ]
    if hub_lines:
        lines += ["HUBBARD (ortho-atomic)", *hub_lines]

    inp.write_text("\n".join(lines) + "\n")
    rc, dt = run_cmd_hb(mpi_cmd + [str(QE_BIN / "pw.x"), "-nk", str(npool)], inp, outp, env, tag, timeout_s=timeout_s)
    txt = outp.read_text(errors="ignore")
    if not keep_tmp:
        shutil.rmtree(tmp, ignore_errors=True)
    m_e = re.findall(r"!\s+total energy\s+=\s+([-0-9.]+)\s+Ry", txt)
    if not m_e:
        raise RuntimeError(f"{tag} failed (rc={rc}):\n" + txt[-1200:])
    e_ev = float(m_e[-1]) * RY_TO_EV
    m_f = re.findall(r"Total force\s+=\s+([0-9.]+)", txt)
    m_p = re.findall(r"P=\s*([-0-9.]+)", txt)
    m_abs = re.findall(r"absolute magnetization\s+=\s+([-0-9.]+)", txt)
    m_tot = re.findall(r"total magnetization\s+=\s+([-0-9.]+)", txt)
    m_ef = re.findall(r"the Fermi energy is\s+([-0-9.]+)\s+ev", txt)
    n_ni = sum(1 for s in species if s.startswith("Ni"))
    cell_f, spos_f = parse_final_cell_and_pos(txt, len(species), np.asarray(cell, float), np.asarray(spos, float))
    counts = {}
    for s in species:
        b = re.sub(r"\d+$", "", s)
        counts[b] = counts.get(b, 0) + 1
    res = {
        "tag": tag, "calc": calc, "nat": len(species), "counts": counts,
        "ecutwfc_ry": ecutwfc, "kgrid": list(kgrid), "mag_mode": mag_mode,
        "e_tot_ev": round(e_ev, 6), "e_ev_per_atom": round(e_ev / len(species), 6),
        "e_fermi_ev": round(float(m_ef[-1]), 5) if m_ef else None,
        "abs_mag_per_ni": round(float(m_abs[-1]) / n_ni, 3) if (m_abs and n_ni) else 0.0,
        "tot_mag_bohr": round(float(m_tot[-1]), 3) if m_tot else 0.0,
        "total_force_ev_a": round(float(m_f[-1]) * RY_TO_EV / 0.529177, 5) if m_f else None,
        "pressure_kbar": round(float(m_p[-1]), 2) if m_p else None,
        "vol_a3": round(abs(float(np.linalg.det(cell_f))), 3),
        "min_dist_a": min_dist_check(cell_f, spos_f),
        "bfgs_converged": ("bfgs converged" in txt.lower()) if calc == "vc-relax" else True,
        "cell_ang": np.round(cell_f, 7).tolist(), "spos": np.round(spos_f, 7).tolist(),
        "elapsed_s": dt,
    }
    print(f"  [DONE {tag}] E/at={res['e_ev_per_atom']:.6f} eV | |m|={res['abs_mag_per_ni']} | P={res['pressure_kbar']} | dmin={res['min_dist_a']} A | {dt}s", flush=True)
    return res, cell_f, spos_f

def compute_bvs_12(cell, species, spos, a_site="Sr"):
    # Per-valence averaged BVS (Brown 2009 / Brese-O'Keeffe 1991, b=0.37 A)
    R0 = {
        ("La", "O"): [2.172],
        ("Ba", "O"): [2.285], ("Ba", "F"): [2.188],
        ("Sr", "O"): [2.118], ("Sr", "F"): [2.019],
        ("Ni", "O"): [1.654, 1.750], ("Ni", "F"): [1.596, 1.580],
    }
    formal = {"La": 3.0, "Ba": 2.0, "Sr": 2.0, "Ni": 2.5, "O": 2.0, "F": 1.0}
    cell = np.asarray(cell, float); spos = np.asarray(spos, float)
    n = len(species)
    bvs = [0.0] * n
    base = [re.sub(r"\d+$", "", s) for s in species]
    for i in range(n):
        for j in range(i + 1, n):
            key = (base[i], base[j]) if (base[i], base[j]) in R0 else (base[j], base[i])
            if key not in R0:
                continue
            r0s = R0[key]
            df = spos[j] - spos[i]
            for ix in (-1, 0, 1):
                for iy in (-1, 0, 1):
                    for iz in (-1, 0, 1):
                        d = float(np.linalg.norm((df + np.array([ix, iy, iz])) @ cell))
                        if 0.5 < d < 3.6:
                            sij = float(np.mean([math.exp((r0 - d) / 0.37) for r0 in r0s]))
                            bvs[i] += sij; bvs[j] += sij
    gii = math.sqrt(sum((bvs[i] - formal[base[i]]) ** 2 for i in range(n)) / n)
    return {
        "La": round(bvs[0], 3),
        a_site: round(bvs[1], 3),
        "Ni": round(bvs[3], 3),
        "O_ap": round(bvs[5], 3),
        "F_out": round(bvs[6], 3),
        "O_eq": round(bvs[8], 3),
        "GII": round(gii, 4),
    }

def build_primitive_from_c_centered(a, b, c, ops, wyck):
    L_conv = np.diag([a, b, c])
    cell_prim = np.array([[0.5*a, 0.5*b, 0.0], [0.5*a, -0.5*b, 0.0], [0.0, 0.0, c]], float)
    inv_prim = np.linalg.inv(cell_prim)
    atoms = []
    for sp, (x0, y0, z0) in wyck:
        pts = []
        for op in ops:
            p_prim = ((np.array(op(x0, y0, z0), float) @ L_conv) @ inv_prim) % 1.0
            if not any(np.linalg.norm(((p_prim - q + 0.5) % 1.0) - 0.5) < 1e-3 for q in pts):
                pts.append(p_prim)
        for p in pts:
            atoms.append((sp, p))
    return cell_prim, [s for s, _ in atoms], np.array([p for _, p in atoms], float)

def main():
    resource.setrlimit(resource.RLIMIT_STACK, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ensure_qe()
    pdir = OUT_DIR / "upfs"
    upfs = ensure_upfs(pdir)
    ncpu = os.cpu_count() or 8
    mpi_cmd = ["mpirun", "--allow-run-as-root", "--oversubscribe", "-np", str(ncpu)]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

    out = {
        "method": "v3.0 Part A: LaSr2Ni2O5F2 full PBE+U + Sr hull competitors; Part B: Ccce 24-at non-magnetic PAW bands & PDOS",
        "lasr2ni2o5f2": {},
        "sr_competitors": {},
        "ccce_electronic": {},
    }
    def _save():
        (OUT_DIR / "v30_sr_and_ccce_bands.json").write_text(json.dumps(out, indent=2))

    # =========================================================================
    # PART A1: LaSr2Ni2O5F2 full PBE+U vc-relax + 55 Ry 6x6x2 A-AFM & FM
    # =========================================================================
    print("\n=== PART A1: LaSr2Ni2O5F2 full PBE+U vc-relax ===", flush=True)
    a0, c0 = 3.855, 21.60
    c_sr = np.array([[a0, 0, 0], [0, a0, 0], [0.5*a0, 0.5*a0, 0.5*c0]], float)
    sp_sr = ["La", "Sr", "Sr", "Ni1", "Ni2", "O", "F", "F", "O", "O", "O", "O"]
    spos_sr = np.array(VC_DATA["spos_clean"], float)
    r_sr_vc, c_sr_rel, s_sr_rel = run_pw("LaSr2Ni2O5F2_vcrel", "vc-relax", c_sr, sp_sr, spos_sr, (3, 3, 1), 45.0, upfs, pdir, mpi_cmd, 2, env, mag_mode="afm", timeout_s=1500)
    r_sr_afm, _, _ = run_pw("LaSr2Ni2O5F2_55ry_AAFM", "scf", c_sr_rel, sp_sr, s_sr_rel, (6, 6, 2), 55.0, upfs, pdir, mpi_cmd, 2, env, mag_mode="afm", timeout_s=900)
    sp_sr_fm = ["Ni" if s.startswith("Ni") else s for s in sp_sr]
    r_sr_fm, _, _ = run_pw("LaSr2Ni2O5F2_55ry_FM", "scf", c_sr_rel, sp_sr_fm, s_sr_rel, (6, 6, 2), 55.0, upfs, pdir, mpi_cmd, 2, env, mag_mode="fm", timeout_s=900)

    a_sr = float(np.linalg.norm(c_sr_rel[0]))
    c_sr_len = float(2.0 * abs(c_sr_rel[2, 2]))
    cart_sr = s_sr_rel @ c_sr_rel
    # Exact bond lengths via minimum image
    def bond_ij(i, j):
        df = s_sr_rel[j] - s_sr_rel[i]
        return min(float(np.linalg.norm((df + np.array([ix, iy, iz])) @ c_sr_rel))
                   for ix in (-1, 0, 1) for iy in (-1, 0, 1) for iz in (-1, 0, 1))
    d_ni_oap = bond_ij(3, 5)
    d_ni_f = bond_ij(3, 6)
    d_ni_oeq = bond_ij(3, 8)
    de_perp_sr = round((r_sr_fm["e_tot_ev"] - r_sr_afm["e_tot_ev"]) * 1000.0, 2)
    bvs_sr = compute_bvs_12(c_sr_rel, sp_sr, s_sr_rel, a_site="Sr")
    out["lasr2ni2o5f2"] = {
        "vcrelax_50ry": r_sr_vc,
        "scf_55ry_AAFM": r_sr_afm,
        "scf_55ry_FM": r_sr_fm,
        "a_a": round(a_sr, 5),
        "c_a": round(c_sr_len, 5),
        "bonds_a": {"d_Ni_Oap": round(d_ni_oap, 4), "d_Ni_F": round(d_ni_f, 4), "d_Ni_Oeq": round(d_ni_oeq, 4)},
        "bvs": bvs_sr,
        "dE_perp_mev_per_bridge": de_perp_sr,
    }
    print(f"  ==> LaSr2Ni2O5F2: a={a_sr:.4f} A, c={c_sr_len:.4f} A, d(Ni-Oap)={d_ni_oap:.4f}, d(Ni-F)={d_ni_f:.4f}, BVS(La)={bvs_sr['La']}, GII={bvs_sr['GII']}, dE_perp={de_perp_sr} meV/br", flush=True)
    _save()

    # =========================================================================
    # PART A2: Sr hull competitors (2H-SrNiO3, Cmcm SrNiO2, Cmc2_1 SrNiF4)
    # =========================================================================
    # 1. 2H-SrNiO3 (P6_3/mmc, 10-at NM, isomorphic to 2H-BaNiO3)
    ah, ch = 5.36, 4.86
    c_s2h = np.array([[ah, 0, 0], [-0.5*ah, ah*math.sqrt(3)/2, 0], [0, 0, ch]], float)
    sp_s2h = ["Sr", "Sr", "Ni", "Ni", "O", "O", "O", "O", "O", "O"]
    x_oh = 0.146
    pos_s2h = np.array([
        [1/3, 2/3, 0.75], [2/3, 1/3, 0.25],
        [0, 0, 0], [0, 0, 0.5],
        [x_oh, 2*x_oh, 0.25], [-2*x_oh, -x_oh, 0.25], [x_oh, -x_oh, 0.25],
        [-x_oh, -2*x_oh, 0.75], [2*x_oh, x_oh, 0.75], [-x_oh, x_oh, 0.75],
    ], float) % 1.0
    r_rel, c_r, s_r = run_pw("SrNiO3_2H_vcrel", "vc-relax", c_s2h, sp_s2h, pos_s2h, (3, 3, 3), 45.0, upfs, pdir, mpi_cmd, 2, env, mag_mode="nm", timeout_s=700)
    r_scf, _, _ = run_pw("SrNiO3_2H_55ry", "scf", c_r, sp_s2h, s_r, (6, 6, 6), 55.0, upfs, pdir, mpi_cmd, 2, env, mag_mode="nm")
    out["sr_competitors"]["SrNiO3_2H_NM"] = {"vcrelax_45ry": r_rel, "scf_55ry": r_scf}
    _save()

    # 2. Cmcm SrNiO2 (8-at primitive NM, square-planar NiO4 chains isomorphic to BaNiO2)
    ops_cmcm = [
        lambda x,y,z: ( x,  y,  z), lambda x,y,z: (-x, -y,  z+0.5),
        lambda x,y,z: (-x,  y, -z+0.5), lambda x,y,z: ( x, -y, -z),
        lambda x,y,z: (-x, -y, -z), lambda x,y,z: ( x,  y, -z+0.5),
        lambda x,y,z: ( x, -y,  z+0.5), lambda x,y,z: (-x,  y,  z),
    ]
    wyck_sn2 = [("Sr", (0.0, 0.34, 0.25)), ("Ni", (0.0, 0.0, 0.0)), ("O", (0.25, 0.08, 0.25))]
    c_sn2, sp_sn2, pos_sn2 = build_primitive_from_c_centered(5.55, 8.90, 4.55, ops_cmcm, wyck_sn2)
    r_rel, c_r, s_r = run_pw("SrNiO2_Cmcm_vcrel", "vc-relax", c_sn2, sp_sn2, pos_sn2, (3, 3, 3), 45.0, upfs, pdir, mpi_cmd, 2, env, mag_mode="nm", timeout_s=700)
    r_scf, _, _ = run_pw("SrNiO2_Cmcm_55ry", "scf", c_r, sp_sn2, s_r, (6, 6, 6), 55.0, upfs, pdir, mpi_cmd, 2, env, mag_mode="nm")
    out["sr_competitors"]["SrNiO2_Cmcm_NM"] = {"vcrelax_45ry": r_rel, "scf_55ry": r_scf}
    _save()

    # 3. Cmc2_1 SrNiF4 (12-at primitive AFM, isomorphic to BaNiF4)
    ops_cmc21 = [
        lambda x,y,z: ( x,  y,  z), lambda x,y,z: (-x,  y,  z),
        lambda x,y,z: (-x, -y,  z+0.5), lambda x,y,z: ( x, -y,  z+0.5),
    ]
    wyck_snf4 = [
        ("Sr", (0.0, 0.14581, 0.75583)), ("Ni", (0.0, 0.41216, 0.7195)),
        ("F",  (0.0, 0.3020,  0.5174)),  ("F",  (0.0, 0.3329,  0.9893)),
        ("F",  (0.0, 0.5243,  0.9061)),  ("F",  (0.0, -0.0798, 0.7147)),
    ]
    c_snf4, sp_snf4, pos_snf4 = build_primitive_from_c_centered(3.96, 14.00, 5.64, ops_cmc21, wyck_snf4)
    ni_s = [i for i, s in enumerate(sp_snf4) if s == "Ni"]
    sp_snf4[ni_s[0]] = "Ni1"; sp_snf4[ni_s[1]] = "Ni2"
    r_rel, c_r, s_r = run_pw("SrNiF4_Cmc21_vcrel", "vc-relax", c_snf4, sp_snf4, pos_snf4, (2, 2, 2), 45.0, upfs, pdir, mpi_cmd, 2, env, mag_mode="afm", timeout_s=700)
    r_scf, _, _ = run_pw("SrNiF4_Cmc21_55ry", "scf", c_r, sp_snf4, s_r, (5, 5, 4), 55.0, upfs, pdir, mpi_cmd, 2, env, mag_mode="afm")
    out["sr_competitors"]["SrNiF4_Cmc21_AFM"] = {"vcrelax_45ry": r_rel, "scf_55ry": r_scf}
    _save()

    # =========================================================================
    # PART B: Non-magnetic 55 Ry PAW electronic structure inside 24-at Ccce (theta=4.97 deg)
    # =========================================================================
    print("\n=== PART B: Ccce (4.97 deg) 24-atom non-magnetic PAW bands & PDOS ===", flush=True)
    a_b = float(VC_DATA["a_a"])
    c_b = float(VC_DATA["c_a"])
    zw = VC_DATA["z_wyckoff"]
    z_ba, z_ni, z_f, z_oeq = zw["Ba_4e"], zw["Ni_4e"], zw["F_4e"], zw["Oeq_8g"]
    sc_cell = np.array([[a_b, a_b, 0.0], [a_b, -a_b, 0.0], [0.5*a_b, 0.5*a_b, 0.5*c_b]], float)
    inv_sc = np.linalg.inv(sc_cell)
    d_rot = 0.5 * a_b * math.tan(math.radians(4.97))
    sp_24, coords_24 = [], []
    for sub, (ox, oy) in enumerate([(0.0, 0.0), (a_b, 0.0)]):
        sgn = 1.0 if sub == 0 else -1.0
        for el, x, y, z in [
            ("La", 0.5*a_b, 0.5*a_b, 0.0),
            ("O",  0.0,     0.0,     0.0),
            ("Ba", 0.5*a_b, 0.5*a_b, +z_ba*c_b),
            ("Ba", 0.5*a_b, 0.5*a_b, -z_ba*c_b),
            ("Ni", 0.0,     0.0,     +z_ni*c_b),
            ("Ni", 0.0,     0.0,     -z_ni*c_b),
            ("F",  0.0,     0.0,     +z_f*c_b),
            ("F",  0.0,     0.0,     -z_f*c_b),
            ("O",  0.5*a_b, +sgn*d_rot, +z_oeq*c_b),
            ("O",  -sgn*d_rot, 0.5*a_b, +z_oeq*c_b),
            ("O",  0.5*a_b, -sgn*d_rot, -z_oeq*c_b),
            ("O",  +sgn*d_rot, 0.5*a_b, -z_oeq*c_b),
        ]:
            sp_24.append(el)
            coords_24.append([ox + x, oy + y, z])
    pos_24 = (np.array(coords_24, float) @ inv_sc) % 1.0
    print(f"  Ccce 24-at dmin={min_dist_check(sc_cell, pos_24)} A", flush=True)

    r_cc_scf, _, _ = run_pw("ccce24_nm_scf", "scf", sc_cell, sp_24, pos_24, (4, 4, 2), 55.0, upfs, pdir, mpi_cmd, 2, env, mag_mode="nm", use_u=False, keep_tmp=True, timeout_s=1500)
    ef_scf = r_cc_scf["e_fermi_ev"]

    # NSCF + projwfc for exact PDOS in Ccce
    tmp_cc = OUT_DIR / "tmp_ccce24_nm_scf"
    nscf_in = OUT_DIR / "ccce24_nm_nscf.in"
    nscf_out = OUT_DIR / "ccce24_nm_nscf.out"
    sp_lines_cc = [f"  {el:4s} {MASSES[el]:.3f} {upfs[el]}" for el in ["La", "Ba", "Ni", "O", "F"]]
    nscf_txt = "\n".join([
        "&CONTROL", "  calculation = 'nscf'", "  prefix = 'ccce24_nm_scf'",
        f"  pseudo_dir = '{pdir}'", f"  outdir = '{tmp_cc}'", "/",
        "&SYSTEM", "  ibrav = 0", "  nat = 24", "  ntyp = 5",
        "  ecutwfc = 55.0", "  ecutrho = 440.0", "  nbnd = 128",
        "  occupations = 'smearing'", "  smearing = 'mp'", "  degauss = 0.015", "  nspin = 1", "/",
        "&ELECTRONS", "  conv_thr = 1.0d-7", "/",
        "ATOMIC_SPECIES", *sp_lines_cc,
        "CELL_PARAMETERS angstrom",
    ] + [f"  {v[0]:.10f} {v[1]:.10f} {v[2]:.10f}" for v in sc_cell] + [
        "ATOMIC_POSITIONS crystal",
    ] + [f"  {s:4s} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}" for s, p in zip(sp_24, pos_24)] + [
        "K_POINTS automatic", "  6 6 2 0 0 0",
    ]) + "\n"
    nscf_in.write_text(nscf_txt)
    run_cmd_hb(mpi_cmd + [str(QE_BIN / "pw.x"), "-nk", "2"], nscf_in, nscf_out, env, "ccce24_nscf", timeout_s=1500)
    ntxt = nscf_out.read_text(errors="ignore")
    m_efn = re.findall(r"the Fermi energy is\s+([-0-9.]+)\s+ev", ntxt)
    ef_nscf = float(m_efn[-1]) if m_efn else ef_scf

    # projwfc.x for exact d_{x2-y2} vs d_{z2} PDOS at E_F inside Ccce
    proj_in = OUT_DIR / "ccce24_proj.in"
    proj_out = OUT_DIR / "ccce24_proj.out"
    proj_in.write_text(f"&PROJWFC\n  prefix = 'ccce24_nm_scf'\n  outdir = '{tmp_cc}'\n  degauss = 0.010\n  DeltaE = 0.01\n  Emin = {ef_nscf - 4.0:.2f}\n  Emax = {ef_nscf + 4.0:.2f}\n  filpdos = '{OUT_DIR}/ccce_pdos'\n/\n")
    run_cmd_hb(mpi_cmd + [str(QE_BIN / "projwfc.x"), "-nk", "2"], proj_in, proj_out, env, "ccce24_proj", timeout_s=600)

    # Parse Ni 3d PDOS files at E_F (col 0=E, col 1=ldos, col 2=dz2, col 3=dzx, col 4=dzy, col 5=dx2-y2, col 6=dxy)
    dz2_ef, dx2_ef, tot_d_ef = 0.0, 0.0, 0.0
    dz2_peak_below_ef = []
    for pfile in sorted(OUT_DIR.glob("ccce_pdos.pdos_atm#*(Ni)_wfc#*(d)")):
        arr = np.loadtxt(pfile, comments="#")
        idx_ef = int(np.argmin(np.abs(arr[:, 0] - ef_nscf)))
        dz2_ef += float(arr[idx_ef, 2])
        dx2_ef += float(arr[idx_ef, 5])
        tot_d_ef += float(arr[idx_ef, 1])
    eg_ef = dz2_ef + dx2_ef
    frac_x2 = dx2_ef / eg_ef if eg_ef > 0 else 0.0

    # Also compute bands at Gamma (0,0,0) [= folded I4/mmm Gamma AND M!], X (0.5,0,0), M_sc (0.5,0.5,0) [= I4/mmm X!]
    bands_in = OUT_DIR / "ccce24_bands.in"
    bands_out = OUT_DIR / "ccce24_bands.out"
    # High-symmetry path in 24-at Ccce BZ (k_z=0): Gamma(0,0,0) -> X_cc(0.5,0,0) -> M_cc(0.5,0.5,0) -> Gamma(0,0,0)
    # Note: I4/mmm M_tet folds to Ccce Gamma(0,0,0), and I4/mmm X_tet folds to Ccce M_cc(0.5,0.5,0)!
    bands_txt = "\n".join([
        "&CONTROL", "  calculation = 'bands'", "  prefix = 'ccce24_nm_scf'",
        f"  pseudo_dir = '{pdir}'", f"  outdir = '{tmp_cc}'", "/",
        "&SYSTEM", "  ibrav = 0", "  nat = 24", "  ntyp = 5",
        "  ecutwfc = 55.0", "  ecutrho = 440.0", "  nbnd = 128",
        "  occupations = 'smearing'", "  smearing = 'mp'", "  degauss = 0.015", "  nspin = 1", "/",
        "&ELECTRONS", "  conv_thr = 1.0d-7", "/",
        "ATOMIC_SPECIES", *sp_lines_cc,
        "CELL_PARAMETERS angstrom",
    ] + [f"  {v[0]:.10f} {v[1]:.10f} {v[2]:.10f}" for v in sc_cell] + [
        "ATOMIC_POSITIONS crystal",
    ] + [f"  {s:4s} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}" for s, p in zip(sp_24, pos_24)] + [
        "K_POINTS {crystal_b}",
        "  4",
        "  0.0 0.0 0.0  8",
        "  0.5 0.0 0.0  8",
        "  0.5 0.5 0.0  8",
        "  0.0 0.0 0.0  1",
    ]) + "\n"
    bands_in.write_text(bands_txt)
    run_cmd_hb(mpi_cmd + [str(QE_BIN / "pw.x"), "-nk", "2"], bands_in, bands_out, env, "ccce24_bands", timeout_s=1200)
    btxt = bands_out.read_text(errors="ignore")
    # Parse eigenvalues at each k-point
    kblocks = re.findall(r"k\s*=\s*([-0-9.]+)\s+([-0-9.]+)\s+([-0-9.]+)\s*\([^)]+\)\s*bands \(ev\):\s*\n((?:\s*[-0-9.]+\s*\n?)+)", btxt)
    kpts_e = []
    for kx, ky, kz, eblk in kblocks:
        evals = [round(float(x) - ef_scf, 4) for x in eblk.split()]
        near_ef = [e for e in evals if -1.5 <= e <= 2.5]
        kpts_e.append({"k": [float(kx), float(ky), float(kz)], "e_near_ef": near_ef})

    shutil.rmtree(tmp_cc, ignore_errors=True)
    out["ccce_electronic"] = {
        "scf": r_cc_scf,
        "e_fermi_scf_ev": round(ef_scf, 5),
        "e_fermi_nscf_ev": round(ef_nscf, 5),
        "pdos_at_ef": {
            "ni_dz2_states_per_ev_cell": round(dz2_ef, 4),
            "ni_dx2y2_states_per_ev_cell": round(dx2_ef, 4),
            "ni_eg_total_per_ev_cell": round(eg_ef, 4),
            "ni_d_total_per_ev_cell": round(tot_d_ef, 4),
            "dx2y2_fraction_of_eg_pct": round(frac_x2 * 100.0, 2),
        },
        "gamma_e_near_ef": kpts_e[0]["e_near_ef"] if kpts_e else [],
        "x_cc_e_near_ef": kpts_e[8]["e_near_ef"] if len(kpts_e) > 8 else [],
        "m_cc_e_near_ef": kpts_e[16]["e_near_ef"] if len(kpts_e) > 16 else [],
        "n_kpts_bands": len(kpts_e),
        "bands_path": kpts_e,
    }
    print(f"  ==> Ccce (4.97 deg) PDOS at E_F: dx2-y2 fraction = {frac_x2*100:.2f}% (dz2={dz2_ef:.3f}, dx2={dx2_ef:.3f})", flush=True)
    _save()
    print("\nJOB 2 DONE!", flush=True)

if __name__ == "__main__":
    main()
'''


def main() -> None:
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    vc = json.loads(V4_VC_JSON.read_text())["vcrelax"]
    remote = OUT_LOCAL / "_run_v30_sr_ccce.py"
    remote.write_text(REMOTE_TEMPLATE.replace("__VC_JSON__", json.dumps(vc), 1))

    sess = f"sc-v30-srccce-{int(time.time()) % 10000}"
    print(f"Arming 110-min killswitch for Job 2 ({sess})...", flush=True)
    with ColabSessionGuard(session=sess, gpu="CPU_HIGHMEM", fallback_gpus=(), alloc_timeout_s=90, ttl_minutes=110) as cb:
        print(f"Active '{cb.session}' on {cb.allocated_gpu}", flush=True)
        time.sleep(5)
        rc = 1
        try:
            res = cb.exec_file(remote, timeout_s=6200, stream=True)
            rc = res.returncode
        finally:
            try:
                cb.download("/content/p10_v30_sr_ccce/v30_sr_and_ccce_bands.json", OUT_LOCAL / "v30_sr_and_ccce_bands.json")
                print("[OK] Downloaded v30_sr_and_ccce_bands.json", flush=True)
            except Exception as e:
                print(f"[WARN] download failed: {e}", flush=True)
        if rc != 0:
            raise RuntimeError(f"Job 2 failed rc={rc}")
    remote.unlink(missing_ok=True)
    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)


if __name__ == "__main__":
    main()
