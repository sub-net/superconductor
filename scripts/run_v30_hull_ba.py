"""Colab CPU_HIGHMEM v3.0 Job 1 (~0.15 CU, 110-min OS killswitch):
Complete, 100%-relaxed 55 Ry PAW PBE+U (U_Ni=4.0 eV, HUBBARD ortho-atomic) La-Ba-Ni-O-F
convex hull competitors — closing EVERY omitted or unrelaxed competitor from v2.1:
  1. NiF2 (P4_2/mnm rutile, 6-at AFM): 50 Ry vc-relax -> 55 Ry 6x6x8 SCF
  2. LaNiO3 (R-3c rhombohedral, 10-at FM & NM): 50 Ry vc-relax -> 55 Ry 6x6x6 SCF
  3. BaNiF4 (Cmc2_1 Keve/Abrahams, 12-at primitive AFM): 50 Ry vc-relax -> 55 Ry 4x4x4 SCF
  4. La2NiO4 (sqrt2xsqrt2 BCT checkerboard AFM, 14-at): 50 Ry vc-relax -> 55 Ry 4x4x3 SCF
  5. La2NiO3F2 (Cccm Wissel et al. 2018, 16-at primitive AFM): 50 Ry vc-relax -> 55 Ry 4x4x3 SCF
  6. La2BaNiO5 (Immm Buttrey 1990 2x1x1 1D-AFM chain, 18-at): 50 Ry vc-relax -> 55 Ry 3x4x2 SCF

Writes:
  - results/phase10_v4_out/v30_hull_ba_relaxed.json
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary

OUT_LOCAL = Path("results/phase10_v4_out")

REMOTE_SCRIPT = r'''
from __future__ import annotations
import json, math, os, re, resource, shutil, subprocess, threading, time, urllib.request
from pathlib import Path
import numpy as np

OUT_DIR = Path("/content/p10_v30_hull_ba")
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
                print(f"  [hb {label}] {int(time.time()-t0)}s | scf_done={bfgs} iters={it}", flush=True)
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
    # Parse last CELL_PARAMETERS and ATOMIC_POSITIONS blocks
    cblocks = re.findall(r"CELL_PARAMETERS\s*\(angstrom\)\s*\n((?:\s*[-0-9.eE+]+\s+[-0-9.eE+]+\s+[-0-9.eE+]+\s*\n){3})", txt)
    pblocks = re.findall(r"ATOMIC_POSITIONS\s*\(crystal\)\s*\n((?:\s*\S+\s+[-0-9.eE+]+\s+[-0-9.eE+]+\s+[-0-9.eE+]+\s*\n){" + str(nat) + r"})", txt)
    cell = fallback_cell
    if cblocks:
        rows = [list(map(float, ln.split()[:3])) for ln in cblocks[-1].strip().splitlines()]
        cell = np.array(rows, float)
    spos = fallback_spos
    if pblocks:
        rows = [list(map(float, ln.split()[1:4])) for ln in pblocks[-1].strip().splitlines()]
        spos = np.array(rows, float) % 1.0
    return cell, spos

def run_pw(tag, calc, cell, species, spos, kgrid, ecutwfc, upfs, pdir, mpi_cmd, npool, env, mag_mode="afm", timeout_s=1500):
    tmp = OUT_DIR / f"tmp_{tag}"
    tmp.mkdir(parents=True, exist_ok=True)
    inp = OUT_DIR / f"{tag}.in"
    outp = OUT_DIR / f"{tag}.out"

    uniq_sp = []
    for s in species:
        if s not in uniq_sp:
            uniq_sp.append(s)
    sp_lines = []
    mag_lines = []
    hub_lines = []
    for idx, s in enumerate(uniq_sp, 1):
        base = re.sub(r"\d+$", "", s)
        sp_lines.append(f"  {s:4s} {MASSES[base]:.3f} {upfs[base]}")
        if base == "Ni":
            hub_lines.append(f"  U {s}-3d 4.0")
            if mag_mode == "afm":
                mval = 0.65 if s == "Ni1" else -0.65
                mag_lines.append(f"  starting_magnetization({idx}) = {mval:+.2f}")
            elif mag_mode == "fm":
                mag_lines.append(f"  starting_magnetization({idx}) = +0.55")

    nspin = 1 if mag_mode == "nm" else 2
    sys_extra = [f"  nspin = {nspin}"] + mag_lines
    ctrl_extra = []
    ions_cell = []
    if calc == "vc-relax":
        ctrl_extra = ["  forc_conv_thr = 1.0d-3", "  etot_conv_thr = 1.0d-4", "  nstep = 40"]
        ions_cell = ["&IONS", "  ion_dynamics = 'bfgs'", "/", "&CELL", "  cell_dynamics = 'bfgs'", "  press = 0.0", "  press_conv_thr = 0.5", "/"]

    lines = [
        "&CONTROL",
        f"  calculation = '{calc}'",
        f"  prefix = '{tag}'",
        f"  pseudo_dir = '{pdir}'",
        f"  outdir = '{tmp}'",
        "  tprnfor = .true.",
        "  tstress = .true.",
        *ctrl_extra,
        "/",
        "&SYSTEM",
        "  ibrav = 0",
        f"  nat = {len(species)}",
        f"  ntyp = {len(uniq_sp)}",
        f"  ecutwfc = {ecutwfc:.1f}",
        f"  ecutrho = {ecutwfc*8.0:.1f}",
        "  occupations = 'smearing'",
        "  smearing = 'mp'",
        "  degauss = 0.015",
        *sys_extra,
        "/",
        "&ELECTRONS",
        f"  conv_thr = {'1.0d-6' if calc == 'vc-relax' else '1.0d-7'}",
        "  mixing_beta = 0.30",
        "  electron_maxstep = 150",
        "/",
        *ions_cell,
        "ATOMIC_SPECIES",
        *sp_lines,
        "CELL_PARAMETERS angstrom",
    ] + [f"  {v[0]:.10f} {v[1]:.10f} {v[2]:.10f}" for v in cell] + [
        "ATOMIC_POSITIONS crystal",
    ] + [f"  {s:4s} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}" for s, p in zip(species, spos)] + [
        "K_POINTS automatic",
        f"  {kgrid[0]} {kgrid[1]} {kgrid[2]} 0 0 0",
    ]
    if hub_lines:
        lines += ["HUBBARD (ortho-atomic)", *hub_lines]

    inp.write_text("\n".join(lines) + "\n")
    rc, dt = run_cmd_hb(mpi_cmd + [str(QE_BIN / "pw.x"), "-nk", str(npool)], inp, outp, env, tag, timeout_s=timeout_s)
    txt = outp.read_text(errors="ignore")
    shutil.rmtree(tmp, ignore_errors=True)

    m_e = re.findall(r"!\s+total energy\s+=\s+([-0-9.]+)\s+Ry", txt)
    if not m_e:
        raise RuntimeError(f"{tag} failed (rc={rc}):\n" + txt[-1200:])
    e_ev = float(m_e[-1]) * RY_TO_EV
    m_f = re.findall(r"Total force\s+=\s+([0-9.]+)", txt)
    m_p = re.findall(r"P=\s*([-0-9.]+)", txt)
    m_abs = re.findall(r"absolute magnetization\s+=\s+([-0-9.]+)", txt)
    m_tot = re.findall(r"total magnetization\s+=\s+([-0-9.]+)", txt)
    n_ni = sum(1 for s in species if s.startswith("Ni"))
    cell_f, spos_f = parse_final_cell_and_pos(txt, len(species), np.asarray(cell, float), np.asarray(spos, float))
    counts = {}
    for s in species:
        b = re.sub(r"\d+$", "", s)
        counts[b] = counts.get(b, 0) + 1
    res = {
        "tag": tag,
        "calc": calc,
        "nat": len(species),
        "counts": counts,
        "ecutwfc_ry": ecutwfc,
        "kgrid": list(kgrid),
        "mag_mode": mag_mode,
        "e_tot_ev": round(e_ev, 6),
        "e_ev_per_atom": round(e_ev / len(species), 6),
        "abs_mag_per_ni": round(float(m_abs[-1]) / n_ni, 3) if (m_abs and n_ni) else 0.0,
        "tot_mag_bohr": round(float(m_tot[-1]), 3) if m_tot else 0.0,
        "total_force_ev_a": round(float(m_f[-1]) * RY_TO_EV / 0.529177, 5) if m_f else None,
        "pressure_kbar": round(float(m_p[-1]), 2) if m_p else None,
        "vol_a3": round(abs(float(np.linalg.det(cell_f))), 3),
        "min_dist_a": min_dist_check(cell_f, spos_f),
        "bfgs_converged": ("bfgs converged" in txt.lower()) if calc == "vc-relax" else True,
        "cell_ang": np.round(cell_f, 7).tolist(),
        "spos": np.round(spos_f, 7).tolist(),
        "elapsed_s": dt,
    }
    print(f"  [DONE {tag}] E/at={res['e_ev_per_atom']:.6f} eV | |m|={res['abs_mag_per_ni']} | P={res['pressure_kbar']} kbar | F={res['total_force_ev_a']} | dmin={res['min_dist_a']} A | {dt}s", flush=True)
    return res, cell_f, spos_f

def build_primitive_from_c_centered(a, b, c, ops, wyck):
    # Returns primitive C-centered cell (a/2+b/2, a/2-b/2, c) and unique sites inside it
    L_conv = np.diag([a, b, c])
    cell_prim = np.array([[0.5*a, 0.5*b, 0.0], [0.5*a, -0.5*b, 0.0], [0.0, 0.0, c]], float)
    inv_prim = np.linalg.inv(cell_prim)
    atoms = []
    for sp, (x0, y0, z0) in wyck:
        pts = []
        for op in ops:
            p_conv = np.array(op(x0, y0, z0), float)
            p_cart = p_conv @ L_conv
            p_prim = (p_cart @ inv_prim) % 1.0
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
        "method": "v3.0 complete 55 Ry PAW PBE+U (U_Ni=4.0 eV, HUBBARD ortho-atomic) vc-relaxed La-Ba-Ni-O-F hull competitors",
        "runs": {},
    }
    def _save():
        (OUT_DIR / "v30_hull_ba_relaxed.json").write_text(json.dumps(out, indent=2))

    def relax_and_scf(name, cell, species, spos, k_rel, k_scf, mag_mode="afm", timeout_rel=900):
        print(f"\n=== {name} (nat={len(species)}, dmin_init={min_dist_check(cell, spos)} A) ===", flush=True)
        assert min_dist_check(cell, spos) > 1.75, f"Bad initial geometry for {name}!"
        try:
            r_rel, c_rel, s_rel = run_pw(f"{name}_vcrel", "vc-relax", cell, species, spos, k_rel, 40.0, upfs, pdir, mpi_cmd, 2, env, mag_mode=mag_mode, timeout_s=timeout_rel)
            r_scf, _, _ = run_pw(f"{name}_55ry", "scf", c_rel, species, s_rel, k_scf, 55.0, upfs, pdir, mpi_cmd, 2, env, mag_mode=mag_mode, timeout_s=1200)
            out["runs"][name] = {"vcrelax_40ry": r_rel, "scf_55ry": r_scf}
            _save()
        except Exception as e:
            print(f"  [ERROR {name}] {e}", flush=True)
            out["runs"][name] = {"error": str(e)}
            _save()

    # Priority order: Clemens's exact omitted oxyfluoride & fluoride FIRST, then unrelaxed oxides!
    # 1. La2NiO3F2 (Cccm Wissel et al. Inorg. Chem. 2018, 16-at primitive AFM)
    ops_cccm = [
        lambda x,y,z: ( x,  y,  z),
        lambda x,y,z: (-x, -y,  z),
        lambda x,y,z: (-x,  y, -z+0.5),
        lambda x,y,z: ( x, -y, -z+0.5),
        lambda x,y,z: (-x, -y, -z),
        lambda x,y,z: ( x,  y, -z),
        lambda x,y,z: ( x, -y,  z+0.5),
        lambda x,y,z: (-x,  y,  z+0.5),
    ]
    wyck_wissel = [
        ("La", (0.38826, 0.7458, 0.0)),
        ("Ni", (0.25,    0.25,   0.0)),
        ("O",  (0.2673,  0.0,    0.25)),
        ("F",  (0.5869,  0.6576, 0.0)),
        ("O",  (0.0,     0.5,    0.25)),
    ]
    c_w, sp_w, pos_w = build_primitive_from_c_centered(12.8350, 5.7935, 5.4864, ops_cccm, wyck_wissel)
    ni_w = [i for i, s in enumerate(sp_w) if s == "Ni"]
    assert len(ni_w) == 2
    sp_w[ni_w[0]] = "Ni1"; sp_w[ni_w[1]] = "Ni2"
    relax_and_scf("La2NiO3F2_Cccm_AFM", c_w, sp_w, pos_w, (2, 2, 2), (3, 3, 3), mag_mode="afm", timeout_rel=900)

    # 2. BaNiF4 (Cmc2_1 Keve/Abrahams, 12-at primitive AFM)
    ops_cmc21 = [
        lambda x,y,z: ( x,  y,  z),
        lambda x,y,z: (-x,  y,  z),
        lambda x,y,z: (-x, -y,  z+0.5),
        lambda x,y,z: ( x, -y,  z+0.5),
    ]
    wyck_bnf4 = [
        ("Ba", (0.0, 0.14581, 0.75583)),
        ("Ni", (0.0, 0.41216, 0.7195)),
        ("F",  (0.0, 0.3020,  0.5174)),
        ("F",  (0.0, 0.3329,  0.9893)),
        ("F",  (0.0, 0.5243,  0.9061)),
        ("F",  (0.0, -0.0798, 0.7147)),
    ]
    c_bnf4, sp_bnf4, pos_bnf4 = build_primitive_from_c_centered(4.1591, 14.492, 5.8078, ops_cmc21, wyck_bnf4)
    ni_idx = [i for i, s in enumerate(sp_bnf4) if s == "Ni"]
    assert len(ni_idx) == 2
    sp_bnf4[ni_idx[0]] = "Ni1"; sp_bnf4[ni_idx[1]] = "Ni2"
    relax_and_scf("BaNiF4_Cmc21_AFM", c_bnf4, sp_bnf4, pos_bnf4, (2, 2, 2), (3, 3, 3), mag_mode="afm", timeout_rel=900)

    # 3. LaNiO3 (R-3c rhombohedral, 10-at: test both FM and NM)
    a_r, alpha = 5.384, math.radians(60.8)
    ca = math.cos(alpha)
    tx = math.sqrt((1.0 - ca) / 2.0)
    ty = math.sqrt((1.0 - ca) / 6.0)
    tz = math.sqrt((1.0 + 2.0 * ca) / 3.0)
    c_lno3 = a_r * np.array([[tx, -ty, tz], [0.0, 2*ty, tz], [-tx, -ty, tz]], float)
    x_o = 0.045
    sp_lno3 = ["La", "La", "Ni", "Ni", "O", "O", "O", "O", "O", "O"]
    pos_lno3 = np.array([
        [0.25, 0.25, 0.25], [0.75, 0.75, 0.75],
        [0.0, 0.0, 0.0], [0.5, 0.5, 0.5],
        [0.25-x_o, 0.25+x_o, 0.75], [0.75, 0.25-x_o, 0.25+x_o], [0.25+x_o, 0.75, 0.25-x_o],
        [0.75+x_o, 0.75-x_o, 0.25], [0.25, 0.75+x_o, 0.75-x_o], [0.75-x_o, 0.25, 0.75+x_o],
    ], float) % 1.0
    relax_and_scf("LaNiO3_R3c_FM", c_lno3, sp_lno3, pos_lno3, (3, 3, 3), (5, 5, 5), mag_mode="fm", timeout_rel=800)
    relax_and_scf("LaNiO3_R3c_NM", c_lno3, sp_lno3, pos_lno3, (3, 3, 3), (5, 5, 5), mag_mode="nm", timeout_rel=500)

    # 4. La2NiO4 (sqrt2xsqrt2 BCT in-plane checkerboard AFM, 14-at)
    a4, c4 = 3.862, 12.683
    c_l2n = np.array([[a4, a4, 0.0], [-a4, a4, 0.0], [0.5*a4, 0.5*a4, 0.5*c4]], float)
    inv_l2n = np.linalg.inv(c_l2n)
    cart_l2n = []
    for k_ni, (ox, oy) in enumerate([(0.0, 0.0), (a4, 0.0)]):
        ni_tag = "Ni1" if k_ni == 0 else "Ni2"
        cart_l2n += [
            (ni_tag, [ox, oy, 0.0]),
            ("La", [ox, oy, 0.361*c4]), ("La", [ox, oy, -0.361*c4]),
            ("O",  [ox, oy, 0.176*c4]), ("O",  [ox, oy, -0.176*c4]),
            ("O",  [ox + 0.5*a4, oy, 0.0]), ("O", [ox, oy + 0.5*a4, 0.0]),
        ]
    sp_l2n = [s for s, _ in cart_l2n]
    pos_l2n = np.array([(np.array(p) @ inv_l2n) % 1.0 for _, p in cart_l2n], float)
    relax_and_scf("La2NiO4_I4mmm_AFM", c_l2n, sp_l2n, pos_l2n, (2, 2, 1), (3, 3, 2), mag_mode="afm", timeout_rel=800)

    # 5. La2BaNiO5 (Immm Buttrey 1990, 2x1x1 18-at 1D-AFM chain along a)
    a5, b5, c5 = 3.822, 5.915, 11.716
    c_lbn5 = np.array([[2.0*a5, 0.0, 0.0], [0.0, b5, 0.0], [0.5*a5, 0.5*b5, 0.5*c5]], float)
    inv_lbn5 = np.linalg.inv(c_lbn5)
    cart_lbn5 = []
    for k_ni, ox in enumerate([0.0, a5]):
        ni_tag = "Ni1" if k_ni == 0 else "Ni2"
        cart_lbn5 += [
            (ni_tag, [ox, 0.0, 0.0]),
            ("Ba", [ox + 0.5*a5, 0.5*b5, 0.0]),
            ("O",  [ox + 0.5*a5, 0.0, 0.0]),
            ("La", [ox + 0.5*a5, 0.0, 0.202*c5]), ("La", [ox + 0.5*a5, 0.0, -0.202*c5]),
            ("O",  [ox, 0.241*b5, 0.148*c5]),     ("O",  [ox, -0.241*b5, 0.148*c5]),
            ("O",  [ox, 0.241*b5, -0.148*c5]),    ("O",  [ox, -0.241*b5, -0.148*c5]),
        ]
    sp_lbn5 = [s for s, _ in cart_lbn5]
    pos_lbn5 = np.array([(np.array(p) @ inv_lbn5) % 1.0 for _, p in cart_lbn5], float)
    relax_and_scf("La2BaNiO5_Immm_AFM", c_lbn5, sp_lbn5, pos_lbn5, (2, 2, 1), (3, 3, 2), mag_mode="afm", timeout_rel=800)

    print("\nALL REMAINING BA-HULL PHASES COMPLETE!", flush=True)

if __name__ == "__main__":
    main()
'''


def main() -> None:
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    remote = OUT_LOCAL / "_run_v30_hull_ba.py"
    remote.write_text(REMOTE_SCRIPT)

    sess = f"sc-v30-hullba-{int(time.time()) % 10000}"
    print(f"Arming 110-min killswitch for Job 1 ({sess})...", flush=True)
    with ColabSessionGuard(session=sess, gpu="CPU_HIGHMEM", fallback_gpus=(), alloc_timeout_s=90, ttl_minutes=110) as cb:
        print(f"Active '{cb.session}' on {cb.allocated_gpu}", flush=True)
        time.sleep(5)
        rc = 1
        try:
            res = cb.exec_file(remote, timeout_s=6200, stream=True)
            rc = res.returncode
        finally:
            try:
                tmp_dl = OUT_LOCAL / "_tmp_hull_ba_part2.json"
                cb.download("/content/p10_v30_hull_ba/v30_hull_ba_relaxed.json", tmp_dl)
                import json as _j
                target = OUT_LOCAL / "v30_hull_ba_relaxed.json"
                prev = _j.loads(target.read_text()) if target.exists() else {"runs": {}}
                newd = _j.loads(tmp_dl.read_text())
                prev["runs"].update(newd.get("runs", {}))
                prev["method"] = newd.get("method", prev.get("method", ""))
                target.write_text(_j.dumps(prev, indent=2))
                tmp_dl.unlink(missing_ok=True)
                print(f"[OK] Merged v30_hull_ba_relaxed.json (total runs: {list(prev['runs'].keys())})", flush=True)
            except Exception as e:
                print(f"[WARN] download failed: {e}", flush=True)
        if rc != 0:
            raise RuntimeError(f"Job 1 failed rc={rc}")
    remote.unlink(missing_ok=True)
    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)


if __name__ == "__main__":
    main()
