"""Colab CPU_HIGHMEM Audit Job 2 (~0.025 CU, 55-min OS killswitch):
Ab-initio PBE+U (50 Ry PAW, U_Ni=4.0 eV, HUBBARD ortho-atomic, A-AFM, 2x2x1 k-mesh on MACE geometry)
M_tet zone-boundary [q = (pi/a, -pi/a, 0) in star of X_BCT] stability audit in the 24-atom
sqrt(2)xsqrt(2)x1 supercell of I4/mmm LaBa2Ni2O5F2 (0 GPa).
(Superseded for a0a0c-, G-AFM, and M_Oin_La_counter by 3x3x1 PBE+U-relaxed checks in
run_v4_m_modes_4x4x2_and_dos.py.)

Tests ALL 5 distinct bilayer nickelate / oxyfluoride zone-boundary soft-mode candidates
beyond the already-tested Amam (a-a-c0) tilt:
  1. M_rot_c_inphase  (a0a0c+ in-phase NiO4 c-axis rotation, 5 deg)
  2. M_rot_c_outphase (a0a0c- out-of-phase NiO4 c-axis rotation, 5 deg)
  3. M_F_lateral_AFD  (checkerboard outer F- lateral displacement, 0.15 A along [100]_sc)
  4. M_breathing_JT   (checkerboard NiO4 breathing / charge disproportionation, +/-0.05 A)
  5. M_Oin_lateral    (checkerboard inner apical O_in lateral shift, 0.12 A along [100]_sc)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary

OUT_LOCAL = Path("results/phase10_referee_out")
MACE_JSON = Path("results/phase10_stage1_mace_out/phase10_stage1_mace_results.json")

REMOTE_TEMPLATE = r'''
from __future__ import annotations
import json, math, os, re, resource, subprocess, threading, time, urllib.request
from pathlib import Path
import numpy as np

OUT_DIR = Path("/content/p10_audit_ph_m")
ST_JSON = """__ST_JSON__"""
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
MASS = {"La": 138.905, "Ba": 137.327, "Ni": 58.693, "O": 15.999, "F": 18.998}

def install_qe72():
    if (QE_BIN / "pw.x").exists():
        return
    subprocess.check_call(["bash", "-lc",
        "(curl --retry 5 --retry-all-errors -fsSL https://micro.mamba.pm/api/micromamba/linux-64/latest -o /tmp/mm.tar.bz2 || "
        "curl --retry 5 --retry-all-errors -fsSL https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64.tar.bz2 -o /tmp/mm.tar.bz2) && "
        "tar -xjf /tmp/mm.tar.bz2 -C /content bin/micromamba && "
        "/content/bin/micromamba create -y -q -p /content/qe720 -c conda-forge qe=7.2"])

def verify_min_dist(cell, cart_pos):
    inv = np.linalg.inv(cell)
    fpos = (cart_pos @ inv) % 1.0
    n = len(cart_pos)
    min_d = 99.0
    for i in range(n):
        for j in range(i + 1, n):
            df = fpos[i] - fpos[j]
            df -= np.round(df)
            d = float(np.linalg.norm(df @ cell))
            if d < min_d:
                min_d = d
    return min_d

def run_scf_24(tag, cell, sp_labels, cart_pos, kgrid, upfs, pdir, mpi_cmd, npool, env, ecutwfc=50.0, u_ni=4.0):
    min_d = verify_min_dist(cell, cart_pos)
    assert min_d > 1.75, f"{tag}: unphysical min_dist={min_d:.3f} A"
    wdir = OUT_DIR / tag
    wdir.mkdir(parents=True, exist_ok=True)
    inv = np.linalg.inv(cell)
    spos = (cart_pos @ inv) % 1.0
    uniq = list(dict.fromkeys(sp_labels))
    sp_lines = [f"{s} {MASS[re.sub(r'[0-9]+$', '', s)]:.4f} {upfs[re.sub(r'[0-9]+$', '', s)]}" for s in uniq]
    mag_lines = []
    for i, s in enumerate(uniq, 1):
        if s == "Ni1":
            mag_lines.append(f"  starting_magnetization({i}) =  0.60")
        elif s == "Ni2":
            mag_lines.append(f"  starting_magnetization({i}) = -0.60")
    hl = ["HUBBARD (ortho-atomic)", f"U Ni1-3d {u_ni:.2f}", f"U Ni2-3d {u_ni:.2f}"]
    inp = f"""&CONTROL
  calculation = 'scf'
  prefix = '{tag}'
  outdir = '{wdir}/tmp'
  pseudo_dir = '{pdir}'
  disk_io = 'none'
/
&SYSTEM
  ibrav = 0
  nat = {len(sp_labels)}
  ntyp = {len(uniq)}
  ecutwfc = {ecutwfc:.1f}
  ecutrho = {ecutwfc * 8.0:.1f}
  occupations = 'smearing'
  smearing = 'mp'
  degauss = 0.015
  nspin = 2
{chr(10).join(mag_lines)}
/
&ELECTRONS
  conv_thr = 1.0d-7
  mixing_beta = 0.35
  electron_maxstep = 180
/
ATOMIC_SPECIES
{chr(10).join(sp_lines)}
CELL_PARAMETERS (angstrom)
{chr(10).join(f'  {r[0]:.10f} {r[1]:.10f} {r[2]:.10f}' for r in cell)}
ATOMIC_POSITIONS (crystal)
{chr(10).join(f'  {s} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}' for s, p in zip(sp_labels, spos))}
K_POINTS (automatic)
  {kgrid[0]} {kgrid[1]} {kgrid[2]} 0 0 0
{chr(10).join(hl)}
"""
    fin, fout = wdir / "pw.in", wdir / "pw.out"
    fin.write_text(inp)
    t0 = time.time()
    stop = threading.Event()
    def hb():
        while not stop.wait(45.0):
            n_it = fout.read_text().count("iteration #") if fout.exists() else 0
            print(f"  [hb {tag}] {time.time()-t0:.0f}s | scf_iter={n_it}", flush=True)
    th = threading.Thread(target=hb, daemon=True)
    th.start()
    try:
        with open(fin) as fi, open(fout, "w") as fo:
            p = subprocess.run(mpi_cmd + [str(QE_BIN / "pw.x"), "-nk", str(npool)], stdin=fi, stdout=fo, stderr=subprocess.STDOUT, env=env, timeout=900)
    finally:
        stop.set()
        th.join(timeout=2.0)
    txt = fout.read_text()
    em = re.findall(r"!\s+total energy\s+=\s+([+-]?\d+\.\d+)\s+Ry", txt)
    if p.returncode != 0 or not em:
        raise RuntimeError(f"{tag} failed rc={p.returncode}: {txt[-400:]}")
    e_ev = float(em[-1]) * RY_TO_EV
    am = re.findall(r"absolute magnetization\s+=\s+([+-]?\d+\.\d+)", txt)
    tm = re.findall(r"total magnetization\s+=\s+([+-]?\d+\.\d+)", txt)
    rec = {
        "tag": tag, "nat": len(sp_labels), "min_dist_a": round(min_d, 4),
        "e_tot_ev": round(e_ev, 6), "e_ev_per_atom": round(e_ev / len(sp_labels), 6),
        "abs_mag_per_ni": round(float(am[-1]) / 4.0, 3) if am else None,
        "tot_mag_bohr": round(float(tm[-1]), 3) if tm else None,
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"  [OK] {tag}: E={rec['e_ev_per_atom']:.6f} eV/at | |m|={rec['abs_mag_per_ni']} tot_m={rec['tot_mag_bohr']} ({rec['elapsed_s']}s)", flush=True)
    return rec

def build_sqrt2_supercell(a, c):
    # sqrt(2) x sqrt(2) x 1 BCT supercell: V1=(a,a,0), V2=(a,-a,0), V3=(0.5a,0.5a,0.5c) -> 24 atoms (2 f.u.)
    # Note: Shift 0 = (0,0,0), Shift 1 = (a,0,0). Exact M_tet = (0.5,0.5,0) flips sign between Shift 0 and Shift 1!
    sc_cell = np.array([[a, a, 0.0], [a, -a, 0.0], [0.5*a, 0.5*a, 0.5*c]], dtype=float)
    z_ba, z_ni, z_f, z_oeq = 0.33044, 0.08538, 0.20519, 0.08898
    # Base 12 atoms of 1 f.u. with role tags
    base = [
        ("La",  "La",     [0.5*a, 0.5*a, 0.0]),
        ("Ba",  "Ba_top", [0.0,   0.0,   z_ba*c]),
        ("Ba",  "Ba_bot", [0.5*a, 0.5*a, (0.5 - z_ba)*c]),
        ("Ni1", "Ni_top", [0.0,   0.0,   z_ni*c]),
        ("Ni2", "Ni_bot", [0.5*a, 0.5*a, (0.5 - z_ni)*c]),
        ("O",   "O_in",   [0.0,   0.0,   0.0]),
        ("F",   "F_top",  [0.0,   0.0,   z_f*c]),
        ("F",   "F_bot",  [0.5*a, 0.5*a, (0.5 - z_f)*c]),
        ("O",   "Oeq_tx", [0.5*a, 0.0,   z_oeq*c]),
        ("O",   "Oeq_ty", [0.0,   0.5*a, z_oeq*c]),
        ("O",   "Oeq_by", [0.0,   0.5*a, (0.5 - z_oeq)*c]),
        ("O",   "Oeq_bx", [0.5*a, 0.0,   (0.5 - z_oeq)*c]),
    ]
    sp_labels, roles, sub_idx, coords = [], [], [], []
    for s_idx, shift in enumerate(([0.0, 0.0, 0.0], [a, 0.0, 0.0])):
        for sp, role, p in base:
            sp_labels.append(sp)
            roles.append(role)
            sub_idx.append(s_idx)  # 0 or 1 -> checkerboard sign = (+1 if s_idx==0 else -1)
            coords.append([p[0] + shift[0], p[1] + shift[1], p[2] + shift[2]])
    return sc_cell, sp_labels, roles, sub_idx, np.array(coords, dtype=float)

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    install_qe72()
    try:
        resource.setrlimit(resource.RLIMIT_STACK, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
    except Exception:
        pass
    avail = os.cpu_count() or 8
    n_cpu = 8 if avail >= 8 else avail
    npool = 4 if n_cpu >= 8 else 2
    env = os.environ.copy()
    env["PATH"] = f"{QE_BIN}:{env.get('PATH', '')}"
    env["LD_LIBRARY_PATH"] = f"{QE_PREFIX / 'lib'}:{env.get('LD_LIBRARY_PATH', '')}"
    env["OMP_NUM_THREADS"] = "1"
    env["OMP_STACKSIZE"] = "256M"
    env["OMPI_ALLOW_RUN_AS_ROOT"] = "1"
    env["OMPI_ALLOW_RUN_AS_ROOT_CONFIRM"] = "1"
    mpirun = str(QE_BIN / "mpirun") if (QE_BIN / "mpirun").exists() else "mpirun"
    mpi_cmd = [mpirun, "--allow-run-as-root", "--oversubscribe", "-np", str(n_cpu)]

    pdir = OUT_DIR / "pseudo"
    pdir.mkdir(parents=True, exist_ok=True)
    upfs = {}
    for el, url in UPF_URLS.items():
        fn = url.split("/")[-1]
        dst = pdir / fn
        if not dst.exists():
            urllib.request.urlretrieve(url, dst)
        upfs[el] = fn

    st0 = json.loads(ST_JSON)
    cell0 = np.asarray(st0["cell"], dtype=float)
    a = 0.5 * (float(np.linalg.norm(cell0[0])) + float(np.linalg.norm(cell0[1])))
    c = 2.0 * abs(float(cell0[2][2]))
    sc_cell, sp_labels, roles, sub_idx, coords0 = build_sqrt2_supercell(a, c)
    print(f"[m-pbeu] 24-atom sqrt(2)xsqrt(2)x1 cell: a={a:.4f}, c={c:.4f}, min_dist={verify_min_dist(sc_cell, coords0):.4f} A", flush=True)

    # Build the 5 distinct M_tet distortions:
    # For rotation by angle phi around c: an O_eq sitting at (+a/2, 0) from Ni0 moves in +y by (a/2)*tan(phi)
    d_rot = 0.5 * a * math.tan(math.radians(5.0))  # 5 deg octahedral c-axis rotation (~0.171 A)
    d_br  = 0.05  # +/- 0.05 A breathing (Ni-O_eq bond split = 0.10 A)
    d_f   = 0.15  # 0.15 A checkerboard outer F- lateral shift
    d_oin = 0.12  # 0.12 A checkerboard inner apical O_in lateral shift

    def make_distorted(mode):
        pos = coords0.copy()
        for i, (role, s) in enumerate(zip(roles, sub_idx)):
            sgn = 1.0 if s == 0 else -1.0
            if mode == "M_rot_c_inphase":
                # a0a0c+: top Ni(0,0) and bottom Ni(0.5a,0.5a) both rotate CCW on s=0 (CW on s=1)
                # Oeq_tx=(+0.5a,0) from Ni_top -> +y; Oeq_ty=(0,+0.5a) -> -x
                # Oeq_bx=(0,-0.5a) from Ni_bot -> +x; Oeq_by=(-0.5a,0) -> -y
                if role == "Oeq_tx": pos[i, 1] += sgn * d_rot
                elif role == "Oeq_ty": pos[i, 0] -= sgn * d_rot
                elif role == "Oeq_bx": pos[i, 0] += sgn * d_rot
                elif role == "Oeq_by": pos[i, 1] -= sgn * d_rot
            elif mode == "M_rot_c_outphase":
                # a0a0c-: bottom sheet rotates opposite (CW on s=0, CCW on s=1)
                if role == "Oeq_tx": pos[i, 1] += sgn * d_rot
                elif role == "Oeq_ty": pos[i, 0] -= sgn * d_rot
                elif role == "Oeq_bx": pos[i, 0] -= sgn * d_rot
                elif role == "Oeq_by": pos[i, 1] += sgn * d_rot
            elif mode == "M_F_lateral_AFD":
                if role in ("F_top", "F_bot"):
                    pos[i, 0] += sgn * d_f
            elif mode == "M_Oin_lateral_AFD":
                if role == "O_in":
                    pos[i, 0] += sgn * d_oin
            elif mode == "M_breathing_JT":
                # Checkerboard expansion/contraction of NiO4 squares
                if role == "Oeq_tx": pos[i, 0] += sgn * d_br
                elif role == "Oeq_ty": pos[i, 1] += sgn * d_br
                elif role == "Oeq_bx": pos[i, 1] -= sgn * d_br
                elif role == "Oeq_by": pos[i, 0] -= sgn * d_br
        return pos

    runs = {}
    def _save():
        ref_e = runs["ref_I4mmm_24"]["e_ev_per_atom"] if "ref_I4mmm_24" in runs else None
        deltas = {}
        if ref_e is not None:
            for k, v in runs.items():
                if k != "ref_I4mmm_24":
                    deltas[k] = round((v["e_ev_per_atom"] - ref_e) * 1000.0, 3)
        (OUT_DIR / "audit_phonons_m_modes_pbeu.json").write_text(json.dumps({
            "method": "QE 7.2 PBE+U (50 Ry PAW, U_Ni=4.0 eV, HUBBARD ortho-atomic, A-AFM, 2x2x1 k-mesh on 5.53 A cell) 24-atom sqrt(2)xsqrt(2)x1 M_tet audit",
            "amplitudes": {"rot_c_deg": 5.0, "rot_c_d_a": round(d_rot, 4), "F_lateral_a": d_f, "Oin_lateral_a": d_oin, "breathing_a": d_br},
            "runs": runs,
            "delta_e_mev_per_atom": deltas,
        }, indent=2))

    runs["ref_I4mmm_24"] = run_scf_24("ref_I4mmm_24", sc_cell, sp_labels, coords0, (2, 2, 1), upfs, pdir, mpi_cmd, npool, env)
    _save()
    for mode in ("M_rot_c_inphase", "M_rot_c_outphase", "M_F_lateral_AFD", "M_Oin_lateral_AFD", "M_breathing_JT"):
        runs[mode] = run_scf_24(mode, sc_cell, sp_labels, make_distorted(mode), (2, 2, 1), upfs, pdir, mpi_cmd, npool, env)
        _save()

    print("M-POINT PBE+U AUDIT DONE:", (OUT_DIR / "audit_phonons_m_modes_pbeu.json").read_text(), flush=True)

if __name__ == "__main__":
    main()
'''


def main() -> None:
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    st0 = json.loads(MACE_JSON.read_text())["relaxed"]["LaBa2Ni2O5F2_outer_F2"]
    remote = OUT_LOCAL / "_run_audit_ph_m.py"
    remote.write_text(REMOTE_TEMPLATE.replace("__ST_JSON__", json.dumps(st0), 1))

    sess_name = f"sc-aud-phm-{int(time.time()) % 10000}"
    print("Arming OS-level 55-min systemd killswitch for M_tet 24-atom PBE+U A-AFM Stability Audit...", flush=True)
    with ColabSessionGuard(session=sess_name, gpu="CPU_HIGHMEM", fallback_gpus=(), alloc_timeout_s=90, ttl_minutes=55) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        time.sleep(6)
        res = cb.exec_file(remote, timeout_s=3100, stream=True)
        cb.download("/content/p10_audit_ph_m/audit_phonons_m_modes_pbeu.json", OUT_LOCAL / "audit_phonons_m_modes_pbeu.json")
        if res.returncode != 0:
            raise RuntimeError(f"M-point PBE+U audit failed (rc={res.returncode})")

    remote.unlink(missing_ok=True)
    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)


if __name__ == "__main__":
    main()
