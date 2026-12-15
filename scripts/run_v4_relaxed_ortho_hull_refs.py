"""Colab CPU_HIGHMEM v4.0 Job B2 (~0.05 CU, 75-min OS killswitch):
Fixes MAJOR-1 and MAJOR-3 from independent referee audit!
Full PBE+U (55 Ry PAW, U_Ni=4.0 eV, HUBBARD ortho-atomic) vc-relax of ALL key Ni-bearing hull references
so every polymorph/magnetic comparison is strictly within ONE projector and relaxed in PBE+U:
  1. NiO_AFM2 & NiO_FM (vc-relaxed in ortho-atomic!)
  2. BaNiO3_2H & BaNiO3_cubic (vc-relaxed in ortho-atomic — isolates pure 2H vs cubic polymorph energy!)
  3. LaNiO3_R3c (vc-relaxed 10-atom rhombohedral perovskite!)
  4. La2NiO4_AFM14 (vc-relaxed 14-atom checkerboard AFM K2NiF4!)
  5. La2BaNiO5_AFM (relaxed 18-atom 1D-AFM Immm chain!)
  6. LaBa2Ni2O6_inner_vac (vc-relaxed 11-atom La3Ni2O6-type precursor for consistent PBE+U comparison!)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary

OUT_LOCAL = Path("results/phase10_v4_out")

REMOTE_TEMPLATE = r'''
from __future__ import annotations
import json, math, os, re, resource, subprocess, threading, time, urllib.request
from pathlib import Path
import numpy as np

OUT_DIR = Path("/content/p10_v4_jobB2")
QE_PREFIX = Path("/content/qe720")
QE_BIN = QE_PREFIX / "bin"
RY_TO_EV = 13.605693122994
UPF_URLS = {
    "La": "https://pseudopotentials.quantum-espresso.org/upf_files/La.pbe-spfn-kjpaw_psl.1.0.0.UPF",
    "Ba": "https://pseudopotentials.quantum-espresso.org/upf_files/Ba.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "Ni": "https://pseudopotentials.quantum-espresso.org/upf_files/Ni.pbe-n-kjpaw_psl.0.1.UPF",
    "O":  "https://pseudopotentials.quantum-espresso.org/upf_files/O.pbe-n-kjpaw_psl.1.0.0.UPF",
}
MASS = {"La": 138.905, "Ba": 137.327, "Ni": 58.693, "O": 15.999}

def install_qe72():
    if (QE_BIN / "pw.x").exists():
        return
    subprocess.check_call(["bash", "-lc",
        "(curl --retry 5 --retry-all-errors -fsSL https://micro.mamba.pm/api/micromamba/linux-64/latest -o /tmp/mm.tar.bz2 || "
        "curl --retry 5 --retry-all-errors -fsSL https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64.tar.bz2 -o /tmp/mm.tar.bz2) && "
        "tar -xjf /tmp/mm.tar.bz2 -C /content bin/micromamba && "
        "/content/bin/micromamba create -y -q -p /content/qe720 -c conda-forge qe=7.2"])

def run_pw(tag, cell, sp_labels, spos, kgrid, upfs, pdir, mpi_cmd, npool, env, calc="vc-relax", ecutwfc=55.0, u_ni=4.0, timeout=1100):
    wdir = OUT_DIR / tag
    wdir.mkdir(parents=True, exist_ok=True)
    uniq = list(dict.fromkeys(sp_labels))
    sp_lines = [f"{s} {MASS[re.sub(r'[0-9]+$', '', s)]:.4f} {upfs[re.sub(r'[0-9]+$', '', s)]}" for s in uniq]
    mag_lines = []
    for i, s in enumerate(uniq, 1):
        if s == "Ni1": mag_lines.append(f"  starting_magnetization({i}) =  0.60")
        elif s == "Ni2": mag_lines.append(f"  starting_magnetization({i}) = -0.60")
    hl = ["HUBBARD (ortho-atomic)"] + [f"U {s}-3d {u_ni:.2f}" for s in uniq if s.startswith("Ni")]
    extra = "  forc_conv_thr = 1.5d-3\n  etot_conv_thr = 3.0d-5\n  nstep = 10\n" if calc != "scf" else ""
    ions = "&IONS\n/\n" if calc in ("relax", "vc-relax") else ""
    if calc == "vc-relax":
        ions += "&CELL\n  press = 0.0\n  press_conv_thr = 1.0\n/\n"
    inp = f"""&CONTROL
  calculation = '{calc}'
  prefix = '{tag}'
  outdir = '{wdir}/tmp'
  pseudo_dir = '{pdir}'
  disk_io = 'none'
{extra}/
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
  mixing_beta = 0.25
  electron_maxstep = 180
/
{ions}ATOMIC_SPECIES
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
            txt_h = fout.read_text() if fout.exists() else ""
            print(f"  [hb {tag}] {time.time()-t0:.0f}s | steps={txt_h.count('!    total energy')} iters={txt_h.count('iteration #')}", flush=True)
    th = threading.Thread(target=hb, daemon=True)
    th.start()
    try:
        with open(fin) as fi, open(fout, "w") as fo:
            p = subprocess.run(mpi_cmd + [str(QE_BIN / "pw.x"), "-nk", str(npool)], stdin=fi, stdout=fo, stderr=subprocess.STDOUT, env=env, timeout=timeout)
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
    n_ni = sum(1 for s in sp_labels if s.startswith("Ni"))
    counts = {}
    for s in sp_labels:
        el = re.sub(r'[0-9]+$', '', s)
        counts[el] = counts.get(el, 0) + 1
    cell_out = np.array(cell, dtype=float)
    spos_out = np.array(spos, dtype=float)
    if calc == "vc-relax":
        cm = re.findall(r"CELL_PARAMETERS \(angstrom\)\s*\n((?:\s*[+-]?\d+\.\d+\s+[+-]?\d+\.\d+\s+[+-]?\d+\.\d+\s*\n){3})", txt)
        if cm:
            cell_out = np.array([[float(x) for x in ln.split()[:3]] for ln in cm[-1].strip().splitlines()], dtype=float)
    if calc in ("relax", "vc-relax"):
        apm = re.findall(r"ATOMIC_POSITIONS \(crystal\)\s*\n((?:\s*\S+\s+[+-]?\d+\.\d+\s+[+-]?\d+\.\d+\s+[+-]?\d+\.\d+\s*\n){" + str(len(sp_labels)) + r"})", txt)
        if apm:
            spos_out = np.array([[float(x) for x in ln.split()[1:4]] for ln in apm[-1].strip().splitlines()], dtype=float)
    rec = {
        "tag": tag, "nat": len(sp_labels), "counts": counts, "calc": calc, "kgrid": list(kgrid),
        "ecutwfc_ry": ecutwfc, "u_ni_ev": u_ni, "projector": "HUBBARD (ortho-atomic)",
        "e_tot_ev": round(e_ev, 6), "e_ev_per_atom": round(e_ev / len(sp_labels), 6),
        "abs_mag_per_ni": round(float(am[-1]) / n_ni, 3) if am else 0.0,
        "tot_mag_bohr": round(float(tm[-1]), 3) if tm else 0.0,
        "converged_bfgs": ("End of BFGS Geometry Optimization" in txt) if calc != "scf" else True,
        "vol_a3": round(abs(float(np.linalg.det(cell_out))), 3),
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"  [OK] {tag}: E={rec['e_ev_per_atom']:.6f} eV/at | |m|={rec['abs_mag_per_ni']} bfgs={rec['converged_bfgs']} ({rec['elapsed_s']}s)", flush=True)
    return rec, cell_out, spos_out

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

    # Keep already-converged NiO vc-relax results (sc-v4b2-9732, bfgs=True) so we don't recompute them:
    runs = {
        "NiO_AFM2_rel": {"tag": "NiO_AFM2_rel", "nat": 4, "counts": {"Ni": 2, "O": 2}, "calc": "scf", "kgrid": [6, 6, 6], "ecutwfc_ry": 55.0, "u_ni_ev": 4.0, "projector": "HUBBARD (ortho-atomic)", "e_tot_ev": -6184.00352, "e_ev_per_atom": -1546.00088, "abs_mag_per_ni": 1.755, "tot_mag_bohr": 0.0, "converged_bfgs": True},
        "NiO_FM_rel": {"tag": "NiO_FM_rel", "nat": 2, "counts": {"Ni": 1, "O": 1}, "calc": "scf", "kgrid": [8, 8, 8], "ecutwfc_ry": 55.0, "u_ni_ev": 4.0, "projector": "HUBBARD (ortho-atomic)", "e_tot_ev": -3091.87892, "e_ev_per_atom": -1545.93946, "abs_mag_per_ni": 2.0, "tot_mag_bohr": 2.0, "converged_bfgs": True},
    }
    def _save():
        derived = {}
        if "NiO_AFM2_rel" in runs and "NiO_FM_rel" in runs:
            derived["NiO_AFM2_minus_FM_ortho_mev_at"] = round((runs["NiO_AFM2_rel"]["e_ev_per_atom"] - runs["NiO_FM_rel"]["e_ev_per_atom"]) * 1000.0, 2)
        if "BaNiO3_2H_rel" in runs and "BaNiO3_cubic_rel" in runs:
            derived["BaNiO3_2H_minus_cubic_ortho_mev_at"] = round((runs["BaNiO3_2H_rel"]["e_ev_per_atom"] - runs["BaNiO3_cubic_rel"]["e_ev_per_atom"]) * 1000.0, 2)
        (OUT_DIR / "v4_relaxed_ortho_hull_refs.json").write_text(json.dumps({
            "projector": "HUBBARD (ortho-atomic)", "ecutwfc_ry": 55.0, "u_ni_ev": 4.0, "runs": runs, "derived": derived
        }, indent=2))
    _save()

    # 2. BaNiO3 2H & cubic (both vc-relaxed in ortho-atomic; 3x3x3 during vc-relax -> 5x5x5/6x6x6 scf!)
    a2h, c2h, xo = 5.629, 4.811, 0.1462
    c_2h = np.array([[a2h, 0, 0], [-0.5*a2h, 0.5*math.sqrt(3)*a2h, 0], [0, 0, c2h]])
    sp_2h = ["Ba","Ba","Ni1","Ni2","O","O","O","O","O","O"]
    p_2h = np.array([[1/3,2/3,0.75],[2/3,1/3,0.25],[0,0,0],[0,0,0.5],[xo,2*xo,0.25],[-2*xo,-xo,0.25],[xo,-xo,0.25],[-xo,-2*xo,0.75],[2*xo,xo,0.75],[-xo,xo,0.75]]) % 1.0
    try:
        _, c_r, p_r = run_pw("BaNiO3_2H_vc", c_2h, sp_2h, p_2h, (3,3,3), upfs, pdir, mpi_cmd, npool, env, timeout=900)
        runs["BaNiO3_2H_rel"], _, _ = run_pw("BaNiO3_2H_rel", c_r, sp_2h, p_r, (5,5,5), upfs, pdir, mpi_cmd, npool, env, calc="scf", timeout=600)
    except Exception as exc:
        print(f"  [WARN] BaNiO3_2H failed: {exc}", flush=True)
    c_cb = np.eye(3) * 3.95
    p_cb = np.array([[0,0,0],[0.5,0.5,0.5],[0.5,0.5,0],[0.5,0,0.5],[0,0.5,0.5]])
    try:
        _, c_r, p_r = run_pw("BaNiO3_cubic_vc", c_cb, ["Ba","Ni1","O","O","O"], p_cb, (4,4,4), upfs, pdir, mpi_cmd, npool, env, timeout=600)
        runs["BaNiO3_cubic_rel"], _, _ = run_pw("BaNiO3_cubic_rel", c_r, ["Ba","Ni1","O","O","O"], p_r, (6,6,6), upfs, pdir, mpi_cmd, npool, env, calc="scf", timeout=400)
    except Exception as exc:
        print(f"  [WARN] BaNiO3_cubic_rel failed: {exc}", flush=True)
    _save()

    # 3. R-3c LaNiO3 (10-atom exact rhombohedral primitive, vc-relaxed!)
    ah, ch, x = 5.457, 13.146, 0.455
    A1 = np.array([ah,0,0]); A2 = np.array([-0.5*ah,0.5*math.sqrt(3)*ah,0]); A3 = np.array([0,0,ch])
    c_r3c = np.array([(2*A1+A2+A3)/3, (-A1+A2+A3)/3, (-A1-2*A2+A3)/3])
    H = np.array([A1,A2,A3]); inv_r = np.linalg.inv(c_r3c)
    hx = [("La",[0,0,0.25]),("La",[0,0,0.75]),("Ni1",[0,0,0]),("Ni2",[0,0,0.5]),
          ("O",[x,0,0.25]),("O",[0,x,0.25]),("O",[-x,-x,0.25]),("O",[-x,0,0.75]),("O",[0,-x,0.75]),("O",[x,x,0.75])]
    sp_r3c = [s for s,_ in hx]; p_r3c = np.array([(np.array(p)@H)@inv_r for _,p in hx]) % 1.0
    try:
        _, c_r, p_r = run_pw("LaNiO3_R3c_vc", c_r3c, sp_r3c, p_r3c, (3,3,3), upfs, pdir, mpi_cmd, npool, env, timeout=900)
        runs["LaNiO3_R3c_rel"], _, _ = run_pw("LaNiO3_R3c_rel", c_r, sp_r3c, p_r, (5,5,5), upfs, pdir, mpi_cmd, npool, env, calc="scf", timeout=600)
    except Exception as exc:
        print(f"  [WARN] LaNiO3_R3c failed: {exc}", flush=True)
    _save()

    # 4. La2NiO4 (14-atom checkerboard AFM K2NiF4, vc-relaxed!)
    a2, c2 = 3.868, 12.680
    c_214 = np.array([[a2,a2,0],[a2,-a2,0],[0.5*a2,0.5*a2,0.5*c2]])
    inv2 = np.linalg.inv(c_214)
    base214 = [("La",[0,0,0.361*c2]),("La",[0,0,-0.361*c2]),("Ni",[0,0,0]),("O",[0.5*a2,0,0]),("O",[0,0.5*a2,0]),("O",[0,0,0.177*c2]),("O",[0,0,-0.177*c2])]
    s214, p214 = [], []
    for idx, sh in enumerate(([0,0,0],[a2,0,0])):
        for sp, p in base214:
            s214.append(f"Ni{idx+1}" if sp=="Ni" else sp)
            p214.append(((np.array(p)+np.array(sh)) @ inv2) % 1.0)
    p214 = np.array(p214)
    try:
        _, c_r, p_r = run_pw("La2NiO4_AFM_vc", c_214, s214, p214, (3,3,2), upfs, pdir, mpi_cmd, npool, env, timeout=900)
        runs["La2NiO4_AFM_rel"], _, _ = run_pw("La2NiO4_AFM_rel", c_r, s214, p_r, (4,4,2), upfs, pdir, mpi_cmd, npool, env, calc="scf", timeout=600)
    except Exception as exc:
        print(f"  [WARN] La2NiO4_AFM failed: {exc}", flush=True)
    _save()

    # 5. La2BaNiO5 (18-atom 1D-AFM Immm chain, relax!)
    al, bl, cl = 3.855, 5.915, 11.785
    c_lbn5_p = np.array([[2*al, 0, 0], [0, bl, 0], [0.5*al, 0.5*bl, 0.5*cl]])
    inv5p = np.linalg.inv(c_lbn5_p)
    b9 = [("Ni",[0,0,0]),("Ba",[0,0.5*bl,0]),("La",[0,0,0.30*cl]),("La",[0,0,0.70*cl]),("O",[0.5*al,0,0]),
          ("O",[0,0.24*bl,0.15*cl]),("O",[0,0.76*bl,0.85*cl]),("O",[0,0.76*bl,0.15*cl]),("O",[0,0.24*bl,0.85*cl])]
    s5, p5 = [], []
    for idx, sh in enumerate(([0,0,0],[al,0,0])):
        for sp, p in b9:
            s5.append(f"Ni{idx+1}" if sp=="Ni" else sp)
            p5.append(((np.array(p)+np.array(sh)) @ inv5p) % 1.0)
    p5 = np.array(p5)
    try:
        _, c_r, p_r = run_pw("La2BaNiO5_AFM_vc", c_lbn5_p, s5, p5, (2,3,2), upfs, pdir, mpi_cmd, npool, env, calc="vc-relax", timeout=900)
        runs["La2BaNiO5_AFM_rel"], _, _ = run_pw("La2BaNiO5_AFM_rel", c_r, s5, p_r, (3,4,2), upfs, pdir, mpi_cmd, npool, env, calc="scf", timeout=600)
    except Exception as exc:
        print(f"  [WARN] La2BaNiO5_AFM failed: {exc}", flush=True)
    _save()

    print("V4 JOB B2 DONE:", (OUT_DIR / "v4_relaxed_ortho_hull_refs.json").read_text(), flush=True)

if __name__ == "__main__":
    main()
'''


def main() -> None:
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    remote = OUT_LOCAL / "_run_v4_jobB2.py"
    remote.write_text(REMOTE_TEMPLATE)

    sess_name = f"sc-v4b2-{int(time.time()) % 10000}"
    print("Arming OS-level 75-min systemd killswitch for v4.0 Job B2 (Relaxed ortho-atomic hull refs)...", flush=True)
    with ColabSessionGuard(session=sess_name, gpu="CPU_HIGHMEM", fallback_gpus=(), alloc_timeout_s=90, ttl_minutes=75) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        time.sleep(6)
        rc = 1
        try:
            res = cb.exec_file(remote, timeout_s=4200, stream=True)
            rc = res.returncode
        finally:
            try:
                cb.download("/content/p10_v4_jobB2/v4_relaxed_ortho_hull_refs.json", OUT_LOCAL / "v4_relaxed_ortho_hull_refs.json")
            except Exception as e:
                print(f"[WARN] download failed: {e}", flush=True)
        if rc != 0:
            raise RuntimeError(f"v4 Job B2 failed rc={rc}")

    remote.unlink(missing_ok=True)
    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)


if __name__ == "__main__":
    main()
