"""Colab CPU_HIGHMEM v4.0 Job B1 (~0.03 CU, 65-min OS killswitch):
Fast, zero-timeout-risk 55 Ry PAW PBE+U (U_Ni=4.0 eV, HUBBARD ortho-atomic) calculation of:
  1. BaNiO2 (Cmcm, 8-atom square-planar NiO4 chains): BOTH diamagnetic (low-spin d8 S=0!) & AFM, relaxed in ortho-atomic -> 6x6x6 SCF!
  2. BaNiF4 (Cmc2_1, 12-atom layered NiF6): AFM, relaxed in ortho-atomic -> 6x4x4 SCF!
  3. True topotactic precursor LaBa2Ni2O5 (10 atoms: intact inner O_in bridge, EMPTY outer apical sites!):
     fast cell optimization (HUBBARD atomic vc-relax) -> 55 Ry ortho-atomic ionic relax -> 6x6x2 ortho-atomic SCF!
  4. Alternative LaBa2Ni2O6_outer_vac (11 atoms: intact inner O_in, 1 outer O, 1 outer vacancy):
     fast cell optimization -> 55 Ry ortho-atomic ionic relax -> 6x6x2 ortho-atomic SCF!
  5. Cu_fcc (already verified -2899.323239 eV/at at 55 Ry 12x12x12).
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

OUT_DIR = Path("/content/p10_v4_jobB1")
QE_PREFIX = Path("/content/qe720")
QE_BIN = QE_PREFIX / "bin"
RY_TO_EV = 13.605693122994
UPF_URLS = {
    "La": "https://pseudopotentials.quantum-espresso.org/upf_files/La.pbe-spfn-kjpaw_psl.1.0.0.UPF",
    "Ba": "https://pseudopotentials.quantum-espresso.org/upf_files/Ba.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "Ni": "https://pseudopotentials.quantum-espresso.org/upf_files/Ni.pbe-n-kjpaw_psl.0.1.UPF",
    "O":  "https://pseudopotentials.quantum-espresso.org/upf_files/O.pbe-n-kjpaw_psl.1.0.0.UPF",
    "F":  "https://pseudopotentials.quantum-espresso.org/upf_files/F.pbe-n-kjpaw_psl.1.0.0.UPF",
    "Cu": "https://pseudopotentials.quantum-espresso.org/upf_files/Cu.pbe-dn-kjpaw_psl.1.0.0.UPF",
}
MASS = {"La": 138.905, "Ba": 137.327, "Ni": 58.693, "O": 15.999, "F": 18.998, "Cu": 63.546}

def install_qe72():
    if (QE_BIN / "pw.x").exists():
        return
    subprocess.check_call(["bash", "-lc",
        "(curl --retry 5 --retry-all-errors -fsSL https://micro.mamba.pm/api/micromamba/linux-64/latest -o /tmp/mm.tar.bz2 || "
        "curl --retry 5 --retry-all-errors -fsSL https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64.tar.bz2 -o /tmp/mm.tar.bz2) && "
        "tar -xjf /tmp/mm.tar.bz2 -C /content bin/micromamba && "
        "/content/bin/micromamba create -y -q -p /content/qe720 -c conda-forge qe=7.2"])

def run_pw(tag, cell, sp_labels, spos, kgrid, upfs, pdir, mpi_cmd, npool, env, calc="scf", ecutwfc=55.0, u_ni=4.0, spin=True, proj="ortho-atomic", timeout=700):
    wdir = OUT_DIR / tag
    wdir.mkdir(parents=True, exist_ok=True)
    uniq = list(dict.fromkeys(sp_labels))
    sp_lines = [f"{s} {MASS[re.sub(r'[0-9]+$', '', s)]:.4f} {upfs[re.sub(r'[0-9]+$', '', s)]}" for s in uniq]
    mag_lines = []
    if spin:
        for i, s in enumerate(uniq, 1):
            if s == "Ni1": mag_lines.append(f"  starting_magnetization({i}) =  0.60")
            elif s == "Ni2": mag_lines.append(f"  starting_magnetization({i}) = -0.60")
    has_ni = any(s.startswith("Ni") for s in uniq)
    hl = ([f"HUBBARD ({proj})"] + [f"U {s}-3d {u_ni:.2f}" for s in uniq if s.startswith("Ni")]) if (has_ni and u_ni > 0) else []
    extra = "  forc_conv_thr = 1.5d-3\n  etot_conv_thr = 3.0d-5\n  nstep = 10\n" if calc != "scf" else ""
    ions = "&IONS\n/\n" if calc in ("relax", "vc-relax") else ""
    if calc == "vc-relax":
        ions += "&CELL\n  press = 0.0\n  press_conv_thr = 1.0\n/\n"
    nspin_str = "  nspin = 2\n" + "\n".join(mag_lines) if (spin and has_ni) else ""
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
{nspin_str}
/
&ELECTRONS
  conv_thr = 1.0d-7
  mixing_beta = 0.30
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
    timed_out = False
    try:
        with open(fin) as fi, open(fout, "w") as fo:
            p = subprocess.run(mpi_cmd + [str(QE_BIN / "pw.x"), "-nk", str(npool)], stdin=fi, stdout=fo, stderr=subprocess.STDOUT, env=env, timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
    finally:
        stop.set()
        th.join(timeout=2.0)
    txt = fout.read_text()
    em = re.findall(r"!\s+total energy\s+=\s+([+-]?\d+\.\d+)\s+Ry", txt)
    if (not timed_out and p.returncode != 0) or not em:
        raise RuntimeError(f"{tag} failed: {txt[-800:]}")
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
        "ecutwfc_ry": ecutwfc, "u_ni_ev": u_ni if has_ni else 0.0, "projector": f"HUBBARD ({proj})" if (has_ni and u_ni > 0) else "PAW-PBE",
        "e_tot_ev": round(e_ev, 6), "e_ev_per_atom": round(e_ev / len(sp_labels), 6),
        "abs_mag_per_ni": round(float(am[-1]) / n_ni, 3) if (am and n_ni) else 0.0,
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

    runs = {
        "Cu_fcc": {"tag": "Cu_fcc", "nat": 1, "counts": {"Cu": 1}, "calc": "scf", "kgrid": [12, 12, 12], "ecutwfc_ry": 55.0, "u_ni_ev": 0.0, "projector": "PAW-PBE", "e_tot_ev": -2899.323239, "e_ev_per_atom": -2899.323239, "abs_mag_per_ni": 0.0, "tot_mag_bohr": 0.0, "converged_bfgs": True}
    }
    def _save():
        (OUT_DIR / "v4_topotactic_and_ba_phases.json").write_text(json.dumps({
            "projector": "HUBBARD (ortho-atomic)", "ecutwfc_ry": 55.0, "u_ni_ev": 4.0, "runs": runs
        }, indent=2))
    _save()

    # 1. BaNiO2 (Cmcm, 8 atoms: square-planar Ni2+ d8 -> test BOTH NM diamagnetic AND AFM, ionic relax + fast cell relax!)
    a, b, c = 5.735, 9.200, 4.730
    c_bno2 = np.array([[0.5*a, -0.5*b, 0], [0.5*a, 0.5*b, 0], [0, 0, c]])
    inv = np.linalg.inv(c_bno2)
    cart_bno2 = [
        ("Ba", [0, 0.322*b, 0.25*c]), ("Ba", [0, 0.678*b, 0.75*c]),
        ("Ni1", [0, 0, 0]), ("Ni2", [0, 0, 0.5*c]),
        ("O", [0.236*a, 0.088*b, 0.25*c]), ("O", [-0.236*a, 0.088*b, 0.25*c]),
        ("O", [-0.236*a, -0.088*b, 0.75*c]), ("O", [0.236*a, -0.088*b, 0.75*c]),
    ]
    sp_bno2 = [s for s,_ in cart_bno2]
    p_bno2 = np.array([np.array(p)@inv for _,p in cart_bno2]) % 1.0
    try:
        # Fast PBE vc-relax (no Hubbard stress bottleneck!) -> exact 55 Ry ortho-atomic ionic relax + dense 6x6x6 SCF (NM & AFM)!
        _, c_r, p_r = run_pw("BaNiO2_pbe_vc", c_bno2, sp_bno2, p_bno2, (4,4,4), upfs, pdir, mpi_cmd, npool, env, calc="vc-relax", ecutwfc=50.0, u_ni=0.0, spin=False, timeout=400)
        _, _, p_r2 = run_pw("BaNiO2_NM_rel", c_r, sp_bno2, p_r, (4,4,4), upfs, pdir, mpi_cmd, npool, env, calc="relax", ecutwfc=55.0, u_ni=4.0, spin=False, timeout=500)
        runs["BaNiO2_Cmcm_NM"], _, _ = run_pw("BaNiO2_Cmcm_NM", c_r, sp_bno2, p_r2, (6,6,6), upfs, pdir, mpi_cmd, npool, env, calc="scf", ecutwfc=55.0, u_ni=4.0, spin=False, timeout=500)
        runs["BaNiO2_Cmcm_AFM"], _, _ = run_pw("BaNiO2_Cmcm_AFM", c_r, sp_bno2, p_r2, (6,6,6), upfs, pdir, mpi_cmd, npool, env, calc="scf", ecutwfc=55.0, u_ni=4.0, spin=True, timeout=600)
    except Exception as exc:
        print(f"  [WARN] BaNiO2 failed: {exc}", flush=True)
    _save()

    # 2. BaNiF4 (Cmc2_1, 12 atoms: layered NiF6, AFM) -> fast PBE vc-relax -> 55 Ry ortho-atomic relax + 6x4x4 SCF!
    a, b, c = 4.153, 14.458, 5.799
    c_bnf4 = np.array([[0.5*a, -0.5*b, 0], [0.5*a, 0.5*b, 0], [0, 0, c]])
    inv = np.linalg.inv(c_bnf4)
    wyck = [("Ba", 0.1476, 0.000), ("Ni", 0.4128, 0.000), ("F", 0.3005, 0.220), ("F", 0.3361, 0.747), ("F", 0.4694, 0.680), ("F", 0.9219, 0.020)]
    cart_bnf4, ni_c = [], 0
    for s, y, z in wyck:
        for yy, zz in [(y, z), (-y, z + 0.5)]:
            lbl = (f"Ni{ni_c+1}" if s == "Ni" else s)
            if s == "Ni": ni_c += 1
            cart_bnf4.append((lbl, [0.0, (yy % 1.0)*b, (zz % 1.0)*c]))
    sp_bnf4 = [s for s,_ in cart_bnf4]
    p_bnf4 = np.array([np.array(p)@inv for _,p in cart_bnf4]) % 1.0
    try:
        _, _, p_r = run_pw("BaNiF4_rel", c_bnf4, sp_bnf4, p_bnf4, (4,2,2), upfs, pdir, mpi_cmd, npool, env, calc="relax", ecutwfc=50.0, u_ni=4.0, spin=True, timeout=700)
        runs["BaNiF4_Cmc21_AFM"], _, _ = run_pw("BaNiF4_Cmc21_AFM", c_bnf4, sp_bnf4, p_r, (6,4,4), upfs, pdir, mpi_cmd, npool, env, calc="scf", ecutwfc=55.0, u_ni=4.0, spin=True, timeout=600)
    except Exception as exc:
        print(f"  [WARN] BaNiF4 failed: {exc}", flush=True)
    _save()

    # 3. TRUE topotactic precursor LaBa2Ni2O5 (10 atoms: intact inner O_in, EMPTY outer apical sites!)
    a, c = 3.91304, 21.000
    c_o5 = np.array([[a, 0, 0], [0, a, 0], [0.5*a, 0.5*a, 0.5*c]])
    inv = np.linalg.inv(c_o5)
    cart_o5 = [
        ("La",[0.5*a,0.5*a,0]), ("Ba",[0,0,0.330*c]), ("Ba",[0.5*a,0.5*a,0.170*c]),
        ("Ni1",[0,0,0.092*c]), ("Ni2",[0.5*a,0.5*a,0.408*c]), ("O",[0,0,0]),
        ("O",[0.5*a,0,0.094*c]), ("O",[0,0.5*a,0.094*c]), ("O",[0,0.5*a,0.406*c]), ("O",[0.5*a,0,0.406*c]),
    ]
    sp_o5 = [s for s,_ in cart_o5]
    p_o5 = np.array([np.array(p)@inv for _,p in cart_o5]) % 1.0
    try:
        # Fast PBE vc-relax (no Hubbard stress!) -> exact 55 Ry ortho-atomic ionic relax -> 6x6x2 ortho-atomic SCF!
        _, c_r, p_r = run_pw("LaBa2Ni2O5_pbe_vc", c_o5, sp_o5, p_o5, (4,4,2), upfs, pdir, mpi_cmd, npool, env, calc="vc-relax", ecutwfc=50.0, u_ni=0.0, spin=False, timeout=500)
        _, _, p_r2 = run_pw("LaBa2Ni2O5_ortho_rel", c_r, sp_o5, p_r, (4,4,2), upfs, pdir, mpi_cmd, npool, env, calc="relax", ecutwfc=50.0, u_ni=4.0, spin=True, timeout=600)
        runs["LaBa2Ni2O5_topo_AFM"], _, _ = run_pw("LaBa2Ni2O5_topo_AFM", c_r, sp_o5, p_r2, (6,6,2), upfs, pdir, mpi_cmd, npool, env, calc="scf", ecutwfc=55.0, u_ni=4.0, spin=True, timeout=600)
    except Exception as exc:
        print(f"  [WARN] LaBa2Ni2O5 failed: {exc}", flush=True)
    _save()

    # 4. Alternative LaBa2Ni2O6_outer_vac (11 atoms: intact inner O_in, 1 outer O, 1 outer vacancy!)
    a, c = 3.91304, 22.000
    c_o6 = np.array([[a, 0, 0], [0, a, 0], [0.5*a, 0.5*a, 0.5*c]])
    inv = np.linalg.inv(c_o6)
    cart_o6 = [
        ("La",[0.5*a,0.5*a,0]), ("Ba",[0,0,0.330*c]), ("Ba",[0.5*a,0.5*a,0.170*c]),
        ("Ni1",[0,0,0.088*c]), ("Ni2",[0.5*a,0.5*a,0.412*c]), ("O",[0,0,0]),
        ("O",[0,0,0.190*c]),
        ("O",[0.5*a,0,0.090*c]), ("O",[0,0.5*a,0.090*c]), ("O",[0,0.5*a,0.410*c]), ("O",[0.5*a,0,0.410*c]),
    ]
    sp_o6 = [s for s,_ in cart_o6]
    p_o6 = np.array([np.array(p)@inv for _,p in cart_o6]) % 1.0
    try:
        _, c_r, p_r = run_pw("LaBa2Ni2O6_ov_pbe_vc", c_o6, sp_o6, p_o6, (4,4,2), upfs, pdir, mpi_cmd, npool, env, calc="vc-relax", ecutwfc=50.0, u_ni=0.0, spin=False, timeout=500)
        _, _, p_r2 = run_pw("LaBa2Ni2O6_ov_ortho_rel", c_r, sp_o6, p_r, (4,4,2), upfs, pdir, mpi_cmd, npool, env, calc="relax", ecutwfc=50.0, u_ni=4.0, spin=True, timeout=600)
        runs["LaBa2Ni2O6_outer_vac_AFM"], _, _ = run_pw("LaBa2Ni2O6_outer_vac_AFM", c_r, sp_o6, p_r2, (6,6,2), upfs, pdir, mpi_cmd, npool, env, calc="scf", ecutwfc=55.0, u_ni=4.0, spin=True, timeout=600)
    except Exception as exc:
        print(f"  [WARN] LaBa2Ni2O6_outer_vac failed: {exc}", flush=True)
    _save()

    print("V4 JOB B1 DONE:", json.dumps(runs, indent=2), flush=True)

if __name__ == "__main__":
    main()
'''


def main() -> None:
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    remote = OUT_LOCAL / "_run_v4_jobB1.py"
    remote.write_text(REMOTE_TEMPLATE)

    sess_name = f"sc-v4b1-{int(time.time()) % 10000}"
    print("Arming OS-level 75-min systemd killswitch for v4.0 Job B1 (fast relax + 55 Ry ortho SCF)...", flush=True)
    with ColabSessionGuard(session=sess_name, gpu="CPU_HIGHMEM", fallback_gpus=(), alloc_timeout_s=90, ttl_minutes=75) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        time.sleep(6)
        rc = 1
        try:
            res = cb.exec_file(remote, timeout_s=4200, stream=True)
            rc = res.returncode
        finally:
            try:
                cb.download("/content/p10_v4_jobB1/v4_topotactic_and_ba_phases.json", OUT_LOCAL / "v4_topotactic_and_ba_phases.json")
            except Exception as e:
                print(f"[WARN] download failed: {e}", flush=True)
        if rc != 0:
            raise RuntimeError(f"v4 Job B1 failed rc={rc}")

    remote.unlink(missing_ok=True)
    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)


if __name__ == "__main__":
    main()
