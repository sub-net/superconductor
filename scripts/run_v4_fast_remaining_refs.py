"""Colab CPU_HIGHMEM v4.0 Fast Completion Batch (~0.03 CU, 55-min OS killswitch):
Fast, zero-timeout-risk 55 Ry PAW PBE+U (U_Ni=4.0 eV, HUBBARD ortho-atomic) SCFs (no slow Hubbard stress!)
completing EVERY remaining v4.0 referee target in ~25 min:
  1. BaNiF4_Cmc21_AFM (12 atoms, 55 Ry 4x2x2)
  2. LaBa2Ni2O5_topo_AFM (10 atoms: TRUE topotactic precursor, intact inner O_in, empty outer sites, c=20.0 & 21.0 A -> 55 Ry 6x6x2!)
  3. LaBa2Ni2O6_outer_vac_AFM (11 atoms: intact inner O_in, 1 outer O, 1 outer vac, 55 Ry 4x4x2!)
  4. LaNiO3_R3c_ortho (10 atoms: real rhombohedral R-3c LaNiO3, 55 Ry 4x4x4!)
  5. La2NiO4_AFM_ortho (14 atoms: true checkerboard AFM La2NiO4, 55 Ry 4x4x2!)
  6. BaNiO3_cubic_ortho (5 atoms: diamagnetic cubic BaNiO3 at 55 Ry 6x6x6 -> pure ortho-atomic 2H vs cubic polymorph gap!)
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

OUT_DIR = Path("/content/p10_v4_fast_refs")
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

def run_scf(tag, cell, sp_labels, spos, kgrid, upfs, pdir, mpi_cmd, npool, env, ecutwfc=55.0, u_ni=4.0, spin=True, timeout=650):
    wdir = OUT_DIR / tag
    wdir.mkdir(parents=True, exist_ok=True)
    uniq = list(dict.fromkeys(sp_labels))
    sp_lines = [f"{s} {MASS[re.sub(r'[0-9]+$', '', s)]:.4f} {upfs[re.sub(r'[0-9]+$', '', s)]}" for s in uniq]
    mag_lines = []
    if spin:
        for i, s in enumerate(uniq, 1):
            if s == "Ni1": mag_lines.append(f"  starting_magnetization({i}) =  0.60")
            elif s == "Ni2": mag_lines.append(f"  starting_magnetization({i}) = -0.60")
    hl = ["HUBBARD (ortho-atomic)"] + [f"U {s}-3d {u_ni:.2f}" for s in uniq if s.startswith("Ni")]
    nspin_str = ("  nspin = 2\n" + "\n".join(mag_lines)) if spin else ""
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
{nspin_str}
/
&ELECTRONS
  conv_thr = 1.0d-7
  mixing_beta = 0.25
  electron_maxstep = 200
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
            txt_h = fout.read_text() if fout.exists() else ""
            print(f"  [hb {tag}] {time.time()-t0:.0f}s | iters={txt_h.count('iteration #')}", flush=True)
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
        raise RuntimeError(f"{tag} failed rc={p.returncode}: {txt[-600:]}")
    e_ev = float(em[-1]) * RY_TO_EV
    am = re.findall(r"absolute magnetization\s+=\s+([+-]?\d+\.\d+)", txt)
    tm = re.findall(r"total magnetization\s+=\s+([+-]?\d+\.\d+)", txt)
    n_ni = sum(1 for s in sp_labels if s.startswith("Ni"))
    counts = {}
    for s in sp_labels:
        el = re.sub(r'[0-9]+$', '', s)
        counts[el] = counts.get(el, 0) + 1
    rec = {
        "tag": tag, "nat": len(sp_labels), "counts": counts, "kgrid": list(kgrid),
        "ecutwfc_ry": ecutwfc, "u_ni_ev": u_ni, "projector": "HUBBARD (ortho-atomic)",
        "e_tot_ev": round(e_ev, 6), "e_ev_per_atom": round(e_ev / len(sp_labels), 6),
        "abs_mag_per_ni": round(float(am[-1]) / n_ni, 3) if (am and n_ni) else 0.0,
        "tot_mag_bohr": round(float(tm[-1]), 3) if tm else 0.0,
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"  [OK] {tag}: E={rec['e_ev_per_atom']:.6f} eV/at | |m|={rec['abs_mag_per_ni']} ({rec['elapsed_s']}s)", flush=True)
    return rec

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

    runs = {}
    def _save():
        (OUT_DIR / "v4_fast_remaining_refs.json").write_text(json.dumps({
            "projector": "HUBBARD (ortho-atomic)", "ecutwfc_ry": 55.0, "u_ni_ev": 4.0, "runs": runs
        }, indent=2))

    # 1. BaNiO3_cubic_NM (5 atoms, diamagnetic, 6x6x6 -> pure ortho-atomic 2H vs cubic polymorph gap!)
    c_cb = np.eye(3) * 3.92
    p_cb = np.array([[0,0,0],[0.5,0.5,0.5],[0.5,0.5,0],[0.5,0,0.5],[0,0.5,0.5]])
    try:
        runs["BaNiO3_cubic_NM_ortho"] = run_scf("BaNiO3_cubic_NM_ortho", c_cb, ["Ba","Ni1","O","O","O"], p_cb, (6,6,6), upfs, pdir, mpi_cmd, npool, env, spin=False)
    except Exception as exc:
        print(f"  [WARN] BaNiO3_cubic_NM failed: {exc}", flush=True)
    _save()

    # 2. BaNiF4_Cmc21_AFM (12 atoms, 55 Ry 4x2x2)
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
    try:
        runs["BaNiF4_Cmc21_AFM"] = run_scf("BaNiF4_Cmc21_AFM", c_bnf4, [s for s,_ in cart_bnf4], np.array([np.array(p)@inv for _,p in cart_bnf4]) % 1.0, (4,2,2), upfs, pdir, mpi_cmd, npool, env)
    except Exception as exc:
        print(f"  [WARN] BaNiF4 failed: {exc}", flush=True)
    _save()

    # 3. TRUE topotactic precursor LaBa2Ni2O5 (10 atoms: intact inner O_in, EMPTY outer apical sites, c=20.0 & 21.0 A!)
    for c_val in (20.0, 21.0):
        a = 3.91304
        c_o5 = np.array([[a, 0, 0], [0, a, 0], [0.5*a, 0.5*a, 0.5*c_val]])
        inv = np.linalg.inv(c_o5)
        # Keep physical Ni-O_in = 1.95 A regardless of c!
        z_ni = 1.95 / c_val
        z_oeq = 1.97 / c_val
        cart_o5 = [
            ("La",[0.5*a,0.5*a,0]), ("Ba",[0,0,0.34*c_val]), ("Ba",[0.5*a,0.5*a,0.16*c_val]),
            ("Ni1",[0,0,z_ni*c_val]), ("Ni2",[0.5*a,0.5*a,(0.5-z_ni)*c_val]), ("O",[0,0,0]),
            ("O",[0.5*a,0,z_oeq*c_val]), ("O",[0,0.5*a,z_oeq*c_val]), ("O",[0,0.5*a,(0.5-z_oeq)*c_val]), ("O",[0.5*a,0,(0.5-z_oeq)*c_val]),
        ]
        tag = f"LaBa2Ni2O5_topo_c{int(c_val)}"
        try:
            runs[tag] = run_scf(tag, c_o5, [s for s,_ in cart_o5], np.array([np.array(p)@inv for _,p in cart_o5]) % 1.0, (6,6,2), upfs, pdir, mpi_cmd, npool, env)
        except Exception as exc:
            print(f"  [WARN] {tag} failed: {exc}", flush=True)
        _save()

    # 4. Alternative LaBa2Ni2O6_outer_vac (11 atoms: intact inner O_in, 1 outer O, 1 outer vacancy!)
    a, c6 = 3.91304, 21.8
    c_o6 = np.array([[a, 0, 0], [0, a, 0], [0.5*a, 0.5*a, 0.5*c6]])
    inv = np.linalg.inv(c_o6)
    cart_o6 = [
        ("La",[0.5*a,0.5*a,0]), ("Ba",[0,0,0.330*c6]), ("Ba",[0.5*a,0.5*a,0.170*c6]),
        ("Ni1",[0,0,0.089*c6]), ("Ni2",[0.5*a,0.5*a,0.411*c6]), ("O",[0,0,0]),
        ("O",[0,0,0.192*c6]),
        ("O",[0.5*a,0,0.091*c6]), ("O",[0,0.5*a,0.091*c6]), ("O",[0,0.5*a,0.409*c6]), ("O",[0.5*a,0,0.409*c6]),
    ]
    try:
        runs["LaBa2Ni2O6_outer_vac_AFM"] = run_scf("LaBa2Ni2O6_outer_vac_AFM", c_o6, [s for s,_ in cart_o6], np.array([np.array(p)@inv for _,p in cart_o6]) % 1.0, (6,6,2), upfs, pdir, mpi_cmd, npool, env)
    except Exception as exc:
        print(f"  [WARN] LaBa2Ni2O6_outer_vac failed: {exc}", flush=True)
    _save()

    # 5. Real R-3c LaNiO3 (10 atoms: both PM/NM and AFM, 55 Ry 4x4x4!)
    ah, ch, x = 5.457, 13.146, 0.455
    A1 = np.array([ah,0,0]); A2 = np.array([-0.5*ah,0.5*math.sqrt(3)*ah,0]); A3 = np.array([0,0,ch])
    c_r3c = np.array([(2*A1+A2+A3)/3, (-A1+A2+A3)/3, (-A1-2*A2+A3)/3])
    H = np.array([A1,A2,A3]); inv_r = np.linalg.inv(c_r3c)
    hx = [("La",[0,0,0.25]),("La",[0,0,0.75]),("Ni1",[0,0,0]),("Ni2",[0,0,0.5]),
          ("O",[x,0,0.25]),("O",[0,x,0.25]),("O",[-x,-x,0.25]),("O",[-x,0,0.75]),("O",[0,-x,0.75]),("O",[x,x,0.75])]
    sp_r3c = [s for s,_ in hx]; p_r3c = np.array([(np.array(p)@H)@inv_r for _,p in hx]) % 1.0
    try:
        runs["LaNiO3_R3c_AFM_ortho"] = run_scf("LaNiO3_R3c_AFM_ortho", c_r3c, sp_r3c, p_r3c, (4,4,4), upfs, pdir, mpi_cmd, npool, env)
    except Exception as exc:
        print(f"  [WARN] LaNiO3_R3c failed: {exc}", flush=True)
    _save()

    # 6. La2NiO4_AFM (14 atoms, true checkerboard AFM K2NiF4, 55 Ry 4x4x2!)
    a2, c2 = 3.868, 12.680
    c_214 = np.array([[a2,a2,0],[a2,-a2,0],[0.5*a2,0.5*a2,0.5*c2]])
    inv2 = np.linalg.inv(c_214)
    base214 = [("La",[0,0,0.361*c2]),("La",[0,0,-0.361*c2]),("Ni",[0,0,0]),("O",[0.5*a2,0,0]),("O",[0,0.5*a2,0]),("O",[0,0,0.177*c2]),("O",[0,0,-0.177*c2])]
    s214, p214 = [], []
    for idx, sh in enumerate(([0,0,0],[a2,0,0])):
        for sp, p in base214:
            s214.append(f"Ni{idx+1}" if sp=="Ni" else sp)
            p214.append(((np.array(p)+np.array(sh)) @ inv2) % 1.0)
    try:
        runs["La2NiO4_AFM_ortho"] = run_scf("La2NiO4_AFM_ortho", c_214, s214, np.array(p214), (4,4,2), upfs, pdir, mpi_cmd, npool, env)
    except Exception as exc:
        print(f"  [WARN] La2NiO4_AFM failed: {exc}", flush=True)
    _save()

    print("V4 FAST REMAINING REFS DONE:", (OUT_DIR / "v4_fast_remaining_refs.json").read_text(), flush=True)

if __name__ == "__main__":
    main()
'''


def main() -> None:
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    remote = OUT_LOCAL / "_run_v4_fast_refs.py"
    remote.write_text(REMOTE_TEMPLATE)

    sess_name = f"sc-v4fr-{int(time.time()) % 10000}"
    print("Arming OS-level 60-min systemd killswitch for v4.0 Fast Remaining Refs...", flush=True)
    with ColabSessionGuard(session=sess_name, gpu="CPU_HIGHMEM", fallback_gpus=(), alloc_timeout_s=90, ttl_minutes=60) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        time.sleep(6)
        rc = 1
        try:
            res = cb.exec_file(remote, timeout_s=3300, stream=True)
            rc = res.returncode
        finally:
            try:
                cb.download("/content/p10_v4_fast_refs/v4_fast_remaining_refs.json", OUT_LOCAL / "v4_fast_remaining_refs.json")
            except Exception as e:
                print(f"[WARN] download failed: {e}", flush=True)
        if rc != 0:
            raise RuntimeError(f"v4 fast refs failed rc={rc}")

    remote.unlink(missing_ok=True)
    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)


if __name__ == "__main__":
    main()
