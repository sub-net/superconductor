"""Colab CPU_HIGHMEM Job A (~0.02 CU, 55-min OS killswitch):
Pure HUBBARD (ortho-atomic) 55 Ry PBE+U (U_Ni=4.0 eV) recalculation of initial Ni-containing
hull references to eliminate Phase-8 atomic vs Phase-10 ortho-atomic projector mixing:
  - NiO_AFM2 (4-atom Type-II [111] AFM rocksalt) + NiO_FM (2-atom)
  - LaNiO3 (5-atom cubic)
  - BaNiO3 (10-atom hexagonal 2H-P63/mmc)
(Additional relaxed/expanded ortho-atomic references — R-3c LaNiO3, cubic BaNiO3, Cmcm BaNiO2,
Cmc21 BaNiF4, AFM La2NiO4, vc-relaxed NiO/2H-BaNiO3, and La3Ni2O7 — live in
run_audit_la3ni2o7_ortho.py, run_v4_relaxed_ortho_hull_refs.py,
run_v4_topotactic_and_ba_phases.py, and run_v4_fast_remaining_refs.py.)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary

OUT_LOCAL = Path("results/phase10_referee_out")

REMOTE_TEMPLATE = r'''
from __future__ import annotations
import json, math, os, re, resource, subprocess, threading, time, urllib.request
from pathlib import Path
import numpy as np

OUT_DIR = Path("/content/p10_audit_ortho_hull")
QE_PREFIX = Path("/content/qe720")
QE_BIN = QE_PREFIX / "bin"
RY_TO_EV = 13.605693122994
UPF_URLS = {
    "La": "https://pseudopotentials.quantum-espresso.org/upf_files/La.pbe-spfn-kjpaw_psl.1.0.0.UPF",
    "Ba": "https://pseudopotentials.quantum-espresso.org/upf_files/Ba.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "Sr": "https://pseudopotentials.quantum-espresso.org/upf_files/Sr.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "Ni": "https://pseudopotentials.quantum-espresso.org/upf_files/Ni.pbe-n-kjpaw_psl.0.1.UPF",
    "O":  "https://pseudopotentials.quantum-espresso.org/upf_files/O.pbe-n-kjpaw_psl.1.0.0.UPF",
}
MASS = {"La": 138.905, "Ba": 137.327, "Sr": 87.62, "Ni": 58.693, "O": 15.999}

def install_qe72():
    if (QE_BIN / "pw.x").exists():
        return
    subprocess.check_call(["bash", "-lc",
        "(curl --retry 5 --retry-all-errors -fsSL https://micro.mamba.pm/api/micromamba/linux-64/latest -o /tmp/mm.tar.bz2 || "
        "curl --retry 5 --retry-all-errors -fsSL https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64.tar.bz2 -o /tmp/mm.tar.bz2) && "
        "tar -xjf /tmp/mm.tar.bz2 -C /content bin/micromamba && "
        "/content/bin/micromamba create -y -q -p /content/qe720 -c conda-forge qe=7.2"])

def run_scf(tag, cell, sp_labels, spos, kgrid, upfs, pdir, mpi_cmd, npool, env, ecutwfc=55.0, u_ni=4.0):
    wdir = OUT_DIR / tag
    wdir.mkdir(parents=True, exist_ok=True)
    uniq = []
    for s in sp_labels:
        if s not in uniq:
            uniq.append(s)
    mag_lines = []
    for i, s in enumerate(uniq, 1):
        if s == "Ni1":
            mag_lines.append(f"  starting_magnetization({i}) = 0.45")
        elif s == "Ni2":
            mag_lines.append(f"  starting_magnetization({i}) = -0.45")
    sp_lines = [f"{s} {MASS[re.sub(r'[0-9]+$', '', s)]:.4f} {upfs[re.sub(r'[0-9]+$', '', s)]}" for s in uniq]
    hl = ["HUBBARD (ortho-atomic)"] + [f"  U {s}-3d {u_ni:.2f}" for s in uniq if s.startswith("Ni")]
    inp = f"""&CONTROL
  calculation = 'scf'
  prefix = '{tag}'
  outdir = '{wdir}/tmp'
  pseudo_dir = '{pdir}'
  tprnfor = .false.
  tstress = .false.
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
  mixing_beta = 0.25
  electron_maxstep = 180
/
ATOMIC_SPECIES
{chr(10).join(sp_lines)}
CELL_PARAMETERS (angstrom)
{chr(10).join(f'  {r[0]:.8f} {r[1]:.8f} {r[2]:.8f}' for r in cell)}
ATOMIC_POSITIONS (crystal)
{chr(10).join(f'  {s} {p[0]:.8f} {p[1]:.8f} {p[2]:.8f}' for s, p in zip(sp_labels, spos))}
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
            p = subprocess.run(mpi_cmd + [str(QE_BIN / "pw.x"), "-nk", str(npool)],
                               stdin=fi, stdout=fo, stderr=subprocess.STDOUT, env=env, timeout=900)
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
    rec = {
        "tag": tag, "nat": len(sp_labels), "counts": counts,
        "ecutwfc_ry": ecutwfc, "u_ni_ev": u_ni, "projector": "HUBBARD (ortho-atomic)",
        "e_tot_ev": round(e_ev, 6), "e_ev_per_atom": round(e_ev / len(sp_labels), 6),
        "abs_mag_per_ni": round(float(am[-1]) / n_ni, 3) if am else None,
        "tot_mag_bohr": round(float(tm[-1]), 3) if tm else None,
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"  [OK] {tag}: E={rec['e_ev_per_atom']:.6f} eV/at | |m|={rec['abs_mag_per_ni']} uB/Ni ({rec['elapsed_s']}s)", flush=True)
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
        (OUT_DIR / "audit_ortho_hull_refs.json").write_text(json.dumps({"projector": "HUBBARD (ortho-atomic)", "ecutwfc_ry": 55.0, "u_ni_ev": 4.0, "runs": runs}, indent=2))

    # 1. Rocksalt NiO: FM (2-atom FCC) & true Type-II [111] AFM (4-atom rhombohedral)
    a_nio = 4.170
    c_nio_fm = np.array([[0.0, 0.5*a_nio, 0.5*a_nio], [0.5*a_nio, 0.0, 0.5*a_nio], [0.5*a_nio, 0.5*a_nio, 0.0]])
    runs["NiO_FM_ortho"] = run_scf("NiO_FM_ortho", c_nio_fm, ["Ni1", "O"], np.array([[0,0,0], [0.5,0.5,0.5]]), (8,8,8), upfs, pdir, mpi_cmd, npool, env)
    _save()
    c_nio_afm = np.array([[a_nio, 0.5*a_nio, 0.5*a_nio], [0.5*a_nio, a_nio, 0.5*a_nio], [0.5*a_nio, 0.5*a_nio, a_nio]])
    p_nio_afm = np.array([[0,0,0], [0.5,0.5,0.5], [0.25,0.25,0.25], [0.75,0.75,0.75]])
    runs["NiO_AFM2_ortho"] = run_scf("NiO_AFM2_ortho", c_nio_afm, ["Ni1", "Ni2", "O", "O"], p_nio_afm, (6,6,6), upfs, pdir, mpi_cmd, npool, env)
    _save()

    # 2. Cubic LaNiO3 (5-atom perovskite, 55 Ry ortho-atomic)
    a_lno = 3.858
    c_lno = np.eye(3) * a_lno
    p_lno = np.array([[0,0,0], [0.5,0.5,0.5], [0.5,0.5,0], [0.5,0,0.5], [0,0.5,0.5]])
    runs["LaNiO3_cubic_ortho"] = run_scf("LaNiO3_cubic_ortho", c_lno, ["La", "Ni1", "O", "O", "O"], p_lno, (6,6,6), upfs, pdir, mpi_cmd, npool, env)
    _save()

    # 3. Real 2H-BaNiO3 (P63/mmc, Z=2, 10 atoms: a=5.629, c=4.811 A)
    a2h, c2h = 5.629, 4.811
    c_2h = np.array([[a2h, 0.0, 0.0], [-0.5*a2h, 0.5*math.sqrt(3)*a2h, 0.0], [0.0, 0.0, c2h]])
    xo = 0.1462
    sp_2h = ["Ba", "Ba", "Ni1", "Ni2", "O", "O", "O", "O", "O", "O"]
    p_2h = np.array([
        [1/3, 2/3, 0.75], [2/3, 1/3, 0.25],
        [0.0, 0.0, 0.0],  [0.0, 0.0, 0.5],
        [xo, 2*xo, 0.25], [-2*xo, -xo, 0.25], [xo, -xo, 0.25],
        [-xo, -2*xo, 0.75], [2*xo, xo, 0.75], [-xo, xo, 0.75],
    ]) % 1.0
    runs["BaNiO3_2H_ortho"] = run_scf("BaNiO3_2H_ortho", c_2h, sp_2h, p_2h, (4,4,4), upfs, pdir, mpi_cmd, npool, env)
    _save()

    derived = {
        "NiO_AFM2_minus_FM_mev_at": round((runs["NiO_AFM2_ortho"]["e_ev_per_atom"] - runs["NiO_FM_ortho"]["e_ev_per_atom"]) * 1000.0, 2),
        "note": "Distance-verified La3Ni2O7 (0 & 20 GPa, AFM/FM) ortho-atomic runs are in audit_la3ni2o7_ortho.json.",
    }
    (OUT_DIR / "audit_ortho_hull_refs.json").write_text(json.dumps({"projector": "HUBBARD (ortho-atomic)", "ecutwfc_ry": 55.0, "u_ni_ev": 4.0, "runs": runs, "derived": derived}, indent=2))
    print("DERIVED ORTHO-ATOMIC:", json.dumps(derived, indent=2), flush=True)

if __name__ == "__main__":
    main()
'''


def main() -> None:
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    remote = OUT_LOCAL / "_run_audit_ortho_hull.py"
    remote.write_text(REMOTE_TEMPLATE)

    sess_name = f"sc-aud-hull-{int(time.time()) % 10000}"
    print("Arming OS-level 55-min systemd killswitch for Pure ortho-atomic Hull & La3Ni2O7 Benchmarks...", flush=True)
    with ColabSessionGuard(session=sess_name, gpu="CPU_HIGHMEM", fallback_gpus=("L4",), alloc_timeout_s=90, ttl_minutes=55) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        time.sleep(6)
        res = cb.exec_file(remote, timeout_s=3100, stream=True)
        cb.download("/content/p10_audit_ortho_hull/audit_ortho_hull_refs.json", OUT_LOCAL / "audit_ortho_hull_refs.json")
        if res.returncode != 0:
            raise RuntimeError(f"Ortho hull job failed (rc={res.returncode})")

    remote.unlink(missing_ok=True)
    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)


if __name__ == "__main__":
    main()
