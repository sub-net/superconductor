"""Referee-proofing Colab Job 1 (CPU_HIGHMEM, ~0.05 CU, 70-min OS killswitch):
1. Plane-wave cutoff convergence (55 Ry vs 75 Ry, ecutrho=8*ecutwfc, 6x6x2 k-mesh, U_Ni=4.0 eV, ortho-atomic):
   LaBa2Ni2O5F2 (A-AFM, FM) and inner_F_swap (A-AFM) -> checks dE_perp and anion swap dE.
2. Hubbard-U sensitivity (U_Ni = 3.0, 4.0, 5.0 eV at 55 Ry, ortho-atomic):
   LaBa2Ni2O5F2 (A-AFM, FM) and inner_F_swap (A-AFM).
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary
from scripts.phase10_ledger import record_stage

OUT_LOCAL = Path("results/phase10_referee_out")
MACE_JSON = Path("results/phase10_stage1_mace_out/phase10_stage1_mace_results.json")

REMOTE_TEMPLATE = r'''
from __future__ import annotations
import json, os, re, resource, subprocess, threading, time, urllib.request
from pathlib import Path
import numpy as np

OUT_DIR = Path("/content/p10_ref_conv_out")
DATA_JSON = """__DATA_JSON__"""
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

def make_spin_labels(syms, mode):
    out, ni_i = [], 0
    for s in syms:
        if s == "Ni":
            ni_i += 1
            if mode == "AFM":
                out.append("Ni1" if ni_i % 2 == 1 else "Ni2")
            else:
                out.append("Ni1")
        else:
            out.append(s)
    return out

def run_scf(work, tag, cell, syms, spos, mode, ecutwfc, u_ni, upfs, pdir, mpi_cmd, npool, env):
    wdir = work / tag
    wdir.mkdir(parents=True, exist_ok=True)
    sp_labels = make_spin_labels(syms, mode)
    uniq_sp = []
    for sp in sp_labels:
        if sp not in uniq_sp:
            uniq_sp.append(sp)
    mag_lines = []
    for i, sp in enumerate(uniq_sp, 1):
        if sp == "Ni1":
            mag_lines.append(f"  starting_magnetization({i}) = 0.45")
        elif sp == "Ni2":
            mag_lines.append(f"  starting_magnetization({i}) = -0.45")
    sp_lines = [f"{sp} {MASS[re.sub(r'[0-9]+$', '', sp)]:.4f} {upfs[re.sub(r'[0-9]+$', '', sp)]}" for sp in uniq_sp]
    cell_lines = [f"  {r[0]:.8f} {r[1]:.8f} {r[2]:.8f}" for r in cell]
    pos_lines = [f"  {sp} {p[0]:.8f} {p[1]:.8f} {p[2]:.8f}" for sp, p in zip(sp_labels, spos)]
    hl = ["HUBBARD (ortho-atomic)"] + [f"  U {sp}-3d {u_ni:.2f}" for sp in uniq_sp if sp.startswith("Ni")]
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
  ntyp = {len(uniq_sp)}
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
{chr(10).join(cell_lines)}
ATOMIC_POSITIONS (crystal)
{chr(10).join(pos_lines)}
K_POINTS (automatic)
  6 6 2 0 0 0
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
                               stdin=fi, stdout=fo, stderr=subprocess.STDOUT, env=env, timeout=1000)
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
    ef = re.findall(r"the Fermi energy is\s+([+-]?\d+\.\d+)", txt)
    n_ni = sum(1 for s in syms if s == "Ni")
    rec = {
        "tag": tag, "ecutwfc_ry": ecutwfc, "u_ni_ev": u_ni, "mode": mode, "nat": len(syms),
        "e_tot_ev": round(e_ev, 6), "e_ev_per_atom": round(e_ev / len(syms), 6),
        "abs_mag_per_ni": round(float(am[-1]) / n_ni, 3) if am else None,
        "tot_mag_bohr": round(float(tm[-1]), 3) if tm else None,
        "fermi_ev": round(float(ef[-1]), 4) if ef else None,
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

    data = json.loads(DATA_JSON)
    outer = data["LaBa2Ni2O5F2_outer_F2"]
    inner = data["LaBa2Ni2O5F2_inner_F_swap"]

    # Reuse exact Phase 10 Stage 2a 55 Ry U=4.0 ortho-atomic A-AFM baselines
    runs = {
        "u4_55ry_outer_AFM_stage2a": {
            "ecutwfc_ry": 55.0, "u_ni_ev": 4.0, "mode": "AFM", "nat": 12,
            "e_tot_ev": -27618.26664, "e_ev_per_atom": -2301.52222, "abs_mag_per_ni": 1.60
        },
        "u4_55ry_inner_AFM_stage2a": {
            "ecutwfc_ry": 55.0, "u_ni_ev": 4.0, "mode": "AFM", "nat": 12,
            "e_tot_ev": -27617.456124, "e_ev_per_atom": -2301.454677, "abs_mag_per_ni": 1.72
        },
    }

    jobs = [
        # 1. Complete U=4.0 55 Ry FM -> exact ortho-atomic dE_perp at 55 Ry
        ("u4_55ry_outer_FM", outer, "FM", 55.0, 4.0),
        # 2. Cutoff convergence: 75 Ry (U=4.0, ortho-atomic)
        ("u4_75ry_outer_AFM", outer, "AFM", 75.0, 4.0),
        ("u4_75ry_outer_FM", outer, "FM", 75.0, 4.0),
        ("u4_75ry_inner_AFM", inner, "AFM", 75.0, 4.0),
        # 3. U sensitivity: U=3.0 eV (55 Ry, ortho-atomic)
        ("u3_55ry_outer_AFM", outer, "AFM", 55.0, 3.0),
        ("u3_55ry_outer_FM", outer, "FM", 55.0, 3.0),
        ("u3_55ry_inner_AFM", inner, "AFM", 55.0, 3.0),
        # 4. U sensitivity: U=5.0 eV (55 Ry, ortho-atomic)
        ("u5_55ry_outer_AFM", outer, "AFM", 55.0, 5.0),
        ("u5_55ry_outer_FM", outer, "FM", 55.0, 5.0),
        ("u5_55ry_inner_AFM", inner, "AFM", 55.0, 5.0),
    ]

    for tag, st, mode, ecut, u_ni in jobs:
        cell = np.asarray(st["cell"], dtype=float)
        spos = np.asarray(st["spos"], dtype=float)
        syms = list(st["symbols"])
        runs[tag] = run_scf(OUT_DIR, tag, cell, syms, spos, mode, ecut, u_ni, upfs, pdir, mpi_cmd, npool, env)
        # Incremental summary save
        summary = {"runs": runs}
        (OUT_DIR / "referee_dft_conv_results.json").write_text(json.dumps(summary, indent=2))

    # Compute derived quantities
    def _d(a, b):
        return round((runs[a]["e_tot_ev"] - runs[b]["e_tot_ev"]) * 1000.0, 2)

    derived = {
        "u4_55ry_ortho": {
            "dE_perp_mev_per_bridge": _d("u4_55ry_outer_FM", "u4_55ry_outer_AFM_stage2a"),
            "dE_inner_minus_outer_ev_fu": round(runs["u4_55ry_inner_AFM_stage2a"]["e_tot_ev"] - runs["u4_55ry_outer_AFM_stage2a"]["e_tot_ev"], 4),
        },
        "u4_75ry_ortho": {
            "dE_perp_mev_per_bridge": _d("u4_75ry_outer_FM", "u4_75ry_outer_AFM"),
            "dE_inner_minus_outer_ev_fu": round(runs["u4_75ry_inner_AFM"]["e_tot_ev"] - runs["u4_75ry_outer_AFM"]["e_tot_ev"], 4),
        },
        "u3_55ry_ortho": {
            "dE_perp_mev_per_bridge": _d("u3_55ry_outer_FM", "u3_55ry_outer_AFM"),
            "dE_inner_minus_outer_ev_fu": round(runs["u3_55ry_inner_AFM"]["e_tot_ev"] - runs["u3_55ry_outer_AFM"]["e_tot_ev"], 4),
        },
        "u5_55ry_ortho": {
            "dE_perp_mev_per_bridge": _d("u5_55ry_outer_FM", "u5_55ry_outer_AFM"),
            "dE_inner_minus_outer_ev_fu": round(runs["u5_55ry_inner_AFM"]["e_tot_ev"] - runs["u5_55ry_outer_AFM"]["e_tot_ev"], 4),
        },
    }
    out = {"projector": "HUBBARD (ortho-atomic)", "kgrid": [6, 6, 2], "runs": runs, "derived": derived}
    (OUT_DIR / "referee_dft_conv_results.json").write_text(json.dumps(out, indent=2))
    print("DERIVED:", json.dumps(derived, indent=2), flush=True)

if __name__ == "__main__":
    main()
'''


def main() -> None:
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    mace = json.loads(MACE_JSON.read_text())["relaxed"]
    subset = {k: mace[k] for k in ("LaBa2Ni2O5F2_outer_F2", "LaBa2Ni2O5F2_inner_F_swap")}

    remote = OUT_LOCAL / "_run_ref_conv.py"
    remote.write_text(REMOTE_TEMPLATE.replace("__DATA_JSON__", json.dumps(subset), 1))

    sess_name = f"sc-ref-conv-{int(time.time()) % 10000}"
    print("Arming OS-level 70-min systemd killswitch for Referee DFT Cutoff & U-Sensitivity...", flush=True)
    with ColabSessionGuard(session=sess_name, gpu="CPU_HIGHMEM", fallback_gpus=("L4",), alloc_timeout_s=90, ttl_minutes=70) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        time.sleep(6)
        res = cb.exec_file(remote, timeout_s=4000, stream=True)
        cb.download("/content/p10_ref_conv_out/referee_dft_conv_results.json", OUT_LOCAL / "referee_dft_conv_results.json")
        if res.returncode != 0:
            raise RuntimeError(f"Referee DFT conv job failed (rc={res.returncode})")

    remote.unlink(missing_ok=True)
    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)


if __name__ == "__main__":
    main()
