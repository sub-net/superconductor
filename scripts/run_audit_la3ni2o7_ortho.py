"""Colab CPU_HIGHMEM job (~0.015 CU, 40-min OS killswitch):
Distance-verified I4/mmm La3Ni2O7 (0 GPa & 20 GPa, A-AFM & FM) at 55 Ry PBE+U (U_Ni=4.0 eV, ortho-atomic)
for exact apples-to-apples interlayer dE_perp comparison and pure ortho-atomic hull inclusion.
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
import json, os, re, resource, subprocess, threading, time, urllib.request
from pathlib import Path
import numpy as np

OUT_DIR = Path("/content/p10_audit_lno_ortho")
QE_PREFIX = Path("/content/qe720")
QE_BIN = QE_PREFIX / "bin"
RY_TO_EV = 13.605693122994
UPF_URLS = {
    "La": "https://pseudopotentials.quantum-espresso.org/upf_files/La.pbe-spfn-kjpaw_psl.1.0.0.UPF",
    "Ni": "https://pseudopotentials.quantum-espresso.org/upf_files/Ni.pbe-n-kjpaw_psl.0.1.UPF",
    "O":  "https://pseudopotentials.quantum-espresso.org/upf_files/O.pbe-n-kjpaw_psl.1.0.0.UPF",
}
MASS = {"La": 138.905, "Ni": 58.693, "O": 15.999}

def install_qe72():
    if (QE_BIN / "pw.x").exists():
        return
    subprocess.check_call(["bash", "-lc",
        "(curl --retry 5 --retry-all-errors -fsSL https://micro.mamba.pm/api/micromamba/linux-64/latest -o /tmp/mm.tar.bz2 || "
        "curl --retry 5 --retry-all-errors -fsSL https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64.tar.bz2 -o /tmp/mm.tar.bz2) && "
        "tar -xjf /tmp/mm.tar.bz2 -C /content bin/micromamba && "
        "/content/bin/micromamba create -y -q -p /content/qe720 -c conda-forge qe=7.2"])

def build_la3ni2o7(a, c, z_la=0.319, z_ni=0.0983, z_oout=0.2055):
    cell = np.array([[a, 0, 0], [0, a, 0], [0.5*a, 0.5*a, 0.5*c]], dtype=float)
    inv = np.linalg.inv(cell)
    cart = [
        ("La", [0.5*a, 0.5*a, 0.0]),
        ("La", [0.0,   0.0,   z_la*c]),
        ("La", [0.5*a, 0.5*a, (0.5 - z_la)*c]),
        ("Ni", [0.0,   0.0,   z_ni*c]),
        ("Ni", [0.5*a, 0.5*a, (0.5 - z_ni)*c]),
        ("O",  [0.0,   0.0,   0.0]),
        ("O",  [0.0,   0.0,   z_oout*c]),
        ("O",  [0.5*a, 0.5*a, (0.5 - z_oout)*c]),
        ("O",  [0.5*a, 0.0,   z_ni*c]),
        ("O",  [0.0,   0.5*a, z_ni*c]),
        ("O",  [0.0,   0.5*a, (0.5 - z_ni)*c]),
        ("O",  [0.5*a, 0.0,   (0.5 - z_ni)*c]),
    ]
    syms = [s for s, _ in cart]
    spos = np.array([np.array(p) @ inv for _, p in cart], dtype=float) % 1.0
    # Assert no atomic overlap!
    min_d = 99.0
    for i in range(len(cart)):
        for j in range(i, len(cart)):
            for dx in (-1,0,1):
                for dy in (-1,0,1):
                    for dz in (-1,0,1):
                        if i == j and dx == dy == dz == 0: continue
                        d = float(np.linalg.norm((spos[j] - spos[i] + [dx,dy,dz]) @ cell))
                        if d < min_d: min_d = d
    assert min_d > 1.80, f"Overlap detected: min_d={min_d}"
    return cell, syms, spos

def run_scf(tag, cell, sp_labels, spos, upfs, pdir, mpi_cmd, npool, env):
    wdir = OUT_DIR / tag
    wdir.mkdir(parents=True, exist_ok=True)
    uniq = []
    for s in sp_labels:
        if s not in uniq: uniq.append(s)
    mag_lines = []
    for i, s in enumerate(uniq, 1):
        if s == "Ni1": mag_lines.append(f"  starting_magnetization({i}) = 0.45")
        elif s == "Ni2": mag_lines.append(f"  starting_magnetization({i}) = -0.45")
    sp_lines = [f"{s} {MASS[re.sub(r'[0-9]+$', '', s)]:.4f} {upfs[re.sub(r'[0-9]+$', '', s)]}" for s in uniq]
    hl = ["HUBBARD (ortho-atomic)"] + [f"  U {s}-3d 4.00" for s in uniq if s.startswith("Ni")]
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
  ecutwfc = 55.0
  ecutrho = 440.0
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
    rec = {
        "tag": tag, "nat": 12, "counts": {"La": 3, "Ni": 2, "O": 7},
        "ecutwfc_ry": 55.0, "u_ni_ev": 4.0, "projector": "HUBBARD (ortho-atomic)",
        "e_tot_ev": round(e_ev, 6), "e_ev_per_atom": round(e_ev / 12, 6),
        "abs_mag_per_ni": round(float(am[-1]) / 2.0, 3) if am else None,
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
        if not dst.exists(): urllib.request.urlretrieve(url, dst)
        upfs[el] = fn

    runs = {}
    for label, a_l, c_l, z_ni, z_oout in [
        ("La3Ni2O7_0GPa",  3.833, 20.520, 0.0983, 0.2055),
        ("La3Ni2O7_20GPa", 3.715, 19.734, 0.0989, 0.2037),
    ]:
        cell12, syms12, spos12 = build_la3ni2o7(a_l, c_l, z_la=0.319, z_ni=z_ni, z_oout=z_oout)
        for mode in ("AFM", "FM"):
            sp, ni_i = [], 0
            for s in syms12:
                if s == "Ni":
                    ni_i += 1
                    sp.append("Ni1" if (mode == "FM" or ni_i == 1) else "Ni2")
                else:
                    sp.append(s)
            runs[f"{label}_{mode}_ortho"] = run_scf(f"{label}_{mode}_ortho", cell12, sp, spos12, upfs, pdir, mpi_cmd, npool, env)
            (OUT_DIR / "audit_la3ni2o7_ortho.json").write_text(json.dumps({"runs": runs}, indent=2))

    derived = {
        "La3Ni2O7_0GPa_dE_perp_ortho_mev": round((runs["La3Ni2O7_0GPa_FM_ortho"]["e_tot_ev"] - runs["La3Ni2O7_0GPa_AFM_ortho"]["e_tot_ev"]) * 1000.0, 2),
        "La3Ni2O7_20GPa_dE_perp_ortho_mev": round((runs["La3Ni2O7_20GPa_FM_ortho"]["e_tot_ev"] - runs["La3Ni2O7_20GPa_AFM_ortho"]["e_tot_ev"]) * 1000.0, 2),
    }
    out = {"projector": "HUBBARD (ortho-atomic)", "ecutwfc_ry": 55.0, "u_ni_ev": 4.0, "runs": runs, "derived": derived}
    (OUT_DIR / "audit_la3ni2o7_ortho.json").write_text(json.dumps(out, indent=2))
    print("FINAL LA3NI2O7 ORTHO:", json.dumps(derived, indent=2), flush=True)

if __name__ == "__main__":
    main()
'''


def main() -> None:
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    remote = OUT_LOCAL / "_run_audit_lno_ortho.py"
    remote.write_text(REMOTE_TEMPLATE)

    sess_name = f"sc-aud-lno-{int(time.time()) % 10000}"
    print("Arming OS-level 40-min systemd killswitch for La3Ni2O7 (0 & 20 GPa) ortho-atomic...", flush=True)
    with ColabSessionGuard(session=sess_name, gpu="CPU_HIGHMEM", fallback_gpus=(), alloc_timeout_s=90, ttl_minutes=40) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        time.sleep(6)
        res = cb.exec_file(remote, timeout_s=2200, stream=True)
        cb.download("/content/p10_audit_lno_ortho/audit_la3ni2o7_ortho.json", OUT_LOCAL / "audit_la3ni2o7_ortho.json")
        if res.returncode != 0:
            raise RuntimeError(f"La3Ni2O7 ortho job failed (rc={res.returncode})")

    remote.unlink(missing_ok=True)
    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)


if __name__ == "__main__":
    main()
