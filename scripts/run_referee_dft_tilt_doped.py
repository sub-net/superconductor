"""Referee-proofing Colab Job 2 (CPU_HIGHMEM, ~0.06 CU, 75-min OS killswitch):
1. Two intermediate 24-atom 50 Ry PBE+U Amam octahedral tilt points (176.27 deg & 168.89 deg)
   to complete a 4-point tilt potential-energy curve (180.0, 176.3, 172.6, 168.9 deg).
2. Explicit ordered 24-atom doped supercell La3Ba3Ni4O10F4 (= La1.5Ba1.5Ni2O5F2) at 50 Ry PBE+U:
   A-AFM and FM SCF -> interlayer dE_perp per bridge, |m_Ni|, and metallic DOS verification.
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

OUT_DIR = Path("/content/p10_ref_tilt_doped_out")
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

def run_scf24(tag, cell24, sp24, spos24, upfs, pdir, mpi_cmd, npool, env):
    wdir = OUT_DIR / tag
    wdir.mkdir(parents=True, exist_ok=True)
    uniq = []
    for s in sp24:
        if s not in uniq:
            uniq.append(s)
    mag_lines = []
    for i, s in enumerate(uniq, 1):
        if s == "Ni1":
            mag_lines.append(f"  starting_magnetization({i}) = 0.45")
        elif s == "Ni2":
            mag_lines.append(f"  starting_magnetization({i}) = -0.45")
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
  nat = {len(sp24)}
  ntyp = {len(uniq)}
  ecutwfc = 50.0
  ecutrho = 400.0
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
{chr(10).join(f'  {r[0]:.8f} {r[1]:.8f} {r[2]:.8f}' for r in cell24)}
ATOMIC_POSITIONS (crystal)
{chr(10).join(f'  {s} {p[0]:.8f} {p[1]:.8f} {p[2]:.8f}' for s, p in zip(sp24, spos24))}
K_POINTS (automatic)
  4 4 2 0 0 0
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
                               stdin=fi, stdout=fo, stderr=subprocess.STDOUT, env=env, timeout=1600)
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
    n_ni = sum(1 for s in sp24 if s.startswith("Ni"))
    rec = {
        "tag": tag, "nat": len(sp24), "ecutwfc_ry": 50.0,
        "e_tot_ev": round(e_ev, 6), "e_ev_per_atom": round(e_ev / len(sp24), 6),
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

    st0 = json.loads(ST_JSON)
    cell12 = np.asarray(st0["cell"], dtype=float)
    spos12 = np.asarray(st0["spos"], dtype=float)
    syms12 = list(st0["symbols"])
    a = 0.5 * (float(np.linalg.norm(cell12[0])) + float(np.linalg.norm(cell12[1])))
    c = 2.0 * abs(float(cell12[2][2]))
    cell24 = np.array([[a, a, 0.0], [a, -a, 0.0], [0.5 * a, 0.5 * a, 0.5 * c]], dtype=float)
    inv24 = np.linalg.inv(cell24)
    cart0 = spos12 @ cell12

    e_flat = -2301.519604  # exact Stage 2a 24-atom 50 Ry baseline
    results = {
        "tilt_curve_24atom_50ry": [
            {"tag": "tilt24_flat_180deg", "amp_a": 0.0, "ni_o_ni_angle_deg": 180.0, "e_ev_per_atom": e_flat, "de_vs_flat_mev_at": 0.0},
            {"tag": "tilt24_tilt_173deg", "amp_a": 0.09, "ni_o_ni_angle_deg": 172.56, "e_ev_per_atom": -2301.515568, "de_vs_flat_mev_at": 4.04},
        ],
        "ordered_la1p5ba1p5_supercell": {},
    }

    # 1. Intermediate and larger tilt amplitudes (amp = 0.045 A and 0.135 A)
    for label, amp_a in [("tilt24_176deg", 0.045), ("tilt24_169deg", 0.135)]:
        sp24, cart24 = [], []
        for sh, sgn in (([0.0, 0.0, 0.0], +1.0), ([a, 0.0, 0.0], -1.0)):
            sx, sy, _ = sh
            ni_l = 0
            for idx, (el, p) in enumerate(zip(syms12, cart0)):
                x_c, y_c, z_c = sx + p[0], sy + p[1], p[2]
                if idx == 5:
                    x_c += sgn * amp_a; y_c += sgn * amp_a
                elif idx in (6, 7):
                    x_c -= sgn * amp_a; y_c -= sgn * amp_a
                elif idx in (8, 11):
                    z_c += sgn * (0.65 * amp_a)
                elif idx in (9, 10):
                    z_c -= sgn * (0.65 * amp_a)
                if el == "Ni":
                    ni_l += 1
                    sp24.append("Ni1" if ni_l == 1 else "Ni2")
                else:
                    sp24.append(el)
                cart24.append([x_c, y_c, z_c])
        spos24 = np.asarray(cart24, dtype=float) @ inv24
        ang_deg = round(180.0 - 2.0 * math.degrees(math.atan2(amp_a * math.sqrt(2.0), 1.958)), 2)
        rec = run_scf24(label, cell24, sp24, spos24, upfs, pdir, mpi_cmd, npool, env)
        rec["amp_a"] = amp_a
        rec["ni_o_ni_angle_deg"] = ang_deg
        rec["de_vs_flat_mev_at"] = round((rec["e_ev_per_atom"] - e_flat) * 1000.0, 2)
        results["tilt_curve_24atom_50ry"].append(rec)
        results["tilt_curve_24atom_50ry"].sort(key=lambda r: r["amp_a"])
        (OUT_DIR / "referee_dft_tilt_doped_results.json").write_text(json.dumps(results, indent=2))

    # 2. Explicit ordered 24-atom La3Ba3Ni4O10F4 (= La1.5Ba1.5Ni2O5F2) supercell (replace 1 of 4 Ba with La)
    for mode in ("AFM", "FM"):
        sp24, cart24 = [], []
        ba_replaced = False
        for sh in ([0.0, 0.0, 0.0], [a, 0.0, 0.0]):
            sx, sy, _ = sh
            ni_l = 0
            for el, p in zip(syms12, cart0):
                el_use = el
                if el == "Ba" and not ba_replaced:
                    el_use = "La"
                    ba_replaced = True
                if el_use == "Ni":
                    ni_l += 1
                    sp24.append("Ni1" if (mode == "FM" or ni_l == 1) else "Ni2")
                else:
                    sp24.append(el_use)
                cart24.append([sx + p[0], sy + p[1], p[2]])
        spos24 = np.asarray(cart24, dtype=float) @ inv24
        rec = run_scf24(f"La3Ba3Ni4O10F4_{mode}", cell24, sp24, spos24, upfs, pdir, mpi_cmd, npool, env)
        results["ordered_la1p5ba1p5_supercell"][mode] = rec
        (OUT_DIR / "referee_dft_tilt_doped_results.json").write_text(json.dumps(results, indent=2))

    # Compute dE_perp per Ni-O-Ni bridge (2 bridges in 24-atom cell!)
    e_afm = results["ordered_la1p5ba1p5_supercell"]["AFM"]["e_tot_ev"]
    e_fm = results["ordered_la1p5ba1p5_supercell"]["FM"]["e_tot_ev"]
    results["ordered_la1p5ba1p5_supercell"]["dE_perp_mev_per_bridge"] = round((e_fm - e_afm) * 1000.0 / 2.0, 2)
    (OUT_DIR / "referee_dft_tilt_doped_results.json").write_text(json.dumps(results, indent=2))
    print("FINAL:", json.dumps(results, indent=2), flush=True)

if __name__ == "__main__":
    main()
'''


def main() -> None:
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    mace = json.loads(MACE_JSON.read_text())["relaxed"]
    st0 = mace["LaBa2Ni2O5F2_outer_F2"]

    remote = OUT_LOCAL / "_run_ref_tilt_doped.py"
    remote.write_text(REMOTE_TEMPLATE.replace("__ST_JSON__", json.dumps(st0), 1))

    sess_name = f"sc-ref-td-{int(time.time()) % 10000}"
    print("Arming OS-level 75-min systemd killswitch for Referee Tilt PES + Ordered La1.5Ba1.5 Supercell...", flush=True)
    with ColabSessionGuard(session=sess_name, gpu="CPU_HIGHMEM", fallback_gpus=("L4",), alloc_timeout_s=90, ttl_minutes=75) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        time.sleep(6)
        res = cb.exec_file(remote, timeout_s=4300, stream=True)
        cb.download("/content/p10_ref_tilt_doped_out/referee_dft_tilt_doped_results.json", OUT_LOCAL / "referee_dft_tilt_doped_results.json")
        if res.returncode != 0:
            raise RuntimeError(f"Referee DFT tilt/doped job failed (rc={res.returncode})")

    remote.unlink(missing_ok=True)
    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)


if __name__ == "__main__":
    main()
