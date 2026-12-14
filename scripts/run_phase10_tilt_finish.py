"""Phase-10 Job A: Finish the 2 remaining 24-atom 50 Ry PBE+U octahedral tilt PES points (173 deg & 166 deg)."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary
from scripts.phase10_ledger import record_stage

OUT_LOCAL = Path("results/phase10_stage2_anion_tilt_out")
MACE_JSON = Path("results/phase10_stage1_mace_out/phase10_stage1_mace_results.json")
PARTIAL_JSON = OUT_LOCAL / "phase10_stage2a_anion_partial.json"

REMOTE_TEMPLATE = r'''
from __future__ import annotations
import json, math, os, re, resource, subprocess, threading, time, urllib.request
from pathlib import Path
import numpy as np

OUT_DIR = Path("/content/p10_tilt_out")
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

    out = []
    for label, amp_a in [("flat_180deg", 0.0), ("tilt_173deg", 0.09), ("tilt_166deg", 0.18)]:
        sp24, cart24 = [], []
        for sh, sgn in (([0.0, 0.0, 0.0], +1.0), ([a, 0.0, 0.0], -1.0)):
            sx, sy, _ = sh
            ni_l = 0
            for idx, (el, p) in enumerate(zip(syms12, cart0)):
                x_c, y_c, z_c = sx + p[0], sy + p[1], p[2]
                if amp_a > 1e-6:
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

        wdir = OUT_DIR / label
        wdir.mkdir(parents=True, exist_ok=True)
        uniq = []
        for s in sp24:
            if s not in uniq:
                uniq.append(s)
        mags = [f"  starting_magnetization({i}) = {0.45 if s=='Ni1' else -0.45:.2f}" for i, s in enumerate(uniq, 1) if s.startswith("Ni")]
        spl = [f"{s} {MASS[re.sub(r'[0-9]+$','',s)]:.4f} {upfs[re.sub(r'[0-9]+$','',s)]}" for s in uniq]
        cl = [f"  {r[0]:.8f} {r[1]:.8f} {r[2]:.8f}" for r in cell24]
        pl = [f"  {s} {p[0]:.8f} {p[1]:.8f} {p[2]:.8f}" for s, p in zip(sp24, spos24)]
        hl = ["HUBBARD (ortho-atomic)"] + [f"  U {s}-3d 4.00" for s in uniq if s.startswith("Ni")]
        inp = f"""&CONTROL
  calculation = 'scf'
  prefix = '{label}'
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
{chr(10).join(mags)}
/
&ELECTRONS
  conv_thr = 1.0d-7
  mixing_beta = 0.25
  electron_maxstep = 180
/
ATOMIC_SPECIES
{chr(10).join(spl)}
CELL_PARAMETERS (angstrom)
{chr(10).join(cl)}
ATOMIC_POSITIONS (crystal)
{chr(10).join(pl)}
K_POINTS (automatic)
  3 3 2 0 0 0
{chr(10).join(hl)}
"""
        (wdir / "pw.in").write_text(inp)
        t0 = time.time()
        stop_hb = threading.Event()
        def _hb(lbl=label, st=t0):
            while not stop_hb.wait(45.0):
                print(f"  [hb] {lbl} running {time.time()-st:.0f}s...", flush=True)
        threading.Thread(target=_hb, daemon=True).start()
        try:
            p = subprocess.run(mpi_cmd + ["pw.x", "-npool", str(npool), "-in", "pw.in"], cwd=wdir, env=env, capture_output=True, text=True, timeout=1400)
        finally:
            stop_hb.set()
        dt = time.time() - t0
        if p.returncode != 0 or "JOB DONE" not in p.stdout:
            raise RuntimeError(f"{label} failed: {p.stdout[-600:]}")
        et = float(re.findall(r"!\s+total energy\s+=\s+([-\d.]+)\s+Ry", p.stdout)[-1]) * RY_TO_EV
        rec = {"tag": f"tilt24_{label}", "nat": 24, "amp_a": amp_a, "ni_o_ni_angle_deg": ang_deg, "e_ev_per_atom": round(et / 24.0, 6), "elapsed_s": round(dt, 1)}
        out.append(rec)
        print(f"  {label} ({ang_deg} deg): E={rec['e_ev_per_atom']:.6f} eV/at ({dt:.1f}s)", flush=True)

    (OUT_DIR / "tilt_finish.json").write_text(json.dumps(out, indent=2))
    print("[p10-tilt] DONE!", flush=True)

if __name__ == "__main__":
    main()
'''


def main() -> None:
    mace = json.loads(MACE_JSON.read_text())["relaxed"]
    st = mace["LaBa2Ni2O5F2_outer_F2"]
    merged = OUT_LOCAL / "_run_p10_tilt_finish.py"
    merged.write_text(REMOTE_TEMPLATE.replace("__ST_JSON__", json.dumps(st), 1))

    sess_name = f"sc-p10-tilt-{int(time.time()) % 10000}"
    with ColabSessionGuard(session=sess_name, gpu="CPU_HIGHMEM", fallback_gpus=("L4",), alloc_timeout_s=75, ttl_minutes=45) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu}", flush=True)
        time.sleep(8)
        r = cb.exec_file(merged, timeout_s=2550, stream=True)
        if r.returncode != 0:
            raise RuntimeError(f"tilt finish failed (rc={r.returncode})")
        cb.download("/content/p10_tilt_out/tilt_finish.json", OUT_LOCAL / "tilt_finish.json")

    merged.unlink(missing_ok=True)
    part = json.loads(PARTIAL_JSON.read_text())
    pes = json.loads((OUT_LOCAL / "tilt_finish.json").read_text())
    e0 = pes[0]["e_ev_per_atom"]
    for item in pes:
        item["de_vs_flat_mev_at"] = round((item["e_ev_per_atom"] - e0) * 1000.0, 2)
    final = {
        "ecutwfc_ry": 55.0,
        "u_ni_ev": 4.0,
        "anion_site_preference": part["anion_site_preference"],
        "tilt_pes_24atom_50ry": pes,
    }
    (OUT_LOCAL / "phase10_stage2a_anion_tilt_results.json").write_text(json.dumps(final, indent=2))
    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)
    bal = None
    try:
        u = subprocess.check_output(["colab", "usage"], stdin=subprocess.DEVNULL, text=True)
        for ln in u.splitlines():
            if "Current balance:" in ln:
                bal = float(ln.split(":")[1].split()[0])
    except Exception:
        pass
    record_stage("Phase10_Stage2a_55Ry_AnionOrder_24atTiltPES", "ok", bal, {
        "de_inner_F_ev_fu": final["anion_site_preference"]["de_inner_minus_outer_ev_per_fu"],
        "de_eq_F_ev_fu": final["anion_site_preference"]["de_eq_minus_outer_ev_per_fu"],
        "tilt_pes_mev_at": {x["tag"]: x["de_vs_flat_mev_at"] for x in pes},
    })


if __name__ == "__main__":
    main()
