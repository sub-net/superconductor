"""Phase-10 Job C: Exact 55 Ry PBE+U A-AFM vs FM (J_perp & E_hull) for centrosymmetric TRILAYER La2Ba2Ni3O8F2 (~16 min!)."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary
from scripts.phase10_ledger import record_stage

OUT_LOCAL = Path("results/phase10_stage3_frontier_out")
MACE_JSON = Path("results/phase10_stage1_mace_out/phase10_stage1_mace_results.json")

REMOTE_TEMPLATE = r'''
from __future__ import annotations
import json, os, re, resource, subprocess, threading, time, urllib.request
from pathlib import Path
import numpy as np

OUT_DIR = Path("/content/p10_tri_out")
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

    st = json.loads(ST_JSON)
    cell = np.asarray(st["cell"], dtype=float)
    spos = np.asarray(st["spos"], dtype=float)
    syms = list(st["symbols"])

    res = {}
    for mode in ("afm", "fm"):
        sp = []
        ni_c = 0
        for s in syms:
            if s == "Ni":
                ni_c += 1
                sp.append("Ni1" if (mode == "fm" or ni_c == 1) else "Ni2")
            else:
                sp.append(s)
        uniq = []
        for s in sp:
            if s not in uniq:
                uniq.append(s)
        mags = [f"  starting_magnetization({i}) = {0.45 if s=='Ni1' else -0.45:.2f}" for i, s in enumerate(uniq, 1) if s.startswith("Ni")]
        spl = [f"{s} {MASS[re.sub(r'[0-9]+$','',s)]:.4f} {upfs[re.sub(r'[0-9]+$','',s)]}" for s in uniq]
        cl = [f"  {r[0]:.8f} {r[1]:.8f} {r[2]:.8f}" for r in cell]
        pl = [f"  {s} {p[0]:.8f} {p[1]:.8f} {p[2]:.8f}" for s, p in zip(sp, spos)]
        hl = ["HUBBARD (ortho-atomic)"] + [f"  U {s}-3d 4.00" for s in uniq if s.startswith("Ni")]
        wdir = OUT_DIR / mode
        wdir.mkdir(parents=True, exist_ok=True)
        inp = f"""&CONTROL
  calculation = 'scf', prefix = 'tri_{mode}', outdir = '{wdir}/tmp', pseudo_dir = '{pdir}'
  tprnfor = .false., tstress = .false., disk_io = 'none'
/
&SYSTEM
  ibrav = 0, nat = {len(sp)}, ntyp = {len(uniq)}, ecutwfc = 55.0, ecutrho = 440.0
  occupations = 'smearing', smearing = 'mp', degauss = 0.015, nspin = 2
{chr(10).join(mags)}
/
&ELECTRONS
  conv_thr = 1.0d-7, mixing_beta = 0.25, electron_maxstep = 180
/
ATOMIC_SPECIES
{chr(10).join(spl)}
CELL_PARAMETERS (angstrom)
{chr(10).join(cl)}
ATOMIC_POSITIONS (crystal)
{chr(10).join(pl)}
K_POINTS (automatic)
  6 6 2 0 0 0
{chr(10).join(hl)}
"""
        (wdir / "pw.in").write_text(inp)
        t0 = time.time()
        stop_hb = threading.Event()
        def _hb(m=mode, s=t0):
            while not stop_hb.wait(45.0):
                print(f"  [hb] tri_{m} running {time.time()-s:.0f}s...", flush=True)
        threading.Thread(target=_hb, daemon=True).start()
        try:
            p = subprocess.run(mpi_cmd + ["pw.x", "-npool", str(npool), "-in", "pw.in"], cwd=wdir, env=env, capture_output=True, text=True, timeout=1400)
        finally:
            stop_hb.set()
        dt = time.time() - t0
        if p.returncode != 0 or "JOB DONE" not in p.stdout:
            raise RuntimeError(f"tri_{mode} failed: {p.stdout[-600:]}")
        et = float(re.findall(r"!\s+total energy\s+=\s+([-\d.]+)\s+Ry", p.stdout)[-1]) * RY_TO_EV
        res[mode] = {"e_tot_ev": round(et, 6), "e_ev_per_atom": round(et / len(sp), 6), "elapsed_s": round(dt, 1)}
        print(f"  tri_{mode}: E={res[mode]['e_ev_per_atom']:.6f} eV/at ({dt:.1f}s)", flush=True)

    # Measure inner Ni-O_ap bond length
    cart = spos @ cell
    ni_i = [i for i, s in enumerate(syms) if s == "Ni"]
    o_i = [i for i, s in enumerate(syms) if s == "O"]
    shifts = np.array([[ix, iy, iz] for ix in (-1, 0, 1) for iy in (-1, 0, 1) for iz in (-1, 0, 1)], dtype=float) @ cell
    d_in = []
    for oi in o_i:
        cd = []
        for ni in ni_i:
            dd = (cart[ni][None, :] + shifts) - cart[oi][None, :]
            ds = np.linalg.norm(dd, axis=1)
            k = int(np.argmin(ds))
            if ds[k] < 2.35 and abs(dd[k][2]) > 1.3:
                cd.append(float(ds[k]))
        if len(cd) == 2:
            d_in.extend(cd)

    a_rel = 0.5 * (float(np.linalg.norm(cell[0])) + float(np.linalg.norm(cell[1])))
    c_rel = 2.0 * abs(float(cell[2][2]))
    j_perp = (res["fm"]["e_tot_ev"] - res["afm"]["e_tot_ev"]) * 1000.0 / 2.0
    out = {
        "name": "La2Ba2Ni3O8F2", "is_trilayer": True, "nat": 17,
        "counts": {"La": 2, "Ba": 2, "Ni": 3, "O": 8, "F": 2},
        "a_a": round(a_rel, 4), "c_a": round(c_rel, 4),
        "d_ni_oap_a": round(float(np.mean(d_in)), 4) if d_in else None,
        "e_afm_ev_at": res["afm"]["e_ev_per_atom"], "e_fm_ev_at": res["fm"]["e_ev_per_atom"],
        "j_perp_mev_per_bridge": round(j_perp, 2),
        "elapsed_s": round(res["afm"]["elapsed_s"] + res["fm"]["elapsed_s"], 1),
    }
    print(f"  TRILAYER La2Ba2Ni3O8F2: a={a_rel:.3f} A, d_NiOap={out['d_ni_oap_a']} A, J_perp={j_perp:+.1f} meV/bridge!", flush=True)
    (OUT_DIR / "trilayer.json").write_text(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
'''


def main() -> None:
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    mace = json.loads(MACE_JSON.read_text())["relaxed"]
    st = mace["La2Ba2Ni3O8F2"]
    merged = OUT_LOCAL / "_run_p10_trilayer.py"
    merged.write_text(REMOTE_TEMPLATE.replace("__ST_JSON__", json.dumps(st), 1))

    sess_name = f"sc-p10-tri-{int(time.time()) % 10000}"
    with ColabSessionGuard(session=sess_name, gpu="CPU_HIGHMEM", fallback_gpus=("L4",), alloc_timeout_s=75, ttl_minutes=45) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu}", flush=True)
        time.sleep(8)
        r = cb.exec_file(merged, timeout_s=2550, stream=True)
        if r.returncode != 0:
            raise RuntimeError(f"trilayer job failed (rc={r.returncode})")
        cb.download("/content/p10_tri_out/trilayer.json", OUT_LOCAL / "trilayer.json")

    merged.unlink(missing_ok=True)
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
    d = json.loads((OUT_LOCAL / "trilayer.json").read_text())
    record_stage("Phase10_Stage3c_55Ry_Trilayer_La2Ba2Ni3O8F2", "ok", bal, {
        "a_a": d["a_a"], "d_ni_oap_a": d["d_ni_oap_a"], "j_perp_mev_per_bridge": d["j_perp_mev_per_bridge"],
    })


if __name__ == "__main__":
    main()
