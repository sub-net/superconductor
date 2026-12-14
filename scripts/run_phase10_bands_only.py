"""Phase-10 Job B: Fast non-magnetic 55 Ry full-BZ e_g bands (Gamma-X-M-Gamma + projwfc.x) on 4 key bilayers (~12 min!)."""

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

OUT_DIR = Path("/content/p10_bands_out")
INPUT_JSON = """__INPUT_JSON__"""
QE_PREFIX = Path("/content/qe720")
QE_BIN = QE_PREFIX / "bin"
UPF_URLS = {
    "La": "https://pseudopotentials.quantum-espresso.org/upf_files/La.pbe-spfn-kjpaw_psl.1.0.0.UPF",
    "Ba": "https://pseudopotentials.quantum-espresso.org/upf_files/Ba.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "Sr": "https://pseudopotentials.quantum-espresso.org/upf_files/Sr.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "Ni": "https://pseudopotentials.quantum-espresso.org/upf_files/Ni.pbe-n-kjpaw_psl.0.1.UPF",
    "O":  "https://pseudopotentials.quantum-espresso.org/upf_files/O.pbe-n-kjpaw_psl.1.0.0.UPF",
    "F":  "https://pseudopotentials.quantum-espresso.org/upf_files/F.pbe-n-kjpaw_psl.1.0.0.UPF",
}
MASS = {"La": 138.905, "Ba": 137.327, "Sr": 87.62, "Ni": 58.693, "O": 15.999, "F": 18.998}

def install_qe72():
    if (QE_BIN / "pw.x").exists():
        return
    subprocess.check_call(["bash", "-lc",
        "(curl --retry 5 --retry-all-errors -fsSL https://micro.mamba.pm/api/micromamba/linux-64/latest -o /tmp/mm.tar.bz2 || "
        "curl --retry 5 --retry-all-errors -fsSL https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64.tar.bz2 -o /tmp/mm.tar.bz2) && "
        "tar -xjf /tmp/mm.tar.bz2 -C /content bin/micromamba && "
        "/content/bin/micromamba create -y -q -p /content/qe720 -c conda-forge qe=7.2"])

def run_cmd(cmd, cwd, env, label, timeout_s=900):
    t0 = time.time()
    stop_hb = threading.Event()
    def _hb():
        while not stop_hb.wait(45.0):
            print(f"  [hb] {label} running {time.time()-t0:.0f}s...", flush=True)
    threading.Thread(target=_hb, daemon=True).start()
    try:
        p = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout_s)
    finally:
        stop_hb.set()
    if p.returncode != 0:
        raise RuntimeError(f"{label} failed: {p.stdout[-600:]}\n{p.stderr[-300:]}")
    return p.stdout, time.time() - t0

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

    inp = json.loads(INPUT_JSON)
    path_2d = [
        ("G", 0.0, 0.0), ("G-X1", 0.1667, 0.0), ("G-X2", 0.3333, 0.0),
        ("X", 0.5, 0.0), ("X-M1", 0.5, 0.1667), ("X-M2", 0.5, 0.3333),
        ("M", 0.5, 0.5), ("M-G1", 0.3333, 0.3333), ("M-G2", 0.1667, 0.1667),
    ]
    kpts_crys = [(u, v, 0.5 * (u + v), 1.0) for _, u, v in path_2d]
    full_bands = {}

    for name, st in inp.items():
        wdir = OUT_DIR / name
        wdir.mkdir(parents=True, exist_ok=True)
        cell = np.asarray(st["cell"], dtype=float)
        spos = np.asarray(st["spos"], dtype=float)
        syms = list(st["symbols"])
        uniq = []
        for s in syms:
            if s not in uniq:
                uniq.append(s)
        spl = "\n".join(f"{s} {MASS[s]:.4f} {upfs[s]}" for s in uniq)
        cl = "\n".join(f"  {r[0]:.8f} {r[1]:.8f} {r[2]:.8f}" for r in cell)
        pl = "\n".join(f"  {s} {p[0]:.8f} {p[1]:.8f} {p[2]:.8f}" for s, p in zip(syms, spos))

        scf_in = f"""&CONTROL
  calculation = 'scf'
  prefix = '{name}'
  outdir = '{wdir}/tmp'
  pseudo_dir = '{pdir}'
  tprnfor = .false.
  tstress = .false.
  disk_io = 'low'
/
&SYSTEM
  ibrav = 0, nat = {len(syms)}, ntyp = {len(uniq)}, ecutwfc = 55.0, ecutrho = 440.0
  occupations = 'smearing', smearing = 'mp', degauss = 0.015, nspin = 1
/
&ELECTRONS
  conv_thr = 1.0d-7, mixing_beta = 0.3
/
ATOMIC_SPECIES
{spl}
CELL_PARAMETERS (angstrom)
{cl}
ATOMIC_POSITIONS (crystal)
{pl}
K_POINTS (automatic)
  8 8 2 0 0 0
"""
        (wdir / "scf.in").write_text(scf_in)
        sout, dt1 = run_cmd(mpi_cmd + ["pw.x", "-npool", str(npool), "-in", "scf.in"], wdir, env, f"{name}/scf")
        ef = float(re.findall(r"the Fermi energy is\s+([-\d.]+)\s+ev", sout, re.I)[-1])

        k_blk = f"K_POINTS (crystal)\n{len(kpts_crys)}\n" + "\n".join(f"  {k[0]:.6f} {k[1]:.6f} {k[2]:.6f} {k[3]:.4f}" for k in kpts_crys)
        nscf_in = scf_in.replace("calculation = 'scf'", "calculation = 'nscf'").replace("K_POINTS (automatic)\n  8 8 2 0 0 0", k_blk)
        (wdir / "nscf.in").write_text(nscf_in)
        _, dt2 = run_cmd(mpi_cmd + ["pw.x", "-npool", str(npool), "-in", "nscf.in"], wdir, env, f"{name}/nscf")

        (wdir / "proj.in").write_text(f"&PROJWFC\n  prefix='{name}', outdir='{wdir}/tmp', filproj='{name}.proj', lsym=.false.\n/\n")
        pout, dt3 = run_cmd(mpi_cmd + ["projwfc.x", "-npool", str(npool), "-in", "proj.in"], wdir, env, f"{name}/proj")

        z2_st, x2_st = set(), set()
        for m in re.finditer(r"state #\s+(\d+):\s+atom\s+\d+\s+\(Ni\s*\),\s+wfc\s+\d+\s+\(l=2\s+m=\s*(\d+)\)", pout):
            sid, mm = int(m.group(1)), int(m.group(2))
            if mm == 1: z2_st.add(sid)
            elif mm == 4: x2_st.add(sid)

        k_blocks = re.split(r"k =\s+[-\d.]+\s+[-\d.]+\s+[-\d.]+\n", pout)[1:]
        k_recs = []
        for (klbl, u, v), blk in zip(path_2d, k_blocks):
            bands = []
            for bm in re.finditer(r"==== e\(\s*(\d+)\) =\s+([-\d.]+)\s+eV ====\n(.*?)(?=\n====|\n\s*\|psi\|\^2|\Z)", blk, re.S):
                bid, e_ev, body = int(bm.group(1)), float(bm.group(2)) - ef, bm.group(3)
                if -3.5 <= e_ev <= 3.0:
                    wz = sum(float(c) for c, s in re.findall(r"([\d.]+)\*\[\#\s*(\d+)\]", body) if int(s) in z2_st)
                    wx = sum(float(c) for c, s in re.findall(r"([\d.]+)\*\[\#\s*(\d+)\]", body) if int(s) in x2_st)
                    if wz + wx >= 0.20:
                        bands.append({"b": bid, "e_rel_ef": round(e_ev, 4), "w_dz2": round(wz, 3), "w_dx2": round(wx, 3)})
            k_recs.append({"label": klbl, "kx_2pi": u, "ky_2pi": v, "eg_bands": bands})
        subprocess.run(["rm", "-rf", str(wdir / "tmp")], check=False)
        full_bands[name] = {"name": name, "ef_ev": round(ef, 5), "k_path": k_recs}
        print(f"  [bands] {name:16s} OK ({dt1:.0f}+{dt2:.0f}+{dt3:.0f}s)", flush=True)

    (OUT_DIR / "full_bands.json").write_text(json.dumps(full_bands, indent=2))
    print("[p10-bands] ALL DONE!", flush=True)

if __name__ == "__main__":
    main()
'''


def main() -> None:
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    mace = json.loads(MACE_JSON.read_text())["relaxed"]
    a20, c20 = 3.720, 19.720
    c_l20 = [[a20, 0.0, 0.0], [0.0, a20, 0.0], [0.5 * a20, 0.5 * a20, 0.5 * c20]]
    def bct(x, y, z):
        return [(x - z) % 1.0, (y - z) % 1.0, (2.0 * z) % 1.0]
    subset = {
        "La3Ni2O7_20GPa": {
            "cell": c_l20,
            "symbols": ["La", "La", "La", "Ni", "Ni", "O", "O", "O", "O", "O", "O", "O"],
            "spos": [
                bct(0.5, 0.5, 0.0), bct(0.5, 0.5, 0.320), bct(0.5, 0.5, 0.680),
                bct(0.0, 0.0, 0.0974), bct(0.0, 0.0, 0.9026),
                bct(0.0, 0.0, 0.0), bct(0.0, 0.0, 0.205), bct(0.0, 0.0, 0.795),
                bct(0.5, 0.0, 0.0974), bct(0.0, 0.5, 0.0974),
                bct(0.5, 0.0, 0.9026), bct(0.0, 0.5, 0.9026),
            ],
        },
        "LaBa2Ni2O5F2": mace["LaBa2Ni2O5F2_outer_F2"],
        "LaSr2Ni2O5F2": mace["LaSr2Ni2O5F2"],
        "LaBaSrNi2O5F2": mace["LaBaSrNi2O5F2"],
    }

    merged = OUT_LOCAL / "_run_p10_bands.py"
    merged.write_text(REMOTE_TEMPLATE.replace("__INPUT_JSON__", json.dumps(subset), 1))

    sess_name = f"sc-p10-bnd-{int(time.time()) % 10000}"
    with ColabSessionGuard(session=sess_name, gpu="CPU_HIGHMEM", fallback_gpus=("L4",), alloc_timeout_s=75, ttl_minutes=35) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu}", flush=True)
        time.sleep(8)
        r = cb.exec_file(merged, timeout_s=1950, stream=True)
        if r.returncode != 0:
            raise RuntimeError(f"bands job failed (rc={r.returncode})")
        cb.download("/content/p10_bands_out/full_bands.json", OUT_LOCAL / "full_bands.json")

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
    record_stage("Phase10_Stage3b_55Ry_FullBZ_eg_Bands", "ok", bal, {"n_band_systems": 4})


if __name__ == "__main__":
    main()
