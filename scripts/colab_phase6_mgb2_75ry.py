"""Phase-6 Stage P6-2a remote script (CPU_HIGHMEM, CONVERGED 75 Ry / 600 Ry MgB2 Calibration!):
Uses exact 75 Ry relaxed MgB2 (a=3.0747 A, c=3.5147 A vs exp 3.086/3.524 A!) with 24x24x12 dense / 8x8x4 coarse
k-mesh and 4x4x2 even q-mesh (6 irred q-points) to verify converged isotropic MgB2 (~22-28 K)!
"""

from __future__ import annotations

import json
import math
import os
import resource
import subprocess
import tarfile
import time
import urllib.request
from pathlib import Path

OUT_DIR = Path("/content/p6_stage2a_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)
QE_PREFIX = Path("/content/qe720")
QE_BIN = QE_PREFIX / "bin"

UPF_URLS = {
    "B":  "https://pseudopotentials.quantum-espresso.org/upf_files/B.pbe-n-rrkjus_psl.1.0.0.UPF",
    "Mg": "https://pseudopotentials.quantum-espresso.org/upf_files/Mg.pbe-spnl-rrkjus_psl.1.0.0.UPF",
}


def install_qe72() -> None:
    if (QE_BIN / "pw.x").exists():
        return
    subprocess.check_call(
        [
            "bash",
            "-lc",
            "(curl --retry 5 --retry-all-errors -fsSL https://micro.mamba.pm/api/micromamba/linux-64/latest -o /tmp/mm.tar.bz2 || "
            "curl --retry 5 --retry-all-errors -fsSL https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64.tar.bz2 -o /tmp/mm.tar.bz2) && "
            "tar -xjf /tmp/mm.tar.bz2 -C /content bin/micromamba && "
            "/content/bin/micromamba create -y -q -p /content/qe720 -c conda-forge qe=7.2",
        ]
    )


def get_runner():
    try:
        resource.setrlimit(resource.RLIMIT_STACK, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
    except Exception:
        pass
    avail = os.cpu_count() or 8
    n_cpu = 16 if avail >= 20 else min(avail, 8)
    npool = 4 if n_cpu >= 8 else (2 if n_cpu >= 2 else 1)
    env = os.environ.copy()
    env["PATH"] = f"{QE_BIN}:{env.get('PATH', '')}"
    env["LD_LIBRARY_PATH"] = f"{QE_PREFIX / 'lib'}:{env.get('LD_LIBRARY_PATH', '')}"
    env["OMP_NUM_THREADS"] = "1"
    env["OMP_STACKSIZE"] = "256M"
    env["OMPI_ALLOW_RUN_AS_ROOT"] = "1"
    env["OMPI_ALLOW_RUN_AS_ROOT_CONFIRM"] = "1"
    mpirun = str(QE_BIN / "mpirun") if (QE_BIN / "mpirun").exists() else "mpirun"
    return [mpirun, "--allow-run-as-root", "--oversubscribe", "-np", str(n_cpu)], npool, env


def parse_a2f_canonical(path: Path) -> tuple[float, float, float]:
    RY_TO_K = 157887.66
    ws, vals = [], []
    for ln in path.read_text().splitlines():
        ps = ln.split()
        if len(ps) >= 2:
            try:
                w, v = float(ps[0]), float(ps[1])
                if w > 1e-4:
                    ws.append(w * RY_TO_K)
                    vals.append(max(0.0, v))
            except ValueError:
                pass
    lam = lnw = w2n = 0.0
    for i in range(len(ws) - 1):
        dw = ws[i + 1] - ws[i]
        wm = 0.5 * (ws[i] + ws[i + 1])
        am = 0.5 * (vals[i] + vals[i + 1])
        dl = 2.0 * am / wm * dw
        lam += dl
        lnw += dl * math.log(wm)
        w2n += dl * wm * wm
    return lam, math.exp(lnw / lam), math.sqrt(w2n / lam)


def main() -> None:
    t0 = time.time()
    install_qe72()
    mpi, npool, env = get_runner()

    pseudo_dir = Path("/content/p6_2a_uspp")
    pseudo_dir.mkdir(exist_ok=True)
    upf = {}
    for el, url in UPF_URLS.items():
        fn = url.rsplit("/", 1)[-1]
        dst = pseudo_dir / fn
        if not dst.exists():
            urllib.request.urlretrieve(url, dst)
        upf[el] = fn

    name = "MgB2_75Ry_4x4x2"
    work = OUT_DIR / name
    work.mkdir(exist_ok=True)
    sp = f"  B  10.811 {upf['B']}\n  Mg 24.305 {upf['Mg']}"
    pos = "  Mg 0.0 0.0 0.0\n  B 0.3333333333 0.6666666667 0.5\n  B 0.6666666667 0.3333333333 0.5"
    base = f"""&CONTROL\n calculation='scf', prefix='{name}', outdir='./tmp', pseudo_dir='{pseudo_dir}' /\n&SYSTEM\n ibrav=4, A=3.0747, C=3.5147, nat=3, ntyp=2, ecutwfc=75.0, ecutrho=600.0, occupations='smearing', smearing='gauss', degauss=0.02{{LA2F}} /\n&ELECTRONS\n conv_thr=1.0d-11 /\nATOMIC_SPECIES\n{sp}\nATOMIC_POSITIONS crystal\n{pos}\nK_POINTS automatic\n {{KGRID}}\n"""
    (work / "scf_dense.in").write_text(base.format(LA2F=", la2F = .true.", KGRID="24 24 12 0 0 0"))
    (work / "scf.in").write_text(base.format(LA2F="", KGRID="8 8 4 0 0 0"))
    (work / "ph.in").write_text(f"&INPUTPH\n prefix='{name}', outdir='./tmp', fildyn='{name}.dyn', fildvscf='dvscf',\n ldisp=.true., nq1=4, nq2=4, nq3=2, tr2_ph=1.0d-10,\n electron_phonon='interpolated', el_ph_sigma=0.005, el_ph_nsigma=10\n/\n")
    subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf_dense.in"], cwd=work, env=env, capture_output=True, text=True, timeout=180, check=True)
    subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf.in"], cwd=work, env=env, capture_output=True, text=True, timeout=120, check=True)

    print("[p6-2a] Running CONVERGED 75 Ry MgB2 4x4x3 q-mesh (streaming q-points)...", flush=True)
    proc = subprocess.Popen(mpi + ["ph.x", "-npool", str(npool), "-in", "ph.in"], cwd=work, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
    assert proc.stdout is not None
    lines = []
    for ln in proc.stdout:
        lines.append(ln)
        if any(k in ln for k in ("Calculation of q =", "freq (    1)", "JOB DONE")):
            print(f"  [MgB2] {ln.rstrip()}", flush=True)
    rc = proc.wait(timeout=1250)
    if rc != 0:
        raise RuntimeError(f"MgB2 ph.x failed rc={rc}")

    (work / "q2r.in").write_text(f"&INPUT\n fildyn='{name}.dyn', zasr='crystal', flfrc='{name}.fc', la2F=.true.\n/\n")
    (work / "matdyn.in").write_text(f"&INPUT\n asr='crystal', flfrc='{name}.fc', flfrq='{name}.freq', la2F=.true., dos=.true., fldos='{name}.phdos', nk1=16, nk2=16, nk3=12, ndos=200\n/\n")
    subprocess.run(["q2r.x", "-in", "q2r.in"], cwd=work, env=env, capture_output=True, text=True, timeout=60, check=True)
    subprocess.run(["matdyn.x", "-in", "matdyn.in"], cwd=work, env=env, capture_output=True, text=True, timeout=180, check=True)

    fs = [float(ln.split()[0]) / 33.35641 for ln in (work / f"{name}.phdos").read_text().splitlines() if len(ln.split()) >= 2 and not ln.strip().startswith("#") and float(ln.split()[1]) > 1e-6]
    bz_min = round(min(fs), 3) if fs else None
    a2f_rows = []
    for idx in (2, 4, 6, 8, 10):
        af = work / f"a2F.dos{idx}"
        if af.exists():
            lam, wlog, w2 = parse_a2f_canonical(af)
            a2f_rows.append({"sigma_ry": round(0.005 * idx, 4), "lambda": round(lam, 4), "omega_log_k": round(wlog, 1), "omega_2_k": round(w2, 1)})
    out = {"formula": name, "ecutwfc_ry": 75.0, "a_opt_a": 3.0747, "c_opt_a": 3.5147, "qgrid": "4x4x2", "kgrid": "8x8x4/24x24x12", "bz_min_thz": bz_min, "a2f_summary": a2f_rows, "elapsed_s": round(time.time() - t0, 1)}
    (OUT_DIR / "phase6_stage2a_mgb2.json").write_text(json.dumps(out, indent=2))
    with tarfile.open("/content/p6_stage2a_out.tar.gz", "w:gz") as tf:
        tf.add(OUT_DIR / "phase6_stage2a_mgb2.json", arcname="phase6_stage2a_mgb2.json")
        for fn in ("a2F.dos2", "a2F.dos4", "a2F.dos6", "a2F.dos8", "a2F.dos10", f"{name}.phdos"):
            p = work / fn
            if p.exists():
                tf.add(p, arcname=f"{name}/{fn}")
    print(f"[p6-2a] MgB2 75 Ry 4x4x3 DONE in {out['elapsed_s']}s: bz_min={bz_min}, a2f={a2f_rows}", flush=True)


if __name__ == "__main__":
    main()
