"""Phase-2 Stage 6f remote script:
Exact symmetrized R3m (ibrav=5, 6 sym ops -> 4 irreducible q-points!) full 2x2x2 BZ
QE 7.2 interpolated DFPT + q2r.x + matdyn.x (la2F=.true., crystal ASR) on Phase-1's #1 novel
DFPT+300K-MD verified ambient-pressure superconductor candidate: PbB3C7 (0.00 GPa).
"""

from __future__ import annotations

import json
import math
import os
import re
import resource
import subprocess
import tarfile
import time
import urllib.request
from pathlib import Path

OUT_DIR = Path("/content/p2_pbb3c7_fullbz_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)
QE_PREFIX = Path("/content/qe720")
QE_BIN = QE_PREFIX / "bin"

UPF_URLS = {
    "B":  "https://pseudopotentials.quantum-espresso.org/upf_files/B.pbe-n-rrkjus_psl.1.0.0.UPF",
    "C":  "https://pseudopotentials.quantum-espresso.org/upf_files/C.pbe-n-rrkjus_psl.1.0.0.UPF",
    "Pb": "https://pseudopotentials.quantum-espresso.org/upf_files/Pb.pbe-dn-rrkjus_psl.1.0.0.UPF",
    "H":  "https://pseudopotentials.quantum-espresso.org/upf_files/H.pbe-rrkjus_psl.1.0.0.UPF",
    "Mg": "https://pseudopotentials.quantum-espresso.org/upf_files/Mg.pbe-spnl-rrkjus_psl.1.0.0.UPF",
    "Co": "https://pseudopotentials.quantum-espresso.org/upf_files/Co.pbe-spn-rrkjus_psl.0.3.1.UPF",
}


def install_qe72() -> None:
    if (QE_BIN / "pw.x").exists():
        return
    print("[p2-pbb3c7] Installing micromamba + verified QE 7.2...", flush=True)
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


def get_runner() -> tuple[list[str], int, dict[str, str]]:
    try:
        resource.setrlimit(resource.RLIMIT_STACK, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
    except Exception:
        pass
    avail = os.cpu_count() or 8
    n_cpu = 16 if avail >= 20 else min(avail, 8)
    npool = 8 if n_cpu >= 16 else (4 if n_cpu >= 4 else n_cpu)
    print(f"[p2-pbb3c7] Host CPUs={avail} -> mpirun -np {n_cpu} -npool {npool}", flush=True)
    env = os.environ.copy()
    env["PATH"] = f"{QE_BIN}:{env.get('PATH', '')}"
    env["LD_LIBRARY_PATH"] = f"{QE_PREFIX / 'lib'}:{env.get('LD_LIBRARY_PATH', '')}"
    env["OMP_NUM_THREADS"] = "1"
    env["OMP_STACKSIZE"] = "256M"
    env["OMPI_ALLOW_RUN_AS_ROOT"] = "1"
    env["OMPI_ALLOW_RUN_AS_ROOT_CONFIRM"] = "1"
    mpirun = str(QE_BIN / "mpirun") if (QE_BIN / "mpirun").exists() else "mpirun"
    return [mpirun, "--allow-run-as-root", "--oversubscribe", "-np", str(n_cpu)], npool, env


def parse_a2f(path: Path) -> tuple[float, float, float]:
    RY_TO_K = 157887.66
    ws, vals = [], []
    for ln in path.read_text().splitlines():
        ps = ln.split()
        if len(ps) >= 2:
            try:
                w, v = float(ps[0]), float(ps[1])
                if w > 1e-5 and v >= 0.0:
                    ws.append(w * RY_TO_K)
                    vals.append(v)
            except ValueError:
                pass
    if len(ws) < 5:
        return 0.0, 0.0, 0.0
    lam = lnw = w2n = 0.0
    for i in range(len(ws) - 1):
        dw = ws[i + 1] - ws[i]
        wm = 0.5 * (ws[i] + ws[i + 1])
        am = 0.5 * (vals[i] + vals[i + 1])
        dl = 2.0 * am / wm * dw
        lam += dl
        lnw += dl * math.log(wm)
        w2n += dl * wm * wm
    if lam <= 1e-6:
        return 0.0, 0.0, 0.0
    return lam, math.exp(lnw / lam), math.sqrt(w2n / lam)


def allen_dynes_tc(lam: float, wlog_k: float, mu_star: float = 0.10) -> float:
    if lam <= mu_star + 0.05 or wlog_k <= 0.0:
        return 0.0
    denom = lam - mu_star * (1.0 + 0.62 * lam)
    if denom <= 0.0:
        return 0.0
    return float((wlog_k / 1.2) * math.exp(-1.04 * (1.0 + lam) / denom))


def main() -> None:
    t0 = time.time()
    install_qe72()
    mpi, npool, env = get_runner()

    pseudo_dir = Path("/content/p2_pbb3c7_uspp")
    pseudo_dir.mkdir(exist_ok=True)
    for url in UPF_URLS.values():
        dst = pseudo_dir / url.split("/")[-1]
        if not dst.exists():
            urllib.request.urlretrieve(url, dst)

    work = OUT_DIR / "PbB3C7"
    work.mkdir(exist_ok=True)

    # 15-second exact hydrostatic stress verification on compact BZ-stable Mg2CoH6 (a=5.1956 A, xH=0.28346)
    chk = OUT_DIR / "mg2coh6_stress"
    chk.mkdir(exist_ok=True)
    (chk / "scf.in").write_text(f"""&CONTROL
  calculation = 'scf', prefix = 'mg2coh6_p', outdir = './tmp', pseudo_dir = '{pseudo_dir}', tstress = .true.
/
&SYSTEM
  ibrav = 2, A = 5.195600, nat = 9, ntyp = 3, ecutwfc = 38.0, ecutrho = 304.0,
  occupations = 'smearing', smearing = 'gauss', degauss = 0.02
/
&ELECTRONS
  conv_thr = 1.0d-9, mixing_beta = 0.4
/
ATOMIC_SPECIES
  Co  58.933 Co.pbe-spn-rrkjus_psl.0.3.1.UPF
  H    1.008 H.pbe-rrkjus_psl.1.0.0.UPF
  Mg  24.305 Mg.pbe-spnl-rrkjus_psl.1.0.0.UPF
ATOMIC_POSITIONS alat
  Co  0.000000  0.000000  0.000000
  Mg  0.250000  0.250000  0.250000
  Mg  0.750000  0.750000  0.750000
  H   0.283460  0.000000  0.000000
  H  -0.283460  0.000000  0.000000
  H   0.000000  0.283460  0.000000
  H   0.000000 -0.283460  0.000000
  H   0.000000  0.000000  0.283460
  H   0.000000  0.000000 -0.283460
K_POINTS automatic
  6 6 6 0 0 0
""")
    r_st = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf.in"], cwd=chk, env=env, capture_output=True, text=True, timeout=90)
    pm_st = re.findall(r"P=\s*([-\d.]+)", r_st.stdout)
    mg2coh6_verified_gpa = round(float(pm_st[-1]) / 10.0, 2) if pm_st else None
    print(f"[p2-pbb3c7] Verified compact Mg2CoH6 (a=5.1956 A) exact pressure: P = {mg2coh6_verified_gpa} GPa", flush=True)
    subprocess.run(["rm", "-rf", str(chk / "tmp")], check=False)

    # Exact symmetrized R3m (ibrav=5, 6 sym ops) from Phase-1 converged vc-relax (vol = 87.121 A^3)
    pos_r3m = """  Pb  0.9958274500  0.9958274500  0.9958274500
  B   0.2396979800  0.2396979800  0.2396979800
  B   0.7580720100  0.7580720100  0.7580720100
  B   0.3902702000  0.3902702000  0.3902702000
  C   0.8397533300  0.3833275400  0.3833275400
  C   0.3833275400  0.8397533300  0.3833275400
  C   0.3833275400  0.3833275400  0.8397533300
  C   0.6105802200  0.6105802200  0.6105802200
  C   0.1487331600  0.6252052300  0.6252052300
  C   0.6252052300  0.1487331600  0.6252052300
  C   0.6252052300  0.6252052300  0.1487331600"""

    base = f"""&CONTROL
  calculation = 'scf', prefix = 'PbB3C7', outdir = './tmp', pseudo_dir = '{pseudo_dir}'
/
&SYSTEM
  ibrav = 5, A = 4.921739, cosAB = 0.477323, nat = 11, ntyp = 3, ecutwfc = 34.0, ecutrho = 272.0,
  occupations = 'smearing', smearing = 'gauss', degauss = 0.02{{LA2F}}
/
&ELECTRONS
  conv_thr = 1.0d-10, mixing_beta = 0.4
/
ATOMIC_SPECIES
  B   10.811  B.pbe-n-rrkjus_psl.1.0.0.UPF
  C   12.011  C.pbe-n-rrkjus_psl.1.0.0.UPF
  Pb 207.200  Pb.pbe-dn-rrkjus_psl.1.0.0.UPF
ATOMIC_POSITIONS crystal
{pos_r3m}
K_POINTS automatic
  {{KGRID}}
"""
    (work / "scf_dense.in").write_text(base.format(LA2F=", la2F = .true.", KGRID="8 8 8 0 0 0"))
    (work / "scf.in").write_text(base.format(LA2F="", KGRID="4 4 4 0 0 0"))
    (work / "ph.in").write_text(
        "&INPUTPH\n  prefix='PbB3C7', outdir='./tmp', fildyn='PbB3C7.dyn', fildvscf='dvscf',\n"
        "  ldisp=.true., nq1=2, nq2=2, nq3=2, tr2_ph=1.0d-10,\n"
        "  electron_phonon='interpolated', el_ph_sigma=0.005, el_ph_nsigma=10\n/\n"
    )
    r_d = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf_dense.in"], cwd=work, env=env, capture_output=True, text=True, timeout=180, check=True)
    sym_m = re.search(r"(\d+)\s+Sym\.\s+Ops\.", r_d.stdout)
    n_sym = int(sym_m.group(1)) if sym_m else 0
    print(f"[p2-pbb3c7] scf_dense done: {n_sym} Sym. Ops. detected! ({round(time.time()-t0,1)}s)", flush=True)
    subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf.in"], cwd=work, env=env, capture_output=True, text=True, timeout=120, check=True)

    print("[p2-pbb3c7] Running symmetrized 2x2x2 BZ DFPT + interpolated EPC...", flush=True)
    proc = subprocess.Popen(
        mpi + ["ph.x", "-npool", str(npool), "-in", "ph.in"],
        cwd=work, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1,
    )
    lines = []
    deadline = time.time() + 1100
    assert proc.stdout is not None
    for ln in proc.stdout:
        lines.append(ln)
        if any(k in ln for k in ("Calculation of q =", "Number of q in the star", "freq (    1)", "freq (    4)", "JOB DONE")):
            print(f"  [PbB3C7] {ln.rstrip()}", flush=True)
        if time.time() > deadline:
            proc.kill()
            break
    rc = proc.wait(timeout=30)
    ph_out = "".join(lines)
    (work / "ph.out").write_text(ph_out)

    bz_min_thz = None
    a2f_rows = []
    matdyn_lam = ""
    q_points = []
    for q in range(1, 9):
        df = work / f"PbB3C7.dyn{q}"
        if df.exists() and df.stat().st_size > 100:
            fs = [float(x) for x in re.findall(r"freq\s*\(\s*\d+\)\s*=\s*([-\d.]+)\s*\[THz\]", df.read_text())]
            if fs:
                q_points.append({"q": q, "first6_thz": [round(x, 2) for x in fs[:6]], "max_thz": round(max(fs), 2)})

    if rc == 0 and "JOB DONE" in ph_out:
        (work / "q2r.in").write_text("&INPUT\n  fildyn='PbB3C7.dyn', zasr='crystal', flfrc='PbB3C7.fc', la2F=.true.\n/\n")
        (work / "matdyn.in").write_text(
            "&INPUT\n  asr='crystal', flfrc='PbB3C7.fc', flfrq='PbB3C7.freq', la2F=.true.,\n"
            "  dos=.true., fldos='PbB3C7.phdos', nk1=10, nk2=10, nk3=10, ndos=200\n/\n"
        )
        if subprocess.run(["q2r.x", "-in", "q2r.in"], cwd=work, env=env, capture_output=True, text=True, timeout=60).returncode == 0:
            if subprocess.run(["matdyn.x", "-in", "matdyn.in"], cwd=work, env=env, capture_output=True, text=True, timeout=180).returncode == 0:
                if (work / "PbB3C7.phdos").exists():
                    fs = []
                    for ln in (work / "PbB3C7.phdos").read_text().splitlines():
                        ps = ln.split()
                        if len(ps) >= 2:
                            try:
                                if float(ps[1]) > 1e-6:
                                    fs.append(float(ps[0]) / 33.35641)
                            except ValueError:
                                pass
                    if fs:
                        bz_min_thz = round(min(fs), 3)
                if (work / "lambda").exists():
                    matdyn_lam = (work / "lambda").read_text()
                    print("[p2-pbb3c7] FULL-BZ matdyn lambda:\n" + matdyn_lam[:1500], flush=True)
                for idx in (2, 4, 6, 8):
                    af = work / f"a2F.dos{idx}"
                    if af.exists():
                        lam, wlog, w2 = parse_a2f(af)
                        a2f_rows.append({
                            "sigma_ry": round(0.005 * idx, 4),
                            "lambda": round(lam, 4),
                            "omega_log_k": round(wlog, 1),
                            "omega_2_k": round(w2, 1),
                            "tc_ad_010_k": round(allen_dynes_tc(lam, wlog, 0.10), 1),
                            "tc_ad_013_k": round(allen_dynes_tc(lam, wlog, 0.13), 1),
                        })
                print(f"[p2-pbb3c7] FULL-BZ DONE: bz_min={bz_min_thz} THz, a2f={a2f_rows}", flush=True)

    subprocess.run(["rm", "-rf", str(work / "tmp"), str(work / "_ph0"), str(work / "dyna2F"), str(work / "matdyn.modes")], check=False)
    res = {
        "formula": "PbB3C7",
        "spacegroup": "R3m (ibrav=5)",
        "mg2coh6_compact_verified_gpa": mg2coh6_verified_gpa,
        "n_sym_ops": n_sym,
        "ph_done": rc == 0 and "JOB DONE" in ph_out,
        "n_q_irred": len(q_points),
        "q_points": q_points,
        "bz_crystal_asr_min_thz": bz_min_thz,
        "a2f_summary": a2f_rows,
        "matdyn_lambda_raw": matdyn_lam,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (OUT_DIR / "phase2_pbb3c7_fullbz.json").write_text(json.dumps(res, indent=2))
    tar_path = Path("/content/p2_pbb3c7_fullbz_out.tar.gz")
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(OUT_DIR, arcname=".")
    print(f"[p2-pbb3c7] ALL DONE in {res['elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
