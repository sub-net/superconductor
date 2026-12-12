"""Objective 5b remote script: Uncalibrated first-principles QE 7.2 DFPT electron-phonon coupling
(`electron_phonon = 'interpolated'`) on our #1 novel DFPT + 300 K MD verified winner: PbB3C7!
Runs 2x2x2 q-grid (4 irreducible q-points in R3m) + q2r.x + matdyn.x (la2F=.true., crystal ASR).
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

OUT_DIR = Path("/content/obj5b_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)
QE_PREFIX = Path("/content/qe720")
QE_BIN = QE_PREFIX / "bin"

UPF_URLS = {
    "B":  "https://pseudopotentials.quantum-espresso.org/upf_files/B.pbe-n-rrkjus_psl.1.0.0.UPF",
    "C":  "https://pseudopotentials.quantum-espresso.org/upf_files/C.pbe-n-rrkjus_psl.1.0.0.UPF",
    "Pb": "https://pseudopotentials.quantum-espresso.org/upf_files/Pb.pbe-dn-rrkjus_psl.1.0.0.UPF",
}

PBB3C7_CELL = """  4.921221987  -0.058205891  -0.041200295
  2.399981797   4.296731443  -0.041200272
  2.399981801   1.389441452   4.066085454"""

PBB3C7_POS = """  Pb  0.9958274615  0.9958274273  0.9958274630
  B   0.2396979760  0.2396979823  0.2396979779
  B   0.7580720100  0.7580720198  0.7580720136
  B   0.3902702036  0.3902701915  0.3902701990
  C   0.8397533316  0.3833275394  0.3833275370
  C   0.3833275357  0.8397533393  0.3833275341
  C   0.3833275367  0.3833275391  0.8397533331
  C   0.6105802229  0.6105802252  0.6105802230
  C   0.1487331574  0.6252052379  0.6252052316
  C   0.6252052317  0.1487331620  0.6252052293
  C   0.6252052329  0.6252052362  0.1487331584"""


def install_qe72() -> None:
    if (QE_BIN / "pw.x").exists():
        return
    print("[obj5b] Installing micromamba + verified QE 7.2...", flush=True)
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
    npool = 8 if n_cpu >= 16 else 4
    print(f"[obj5b] Host CPUs={avail} -> mpirun -np {n_cpu} -npool {npool}", flush=True)
    env = os.environ.copy()
    env["PATH"] = f"{QE_BIN}:{env.get('PATH', '')}"
    env["LD_LIBRARY_PATH"] = f"{QE_PREFIX / 'lib'}:{env.get('LD_LIBRARY_PATH', '')}"
    env["OMP_NUM_THREADS"] = "1"
    env["OMP_STACKSIZE"] = "256M"
    env["OMPI_ALLOW_RUN_AS_ROOT"] = "1"
    env["OMPI_ALLOW_RUN_AS_ROOT_CONFIRM"] = "1"
    mpirun = str(QE_BIN / "mpirun") if (QE_BIN / "mpirun").exists() else "mpirun"
    return [mpirun, "--allow-run-as-root", "--oversubscribe", "-np", str(n_cpu)], npool, env


def allen_dynes_tc(lam: float, wlog_k: float, mu_star: float = 0.10) -> float:
    if lam <= mu_star + 0.05 or wlog_k <= 0.0:
        return 0.0
    denom = lam - mu_star * (1.0 + 0.62 * lam)
    if denom <= 0.0:
        return 0.0
    return float((wlog_k / 1.2) * math.exp(-1.04 * (1.0 + lam) / denom))


def parse_elph_qpoints(work: Path) -> list[dict]:
    """Integrate all completed elph.inp_lambda.* files weighted by star multiplicity in PbB3C7.dyn{i}."""
    RY_TO_THZ = 3289.8449
    q_files = sorted((work / "elph_dir").glob("elph.inp_lambda.*"), key=lambda p: int(p.name.rsplit(".", 1)[-1]))
    per_sig: dict[float, dict[str, float]] = {}
    q_summary = []
    for qf in q_files:
        q_idx = int(qf.name.rsplit(".", 1)[-1])
        dyn_f = work / f"PbB3C7.dyn{q_idx}"
        wt = float(len(re.findall(r"Dynamical\s+Matrix in cartesian axes", dyn_f.read_text()))) if dyn_f.exists() else 1.0
        txt = qf.read_text()
        hdr, *blks = re.split(r"Gaussian Broadening:\s*", txt)
        w2 = [float(x) for x in hdr.splitlines()[1:] for x in x.split()]
        freqs_thz = [math.copysign(math.sqrt(abs(v)) * RY_TO_THZ, v) for v in w2]
        q_summary.append({"q_idx": q_idx, "weight": wt, "min_thz": round(min(freqs_thz), 3), "max_thz": round(max(freqs_thz), 3)})
        for blk in blks:
            ms = re.match(r"([-\d.]+)\s+Ry.*?DOS\s*=\s*([-\d.]+)", blk, re.S)
            if not ms:
                continue
            sig = round(float(ms.group(1)), 4)
            dos = float(ms.group(2))
            st = per_sig.setdefault(sig, {"w_sum": 0.0, "lam_sum": 0.0, "lnw_sum": 0.0, "w2_sum": 0.0, "dos": dos})
            st["w_sum"] += wt
            for m_str, l_str in re.findall(r"lambda\(\s*(\d+)\)=\s*([-\d.]+)", blk):
                mi, lv = int(m_str) - 1, float(l_str)
                f = freqs_thz[mi] if mi < len(freqs_thz) else 0.0
                if f > 0.5 and math.isfinite(lv) and lv > 0.0:
                    wk = f * 47.99243
                    st["lam_sum"] += wt * lv
                    st["lnw_sum"] += wt * lv * math.log(wk)
                    st["w2_sum"] += wt * lv * wk * wk
    rows = []
    for sig, st in sorted(per_sig.items()):
        lam = st["lam_sum"] / max(st["w_sum"], 1.0)
        wlog = math.exp(st["lnw_sum"] / st["lam_sum"]) if st["lam_sum"] > 1e-6 else 0.0
        w2 = math.sqrt(st["w2_sum"] / st["lam_sum"]) if st["lam_sum"] > 1e-6 else 0.0
        rows.append({
            "sigma_ry": sig,
            "dos_st_per_ry": round(st["dos"], 3),
            "lambda_qavg": round(lam, 4),
            "omega_log_k": round(wlog, 1),
            "omega_2_k": round(w2, 1),
            "tc_ad_010_k": round(allen_dynes_tc(lam, wlog, 0.10), 1),
            "n_q_completed": len(q_files),
            "total_q_weight": st["w_sum"],
        })
    print(f"[obj5b] PbB3C7 completed q-points: {q_summary}", flush=True)
    for r in rows[:6]:
        print(f"  sigma={r['sigma_ry']:.4f} Ry | DOS={r['dos_st_per_ry']:5.2f} st/Ry | lambda={r['lambda_qavg']:.3f} | w_log={r['omega_log_k']:5.1f} K | Tc_AD(0.10)={r['tc_ad_010_k']:5.1f} K", flush=True)
    return rows


def main() -> None:
    t0 = time.time()
    install_qe72()
    mpi, npool, env = get_runner()

    pseudo_dir = Path("/content/obj5b_uspp")
    pseudo_dir.mkdir(exist_ok=True)
    for url in UPF_URLS.values():
        dst = pseudo_dir / url.rsplit("/", 1)[-1]
        if not dst.exists():
            urllib.request.urlretrieve(url, dst)

    work = OUT_DIR / "PbB3C7"
    work.mkdir(exist_ok=True)
    pb_base = f"""&CONTROL
  calculation = 'scf', prefix = 'PbB3C7', outdir = './tmp', pseudo_dir = '{pseudo_dir}'
/
&SYSTEM
  ibrav = 0, nat = 11, ntyp = 3, ecutwfc = 32.0, ecutrho = 256.0,
  occupations = 'smearing', smearing = 'gauss', degauss = 0.02{{LA2F}}
/
&ELECTRONS
  conv_thr = 1.0d-10, mixing_beta = 0.4
/
ATOMIC_SPECIES
  B   10.811  B.pbe-n-rrkjus_psl.1.0.0.UPF
  C   12.011  C.pbe-n-rrkjus_psl.1.0.0.UPF
  Pb 207.200  Pb.pbe-dn-rrkjus_psl.1.0.0.UPF
CELL_PARAMETERS angstrom
{PBB3C7_CELL}
ATOMIC_POSITIONS crystal
{PBB3C7_POS}
K_POINTS automatic
  {{KGRID}}
"""
    (work / "scf_dense.in").write_text(pb_base.format(LA2F=", la2F = .true.", KGRID="8 8 8 0 0 0"))
    (work / "scf.in").write_text(pb_base.format(LA2F="", KGRID="4 4 4 0 0 0"))
    (work / "ph.in").write_text(
        """&INPUTPH
  prefix = 'PbB3C7', outdir = './tmp', fildyn = 'PbB3C7.dyn', fildvscf = 'dvscf',
  ldisp = .true., nq1 = 2, nq2 = 2, nq3 = 2, tr2_ph = 1.0d-10,
  electron_phonon = 'interpolated', el_ph_sigma = 0.005, el_ph_nsigma = 10
/
"""
    )

    print("[obj5b] PbB3C7 Step 1: Dense 8x8x8 SCF (la2F=.true.)...", flush=True)
    subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf_dense.in"], cwd=work, env=env, capture_output=True, text=True, timeout=240, check=True)
    print(f"[obj5b] Dense SCF done ({round(time.time()-t0,1)}s). Running coarse 4x4x4 SCF...", flush=True)
    subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf.in"], cwd=work, env=env, capture_output=True, text=True, timeout=150, check=True)

    print("[obj5b] PbB3C7 Step 2: Running QE 7.2 ph.x 2x2x2 DFPT + interpolated EPC (cap=1050s)...", flush=True)
    proc = subprocess.Popen(
        mpi + ["ph.x", "-npool", str(npool), "-in", "ph.in"],
        cwd=work, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1,
    )
    lines = []
    deadline = time.time() + 1050
    assert proc.stdout is not None
    for ln in proc.stdout:
        lines.append(ln)
        if any(k in ln for k in ("Calculation of q =", "Representation #", "freq (    1)", "JOB DONE", "Error in routine")):
            print(f"  [PbB3C7] {ln.rstrip()}", flush=True)
        if time.time() > deadline:
            proc.kill()
            print("  [PbB3C7] hit 1050s cap", flush=True)
            break
    rc = proc.wait(timeout=30)
    ph_out = "".join(lines)
    (work / "ph.out").write_text(ph_out)

    q_epc = parse_elph_qpoints(work) if (work / "elph_dir").exists() else []
    matdyn_lambda_txt = ""
    if rc == 0 and "JOB DONE" in ph_out:
        (work / "q2r.in").write_text("&INPUT\n  fildyn='PbB3C7.dyn'\n  zasr='crystal'\n  flfrc='PbB3C7.fc'\n  la2F=.true.\n/\n")
        (work / "matdyn.in").write_text("&INPUT\n  asr='crystal'\n  flfrc='PbB3C7.fc'\n  flfrq='PbB3C7.freq'\n  la2F=.true.\n  dos=.true.\n  fldos='PbB3C7.phdos'\n  nk1=10, nk2=10, nk3=10\n  ndos=200\n/\n")
        r_q = subprocess.run(["q2r.x", "-in", "q2r.in"], cwd=work, env=env, capture_output=True, text=True, timeout=60)
        if r_q.returncode == 0:
            subprocess.run(["matdyn.x", "-in", "matdyn.in"], cwd=work, env=env, capture_output=True, text=True, timeout=180)
            if (work / "lambda").exists():
                matdyn_lambda_txt = (work / "lambda").read_text()
                print("[obj5b] PbB3C7 matdyn lambda:\n" + matdyn_lambda_txt[:1500], flush=True)

    subprocess.run(["rm", "-rf", str(work / "tmp"), str(work / "_ph0")], check=False)
    out = {
        "qe_stack": "qe=7.2",
        "elph_mode": "interpolated",
        "formula": "PbB3C7",
        "ph_rc": rc,
        "ph_done": "JOB DONE" in ph_out,
        "qpoint_epc_by_sigma": q_epc,
        "matdyn_lambda_raw": matdyn_lambda_txt[:2000],
        "total_elapsed_s": round(time.time() - t0, 1),
    }
    (OUT_DIR / "obj5b_pbb3c7_epc.json").write_text(json.dumps(out, indent=2))
    with tarfile.open("/content/obj5b_out.tar.gz", "w:gz") as tf:
        for p in OUT_DIR.rglob("*"):
            if p.is_file() and p.stat().st_size < 15_000_000 and "dvscf" not in p.name:
                tf.add(p, arcname=p.relative_to(OUT_DIR))
    print(f"[obj5b] ALL DONE in {out['total_elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
