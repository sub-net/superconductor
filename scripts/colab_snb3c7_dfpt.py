"""Finish 33/33 Gamma-point DFPT on already PBE-relaxed SnB3C7 & PbB3C7 (skipping vc-relax!)."""

from __future__ import annotations

import json
import os
import re
import resource
import subprocess
import tarfile
import time
import urllib.request
from pathlib import Path

WORK_DIR = Path("/content/r4_dfpt_work")
OUT_DIR = Path("/content/r4_dfpt_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)
QE_PREFIX = Path("/content/qe76")
QE_BIN = QE_PREFIX / "bin"

UPF_URLS = {
    "B":  "https://pseudopotentials.quantum-espresso.org/upf_files/B.pbe-n-rrkjus_psl.1.0.0.UPF",
    "C":  "https://pseudopotentials.quantum-espresso.org/upf_files/C.pbe-n-rrkjus_psl.1.0.0.UPF",
    "Sn": "https://pseudopotentials.quantum-espresso.org/upf_files/Sn.pbe-dn-rrkjus_psl.1.0.0.UPF",
    "Pb": "https://pseudopotentials.quantum-espresso.org/upf_files/Pb.pbe-dn-rrkjus_psl.1.0.0.UPF",
}


def install_qe76() -> None:
    if (QE_BIN / "pw.x").exists():
        return
    print("[obj1] Installing micromamba + Quantum ESPRESSO 7.6...", flush=True)
    subprocess.check_call(
        [
            "bash",
            "-lc",
            "(curl --retry 5 --retry-all-errors -fsSL https://micro.mamba.pm/api/micromamba/linux-64/latest -o /tmp/mm.tar.bz2 || "
            "curl --retry 5 --retry-all-errors -fsSL https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64.tar.bz2 -o /tmp/mm.tar.bz2) && "
            "tar -xjf /tmp/mm.tar.bz2 -C /content bin/micromamba && "
            "/content/bin/micromamba create -y -q -p /content/qe76 -c conda-forge qe",
        ]
    )


def get_runner() -> tuple[list[str], int, dict[str, str]]:
    try:
        resource.setrlimit(resource.RLIMIT_STACK, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
    except Exception:
        pass
    n_cpu = max(4, min(os.cpu_count() or 4, 8))
    npool = 4 if n_cpu >= 4 else 2
    env = os.environ.copy()
    env["PATH"] = f"{QE_BIN}:{env.get('PATH', '')}"
    env["LD_LIBRARY_PATH"] = f"{QE_PREFIX / 'lib'}:{env.get('LD_LIBRARY_PATH', '')}"
    env["OMP_NUM_THREADS"] = "1"
    env["OMPI_ALLOW_RUN_AS_ROOT"] = "1"
    env["OMPI_ALLOW_RUN_AS_ROOT_CONFIRM"] = "1"
    mpirun = str(QE_BIN / "mpirun") if (QE_BIN / "mpirun").exists() else "mpirun"
    return [mpirun, "--allow-run-as-root", "--oversubscribe", "-np", str(n_cpu)], npool, env


def run_one(formula: str, scf_in_path: Path, pseudo_dir: Path, mpi: list[str], npool: int, env: dict[str, str]) -> dict:
    t1 = time.time()
    work = OUT_DIR / formula
    work.mkdir(exist_ok=True)
    scf_txt = scf_in_path.read_text()
    scf_txt = re.sub(r"pseudo_dir\s*=\s*'[^']+'", f"pseudo_dir = '{pseudo_dir}'", scf_txt)
    scf_txt = scf_txt.replace("ecutwfc = 38.0", "ecutwfc = 35.0").replace("ecutrho = 304.0", "ecutrho = 280.0")
    (work / "scf_ph.in").write_text(scf_txt)

    ph_in = f"""&INPUTPH
  prefix = '{formula}'
  outdir = './tmp_ph'
  fildyn = '{formula}.dynG'
  ldisp = .false.
  tr2_ph = 1.0d-10
/
0.0 0.0 0.0
"""
    (work / "phG.in").write_text(ph_in)

    print(f"[obj1] {formula}: SCF at PBE-relaxed geometry...", flush=True)
    r_sc = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf_ph.in"], cwd=work, env=env, capture_output=True, text=True, timeout=120)
    (work / "scf_ph.out").write_text(r_sc.stdout)
    if r_sc.returncode != 0 or "JOB DONE" not in r_sc.stdout:
        raise RuntimeError(f"SCF failed for {formula}: {r_sc.stderr[-300:]}")
    p_m = re.findall(r"P=\s*([-\d.]+)", r_sc.stdout)
    p_gpa = float(p_m[-1]) * 0.1 if p_m else 0.0

    print(f"[obj1] {formula}: Running full 33/33 Gamma DFPT (P={p_gpa:+.2f} GPa)...", flush=True)
    proc = subprocess.Popen(
        mpi + ["ph.x", "-npool", str(npool), "-in", "phG.in"],
        cwd=work, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1,
    )
    lines = []
    deadline = time.time() + 620
    assert proc.stdout is not None
    for ln in proc.stdout:
        lines.append(ln)
        if any(k in ln for k in ("Representation #", "freq (    1)", "freq (    4)", "JOB DONE")):
            print(f"  [{formula}] {ln.rstrip()}", flush=True)
        if time.time() > deadline:
            proc.kill()
            print(f"  [{formula}] hit 620s cap", flush=True)
            break
    rc = proc.wait(timeout=30)
    out_txt = "".join(lines)
    (work / "phG.out").write_text(out_txt)
    freqs = [float(x) for x in re.findall(r"freq\s*\(\s*\d+\)\s*=\s*([-\d.]+)\s*\[THz\]", out_txt)]
    n_imag = sum(1 for f in freqs if f < -0.5)
    subprocess.run(["rm", "-rf", str(work / "tmp_ph"), str(work / "_ph0")], check=False)

    rec = {
        "formula": formula,
        "p_pbe_gpa": round(p_gpa, 3),
        "ph_rc": rc,
        "ph_done": "JOB DONE" in out_txt,
        "n_modes_parsed": len(freqs),
        "freqs_first_8_thz": [round(f, 3) for f in freqs[:8]],
        "dft_gamma_min_thz": round(min(freqs), 3) if freqs else None,
        "dft_gamma_max_thz": round(max(freqs), 3) if freqs else None,
        "dft_n_imag_below_neg05": n_imag,
        "dft_gamma_stable": bool(freqs) and (min(freqs) >= -0.5),
        "elapsed_s": round(time.time() - t1, 1),
    }
    print(f"[obj1] VERDICT {formula}: done={rec['ph_done']}, min={rec['dft_gamma_min_thz']} THz, first8={rec['freqs_first_8_thz']}, STABLE={rec['dft_gamma_stable']} ({rec['elapsed_s']}s)", flush=True)
    return rec


def main() -> None:
    t0 = time.time()
    install_qe76()
    mpi, npool, env = get_runner()

    pseudo_dir = Path("/content/r4_uspp")
    pseudo_dir.mkdir(exist_ok=True)
    for url in UPF_URLS.values():
        dst = pseudo_dir / url.rsplit("/", 1)[-1]
        if not dst.exists():
            urllib.request.urlretrieve(url, dst)

    results = [
        run_one("SnB3C7", WORK_DIR / "SnB3C7_scf_ph.in", pseudo_dir, mpi, npool, env),
        run_one("PbB3C7", WORK_DIR / "PbB3C7_scf_ph.in", pseudo_dir, mpi, npool, env),
    ]
    (OUT_DIR / "snb3c7_pbb3c7_dfpt.json").write_text(json.dumps({"total_elapsed_s": round(time.time()-t0,1), "results": results}, indent=2))
    with tarfile.open("/content/r4_dfpt_out.tar.gz", "w:gz") as tf:
        for p in OUT_DIR.rglob("*"):
            if p.is_file() and p.stat().st_size < 15_000_000:
                tf.add(p, arcname=p.relative_to(OUT_DIR))
    print(f"[obj1] ALL DONE & PACKED in {round(time.time()-t0,1)}s!", flush=True)


if __name__ == "__main__":
    main()
