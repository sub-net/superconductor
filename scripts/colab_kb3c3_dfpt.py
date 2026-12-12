"""Pure ab-initio Quantum ESPRESSO 7.6 DFPT phonon stability test (no a2Fsave mismatch):

Tests KB3C3 (Pm-3n, 2 holes/f.u. — suspected MACE-MP-0 false positive due to electronic Kohn anomaly!)
at exact 0.00 GPa PBE lattice (a = 4.849858 A) on a 2x2x2 q-grid (Gamma, X, M, R).
Also tests NaCaB6C6 (Pm-3, 1.5 holes/f.u. — our novel chemically pre-compressed winner!) at Gamma + X/M/R.
"""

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

OUT_DIR = Path("/content/kb3c3_dfpt_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)
QE_PREFIX = Path("/content/qe76")
QE_BIN = QE_PREFIX / "bin"

UPF_URLS = {
    "B":  "https://pseudopotentials.quantum-espresso.org/upf_files/B.pbe-n-rrkjus_psl.1.0.0.UPF",
    "C":  "https://pseudopotentials.quantum-espresso.org/upf_files/C.pbe-n-rrkjus_psl.1.0.0.UPF",
    "K":  "https://pseudopotentials.quantum-espresso.org/upf_files/K.pbe-spn-rrkjus_psl.1.0.0.UPF",
    "Na": "https://pseudopotentials.quantum-espresso.org/upf_files/Na.pbe-spn-rrkjus_psl.1.0.0.UPF",
    "Ca": "https://pseudopotentials.quantum-espresso.org/upf_files/Ca.pbe-spn-rrkjus_psl.1.0.0.UPF",
}

def install_qe76() -> None:
    if (QE_BIN / "pw.x").exists():
        return
    print("[dfpt] Installing micromamba + Quantum ESPRESSO 7.6...", flush=True)
    subprocess.check_call(
        [
            "bash",
            "-lc",
            "curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C /content bin/micromamba && "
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


def run_pure_dfpt(
    formula: str,
    a_ang: float,
    g1: str,
    g2: str,
    species_lines: str,
    pseudo_dir: Path,
    mpi: list[str],
    npool: int,
    env: dict[str, str],
) -> dict:
    t1 = time.time()
    work = OUT_DIR / formula
    work.mkdir(exist_ok=True)
    atoms_block = f"""  {g1:<3s} 0.0000000  0.0000000  0.0000000
  {g2:<3s} 0.5000000  0.5000000  0.5000000
  B   0.2500000  0.0000000  0.5000000
  B   0.7500000  0.0000000  0.5000000
  B   0.5000000  0.2500000  0.0000000
  B   0.5000000  0.7500000  0.0000000
  B   0.0000000  0.5000000  0.2500000
  B   0.0000000  0.5000000  0.7500000
  C   0.5000000  0.0000000  0.2500000
  C   0.5000000  0.0000000  0.7500000
  C   0.2500000  0.5000000  0.0000000
  C   0.7500000  0.5000000  0.0000000
  C   0.0000000  0.2500000  0.5000000
  C   0.0000000  0.7500000  0.5000000"""

    ntyp = len([ln for ln in species_lines.strip().splitlines() if ln.strip()])
    scf_in = f"""&CONTROL
  calculation = 'scf'
  prefix = '{formula}'
  outdir = './tmp'
  pseudo_dir = '{pseudo_dir}'
  tstress = .true.
/
&SYSTEM
  ibrav = 1
  A = {a_ang:.6f}
  nat = 14
  ntyp = {ntyp}
  ecutwfc = 38.0
  ecutrho = 304.0
  occupations = 'smearing'
  smearing = 'mv'
  degauss = 0.02
/
&ELECTRONS
  conv_thr = 1.0d-9
  mixing_beta = 0.4
/
ATOMIC_SPECIES
{species_lines}
ATOMIC_POSITIONS crystal
{atoms_block}
K_POINTS automatic
  3 3 3 0 0 0
"""
    # Pure DFPT phonon dispersion (nq=2x2x2 -> Gamma, X, M, R): NO electron_phonon, NO fildvscf!
    ph_in = f"""&INPUTPH
  prefix = '{formula}'
  outdir = './tmp'
  fildyn = '{formula}.dyn'
  ldisp = .true.
  nq1 = 2, nq2 = 2, nq3 = 2
  tr2_ph = 1.0d-10
/
"""
    (work / "scf.in").write_text(scf_in)
    (work / "ph.in").write_text(ph_in)

    print(f"[dfpt] Running {formula} SCF + pure DFPT 2x2x2 phonons (a={a_ang:.4f} A)...", flush=True)
    r_scf = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf.in"], cwd=work, env=env, capture_output=True, text=True, timeout=180)
    (work / "scf.out").write_text(r_scf.stdout)
    if r_scf.returncode != 0 or "JOB DONE" not in r_scf.stdout:
        return {"formula": formula, "status": f"scf_err_{r_scf.returncode}"}

    p_m = re.findall(r"P=\s*([-\d.]+)", r_scf.stdout)
    p_gpa = float(p_m[-1]) * 0.1 if p_m else 0.0

    # Stream ph.x stdout live so Colab kernel never hits silence timeout!
    ph_lines: list[str] = []
    proc = subprocess.Popen(
        mpi + ["ph.x", "-npool", str(npool), "-in", "ph.in"],
        cwd=work,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    deadline = time.time() + 360
    assert proc.stdout is not None
    for line in proc.stdout:
        ph_lines.append(line)
        if any(k in line for k in ("Representation #", "Diagonalizing the dynamical matrix", "q = (", "freq (    1)", "JOB DONE")):
            print(f"  [{formula}] {line.rstrip()}", flush=True)
        if time.time() > deadline:
            proc.kill()
            print(f"  [{formula}] ph.x hit 360s soft cap; stopping.", flush=True)
            break
    ph_err = proc.stderr.read() if proc.stderr else ""
    ph_rc = proc.wait(timeout=30)
    ph_stdout = "".join(ph_lines)
    (work / "ph.out").write_text(ph_stdout)
    (work / "ph.err").write_text(ph_err)

    # Parse per-q-point frequencies
    q_blocks = re.split(r"Diagonalizing the dynamical matrix", ph_stdout)
    q_summaries = []
    all_freqs = []
    for idx, blk in enumerate(q_blocks[1:], 1):
        qm = re.search(r"q\s*=\s*\(\s*([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s*\)", blk)
        freqs = [float(x) for x in re.findall(r"freq\s*\(\s*\d+\)\s*=\s*([-\d.]+)\s*\[THz\]", blk)]
        all_freqs.extend(freqs)
        q_summaries.append({
            "q_index": idx,
            "q": [float(qm.group(i)) for i in (1, 2, 3)] if qm else None,
            "min_thz": min(freqs) if freqs else None,
            "max_thz": max(freqs) if freqs else None,
            "n_imag_below_neg03": sum(1 for f in freqs if f < -0.3),
        })

    subprocess.run(["rm", "-rf", str(work / "tmp"), str(work / "_ph0")], check=False)

    rec = {
        "formula": formula,
        "a_angstrom": a_ang,
        "p_uspp_gpa": round(p_gpa, 3),
        "ph_rc": ph_rc,
        "ph_done": "JOB DONE" in ph_stdout,
        "n_modes_parsed": len(all_freqs),
        "dft_min_thz": min(all_freqs) if all_freqs else None,
        "dft_max_thz": max(all_freqs) if all_freqs else None,
        "dft_n_imag_below_neg03": sum(1 for f in all_freqs if f < -0.3),
        "dft_dynamically_stable": bool(all_freqs) and (min(all_freqs) >= -0.3),
        "q_points": q_summaries,
        "elapsed_s": round(time.time() - t1, 1),
    }
    print(
        f"[dfpt] {formula:10s}: rc={rec['ph_rc']}, done={rec['ph_done']}, "
        f"min={rec['dft_min_thz']} THz, max={rec['dft_max_thz']} THz, "
        f"n_imag={rec['dft_n_imag_below_neg03']}, stable={rec['dft_dynamically_stable']} ({rec['elapsed_s']}s)",
        flush=True,
    )
    return rec


def main() -> None:
    t0 = time.time()
    install_qe76()
    mpi, npool, env = get_runner()

    pseudo_dir = Path("/content/kb3c3_uspp")
    pseudo_dir.mkdir(exist_ok=True)
    for url in UPF_URLS.values():
        dst = pseudo_dir / url.rsplit("/", 1)[-1]
        if not dst.exists():
            urllib.request.urlretrieve(url, dst)

    res_kb = run_pure_dfpt(
        "KB3C3",
        4.849858,
        "K",
        "K",
        "  B  10.811  B.pbe-n-rrkjus_psl.1.0.0.UPF\n  C  12.011  C.pbe-n-rrkjus_psl.1.0.0.UPF\n  K  39.098  K.pbe-spn-rrkjus_psl.1.0.0.UPF",
        pseudo_dir, mpi, npool, env,
    )
    res_naca = run_pure_dfpt(
        "NaCaB6C6",
        4.748,
        "Na",
        "Ca",
        "  B  10.811  B.pbe-n-rrkjus_psl.1.0.0.UPF\n  C  12.011  C.pbe-n-rrkjus_psl.1.0.0.UPF\n  Na 22.990  Na.pbe-spn-rrkjus_psl.1.0.0.UPF\n  Ca 40.078  Ca.pbe-spn-rrkjus_psl.1.0.0.UPF",
        pseudo_dir, mpi, npool, env,
    )

    summary = {"total_elapsed_s": round(time.time() - t0, 1), "results": [res_kb, res_naca]}
    (OUT_DIR / "kb3c3_dfpt_summary.json").write_text(json.dumps(summary, indent=2))
    with tarfile.open("/content/kb3c3_dfpt_out.tar.gz", "w:gz") as tf:
        for p in OUT_DIR.rglob("*"):
            if p.is_file() and p.stat().st_size < 15_000_000:
                tf.add(p, arcname=p.relative_to(OUT_DIR))
    print(f"[dfpt] ALL DONE & PACKED in {summary['total_elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
