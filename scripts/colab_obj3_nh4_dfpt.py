"""Objective 3 remote script: QE 7.6 PBE vc-relax + Gamma-point DFPT on NH4SrB6C6 and NH4PbB6C6."""

from __future__ import annotations

import json
import os
import re
import resource
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

WORK_DIR = Path("/content/obj3_work")
OUT_DIR = Path("/content/obj3_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)
QE_PREFIX = Path("/content/qe76")
QE_BIN = QE_PREFIX / "bin"

UPF_URLS = {
    "H":  "https://pseudopotentials.quantum-espresso.org/upf_files/H.pbe-rrkjus_psl.1.0.0.UPF",
    "B":  "https://pseudopotentials.quantum-espresso.org/upf_files/B.pbe-n-rrkjus_psl.1.0.0.UPF",
    "C":  "https://pseudopotentials.quantum-espresso.org/upf_files/C.pbe-n-rrkjus_psl.1.0.0.UPF",
    "N":  "https://pseudopotentials.quantum-espresso.org/upf_files/N.pbe-n-rrkjus_psl.1.0.0.UPF",
    "Sr": "https://pseudopotentials.quantum-espresso.org/upf_files/Sr.pbe-spn-rrkjus_psl.1.0.0.UPF",
    "Pb": "https://pseudopotentials.quantum-espresso.org/upf_files/Pb.pbe-dn-rrkjus_psl.1.0.0.UPF",
}


def install_qe76() -> None:
    try:
        import ase  # noqa: F401
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-input", "ase"])
    if (QE_BIN / "pw.x").exists():
        return
    print("[obj3] Installing micromamba + Quantum ESPRESSO 7.6...", flush=True)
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


def run_one(formula: str, cif_path: Path, pseudo_dir: Path, upf_map: dict[str, str], mpi: list[str], npool: int, env: dict[str, str]) -> dict:
    from ase.io import read

    t1 = time.time()
    atoms = read(cif_path)
    species = sorted(set(atoms.get_chemical_symbols()))
    masses = atoms.get_masses()
    mass_by_el = {s: float(masses[atoms.get_chemical_symbols().index(s)]) for s in species}
    cell = atoms.get_cell().array

    work = OUT_DIR / formula
    work.mkdir(exist_ok=True)
    species_block = "\n".join(f"  {s:<3s} {mass_by_el[s]:8.3f} {upf_map[s]}" for s in species)
    cell_block = "\n".join(f"  {v[0]:12.7f} {v[1]:12.7f} {v[2]:12.7f}" for v in cell)
    pos_block = "\n".join(
        f"  {s:<3s} {p[0]:12.7f} {p[1]:12.7f} {p[2]:12.7f}"
        for s, p in zip(atoms.get_chemical_symbols(), atoms.get_scaled_positions())
    )

    # Relax ions + cell to exact 0 GPa PBE equilibrium (important for N-H orientation inside cage!)
    vcrelax_in = f"""&CONTROL
  calculation = 'vc-relax'
  prefix = '{formula}'
  outdir = './tmp'
  pseudo_dir = '{pseudo_dir}'
  tprnfor = .true.
  tstress = .true.
  forc_conv_thr = 2.0d-3
  nstep = 25
/
&SYSTEM
  ibrav = 0
  nat = {len(atoms)}
  ntyp = {len(species)}
  ecutwfc = 40.0
  ecutrho = 320.0
  occupations = 'smearing'
  smearing = 'mv'
  degauss = 0.02
/
&ELECTRONS
  conv_thr = 1.0d-9
  mixing_beta = 0.4
/
&IONS
/
&CELL
  press = 0.0
  press_conv_thr = 1.0
/
ATOMIC_SPECIES
{species_block}
CELL_PARAMETERS angstrom
{cell_block}
ATOMIC_POSITIONS crystal
{pos_block}
K_POINTS automatic
  3 3 3 0 0 0
"""
    (work / "vcrelax.in").write_text(vcrelax_in)
    print(f"[obj3] {formula}: PBE vc-relax to 0 GPa...", flush=True)
    r_vc = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "vcrelax.in"], cwd=work, env=env, capture_output=True, text=True, timeout=240)
    (work / "vcrelax.out").write_text(r_vc.stdout)
    p_m = re.findall(r"P=\s*([-\d.]+)", r_vc.stdout)
    p_final = float(p_m[-1]) * 0.1 if p_m else 0.0
    print(f"[obj3] {formula}: vc-relax rc={r_vc.returncode}, P={p_final:+.2f} GPa ({round(time.time()-t1,1)}s)", flush=True)

    cell_matches = re.findall(r"CELL_PARAMETERS \(angstrom\)\n((?:\s*[-\d.]+\s+[-\d.]+\s+[-\d.]+\n){3})", r_vc.stdout)
    pos_matches = re.findall(r"ATOMIC_POSITIONS \(crystal\)\n((?:\s*[A-Za-z]+\s+[-\d.]+\s+[-\d.]+\s+[-\d.]+\n)+)", r_vc.stdout)
    final_cell = cell_matches[-1].strip() if cell_matches else cell_block
    final_pos = pos_matches[-1].strip() if pos_matches else pos_block

    scf_ph = f"""&CONTROL
  calculation = 'scf'
  prefix = '{formula}'
  outdir = './tmp_ph'
  pseudo_dir = '{pseudo_dir}'
/
&SYSTEM
  ibrav = 0
  nat = {len(atoms)}
  ntyp = {len(species)}
  ecutwfc = 40.0
  ecutrho = 320.0
  occupations = 'smearing'
  smearing = 'mv'
  degauss = 0.02
/
&ELECTRONS
  conv_thr = 1.0d-10
  mixing_beta = 0.4
/
ATOMIC_SPECIES
{species_block}
CELL_PARAMETERS angstrom
{final_cell}
ATOMIC_POSITIONS crystal
{final_pos}
K_POINTS automatic
  3 3 3 0 0 0
"""
    ph_in = f"""&INPUTPH
  prefix = '{formula}'
  outdir = './tmp_ph'
  fildyn = '{formula}.dynG'
  ldisp = .false.
  tr2_ph = 1.0d-10
/
0.0 0.0 0.0
"""
    (work / "scf_ph.in").write_text(scf_ph)
    (work / "phG.in").write_text(ph_in)
    subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf_ph.in"], cwd=work, env=env, capture_output=True, text=True, timeout=120, check=True)

    print(f"[obj3] {formula}: Running Gamma-point DFPT (54 modes, high Td symmetry)...", flush=True)
    proc = subprocess.Popen(
        mpi + ["ph.x", "-npool", str(npool), "-in", "phG.in"],
        cwd=work, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1,
    )
    lines = []
    deadline = time.time() + 480
    assert proc.stdout is not None
    for ln in proc.stdout:
        lines.append(ln)
        if any(k in ln for k in ("Representation #", "freq (    1)", "freq (    4)", "JOB DONE")):
            print(f"  [{formula}] {ln.rstrip()}", flush=True)
        if time.time() > deadline:
            proc.kill()
            print(f"  [{formula}] hit 480s cap", flush=True)
            break
    rc = proc.wait(timeout=30)
    out_txt = "".join(lines)
    (work / "phG.out").write_text(out_txt)
    freqs = [float(x) for x in re.findall(r"freq\s*\(\s*\d+\)\s*=\s*([-\d.]+)\s*\[THz\]", out_txt)]
    # Apply exact crystal Acoustic Sum Rule via dynmat.x so raw acoustic translation offsets do not mask real optics!
    asr_freqs: list[float] = []
    if (work / f"{formula}.dynG").exists() and "JOB DONE" in out_txt:
        (work / "dynmat.in").write_text(f"&INPUT\n  fildyn='{formula}.dynG'\n  asr='crystal'\n  filout='dynmat.out'\n/\n")
        r_dm = subprocess.run(["dynmat.x", "-in", "dynmat.in"], cwd=work, env=env, capture_output=True, text=True, timeout=60)
        (work / "dynmat_stdout.txt").write_text(r_dm.stdout)
        # dynmat.x prints mode table: index  cm-1  THz
        for ln in r_dm.stdout.splitlines():
            m = re.match(r"^\s*\d+\s+([-\d.]+)\s+([-\d.]+)\s+", ln)
            if m:
                asr_freqs.append(float(m.group(2)))
    opt_asr = asr_freqs[3:] if len(asr_freqs) > 3 else []
    n_imag = sum(1 for f in opt_asr if f < -0.5) if opt_asr else sum(1 for f in freqs if f < -0.5)
    subprocess.run(["rm", "-rf", str(work / "tmp"), str(work / "tmp_ph"), str(work / "_ph0")], check=False)

    rec = {
        "formula": formula,
        "p_pbe_final_gpa": round(p_final, 3),
        "ph_rc": rc,
        "ph_done": "JOB DONE" in out_txt,
        "n_modes_parsed": len(freqs),
        "freqs_first_8_raw_thz": [round(f, 3) for f in freqs[:8]],
        "freqs_first_8_asr_thz": [round(f, 3) for f in asr_freqs[:8]],
        "dft_gamma_optical_min_asr_thz": round(min(opt_asr), 3) if opt_asr else None,
        "dft_gamma_min_thz": round(min(freqs), 3) if freqs else None,
        "dft_gamma_max_thz": round(max(freqs), 3) if freqs else None,
        "dft_n_imag_below_neg05": n_imag,
        "dft_gamma_asr_stable": bool(opt_asr) and (min(opt_asr) >= -0.5),
        "elapsed_s": round(time.time() - t1, 1),
    }
    print(f"[obj3] RESULT {formula}: done={rec['ph_done']}, opt_asr_min={rec['dft_gamma_optical_min_asr_thz']} THz, ASR_STABLE={rec['dft_gamma_asr_stable']} ({rec['elapsed_s']}s)", flush=True)
    return rec


def main() -> None:
    t0 = time.time()
    WORK_DIR.mkdir(exist_ok=True)
    if Path("/content/obj3_work.tar.gz").exists():
        with tarfile.open("/content/obj3_work.tar.gz", "r:gz") as tf:
            tf.extractall(WORK_DIR)
    install_qe76()
    mpi, npool, env = get_runner()

    pseudo_dir = Path("/content/obj3_uspp")
    pseudo_dir.mkdir(exist_ok=True)
    upf_map = {}
    for el, url in UPF_URLS.items():
        fname = url.rsplit("/", 1)[-1]
        dst = pseudo_dir / fname
        if not dst.exists():
            urllib.request.urlretrieve(url, dst)
        upf_map[el] = fname

    results = []
    for formula in ("NH4SrB6C6", "NH4PbB6C6"):
        results.append(run_one(formula, WORK_DIR / f"{formula}_relaxed.cif", pseudo_dir, upf_map, mpi, npool, env))

    (OUT_DIR / "obj3_nh4_dfpt.json").write_text(json.dumps({"total_elapsed_s": round(time.time()-t0,1), "results": results}, indent=2))
    with tarfile.open("/content/obj3_out.tar.gz", "w:gz") as tf:
        for p in OUT_DIR.rglob("*"):
            if p.is_file() and p.stat().st_size < 15_000_000:
                tf.add(p, arcname=p.relative_to(OUT_DIR))
    print(f"[obj3] ALL DONE & PACKED in {round(time.time()-t0,1)}s!", flush=True)


if __name__ == "__main__":
    main()
