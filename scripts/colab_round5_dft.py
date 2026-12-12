"""Round-5 QE 7.6 DFT SCF + NSCF + DOS + PDOS on top 6 MACE-stable B-C-N clathrates & XB12 superatoms."""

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

WORK_DIR = Path("/content/r5_dft_work")
OUT_DIR = Path("/content/r5_dft_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)
QE_PREFIX = Path("/content/qe76")
QE_BIN = QE_PREFIX / "bin"

UPF_URLS = {
    "B":  "https://pseudopotentials.quantum-espresso.org/upf_files/B.pbe-n-rrkjus_psl.1.0.0.UPF",
    "C":  "https://pseudopotentials.quantum-espresso.org/upf_files/C.pbe-n-rrkjus_psl.1.0.0.UPF",
    "N":  "https://pseudopotentials.quantum-espresso.org/upf_files/N.pbe-n-rrkjus_psl.1.0.0.UPF",
    "K":  "https://pseudopotentials.quantum-espresso.org/upf_files/K.pbe-spn-rrkjus_psl.1.0.0.UPF",
    "Sr": "https://pseudopotentials.quantum-espresso.org/upf_files/Sr.pbe-spn-rrkjus_psl.1.0.0.UPF",
    "Cs": "https://pseudopotentials.quantum-espresso.org/upf_files/Cs.pbe-spn-rrkjus_psl.1.0.0.UPF",
    "Pb": "https://pseudopotentials.quantum-espresso.org/upf_files/Pb.pbe-dn-rrkjus_psl.1.0.0.UPF",
    "Tl": "https://pseudopotentials.quantum-espresso.org/upf_files/Tl.pbe-dn-rrkjus_psl.1.0.0.UPF",
    "In": "https://pseudopotentials.quantum-espresso.org/upf_files/In.pbe-dn-rrkjus_psl.1.0.0.UPF",
}


def install_qe76() -> None:
    try:
        import ase  # noqa: F401
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-input", "ase"])
    if (QE_BIN / "pw.x").exists():
        return
    print("[r5-dft] Installing micromamba + QE 7.6...", flush=True)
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

    def make_pw(calc_type: str, kmesh: str) -> str:
        return f"""&CONTROL
  calculation = '{calc_type}', prefix = '{formula}', outdir = './tmp', pseudo_dir = '{pseudo_dir}', tstress = .true.
/
&SYSTEM
  ibrav = 0, nat = {len(atoms)}, ntyp = {len(species)}, ecutwfc = 42.0, ecutrho = 336.0,
  occupations = 'smearing', smearing = 'mv', degauss = 0.02
/
&ELECTRONS
  conv_thr = 1.0d-8, mixing_beta = 0.4
/
ATOMIC_SPECIES
{species_block}
CELL_PARAMETERS angstrom
{cell_block}
ATOMIC_POSITIONS crystal
{pos_block}
K_POINTS automatic
  {kmesh}
"""

    (work / "scf.in").write_text(make_pw("scf", "4 4 4 0 0 0"))
    (work / "nscf.in").write_text(make_pw("nscf", "8 8 8 0 0 0"))
    (work / "dos.in").write_text(f"&DOS\n  prefix='{formula}', outdir='./tmp', fildos='{formula}.dos', DeltaE=0.02\n/\n")
    (work / "proj.in").write_text(f"&PROJWFC\n  prefix='{formula}', outdir='./tmp', filpdos='{formula}.pdos', DeltaE=0.02\n/\n")

    r_s = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf.in"], cwd=work, env=env, capture_output=True, text=True, timeout=180)
    if r_s.returncode != 0 or "JOB DONE" not in r_s.stdout:
        return {"formula": formula, "status": f"scf_err_{r_s.returncode}"}
    p_m = re.findall(r"P=\s*([-\d.]+)", r_s.stdout)
    p_gpa = float(p_m[-1]) * 0.1 if p_m else 0.0
    ef_m = re.findall(r"the Fermi energy is\s+([-\d.]+)\s+ev", r_s.stdout)
    ef_ev = float(ef_m[-1]) if ef_m else 0.0

    r_n = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "nscf.in"], cwd=work, env=env, capture_output=True, text=True, timeout=180)
    if r_n.returncode == 0:
        ef_n = re.findall(r"the Fermi energy is\s+([-\d.]+)\s+ev", r_n.stdout)
        if ef_n:
            ef_ev = float(ef_n[-1])
        subprocess.run(["dos.x", "-in", "dos.in"], cwd=work, env=env, capture_output=True, text=True, timeout=90)
        # Safe single-process projwfc.x (never crashes total DOS if projwfc fails!)
        try:
            subprocess.run(["projwfc.x", "-in", "proj.in"], cwd=work, env=env, capture_output=True, text=True, timeout=120)
        except Exception:
            pass

    dos_ef_both = 0.0
    if (work / f"{formula}.dos").exists():
        best_de = 1e9
        for ln in (work / f"{formula}.dos").read_text().splitlines():
            if ln.startswith("#"):
                continue
            ps = ln.split()
            if len(ps) >= 2:
                de = abs(float(ps[0]) - ef_ev)
                if de < best_de:
                    best_de = de
                    dos_ef_both = float(ps[1])

    pdos_el: dict[str, float] = {}
    for pf in work.glob(f"{formula}.pdos.pdos_atm#*"):
        m_el = re.search(r"atm#\d+\(([A-Za-z]+)\)", pf.name)
        if not m_el:
            continue
        el = m_el.group(1)
        best_de, ldos = 1e9, 0.0
        for ln in pf.read_text().splitlines():
            if ln.startswith("#"):
                continue
            ps = ln.split()
            if len(ps) >= 2:
                de = abs(float(ps[0]) - ef_ev)
                if de < best_de:
                    best_de = de
                    ldos = float(ps[1])
        pdos_el[el] = pdos_el.get(el, 0.0) + ldos

    subprocess.run(["rm", "-rf", str(work / "tmp")], check=False)
    for pf in work.glob(f"{formula}.pdos*"):
        pf.unlink(missing_ok=True)

    dos_sp_cell = dos_ef_both / 2.0
    dos_sp_at = dos_sp_cell / len(atoms)
    tot_p = sum(pdos_el.values()) or 1.0
    frac = {k: round(v / tot_p, 3) for k, v in sorted(pdos_el.items(), key=lambda kv: -kv[1])}
    rec = {
        "formula": formula,
        "status": "ok",
        "n_atoms": len(atoms),
        "p_dft_gpa": round(p_gpa, 2),
        "ef_ev": round(ef_ev, 4),
        "n_ef_cell_per_spin": round(dos_sp_cell, 4),
        "n_ef_atom_per_spin": round(dos_sp_at, 5),
        "pdos_frac": frac,
        "elapsed_s": round(time.time() - t1, 1),
    }
    print(f"[r5-dft] {formula:9s} | P={rec['p_dft_gpa']:+5.2f} GPa | N(EF)={rec['n_ef_cell_per_spin']:5.2f} st/eV/sp ({rec['n_ef_atom_per_spin']:.4f}/at) | pdos={frac} ({rec['elapsed_s']}s)", flush=True)
    return rec


def main() -> None:
    t0 = time.time()
    WORK_DIR.mkdir(exist_ok=True)
    with tarfile.open("/content/r5_dft_work.tar.gz", "r:gz") as tf:
        tf.extractall(WORK_DIR)
    install_qe76()
    mpi, npool, env = get_runner()

    pseudo_dir = Path("/content/r5_uspp")
    pseudo_dir.mkdir(exist_ok=True)
    upf_map = {}
    for el, url in UPF_URLS.items():
        fname = url.rsplit("/", 1)[-1]
        dst = pseudo_dir / fname
        if not dst.exists():
            urllib.request.urlretrieve(url, dst)
        upf_map[el] = fname

    results = []
    for cif in sorted(WORK_DIR.glob("*.cif")):
        results.append(run_one(cif.stem.replace("_relaxed", ""), cif, pseudo_dir, upf_map, mpi, npool, env))

    (OUT_DIR / "round5_dft_results.json").write_text(json.dumps({"total_elapsed_s": round(time.time()-t0,1), "results": results}, indent=2))
    with tarfile.open("/content/r5_dft_out.tar.gz", "w:gz") as tf:
        tf.add(OUT_DIR / "round5_dft_results.json", arcname="round5_dft_results.json")
    print(f"[r5-dft] ALL DONE in {round(time.time()-t0,1)}s!", flush=True)


if __name__ == "__main__":
    main()
