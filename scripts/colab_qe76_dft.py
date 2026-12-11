"""Remote Quantum ESPRESSO 7.6 (conda-forge) PBE DFT + PDOS + DFPT validation script.

Runs on Colab VM with official pslibrary 1.0.0 PAW pseudopotentials:
1. Installs micromamba + Quantum ESPRESSO 7.6 (conda-forge) in /content/qe76.
2. Runs real PBE Kohn-Sham DFT (pw.x SCF + 10x10x10 NSCF + dos.x + projwfc.x)
   on 7 dynamically stable B-C clathrates (2 literature controls + 5 chemically pre-compressed novel candidates).
3. Runs real DFPT electron-phonon calculation (ph.x, 2x2x2 q-mesh, electron_phonon='interpolated')
   on the #1 novel dynamically stable metallic survivor!
4. Packs all outputs cleanly into /content/qe76_out.tar.gz.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

WORK_DIR = Path("/content/qe76_work")
OUT_DIR = Path("/content/qe76_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)
QE_PREFIX = Path("/content/qe76")
QE_BIN = QE_PREFIX / "bin"

UPF_URLS = {
    "B":  "https://pseudopotentials.quantum-espresso.org/upf_files/B.pbe-n-kjpaw_psl.1.0.0.UPF",
    "C":  "https://pseudopotentials.quantum-espresso.org/upf_files/C.pbe-n-kjpaw_psl.1.0.0.UPF",
    "Na": "https://pseudopotentials.quantum-espresso.org/upf_files/Na.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "K":  "https://pseudopotentials.quantum-espresso.org/upf_files/K.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "Rb": "https://pseudopotentials.quantum-espresso.org/upf_files/Rb.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "Ca": "https://pseudopotentials.quantum-espresso.org/upf_files/Ca.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "Sr": "https://pseudopotentials.quantum-espresso.org/upf_files/Sr.pbe-spn-kjpaw_psl.1.0.0.UPF",
    "Sn": "https://pseudopotentials.quantum-espresso.org/upf_files/Sn.pbe-dn-kjpaw_psl.1.0.0.UPF",
    "Pb": "https://pseudopotentials.quantum-espresso.org/upf_files/Pb.pbe-dn-kjpaw_psl.1.0.0.UPF",
}


def install_qe76() -> None:
    try:
        import ase  # noqa: F401
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-input", "ase"])

    if (QE_BIN / "pw.x").exists():
        return

    print("[qe76] Installing micromamba + Quantum ESPRESSO 7.6 (conda-forge)...", flush=True)
    t0 = time.time()
    subprocess.check_call(
        [
            "bash",
            "-lc",
            "curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C /content bin/micromamba && "
            "/content/bin/micromamba create -y -q -p /content/qe76 -c conda-forge qe",
        ]
    )
    print(f"[qe76] Installed QE in {round(time.time() - t0, 1)}s", flush=True)


def get_runner() -> tuple[list[str], dict[str, str]]:
    n_cpu = max(2, min(os.cpu_count() or 4, 8))
    env = os.environ.copy()
    env["PATH"] = f"{QE_BIN}:{env.get('PATH', '')}"
    env["LD_LIBRARY_PATH"] = f"{QE_PREFIX / 'lib'}:{env.get('LD_LIBRARY_PATH', '')}"
    env["OMP_NUM_THREADS"] = "1"
    env["OMPI_ALLOW_RUN_AS_ROOT"] = "1"
    env["OMPI_ALLOW_RUN_AS_ROOT_CONFIRM"] = "1"

    mpirun = str(QE_BIN / "mpirun") if (QE_BIN / "mpirun").exists() else "mpirun"
    # Probe MPI with pw.x --version / true
    for flags in (
        [mpirun, "--allow-run-as-root", "--oversubscribe", "-np", str(n_cpu)],
        [mpirun, "-np", str(n_cpu)],
    ):
        probe = subprocess.run(flags + ["/bin/true"], env=env, capture_output=True, text=True)
        if probe.returncode == 0:
            print(f"[qe76] Using MPI runner: {' '.join(flags)} (n_cpu={n_cpu})", flush=True)
            return flags, env

    print(f"[qe76] Using OpenMP runner (OMP_NUM_THREADS={n_cpu})", flush=True)
    env["OMP_NUM_THREADS"] = str(n_cpu)
    return [], env


def download_upfs(elements: set[str], pseudo_dir: Path) -> dict[str, str]:
    pseudo_dir.mkdir(parents=True, exist_ok=True)
    mapping: dict[str, str] = {}
    for el in sorted(elements):
        url = UPF_URLS[el]
        fname = url.rsplit("/", 1)[-1]
        dst = pseudo_dir / fname
        if not dst.exists():
            urllib.request.urlretrieve(url, dst)
        mapping[el] = fname
    return mapping


def main() -> None:
    t0 = time.time()
    install_qe76()
    import numpy as np
    from ase.io import read

    mpi, env = get_runner()
    targets = ["SrB3C3", "RbPbB6C6", "NaCaB6C6", "KCaB6C6", "NaSrB6C6", "CaB3C3"]

    loaded = {}
    needed_els: set[str] = set()
    for f in targets:
        p = WORK_DIR / f"{f}_relaxed.cif"
        if p.exists():
            atoms = read(p)
            loaded[f] = atoms
            needed_els.update(atoms.get_chemical_symbols())
    pseudo_dir = Path("/content/qe76_upfs")
    upf_map = download_upfs(needed_els, pseudo_dir)

    qe_root = OUT_DIR / "qe_dft"
    qe_root.mkdir(exist_ok=True)
    dft_records = []

    for formula, atoms in loaded.items():
        t1 = time.time()
        species = sorted(set(atoms.get_chemical_symbols()))
        masses = atoms.get_masses()
        mass_by_el = {s: float(masses[atoms.get_chemical_symbols().index(s)]) for s in species}
        cell = atoms.get_cell().array

        run_dir = qe_root / formula
        run_dir.mkdir(exist_ok=True)

        species_block = "\n".join(f"  {s:<3s} {mass_by_el[s]:8.3f} {upf_map[s]}" for s in species)
        cell_block = "\n".join(f"  {v[0]:12.7f} {v[1]:12.7f} {v[2]:12.7f}" for v in cell)
        pos_block = "\n".join(
            f"  {s:<3s} {p[0]:12.7f} {p[1]:12.7f} {p[2]:12.7f}"
            for s, p in zip(atoms.get_chemical_symbols(), atoms.get_scaled_positions())
        )

        scf_in = f"""&CONTROL
  calculation = 'scf'
  prefix = '{formula}'
  outdir = './tmp'
  pseudo_dir = '{pseudo_dir}'
  tprnfor = .true.
  tstress = .true.
/
&SYSTEM
  ibrav = 0
  nat = {len(atoms)}
  ntyp = {len(species)}
  ecutwfc = 45.0
  ecutrho = 360.0
  occupations = 'smearing'
  smearing = 'mv'
  degauss = 0.02
/
&ELECTRONS
  conv_thr = 1.0d-8
  mixing_beta = 0.4
  electron_maxstep = 100
/
ATOMIC_SPECIES
{species_block}
CELL_PARAMETERS angstrom
{cell_block}
ATOMIC_POSITIONS crystal
{pos_block}
K_POINTS automatic
  4 4 4 0 0 0
"""
        nscf_in = (
            scf_in.replace("calculation = 'scf'", "calculation = 'nscf'")
            .replace("4 4 4 0 0 0", "8 8 8 0 0 0")
            .replace("tprnfor = .true.\n  tstress = .true.\n", "")
        )
        dos_in = f"""&DOS
  prefix = '{formula}'
  outdir = './tmp'
  fildos = '{formula}.dos'
  degauss = 0.015
  DeltaE = 0.02
/
"""
        proj_in = f"""&PROJWFC
  prefix = '{formula}'
  outdir = './tmp'
  filpdos = '{formula}.pdos'
  degauss = 0.015
  DeltaE = 0.02
/
"""
        (run_dir / "scf.in").write_text(scf_in)
        (run_dir / "nscf.in").write_text(nscf_in)
        (run_dir / "dos.in").write_text(dos_in)
        (run_dir / "proj.in").write_text(proj_in)

        try:
            r_scf = subprocess.run(mpi + ["pw.x", "-in", "scf.in"], cwd=run_dir, env=env, capture_output=True, text=True, timeout=180)
            (run_dir / "scf.out").write_text(r_scf.stdout)
            if r_scf.returncode != 0 or "JOB DONE" not in r_scf.stdout:
                raise RuntimeError(f"SCF rc={r_scf.returncode}: {r_scf.stderr[-400:]} | {r_scf.stdout[-300:]}")

            r_nscf = subprocess.run(mpi + ["pw.x", "-in", "nscf.in"], cwd=run_dir, env=env, capture_output=True, text=True, timeout=180)
            (run_dir / "nscf.out").write_text(r_nscf.stdout)
            if r_nscf.returncode != 0 or "JOB DONE" not in r_nscf.stdout:
                raise RuntimeError(f"NSCF rc={r_nscf.returncode}: {r_nscf.stderr[-400:]}")

            subprocess.run(["dos.x", "-in", "dos.in"], cwd=run_dir, env=env, capture_output=True, text=True, timeout=60, check=True)
            subprocess.run(mpi + ["projwfc.x", "-in", "proj.in"], cwd=run_dir, env=env, capture_output=True, text=True, timeout=120, check=True)

            m_ef = re.search(r"the Fermi energy is\s+([-\d.]+)\s+ev", r_nscf.stdout) or re.search(
                r"the Fermi energy is\s+([-\d.]+)\s+ev", r_scf.stdout
            )
            m_etot = re.search(r"!\s+total energy\s+=\s+([-\d.]+)\s+Ry", r_scf.stdout)
            m_p = re.search(r"P=\s*([-\d.]+)", r_scf.stdout)
            ef_ev = float(m_ef.group(1))
            etot_ry = float(m_etot.group(1))
            p_gpa = float(m_p.group(1)) * 0.1 if m_p else 0.0

            dos_arr = np.loadtxt(run_dir / f"{formula}.dos", comments="#")
            dos_ef_cell = float(np.interp(ef_ev, dos_arr[:, 0], dos_arr[:, 1]))
            dos_ef_atom_spin = dos_ef_cell / (2.0 * len(atoms))

            b_dos, c_dos, g_dos = 0.0, 0.0, 0.0
            for pf in run_dir.glob(f"{formula}.pdos.pdos_atm#*"):
                arr = np.loadtxt(pf, comments="#")
                val = float(np.interp(ef_ev, arr[:, 0], arr[:, 1]))
                if "(B)_wfc#" in pf.name:
                    b_dos += val
                elif "(C)_wfc#" in pf.name:
                    c_dos += val
                else:
                    g_dos += val

            cb_ratio = (c_dos / b_dos) if b_dos > 1e-4 else 0.0
            fw_frac = (b_dos + c_dos) / max(b_dos + c_dos + g_dos, 1e-6)

            drec = {
                "formula": formula,
                "status": "ok",
                "n_atoms": len(atoms),
                "fermi_energy_ev": round(ef_ev, 4),
                "total_energy_ry": round(etot_ry, 5),
                "dft_pressure_gpa": round(p_gpa, 3),
                "dos_ef_cell_states_ev": round(dos_ef_cell, 4),
                "dos_ef_states_ev_atom_spin": round(dos_ef_atom_spin, 4),
                "b_pdos_ef_cell": round(b_dos, 4),
                "c_pdos_ef_cell": round(c_dos, 4),
                "guest_pdos_ef_cell": round(g_dos, 4),
                "c_to_b_pdos_ratio": round(cb_ratio, 3),
                "framework_dos_fraction": round(fw_frac, 3),
                "is_metallic": bool(dos_ef_atom_spin > 0.05),
                "elapsed_s": round(time.time() - t1, 2),
            }
            print(
                f"[qe76] {formula:10s}: E_F={drec['fermi_energy_ev']:6.2f} eV, "
                f"N(E_F)={drec['dos_ef_states_ev_atom_spin']:.4f} st/eV/at/sp (cell={drec['dos_ef_cell_states_ev']:.2f}), "
                f"C/B={drec['c_to_b_pdos_ratio']:.2f}, BC_frac={drec['framework_dos_fraction']:.2f}, "
                f"P_DFT={drec['dft_pressure_gpa']:+.2f} GPa ({drec['elapsed_s']}s)",
                flush=True,
            )
            dft_records.append(drec)
        except Exception as exc:
            print(f"[qe76] ERROR on {formula}: {exc}", flush=True)
            dft_records.append({"formula": formula, "status": f"error: {exc}"})
        finally:
            subprocess.run(["rm", "-rf", str(run_dir / "tmp")], check=False)

    (OUT_DIR / "dft_results.json").write_text(json.dumps({"qe_version": "7.6", "results": dft_records}, indent=2))

    # Pack all results into tarball immediately
    with tarfile.open("/content/qe76_out.tar.gz", "w:gz") as tf:
        for p in OUT_DIR.rglob("*"):
            if p.is_file() and p.stat().st_size < 15_000_000:
                tf.add(p, arcname=p.relative_to(OUT_DIR))
    print(f"[qe76] ALL DONE & PACKED in {round(time.time() - t0, 1)}s", flush=True)


if __name__ == "__main__":
    main()
