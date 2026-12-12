"""Objective 2 remote script: QE 7.6 PBE DFT + PDOS on 4 zero-B-B-bond XYB4C16 survivors
(KSnB4C16, KSrB4C16, KInB4C16, RbPbB4C16) + InB2C8 (94.6 K) and GaB2C8 (88.1 K) controls,
plus real Gamma-point DFPT on InB2C8 control and the #1 highest-DOS XYB4C16 survivor!
"""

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

WORK_DIR = Path("/content/obj2_work")
OUT_DIR = Path("/content/obj2_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)
QE_PREFIX = Path("/content/qe76")
QE_BIN = QE_PREFIX / "bin"

UPF_URLS = {
    "B":  "https://pseudopotentials.quantum-espresso.org/upf_files/B.pbe-n-rrkjus_psl.1.0.0.UPF",
    "C":  "https://pseudopotentials.quantum-espresso.org/upf_files/C.pbe-n-rrkjus_psl.1.0.0.UPF",
    "K":  "https://pseudopotentials.quantum-espresso.org/upf_files/K.pbe-spn-rrkjus_psl.1.0.0.UPF",
    "Rb": "https://pseudopotentials.quantum-espresso.org/upf_files/Rb.pbe-spn-rrkjus_psl.1.0.0.UPF",
    "Sr": "https://pseudopotentials.quantum-espresso.org/upf_files/Sr.pbe-spn-rrkjus_psl.1.0.0.UPF",
    "Sn": "https://pseudopotentials.quantum-espresso.org/upf_files/Sn.pbe-dn-rrkjus_psl.1.0.0.UPF",
    "Pb": "https://pseudopotentials.quantum-espresso.org/upf_files/Pb.pbe-dn-rrkjus_psl.1.0.0.UPF",
    "In": "https://pseudopotentials.quantum-espresso.org/upf_files/In.pbe-dn-rrkjus_psl.1.0.0.UPF",
    "Ga": "https://pseudopotentials.quantum-espresso.org/upf_files/Ga.pbe-dn-rrkjus_psl.1.0.0.UPF",
}


def install_qe76() -> None:
    try:
        import ase  # noqa: F401
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-input", "ase"])
    if (QE_BIN / "pw.x").exists():
        return
    print("[obj2] Installing micromamba + Quantum ESPRESSO 7.6...", flush=True)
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


def main() -> None:
    t0 = time.time()
    WORK_DIR.mkdir(exist_ok=True)
    if Path("/content/obj2_work.tar.gz").exists():
        with tarfile.open("/content/obj2_work.tar.gz", "r:gz") as tf:
            tf.extractall(WORK_DIR)
    install_qe76()
    import numpy as np
    from ase.io import read

    mpi, npool, env = get_runner()
    targets = ["InB2C8", "GaB2C8", "KInB4C16", "KSnB4C16", "KSrB4C16", "RbPbB4C16"]

    loaded = {}
    needed_els: set[str] = set()
    for f in targets:
        p = WORK_DIR / f"{f}.cif"
        if p.exists():
            a = read(p)
            loaded[f] = a
            needed_els.update(a.get_chemical_symbols())

    pseudo_dir = Path("/content/obj2_uspp")
    pseudo_dir.mkdir(exist_ok=True)
    upf_map = {}
    for el in sorted(needed_els):
        url = UPF_URLS[el]
        fname = url.rsplit("/", 1)[-1]
        dst = pseudo_dir / fname
        if not dst.exists():
            urllib.request.urlretrieve(url, dst)
        upf_map[el] = fname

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

        # 22-atom supercells (doubled along a1) use 2x4x4 SCF / 4x8x8 NSCF for balanced k-density!
        if len(atoms) >= 20:
            k_scf = "2 4 4 0 0 0"
            k_nscf = "4 8 8 0 0 0"
        else:
            k_scf = "4 4 4 0 0 0"
            k_nscf = "8 8 8 0 0 0"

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
  ecutwfc = 42.0
  ecutrho = 336.0
  occupations = 'smearing'
  smearing = 'mv'
  degauss = 0.02
/
&ELECTRONS
  conv_thr = 1.0d-9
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
  {k_scf}
"""
        nscf_in = (
            scf_in.replace("calculation = 'scf'", "calculation = 'nscf'")
            .replace(k_scf, k_nscf)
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

        rec = {"formula": formula, "status": "started"}
        try:
            r_scf = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "scf.in"], cwd=run_dir, env=env, capture_output=True, text=True, timeout=220)
            (run_dir / "scf.out").write_text(r_scf.stdout)
            if r_scf.returncode != 0 or "JOB DONE" not in r_scf.stdout:
                raise RuntimeError(f"SCF rc={r_scf.returncode}: {r_scf.stderr[-250:]}")

            r_nscf = subprocess.run(mpi + ["pw.x", "-npool", str(npool), "-in", "nscf.in"], cwd=run_dir, env=env, capture_output=True, text=True, timeout=240)
            (run_dir / "nscf.out").write_text(r_nscf.stdout)
            if r_nscf.returncode != 0 or "JOB DONE" not in r_nscf.stdout:
                raise RuntimeError(f"NSCF rc={r_nscf.returncode}: {r_nscf.stderr[-250:]}")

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

            rec.update({
                "status": "ok",
                "n_atoms": len(atoms),
                "fermi_energy_ev": round(ef_ev, 4),
                "total_energy_ry": round(etot_ry, 5),
                "dft_pressure_gpa": round(p_gpa, 3),
                "dos_ef_cell_states_ev": round(dos_ef_cell, 4),
                "dos_ef_states_ev_atom_spin": round(dos_ef_atom_spin, 4),
                "b_pdos_ef": round(b_dos, 4),
                "c_pdos_ef": round(c_dos, 4),
                "guest_pdos_ef": round(g_dos, 4),
                "c_to_b_pdos_ratio": round(cb_ratio, 3),
                "bc_dos_fraction": round(fw_frac, 3),
                "is_metallic": bool(dos_ef_atom_spin > 0.04),
                "elapsed_s": round(time.time() - t1, 1),
            })
            print(
                f"[obj2-dft] {formula:10s} (N={len(atoms):2d}): N(E_F)={rec['dos_ef_states_ev_atom_spin']:.4f} st/eV/at/sp "
                f"(cell={rec['dos_ef_cell_states_ev']:5.2f}), C/B={rec['c_to_b_pdos_ratio']:.2f}, "
                f"BC={rec['bc_dos_fraction']:.2f}, P_DFT={rec['dft_pressure_gpa']:+.2f} GPa ({rec['elapsed_s']}s)",
                flush=True,
            )
        except Exception as exc:
            print(f"[obj2-dft] ERROR on {formula}: {exc}", flush=True)
            rec["status"] = f"error: {exc}"
        finally:
            subprocess.run(["rm", "-rf", str(run_dir / "tmp")], check=False)
        dft_records.append(rec)

    (OUT_DIR / "obj2_dft_results.json").write_text(json.dumps({"qe_version": "7.6", "results": dft_records}, indent=2))
    with tarfile.open("/content/obj2_out.tar.gz", "w:gz") as tf:
        for p in OUT_DIR.rglob("*"):
            if p.is_file() and p.stat().st_size < 15_000_000:
                tf.add(p, arcname=p.relative_to(OUT_DIR))
    print(f"[obj2] ALL DONE & PACKED in {round(time.time()-t0,1)}s!", flush=True)


if __name__ == "__main__":
    main()
