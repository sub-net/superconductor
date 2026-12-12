"""Round-2 Colab GPU screening script: MACE-MP-0 (float64) 0 GPa relaxation + 2x2x2 phonopy
across 28 crystals spanning 3 high-omega_log / Van-Hove covalent frontiers.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tarfile
import time
from pathlib import Path

WORK_DIR = Path("/content/r2_work")
OUT_DIR = Path("/content/r2_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)
THZ_TO_K = 47.99243073


def ensure_deps() -> None:
    import importlib

    needed = []
    for mod, pkg in [("ase", "ase"), ("phonopy", "phonopy"), ("mace", "mace-torch")]:
        try:
            importlib.import_module(mod)
        except ImportError:
            needed.append(pkg)
    if needed:
        print(f"[r2] Installing: {needed}", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-input", *needed])


def main() -> None:
    t0 = time.time()
    WORK_DIR.mkdir(exist_ok=True)
    if Path("/content/r2_batch.tar.gz").exists():
        with tarfile.open("/content/r2_batch.tar.gz", "r:gz") as tf:
            tf.extractall(WORK_DIR)
    ensure_deps()

    import numpy as np
    import torch
    from ase import Atoms
    from ase.build import bulk
    from ase.filters import FrechetCellFilter
    from ase.io import read, write
    from ase.optimize import BFGS
    from mace.calculators import mace_mp
    from phonopy import Phonopy
    from phonopy.structure.atoms import PhonopyAtoms

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    print(f"[r2] Running on {device} ({gpu_name})", flush=True)
    calc = mace_mp(model="medium", dispersion=False, default_dtype="float64", device=device)

    manifest = json.loads((WORK_DIR / "manifest.json").read_text())
    all_syms: set[str] = set()
    structs: dict[str, Atoms] = {}
    for entry in manifest:
        a = read(WORK_DIR / entry["cif_file"])
        structs[entry["formula"]] = a
        all_syms.update(a.get_chemical_symbols())

    # Elemental reference energies for formation energy
    elem_refs: dict[str, float] = {}
    for sym in sorted(all_syms):
        if sym == "H":
            ref = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], cell=[12, 12, 12], pbc=True)
            ref.calc = calc
            BFGS(ref, logfile=None).run(fmax=0.01, steps=40)
            elem_refs[sym] = float(ref.get_potential_energy() / 2.0)
        elif sym == "N":
            ref = Atoms("N2", positions=[[0, 0, 0], [0, 0, 1.10]], cell=[12, 12, 12], pbc=True)
            ref.calc = calc
            BFGS(ref, logfile=None).run(fmax=0.01, steps=40)
            elem_refs[sym] = float(ref.get_potential_energy() / 2.0)
        elif sym == "P":
            ref = bulk("P", "sc", a=2.4)
            ref.calc = calc
            BFGS(FrechetCellFilter(ref), logfile=None).run(fmax=0.02, steps=60)
            elem_refs[sym] = float(ref.get_potential_energy() / len(ref))
        elif sym == "B":
            ref = bulk("B", "sc", a=2.6)
            ref.calc = calc
            BFGS(FrechetCellFilter(ref), logfile=None).run(fmax=0.02, steps=60)
            elem_refs[sym] = float(ref.get_potential_energy() / len(ref))
        elif sym == "C":
            ref = bulk("C", "diamond", a=3.567)
            ref.calc = calc
            BFGS(FrechetCellFilter(ref), logfile=None).run(fmax=0.02, steps=60)
            elem_refs[sym] = float(ref.get_potential_energy() / len(ref))
        else:
            try:
                ref = bulk(sym)
            except Exception:
                ref = bulk(sym, "fcc", a=4.2)
            ref.calc = calc
            BFGS(FrechetCellFilter(ref), logfile=None).run(fmax=0.02, steps=60)
            elem_refs[sym] = float(ref.get_potential_energy() / len(ref))

    rel_dir = OUT_DIR / "relaxed_cifs"
    rel_dir.mkdir(exist_ok=True)
    results = []

    for idx, entry in enumerate(manifest, 1):
        formula = entry["formula"]
        family = entry["family"]
        t1 = time.time()
        atoms = structs[formula].copy()
        vol0 = atoms.get_volume()
        atoms.calc = calc
        try:
            converged = BFGS(FrechetCellFilter(atoms, hydrostatic_strain=False), logfile=None).run(fmax=0.015, steps=200)
            e_tot = float(atoms.get_potential_energy())
            n_at = len(atoms)
            syms = atoms.get_chemical_symbols()
            e_form = (e_tot / n_at) - sum(elem_refs[s] for s in syms) / n_at
            dv_pct = 100.0 * (atoms.get_volume() - vol0) / vol0
            dists = atoms.get_all_distances(mic=True)
            np.fill_diagonal(dists, 99.0)
            d_min = float(np.min(dists))
            write(rel_dir / f"{formula}_relaxed.cif", atoms)

            # 2x2x2 supercell phonopy (use 3x3x2 for 5-6 atom layered hexagonal cells for accurate in-plane dispersion)
            sc_mat = [[3, 0, 0], [0, 3, 0], [0, 0, 2]] if n_at <= 6 else [[2, 0, 0], [0, 2, 0], [0, 0, 2]]
            ph_atoms = PhonopyAtoms(symbols=syms, cell=atoms.get_cell().array, scaled_positions=atoms.get_scaled_positions())
            ph = Phonopy(ph_atoms, supercell_matrix=sc_mat, primitive_matrix="P")
            ph.generate_displacements(distance=0.02)
            f_list = []
            for sc in ph.supercells_with_displacements:
                sc_ase = Atoms(symbols=sc.symbols, cell=sc.cell, scaled_positions=sc.scaled_positions, pbc=True)
                sc_ase.calc = calc
                f_list.append(sc_ase.get_forces())
            ph.forces = f_list
            ph.produce_force_constants()
            ph.run_mesh([11, 11, 11])
            freqs = np.asarray(ph.mesh.frequencies).ravel()
            w_min = float(np.min(freqs))
            w_max = float(np.max(freqs))
            imag_frac = float(np.mean(freqs < -0.15))
            stable = (w_min >= -0.15) and (imag_frac < 0.005)
            pos = freqs[freqs > 0.25] * THZ_TO_K
            w_log = float(math.exp(np.mean(np.log(pos)))) if len(pos) > 10 else 0.0
            w_2 = float(math.sqrt(np.mean(pos**2))) if len(pos) > 10 else 0.0

            rec = {
                "formula": formula,
                "family": family,
                "status": "ok",
                "converged": bool(converged),
                "n_atoms": n_at,
                "cell_lengths_a": [round(float(x), 4) for x in atoms.cell.lengths()],
                "volume_change_pct": round(dv_pct, 2),
                "min_dist_relaxed_a": round(d_min, 4),
                "e_formation_ev_atom": round(e_form, 4),
                "omega_min_thz": round(w_min, 3),
                "omega_max_thz": round(w_max, 3),
                "imag_mode_frac": round(imag_frac, 4),
                "dynamically_stable": bool(stable),
                "omega_log_phonon_dos_k": round(w_log, 1),
                "omega_2_phonon_dos_k": round(w_2, 1),
                "elapsed_s": round(time.time() - t1, 2),
            }
            print(
                f"[r2] ({idx:2d}/{len(manifest)}) {formula:10s} | dV={rec['volume_change_pct']:+6.1f}% | "
                f"Ef={rec['e_formation_ev_atom']:+.3f} eV/at | w_min={rec['omega_min_thz']:+6.2f} THz | "
                f"stable={str(rec['dynamically_stable']):5s} | w_log={rec['omega_log_phonon_dos_k']:6.1f} K | "
                f"w_max={rec['omega_max_thz']:5.1f} THz ({rec['elapsed_s']}s)",
                flush=True,
            )
            results.append(rec)
        except Exception as exc:
            print(f"[r2] ({idx:2d}/{len(manifest)}) {formula:10s} ERROR: {exc}", flush=True)
            results.append({"formula": formula, "family": family, "status": f"error: {exc}", "dynamically_stable": False})

    summary = {
        "device": gpu_name,
        "total_elapsed_s": round(time.time() - t0, 2),
        "results": results,
    }
    (OUT_DIR / "round2_gpu_results.json").write_text(json.dumps(summary, indent=2))
    with tarfile.open("/content/r2_out.tar.gz", "w:gz") as tf:
        for p in OUT_DIR.rglob("*"):
            if p.is_file():
                tf.add(p, arcname=p.relative_to(OUT_DIR))
    n_st = sum(1 for r in results if r.get("dynamically_stable"))
    print(f"[r2] DONE in {summary['total_elapsed_s']}s: {n_st}/{len(results)} dynamically stable!", flush=True)


if __name__ == "__main__":
    main()
