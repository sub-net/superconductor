"""Colab T4 GPU job (~0.02 CU, 15-min OS killswitch):
Full-BZ 2x2x1 (48-atom supercell) harmonic phonopy dispersion with MACE-MP-0 (float64) for:
  1. I4/mmm LaBa2Ni2O5F2 (0 GPa)
  2. I4/mmm La3Ni2O7 (0 GPa — positive control: known Amam soft modes!)
  3. I4/mmm La3Ni2O7 (20 GPa — positive control: stabilized!)
Checks EVERY phonon branch across an 8x8x4 BZ mesh in ~90 seconds.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary

OUT_LOCAL = Path("results/phase10_referee_out")

REMOTE_TEMPLATE = r'''
from __future__ import annotations
import json, subprocess, sys, time
from pathlib import Path
import numpy as np

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "mace-torch", "ase", "phonopy"])
from ase import Atoms
from ase.filters import FrechetCellFilter
from ase.optimize import BFGS
from mace.calculators import mace_mp
from phonopy import Phonopy
from phonopy.structure.atoms import PhonopyAtoms

OUT_DIR = Path("/content/p10_mace_ph")
OUT_DIR.mkdir(parents=True, exist_ok=True)
calc = mace_mp(model="medium", dispersion=False, default_dtype="float64", device="cuda")

def make_i4mmm(a, c, a1_el, a2_el, x_out, z_a2, z_ni, z_xout, z_oeq):
    cell = np.array([[a, 0, 0], [0, a, 0], [0.5*a, 0.5*a, 0.5*c]], dtype=float)
    cart = [
        (a1_el, [0.5*a, 0.5*a, 0.0]),
        (a2_el, [0.0,   0.0,   z_a2*c]),
        (a2_el, [0.5*a, 0.5*a, (0.5 - z_a2)*c]),
        ("Ni",  [0.0,   0.0,   z_ni*c]),
        ("Ni",  [0.5*a, 0.5*a, (0.5 - z_ni)*c]),
        ("O",   [0.0,   0.0,   0.0]),
        (x_out, [0.0,   0.0,   z_xout*c]),
        (x_out, [0.5*a, 0.5*a, (0.5 - z_xout)*c]),
        ("O",   [0.5*a, 0.0,   z_oeq*c]),
        ("O",   [0.0,   0.5*a, z_oeq*c]),
        ("O",   [0.0,   0.5*a, (0.5 - z_oeq)*c]),
        ("O",   [0.5*a, 0.0,   (0.5 - z_oeq)*c]),
    ]
    return Atoms([s for s, _ in cart], positions=[p for _, p in cart], cell=cell, pbc=True)

cases = [
    ("LaBa2Ni2O5F2_0GPa", make_i4mmm(3.913, 22.929, "La", "Ba", "F", 0.3304, 0.0854, 0.2052, 0.0890), 0.0),
    ("La3Ni2O7_0GPa",     make_i4mmm(3.833, 20.520, "La", "La", "O", 0.3190, 0.0983, 0.2055, 0.0983), 0.0),
    ("La3Ni2O7_20GPa",    make_i4mmm(3.715, 19.734, "La", "La", "O", 0.3190, 0.0989, 0.2037, 0.0989), 20.0),
]

out = {}
for name, atoms, p_gpa in cases:
    t0 = time.time()
    atoms.calc = calc
    # Tight float64 relaxation (fmax = 1e-4 eV/A) at target pressure
    scalar_p = p_gpa / 160.21766208  # GPa -> eV/A^3
    fcf = FrechetCellFilter(atoms, scalar_pressure=scalar_p)
    BFGS(fcf, logfile=None).run(fmax=5e-4, steps=180)
    cell = atoms.get_cell().array
    a_rel = float(np.linalg.norm(cell[0]))

    ph_atoms = PhonopyAtoms(symbols=atoms.get_chemical_symbols(), cell=cell, scaled_positions=atoms.get_scaled_positions())
    ph = Phonopy(ph_atoms, supercell_matrix=[[2, 0, 0], [0, 2, 0], [0, 0, 1]])
    ph.generate_displacements(distance=0.015)
    scells = ph.supercells_with_displacements
    forces = []
    for sc in scells:
        a_sc = Atoms(symbols=sc.symbols, cell=sc.cell, scaled_positions=sc.scaled_positions, pbc=True)
        a_sc.calc = calc
        forces.append(a_sc.get_forces())
    ph.forces = forces
    ph.produce_force_constants()
    ph.symmetrize_force_constants()
    ph.run_mesh([8, 8, 4])
    freqs = ph.get_mesh_dict()["frequencies"]  # THz
    bz_min = float(np.min(freqs))
    bz_max = float(np.max(freqs))
    n_imag_q = int(np.sum(np.min(freqs, axis=1) < -0.3))
    # Specific high-symmetry q points (primitive reciprocal coordinates)
    q_check = {}
    for ql, qv in [("Gamma", [0,0,0]), ("X_prim", [0.5,0,0]), ("M_prim", [0.5,0.5,0]), ("Z_prim", [0,0,0.5])]:
        fq = ph.get_frequencies(qv)
        q_check[ql] = {"min_thz": round(float(np.min(fq)), 3), "low6_thz": [round(float(x), 3) for x in np.sort(fq)[:6]]}
    out[name] = {
        "p_gpa": p_gpa, "a_rel_a": round(a_rel, 4), "n_displacements": len(scells),
        "bz_min_thz": round(bz_min, 3), "bz_max_thz": round(bz_max, 3),
        "n_qpts_with_imag_lt_m0p3": n_imag_q, "total_qpts": int(freqs.shape[0]),
        "q_points": q_check, "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"[MACE-PHONOPY] {name:20s} | n_disp={len(scells):2d} | bz_min={bz_min:+.3f} THz | imag_q={n_imag_q}/{freqs.shape[0]} ({out[name]['elapsed_s']}s)", flush=True)

(OUT_DIR / "audit_mace_phonons.json").write_text(json.dumps(out, indent=2))
print("DONE MACE PHONONS:", json.dumps(out, indent=2), flush=True)
'''


def main() -> None:
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    remote = OUT_LOCAL / "_run_audit_mace_ph.py"
    remote.write_text(REMOTE_TEMPLATE)

    sess_name = f"sc-aud-mph-{int(time.time()) % 10000}"
    print("Arming OS-level 18-min systemd killswitch for MACE-MP-0 2x2x1 Full-BZ Phonons...", flush=True)
    with ColabSessionGuard(session=sess_name, gpu="T4", fallback_gpus=("L4",), alloc_timeout_s=90, ttl_minutes=18) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        time.sleep(6)
        res = cb.exec_file(remote, timeout_s=900, stream=True)
        cb.download("/content/p10_mace_ph/audit_mace_phonons.json", OUT_LOCAL / "audit_mace_phonons.json")
        if res.returncode != 0:
            raise RuntimeError(f"MACE phonon job failed (rc={res.returncode})")

    remote.unlink(missing_ok=True)
    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)


if __name__ == "__main__":
    main()
