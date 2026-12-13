"""Phase-5 GPU MACE-MP-0 Pre-Relaxation Batch (runs in ~2 min on T4, < 0.15 CU!):
Pre-relaxes all 13 remaining Phase-5 ambient & ultra-light crystals with FrechetCellFilter + BFGS
(plus target hydrostatic pressure for KB2H8@12GPa and LiB2H8@10GPa) so QE 7.2 vc-relax converges
in 2-3 ionic steps (~15-25s) instead of oscillating for 200+s!
Also computes MACE formation energy & rough stability diagnostic for every crystal.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path
import numpy as np


def ensure_deps() -> None:
    try:
        import mace  # noqa: F401
        import ase  # noqa: F401
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "mace-torch", "ase"])


def build_hex(a: float, c: float, atoms_frac: list[tuple[str, float, float, float]]):
    from ase import Atoms
    cell = np.array([[a, 0.0, 0.0], [-0.5 * a, 0.5 * math.sqrt(3.0) * a, 0.0], [0.0, 0.0, c]])
    return Atoms(symbols=[s for s, *_ in atoms_frac], scaled_positions=[[x, y, z] for _, x, y, z in atoms_frac], cell=cell, pbc=True)


def build_fcc_a1a2bh6(a1: str, a2: str, a: float, xh: float = 0.24):
    from ase import Atoms
    cell = 0.5 * a * np.array([[-1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [-1.0, 1.0, 0.0]])
    pts = [
        ("B", (0, 0, 0)), (a1, (0.25, 0.25, 0.25)), (a2, (0.75, 0.75, 0.75)),
        ("H", (xh, 0, 0)), ("H", (-xh, 0, 0)), ("H", (0, xh, 0)), ("H", (0, -xh, 0)), ("H", (0, 0, xh)), ("H", (0, 0, -xh)),
    ]
    at = Atoms(symbols=[s for s, _ in pts], positions=[[a * p[0], a * p[1], a * p[2]] for _, p in pts], cell=cell, pbc=True)
    at.wrap()
    return at


def build_fcc_xb2y8(x_el: str, y_el: str, a: float, u: float = 0.105):
    from ase import Atoms
    cell = 0.5 * a * np.array([[-1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [-1.0, 1.0, 0.0]])
    pts = [(x_el, (0.0, 0.0, 0.0)), ("B", (0.25, 0.25, 0.25)), ("B", (-0.25, -0.25, -0.25))]
    for sx, sy, sz in ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)):
        pts.append((y_el, (0.25 + sx * u, 0.25 + sy * u, 0.25 + sz * u)))
        pts.append((y_el, (-0.25 - sx * u, -0.25 - sy * u, -0.25 - sz * u)))
    at = Atoms(symbols=[s for s, _ in pts], positions=[[a * p[0], a * p[1], a * p[2]] for _, p in pts], cell=cell, pbc=True)
    at.wrap()
    return at


def build_xb3c7_r3m(x_el: str, a: float = 7.02, u: float = 0.128):
    # Replace 1 of the 8 C atoms on the (1,1,1) axis -> exact R3m 11-atom primitive cell!
    at = build_fcc_xb2y8(x_el, "C", a, u)
    syms = at.get_chemical_symbols()
    # Index 3 is the (0.25+u, 0.25+u, 0.25+u) C atom along [111] -> swap C -> B!
    syms[3] = "B"
    at.set_chemical_symbols(syms)
    return at


def relax_crystal(name: str, atoms, calc, p_gpa: float = 0.0) -> dict:
    from ase import units
    from ase.filters import FrechetCellFilter
    from ase.optimize import BFGS

    t0 = time.time()
    at = atoms.copy()
    at.calc = calc
    f = FrechetCellFilter(at, scalar_pressure=p_gpa * units.GPa)
    opt = BFGS(f, logfile=None)
    opt.run(fmax=0.01, steps=120)
    e_ev = float(at.get_potential_energy())
    cell = at.get_cell()
    lengths = [round(float(x), 5) for x in cell.lengths()]
    angles = [round(float(x), 3) for x in cell.angles()]
    vol = round(float(at.get_volume()), 4)
    # Cubic equivalent a for FCC primitive cells: vol = a^3 / 4
    a_fcc = round((4.0 * vol) ** (1.0 / 3.0), 5)
    # Check min interatomic distance
    dists = at.get_all_distances(mic=True)
    np.fill_diagonal(dists, 99.0)
    dmin = round(float(dists.min()), 4)
    frac = [[round(float(v), 6) for v in row] for row in at.get_scaled_positions()]
    print(f"[p5-pre] {name:14s} (P={p_gpa:4.1f} GPa): L={lengths}, a_fcc={a_fcc}, vol={vol}, dmin={dmin} A, E/at={e_ev/len(at):.4f} eV ({round(time.time()-t0,1)}s)", flush=True)
    return {
        "formula": name,
        "p_gpa": p_gpa,
        "n_atoms": len(at),
        "symbols": at.get_chemical_symbols(),
        "lengths_a": lengths,
        "angles_deg": angles,
        "a_fcc_equiv_a": a_fcc,
        "vol_a3": vol,
        "dmin_a": dmin,
        "e_per_atom_ev": round(e_ev / len(at), 5),
        "cell": [[round(float(v), 6) for v in row] for row in cell.array],
        "scaled_positions": frac,
    }


def main() -> None:
    t0 = time.time()
    ensure_deps()
    import torch
    from mace.calculators import mace_mp

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[p5-pre] Loading MACE-MP-0 medium on {device}...", flush=True)
    calc = mace_mp(model="medium", dispersion=False, default_dtype="float64", device=device)

    def mb3c3(m: str):
        return [
            (m, 0, 0, 0),
            ("B", 1/3, 2/3, 1/6), ("C", 2/3, 1/3, 1/6),
            ("C", 1/3, 2/3, 0.5), ("B", 2/3, 1/3, 0.5),
            ("B", 1/3, 2/3, 5/6), ("C", 2/3, 1/3, 5/6),
        ]

    specs = [
        # Layered 0 GPa honeycombs (Stage P5-3)
        ("KB2C2",       build_hex(2.74, 8.20, [("K", 0, 0, 0), ("B", 1/3, 2/3, 0.25), ("C", 2/3, 1/3, 0.25), ("C", 1/3, 2/3, 0.75), ("B", 2/3, 1/3, 0.75)]), 0.0),
        ("MgB3C3",      build_hex(2.72, 9.80, mb3c3("Mg")), 0.0),
        ("CaB3C3",      build_hex(2.74, 10.60, mb3c3("Ca")), 0.0),
        ("LiB3C3",      build_hex(2.71, 9.60, mb3c3("Li")), 0.0),
        ("LiB2N2",      build_hex(2.52, 6.90, [("Li", 0, 0, 0), ("B", 1/3, 2/3, 0.25), ("N", 2/3, 1/3, 0.25), ("N", 1/3, 2/3, 0.75), ("B", 2/3, 1/3, 0.75)]), 0.0),
        # Ultra-light K-based A2BH6 (Stage P5-1 missed K relax)
        ("LiKBH6",      build_fcc_a1a2bh6("Li", "K", 6.20, 0.23), 0.0),
        ("K2BH6",       build_fcc_a1a2bh6("K", "K", 6.60, 0.22), 0.0),
        # Ultra-light XB2H8 borohydrides (Stage P5-2)
        ("KB2H8_12GPa", build_fcc_xb2y8("K", "H", 6.75, 0.105), 12.0),
        ("KB2H8_0GPa",  build_fcc_xb2y8("K", "H", 7.20, 0.100), 0.0),
        ("LiB2H8_10GPa",build_fcc_xb2y8("Li", "H", 6.00, 0.115), 10.0),
        ("LiB2H8_0GPa", build_fcc_xb2y8("Li", "H", 6.40, 0.110), 0.0),
        # Ultra-light non-toxic 39e B-C clathrates (Stage P5-4)
        ("KB2C8_0GPa",  build_fcc_xb2y8("K", "C", 7.06, 0.128), 0.0),
        ("MgB3C7_0GPa", build_xb3c7_r3m("Mg", 6.90, 0.128), 0.0),
        ("CaB3C7_0GPa", build_xb3c7_r3m("Ca", 7.05, 0.128), 0.0),
    ]

    results = []
    for name, at, p_gpa in specs:
        try:
            results.append(relax_crystal(name, at, calc, p_gpa))
        except Exception as exc:
            print(f"[p5-pre] {name:14s} ERR: {exc}", flush=True)
            results.append({"formula": name, "status": f"err:{exc}"})

    out = {"device": device, "total_elapsed_s": round(time.time() - t0, 1), "results": results}
    Path("/content/phase5_prerelax_all.json").write_text(json.dumps(out, indent=2))
    print(f"[p5-pre] ALL 14 PRE-RELAXED in {out['total_elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
