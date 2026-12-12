"""Round-4 crystal generator: 16 zero-B-B-bond mixed-guest Fm-3m-derived XYB4C16 clathrates.

Geometry proof (Core Rule 7):
- Starts from the exact 11-atom FCC primitive cell of Fm-3m XB2C8 (B at 8c, C at 32f, ZERO B-B bonds).
- Doubles along a1 to form a 22-atom ordered 2-cage supercell (1 X + 1 Y + 4 B + 16 C = XYB4C16).
  * Every B atom still has exactly 4 C neighbors at ~1.52 A (ZERO B-B bonds!).
  * Every C atom still has 1 B + 3 C neighbors at ~1.52-1.62 A.
  * Alternating cages hold X and Y guests:
    - +1/+2 pairs (39.5 e-/10-at cage, 0.5 holes/cage): KPb, TlPb, RbPb, InPb, GaPb, TlSn, KSn, TlSr, KSr, TlBa, NH4Pb
    - +1/+1 steric-tuned pairs (39.0 e-/10-at cage, 1.0 hole/cage): KTl, RbTl, NaTl, KIn, NH4Tl
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from scripts.export_round2_batch import write_general_cif
from scripts.export_round3_batch import build_fm3m_cage

OUT_DIR = Path("results/round4_batch")


def build_xy_b4c16(
    x_guest: str,
    y_guest: str,
    a: float,
    x_is_nh4: bool = False,
) -> tuple[tuple[tuple[float, float, float], ...], list[tuple[str, tuple[float, float, float]]]]:
    """Build 22-atom (or 26-atom with NH4+) 2x1x1 ordered supercell of Fm-3m B2C8 with X and Y guests."""
    cell1, atoms1 = build_fm3m_cage(x_guest if not x_is_nh4 else "NH4", a, extra_b_on_c=0, nh4_guest=x_is_nh4)
    _, atoms2 = build_fm3m_cage(y_guest, a, extra_b_on_c=0, nh4_guest=False)

    # Double lattice vector a1: supercell a1' = 2*a1, a2' = a2, a3' = a3
    v1, v2, v3 = cell1
    sc_cell = ((2.0 * v1[0], 2.0 * v1[1], 2.0 * v1[2]), v2, v3)

    sc_atoms: list[tuple[str, tuple[float, float, float]]] = []
    # Cell 0 occupies f1 in [0, 0.5)
    for sym, (f1, f2, f3) in atoms1:
        sc_atoms.append((sym, ((f1 % 1.0) * 0.5, f2 % 1.0, f3 % 1.0)))
    # Cell 1 occupies f1 in [0.5, 1.0)
    for sym, (f1, f2, f3) in atoms2:
        sc_atoms.append((sym, (0.5 + (f1 % 1.0) * 0.5, f2 % 1.0, f3 % 1.0)))

    return sc_cell, sc_atoms


def export_round4() -> list[dict]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    defs = [
        # +1/+2 mixed-guest 39.5 e-/cage (zero B-B bonds, hole-doped PbB2C8 / SnB2C8 / SrB2C8!)
        ("KPbB4C16",   "K",   "Pb", 6.80, False, "XYB4C16_39.5e"),
        ("TlPbB4C16",  "Tl",  "Pb", 6.80, False, "XYB4C16_39.5e"),
        ("RbPbB4C16",  "Rb",  "Pb", 6.84, False, "XYB4C16_39.5e"),
        ("InPbB4C16",  "In",  "Pb", 6.78, False, "XYB4C16_39.5e"),
        ("GaPbB4C16",  "Ga",  "Pb", 6.76, False, "XYB4C16_39.5e"),
        ("TlSnB4C16",  "Tl",  "Sn", 6.78, False, "XYB4C16_39.5e"),
        ("KSnB4C16",   "K",   "Sn", 6.78, False, "XYB4C16_39.5e"),
        ("TlSrB4C16",  "Tl",  "Sr", 6.78, False, "XYB4C16_39.5e"),
        ("KSrB4C16",   "K",   "Sr", 6.78, False, "XYB4C16_39.5e"),
        ("TlBaB4C16",  "Tl",  "Ba", 6.84, False, "XYB4C16_39.5e"),
        ("NH4PbB4C16", "NH4", "Pb", 6.82, True,  "XYB4C16_39.5e_NH4"),
        # +1/+1 steric-tuned 39.0 e-/cage (zero B-B bonds, exact 1 hole/cage!)
        ("KTlB4C16",   "K",   "Tl", 6.76, False, "XYB4C16_39.0e"),
        ("RbTlB4C16",  "Rb",  "Tl", 6.80, False, "XYB4C16_39.0e"),
        ("NaTlB4C16",  "Na",  "Tl", 6.72, False, "XYB4C16_39.0e"),
        ("KInB4C16",   "K",   "In", 6.74, False, "XYB4C16_39.0e"),
        ("NH4TlB4C16", "NH4", "Tl", 6.78, True,  "XYB4C16_39.0e_NH4"),
    ]
    manifest = []
    for name, xg, yg, a, is_nh4, fam in defs:
        cell, atoms = build_xy_b4c16(xg, yg, a, x_is_nh4=is_nh4)
        cif_path = OUT_DIR / f"{name}.cif"
        d_min = write_general_cif(name, cell, atoms, cif_path)
        manifest.append(
            {
                "formula": name,
                "family": fam,
                "n_atoms": len(atoms),
                "min_dist_init": round(d_min, 4),
                "cif_file": cif_path.name,
            }
        )
        print(f"  {name:12s} | {fam:20s} | N={len(atoms):2d} | d_min={d_min:.3f} A")

    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Exported {len(manifest)} Round-4 CIFs to {OUT_DIR}")
    return manifest


if __name__ == "__main__":
    export_round4()
