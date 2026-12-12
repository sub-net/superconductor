"""Round-5 crystal generator: 18 frontier crystals across two 2025-2026 covalent families:
1. Fm-3m B-C-N clathrates (XB3C6N & XB4C5N, 39 e-/cage with ultra-strong B-N bonds, 11 atoms/prim cell).
2. Fm-3m UB12-type dodecaboride superatoms (XB12, 13 atoms/prim cell: ZrB12 ctrl, CsB12 42 K, Rb/K/Ba/Sr/Tl/In/Pb/LaB12).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from scripts.export_round2_batch import write_general_cif
from scripts.export_round3_batch import _conv_to_fcc_prim, build_fm3m_cage

OUT_DIR = Path("results/round5_batch")


def build_fm3m_bcn(guest: str, a: float, extra_b: int = 1, n_count: int = 1):
    """Build 11-atom FCC primitive Fm-3m-derived X B_{2+extra_b} C_{8-extra_b-n_count} N_{n_count}."""
    cell, atoms = build_fm3m_cage(guest, a, extra_b_on_c=extra_b)
    # Replace last n_count C atoms on 32f with N
    new_atoms = list(atoms)
    replaced = 0
    for idx in range(len(new_atoms) - 1, 2, -1):
        if new_atoms[idx][0] == "C" and replaced < n_count:
            new_atoms[idx] = ("N", new_atoms[idx][1])
            replaced += 1
    return cell, new_atoms


def build_xb12_primitive(guest: str, a: float):
    """Build exact 13-atom FCC primitive cell of Fm-3m UB12-type dodecaboride XB12 (#225).

    X at 4a (0,0,0); 12 B atoms at 48i (1/2, +/-u, +/-u) and permutations with u = 1/6 = 0.1667.
    Verified distances at a=7.48 A: d(B-B) = sqrt(2)*(0.5 - 2u)*a = 1.763 A, d(X-B) = 2.788 A.
    """
    h = 0.5 * a
    cell = ((0.0, h, h), (h, 0.0, h), (h, h, 0.0))
    u = 0.1667
    atoms: list[tuple[str, tuple[float, float, float]]] = [
        (guest, _conv_to_fcc_prim(0.0, 0.0, 0.0)),
    ]
    # 12 symmetry-distinct 48i boron coordinates in the primitive FCC basis (centered on (0.5, 0.5, 0.5) cuboctahedron):
    b_conv = []
    for s1 in (-1, 1):
        for s2 in (-1, 1):
            b_conv.append((0.5, s1 * u, s2 * u))
            b_conv.append((s1 * u, 0.5, s2 * u))
            b_conv.append((s1 * u, s2 * u, 0.5))
    for cx, cy, cz in b_conv:
        atoms.append(("B", _conv_to_fcc_prim(cx, cy, cz)))
    return cell, atoms


def export_round5() -> list[dict]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    specs = []

    # 1. B-C-N 39-electron Fm-3m clathrates (8 crystals)
    for name, g, a, eb, nc in [
        ("KB3C6N",  "K",  7.00, 1, 1),
        ("RbB3C6N", "Rb", 7.06, 1, 1),
        ("TlB3C6N", "Tl", 7.02, 1, 1),
        ("InB3C6N", "In", 6.98, 1, 1),
        ("NaB3C6N", "Na", 6.92, 1, 1),
        ("PbB4C5N", "Pb", 7.06, 2, 1),
        ("SnB4C5N", "Sn", 7.02, 2, 1),
        ("SrB4C5N", "Sr", 7.04, 2, 1),
    ]:
        cell, atoms = build_fm3m_bcn(g, a, extra_b=eb, n_count=nc)
        specs.append((name, "Round5_BCN_Clathrate", cell, atoms))

    # 2. Fm-3m UB12-type dodecaboride superatoms (10 crystals)
    for name, g, a in [
        ("ZrB12", "Zr", 7.408),  # Exp 6 K control!
        ("CsB12", "Cs", 7.68),   # 42 K 2025-2026 benchmark!
        ("RbB12", "Rb", 7.60),
        ("KB12",  "K",  7.52),
        ("BaB12", "Ba", 7.62),
        ("SrB12", "Sr", 7.54),
        ("CaB12", "Ca", 7.46),
        ("TlB12", "Tl", 7.58),
        ("InB12", "In", 7.52),
        ("PbB12", "Pb", 7.60),
    ]:
        cell, atoms = build_xb12_primitive(g, a)
        specs.append((name, "Round5_XB12_Superatom", cell, atoms))

    manifest = []
    for name, fam, cell, atoms in specs:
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
        print(f"  {name:10s} | {fam:24s} | N={len(atoms):2d} | d_min={d_min:.3f} A")

    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Exported {len(manifest)} Round-5 CIFs to {OUT_DIR}")
    return manifest


if __name__ == "__main__":
    export_round5()
