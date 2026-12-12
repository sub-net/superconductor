"""Round-3 crystal generator: Fm-3m LaH10-type XB2C8 / XB3C7 / BiB4C6 and NH4+-guest clathrates.

Geometry proofs (Core Rule 7):
1. Fm-3m XB2C8 (11 atoms per FCC primitive cell, space group #225):
   - Conventional cubic cell a ~ 6.75 A, FCC primitive vectors (0,a/2,a/2), (a/2,0,a/2), (a/2,a/2,0).
   - Guest X at 4a (0,0,0) (1 atom/prim cell)
   - B at 8c (1/4,1/4,1/4) and (3/4,3/4,3/4) (2 atoms/prim cell)
   - C at 32f (u,u,u) & 7 tetrahedral/inverted images around (1/4,1/4,1/4) and (3/4,3/4,3/4), u = 0.380:
     * d(B-C) = sqrt(3)*(u - 0.25)*a = 1.52 A (exact sp3 B-C)
     * d(C-C) = (1 - 2*u)*a = 1.62 A (exact sp3 C-C)
     * d(X-C) = sqrt((u-0.5)^2 + (u-0.5)^2 + u^2)*a = 2.81 A (exact 32-atom cage radius!)
2. Novel XB3C7 (11 atoms/prim cell): substitute 1 of the 8 32f C atoms -> B (3 B + 7 C per cage).
3. Novel BiB4C6 (11 atoms/prim cell): substitute 2 opposite 32f C atoms -> B (4 B + 6 C per cage).
4. Molecular NH4+ guest clathrates:
   - (NH4)B2C8 (15 atoms/prim cell): tetrahedral NH4+ (N at (0,0,0), 4 H at d(N-H)=1.03 A) inside Fm-3m B2C8!
   - (NH4)YB6C6 (18 atoms/cell): NH4+ at (0,0,0) + Y2+ at (1/2,1/2,1/2) inside Pm-3 B6C6!
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from scripts.export_round2_batch import write_general_cif
from sc_discover.qe_export import B6C6_B_COORDS, B6C6_C_COORDS

OUT_DIR = Path("results/round3_batch")


def _conv_to_fcc_prim(cx: float, cy: float, cz: float) -> tuple[float, float, float]:
    return (cy + cz - cx, cx + cz - cy, cx + cy - cz)


def build_fm3m_cage(
    guest: str,
    a: float,
    extra_b_on_c: int = 0,
    nh4_guest: bool = False,
) -> tuple[tuple[tuple[float, float, float], ...], list[tuple[str, tuple[float, float, float]]]]:
    """Build 11-atom (or 15-atom for NH4+) FCC primitive cell of Fm-3m X B_{2+k} C_{8-k}."""
    h = 0.5 * a
    cell = ((0.0, h, h), (h, 0.0, h), (h, h, 0.0))

    atoms: list[tuple[str, tuple[float, float, float]]] = []
    if nh4_guest:
        atoms.append(("N", _conv_to_fcc_prim(0.0, 0.0, 0.0)))
        u_nh = 1.03 / (math.sqrt(3.0) * a)
        for sx, sy, sz in ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)):
            atoms.append(("H", _conv_to_fcc_prim(sx * u_nh, sy * u_nh, sz * u_nh)))
    else:
        atoms.append((guest, _conv_to_fcc_prim(0.0, 0.0, 0.0)))

    # 2 boron atoms at 8c
    atoms.append(("B", _conv_to_fcc_prim(0.25, 0.25, 0.25)))
    atoms.append(("B", _conv_to_fcc_prim(0.75, 0.75, 0.75)))

    # 8 carbon atoms at 32f (4 tetrahedral around (1/4,1/4,1/4) + 4 inverted around (3/4,3/4,3/4))
    du = 0.130  # u = 0.25 + 0.130 = 0.380 -> d(B-C)=1.52 A, d(C-C)=1.62 A at a=6.75 A
    c_conv = [
        (0.25 + du, 0.25 + du, 0.25 + du),
        (0.25 + du, 0.25 - du, 0.25 - du),
        (0.25 - du, 0.25 + du, 0.25 - du),
        (0.25 - du, 0.25 - du, 0.25 + du),
        (0.75 - du, 0.75 - du, 0.75 - du),
        (0.75 - du, 0.75 + du, 0.75 + du),
        (0.75 + du, 0.75 - du, 0.75 + du),
        (0.75 + du, 0.75 + du, 0.75 - du),
    ]
    # Substitute symmetrically opposite 32f sites (idx 0, then idx 4) for XB3C7 / XB4C6
    b_indices = {0} if extra_b_on_c == 1 else ({0, 4} if extra_b_on_c == 2 else set())
    for idx, (cx, cy, cz) in enumerate(c_conv):
        sym = "B" if idx in b_indices else "C"
        atoms.append((sym, _conv_to_fcc_prim(cx, cy, cz)))
    return cell, atoms


def build_nh4_sodalite(y_guest: str, a: float) -> tuple[tuple[tuple[float, float, float], ...], list[tuple[str, tuple[float, float, float]]]]:
    """Build 18-atom (NH4)Y B6 C6 sodalite clathrate (NH4+ at (0,0,0), Y2+ at (1/2,1/2,1/2))."""
    cell = ((a, 0.0, 0.0), (0.0, a, 0.0), (0.0, 0.0, a))
    u_nh = 1.03 / (math.sqrt(3.0) * a)
    atoms: list[tuple[str, tuple[float, float, float]]] = [
        ("N", (0.0, 0.0, 0.0)),
        (y_guest, (0.5, 0.5, 0.5)),
    ]
    for sx, sy, sz in ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)):
        atoms.append(("H", (sx * u_nh, sy * u_nh, sz * u_nh)))
    for c in B6C6_B_COORDS:
        atoms.append(("B", c))
    for c in B6C6_C_COORDS:
        atoms.append(("C", c))
    return cell, atoms


def export_round3() -> list[dict]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    specs: list[tuple[str, str, tuple, list]] = []

    # 1. Fm-3m XB2C8 controls + untested +1 guests (9 crystals)
    xb2c8_defs = [
        ("TlB2C8", "Fm3m_XB2C8_ctrl",  "Tl", 6.76),  # 96 K benchmark!
        ("KB2C8",  "Fm3m_XB2C8_ctrl",  "K",  6.76),  # >77 K benchmark!
        ("RbB2C8", "Fm3m_XB2C8_ctrl",  "Rb", 6.82),
        ("CsB2C8", "Fm3m_XB2C8_ctrl",  "Cs", 6.90),
        ("InB2C8", "Fm3m_XB2C8_ctrl",  "In", 6.72),
        ("GaB2C8", "Fm3m_XB2C8_ctrl",  "Ga", 6.68),
        ("NaB2C8", "Fm3m_XB2C8_novel", "Na", 6.68),
        ("AgB2C8", "Fm3m_XB2C8_novel", "Ag", 6.70),
        ("CuB2C8", "Fm3m_XB2C8_novel", "Cu", 6.64),
    ]
    for name, fam, g, a in xb2c8_defs:
        cell, atoms = build_fm3m_cage(g, a, extra_b_on_c=0)
        specs.append((name, fam, cell, atoms))

    # 2. Novel Fm-3m-derived XB3C7 (1-hole divalent & 2-hole monovalent) + BiB4C6 (10 crystals)
    xb3c7_defs = [
        ("PbB3C7", "Fm3m_XB3C7_1hole", "Pb", 6.82, 1),
        ("SnB3C7", "Fm3m_XB3C7_1hole", "Sn", 6.78, 1),
        ("SrB3C7", "Fm3m_XB3C7_1hole", "Sr", 6.80, 1),
        ("BaB3C7", "Fm3m_XB3C7_1hole", "Ba", 6.88, 1),
        ("CaB3C7", "Fm3m_XB3C7_1hole", "Ca", 6.72, 1),
        ("TlB3C7", "Fm3m_XB3C7_2hole", "Tl", 6.80, 1),
        ("InB3C7", "Fm3m_XB3C7_2hole", "In", 6.76, 1),
        ("KB3C7",  "Fm3m_XB3C7_2hole", "K",  6.80, 1),
        ("RbB3C7", "Fm3m_XB3C7_2hole", "Rb", 6.86, 1),
        ("BiB4C6", "Fm3m_XB4C6_1hole", "Bi", 6.86, 2),
    ]
    for name, fam, g, a, k in xb3c7_defs:
        cell, atoms = build_fm3m_cage(g, a, extra_b_on_c=k)
        specs.append((name, fam, cell, atoms))

    # 3. Molecular NH4+ and PH4+ covalent-hydrogen guest clathrates (7 crystals)
    cell_nh4_b2c8, atoms_nh4_b2c8 = build_fm3m_cage("NH4", 6.78, extra_b_on_c=0, nh4_guest=True)
    specs.append(("NH4B2C8", "NH4_Fm3m_PRB2025", cell_nh4_b2c8, atoms_nh4_b2c8))

    cell_nh4_b3c7, atoms_nh4_b3c7 = build_fm3m_cage("NH4", 6.82, extra_b_on_c=1, nh4_guest=True)
    specs.append(("NH4B3C7", "NH4_Fm3m_novel", cell_nh4_b3c7, atoms_nh4_b3c7))

    # Novel PH4+ (phosphonium +1 tetrahedral cation, d(P-H)=1.42 A, p-orbital guest!) inside Fm-3m B2C8
    h_ph4 = 0.5 * 6.86
    cell_ph4 = ((0.0, h_ph4, h_ph4), (h_ph4, 0.0, h_ph4), (h_ph4, h_ph4, 0.0))
    _, base_b2c8 = build_fm3m_cage("K", 6.86, extra_b_on_c=0)
    u_ph = 1.42 / (math.sqrt(3.0) * 6.86)
    atoms_ph4 = [("P", _conv_to_fcc_prim(0.0, 0.0, 0.0))]
    for sx, sy, sz in ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)):
        atoms_ph4.append(("H", _conv_to_fcc_prim(sx * u_ph, sy * u_ph, sz * u_ph)))
    atoms_ph4.extend(base_b2c8[1:])
    specs.append(("PH4B2C8", "PH4_Fm3m_novel", cell_ph4, atoms_ph4))

    for y, a in [("Sr", 4.98), ("Ca", 4.90), ("Ba", 5.06), ("Pb", 5.02)]:
        cell, atoms = build_nh4_sodalite(y, a)
        specs.append((f"NH4{y}B6C6", "NH4_Sodalite_B6C6", cell, atoms))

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
        print(f"  {name:12s} | {fam:20s} | N={len(atoms):2d} | d_min={d_min:.3f} A")

    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Exported {len(manifest)} Round-3 CIFs to {OUT_DIR}")
    return manifest


if __name__ == "__main__":
    export_round3()
