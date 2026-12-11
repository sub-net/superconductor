"""Round-2 crystal generator: 26 ambient-pressure high-omega_log & Van-Hove-engineered candidates.

Three physically grounded covalent frontiers:
1. Hole-doped B-C & B-C-N sodalite clathrates (targeting the giant QE 7.6 DOS peak at delta_e = -1 to -3 e-/cell).
2. Covalently bonded Fm-3m / F-43m MB2H8 & mixed MBCH8 tetrahedral frameworks (arXiv:2401.00088).
3. Layered honeycomb borocarbides (Li0.5BC / NaB2C2 / KB2C2 / MgB2-type sigma-band metals).

Every structure is verified for minimum interatomic distance before export.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from sc_discover.qe_export import B6C6_B_COORDS, B6C6_C_COORDS, min_interatomic_distance

OUT_DIR = Path("results/round2_batch")


def write_general_cif(
    name: str,
    cell: tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]],
    atoms: list[tuple[str, tuple[float, float, float]]],
    out_path: Path,
) -> float:
    """Write triclinic/hexagonal/cubic CIF and verify minimum periodic distance."""
    import numpy as np

    mat = np.array(cell, dtype=float)
    lengths = [float(np.linalg.norm(mat[i])) for i in range(3)]
    def angle(u: np.ndarray, v: np.ndarray) -> float:
        return float(math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))))))))

    alpha = angle(mat[1], mat[2])
    beta = angle(mat[0], mat[2])
    gamma = angle(mat[0], mat[1])

    # Compute exact periodic minimum distance across [-1, 0, 1]^3 images
    fracs = np.array([p for _, p in atoms], dtype=float)
    d_min = float("inf")
    n = len(atoms)
    shifts = np.array([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)], dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            df = fracs[j] - fracs[i]
            df -= np.round(df)
            cart_imgs = (df[None, :] + shifts) @ mat
            d = float(np.min(np.linalg.norm(cart_imgs, axis=1)))
            if d < d_min:
                d_min = d

    if d_min < 0.95:
        raise ValueError(f"Unphysical atom overlap in {name}: d_min={d_min:.3f} A")

    lines = [
        f"data_{name}",
        f"_cell_length_a   {lengths[0]:.5f}",
        f"_cell_length_b   {lengths[1]:.5f}",
        f"_cell_length_c   {lengths[2]:.5f}",
        f"_cell_angle_alpha {alpha:.4f}",
        f"_cell_angle_beta  {beta:.4f}",
        f"_cell_angle_gamma {gamma:.4f}",
        "_symmetry_space_group_name_H-M 'P 1'",
        "loop_",
        "  _atom_site_label",
        "  _atom_site_type_symbol",
        "  _atom_site_fract_x",
        "  _atom_site_fract_y",
        "  _atom_site_fract_z",
    ]
    counts: dict[str, int] = {}
    for sym, (fx, fy, fz) in atoms:
        counts[sym] = counts.get(sym, 0) + 1
        lines.append(f"  {sym}{counts[sym]:<4d} {sym:<3s} {fx % 1.0:10.6f} {fy % 1.0:10.6f} {fz % 1.0:10.6f}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n")
    return d_min


def build_clathrate_variant(
    formula: str,
    x_guest: str,
    y_guest: str,
    a: float,
    b_subs: int = 0,
    n_subs: int = 0,
) -> tuple[tuple[tuple[float, float, float], ...], list[tuple[str, tuple[float, float, float]]]]:
    """Build 14-atom sodalite clathrate with optional C->B hole doping or C->N doping."""
    atoms: list[tuple[str, tuple[float, float, float]]] = [
        (x_guest, (0.0, 0.0, 0.0)),
        (y_guest, (0.5, 0.5, 0.5)),
    ]
    for c in B6C6_B_COORDS:
        atoms.append(("B", c))
    # Replace first b_subs carbon sites symmetrically with B, and next n_subs with N
    for idx, c in enumerate(B6C6_C_COORDS):
        if idx < b_subs:
            atoms.append(("B", c))
        elif idx < b_subs + n_subs:
            atoms.append(("N", c))
        else:
            atoms.append(("C", c))
    cell = ((a, 0.0, 0.0), (0.0, a, 0.0), (0.0, 0.0, a))
    return cell, atoms


def build_m_x2_h8_primitive(
    m_sym: str,
    x1_sym: str,
    x2_sym: str,
    a: float,
) -> tuple[tuple[tuple[float, float, float], ...], list[tuple[str, tuple[float, float, float]]]]:
    """Build FCC primitive cell of Fm-3m / F-43m M(X1H4)(X2H4) (11 atoms/prim cell!).

    Conventional cubic cell has M at (0,0,0), X1 at (1/4,1/4,1/4), X2 at (3/4,3/4,3/4).
    In primitive FCC basis a1=(0,a/2,a/2), a2=(a/2,0,a/2), a3=(a/2,a/2,0):
      conv (cx, cy, cz) -> prim f = (cy+cz-cx, cx+cz-cy, cx+cy-cz)
      Verify:
        (0,0,0) -> (0,0,0)
        (1/4,1/4,1/4) -> (1/4,1/4,1/4)
        (3/4,3/4,3/4) -> (3/4,3/4,3/4)
    Tetrahedral H around X1 (B-H ~ 1.21 A -> u1 = 1.21 / (sqrt(3)*a))
    and around X2 (B-H ~ 1.21 A or C-H ~ 1.10 A -> u2 = d / (sqrt(3)*a)).
    """
    def conv_to_prim(cx: float, cy: float, cz: float) -> tuple[float, float, float]:
        return (cy + cz - cx, cx + cz - cy, cx + cy - cz)

    d1 = 1.21 if x1_sym == "B" else 1.10
    d2 = 1.21 if x2_sym == "B" else 1.10
    u1 = d1 / (math.sqrt(3.0) * a)
    u2 = d2 / (math.sqrt(3.0) * a)

    atoms: list[tuple[str, tuple[float, float, float]]] = [
        (m_sym, conv_to_prim(0.0, 0.0, 0.0)),
        (x1_sym, conv_to_prim(0.25, 0.25, 0.25)),
        (x2_sym, conv_to_prim(0.75, 0.75, 0.75)),
    ]
    # Even-parity tetrahedral offsets around X1 (point away from M at (0,0,0)!)
    tet_even = [(+1, +1, -1), (+1, -1, +1), (-1, +1, +1), (-1, -1, -1)]
    # Opposite-parity tetrahedral offsets around X2 (inverted center)
    tet_odd = [(-1, -1, +1), (-1, +1, -1), (+1, -1, -1), (+1, +1, +1)]
    for sx, sy, sz in tet_even:
        atoms.append(("H", conv_to_prim(0.25 + sx * u1, 0.25 + sy * u1, 0.25 + sz * u1)))
    for sx, sy, sz in tet_odd:
        atoms.append(("H", conv_to_prim(0.75 + sx * u2, 0.75 + sy * u2, 0.75 + sz * u2)))

    h = 0.5 * a
    cell = ((0.0, h, h), (h, 0.0, h), (h, h, 0.0))
    return cell, atoms


def build_layered_borocarbide(
    m1_sym: str,
    m2_sym: str | None,
    a: float,
    c: float,
    half_filled: bool = True,
) -> tuple[tuple[tuple[float, float, float], ...], list[tuple[str, tuple[float, float, float]]]]:
    """Build layered hexagonal honeycomb borocarbide (MgB2 / Li0.5BC prototype).

    Uses 2-layer c-stacked honeycomb B-C sheets (z=0.25 and z=0.75, staggered B over C).
    - half_filled=True (M B2 C2, 5 atoms/cell): 1 metal at (0,0,0), 1 vacant interlayer at (0,0,0.5) -> hole-doped Li0.5BC!
    - half_filled=False (M1 M2 B2 C2, 6 atoms/cell): M1 at (0,0,0), M2 at (0,0,0.5) -> e.g. LiMgB2C2!
    """
    cell = (
        (a, 0.0, 0.0),
        (-0.5 * a, 0.5 * math.sqrt(3.0) * a, 0.0),
        (0.0, 0.0, c),
    )
    atoms: list[tuple[str, tuple[float, float, float]]] = [
        (m1_sym, (0.0, 0.0, 0.0)),
        ("B", (1.0 / 3.0, 2.0 / 3.0, 0.25)),
        ("C", (2.0 / 3.0, 1.0 / 3.0, 0.25)),
        ("C", (1.0 / 3.0, 2.0 / 3.0, 0.75)),
        ("B", (2.0 / 3.0, 1.0 / 3.0, 0.75)),
    ]
    if not half_filled and m2_sym is not None:
        atoms.append((m2_sym, (0.0, 0.0, 0.5)))
    return cell, atoms


def export_round2() -> list[dict]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    specs: list[tuple[str, str, tuple, list]] = []

    # --- Frontier 1: Deep hole-doped B-C & B-C-N sodalite clathrates (12 crystals) ---
    clathrate_defs = [
        # +1.0 alkali guests (delta_e = -1 vs NaSrB6C6 -> DOS ~ 3.64!)
        ("NaB3C3",    "Na", "Na", 4.78, 0, 0),
        ("KB3C3",     "K",  "K",  4.94, 0, 0),
        ("RbB3C3",    "Rb", "Rb", 5.04, 0, 0),
        ("CsB3C3",    "Cs", "Cs", 5.14, 0, 0),
        # Cage-substituted B-rich clathrates (delta_e = -1 to -3!)
        ("CaB4C2",    "Ca", "Ca", 4.86, 2, 0),  # delta_e = -1 (2e- below CaB3C3)
        ("SrB4C2",    "Sr", "Sr", 4.96, 2, 0),  # delta_e = -1
        ("BaB4C2",    "Ba", "Ba", 5.04, 2, 0),  # delta_e = -1
        ("NaSrB7C5",  "Na", "Sr", 4.86, 1, 0),  # delta_e = -1
        ("KCaB7C5",   "K",  "Ca", 4.89, 1, 0),  # delta_e = -1
        ("NaCaB7C5",  "Na", "Ca", 4.81, 1, 0),  # delta_e = -1
        ("NaSrB8C4",  "Na", "Sr", 4.88, 2, 0),  # delta_e = -2
        ("KB4C2",     "K",  "K",  4.98, 2, 0),  # delta_e = -3 (near DOS peak!)
        # B-C-N substituted clathrates
        ("SrB4CN",    "Sr", "Sr", 4.94, 2, 2),  # isoelectronic B-C-N
        ("NaSrB7C4N", "Na", "Sr", 4.85, 1, 1),  # B-C-N +1.5 guest
    ]
    for name, x, y, a, bs, ns in clathrate_defs:
        cell, atoms = build_clathrate_variant(name, x, y, a, b_subs=bs, n_subs=ns)
        specs.append((name, "Frontier1_HoleDoped_Clathrate", cell, atoms))

    # --- Frontier 2: Covalently bonded Fm-3m/F-43m MB2H8 & mixed MBCH8 (8 crystals) ---
    # Lattice parameters from arXiv:2401.00088 (~6.5-7.4 A at 0 GPa)
    hydride_cage_defs = [
        ("KB2H8",   "K",  "B", "B", 6.85),
        ("RbB2H8",  "Rb", "B", "B", 7.05),
        ("CsB2H8",  "Cs", "B", "B", 7.25),
        ("KBCH8",   "K",  "B", "C", 6.75),
        ("RbBCH8",  "Rb", "B", "C", 6.95),
        ("CsBCH8",  "Cs", "B", "C", 7.15),
        ("SrBCH8",  "Sr", "B", "C", 6.85),
        ("BaBCH8",  "Ba", "B", "C", 7.05),
    ]
    for name, m, x1, x2, a in hydride_cage_defs:
        cell, atoms = build_m_x2_h8_primitive(m, x1, x2, a)
        specs.append((name, "Frontier2_Covalent_MBXH8", cell, atoms))

    # --- Frontier 3: Layered honeycomb borocarbides (MgB2 / Li0.5BC analogues, 6 crystals) ---
    layered_defs = [
        ("LiB2C2",     "Li", None, 2.75, 6.80, True),   # ordered Li0.5BC (famous 65-100 K!)
        ("NaB2C2",     "Na", None, 2.78, 7.60, True),   # ordered Na0.5BC
        ("KB2C2",      "K",  None, 2.80, 8.40, True),   # ordered K0.5BC
        ("LiMgB2C2",   "Li", "Mg", 2.78, 7.10, False),  # hole-doped MgBC / LiBC hybrid!
        ("NaMgB2C2",   "Na", "Mg", 2.80, 7.60, False),
        ("LiCaB2C2",   "Li", "Ca", 2.84, 7.80, False),
    ]
    for name, m1, m2, a, c, hf in layered_defs:
        cell, atoms = build_layered_borocarbide(m1, m2, a, c, half_filled=hf)
        specs.append((name, "Frontier3_Layered_Borocarbide", cell, atoms))

    manifest = []
    for name, family, cell, atoms in specs:
        cif_path = OUT_DIR / f"{name}.cif"
        d_min = write_general_cif(name, cell, atoms, cif_path)
        manifest.append(
            {
                "formula": name,
                "family": family,
                "n_atoms": len(atoms),
                "min_dist_init": round(d_min, 4),
                "cif_file": cif_path.name,
            }
        )
        print(f"  {name:12s} | {family:30s} | N={len(atoms):2d} | d_min={d_min:.3f} A")

    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Exported {len(manifest)} Round-2 CIFs to {OUT_DIR}")
    return manifest


if __name__ == "__main__":
    export_round2()
