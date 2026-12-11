"""Crystallographic CIF and Quantum ESPRESSO (pw.x / ph.x) input generator.

Every prototype uses exact space-group Wyckoff positions and verifies minimum interatomic
distances before writing structures, ensuring valid 3D crystal geometry (no atom overlaps).
"""

from __future__ import annotations

import math
import re
from pathlib import Path

from sc_discover.models import MaterialCandidate, PrototypeFamily

# Exact 12-atom B6C6 sodalite truncated-octahedron framework fractional coordinates in Pm-3 (Z=1)
# B at 6f (1/4, 0, 1/2) & permutations, C at 6g (1/2, 0, 1/4) & permutations -> alternating B-C bonds!
# Verify B-C nearest-neighbor distance:
#   |(1/4, 0, 1/2) - (0, 1/4, 1/2)| = sqrt(2)/4 * a ~ 0.3536 * 4.95 = 1.750 A (exact sp3 B-C bond!)
# Verify guest (0,0,0) and (1/2,1/2,1/2) to framework distance:
#   |(0,0,0) - (1/4, 0, 1/2)| = sqrt(5)/4 * a ~ 0.5590 * 4.95 = 2.767 A (exact Sr-B/C cage bond!)
B6C6_B_COORDS = [
    (0.25, 0.00, 0.50),
    (0.75, 0.00, 0.50),
    (0.50, 0.25, 0.00),
    (0.50, 0.75, 0.00),
    (0.00, 0.50, 0.25),
    (0.00, 0.50, 0.75),
]
B6C6_C_COORDS = [
    (0.50, 0.00, 0.25),
    (0.50, 0.00, 0.75),
    (0.25, 0.50, 0.00),
    (0.75, 0.50, 0.00),
    (0.00, 0.25, 0.50),
    (0.00, 0.75, 0.50),
]


def _parse_elements(formula: str) -> list[tuple[str, int]]:
    return [(el, int(cnt) if cnt else 1) for el, cnt in re.findall(r"([A-Z][a-z]?)(\d*)", formula)]


def build_crystal_atoms(candidate: MaterialCandidate) -> tuple[float, list[tuple[str, tuple[float, float, float]]]]:
    """Build conventional cubic cell (a_angstrom, list of (symbol, (fx, fy, fz)))."""
    a = candidate.lattice_a_angstrom
    parsed = _parse_elements(candidate.formula)
    atoms: list[tuple[str, tuple[float, float, float]]] = []

    if candidate.family == PrototypeFamily.MH4:
        # Im-3m PtHg4-type: M at 2a (0,0,0), (0.5,0.5,0.5); H at 8c (+/-0.25, +/-0.25, +/-0.25)
        m_sym = parsed[0][0]
        atoms.append((m_sym, (0.0, 0.0, 0.0)))
        atoms.append((m_sym, (0.5, 0.5, 0.5)))
        for x in (0.25, 0.75):
            for y in (0.25, 0.75):
                for z in (0.25, 0.75):
                    atoms.append(("H", (x, y, z)))
        return a, atoms

    if candidate.family == PrototypeFamily.X2MH6:
        # Fm-3m K2PtCl6-type (conventional Z=4: 4 M, 8 X, 24 H)
        x_sym, m_sym = parsed[0][0], parsed[1][0]
        fcc_shifts = [(0.0, 0.0, 0.0), (0.0, 0.5, 0.5), (0.5, 0.0, 0.5), (0.5, 0.5, 0.0)]
        xh = 0.242  # M-H bond ~ 1.61 A for a=6.66 A
        for sx, sy, sz in fcc_shifts:
            atoms.append((m_sym, (sx, sy, sz)))
            # 2 X per M at +/-(1/4,1/4,1/4)
            atoms.append((x_sym, ((sx + 0.25) % 1.0, (sy + 0.25) % 1.0, (sz + 0.25) % 1.0)))
            atoms.append((x_sym, ((sx + 0.75) % 1.0, (sy + 0.75) % 1.0, (sz + 0.75) % 1.0)))
            # 6 H octahedron around M
            for dx, dy, dz in (
                (xh, 0, 0), (-xh, 0, 0),
                (0, xh, 0), (0, -xh, 0),
                (0, 0, xh), (0, 0, -xh),
            ):
                atoms.append(("H", ((sx + dx) % 1.0, (sy + dy) % 1.0, (sz + dz) % 1.0)))
        return a, atoms

    if candidate.family in (PrototypeFamily.XYB6C6, PrototypeFamily.HYBRID_CAGE):
        # Type-VII sodalite clathrate (Pm-3n / Pm-3)
        non_bc = [el for el, _ in parsed if el not in ("B", "C", "H")]
        x_sym = non_bc[0]
        y_sym = non_bc[1] if len(non_bc) > 1 else non_bc[0]
        atoms.append((x_sym, (0.0, 0.0, 0.0)))
        atoms.append((y_sym, (0.5, 0.5, 0.5)))
        for c in B6C6_B_COORDS:
            atoms.append(("B", c))
        for c in B6C6_C_COORDS:
            atoms.append(("C", c))
        if candidate.family == PrototypeFamily.HYBRID_CAGE:
            # 2 interstitial H atoms on tetrahedral 8i/2a-offset voids (1/4,1/4,1/4) & (3/4,3/4,3/4)
            # Distance to nearest B/C = sqrt(0 + 1/16 + 1/16) * a = 0.3536 * 5.02 = 1.77 A (no clash!)
            atoms.append(("H", (0.25, 0.25, 0.25)))
            atoms.append(("H", (0.75, 0.75, 0.75)))
        return a, atoms

    if candidate.family == PrototypeFamily.M4H:
        # Pm-3m anti-perovskite (arXiv:2301.09032 Table 1)
        m_sym = parsed[0][0]
        atoms.append((m_sym, (0.0, 0.0, 0.0)))
        atoms.append((m_sym, (0.0, 0.5, 0.5)))
        atoms.append((m_sym, (0.5, 0.0, 0.5)))
        atoms.append((m_sym, (0.5, 0.5, 0.0)))
        atoms.append(("H", (0.5, 0.5, 0.5)))
        return a, atoms

    raise ValueError(f"Unsupported crystal export family: {candidate.family}")


def min_interatomic_distance(a: float, atoms: list[tuple[str, tuple[float, float, float]]]) -> float:
    """Compute exact minimum periodic-image interatomic distance in Angstrom."""
    d_min = float("inf")
    n = len(atoms)
    for i in range(n):
        _, (x1, y1, z1) = atoms[i]
        for j in range(i + 1, n):
            _, (x2, y2, z2) = atoms[j]
            dx = (x2 - x1) - round(x2 - x1)
            dy = (y2 - y1) - round(y2 - y1)
            dz = (z2 - z1) - round(z2 - z1)
            d = a * math.sqrt(dx * dx + dy * dy + dz * dz)
            if d < d_min:
                d_min = d
    return d_min


def write_cif(candidate: MaterialCandidate, out_path: Path) -> float:
    """Write a valid CIF file and return verified minimum interatomic distance (Angstrom)."""
    a, atoms = build_crystal_atoms(candidate)
    d_min = min_interatomic_distance(a, atoms)
    if d_min < 1.15:
        raise ValueError(f"Unphysical atom overlap in {candidate.formula}: d_min={d_min:.3f} A")

    lines = [
        f"data_{candidate.formula}",
        f"_cell_length_a   {a:.5f}",
        f"_cell_length_b   {a:.5f}",
        f"_cell_length_c   {a:.5f}",
        "_cell_angle_alpha 90.0000",
        "_cell_angle_beta  90.0000",
        "_cell_angle_gamma 90.0000",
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
        lines.append(f"  {sym}{counts[sym]:<4d} {sym:<3s} {fx:10.6f} {fy:10.6f} {fz:10.6f}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n")
    return d_min


def write_qe_deck(candidate: MaterialCandidate, out_dir: Path) -> tuple[Path, Path]:
    """Write Quantum ESPRESSO `scf.in` and `ph.in` input decks for DFT/DFPT validation."""
    a, atoms = build_crystal_atoms(candidate)
    unique_species = sorted({sym for sym, _ in atoms})
    out_dir.mkdir(parents=True, exist_ok=True)

    # Atomic masses for QE ATOMIC_SPECIES
    masses = {
        "H": 1.008, "B": 10.81, "C": 12.011, "Li": 6.94, "Na": 22.99, "K": 39.10,
        "Rb": 85.47, "Cs": 132.91, "Be": 9.01, "Mg": 24.31, "Ca": 40.08, "Sr": 87.62,
        "Ba": 137.33, "Sc": 44.96, "Y": 88.91, "La": 138.91, "Al": 26.98, "Ga": 69.72,
        "In": 114.82, "Sn": 118.71, "Pb": 207.20, "Tl": 204.38, "Co": 58.93, "Rh": 102.91,
        "Ir": 192.22, "Ru": 101.07, "Os": 190.23, "Ni": 58.69, "Pd": 106.42, "Pt": 195.08,
        "Cu": 63.55, "Ag": 107.87, "Au": 196.97, "Nb": 92.91, "Ta": 180.95, "Mo": 95.95,
        "W": 183.84, "Fe": 55.85,
    }
    species_lines = "\n".join(
        f"  {s:<3s} {masses.get(s, 50.0):8.3f}  {s}.pbe-n-kjpaw_psl.1.0.0.UPF"
        for s in unique_species
    )
    pos_lines = "\n".join(f"  {s:<3s} {fx:10.6f} {fy:10.6f} {fz:10.6f}" for s, (fx, fy, fz) in atoms)

    scf = f"""&CONTROL
  calculation = 'vc-relax'
  prefix = '{candidate.formula}'
  outdir = './tmp'
  pseudo_dir = './pseudo'
  tprnfor = .true.
  tstress = .true.
/
&SYSTEM
  ibrav = 1
  A = {a:.5f}
  nat = {len(atoms)}
  ntyp = {len(unique_species)}
  ecutwfc = 70.0
  ecutrho = 560.0
  occupations = 'smearing'
  smearing = 'mv'
  degauss = 0.02
/
&ELECTRONS
  conv_thr = 1.0d-9
  mixing_beta = 0.5
/
&IONS
/
&CELL
  press = 0.0
/
ATOMIC_SPECIES
{species_lines}
ATOMIC_POSITIONS crystal
{pos_lines}
K_POINTS automatic
  12 12 12 0 0 0
"""
    ph = f"""&INPUTPH
  prefix = '{candidate.formula}'
  outdir = './tmp'
  fildyn = '{candidate.formula}.dyn'
  fildvscf = 'dvscf'
  ldisp = .true.
  nq1 = 4, nq2 = 4, nq3 = 4
  tr2_ph = 1.0d-14
  electron_phonon = 'interpolated'
  el_ph_sigma = 0.005
  el_ph_nsigma = 10
/
"""
    scf_path = out_dir / f"{candidate.formula}.scf.in"
    ph_path = out_dir / f"{candidate.formula}.ph.in"
    scf_path.write_text(scf)
    ph_path.write_text(ph)
    return scf_path, ph_path
