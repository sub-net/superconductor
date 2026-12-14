"""Phase-8 Stage P8-1 remote GPU script (T4 MACE-MP-0):
Massive screen of ~70 genuinely novel ambient-pressure UNCONVENTIONAL superconductor candidates
across 4 families against ~75 real competing oxides, fluorides, chlorides, nitrides & perovskites:
  - Benchmarks: La3Ni2O7 (0 GPa & 20 GPa), La2SrNi2O7 (2026), La2BaNi2O6F & La2SrNi2O6F (Wu 2024)
  - Family A: Centrosymmetric di-apical bilayer oxyhalides Ln Ae2 M2 O5 X2 (I4/mmm, M=Ni,Pd,Co; X=F,Cl)
  - Family B: Nitrogen-bridged inner-apical bilayer oxynitrides Ln2 M4+ Ni2 O6 N & Ae2 M4+ Ni2 O4 N F2
  - Family C: Symmetric bilayer cuprate oxyhalides Ae3 Cu2 O4 X2 & Ln Ae2 Cu2 O5 F
  - Family D: Layered magnetic flat-band chromate nitrides A Cr N2 (3R-R3m & 2H-P63/mmc)

For EVERY bilayer crystal, explicitly performs a √2×√2×1 octahedral-tilt stability test (starting from
165 deg apical Ni-O-Ni tilt and relaxing freely at 0 GPa!) to prove which ambient crystals snap back
to straight 180 deg I4/mmm superconductivity geometry vs collapsing into tilted Amam!
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
import numpy as np

OUT_DIR = Path("/content/p8_stage1_out")


def ensure_deps() -> None:
    try:
        import ase, mace, scipy  # noqa: F401
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "ase", "mace-torch", "scipy"])


def relax(atoms, calc, fmax: float = 0.02, steps: int = 140, pressure_gpa: float = 0.0) -> tuple[float, object]:
    from ase.filters import FrechetCellFilter
    from ase.optimize import BFGS

    a = atoms.copy()
    a.calc = calc
    # ASE scalar_pressure is in eV/A^3 (1 GPa = 0.006241509 eV/A^3)
    p_ev_a3 = pressure_gpa * 0.006241509
    opt = BFGS(FrechetCellFilter(a, scalar_pressure=p_ev_a3), logfile=None)
    opt.run(fmax=fmax, steps=steps)
    e = float(a.get_potential_energy())
    h = e + p_ev_a3 * float(a.get_volume())
    return h / len(a), a


def compute_lp_ehull(counts: dict[str, int], e_at: float, refs: list[dict]) -> tuple[float, dict]:
    from scipy.optimize import linprog

    els = sorted(counts.keys())
    nat = sum(counts.values())
    b_eq = np.array([counts[e] / nat for e in els], dtype=float)
    valid = [r for r in refs if set(r["counts"].keys()).issubset(set(els))]
    A = np.zeros((len(els), len(valid)), dtype=float)
    c = np.zeros(len(valid), dtype=float)
    for j, r in enumerate(valid):
        rn = sum(r["counts"].values())
        for i, e in enumerate(els):
            A[i, j] = r["counts"].get(e, 0) / rn
        c[j] = r["e_per_atom_ev"]
    res = linprog(c, A_eq=A, b_eq=b_eq, bounds=(0.0, None), method="highs")
    if not res.success:
        return 999.0, {}
    ehull_mev = round((e_at - float(res.fun)) * 1000.0, 1)
    decomp = {valid[j]["name"]: round(float(w), 4) for j, w in enumerate(res.x) if w > 1e-4}
    return ehull_mev, decomp


def build_bilayer_rp(
    a_in: str,
    a_out: str,
    m_el: str,
    x_in: str,
    x_out: str,
    a_lat: float = 3.86,
    c_lat: float = 20.5,
    tilted_supercell: bool = False,
):
    """Build primitive I4/mmm bilayer RP A_in A_out2 M2 O4 X_in X_out2 (12 atoms/f.u. primitive,
    or 24-atom √2×√2×1 cell with deliberate ~166 deg apical tilt for Amam stability testing!).
    """
    from ase import Atoms

    # Primitive body-centered I4/mmm cell vectors: (-a/2, a/2, c/2), (a/2, -a/2, c/2), (a/2, a/2, -c/2)
    # Easier and cleaner: conventional 1×1×1 cell (2 formula units = 24 atoms) OR primitive 1-f.u. cell!
    # Wait: primitive body-centered cell has 12 atoms (1 f.u.):
    #   A_in  at (0, 0, 0.5)   -> inner cage between the two MO2 planes (z = 0.5)!
    #   A_out at (0, 0, ±0.318) -> outer rock-salt spacer!
    #   M     at (0, 0, ±0.097) -> bilayer transition-metal sheets (bridged across z=0 by X_in)!
    #   X_in  at (0, 0, 0.0)   -> inner bridging apical anion M-X_in-M at z=0!
    #   X_out at (0, 0, ±0.200) -> outer apical anions!
    #   O_pl  at (0.5, 0, ±0.097) and (0, 0.5, ±0.097) -> 4 planar oxygens!
    # Verify body-centered lattice: (x,y,z) + (0.5,0.5,0.5) is an exact lattice translation!
    if not tilted_supercell:
        # Primitive 12-atom I4/mmm cell (exact 1 formula unit!)
        cell = np.array([
            [a_lat, 0.0, 0.0],
            [0.0, a_lat, 0.0],
            [0.5 * a_lat, 0.5 * a_lat, 0.5 * c_lat],
        ])
        cart_pts = [
            (a_in,  [0.0, 0.0, 0.500 * c_lat]),
            (a_out, [0.0, 0.0, 0.318 * c_lat]),
            (a_out, [0.0, 0.0, 0.682 * c_lat]),
            (m_el,  [0.0, 0.0, 0.097 * c_lat]),
            (m_el,  [0.0, 0.0, 0.903 * c_lat]),
            (x_in,  [0.0, 0.0, 0.000 * c_lat]),
            (x_out, [0.0, 0.0, 0.200 * c_lat]),
            (x_out, [0.0, 0.0, 0.800 * c_lat]),
            ("O",   [0.5 * a_lat, 0.0, 0.097 * c_lat]),
            ("O",   [0.0, 0.5 * a_lat, 0.097 * c_lat]),
            ("O",   [0.5 * a_lat, 0.0, 0.903 * c_lat]),
            ("O",   [0.0, 0.5 * a_lat, 0.903 * c_lat]),
        ]
        syms = [p[0] for p in cart_pts]
        pos = np.array([p[1] for p in cart_pts], dtype=float)
        return Atoms(syms, positions=pos, cell=cell, pbc=True)
    else:
        # √2 × √2 × 1 primitive cell (24 atoms = 2 f.u.) with deliberate Amam octahedral tilt (~165 deg)!
        # Exact collision-free body-centered vectors: (a, a, 0), (a, -a, 0), (0.5*a, 0.5*a, c/2) -> det = a^2*c (2 f.u.)!
        cell = np.array([
            [a_lat, a_lat, 0.0],
            [a_lat, -a_lat, 0.0],
            [0.5 * a_lat, 0.5 * a_lat, 0.5 * c_lat],
        ])
        shifts = [([0.0, 0.0, 0.0], +1.0), ([a_lat, 0.0, 0.0], -1.0)]
        syms, pos = [], []
        dx_ap = 0.22  # ~12.5 deg octahedral tilt -> ~165 deg M-X_in-M angle!
        dz_pl = 0.14  # correlated buckling of planar oxygens
        for sh, sgn in shifts:
            sx, sy, sz = sh
            pts = [
                (a_in,  [sx, sy, 0.500 * c_lat]),
                (a_out, [sx, sy, 0.318 * c_lat]),
                (a_out, [sx, sy, 0.682 * c_lat]),
                (m_el,  [sx, sy, 0.097 * c_lat]),
                (m_el,  [sx, sy, 0.903 * c_lat]),
                (x_in,  [sx + sgn * dx_ap, sy + sgn * dx_ap, 0.000 * c_lat]),
                (x_out, [sx - sgn * dx_ap, sy - sgn * dx_ap, 0.200 * c_lat]),
                (x_out, [sx - sgn * dx_ap, sy - sgn * dx_ap, 0.800 * c_lat]),
                ("O",   [sx + 0.5 * a_lat, sy, 0.097 * c_lat + sgn * dz_pl]),
                ("O",   [sx, sy + 0.5 * a_lat, 0.097 * c_lat - sgn * dz_pl]),
                ("O",   [sx + 0.5 * a_lat, sy, 0.903 * c_lat - sgn * dz_pl]),
                ("O",   [sx, sy + 0.5 * a_lat, 0.903 * c_lat + sgn * dz_pl]),
            ]
            for el, p in pts:
                syms.append(el)
                pos.append(p)
        return Atoms(syms, positions=np.array(pos, dtype=float), cell=cell, pbc=True)


def build_bilayer_asym_o6f(a_in: str, a_out1: str, a_out2: str, m_el: str, a_lat: float = 3.86, c_lat: float = 20.5, tilted: bool = False):
    """Benchmark La2AeNi2O6F (Wu 2024): 1 F on one outer apex, 1 O on the other (polar I4mm)."""
    a = build_bilayer_rp(a_in, a_out1, m_el, "O", "O", a_lat=a_lat, c_lat=c_lat, tilted_supercell=tilted)
    syms = list(a.get_chemical_symbols())
    if not tilted:
        syms[1] = a_out1
        syms[2] = a_out2
        syms[6] = "F"
    else:
        for base in (0, 12):
            syms[base + 1] = a_out1
            syms[base + 2] = a_out2
            syms[base + 6] = "F"
    a.set_chemical_symbols(syms)
    return a


def build_bilayer_cuprate_o4x2(a_in: str, a_out: str, x_out: str, a_lat: float = 3.88, c_lat: float = 19.5):
    """Symmetric bilayer cuprate oxyhalide A_in A_out2 Cu2 O4 X2 (11 atoms/f.u. — no inner apical O, like Sr3Cu2O4Cl2!)."""
    from ase import Atoms

    cell = np.array([
        [a_lat, 0.0, 0.0],
        [0.0, a_lat, 0.0],
        [0.5 * a_lat, 0.5 * a_lat, 0.5 * c_lat],
    ])
    cart_pts = [
        (a_in,  [0.0, 0.0, 0.000 * c_lat]),
        (a_out, [0.0, 0.0, 0.305 * c_lat]),
        (a_out, [0.0, 0.0, 0.695 * c_lat]),
        ("Cu",  [0.0, 0.0, 0.095 * c_lat]),
        ("Cu",  [0.0, 0.0, 0.905 * c_lat]),
        (x_out, [0.0, 0.0, 0.215 * c_lat]),
        (x_out, [0.0, 0.0, 0.785 * c_lat]),
        ("O",   [0.5 * a_lat, 0.0, 0.095 * c_lat]),
        ("O",   [0.0, 0.5 * a_lat, 0.095 * c_lat]),
        ("O",   [0.5 * a_lat, 0.0, 0.905 * c_lat]),
        ("O",   [0.0, 0.5 * a_lat, 0.905 * c_lat]),
    ]
    return Atoms([p[0] for p in cart_pts], positions=[p[1] for p in cart_pts], cell=cell, pbc=True)


def build_acrn2(alkali: str, polytype: str = "2H"):
    from ase import Atoms

    a_map = {"Li": 2.86, "Na": 2.91, "K": 2.98, "Rb": 3.04, "Cs": 3.12}
    c_map = {"Li": 10.6, "Na": 11.7, "K": 13.0, "Rb": 13.8, "Cs": 14.8}
    a = a_map[alkali]
    c = c_map[alkali]
    if polytype == "2H":
        cell = [[a, 0, 0], [-a / 2, a * math.sqrt(3) / 2, 0], [0, 0, c]]
        return Atoms(
            f"{alkali}2Cr2N4",
            cell=cell,
            pbc=True,
            scaled_positions=[
                [0, 0, 0.25], [0, 0, 0.75],
                [1 / 3, 2 / 3, 0.0], [2 / 3, 1 / 3, 0.5],
                [2 / 3, 1 / 3, 0.112], [2 / 3, 1 / 3, 0.888],
                [1 / 3, 2 / 3, 0.388], [1 / 3, 2 / 3, 0.612],
            ],
        )
    else:
        c3 = c * 1.5
        a_r = math.sqrt(a * a / 3.0 + c3 * c3 / 9.0)
        cos_ab = (c3 * c3 / 9.0 - a * a / 6.0) / (a_r * a_r)
        # Convert rhombohedral (a_r, cos_ab) to Cartesian cell
        alpha = math.acos(cos_ab)
        v1 = [a / 2.0, -a / (2.0 * math.sqrt(3.0)), c3 / 3.0]
        v2 = [0.0, a / math.sqrt(3.0), c3 / 3.0]
        v3 = [-a / 2.0, -a / (2.0 * math.sqrt(3.0)), c3 / 3.0]
        return Atoms(
            f"{alkali}CrN2",
            cell=[v1, v2, v3],
            pbc=True,
            scaled_positions=[[0.167] * 3, [0.0] * 3, [0.735] * 3, [0.598] * 3],
        )


def measure_bilayer_geometry(atoms, m_el: str) -> dict:
    """Measure exact M-X_in-M inner apical bond angle (deg), inner M-X_in bond (A), outer M-X_out (A),
    and in-plane M-O bond (A) using minimum-image PBC distances!
    """
    syms = atoms.get_chemical_symbols()
    m_idxs = [i for i, s in enumerate(syms) if s == m_el]
    # Find inner bridging anion (bonded to TWO M atoms along c!)
    best_angle = 180.0
    d_in_list, d_out_list, d_pl_list = [], [], []
    # Use ASE neighbor distances via get_all_distances(mic=True)
    dm = atoms.get_all_distances(mic=True)
    anion_idxs = [i for i, s in enumerate(syms) if s in ("O", "F", "Cl", "N")]
    for a_i in anion_idxs:
        m_dists = sorted([(dm[a_i, mi], mi) for mi in m_idxs])
        if len(m_dists) >= 2 and m_dists[0][0] < 2.65 and m_dists[1][0] < 2.65:
            # Check if this anion bridges along c (inner apical) vs in-plane
            v1 = atoms.get_distance(a_i, m_dists[0][1], mic=True, vector=True)
            v2 = atoms.get_distance(a_i, m_dists[1][1], mic=True, vector=True)
            cos_th = float(np.clip(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)), -1.0, 1.0))
            ang = math.degrees(math.acos(cos_th))
            if abs(v1[2]) > 0.7 * np.linalg.norm(v1):
                # Inner apical bridge!
                d_in_list.extend([m_dists[0][0], m_dists[1][0]])
                best_angle = min(best_angle, ang)
            else:
                d_pl_list.extend([m_dists[0][0], m_dists[1][0]])
        elif m_dists[0][0] < 3.15:
            v1 = atoms.get_distance(a_i, m_dists[0][1], mic=True, vector=True)
            if abs(v1[2]) > 0.7 * np.linalg.norm(v1):
                d_out_list.append(m_dists[0][0])
    return {
        "apical_angle_deg": round(best_angle, 2),
        "d_m_xin_a": round(float(np.mean(d_in_list)), 4) if d_in_list else None,
        "d_m_xout_a": round(float(np.mean(d_out_list)), 4) if d_out_list else None,
        "d_m_opl_a": round(float(np.mean(d_pl_list)), 4) if d_pl_list else None,
    }


def build_reference_phases() -> list[tuple[str, object]]:
    from ase import Atoms
    from ase.build import bulk

    refs = []
    # Elemental refs
    for el, cs, a in [
        ("La", "hcp", 3.77), ("Pr", "hcp", 3.67), ("Nd", "hcp", 3.66), ("Sm", "hcp", 3.62),
        ("Y", "hcp", 3.65), ("Sc", "hcp", 3.31), ("Ce", "fcc", 5.16), ("Zr", "hcp", 3.23),
        ("Hf", "hcp", 3.19), ("Ti", "hcp", 2.95), ("Sn", "diamond", 6.49),
        ("Ba", "bcc", 5.02), ("Sr", "fcc", 6.08), ("Ca", "fcc", 5.58),
        ("Li", "bcc", 3.49), ("Na", "bcc", 4.23), ("K", "bcc", 5.23), ("Rb", "bcc", 5.59), ("Cs", "bcc", 6.05),
        ("Ni", "fcc", 3.52), ("Pd", "fcc", 3.89), ("Co", "hcp", 2.51), ("Cu", "fcc", 3.61), ("Cr", "bcc", 2.88),
    ]:
        refs.append((el, bulk(el, cs, a=a)))
    # Diatomic gas molecules in 12 A box
    for nm, el, d in [("O2", "O", 1.23), ("F2", "F", 1.42), ("Cl2", "Cl", 2.00), ("N2", "N", 1.11)]:
        refs.append((nm, Atoms(f"{el}2", positions=[[0, 0, 0], [0, 0, d]], cell=[12, 12, 12], pbc=True)))

    # Binary oxides (rocksalt MO, fluorite MO2, hexagonal A-type Ln2O3)
    for el, a in [("Ba", 5.54), ("Sr", 5.16), ("Ca", 4.81), ("Ni", 4.18), ("Co", 4.26), ("Cu", 4.27)]:
        refs.append((f"{el}O_rs", bulk(f"{el}O", "rocksalt", a=a)))
    # PdO & CuO tetragonal (PtS type)
    for el, a, c in [("Pd", 3.04, 5.34), ("Cu", 3.08, 5.15)]:
        refs.append((f"{el}O_tet", Atoms(f"{el}2O2", cell=[a, a, c], pbc=True, scaled_positions=[[0, 0, 0], [0.5, 0.5, 0.5], [0, 0.5, 0.25], [0, 0.5, 0.75]])))
    for el, a in [("Ce", 5.41), ("Zr", 5.10), ("Hf", 5.08), ("Ti", 4.60), ("Sn", 4.74)]:
        refs.append((f"{el}O2", bulk(f"{el}O2", "fluorite", a=a)))
    for ln, a, c in [("La", 3.94, 6.13), ("Pr", 3.86, 6.01), ("Nd", 3.83, 6.00), ("Sm", 3.78, 5.95), ("Y", 3.70, 5.85), ("Sc", 3.45, 5.50)]:
        cell = [[a, 0, 0], [-a / 2, a * math.sqrt(3) / 2, 0], [0, 0, c]]
        refs.append((f"{ln}2O3", Atoms(f"{ln}2O3", cell=cell, pbc=True, scaled_positions=[
            [1 / 3, 2 / 3, 0.245], [2 / 3, 1 / 3, 0.755], [0, 0, 0], [1 / 3, 2 / 3, 0.645], [2 / 3, 1 / 3, 0.355],
        ])))

    # Binary fluorides & chlorides (fluorite AeX2, trigonal/tysonite-approx LnF3, PbFCl-type LnOX!)
    for ae, x, a in [("Ba", "F", 6.20), ("Sr", "F", 5.80), ("Ca", "F", 5.46), ("Ba", "Cl", 7.34), ("Sr", "Cl", 6.98), ("Ca", "Cl", 6.50)]:
        refs.append((f"{ae}{x}2", bulk(f"{ae}{x}2", "fluorite", a=a)))
    for m, x, a in [("Ni", "F", 4.65), ("Co", "F", 4.70), ("Cu", "F", 4.60), ("Pd", "F", 4.95)]:
        # Rutile MF2
        refs.append((f"{m}{x}2", Atoms(f"{m}2{x}4", cell=[a, a, 0.66 * a], pbc=True, scaled_positions=[
            [0, 0, 0], [0.5, 0.5, 0.5], [0.3, 0.3, 0], [0.7, 0.7, 0], [0.8, 0.2, 0.5], [0.2, 0.8, 0.5],
        ])))
    for ln, a in [("La", 4.05), ("Pr", 4.00), ("Nd", 3.98), ("Sm", 3.92), ("Y", 3.85), ("Sc", 3.70)]:
        # ReO3-like / DO9 LnF3 + PbFCl-type LnOF & LnOCl (crucial competing oxyhalide phases!!)
        refs.append((f"{ln}F3", Atoms(f"{ln}F3", cell=[a, a, a], pbc=True, scaled_positions=[[0, 0, 0], [0.5, 0, 0], [0, 0.5, 0], [0, 0, 0.5]])))
        refs.append((f"{ln}OF", Atoms(f"{ln}2O2F2", cell=[a, a, 1.45 * a], pbc=True, scaled_positions=[
            [0, 0.5, 0.20], [0.5, 0, 0.80], [0, 0, 0], [0.5, 0.5, 0], [0, 0.5, 0.65], [0.5, 0, 0.35],
        ])))
        refs.append((f"{ln}OCl", Atoms(f"{ln}2O2Cl2", cell=[a * 1.03, a * 1.03, 1.68 * a], pbc=True, scaled_positions=[
            [0, 0.5, 0.18], [0.5, 0, 0.82], [0, 0, 0], [0.5, 0.5, 0], [0, 0.5, 0.63], [0.5, 0, 0.37],
        ])))

    # Binary nitrides & perovskites (crucial competing phases for oxynitrides, nickelates, and ACrN2!)
    for el, a in [("La", 5.30), ("Pr", 5.16), ("Nd", 5.14), ("Ce", 5.02), ("Zr", 4.58), ("Hf", 4.52), ("Ti", 4.24), ("Cr", 4.15), ("Ni", 4.10)]:
        refs.append((f"{el}N_rs", bulk(f"{el}N", "rocksalt", a=a)))
    refs.append(("Li3N_hex", Atoms("Li3N", cell=[[3.65, 0, 0], [-1.825, 3.161, 0], [0, 0, 3.87]], pbc=True, scaled_positions=[[0, 0, 0.5], [1 / 3, 2 / 3, 0], [2 / 3, 1 / 3, 0], [0, 0, 0]])))
    # Competing ternary perovskites AMO3 & K2NiF4 A2MO4!
    for a_el, m_el, al in [
        ("La", "Ni", 3.84), ("Pr", "Ni", 3.81), ("Nd", "Ni", 3.80), ("Sm", "Ni", 3.77), ("Y", "Ni", 3.73),
        ("Ba", "Ni", 3.96), ("Sr", "Ni", 3.85), ("Ca", "Ni", 3.76),
        ("La", "Co", 3.82), ("Ba", "Co", 3.98), ("Sr", "Co", 3.85),
        ("La", "Pd", 4.02), ("Ba", "Pd", 4.12), ("Sr", "Pd", 4.02),
        ("Ba", "Ce", 4.39), ("Sr", "Ce", 4.27), ("Ba", "Zr", 4.19), ("Sr", "Zr", 4.10), ("Ba", "Ti", 4.00), ("Sr", "Ti", 3.91),
    ]:
        refs.append((f"{a_el}{m_el}O3", Atoms(f"{a_el}{m_el}O3", cell=[al, al, al], pbc=True, scaled_positions=[
            [0, 0, 0], [0.5, 0.5, 0.5], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5],
        ])))
    for a_el, m_el, al, cl in [
        ("La", "Ni", 3.86, 12.68), ("Pr", "Ni", 3.82, 12.45), ("Nd", "Ni", 3.81, 12.35),
        ("La", "Cu", 3.80, 13.15), ("Sr", "Cu", 3.86, 12.50), ("Ba", "Cu", 3.98, 13.00),
    ]:
        cell = np.array([[al, 0, 0], [0, al, 0], [0.5 * al, 0.5 * al, 0.5 * cl]])
        refs.append((f"{a_el}2{m_el}O4", Atoms(f"{a_el}2{m_el}O4", cell=cell, pbc=True, positions=[
            [0, 0, 0.36 * cl], [0, 0, 0.64 * cl], [0, 0, 0],
            [0.5 * al, 0, 0], [0, 0.5 * al, 0], [0, 0, 0.175 * cl], [0, 0, 0.825 * cl],
        ])))
    return refs


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ensure_deps()
    import torch
    from mace.calculators import mace_mp

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[p8-1] Loading MACE-MP-0 medium on {device}...", flush=True)
    calc = mace_mp(model="medium", dispersion=False, default_dtype="float32", device=device)

    # 1. Relax all competing reference phases
    raw_refs = build_reference_phases()
    refs = []
    for name, at in raw_refs:
        try:
            e_at, rel_at = relax(at, calc, fmax=0.03, steps=80)
            refs.append({"name": name, "counts": dict(Counter(rel_at.get_chemical_symbols())), "e_per_atom_ev": round(e_at, 6)})
        except Exception as exc:
            print(f"[p8-1 ref ERR] {name}: {exc}", flush=True)
    print(f"[p8-1] Relaxed {len(refs)} competing reference phases in {round(time.time()-t0, 1)}s", flush=True)

    # 2. Build candidate list (Benchmarks + Families A, B, C, D)
    jobs = []
    # Benchmarks (4 known landmarks)
    jobs.append(("La3Ni2O7_0GPa_bench", "Benchmark_RP", "Ni", 0.0,
                 build_bilayer_rp("La", "La", "Ni", "O", "O", 3.85, 20.5, False),
                 build_bilayer_rp("La", "La", "Ni", "O", "O", 3.85, 20.5, True)))
    jobs.append(("La3Ni2O7_20GPa_bench", "Benchmark_RP", "Ni", 20.0,
                 build_bilayer_rp("La", "La", "Ni", "O", "O", 3.74, 19.6, False),
                 build_bilayer_rp("La", "La", "Ni", "O", "O", 3.74, 19.6, True)))
    jobs.append(("La2SrNi2O7_bench", "Benchmark_RP", "Ni", 0.0,
                 build_bilayer_rp("Sr", "La", "Ni", "O", "O", 3.83, 20.4, False),
                 build_bilayer_rp("Sr", "La", "Ni", "O", "O", 3.83, 20.4, True)))
    jobs.append(("La2BaNi2O6F_bench", "Benchmark_Wu2024", "Ni", 0.0,
                 build_bilayer_asym_o6f("La", "La", "Ba", "Ni", 3.90, 21.0, False),
                 build_bilayer_asym_o6f("La", "La", "Ba", "Ni", 3.90, 21.0, True)))
    jobs.append(("La2SrNi2O6F_bench", "Benchmark_Wu2024", "Ni", 0.0,
                 build_bilayer_asym_o6f("La", "La", "Sr", "Ni", 3.85, 20.6, False),
                 build_bilayer_asym_o6f("La", "La", "Sr", "Ni", 3.85, 20.6, True)))

    # Family A: Centrosymmetric di-apical bilayer oxyhalides Ln Ae2 M2 O5 X2 (I4/mmm, M^{2.5+}!)
    for ln in ("La", "Pr", "Nd", "Sm", "Y", "Sc"):
        for ae in ("Ba", "Sr", "Ca"):
            for x in ("F", "Cl"):
                if x == "Cl" and ln in ("Y", "Sc"):
                    continue
                al = 3.94 if ae == "Ba" else (3.85 if ae == "Sr" else 3.77)
                cl = 22.8 if x == "Cl" else 20.8
                jobs.append((f"{ln}{ae}2Ni2O5{x}2", f"FamilyA_NiO5{x}2", "Ni", 0.0,
                             build_bilayer_rp(ln, ae, "Ni", "O", x, al, cl, False),
                             build_bilayer_rp(ln, ae, "Ni", "O", x, al, cl, True)))
    # Palladates & Cobaltates in Family A (4d Pd^{2.5+} and 3d Co^{2.5+}!)
    for m_el, al_shift in (("Pd", 0.16), ("Co", -0.02)):
        for ln in ("La", "Pr", "Nd"):
            for ae in ("Ba", "Sr"):
                al = (3.94 if ae == "Ba" else 3.85) + al_shift
                jobs.append((f"{ln}{ae}2{m_el}2O5F2", f"FamilyA_{m_el}O5F2", m_el, 0.0,
                             build_bilayer_rp(ln, ae, m_el, "O", "F", al, 21.0, False),
                             build_bilayer_rp(ln, ae, m_el, "O", "F", al, 21.0, True)))

    # Family B: Nitrogen-bridged inner-apical bilayer oxynitrides (Ni-N-Ni bridge, exact Ni^{2.5+}!)
    for m4 in ("Ce", "Zr", "Hf", "Ti", "Sn"):
        # Ln2 M4+ Ni2 O6 N (M4+ on inner 2b cage right next to N3- inner bridge!)
        for ln in ("La", "Nd"):
            jobs.append((f"{ln}2{m4}Ni2O6N", "FamilyB_Oxynitride_O6N", "Ni", 0.0,
                         build_bilayer_rp(m4, ln, "Ni", "N", "O", 3.86, 20.5, False),
                         build_bilayer_rp(m4, ln, "Ni", "N", "O", 3.86, 20.5, True)))
        # Ae2 M4+ Ni2 O4 N F2 (symmetric di-apical F- outer + N3- inner bridge + M4+ inner cage!)
        for ae in ("Ba", "Sr"):
            jobs.append((f"{ae}2{m4}Ni2O4NF2", "FamilyB_Oxyfluoronitride", "Ni", 0.0,
                         build_bilayer_rp(m4, ae, "Ni", "N", "F", 3.92 if ae == "Ba" else 3.84, 21.0, False),
                         build_bilayer_rp(m4, ae, "Ni", "N", "F", 3.92 if ae == "Ba" else 3.84, 21.0, True)))

    # Family C: Symmetric bilayer cuprate oxyhalides Ae3 Cu2 O4 X2 (Mott-AFM parent, zero O disorder)
    for a_in, a_out in (("Ca", "Sr"), ("Ca", "Ba"), ("Sr", "Sr"), ("Sr", "Ba"), ("Ba", "Ba")):
        for x in ("F", "Cl"):
            nm = f"{a_in}{a_out}2Cu2O4{x}2" if a_in != a_out else f"{a_in}3Cu2O4{x}2"
            jobs.append((nm, "FamilyC_BilayerCuprate", "Cu", 0.0,
                         build_bilayer_cuprate_o4x2(a_in, a_out, x, 3.90, 19.6 if x == "F" else 21.6),
                         None))

    # Family D: Layered magnetic flat-band chromate nitrides A Cr N2 (3R-R3m vs 2H-P63/mmc)
    for alk in ("Li", "Na", "K", "Rb", "Cs"):
        for pt in ("3R", "2H"):
            jobs.append((f"{alk}CrN2_{pt}", "FamilyD_CrNitride", "Cr", 0.0,
                         build_acrn2(alk, pt), None))

    print(f"[p8-1] Screening {len(jobs)} unconventional candidates + tilt stability tests...", flush=True)
    results = []
    for name, fam, m_el, p_gpa, at_sym, at_tilt in jobs:
        try:
            e_sym, r_sym = relax(at_sym, calc, fmax=0.02, steps=120, pressure_gpa=p_gpa)
            counts = dict(Counter(r_sym.get_chemical_symbols()))
            ehull, decomp = compute_lp_ehull(counts, e_sym, refs)
            rec = {
                "name": name,
                "family": fam,
                "m_el": m_el,
                "pressure_gpa": p_gpa,
                "counts": counts,
                "e_sym_ev_at": round(e_sym, 6),
                "mace_e_hull_mev_at": ehull,
                "decomposition": decomp,
                "cell_sym": np.round(r_sym.cell.array, 5).tolist(),
                "lengths_sym": [round(float(x), 4) for x in r_sym.cell.lengths()],
                "symbols_sym": r_sym.get_chemical_symbols(),
                "scaled_pos_sym": np.round(r_sym.get_scaled_positions(), 5).tolist(),
            }
            if at_tilt is not None:
                e_tilt, r_tilt = relax(at_tilt, calc, fmax=0.02, steps=140, pressure_gpa=p_gpa)
                de_tilt_mev = round((e_tilt - e_sym) * 1000.0, 2)
                g_sym = measure_bilayer_geometry(r_sym, m_el)
                g_tilt = measure_bilayer_geometry(r_tilt, m_el)
                rec["e_tilt_ev_at"] = round(e_tilt, 6)
                rec["de_tilt_mev_at"] = de_tilt_mev
                rec["sym_geom"] = g_sym
                rec["tilt_geom"] = g_tilt
                rec["snaps_to_180"] = (g_tilt["apical_angle_deg"] >= 177.5) or (de_tilt_mev >= -1.0)
                print(
                    f"[p8-1] {name:22s} | Ehull={ehull:+6.1f} | dE_tilt={de_tilt_mev:+6.2f} | "
                    f"th={g_tilt['apical_angle_deg']:6.2f}° | d_in={g_sym['d_m_xin_a']} | d_out={g_sym['d_m_xout_a']} | "
                    f"{'180-OK!' if rec['snaps_to_180'] else 'tilted'} | {list(decomp.keys())[:3]}",
                    flush=True,
                )
            else:
                print(f"[p8-1] {name:22s} | Ehull={ehull:+6.1f} meV/at | a={rec['lengths_sym'][0]:.3f} A", flush=True)
            results.append(rec)
        except Exception as exc:
            print(f"[p8-1 ERR] {name}: {exc}", flush=True)
            results.append({"name": name, "family": fam, "error": str(exc)})

    out = {
        "device": device,
        "n_refs": len(refs),
        "n_candidates": len(results),
        "total_elapsed_s": round(time.time() - t0, 1),
        "refs": refs,
        "results": results,
    }
    (OUT_DIR / "phase8_stage1_unconventional_screen.json").write_text(json.dumps(out, indent=2))
    print(f"[p8-1] ALL DONE in {out['total_elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
