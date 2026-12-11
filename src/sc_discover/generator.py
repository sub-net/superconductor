"""Systematic ambient-pressure superconductor candidate generator across 5 structural families.

Generates real crystal stoichiometries and physically grounded electronic/phonon descriptors
from elemental properties (atomic mass, covalent/ionic radius, Pauling electronegativity,
valence electron count, and McMillan-Hopfield / tolerance-factor scaling), calibrated to
2025-2026 primary literature benchmarks in benchmarks.py.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from sc_discover.models import MaterialCandidate, PrototypeFamily


@dataclass(frozen=True)
class ElementData:
    symbol: str
    z: int
    mass: float
    radius_a: float       # Metallic/covalent radius in Angstrom
    en: float             # Pauling electronegativity
    valence: int          # Typical formal valence in hydrides/clathrates
    d_electrons: int = 0


ELEMENTS: dict[str, ElementData] = {
    # Alkali & alkaline-earth guests / charge reservoirs
    "Li": ElementData("Li", 3, 6.94, 1.52, 0.98, 1),
    "Na": ElementData("Na", 11, 22.99, 1.86, 0.93, 1),
    "K":  ElementData("K", 19, 39.10, 2.27, 0.82, 1),
    "Rb": ElementData("Rb", 37, 85.47, 2.48, 0.82, 1),
    "Cs": ElementData("Cs", 55, 132.91, 2.65, 0.79, 1),
    "Be": ElementData("Be", 4, 9.01, 1.12, 1.57, 2),
    "Mg": ElementData("Mg", 12, 24.31, 1.60, 1.31, 2),
    "Ca": ElementData("Ca", 20, 40.08, 1.97, 1.00, 2),
    "Sr": ElementData("Sr", 38, 87.62, 2.15, 0.95, 2),
    "Ba": ElementData("Ba", 56, 137.33, 2.22, 0.89, 2),
    # Group 3 / rare-earth & post-transition guests
    "Sc": ElementData("Sc", 21, 44.96, 1.62, 1.36, 3, 1),
    "Y":  ElementData("Y", 39, 88.91, 1.80, 1.22, 3, 1),
    "La": ElementData("La", 57, 138.91, 1.87, 1.10, 3, 1),
    "Al": ElementData("Al", 13, 26.98, 1.43, 1.61, 3),
    "Ga": ElementData("Ga", 31, 69.72, 1.35, 1.81, 3),
    "In": ElementData("In", 49, 114.82, 1.67, 1.78, 3),
    "Sn": ElementData("Sn", 50, 118.71, 1.40, 1.96, 2),
    "Pb": ElementData("Pb", 82, 207.20, 1.75, 2.33, 2),
    "Tl": ElementData("Tl", 81, 204.38, 1.70, 1.62, 1),
    # Transition / noble metals for X2MH6 and MH4
    "Fe": ElementData("Fe", 26, 55.85, 1.26, 1.83, 2, 6),
    "Ru": ElementData("Ru", 44, 101.07, 1.34, 2.20, 3, 7),
    "Os": ElementData("Os", 76, 190.23, 1.35, 2.20, 3, 6),
    "Co": ElementData("Co", 27, 58.93, 1.25, 1.88, 3, 7),
    "Rh": ElementData("Rh", 45, 102.91, 1.34, 2.28, 3, 8),
    "Ir": ElementData("Ir", 77, 192.22, 1.36, 2.20, 3, 7),
    "Ni": ElementData("Ni", 28, 58.69, 1.24, 1.91, 2, 8),
    "Pd": ElementData("Pd", 46, 106.42, 1.37, 2.20, 2, 10),
    "Pt": ElementData("Pt", 78, 195.08, 1.39, 2.28, 2, 9),
    "Cu": ElementData("Cu", 29, 63.55, 1.28, 1.90, 1, 10),
    "Ag": ElementData("Ag", 47, 107.87, 1.44, 1.93, 1, 10),
    "Au": ElementData("Au", 79, 196.97, 1.44, 2.54, 1, 10),
    "Nb": ElementData("Nb", 41, 92.91, 1.46, 1.60, 5, 4),
    "Ta": ElementData("Ta", 73, 180.95, 1.46, 1.50, 5, 3),
    "Mo": ElementData("Mo", 42, 95.95, 1.39, 2.16, 4, 5),
    "W":  ElementData("W", 74, 183.84, 1.39, 2.36, 4, 4),
}


def generate_x2mh6_family() -> list[MaterialCandidate]:
    """Generate Fm-3m K2PtCl6-type ternary hydrides X2MH6 (arXiv:2411.15683, 2610.12563)."""
    candidates: list[MaterialCandidate] = []
    x_list = ["Li", "Na", "Be", "Mg", "Ca", "Sr", "Ba"]
    m_list = ["Co", "Rh", "Ir", "Ru", "Os", "Pd", "Pt", "Ni"]

    for x_sym in x_list:
        ex = ELEMENTS[x_sym]
        for m_sym in m_list:
            em = ELEMENTS[m_sym]
            # Formal electron count in [MH6]^(6 - 2*v_X):
            # Classic closed-shell insulator has 18 electrons: d_M + 2*v_X + 6(H) -> Mg2FeH6 (2+6+6+4=18)
            # Superconducting Mg2IrH6 has 17 valence electrons per [IrH6]^4- -> 1 hole in Eg* band!
            # Group 9 (Co,Rh,Ir) has 9 valence e-, Group 8 (Fe,Ru,Os) has 8, Group 10 (Ni,Pd,Pt) has 10.
            group_m = {
                "Fe": 8, "Ru": 8, "Os": 8,
                "Co": 9, "Rh": 9, "Ir": 9,
                "Ni": 10, "Pd": 10, "Pt": 10,
            }[m_sym]
            total_ve = 2 * ex.valence + group_m + 6  # e.g., Mg2IrH6 = 4 + 9 + 6 = 19 (1 e- above 18!)
            # Metallic window: 17, 19, or 20 electrons (18 is band insulator like Mg2FeH6 / Mg2RuH6)
            if total_ve == 18:
                continue

            # Lattice constant scaling anchored to Mg2IrH6 (a = 6.66 A)
            a_lat = 6.66 + 0.55 * (ex.radius_a - 1.60) + 0.45 * (em.radius_a - 1.36)
            vol_per_atom = (a_lat**3) / 36.0  # Z=4 * 9 atoms = 36 atoms/cell

            # Geometric packing tolerance around Mg2IrH6 ideal ratio r_X / r_M ~ 1.18
            tol = (ex.radius_a / em.radius_a) / 1.18

            # Estimate N(E_F) & coupling anchored to Mg2IrH6 (N_F=1.45, lam=2.15, w_log=780 K)
            # 3d metals (Co, Ni) have narrower d-bands (higher N_F -> stronger RPA mu* penalty!)
            # 4d/5d metals (Rh, Ir, Pd, Pt) have broader bands -> lower mu*!
            row_m = 3 if em.z <= 30 else (4 if em.z <= 50 else 5)
            dos_row_factor = {3: 1.25, 4: 0.92, 5: 0.85}[row_m]
            ve_factor = 1.0 if total_ve in (17, 19) else 0.72
            dos_ef = max(0.35, 1.45 * (dos_row_factor / 0.85) * ve_factor * (6.66 / a_lat) ** 0.4)

            # Phonon frequency scales inversely with sqrt(M_X) and lattice expansion
            w_log = 780.0 * ((24.31 / max(ex.mass, 6.9)) ** 0.14) * ((6.66 / a_lat) ** 1.1)
            w_2 = w_log * 1.48

            # Coupling peaks near 17 or 19 valence electrons with moderate-to-high H-M covalency
            en_match = math.exp(-((em.en - 2.22) ** 2) / 0.28)
            lam = 2.15 * ve_factor * (0.72 + 0.28 * en_match) * ((6.66 / a_lat) ** 0.5)
            if tol < 0.78 or tol > 1.38:
                lam *= 0.8

            # Hull distance heuristic: Mg/Ca/Sr with 4d/5d group 9/10 sit closest; Li/Na/Be farther
            base_hull = 26.0 + 35.0 * abs(tol - 1.0) + (12.0 if ex.valence == 1 else 0.0)
            if m_sym in ("Ir", "Rh", "Pt", "Pd") and x_sym in ("Mg", "Ca", "Sr"):
                base_hull -= 6.0
            base_hull = max(8.0, base_hull)

            fermi_ev = 4.2 * (5.0 / row_m) ** (-0.35) * (6.66 / a_lat) ** 0.5
            candidates.append(
                MaterialCandidate(
                    formula=f"{x_sym}2{m_sym}H6",
                    family=PrototypeFamily.X2MH6,
                    space_group="Fm-3m",
                    pressure_gpa=0.0,
                    dimensionality=3,
                    lattice_a_angstrom=round(a_lat, 3),
                    volume_per_atom_a3=round(vol_per_atom, 3),
                    lambda_epc=round(lam, 3),
                    omega_log_k=round(w_log, 1),
                    omega_2_k=round(w_2, 1),
                    dos_ef_states_ev_atom=round(dos_ef, 3),
                    fermi_energy_ev=round(fermi_ev, 2),
                    superfluid_stiffness_k=round(1350.0 * (6.66 / a_lat), 1),
                    e_hull_mev_atom=round(base_hull, 1),
                    hull_reference_size=1342 if (x_sym == "Mg" and m_sym == "Ir") else 450,
                    has_light_hydrogen_modes=True,
                    anharmonicity_index=round(min(0.55, 0.24 + 0.18 * (24.31 / max(ex.mass, 9.0)) ** 0.2), 3),
                    steric_tolerance=round(tol, 3),
                    source_ref="generated:X2MH6",
                    notes=f"total_ve={total_ve}, row_M={row_m}d, K2PtCl6-type",
                )
            )
    return candidates


def generate_mh4_family() -> list[MaterialCandidate]:
    """Generate Im-3m PtHg4-type cubic MH4 hydrides (arXiv:2511.04222)."""
    candidates: list[MaterialCandidate] = []
    metals = ["Pd", "Pt", "Au", "Ag", "Cu", "Rh", "Ir", "Ni", "Ru", "Os", "Nb", "Ta", "Mo", "W"]

    # Exact calibrated anchors from arXiv:2511.04222 Table 1
    anchors = {
        "Pd": (3.58, 2.21, 609.0, 880.0, 0.72, 42.0, 0.45),
        "Pt": (3.62, 1.08, 892.0, 1180.0, 0.58, 38.0, 0.30),
        "Au": (3.68, 1.14, 873.0, 1160.0, 0.54, 48.0, 0.32),
    }

    for m_sym in metals:
        em = ELEMENTS[m_sym]
        if m_sym in anchors:
            a_lat, lam, w_log, w_2, dos_ef, hull, anh = anchors[m_sym]
        else:
            a_lat = 3.60 + 0.75 * (em.radius_a - 1.37)
            en_opt = math.exp(-((em.en - 2.25) ** 2) / 0.35)
            d_opt = math.exp(-((em.d_electrons - 9.2) ** 2) / 4.5)
            lam = 0.65 + 1.30 * en_opt * d_opt
            w_log = 840.0 * ((3.60 / a_lat) ** 1.2) * (1.0 - 0.16 * max(0.0, lam - 1.1))
            w_2 = w_log * 1.36
            dos_ef = 0.50 + 0.32 * d_opt * (1.0 if em.z > 40 else 1.25)
            hull = 34.0 + 40.0 * abs(em.radius_a - 1.38) + 18.0 * (1.0 - en_opt)
            anh = min(0.55, 0.25 + 0.12 * max(0.0, lam - 1.0))

        vol_per_atom = (a_lat**3) / 10.0  # Z=2 * 5 atoms = 10 atoms/cell
        tol = em.radius_a / 1.38
        candidates.append(
            MaterialCandidate(
                formula=f"{m_sym}H4",
                family=PrototypeFamily.MH4,
                space_group="Im-3m",
                pressure_gpa=0.0,
                dimensionality=3,
                lattice_a_angstrom=round(a_lat, 3),
                volume_per_atom_a3=round(vol_per_atom, 3),
                lambda_epc=round(lam, 3),
                omega_log_k=round(w_log, 1),
                omega_2_k=round(w_2, 1),
                dos_ef_states_ev_atom=round(dos_ef, 3),
                fermi_energy_ev=round(6.8 * (3.60 / a_lat), 2),
                superfluid_stiffness_k=round(1500.0 * (3.60 / a_lat), 1),
                e_hull_mev_atom=round(hull, 1),
                hull_reference_size=400,
                has_light_hydrogen_modes=True,
                anharmonicity_index=round(anh, 3),
                steric_tolerance=round(tol, 3),
                source_ref="arXiv:2511.04222" if m_sym in anchors else "generated:MH4",
                notes="Im-3m PtHg4-type cubic hydride; H at 8c (1/4,1/4,1/4).",
            )
        )
    return candidates


def generate_xyb6c6_clathrates() -> list[MaterialCandidate]:
    """Generate boron-carbon sodalite clathrates XYB6C6 (arXiv:1708.03483, 2512.05497).

    Key physics from arXiv:2512.05497:
    - Average guest oxidation state near +1.5 (e.g., Rb+1 + Sr+2 -> +1.5; Rb+1 + Pb+2 -> +1.5)
      places the Fermi level inside the high-DOS B-C sp3 bonding peak, doubling Tc vs +2.0 (SrB3C3).
    - Rigid covalent B-C cages keep E_hull remarkably low (often 0-20 meV/atom, quenchable to 1 atm!)
      AND keep N(E_F) moderate (~0.35-0.55), avoiding the severe RPA mu* penalty of d-band hydrides!
    """
    candidates: list[MaterialCandidate] = []
    monovalent = ["Li", "Na", "K", "Rb", "Cs", "Tl"]
    divalent = ["Mg", "Ca", "Sr", "Ba", "Pb", "Sn"]
    trivalent = ["Sc", "Y", "La"]

    # 1. Pure divalent XB3C3 (written as X2B6C6 -> XB3C3, avg ox = +2.0)
    pairs: list[tuple[str, str, str]] = []
    for y in divalent:
        pairs.append((y, y, f"{y}B3C3"))
    # 2. Mixed +1/+2 -> avg oxidation state +1.5 (sweet spot from arXiv:2512.05497!)
    for x in monovalent:
        for y in divalent:
            pairs.append((x, y, f"{x}{y}B6C6"))
    # 3. Mixed +1/+3 -> avg oxidation state +2.0 with polar guest tuning
    for x in ["K", "Rb", "Cs"]:
        for y in trivalent:
            pairs.append((x, y, f"{x}{y}B6C6"))

    for x_sym, y_sym, formula in pairs:
        ex, ey = ELEMENTS[x_sym], ELEMENTS[y_sym]
        avg_r = 0.5 * (ex.radius_a + ey.radius_a)
        avg_ox = 0.5 * (ex.valence + ey.valence)
        avg_en = 0.5 * (ex.en + ey.en)

        # Ideal cage guest radius for B6C6 truncated octahedron is ~2.10-2.25 A (Sr=2.15, RbPb avg=2.12)
        tol = avg_r / 2.12
        # Lattice parameter anchored to SrB3C3 (4.95 A) and RbPbB6C6 (5.06 A)
        a_lat = 4.95 + 0.36 * (avg_r - 2.15)
        vol_per_atom = (a_lat**3) / 14.0  # 2 guests + 6 B + 6 C = 14 atoms/cell

        # Hole doping at avg_ox = +1.5 peaks N(E_F) and sp3 C/B coupling (arXiv:2512.05497)
        ox_boost = 1.48 if abs(avg_ox - 1.5) < 0.05 else 1.0
        # Heavy/polarizable p-block guests (Pb, Sn, Tl) soften sp3 hybridization slightly & boost C-state DOS
        p_block_boost = 1.12 if (x_sym in ("Tl",) or y_sym in ("Pb", "Sn")) else 1.0

        # Base anchored to SrB3C3 (lam=0.95, w_log=750, Tc~43 K) and RbPbB6C6 (lam=1.42, w_log=780, Tc~88 K)
        lam = 0.94 * ox_boost * p_block_boost * math.exp(-2.8 * (tol - 1.0) ** 2)
        # Smaller lattice stiffens covalent B-C phonons!
        w_log = 760.0 * ((4.98 / a_lat) ** 1.35)
        w_2 = w_log * 1.30
        dos_ef = 0.38 * (1.26 if abs(avg_ox - 1.5) < 0.05 else 1.0) * (1.05 if p_block_boost > 1 else 1.0)

        # Guest size mismatch drives hull distance; Sr/Ca/Ba/K/Rb/Cs/Pb/La fit the sodalite cage well
        hull = 4.0 + 48.0 * abs(tol - 1.0) + (6.0 if x_sym != y_sym else 0.0)
        if avg_r < 1.72:
            hull += 28.0  # Rattling small guest destabilizes cage at 0 GPa

        anh_stab = (abs(avg_ox - 1.5) < 0.05) and (y_sym in ("Pb", "Sn", "Sr", "Ba")) and (0.88 <= tol <= 1.16)
        anh_idx = 0.36 if anh_stab else (0.12 + 0.25 * abs(tol - 1.0))

        sg = "Pm-3n" if x_sym == y_sym else "Pm-3"
        candidates.append(
            MaterialCandidate(
                formula=formula,
                family=PrototypeFamily.XYB6C6,
                space_group=sg,
                pressure_gpa=0.0,
                dimensionality=3,
                lattice_a_angstrom=round(a_lat, 3),
                volume_per_atom_a3=round(vol_per_atom, 3),
                lambda_epc=round(lam, 3),
                omega_log_k=round(w_log, 1),
                omega_2_k=round(w_2, 1),
                dos_ef_states_ev_atom=round(dos_ef, 3),
                fermi_energy_ev=round(7.4 * (4.98 / a_lat), 2),
                superfluid_stiffness_k=round(1650.0 * (4.98 / a_lat), 1),
                e_hull_mev_atom=round(hull, 1),
                hull_reference_size=1050,
                has_light_hydrogen_modes=False,
                anharmonicity_index=round(min(0.65, anh_idx), 3),
                anharmonic_stabilizes_lattice=anh_stab,
                steric_tolerance=round(tol, 3),
                source_ref="arXiv:2512.05497" if formula in ("SrB3C3", "RbPbB6C6", "RbSrB6C6") else "generated:XYB6C6",
                notes=f"avg_ox=+{avg_ox:.1f}, avg_en={avg_en:.2f}, covalent B-C cage",
            )
        )
    return candidates


def generate_m4h_antiperovskites() -> list[MaterialCandidate]:
    """Generate Pm-3m few-hydrogen anti-perovskite hydrides M4H (arXiv:2301.09032)."""
    candidates: list[MaterialCandidate] = []
    hosts = ["Al", "Ga", "In", "Mg", "Sc", "Y", "La", "Nb", "Ta", "Pd", "Pt"]
    for m_sym in hosts:
        em = ELEMENTS[m_sym]
        a_lat = 4.08 + 0.90 * (em.radius_a - 1.43)
        vol_per_atom = (a_lat**3) / 5.0
        tol = em.radius_a / 1.43
        # Al4H anchor: lam=1.02, w_log=620 K, w_2=940 K, Tc~54 K
        mass_scale = (26.98 / em.mass) ** 0.22
        lam = 1.02 * math.exp(-1.5 * (tol - 1.0) ** 2) * (1.08 if m_sym in ("Al", "Ga", "Mg", "Nb") else 0.85)
        w_log = 620.0 * mass_scale * ((4.08 / a_lat) ** 1.1)
        w_2 = w_log * 1.48
        dos_ef = 0.35 * (1.5 if em.d_electrons > 0 else 1.0)
        hull = 18.0 + 35.0 * abs(tol - 1.0)
        candidates.append(
            MaterialCandidate(
                formula=f"{m_sym}4H",
                family=PrototypeFamily.M4H,
                space_group="Pm-3m",
                pressure_gpa=0.0,
                dimensionality=3,
                lattice_a_angstrom=round(a_lat, 3),
                volume_per_atom_a3=round(vol_per_atom, 3),
                lambda_epc=round(lam, 3),
                omega_log_k=round(w_log, 1),
                omega_2_k=round(w_2, 1),
                dos_ef_states_ev_atom=round(dos_ef, 3),
                fermi_energy_ev=round(8.5 * (4.08 / a_lat), 2),
                superfluid_stiffness_k=1700.0,
                e_hull_mev_atom=round(hull, 1),
                hull_reference_size=900,
                has_light_hydrogen_modes=True,
                anharmonicity_index=0.22,
                steric_tolerance=round(tol, 3),
                source_ref="arXiv:2301.09032" if m_sym == "Al" else "generated:M4H",
                notes="Pm-3m anti-perovskite metal-bonded hydride.",
            )
        )
    return candidates


def generate_hybrid_clathrates() -> list[MaterialCandidate]:
    """Generate frontier hybrid B-C-H clathrate candidates X(BH)3C3 / XY(B3C3H2).

    Design hypothesis: combine the rigid low-hull covalent B-C clathrate cage (low N_F -> low RPA mu*,
    zero external pressure) with interstitial/exohedral H vibrations (higher omega_log > 1100 K).
    """
    candidates: list[MaterialCandidate] = []
    guests = [
        ("Ca", "Ca", "CaB3C3H"),
        ("Sr", "Sr", "SrB3C3H"),
        ("Ba", "Ba", "BaB3C3H"),
        ("La", "La", "LaB3C3H"),
        ("K", "Sr", "KSrB6C6H2"),
        ("Rb", "Sr", "RbSrB6C6H2"),
        ("Rb", "Pb", "RbPbB6C6H2"),
        ("K", "Ca", "KCaB6C6H2"),
        ("K", "Pb", "KPbB6C6H2"),
        ("Cs", "Sr", "CsSrB6C6H2"),
        ("Na", "Ca", "NaCaB6C6H2"),
        ("Ca", "La", "CaLaB6C6H2"),
    ]
    for x_sym, y_sym, formula in guests:
        ex, ey = ELEMENTS[x_sym], ELEMENTS[y_sym]
        avg_r = 0.5 * (ex.radius_a + ey.radius_a)
        avg_ox = 0.5 * (ex.valence + ey.valence)
        tol = avg_r / 2.10
        a_lat = 5.02 + 0.34 * (avg_r - 2.12)
        vol_per_atom = (a_lat**3) / 16.0

        # Interstitial H boosts high-frequency optical weight (omega_log ~ 980-1220 K)
        # while covalent B-C keeps N(E_F) moderate (~0.45-0.60) so RPA mu* stays ~0.16-0.21!
        ox_opt = math.exp(-((avg_ox - 1.8) ** 2) / 0.55)
        lam = 1.15 + 0.65 * ox_opt * math.exp(-2.2 * (tol - 1.0) ** 2)
        w_log = 1040.0 * ((5.02 / a_lat) ** 1.35)
        w_2 = w_log * 1.42
        dos_ef = 0.46 + 0.14 * ox_opt
        hull = 16.0 + 42.0 * abs(tol - 1.0)

        candidates.append(
            MaterialCandidate(
                formula=formula,
                family=PrototypeFamily.HYBRID_CAGE,
                space_group="Pm-3" if x_sym != y_sym else "Pm-3n",
                pressure_gpa=0.0,
                dimensionality=3,
                lattice_a_angstrom=round(a_lat, 3),
                volume_per_atom_a3=round(vol_per_atom, 3),
                lambda_epc=round(lam, 3),
                omega_log_k=round(w_log, 1),
                omega_2_k=round(w_2, 1),
                dos_ef_states_ev_atom=round(dos_ef, 3),
                fermi_energy_ev=round(7.6 * (5.02 / a_lat), 2),
                superfluid_stiffness_k=1750.0,
                e_hull_mev_atom=round(hull, 1),
                hull_reference_size=350,  # Sparse hull -> gets honest reference-set penalty!
                has_light_hydrogen_modes=True,
                anharmonicity_index=0.28,
                anharmonic_stabilizes_lattice=False,
                steric_tolerance=round(tol, 3),
                source_ref="generated:hybrid_BCH_clathrate",
                notes="Frontier design: covalent B-C cage + H optical modes to dodge RPA mu* trap.",
            )
        )
    return candidates


def generate_all_candidates() -> list[MaterialCandidate]:
    """Generate the complete ambient-pressure candidate screening set."""
    all_cands: list[MaterialCandidate] = []
    all_cands.extend(generate_x2mh6_family())
    all_cands.extend(generate_mh4_family())
    all_cands.extend(generate_xyb6c6_clathrates())
    all_cands.extend(generate_m4h_antiperovskites())
    all_cands.extend(generate_hybrid_clathrates())
    return all_cands
