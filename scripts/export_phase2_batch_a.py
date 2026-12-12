"""Phase-2 Batch A generator: 38 ambient-pressure complex hydrides (F-43m XYMH6 / Fm-3m X2MH6),
LaBeH8-type ternary superhydrides, and Be-B-C stiff covalent cages.
All heavy/toxic elements (Hg, Tl, Pb, Be, Os, Ir, Cd) explicitly included when stable.
"""

from __future__ import annotations

import json
from pathlib import Path

from scripts.export_round2_batch import write_general_cif
from scripts.export_round3_batch import _conv_to_fcc_prim, build_fm3m_cage

OUT_DIR = Path("results/phase2_batch_a")


def build_xymh6_f43m(x_el: str, y_el: str, m_el: str, a: float, x_h: float = 0.245):
    """Build exact 9-atom FCC primitive cell of F-43m (#216) XYMH6 (or Fm-3m when X==Y).

    Conventional Wyckoff coordinates:
      M (4a): (0, 0, 0)
      X (4c): (1/4, 1/4, 1/4)
      Y (4d): (3/4, 3/4, 3/4)
      H (24f): (+/-x_h, 0, 0), (0, +/-x_h, 0), (0, 0, +/-x_h)
    """
    h = 0.5 * a
    cell = ((0.0, h, h), (h, 0.0, h), (h, h, 0.0))
    conv = [
        (m_el, (0.0, 0.0, 0.0)),
        (x_el, (0.25, 0.25, 0.25)),
        (y_el, (0.75, 0.75, 0.75)),
        ("H", (x_h, 0.0, 0.0)),
        ("H", (1.0 - x_h, 0.0, 0.0)),
        ("H", (0.0, x_h, 0.0)),
        ("H", (0.0, 1.0 - x_h, 0.0)),
        ("H", (0.0, 0.0, x_h)),
        ("H", (0.0, 0.0, 1.0 - x_h)),
    ]
    atoms = [(s, _conv_to_fcc_prim(*p)) for s, p in conv]
    return cell, atoms


def build_xbeh8_fm3m(x_el: str, a: float, u_h: float = 0.125):
    """Build 10-atom FCC primitive cell of Fm-3m LaBeH8 prototype.

    X at 4a (0,0,0), Be at 4b (1/2,1/2,1/2), H at 32f (0.5 +/- u_h, ... -> BeH8 cube/cage).
    """
    h = 0.5 * a
    cell = ((0.0, h, h), (h, 0.0, h), (h, h, 0.0))
    conv = [
        (x_el, (0.0, 0.0, 0.0)),
        ("Be", (0.5, 0.5, 0.5)),
    ]
    for s1 in (-1, 1):
        for s2 in (-1, 1):
            for s3 in (-1, 1):
                conv.append(("H", (0.5 + s1 * u_h, 0.5 + s2 * u_h, 0.5 + s3 * u_h)))
    atoms = [(s, _conv_to_fcc_prim(*p)) for s, p in conv]
    return cell, atoms


def build_be_bc_clathrate(guest: str, a: float, mode: str):
    """Build Be-substituted 10-atom B-C clathrate (Be replacing 1 B -> extra hole + lighter mass!)."""
    cell, atoms = build_fm3m_cage(guest, a, extra_b_on_c=1 if mode == "BeB2C7" else 0)
    new_atoms = list(atoms)
    # Replace first B atom at 8c with Be
    for i, (s, p) in enumerate(new_atoms):
        if s == "B":
            new_atoms[i] = ("Be", p)
            break
    return cell, new_atoms


def export_phase2_batch_a() -> list[dict]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    specs = []

    # 1. Experimental & 2025-2026 benchmarks in X2MH6 / XYMH6 (6 crystals)
    for name, x, y, m, a, xh in [
        ("Mg2FeH6",  "Mg", "Mg", "Fe", 6.44, 0.242),  # Exp 1 atm insulator (E_hull = 0)
        ("Mg2RuH6",  "Mg", "Mg", "Ru", 6.63, 0.252),  # Exp 1 atm insulator (E_hull = 0)
        ("Mg2OsH6",  "Mg", "Mg", "Os", 6.68, 0.253),  # Exp 1 atm insulator (E_hull = 0)
        ("MgAlFeH6", "Mg", "Al", "Fe", 6.24, 0.245),  # arXiv:2507.19768 ~130 K benchmark!
        ("Mg2RhH6",  "Mg", "Mg", "Rh", 6.65, 0.252),  # 2026 synthesized ~30 GPa 24-42 K
        ("Mg2IrH6",  "Mg", "Mg", "Ir", 6.68, 0.254),  # 160 K naive / 120 K RPA benchmark
    ]:
        cell, atoms = build_xymh6_f43m(x, y, m, a, xh)
        specs.append((name, "P2A_XYMH6_Benchmark", cell, atoms))

    # 2. Novel 19-electron doped XY(Fe/Ru/Os)H6 (20 novel 0-arXiv-hit crystals!)
    for name, x, y, m, a, xh in [
        ("MgAlRuH6", "Mg", "Al", "Ru", 6.42, 0.252),
        ("MgAlOsH6", "Mg", "Al", "Os", 6.46, 0.254),
        ("MgGaFeH6", "Mg", "Ga", "Fe", 6.32, 0.245),
        ("MgGaRuH6", "Mg", "Ga", "Ru", 6.48, 0.252),
        ("MgGaOsH6", "Mg", "Ga", "Os", 6.52, 0.254),
        ("MgInFeH6", "Mg", "In", "Fe", 6.50, 0.242),
        ("MgInRuH6", "Mg", "In", "Ru", 6.66, 0.250),
        ("MgInOsH6", "Mg", "In", "Os", 6.70, 0.252),
        ("MgTlFeH6", "Mg", "Tl", "Fe", 6.58, 0.240),
        ("MgTlRuH6", "Mg", "Tl", "Ru", 6.74, 0.248),
        ("MgTlOsH6", "Mg", "Tl", "Os", 6.78, 0.250),
        ("MgScRuH6", "Mg", "Sc", "Ru", 6.62, 0.250),
        ("MgScOsH6", "Mg", "Sc", "Os", 6.66, 0.252),
        ("MgYOsH6",  "Mg", "Y",  "Os", 6.82, 0.248),
        ("BeAlFeH6", "Be", "Al", "Fe", 5.95, 0.252),
        ("BeAlRuH6", "Be", "Al", "Ru", 6.14, 0.258),
        ("BeAlOsH6", "Be", "Al", "Os", 6.18, 0.260),
        ("CaAlOsH6", "Ca", "Al", "Os", 6.72, 0.248),
        ("ZnAlOsH6", "Zn", "Al", "Os", 6.38, 0.254),
        ("HgAlOsH6", "Hg", "Al", "Os", 6.62, 0.250),
    ]:
        cell, atoms = build_xymh6_f43m(x, y, m, a, xh)
        specs.append((name, "P2A_XYMH6_Novel19e", cell, atoms))

    # 3. Novel heavy/light cation-tuned X2(Ir/Rh/Pt)H6 & XY(Ir/Rh)H6 (8 crystals)
    for name, x, y, m, a, xh in [
        ("Be2IrH6",  "Be", "Be", "Ir", 6.08, 0.262),
        ("Zn2IrH6",  "Zn", "Zn", "Ir", 6.48, 0.255),
        ("Cd2IrH6",  "Cd", "Cd", "Ir", 6.76, 0.248),
        ("Hg2IrH6",  "Hg", "Hg", "Ir", 6.80, 0.248),
        ("BeMgIrH6", "Be", "Mg", "Ir", 6.38, 0.258),
        ("MgCaIrH6", "Mg", "Ca", "Ir", 6.90, 0.246),
        ("MgAlRhH6", "Mg", "Al", "Rh", 6.44, 0.252),  # 20 e- electron-doped RhH6
        ("Mg2PtH6",  "Mg", "Mg", "Pt", 6.72, 0.252),  # 20 e- PtH6
    ]:
        cell, atoms = build_xymh6_f43m(x, y, m, a, xh)
        specs.append((name, "P2A_X2MH6_Tuned", cell, atoms))

    # 4. Pre-compressed XBeH8 & Be-B-C cages (6 crystals)
    for name, x, a in [
        ("LaBeH8", "La", 5.45),
        ("BaBeH8", "Ba", 5.60),
        ("PbBeH8", "Pb", 5.52),
        ("TlBeH8", "Tl", 5.55),
    ]:
        cell, atoms = build_xbeh8_fm3m(x, a, u_h=0.145)
        specs.append((name, "P2A_XBeH8", cell, atoms))

    for name, g, a, mode in [
        ("PbBeB2C7", "Pb", 7.04, "BeB2C7"),
        ("TlBeBC8",  "Tl", 7.00, "BeBC8"),
    ]:
        cell, atoms = build_be_bc_clathrate(g, a, mode)
        specs.append((name, "P2A_BeBC_Clathrate", cell, atoms))

    manifest = []
    for name, fam, cell, atoms in specs:
        cif_path = OUT_DIR / f"{name}.cif"
        d_min = write_general_cif(name, cell, atoms, cif_path)
        manifest.append({
            "formula": name,
            "family": fam,
            "n_atoms": len(atoms),
            "min_dist_init": round(d_min, 4),
            "cif_file": cif_path.name,
        })
        print(f"  {name:10s} | {fam:20s} | N={len(atoms):2d} | d_min={d_min:.3f} A")

    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Exported {len(manifest)} Phase-2 Batch A CIFs to {OUT_DIR}")
    return manifest


if __name__ == "__main__":
    export_phase2_batch_a()
