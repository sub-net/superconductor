"""Export a curated 16-crystal batch (controls + top novel candidates) for Colab G4 GPU screening."""

from __future__ import annotations

import json
from pathlib import Path

from sc_discover.generator import generate_all_candidates
from sc_discover.qe_export import write_cif

TARGET_FORMULAS = [
    # Controls & literature anchors
    "SrB3C3",       # Synthesized B-C clathrate (0 GPa recoverable)
    "RbPbB6C6",     # arXiv:2512.05497 (+1.5 ox, quantum-stabilized)
    "Al4H",         # arXiv:2301.09032 (anti-perovskite)
    "Mg2IrH6",      # arXiv:2411.15683 / 2610.12563 / 2611.39233
    "PdH4",         # arXiv:2511.04222 (Im-3m MH4)
    "PtH4",         # arXiv:2511.04222
    # Novel +1.5-valence B-C clathrates (0 arXiv hits!)
    "CsSnB6C6",
    "CsPbB6C6",
    "RbSnB6C6",
    "KPbB6C6",
    "KCaB6C6",
    "TlBaB6C6",
    # Novel H-intercalated B-C-H clathrate hypotheses (0 arXiv hits!)
    "SrB3C3H",
    "CaB3C3H",
    "RbPbB6C6H2",
    "KCaB6C6H2",
    # Additional ternary hydride & clathrate comparisons
    "Mg2RhH6",
    "RbSrB6C6",
]


def export_batch(out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    by_formula = {c.formula: c for c in generate_all_candidates()}
    manifest = []
    for formula in TARGET_FORMULAS:
        cand = by_formula.get(formula)
        if cand is None:
            print(f"WARN: {formula} not in generator")
            continue
        cif_path = out_dir / f"{formula}.cif"
        d_min = write_cif(cand, cif_path)
        manifest.append(
            {
                "formula": cand.formula,
                "family": cand.family.value,
                "space_group": cand.space_group,
                "initial_a": cand.lattice_a_angstrom,
                "min_dist_init": round(d_min, 4),
                "cif_file": cif_path.name,
            }
        )
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"Exported {len(manifest)} CIFs to {out_dir}")
    return manifest_path


if __name__ == "__main__":
    export_batch(Path("results/colab_batch"))
