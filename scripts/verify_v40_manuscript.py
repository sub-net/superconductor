"""Automated manuscript-versus-JSON regression verifier for v4.0 (0.00 CU).

Checks the complete Extended Data Table 5 FLEX matrix (including five-channel
daggered endpoints), Extended Data Table 4 Wannier90 squared-cost PAW RMSEs and
3D d_{z^2} bounds, key Extended Data Table 2 curvatures and descendant energies,
and critical provenance assertions in paper/manuscript.tex against the archived
JSON files in results/phase10_v4_out/. Exits non-zero on any discrepancy.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V4 = ROOT / "results/phase10_v4_out"
TEX = (ROOT / "paper/manuscript.tex").read_text()


def must_contain(snippet: str, label: str) -> None:
    if snippet not in TEX:
        raise AssertionError(f"MISSING in manuscript.tex [{label}]: {snippet!r}")


def main() -> None:
    f24 = json.loads((V4 / "v40_flex_24_crossover.json").read_text())
    fmc = json.loads((V4 / "v40_multichannel_flex.json").read_text())
    wsb = json.loads((V4 / "v40_ccce_ws_bound.json").read_text())
    psec = json.loads((V4 / "v40_polar_sector_audit.json").read_text())
    j4a1 = json.loads((V4 / "v40_job4a1_matched_curvature.json").read_text())
    j4a2 = json.loads((V4 / "v40_job4a2_sensitivity.json").read_text())
    j4d = json.loads((V4 / "v40_job4d_decisive_controls.json").read_text())
    j4e = json.loads((V4 / "v40_job4e_c2_converged_pdos.json").read_text())
    j4g2 = json.loads((V4 / "v40_job4g2_c2_converged.json").read_text())
    j4g3 = json.loads((V4 / "v40_job4g3_c2_polished.json").read_text())
    j4i2 = json.loads((V4 / "v40_job4i2_c222_converged.json").read_text())
    j4j = json.loads((V4 / "v40_job4j_decisive_c2_vs_c2c.json").read_text())
    phon = json.loads((V4 / "v40_ccce_pbeu_phonons.json").read_text())

    # 1. Verify ALL Extended Data Table 5 FLEX entries (including daggered 5-channel endpoints)
    for r in fmc["runs"]:
        if r.get("model") != "W90":
            ev = r["eigenvalues"]
            row_vals = (
                f"${r['alpha_stoner_final_raw']:.3f}$ & ${ev['A1g']:.3f}$ & ${ev['B1g']:.3f}$"
                f" & ${ev['B2g']:.3f}$ & ${ev['A2g']:.3f}$ & ${ev['Eu_triplet']:.3f}$"
            )
            must_contain(row_vals, f"ED Table 5 control {r['model']}")

    nk24_5ch = {
        round(float(r["y"]), 3): r["eigenvalues"]
        for r in fmc["runs"]
        if r.get("model") == "W90" and r.get("nk") == 24 and abs(float(r["u_ev"]) - 2.6) < 1e-6
    }

    for y in (0.0, 0.2, 0.3, 0.4, 0.5):
        rs = sorted([r for r in f24["runs_nk24"] if abs(r["y"] - y) < 1e-6], key=lambda x: x["u_ev"])
        al = "/".join(f"{r['alpha_stoner_final_raw']:.3f}" for r in rs)
        a1 = "/".join(f"{r['lambda_A1g']:.3f}" for r in rs)
        b1 = "/".join(f"{r['lambda_B1g']:.3f}" for r in rs)
        if round(y, 3) in nk24_5ch:
            ev = nk24_5ch[round(y, 3)]
            full_row = (
                f"${al}$ & ${a1}$ & ${b1}$ & ${ev['B2g']:.3f}^\\dagger$"
                f" & ${ev['A2g']:.3f}^\\dagger$ & ${ev['Eu_triplet']:.3f}^\\dagger$"
            )
            must_contain(full_row, f"ED Table 5 W90 nk=24 y={y} (full 5-channel)")
        else:
            must_contain(f"${al}$ & ${a1}$ & ${b1}$ & --- & --- & ---", f"ED Table 5 W90 nk=24 y={y}")

    rs28 = sorted(f24["checks_nk28"], key=lambda x: x["u_ev"])
    al28 = "/".join(f"{r['alpha_stoner_final_raw']:.3f}" for r in rs28)
    a128 = "/".join(f"{r['lambda_A1g']:.3f}" for r in rs28)
    b128 = "/".join(f"{r['lambda_B1g']:.3f}" for r in rs28)
    must_contain(f"${al28}$ & ${a128}$ & ${b128}$ & --- & --- & ---", "ED Table 5 W90 nk=28 y=0.3")

    # 2. Verify Extended Data Table 4 squared-cost Ccce RMSEs, glide splits & 3D bounds
    m_orig = wsb["models"]["orig_hr"]
    m_rot = wsb["models"]["rot_hr_ws"]
    must_contain(
        f"${m_orig['paw_path_19pt']['rmse_all_mev']:.1f} / {m_orig['paw_path_19pt']['rmse_mid_mev']:.1f} / {m_orig['paw_path_19pt']['rmse_frozen_mev']:.2f}$",
        "ED Table 4 Ccce orig path RMSE",
    )
    must_contain(
        f"${m_orig['paw_offplane_6pt']['rmse_all_mev']:.1f} / {m_orig['paw_offplane_6pt']['rmse_frozen_mev']:.2f}\\text{{ meV}}$",
        "ED Table 4 Ccce orig offplane RMSE",
    )
    must_contain(f"${m_orig['glide_pair_max_split_mev']:.2f}\\text{{ meV}}$", "ED Table 4 Ccce orig glide split")
    must_contain(
        f"${m_rot['paw_path_19pt']['rmse_all_mev']:.1f} / {m_rot['paw_path_19pt']['rmse_mid_mev']:.1f} / {m_rot['paw_path_19pt']['rmse_frozen_mev']:.2f}$",
        "ED Table 4 Ccce rot WS path RMSE",
    )
    must_contain(
        f"${m_rot['paw_offplane_6pt']['rmse_all_mev']:.1f} / {m_rot['paw_offplane_6pt']['rmse_frozen_mev']:.2f}\\text{{ meV}}$",
        "ED Table 4 Ccce rot WS offplane RMSE",
    )
    must_contain(f"${m_rot['glide_pair_max_split_mev']:.4f}\\text{{ meV}}$", "ED Table 4 Ccce rot WS glide split")
    b_orig_up = math.ceil(m_orig["bound_128x128x24"]["rigorous_max_wz2_pct"] * 100.0) / 100.0
    b_rot_up = math.ceil(m_rot["bound_128x128x24"]["rigorous_max_wz2_pct"] * 100.0) / 100.0
    must_contain(
        f"$\\le {b_orig_up:.2f}\\%$ (${m_orig['bound_128x128x24']['sampled_max_wz2_pct']:.2f}\\%$)",
        "ED Table 4 orig 3D bound & sampled max",
    )
    must_contain(
        f"$\\le {b_rot_up:.2f}\\%$ (${m_rot['bound_128x128x24']['sampled_max_wz2_pct']:.2f}\\%$)",
        "ED Table 4 rot WS 3D bound & sampled max",
    )

    # 3. Verify Extended Data Table 2 curvatures, descendants, and key provenance assertions
    must_contain(f"${j4a1['derived']['mode0_central_0p005']['K_harm_ev_a2']:+.3f}\\text{{ eV \\AA}}^{{-2}}$", "ED Table 2 Q0 K_harm")
    must_contain(f"${j4d['partA_sh9']['pure_m1_p0p015']['K_harm_ev_a2']:+.3f}\\text{{ eV \\AA}}^{{-2}}$", "ED Table 2 Q1 50Ry 9kpt K_harm")
    must_contain(f"${j4a2['suites']['smear_0p008_U4_50ry']['m1_0p015']['K_harm_ev_a2']:+.3f}\\text{{ eV \\AA}}^{{-2}}$", "ED Table 2 Q1 dg008 U4 K_harm")
    must_contain(f"${j4a2['suites']['smear_0p008_U3_50ry']['m1_0p015']['K_harm_ev_a2']:+.3f}\\text{{ eV \\AA}}^{{-2}}$", "ED Table 2 Q1 dg008 U3 K_harm")
    must_contain(f"${j4a2['suites']['cutoff_55ry_U4_0p015']['m1_0p015']['K_harm_ev_a2']:+.3f}\\text{{ eV \\AA}}^{{-2}}$", "ED Table 2 Q1 55Ry K_harm")
    must_contain(f"${j4d['partB_sh18']['m1_p0p015_sh18']['K_harm_ev_a2']:+.3f}\\text{{ eV \\AA}}^{{-2}}$", "ED Table 2 Q1 18kpt K_harm")
    must_contain(
        f"${j4a1['derived']['mode2_onesided_0p040']['K_harm_ev_a2']:+.3f} / {j4d['partB_sh18']['m2_p0p030_sh18']['K_harm_ev_a2']:+.3f}\\text{{ eV \\AA}}^{{-2}}$",
        "ED Table 2 Q2 9/18kpt K_harm",
    )
    must_contain(f"${j4d['partA_sh9']['pure_m4_p0p010']['K_harm_ev_a2']:+.3f}\\text{{ eV \\AA}}^{{-2}}$", "ED Table 2 Q4 K_harm")
    de_c222 = j4i2["dE_vs_ccce_mev_cell"]
    de_c2c = j4j["runs"]["c2c_4h2"]["dE_vs_ccce_mev_cell"]
    de_inv = j4j["runs"]["c2_4g3_inv_sym"]["dE_vs_ccce_mev_cell"]
    de_c2 = j4j["runs"]["c2_4g3"]["dE_vs_ccce_mev_cell"]
    must_contain(
        f"${de_c222:.2f} / {de_c2c:.2f} / {de_inv:.2f} / {de_c2:.2f}\\text{{ meV/cell}}$",
        "ED Table 2 descendants dE (matched nosym 4J + 4I2)",
    )
    must_contain(f"{psec['mixed_pair_cosine_overlap_matched_base']:.4f}", "Polar sector cosine")
    must_contain(f"{j4e['c2_delta_e_perp_mev_per_bridge']:.1f}", "C2 167deg dE_perp")
    must_contain(f"{j4g2['delta_e_perp_mev_per_bridge']:.1f}", "C2 163deg dE_perp")
    must_contain(f"{j4g3['geom']['q_mass_metric_rel_parent']['Q4_ang']:.5f}", "C2 4G3 Q4 growth")
    must_contain(f"{phon['n_displacements']} symmetry-inequivalent", "Phonopy displacement count")
    must_contain("Sakakibara, H., Kitamine, N., Ochi, M. \\& Kuroki, K.", "Ref 4 Sakakibara2024 authors")
    must_contain("Unprecedented ordering of oxide and fluoride ions".lower(), "Ref 16 Wissel2018 subtitle")
    assert TEX.index("\\bibitem{Batatia2025}") < TEX.index("\\bibitem{Togo2023}"), "Bib order 27/28 inverted!"

    print("ALL v4.0 MANUSCRIPT-VS-JSON REGRESSION CHECKS PASSED (ZERO DISCREPANCIES)!")


if __name__ == "__main__":
    main()
