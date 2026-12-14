"""Compute Cu-Kalpha powder XRD signature peaks and two-gap anisotropic ME numbers for Phase 7."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from sc_discover.anisotropic_me import build_scaled_two_gap_matrix, solve_two_gap_eliashberg_tc
from sc_discover.descriptors import compute_xrd_peaks
from sc_discover.eliashberg import parse_qe_a2f_dos, solve_eliashberg_tc_from_grid, spectral_moments


def hex_cell(a: float, c: float) -> np.ndarray:
    return np.array(
        [
            [a, 0.0, 0.0],
            [-a / 2.0, a * np.sqrt(3.0) / 2.0, 0.0],
            [0.0, 0.0, c],
        ],
        dtype=float,
    )


def main() -> None:
    s2 = json.loads(Path("results/phase7_stage2_screen_out/phase7_stage2_124_screen.json").read_text())
    by_f = {r["formula"]: r for r in s2["results"]}

    xrd_tables: dict[str, list[dict]] = {}

    # 1. 2H-NaMoN2 (P63/mmc Delmas P2, a=2.931 A, c=11.813 A)
    frac_2h = np.array([
        [0.0, 0.0, 0.25], [0.0, 0.0, 0.75],
        [1 / 3, 2 / 3, 0.0], [2 / 3, 1 / 3, 0.5],
        [2 / 3, 1 / 3, 0.112], [2 / 3, 1 / 3, 0.888],
        [1 / 3, 2 / 3, 0.388], [1 / 3, 2 / 3, 0.612],
    ])
    xrd_tables["NaMoN2_2H"] = compute_xrd_peaks(
        hex_cell(2.931, 11.813), ["Na", "Na", "Mo", "Mo", "N", "N", "N", "N"], frac_2h, top_n=6
    )

    # 2. 2H-KMoN2 (P63/mmc Delmas P2, a=2.987 A, c=13.100 A)
    xrd_tables["KMoN2_2H"] = compute_xrd_peaks(
        hex_cell(2.987, 13.100), ["K", "K", "Mo", "Mo", "N", "N", "N", "N"], frac_2h, top_n=6
    )

    # 3. YRh3B2 (P6/mmm kagome)
    r_yrh = by_f["YRh3B2"]
    a_y, c_y = 0.5 * (r_yrh["lengths_a"][0] + r_yrh["lengths_a"][1]), r_yrh["lengths_a"][2]
    xrd_tables["YRh3B2_P6mmm"] = compute_xrd_peaks(
        hex_cell(a_y, c_y),
        ["Y", "Rh", "Rh", "Rh", "B", "B"],
        np.array([
            [0.0, 0.0, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5], [0.5, 0.5, 0.5],
            [1 / 3, 2 / 3, 0.0], [2 / 3, 1 / 3, 0.0],
        ]),
        top_n=6,
    )

    # 4. MgScB4 (P-6m2 superlattice)
    r_mgs = by_f["MgScB4"]
    a_m, c_m = 0.5 * (r_mgs["lengths_a"][0] + r_mgs["lengths_a"][1]), r_mgs["lengths_a"][2]
    zb1 = float(r_mgs["scaled_positions"][2][2]) % 1.0
    zb2 = (1.0 - zb1) % 1.0
    xrd_tables["MgScB4_P6m2"] = compute_xrd_peaks(
        hex_cell(a_m, c_m),
        ["Mg", "Sc", "B", "B", "B", "B"],
        np.array([
            [0.0, 0.0, 0.0], [0.0, 0.0, 0.5],
            [1 / 3, 2 / 3, zb1], [2 / 3, 1 / 3, zb1],
            [1 / 3, 2 / 3, zb2], [2 / 3, 1 / 3, zb2],
        ]),
        top_n=6,
    )

    # 5. MgB2 (0% bulk & +2% tensile epitaxial)
    frac_mgb2 = np.array([[0.0, 0.0, 0.0], [1 / 3, 2 / 3, 0.5], [2 / 3, 1 / 3, 0.5]])
    xrd_tables["MgB2_bulk_0pct"] = compute_xrd_peaks(hex_cell(3.0747, 3.5147), ["Mg", "B", "B"], frac_mgb2, top_n=6)
    xrd_tables["MgB2_epitaxial_p2pct"] = compute_xrd_peaks(hex_cell(3.1362, 3.4838), ["Mg", "B", "B"], frac_mgb2, top_n=6)

    # Coupled two-gap anisotropic Eliashberg on all available MgB2 a2F.dos2 spectra
    mgb2_spectra = [
        ("MgB2_eps_m3", -3.0, Path("results/phase7_stage4_mgb2_strain_out/MgB2_eps_m3/a2F.dos2")),
        ("MgB2_0pct_75Ry_comm", 0.0, Path("results/phase6_stage2a_mgb2_out/MgB2_75Ry_4x4x2/a2F.dos2")),
        ("MgB2_eps_p2_comm", +2.0, Path("results/phase7_stage4_mgb2_p2_comm_out/MgB2_eps_p2_comm/a2F.dos2")),
        ("MgB2_eps_p3", +3.0, Path("results/phase7_stage4_mgb2_strain_out/MgB2_eps_p3/a2F.dos2")),
        ("MgB2_eps_p5", +5.0, Path("results/phase7_stage4_mgb2_strain_out/MgB2_eps_p5/a2F.dos2")),
    ]
    twogap_rows = []
    for label, eps, p in mgb2_spectra:
        if not p.exists():
            continue
        w, a2f = parse_qe_a2f_dos(p)
        lam, wlog, w2 = spectral_moments(w, a2f)
        tc_iso_10 = solve_eliashberg_tc_from_grid(w, a2f, mu_star=0.10)
        tc_iso_13 = solve_eliashberg_tc_from_grid(w, a2f, mu_star=0.13)
        lam_mat = build_scaled_two_gap_matrix(lam, dos_weights=(0.42, 0.58), anisotropy_ratio=2.25, interband_fraction=0.19)
        tc_2g_10 = solve_two_gap_eliashberg_tc(w, a2f, lam_mat, dos_weights=(0.42, 0.58), mu_star_iso=0.10)
        tc_2g_13 = solve_two_gap_eliashberg_tc(w, a2f, lam_mat, dos_weights=(0.42, 0.58), mu_star_iso=0.13)
        twogap_rows.append({
            "label": label,
            "strain_pct": eps,
            "lambda_iso": round(lam, 4),
            "omega_log_k": round(wlog, 1),
            "tc_iso_010_k": round(tc_iso_10, 2),
            "tc_iso_013_k": round(tc_iso_13, 2),
            "tc_twogap_010_k": round(tc_2g_10, 2),
            "tc_twogap_013_k": round(tc_2g_13, 2),
        })

    out = {"xrd_cu_kalpha_deg": xrd_tables, "mgb2_strain_twogap": twogap_rows}
    out_path = Path("results/phase7_xrd_and_twogap.json")
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Wrote {out_path}")
    for k, peaks in xrd_tables.items():
        top3 = ", ".join(f"{p['two_theta_deg']}° ({p['rel_intensity']:.0f}%)" for p in sorted(peaks, key=lambda x: -x["rel_intensity"])[:3])
        print(f"  XRD {k:22s}: {top3}")
    for r in twogap_rows:
        print(f"  ME  {r['label']:22s} ({r['strain_pct']:+4.1f}%): lam={r['lambda_iso']:.3f} wlog={r['omega_log_k']:.0f}K | iso={r['tc_iso_013_k']}-{r['tc_iso_010_k']} K | 2-gap={r['tc_twogap_013_k']}-{r['tc_twogap_010_k']} K")


if __name__ == "__main__":
    main()
