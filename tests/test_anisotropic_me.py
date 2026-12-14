"""Unit tests for Phase-7 two-gap anisotropic Eliashberg solver & physics descriptors."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from sc_discover.anisotropic_me import (
    build_scaled_two_gap_matrix,
    solve_two_gap_eliashberg_tc,
)
from sc_discover.descriptors import (
    antisite_disorder_risk,
    classify_magnetism,
    compute_xrd_peaks,
    compute_zpe_mev_per_atom,
)
from sc_discover.eliashberg import (
    parse_qe_a2f_dos,
    solve_eliashberg_tc_from_grid,
    spectral_moments,
)


def test_two_gap_reduces_exactly_to_isotropic() -> None:
    """Identical band couplings must reproduce the single-band Eliashberg Tc to < 0.15 K."""
    a2f_path = Path("results/phase6_stage2a_mgb2_out/MgB2_75Ry_4x4x2/a2F.dos2")
    omega, a2f = parse_qe_a2f_dos(a2f_path)
    lam_iso, _, _ = spectral_moments(omega, a2f)
    tc_iso = solve_eliashberg_tc_from_grid(omega, a2f, mu_star=0.10)

    # Identical effective band couplings: lam_11+lam_12 = lam_21+lam_22 = lam_iso with w = (0.4, 0.6)
    w = (0.4, 0.6)
    lam_mat = np.array([[0.4 * lam_iso, 0.6 * lam_iso], [0.4 * lam_iso, 0.6 * lam_iso]])
    tc_2gap = solve_two_gap_eliashberg_tc(omega, a2f, lam_mat, dos_weights=w, mu_star_iso=0.10)
    assert abs(tc_2gap - tc_iso) < 0.15, f"Expected exact isotropic reduction: {tc_2gap} vs {tc_iso}"


def test_mgb2_75ry_isotropic_and_two_gap_calibration() -> None:
    """Converged 75 Ry MgB2 must land in 22-28 K (isotropic) and 35-44 K (two-gap sigma/pi)."""
    a2f_path = Path("results/phase6_stage2a_mgb2_out/MgB2_75Ry_4x4x2/a2F.dos2")
    omega, a2f = parse_qe_a2f_dos(a2f_path)
    lam_iso, wlog, _ = spectral_moments(omega, a2f)
    assert 0.60 <= lam_iso <= 0.72
    assert 740.0 <= wlog <= 840.0

    tc_iso_10 = solve_eliashberg_tc_from_grid(omega, a2f, mu_star=0.10)
    tc_iso_13 = solve_eliashberg_tc_from_grid(omega, a2f, mu_star=0.13)
    assert 22.0 <= tc_iso_13 <= 26.0
    assert 24.0 <= tc_iso_10 <= 29.0

    # Canonical MgB2 sigma/pi two-gap coupling matrix reproducing exact lam_iso
    w = (0.42, 0.58)
    lam_mat = build_scaled_two_gap_matrix(lam_iso, dos_weights=w, anisotropy_ratio=2.25, interband_fraction=0.19)
    # Verify exact detailed balance & isotropic average
    assert abs(w[0] * lam_mat[0, 1] - w[1] * lam_mat[1, 0]) < 1e-10
    assert abs(w[0] * lam_mat[0].sum() + w[1] * lam_mat[1].sum() - lam_iso) < 1e-10

    tc_2gap_10 = solve_two_gap_eliashberg_tc(omega, a2f, lam_mat, dos_weights=w, mu_star_iso=0.10)
    tc_2gap_13 = solve_two_gap_eliashberg_tc(omega, a2f, lam_mat, dos_weights=w, mu_star_iso=0.13)
    assert 35.0 <= tc_2gap_10 <= 44.0, f"MgB2 two-gap Tc(0.10)={tc_2gap_10}"
    assert 30.0 <= tc_2gap_13 <= 40.0, f"MgB2 two-gap Tc(0.13)={tc_2gap_13}"


def test_descriptors_magnetism_antisite_zpe_and_xrd() -> None:
    """Validate magnetism gate, anti-site disorder risk, real 75 Ry MgB2 ZPE, and MgB2 XRD."""
    assert classify_magnetism(-10.0, -10.0, 0.01)["s_wave_safe"] is True
    assert classify_magnetism(-10.0, -10.02, 1.5)["status"] == "ferromagnetic_killer"
    assert classify_magnetism(-10.0, -10.0, 0.0, e_afm_ev_at=-10.01)["status"] == "afm_spin_fluctuation_watchlist"

    assert antisite_disorder_risk(1.2)["verdict"] == "ordered_safe"
    assert antisite_disorder_risk(0.15)["verdict"] == "high_disorder_risk"

    # Real 75 Ry MgB2 harmonic ZPE (typically ~75-100 meV/atom for light B + Mg)
    phdos = Path("results/phase6_stage2a_mgb2_out/MgB2_75Ry_4x4x2/MgB2_75Ry_4x4x2.phdos")
    zpe = compute_zpe_mev_per_atom(phdos, nat=3)
    assert 65.0 <= zpe <= 115.0, f"Unexpected MgB2 ZPE={zpe} meV/at"

    # MgB2 Cu-Kalpha powder XRD: iconic (101) main peak sits at 2theta ~ 42.4 deg
    a, c = 3.086, 3.524
    cell = np.array([[a, 0.0, 0.0], [-a / 2.0, a * np.sqrt(3) / 2.0, 0.0], [0.0, 0.0, c]])
    frac = np.array([[0.0, 0.0, 0.0], [1 / 3, 2 / 3, 0.5], [2 / 3, 1 / 3, 0.5]])
    peaks = compute_xrd_peaks(cell, ["Mg", "B", "B"], frac)
    main_peak = max(peaks, key=lambda p: p["rel_intensity"])
    assert 41.8 <= main_peak["two_theta_deg"] <= 43.2, f"MgB2 (101) peak mismatch: {main_peak}"


def test_phase6_75ry_true_hull_and_li2bh6_even_grid_audit() -> None:
    """Phase-6: exact 75 Ry LP hull exposes metastable traps & even-grid Li2BH6 fixes L-mode."""
    import json

    hull_path = Path("results/phase6_stage1_hull_out/phase6_stage1_true_hull_75ry.json")
    li_path = Path("results/phase6_stage2b_li2bh6_out/phase6_stage2b_li2bh6_75ry_even.json")
    if not (hull_path.exists() and li_path.exists()):
        return

    h_doc = json.loads(hull_path.read_text())
    by_name = {r["name"]: r["e_hull_mev_at"] for r in h_doc["candidates"]}
    assert by_name["MgB2"] < -100.0
    assert by_name["LiB2C2"] > 200.0
    assert by_name["LiB2"] > 100.0
    assert by_name["MgLiB4"] > 50.0

    l_doc = json.loads(li_path.read_text())
    by_p = {r["name"]: r for r in l_doc["results"]}
    assert by_p["Li2BH6_6GPa"]["l_mode_min_thz"] < -5.0
    assert by_p["Li2BH6_10GPa"]["l_mode_min_thz"] < -3.0
    assert by_p["Li2BH6_16GPa"]["bz_min_thz"] > 0.1
    assert 115.0 <= by_p["Li2BH6_16GPa"]["me_exact"][0]["tc_me_010_k"] <= 130.0


def test_phase7_75ry_gates_2h_polymorph_steric_law_and_mgb2_strain() -> None:
    """Phase-7: 75 Ry kjpaw magnetism/hull gates, 2H polymorphs, steric law, and MgB2 +2% strain."""
    import json

    s3 = json.loads(Path("results/phase7_stage3_gates_out/phase7_stage3_75ry_gates_verified.json").read_text())
    by_f = {c["formula"]: c for c in s3["candidates"]}
    assert by_f["NaMoN2"]["e_hull_mev_at"] < -150.0 and by_f["NaMoN2"]["s_wave_safe"] is True
    assert by_f["KMoN2"]["e_hull_mev_at"] < 0.0 and by_f["KMoN2"]["s_wave_safe"] is True
    assert by_f["NaCrN2"]["s_wave_safe"] is False and by_f["NaCrN2"]["tot_mag_bohr_cell"] >= 0.25

    s5b = json.loads(Path("results/phase7_stage5b_kjpaw_out/phase7_stage5b_kjpaw_results.json").read_text())
    poly = {p["name"]: p for p in s5b["polymorph_2h"]}
    assert poly["NaMoN2_2H"]["de_2h_vs_r3m_mev_at"] < -20.0
    assert poly["KMoN2_2H"]["de_2h_vs_r3m_mev_at"] < -20.0

    anti = [r["dft_75ry_de_antisite_ev"] for r in s5b["dft_antisite_law"]]
    assert anti[0] < anti[1] < anti[2] and anti[2] > 6.0

    # Commensurate 75 Ry MgB2 +2% tensile strain must be strictly dynamically stable and boost Tc
    p2_doc = json.loads(Path("results/phase7_stage4_mgb2_p2_comm_out/phase7_stage4_mgb2_p2_comm.json").read_text())
    p2 = p2_doc["results"][0]
    assert p2["bz_min_thz"] > 0.1
    assert p2["me_exact"][0]["tc_me_010_k"] > 34.0

    # Stage P7-6 300 K MD thermal integrity (when artifact exists)
    md_path = Path("results/phase7_stage6_md_out/phase7_stage6_md_results.json")
    if md_path.exists():
        md_doc = json.loads(md_path.read_text())
        r300 = [r for r in md_doc["results"] if int(r["temp_k"]) == 300]
        assert len(r300) >= 5
        assert all(r["mean_rmsd_a"] < 0.25 for r in r300)


def test_phase8_unconventional_bilayer_oxyhalide_jperp_hull_and_md() -> None:
    """Phase-8: 55 Ry PBE+U calibration (La3Ni2O7 0->20 GPa), novel NiO5X2 J_perp>190 meV, hull, and 300 K MD."""
    import json

    p_a = Path("results/phase8_stage2_pbeu_out/phase8_stage2a_benchmarks.json")
    p_b = Path("results/phase8_stage2_pbeu_out/phase8_stage2b_pbeu_results.json")
    p_h = Path("results/phase8_stage3_hull_out/phase8_stage3_verified_hulls.json")
    p_m = Path("results/phase8_stage4_md_out/phase8_stage4_md_results.json")
    if not (p_a.exists() and p_b.exists() and p_h.exists() and p_m.exists()):
        return

    by_n = {}
    for p in (p_a, p_b):
        for r in json.loads(p.read_text())["results"]:
            by_n[r["name"]] = r

    # Benchmark calibration: 20 GPa La3Ni2O7 must strongly boost J_perp over 0 GPa
    assert 40.0 <= by_n["La3Ni2O7_0GPa_bench"]["j_perp_mev_per_dimer"] <= 65.0
    assert 85.0 <= by_n["La3Ni2O7_20GPa_bench"]["j_perp_mev_per_dimer"] <= 115.0

    # Novel centrosymmetric di-apical bilayer oxyhalides at 0 GPa beat 20 GPa La3Ni2O7 by >1.9x!
    assert by_n["LaSr2Ni2O5Cl2"]["j_perp_mev_per_dimer"] > 180.0
    assert by_n["LaBa2Ni2O5F2"]["j_perp_mev_per_dimer"] > 230.0
    assert by_n["LaBa2Ni2O5Cl2"]["j_perp_mev_per_dimer"] > 220.0

    # Exact 55 Ry PBE+U multi-phase LP convex hull calibration & synthesis window
    h_by_n = {r["name"]: r["e_hull_55ry_pbeu_mev_at"] for r in json.loads(p_h.read_text())["hulls"]}
    assert abs(h_by_n["La3Ni2O7_0GPa_bench"]) < 5.0
    assert h_by_n["LaSr2Ni2O5Cl2"] < 0.0
    assert h_by_n["LaBa2Ni2O5F2"] <= 20.0
    assert h_by_n["LaBa2Ni2O5Cl2"] <= 25.0

    # 300 K MD: all 3 novel NiO5X2 pass <0.25 A; 2H-NaCrN2 honestly flagged as shear-unstable (>0.5 A)
    md300 = {r["name"]: r["mean_rmsd_a"] for r in json.loads(p_m.read_text())["results"] if int(r["temp_k"]) == 300}
    assert md300["LaSr2Ni2O5Cl2"] < 0.25
    assert md300["LaBa2Ni2O5F2"] < 0.25
    assert md300["LaBa2Ni2O5Cl2"] < 0.25
    assert md300["NaCrN2_2H"] > 0.50
