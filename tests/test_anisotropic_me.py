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
