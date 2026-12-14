"""Unit tests for Phase-10 4-orbital self-consistent Matsubara FLEX + linearized Eliashberg solver."""

from __future__ import annotations

import numpy as np

from sc_discover.rpa_bilayer import (
    LA3NI2O7_20GPA_TB,
    BilayerTBParams,
    build_h4_grid,
    compute_chi0_tensor,
    solve_chemical_potential,
)
from sc_discover.flex_bilayer import (
    _compute_chi0_qvm,
    _fermionic_freqs,
    _g_kwn_to_rtau,
    _solve_mu_for_g,
    solve_bilayer_flex,
)


def test_flex_g0_subtraction_matches_analytic_mu_and_lindhard_chi0() -> None:
    """Exact analytic G_0 subtraction must reproduce chemical potential & static Lindhard chi0(M)."""
    nk, nw, T = 8, 64, 0.025
    ks = np.linspace(0.0, 2.0 * np.pi, nk, endpoint=False)
    kx, ky = np.meshgrid(ks, ks, indexing="ij")
    h_k = build_h4_grid(LA3NI2O7_20GPA_TB, kx, ky)
    evals0, evecs0 = np.linalg.eigh(h_k)

    mu_ref, evals_ref, evecs_ref = solve_chemical_potential(LA3NI2O7_20GPA_TB, nk=nk, temp_ev=T)
    chi0_ref = compute_chi0_tensor(evals_ref, evecs_ref, nk // 2, nk // 2, temp_ev=T)

    wn = _fermionic_freqs(nw, T)
    mu, g, g0 = _solve_mu_for_g(h_k, evals0, evecs0, np.zeros((nk, nk, nw, 4, 4), dtype=complex), wn, 3.0, T, mu_ref)
    assert abs(mu - mu_ref) < 1e-4

    chi0_fft = _compute_chi0_qvm(_g_kwn_to_rtau(g, g0, evals0 - mu, evecs0, T), T)[nk // 2, nk // 2, 0].real
    assert np.max(np.abs(chi0_fft - chi0_ref)) < 0.03


def test_flex_reproduces_yamane_insulator_and_la3ni2o7_causal_spm() -> None:
    """FLEX must return exact 0.000 insulator for d^7 Sr3Ni2O5Cl2 and causal s± pairing for 20 GPa La3Ni2O7."""
    sr3 = BilayerTBParams(name="Sr3Ni2O5Cl2_d7", eps_x=0.776, eps_z=-1.50, t_perp_z=-0.743, n_electrons_per_dimer=2.0)
    r_ins = solve_bilayer_flex(sr3, u_ev=2.4, temp_k=80.0, nk=8, nw=32)
    assert r_ins["is_insulator"] is True
    assert r_ins["lambda_flex"] == 0.0

    # nk=12, nw=64 (power-of-2 FFT) includes (pi, pi), (pi, 0), and (pi/2, pi/2) cleanly
    r_sc = solve_bilayer_flex(LA3NI2O7_20GPA_TB, u_ev=2.6, jh_ratio=0.15, temp_k=80.0, nk=12, nw=64, max_iter=30)
    assert r_sc["converged"] is True
    assert 0.15 < r_sc["z_dx2"] < 0.85
    assert 0.15 < r_sc["z_dz2"] < 0.85
    assert r_sc["lambda_flex"] > 0.12
    assert r_sc["lambda_a1g_spm"] > r_sc["lambda_b1g_dwave"]
    assert "s±" in r_sc["leading_symmetry"]
    assert r_sc["overlap_spm"] > 0.60


def test_phase10_anion_order_tilt_topotactic_and_converged_flex_regression() -> None:
    """Verify saved Phase-10 55 Ry DFT, 24-atom tilt PES, topotactic synthesis & converged FLEX invariants."""
    import json
    from pathlib import Path

    # 1. Exact 55 Ry PBE+U anion self-assembly, 24-atom flat 180 deg stability & exothermic CuF2 topotactic route
    s2 = json.loads(Path("results/phase10_stage2_anion_tilt_out/phase10_stage2a_anion_tilt_results.json").read_text())
    an = s2["anion_site_preference"]
    assert an["outer_F2_is_ground_state"] is True
    assert an["de_inner_minus_outer_ev_per_fu"] > 0.75
    assert an["de_eq_minus_outer_ev_per_fu"] > 0.75
    assert s2["tilt_pes_24atom_50ry"][1]["de_vs_flat_mev_at"] > 3.0
    assert s2["topotactic_synthesis"]["dh_rxn_ev_per_fu"] < -1.5
    assert s2["topotactic_synthesis"]["precursor_e_hull_mev_at"] < -50.0

    # 2. Oxyfluoride family design law: large-Ba Poisson J_perp > Sr cousins & trilayer FM sign flip
    fam = {
        r["name"]: r
        for r in json.loads(Path("results/phase10_stage3_frontier_out/phase10_stage3_frontier_summary.json").read_text())[
            "oxyfluoride_family"
        ]
    }
    assert fam["LaBa2Ni2O5F2"]["j_perp_mev_per_bridge"] > 1.8 * fam["LaSr2Ni2O5F2"]["j_perp_mev_per_bridge"]
    assert fam["La2Ba2Ni3O8F2"]["j_perp_mev_per_bridge"] < 0.0  # FM double-exchange sign flip!

    # 3. Fixed-cutoff (nw=128, omega_max=3.45 eV) converged 4-orbital FLEX leaderboard
    fl = {
        r["name"]: r
        for r in json.loads(Path("results/phase10_stage4_flex_out/phase10_stage4_flex_converged.json").read_text())[
            "leaderboard_100k"
        ]
    }
    assert fl["Sr3Ni2O5Cl2_Yamane2024"]["lambda_100k"] == 0.0
    assert fl["La3Ni2O7_20GPa"]["converged_100k"] is True
    assert "s±" in fl["La3Ni2O7_20GPa"]["leading_symmetry_100k"]
    assert fl["La1.7Ba1.3Ni2O5F2"]["converged_100k"] is True
    assert fl["La1.7Ba1.3Ni2O5F2"]["grows_on_cooling"] is True
    assert fl["La1.7Ba1.3Ni2O5F2"]["ratio_to_la3ni2o7_20gpa"] >= 1.45
    assert "d_{x2" in fl["La1.7Ba1.3Ni2O5F2"]["leading_symmetry_100k"]

