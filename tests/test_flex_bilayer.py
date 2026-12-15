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


def test_phase10_v4_pbeu_vcrelax_16phase_hull_modes_and_flex_controls_regression() -> None:
    """Verify saved Phase-10 v4.0 PBE+U vc-relax, 16-phase ortho hull, Gamma/M modes & FLEX controls."""
    import json
    from pathlib import Path

    # 1. 55/75 Ry PBE+U anion ordering & 24-atom Amam tilt stiffness
    s2 = json.loads(Path("results/phase10_stage2_anion_tilt_out/phase10_stage2a_anion_tilt_results.json").read_text())
    an = s2["anion_site_preference"]
    assert an["outer_F2_is_ground_state"] is True
    assert an["de_inner_minus_outer_ev_per_fu"] > 0.75
    assert an["de_eq_minus_outer_ev_per_fu"] > 0.75
    assert s2["tilt_pes_24atom_50ry"][1]["de_vs_flat_mev_at"] > 3.0
    assert "topotactic_synthesis" not in s2  # legacy mixed-projector side-block removed

    # 2. Full PBE+U vc-relax of LaBa2Ni2O5F2 + 6x6x2 Gamma B1g/A2u/Eu modes (all strictly positive!)
    v4_vc = json.loads(Path("results/phase10_v4_out/v4_lbnof_pbeu_vcrelax_zmodes.json").read_text())
    assert v4_vc["vcrelax"]["run"]["converged_bfgs"] is True
    assert abs(v4_vc["vcrelax"]["a_a"] - 3.9142) < 0.002
    assert abs(v4_vc["vcrelax"]["c_a"] - 22.6520) < 0.01
    assert 1.90 < v4_vc["vcrelax"]["bonds_a"]["d_Ni_Oap"] < 1.94
    assert 2.70 < v4_vc["vcrelax"]["bonds_a"]["d_Ni_F"] < 2.76
    assert abs(v4_vc["scf_6x6x2_on_pbeu_geom"]["A_AFM"]["pressure_kbar"]) < 1.0
    assert v4_vc["scf_6x6x2_on_pbeu_geom"]["dE_perp_mev_per_bridge"] > 150.0
    gm = v4_vc["gamma_6x6x2_modes_on_pbeu_geom"]
    assert gm["Gamma_B1g_Oeq_z_0p08A"]["de_mev_at"] > 2.0
    assert gm["Gamma_A2u_Oin_La_z_0p08A"]["de_mev_at"] > 6.0
    assert gm["Gamma_Eu_6x6x2_12A"]["de_mev_at"] > 0.3

    # 3. 3x3x1 M_tet modes, direct ortho-atomic G-AFM, and BFGS-relaxed Ccce (No. 68) on PBE+U cell
    v4_m = json.loads(Path("results/phase10_v4_out/v4_m_modes_4x4x2_and_dos.json").read_text())
    m3 = v4_m["delta_e_mev_per_atom_3x3x1"]
    assert m3["G_AFM_3x3x1"] > 20.0  # A-AFM wins cleanly over G-AFM in ortho-atomic
    assert v4_m["dE_par_ortho_mev_per_bond"] < -60.0
    assert m3["M_Oin_La_counter_3x3x1"] > 2.0

    v41_c = json.loads(Path("results/phase10_v4_out/v41_ccce_relax_pbeu.json").read_text())
    assert v41_c["runs"]["Ccce_relax_A_AFM"]["converged_bfgs"] is True
    assert v41_c["ccce_relax_derived"]["de_ccce_minus_i4mmm_mev_fu"] < -10.0
    assert abs(v41_c["ccce_relax_derived"]["ni_oap_ni_bridge_angle_deg"] - 180.0) < 0.05

    # 4. Consistent ortho-atomic oxyfluoride family trend: LaBa2 > LaBaSr > LaSr2 > 0 > trilayer FM
    fam_doc = json.loads(Path("results/phase10_stage3_frontier_out/phase10_stage3_frontier_summary.json").read_text())
    assert fam_doc["projector"] == "HUBBARD (ortho-atomic)"
    fam = {r["name"]: r for r in fam_doc["oxyfluoride_family"]}
    assert fam["LaBa2Ni2O5F2"]["j_perp_mev_per_bridge"] > fam["LaBaSrNi2O5F2"]["j_perp_mev_per_bridge"]
    assert fam["LaBaSrNi2O5F2"]["j_perp_mev_per_bridge"] > fam["LaSr2Ni2O5F2"]["j_perp_mev_per_bridge"] > 0.0
    assert fam["La2Ba2Ni3O8F2"]["j_perp_mev_per_bridge"] < 0.0

    # 5. 15-phase pure ortho-atomic LP hull audit + La3Ni2O7 ortho benchmark + doped DOS
    hull = json.loads(Path("results/phase10_referee_out/hull_lp_audit.json").read_text())
    assert len(hull["pure_ortho_ref_names"]) == 15
    assert "BaNiF4_Cmc21_AFM_ortho" not in hull["pure_ortho_ref_names"]
    assert "LaNiO3_cubic_ortho" in hull["pure_ortho_ref_names"]
    po = hull["pure_ortho_atomic_hull"]
    assert po["LaBa2Ni2O6_inner_vac_precursor"]["e_hull_mev_at"] == 0.0
    assert 75.0 < po["LaBa2Ni2O5F2_pbeu_with_O6"]["e_hull_mev_at"] < 82.0
    assert hull["balanced_reactions_ortho_atomic"]["cuf2_anion_exchange_ev_fu"] < -1.8
    bm = hull["pure_ortho_atomic_benchmarks_mev_at"]
    assert bm["NiO_AFM2_rel_minus_FM_rel_ortho"] < -50.0

    lno = json.loads(Path("results/phase10_referee_out/audit_la3ni2o7_ortho.json").read_text())["derived"]
    assert lno["La3Ni2O7_20GPa_dE_perp_ortho_mev"] > lno["La3Ni2O7_0GPa_dE_perp_ortho_mev"] > 0.0
    assert v4_vc["scf_6x6x2_on_pbeu_geom"]["dE_perp_mev_per_bridge"] > 3.0 * lno["La3Ni2O7_20GPa_dE_perp_ortho_mev"]

    dos_lbn = json.loads(Path("results/phase10_referee_out/audit_dos_and_lbn5.json").read_text())
    assert dos_lbn["La3Ba3Ni4O10F4_DOS"]["dos_tot_ef_states_ev_fu"] > 0.4

    # 6. Pure-D4h FLEX convergence, uncapped lower-U controls, and Fig. 3 == Table 4 consistency
    ref_flex = json.loads(Path("results/phase10_stage4_flex_out/referee_flex_convergence.json").read_text())
    conv_flex = json.loads(Path("results/phase10_stage4_flex_out/phase10_stage4_flex_converged.json").read_text())
    assert "lp_audit" not in ref_flex
    by_n = {r["name"]: r for r in conv_flex["leaderboard_100k"]}
    # Verify exact Fig. 3A == Table 4 consistency for LaSr2Ni2O5Cl2 & LaBa2Ni2O5F2 at nk=12!
    cl2_nk12 = [r for r in ref_flex["nk_sweep"]["LaSr2Ni2O5Cl2_0GPa"] if r["nk"] == 12][0]
    assert abs(cl2_nk12["lambda_b1g"] - by_n["LaSr2Ni2O5Cl2_0GPa"]["lambda_b1g_100k"]) < 1e-4
    f2_nk12 = [r for r in ref_flex["nk_sweep"]["LaBa2Ni2O5F2_0GPa"] if r["nk"] == 12][0]
    assert abs(f2_nk12["lambda_b1g"] - by_n["LaBa2Ni2O5F2_0GPa"]["lambda_b1g_100k"]) < 1e-4
    u_rows = {r["u_ev"]: r for r in ref_flex["u_sweep"]["La1.7Ba1.3Ni2O5F2"]}
    assert u_rows[1.4]["stoner_capped"] is False and u_rows[1.4]["lambda_b1g"] > u_rows[1.4]["lambda_a1g"]
    assert u_rows[1.8]["stoner_capped"] is False and u_rows[1.8]["lambda_b1g"] > u_rows[1.8]["lambda_a1g"]
    assert u_rows[2.6]["stoner_capped"] is True and u_rows[2.6]["overlap_d_wave_b1g"] > 0.80
    lno0_nk24 = [r for r in ref_flex["nk_sweep"]["La3Ni2O7_0GPa"] if r["nk"] == 24][0]
    assert lno0_nk24["converged"] is True and lno0_nk24["lambda_a1g"] > 0.60

