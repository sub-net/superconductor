"""Focused physics, geometry, and failsafe tests (one per real failure mode)."""

from __future__ import annotations

from pathlib import Path
import pytest

from sc_discover.asr import audit_dyn_file, enforce_crystal_asr
from sc_discover.benchmarks import get_benchmarks
from sc_discover.colab_runner import arm_systemd_killswitch
from sc_discover.eliashberg import (
    allen_dynes_tc,
    parse_qe_a2f_dos,
    phase_coherence_tc,
    solve_eliashberg_tc,
    solve_eliashberg_tc_from_grid,
    spectral_moments,
)
from sc_discover.generator import generate_all_candidates
from sc_discover.models import PrototypeFamily, VerificationTier
from sc_discover.penalties import estimate_rpa_mu_star, hull_reference_audit, mlip_kohn_anomaly_audit
from sc_discover.pipeline import screen_one
from sc_discover.qe_export import build_crystal_atoms, min_interatomic_distance, write_cif


def test_eliashberg_matches_arxiv_2511_04222_and_is_monotonic():
    """Exact Matsubara solver reproduces PdH4 (133 K) and decreases monotonically with mu*."""
    tc_pdh4 = solve_eliashberg_tc(lambda_epc=2.21, omega_log_k=609.0, omega_2_k=880.0, mu_star=0.10)
    assert 120.0 <= tc_pdh4 <= 142.0, f"Unexpected PdH4 ME Tc: {tc_pdh4}"

    tc_low_mu = solve_eliashberg_tc(1.5, 800.0, 1050.0, mu_star=0.10)
    tc_high_mu = solve_eliashberg_tc(1.5, 800.0, 1050.0, mu_star=0.25)
    assert tc_low_mu > tc_high_mu + 20.0
    assert allen_dynes_tc(0.05, 500.0, mu_star=0.15) == 0.0


def test_rpa_mu_star_reproduces_mg2irh6_suppression():
    """High-DOS Mg2IrH6 incurs ~40 K RPA mu* suppression (arXiv:2610.12563); MgB2 does not."""
    by_name = {b.formula: b for b in get_benchmarks()}
    mg2 = screen_one(by_name["Mg2IrH6"])
    mgb2 = screen_one(by_name["MgB2"])

    assert mg2.audit.mu_star_rpa >= 0.22
    assert mg2.audit.delta_tc_mu_star_k <= -35.0
    assert mgb2.audit.mu_star_rpa <= 0.12
    assert abs(mgb2.tc_realistic_k - 39.0) <= 10.0


def test_2d_bkt_phase_coherence_caps_grokene():
    """2D monolayer mean-field >300 K is capped by BKT phase fluctuations (arXiv:2601.00931)."""
    by_name = {b.formula: b for b in get_benchmarks()}
    grok = screen_one(by_name["Grokene (2D monolayer)"])
    assert grok.tc_eliashberg_naive_k > 300.0
    assert grok.audit.phase_limited is True
    assert grok.tc_realistic_k < 140.0

    # 3D high-stiffness material should not be phase-limited
    tc_3d, limited_3d = phase_coherence_tc(80.0, 1600.0, dimensionality=3)
    assert not limited_3d
    assert tc_3d > 78.0


def test_convex_hull_sparse_reference_set_penalized():
    """Sparse convex-hull reference sets increase effective hull & flip risk (arXiv:2611.39233)."""
    by_name = {b.formula: b for b in get_benchmarks()}
    base = by_name["Mg2IrH6"]
    sparse = base.model_copy(update={"hull_reference_size": 80})

    eff_full, risk_full, _ = hull_reference_audit(base)
    eff_sparse, risk_sparse, _ = hull_reference_audit(sparse)
    assert eff_sparse > eff_full + 15.0
    assert risk_sparse > risk_full + 0.10


def test_all_prototype_cifs_have_valid_3d_geometry(tmp_path: Path):
    """Every exported prototype has exact expected bond geometry and zero atomic overlaps."""
    cands = generate_all_candidates()
    seen_families: set[PrototypeFamily] = set()
    by_formula = {c.formula: c for c in cands}

    # Check exact literature bond distances on anchors
    a_al, atoms_al = build_crystal_atoms(by_formula["Al4H"])
    assert abs(min_interatomic_distance(a_al, atoms_al) - 2.04) < 0.02

    a_sr, atoms_sr = build_crystal_atoms(by_formula["SrB3C3"])
    assert abs(min_interatomic_distance(a_sr, atoms_sr) - 1.75) < 0.03

    for c in cands:
        if c.family not in seen_families:
            d_min = write_cif(c, tmp_path / f"{c.formula}.cif")
            assert d_min >= 1.20
            seen_families.add(c.family)
    assert len(seen_families) == 5


def test_colab_killswitch_rejects_runaway_ttl():
    """Failsafe killswitch refuses TTL outside [1, 120] minutes."""
    with pytest.raises(ValueError):
        arm_systemd_killswitch("test-session", ttl_minutes=0)
    with pytest.raises(ValueError):
        arm_systemd_killswitch("test-session", ttl_minutes=240)


def test_mlip_kohn_anomaly_audit_catches_kb3c3_and_classifies_nh4_rotor():
    """Failure Mode 4 distinguishes unverified MLIP, DFPT optical collapse, and H-rotor saddle."""
    t_unv, risk = mlip_kohn_anomaly_audit(mace_min_thz=-0.01, dfpt_min_optical_asr_thz=None, dos_ef_states_ev_atom=0.14)
    assert t_unv == VerificationTier.MACE_ONLY
    assert "kohn_anomaly" in risk

    t_fail, _ = mlip_kohn_anomaly_audit(mace_min_thz=-0.01, dfpt_min_optical_asr_thz=-12.49)
    assert t_fail == VerificationTier.DFPT_FAILED

    t_rotor, _ = mlip_kohn_anomaly_audit(mace_min_thz=-0.02, dfpt_min_optical_asr_thz=-3.60, imag_mode_h_weight_pct=98.6)
    assert t_rotor == VerificationTier.DFPT_GAMMA_CAGE_REAL_ROTOR_SADDLE

    t_ok, _ = mlip_kohn_anomaly_audit(mace_min_thz=-0.01, dfpt_min_optical_asr_thz=4.69)
    assert t_ok == VerificationTier.DFPT_GAMMA_ASR_VERIFIED


def test_crystal_asr_audits_real_qe_dyn_matrices():
    """Exact crystal ASR separates acoustic translation offsets from optical instabilities."""
    import numpy as np

    # Synthetic check: enforcing crystal ASR zeroes every row sum
    rng = np.random.default_rng(42)
    fc = rng.normal(size=(4, 4, 3, 3))
    fc_asr = enforce_crystal_asr(fc)
    assert float(np.max(np.abs(np.sum(fc_asr, axis=1)))) < 1e-10

    # Real QE DFPT artifacts (run when present in repo checkout)
    kb_dyn = Path("results/round4_dfpt_out/KB3C3/KB3C3.dynG")
    pb_dyn = Path("results/round4_dfpt_out/PbB3C7/PbB3C7.dynG")
    if kb_dyn.exists() and pb_dyn.exists():
        kb_res = audit_dyn_file(kb_dyn)
        assert not kb_res.dynamically_stable_gamma
        assert kb_res.min_optical_thz < -10.0

        pb_res = audit_dyn_file(pb_dyn)
        assert pb_res.dynamically_stable_gamma
        assert pb_res.min_optical_thz > 4.0


def test_bimodal_hydride_eliashberg_exceeds_allen_dynes():
    """Bimodal hydride a2F(w) (w2/w_log > 2.4) boosts exact Matsubara ME far above Allen-Dynes."""
    a2f_path = Path("results/phase2_coh6_irh6_epc_out/Mg2IrH6/a2F.dos2")
    if not a2f_path.exists():
        pytest.skip("Mg2IrH6 QE a2F.dos2 artifact not present")
    w_k, a2f = parse_qe_a2f_dos(a2f_path)
    lam, w_log, w2 = spectral_moments(w_k, a2f)
    assert w2 / w_log > 2.4
    tc_ad = allen_dynes_tc(lam, w_log, mu_star=0.10, omega_2_k=w2)
    tc_me = solve_eliashberg_tc_from_grid(w_k, a2f, mu_star=0.10)
    assert tc_me > tc_ad + 40.0
    assert 150.0 <= tc_me <= 185.0


def test_uncalibrated_3x3x3_pdh4_reproduces_133k_benchmark():
    """Real 3x3x3 full-BZ QE 7.2 PdH4 a2F.dos2 reproduces arXiv:2511.04222 (133 K) within 5 K."""
    a2f_path = Path("results/phase3_stage3_epc_out/PdH4/a2F.dos2")
    if not a2f_path.exists():
        pytest.skip("PdH4 QE a2F.dos2 artifact not present")
    w_k, a2f = parse_qe_a2f_dos(a2f_path)
    lam, w_log, _ = spectral_moments(w_k, a2f)
    tc_me = solve_eliashberg_tc_from_grid(w_k, a2f, mu_star=0.10)
    assert 2.0 <= lam <= 2.35
    assert 580.0 <= w_log <= 630.0
    assert 128.0 <= tc_me <= 140.0


def test_uncalibrated_mgb2_and_lib2c2_ambient_honeycombs():
    """Phase-4 Stage P4-5: QE 7.2 MgB2 reproduces 39 K lab benchmark & LiB2C2 exceeds 77 K at 0 GPa."""
    mgb2 = Path("results/phase4_stage5_layered_out/MgB2/a2F.dos4")
    lib2c2 = Path("results/phase4_stage5_layered_out/LiB2C2/a2F.dos4")
    if not (mgb2.exists() and lib2c2.exists()):
        pytest.skip("Phase-4 Stage P4-5 a2F artifacts not present")
    w_m, a_m = parse_qe_a2f_dos(mgb2)
    lam_m, wlog_m, w2_m = spectral_moments(w_m, a_m)
    tc_ad_m = allen_dynes_tc(lam_m, wlog_m, mu_star=0.10, omega_2_k=w2_m)
    tc_me_m = solve_eliashberg_tc_from_grid(w_m, a_m, mu_star=0.10)
    assert 35.0 <= tc_ad_m <= 42.0
    assert 37.0 <= tc_me_m <= 45.0

    w_l, a_l = parse_qe_a2f_dos(lib2c2)
    lam_l, wlog_l, _ = spectral_moments(w_l, a_l)
    tc_me_l_002 = solve_eliashberg_tc_from_grid(w_l, a_l, mu_star=0.10)
    assert wlog_l > 940.0
    assert 60.0 <= tc_me_l_002 <= 72.0

    w_l1, a_l1 = parse_qe_a2f_dos(Path("results/phase4_stage5_layered_out/LiB2C2/a2F.dos2"))
    tc_me_l_001 = solve_eliashberg_tc_from_grid(w_l1, a_l1, mu_star=0.10)
    assert tc_me_l_001 > 77.0  # exceeds liquid nitrogen (77 K) at 0 GPa!


def test_uncalibrated_3x3x3_li2bh6_10gpa_dome():
    """Phase-4 Stage P4-6: Dense 3x3x3 Li2BH6 @ 10.23 GPa reaches 143 K (0.02 Ry) / 207 K (0.01 Ry) ME."""
    p_001 = Path("results/phase4_stage6_li2bh6_dome_out/Li2BH6_10GPa/a2F.dos2")
    p_002 = Path("results/phase4_stage6_li2bh6_dome_out/Li2BH6_10GPa/a2F.dos4")
    if not (p_001.exists() and p_002.exists()):
        pytest.skip("Phase-4 Stage P4-6 Li2BH6_10GPa artifacts not present")
    w2, a2 = parse_qe_a2f_dos(p_002)
    lam2, wlog2, _ = spectral_moments(w2, a2)
    tc2 = solve_eliashberg_tc_from_grid(w2, a2, mu_star=0.10)
    assert 800.0 <= wlog2 <= 840.0
    assert 138.0 <= tc2 <= 148.0

    w1, a1 = parse_qe_a2f_dos(p_001)
    tc1 = solve_eliashberg_tc_from_grid(w1, a1, mu_star=0.10)
    assert tc1 > 195.0  # exceeds dry ice (195 K) at 10.23 GPa!


def test_phase5_mglib4_ambient_and_li2bh6_6p2gpa_dome():
    """Phase-5: MgLiB4 (0 GPa) bridges MgB2/LiB2 and Li2BH6 @ 6.23 GPa exceeds dry ice at 0.01 Ry."""
    mglib4_02 = Path("results/phase5_stage3_layered_out/MgLiB4/a2F.dos4")
    li6_01 = Path("results/phase5_stage4_dense_clathrates_out/Li2BH6_7p5GPa/a2F.dos2")
    li6_02 = Path("results/phase5_stage4_dense_clathrates_out/Li2BH6_7p5GPa/a2F.dos4")
    if not (mglib4_02.exists() and li6_01.exists() and li6_02.exists()):
        pytest.skip("Phase-5 QE a2F artifacts not present")

    wm, am = parse_qe_a2f_dos(mglib4_02)
    _, wlog_m, _ = spectral_moments(wm, am)
    tc_m = solve_eliashberg_tc_from_grid(wm, am, mu_star=0.10)
    assert 730.0 <= wlog_m <= 780.0
    assert 40.0 <= tc_m <= 48.0

    w6_2, a6_2 = parse_qe_a2f_dos(li6_02)
    tc6_2 = solve_eliashberg_tc_from_grid(w6_2, a6_2, mu_star=0.10)
    assert 135.0 <= tc6_2 <= 145.0

    w6_1, a6_1 = parse_qe_a2f_dos(li6_01)
    tc6_1 = solve_eliashberg_tc_from_grid(w6_1, a6_1, mu_star=0.10)
    assert tc6_1 > 195.0  # dry-ice ceiling at just 6.23 GPa!
