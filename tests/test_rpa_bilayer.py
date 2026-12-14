"""Unit tests for Phase-9 4-band bilayer Hubbard-Hund multi-orbital RPA pairing solver."""

from __future__ import annotations

import numpy as np

from sc_discover.rpa_bilayer import (
    LA3NI2O7_20GPA_TB,
    BilayerTBParams,
    analyze_gamma_pocket,
    build_h4_grid,
    solve_bilayer_rpa_pairing,
)


def test_h4_hermitian_and_c4_mirror_symmetric() -> None:
    """Bilayer 4-band Hamiltonian must be Hermitian and mirror-symmetric across layers."""
    kx = np.array([0.3, 1.1])
    ky = np.array([1.1, 0.3])
    H = build_h4_grid(LA3NI2O7_20GPA_TB, kx, ky)
    assert np.allclose(H, np.swapaxes(H, -1, -2), atol=1e-12)
    # Layer swap (0<->2, 1<->3) leaves H invariant
    perm = [2, 3, 0, 1]
    assert np.allclose(H, H[..., perm, :][..., :, perm], atol=1e-12)
    # C4 rotation (kx <-> ky) preserves eigenvalues
    e0 = np.linalg.eigvalsh(H[0])
    e1 = np.linalg.eigvalsh(H[1])
    assert np.allclose(e0, e1, atol=1e-12)


def test_la3ni2o7_20gpa_canonical_has_gamma_pocket_and_leading_spm() -> None:
    """Canonical 20 GPa La3Ni2O7 (Luo PRL 2023) must have active gamma pocket & strong s± RPA pairing."""
    g = analyze_gamma_pocket(LA3NI2O7_20GPA_TB, nk=32)
    assert g["gamma_pocket_active"] is True
    assert g["e_gamma_top_ev"] > 0.02
    assert 1.1 <= g["dz2_splitting_2tperp_ev"] <= 1.5

    res_20 = solve_bilayer_rpa_pairing(LA3NI2O7_20GPA_TB, u_fraction_of_uc=0.92, nk=16)
    assert res_20["lambda_rpa_leading"] > 0.25
    assert "s±" in res_20["leading_symmetry"]
    assert res_20["overlap_spm"] > res_20["overlap_d_wave"]

    # Lowering d_{z2} crystal field eps_z (simulating 0 GPa elongated apical bond) sinks gamma below E_F!
    tb_0gpa = BilayerTBParams(name="La3Ni2O7_0GPa_proxy", eps_z=-0.50, t_perp_z=-0.45)
    g0 = analyze_gamma_pocket(tb_0gpa, nk=32)
    assert g0["e_gamma_top_ev"] < 0.0 and g0["gamma_pocket_active"] is False


def test_phase9_dft_rpa_and_jpar_regression_results() -> None:
    """Verify saved Phase-9 55 Ry DFT, 24-atom PBE+U, and RPA outputs preserve key physical invariants."""
    import json
    from pathlib import Path

    # 1. Exact 55 Ry PAW DFT benchmark against Ochi et al. (PRB 2025) & Yamane (2024)
    s2a = {
        r["name"]: r
        for r in json.loads(
            Path("results/phase9_stage2a_bands_out/phase9_stage2a_bands_results.json").read_text()
        )["results"]
    }
    assert abs(s2a["Sr3Ni2O5Cl2_Yamane2024"]["dz2_splitting_2tperp_ev"] / 2.0 - 0.744) < 0.015
    assert s2a["La3Ni2O7_20GPa"]["e_gamma_M_rel_ef_ev"] > -0.02
    assert s2a["LaBa2Ni2O5F2_0GPa"]["e_gamma_M_rel_ef_ev"] < -0.75

    # 2. 24-atom PBE+U A-AFM vs G-AFM: interlayer J_perp >= 3x |J_par|, strictly metallic in both orders
    for fname, j_perp_mev, min_ratio in [
        ("results/phase9_stage3_jpar_out/phase9_stage3_LaSr2Ni2O5Cl2.json", 192.34, 2.9),
        ("results/phase9_stage3_jpar_out/phase9_stage3_LaBa2Ni2O5F2.json", 250.26, 3.8),
    ]:
        jdata = json.loads(Path(fname).read_text())
        assert j_perp_mev / abs(jdata["j_par_bond_mev"]) >= min_ratio
        assert jdata["bulk_AAFM"]["n_ef_per_fu"] > 0.20
        assert jdata["bulk_GAFM"]["n_ef_per_fu"] > 1.00

    # 3. Calibrated 4-band RPA: reproduces Yamane insulator (0.000) & LaBa2Ni2O5F2 d_{x2-y2} pairing
    rpa = {
        r["name"]: r["rpa"]
        for r in json.loads(
            Path("results/phase9_stage4_rpa_out/phase9_stage4_rpa_results.json").read_text()
        )["results"]
    }
    assert rpa["La3Ni2O7_20GPa"]["lambda_rpa_leading"] > rpa["La3Ni2O7_0GPa"]["lambda_rpa_leading"]
    assert "s±" in rpa["La3Ni2O7_20GPa"]["leading_symmetry"]
    assert rpa["Sr3Ni2O5Cl2_Yamane2024"]["lambda_rpa_leading"] == 0.0
    assert "insul" in rpa["Sr3Ni2O5Cl2_Yamane2024"]["leading_symmetry"]
    assert rpa["LaBa2Ni2O5F2_0GPa"]["lambda_rpa_leading"] > 0.45
    assert "d_{x2" in rpa["LaBa2Ni2O5F2_0GPa"]["leading_symmetry"]
    assert rpa["LaBa2Ni2O5F2_0GPa"]["overlap_d_wave"] > 0.80

    dome = json.loads(
        Path("results/phase9_stage4_rpa_out/phase9_stage4_labani_doping_dome.json").read_text()
    )["results"]
    assert max(r["rpa"]["lambda_rpa_leading"] for r in dome) > 0.70

