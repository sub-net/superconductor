"""Unit tests for Phase-10 4-orbital self-consistent Matsubara FLEX + linearized Eliashberg solver."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_v31_w90_flex import bare_check, check_grid, hoppings, isolated, grid_k
from sc_discover.rpa_bilayer import (
    LA3NI2O7_20GPA_TB,
    BilayerTBParams,
    _kanamori_matrices,
    build_h4_grid,
)
from sc_discover.flex_bilayer import (
    _PairFFT,
    _Time,
    _Wedge,
    _bare_tau,
    _chi,
    _layers,
    _bubble,
    _dense_points,
    _gap,
    _interactions,
    _normal,
    _pair,
    _pair_fft,
    _triplet_interaction,
    _triplet_vertex,
    _vertices,
    solve_bilayer_flex,
)


def _wick_inputs(diagonal, ratio):
    u = 1.8
    j = u * ratio
    coulomb = np.zeros((4,) * 4)
    for a in range(4):
        b = a ^ 1
        coulomb[a, a, a, a] = u
        coulomb[a, b, a, b] = u - 2 * j
        coulomb[a, b, b, a] = coulomb[a, a, b, b] = j
    # H_int = T_ij;kl c_i^+ c_j^+ c_l c_k / 4. Spin runs fastest.
    direct = np.einsum("ijkl,ac,bd->iajbkcld", coulomb, np.eye(2), np.eye(2)).reshape((8,) * 4)
    vertex = direct - direct.swapaxes(2, 3)
    rng = np.random.default_rng(42)

    def symmetric():
        x = rng.normal(size=(4, 4))
        return np.diag(x.diagonal()) if diagonal else (x + x.T) / 2

    g, back = symmetric(), symmetric()
    f = rng.normal(size=(4, 4))  # F(tau) need not be symmetric at fixed tau
    gs, bs = np.kron(g, np.eye(2)), np.kron(back, np.eye(2))
    return u, vertex, g, back, f, gs, bs


@pytest.mark.parametrize("diagonal", [False, True])
@pytest.mark.parametrize("ratio", [0.0, 0.15])
def test_wick_sunset_and_singlet(diagonal, ratio):
    """Sum spin-orbital contractions independently of the charge/spin decomposition."""
    u, vertex, g, back, f, gs, bs = _wick_inputs(diagonal, ratio)
    fs = np.kron(f, [[0, 1], [-1, 0]])
    sunset = 0.5 * np.einsum("pabc,deqh,bd,ce,ha->pq", vertex, vertex, gs, gs, bs, optimize=True)
    pair = np.einsum("pabc,qdeh,bd,ea,ch->pq", vertex, vertex, gs, bs, fs, optimize=True)
    local = -0.5 * np.einsum("pqrs,rs->pq", vertex, fs)
    spin, charge = _kanamori_matrices(u, ratio)
    vn, vs = _vertices(_bubble(g, back), spin, charge, second_order=True)
    # Check that the *resummed* vertices have these same quadratic coefficients.
    eps = 1e-18
    full = _vertices(_bubble(g, back), eps * spin, eps * charge)
    assert np.max(abs(full[0] / eps**2 - vn)) < 1e-12
    assert np.max(abs(full[1] / eps**2 - vs)) < 1e-12
    sigma = _normal(vn, g)
    assert np.max(abs(sigma - sunset[::2, ::2])) < 1e-12
    assert np.max(abs(sigma - sigma.T)) < 1e-12
    assert np.max(abs(_gap(vs, f) - pair[::2, 1::2])) < 1e-12
    assert np.max(abs(_gap((spin + charge) / 2, (f + f.T) / 2) - local[::2, 1::2])) < 1e-12


@pytest.mark.parametrize("diagonal", [False, True])
@pytest.mark.parametrize("ratio", [0.0, 0.15])
def test_wick_triplet(diagonal, ratio):
    """Equal-spin anomalous contraction, with no spin/charge decomposition in the reference."""
    u, vertex, g, back, f, gs, bs = _wick_inputs(diagonal, ratio)
    fs = np.kron(f, [[1, 0], [0, 0]])
    pair = np.einsum("pabc,qdeh,bd,ea,ch->pq", vertex, vertex, gs, bs, fs, optimize=True)
    local = -0.5 * np.einsum("pqrs,rs->pq", vertex, fs)
    spin, charge = _kanamori_matrices(u, ratio)
    chi = _bubble(g, back)
    vt = _triplet_vertex(chi, spin, charge, second_order=True)
    eps = 1e-18
    full = _triplet_vertex(chi, eps * spin, eps * charge) / eps**2
    assert np.max(abs(full - vt)) < 1e-13
    assert np.max(abs(_gap(vt, f) - pair[::2, ::2])) < 1e-13
    assert np.max(abs(_gap((charge - spin) / 4, (f - f.T) / 2) - local[::2, ::2])) < 1e-13


@pytest.fixture(scope="module")
def w90_pairing():
    nk = 8
    grid, time = _Wedge(nk), _Time(64, 0.025)
    h, _ = check_grid(isolated(hoppings()[0]), nk)
    a, b = h[grid.i, grid.j, :2, :2], h[grid.i, grid.j, :2, 2:]
    blocks = np.stack([a + b, a - b], 1)
    e, u = np.linalg.eigh(blocks)
    g = np.linalg.inv(1j * time.w[None, :, None, None, None] * np.eye(2) - blocks[:, None])
    gr = grid.space(_layers(_bare_tau(e, u, time))) / (2 * nk**2)
    bare, chi = _chi(gr, grid, time)
    pairs = np.ix_([0, 1, 4, 5], [0, 1, 4, 5])
    spin, charge = (x[pairs] for x in _kanamori_matrices(0.8, 0.15))
    _, vs = _interactions(bare, chi, spin, charge, grid, time)
    vt = _triplet_interaction(bare, chi, spin, charge, grid, time)
    return g, vs, vt, (spin + charge) / 2, grid, time


@pytest.mark.parametrize("channel,irrep", [("A1g", 1), ("B1g", -1)])
def test_full_bz_fft_matches_wedge(w90_pairing, channel, irrep):
    g, vs, _, static, grid, time = w90_pairing
    wedge = _pair(g, vs, static, grid, time, irrep)
    full = _pair_fft(g, vs, static, grid, time, channel)
    assert max(full[2], wedge[2]) < 1e-6
    assert abs(full[0] - wedge[0]) < 1e-6


@pytest.mark.parametrize("channel,exchange", [("B2g", 1), ("A2g", -1), ("Eu_triplet", None)])
def test_w90_gap_symmetries(w90_pairing, channel, exchange):
    g, vs, vt, _, grid, time = w90_pairing
    eu = channel == "Eu_triplet"
    lam, d, residual, _ = _pair_fft(g, vt if eu else vs, None, grid, time, channel)
    assert lam > 0 and residual < 1e-6
    neg = -np.arange(grid.nk) % grid.nk
    assert np.max(abs(d[neg] + d)) < 1e-13
    assert np.max(abs(d[:, neg] - (1 if eu else -1) * d)) < 1e-13
    assert np.max(abs(d[..., 0, 1])) > 1e-6
    s = np.diag([1, -1])
    if eu:
        # Undo layer diagonalisation and check Pauli exchange on all four orbitals.
        even, odd = d[:, :, 0], d[:, :, 1]
        assert min(np.linalg.norm(even), np.linalg.norm(odd)) > 1e-6
        same, cross = (even + odd) / 2, (even - odd) / 2
        gap = np.block([[same, cross], [cross, same]])
        assert np.max(abs(gap - gap.swapaxes(-1, -2))) < 1e-13
        assert np.max(abs(gap + gap[neg][:, neg].swapaxes(-1, -2))) < 1e-13
        py = s @ d.swapaxes(0, 1) @ s
        assert np.max(abs(py[neg] - py)) < 1e-13
        assert np.max(abs(py[:, neg] + py)) < 1e-13
    else:
        assert np.max(abs(d.swapaxes(0, 1) - exchange * s @ d @ s)) < 1e-13
    # In particular a missing p_x Fourier phase would change the kernel sign.
    domain = _PairFFT(grid, channel)
    q = d[: domain.n, : domain.n].reshape(-1, 2, 2, 2)
    back = domain.space(domain.space(q, exchange), exchange)
    assert np.max(abs(back / grid.nk**2 - q)) < 1e-13


def test_dense_sheet_coordinates_and_gap_signs():
    # One odd-layer sheet with crossings at kx = +/-pi/2. Distinguish
    # axis order, the periodic seam and the two independently signed gaps.
    kx, ky = grid_k(8)
    h = np.tile(2.0 * np.eye(2), (8, 8, 2, 1, 1))
    h[:, :, 1, 0, 0] = np.cos(kx)
    da, db = np.zeros_like(h), np.zeros_like(h)
    da[:, :, 1, 0, 0] = 1 + 0.5 * np.cos(ky)
    db[:, :, 1, 0, 0] = np.cos(kx) - np.cos(ky)
    points = _dense_points(h, da, db, 32)
    assert len(points) == 64
    assert {p["sheet"] for p in points} == {"odd_0"}
    for p in points:
        assert abs(abs(p["kx"]) - np.pi / 2) < 1e-12
        assert -np.pi <= p["ky"] < np.pi
        assert abs(p["Delta_A1g"] - 1 - 0.5 * np.cos(p["ky"])) < 1e-12
        assert abs(p["Delta_B1g"] + np.cos(p["ky"])) < 1e-12


def test_isolated_w90_modular_symmetry_and_ablation():
    terms, _ = hoppings()
    coeff = isolated(terms)
    assert coeff[0, 0][0, 2] == pytest.approx(-0.715515)
    for nk in (12, 16, 20, 24):
        h, errors = check_grid(coeff, nk)
        assert max(errors.values()) < 1e-12
        h3, _ = check_grid(isolated(terms, True), nk)
        kx, ky = grid_k(nk)
        expected = 2 * coeff[2, 0][1, 1] * (np.cos(2 * kx) + np.cos(2 * ky))
        assert np.max(abs(h - h3 - expected[..., None, None] * np.diag([0, 1, 0, 1]))) < 1e-12


def test_bare_lindhard_endpoint_quadrature():
    h = build_h4_grid(LA3NI2O7_20GPA_TB, *grid_k(8))
    check = bare_check(h, 3.0)
    for nw in ("128", "256", "512"):
        assert check[nw]["max_abs_tensor_error"] < 1e-4
    assert abs(check["64"]["old_midpoint_0000"] - check["analytic_chi0_0000"]) > 0.01


def test_dynamic_bubble_orientation():
    """An asymmetric q and nonzero ν distinguish D10 from the reversed bubble."""
    nk, t = 8, 0.025
    grid, time = _Wedge(nk), _Time(128, t)
    h = build_h4_grid(LA3NI2O7_20GPA_TB, *grid_k(nk))
    a, b = h[grid.i, grid.j, :2, :2], h[grid.i, grid.j, :2, 2:]
    e, u = np.linalg.eigh(np.stack([a + b, a - b], 1))
    gr = grid.space(_layers(_bare_tau(e, u, time))) / (2 * nk**2)
    _, chi = _chi(gr, grid, time)
    same, cross = grid.full(_layers(chi)[:, 1])[1, 3] / 2
    actual = np.block([[same, cross], [cross, same]])

    e, u = np.linalg.eigh(h)
    eq, uq = (np.roll(x, (-1, -3), axis=(0, 1)) for x in (e, u))
    ea, eb = eq[..., None], e[:, :, None, :]
    w = (expit(-eb / t) - expit(-ea / t)) / (ea - eb - 2j * np.pi * t)
    ref = np.einsum("xyij,xyai,xyci,xydj,xybj->abcd", w, uq, uq, u, u, optimize=True) / nk**2
    idx = [0, 1, 4, 5, 10, 11, 14, 15]
    assert np.max(abs(actual - ref.reshape(16, 16)[np.ix_(idx, idx)])) < 1e-5


def test_insulator_and_converged_stoner_history():
    sr3 = BilayerTBParams(
        name="Sr3Ni2O5Cl2_d7", eps_x=0.776, eps_z=-1.50, t_perp_z=-0.743, n_electrons_per_dimer=2.0
    )
    ins = solve_bilayer_flex(sr3, u_ev=2.4, temp_k=80, nk=8, nw=32)
    assert ins["is_insulator"] and ins["lambda_flex"] == 0 and ins["n_iter"] == 0
    assert ins["alpha_stoner_iter1_raw"] is None
    r = solve_bilayer_flex(LA3NI2O7_20GPA_TB, u_ev=2.6, temp_k=100, nk=12, nw=128)
    assert r["converged"] and r["final_unscaled_residual"] < r["tol_ev"]
    assert r["alpha_stoner_iter1_raw"] > r["stoner_cap"] > r["alpha_stoner_final_raw"]
    assert r["n_capped_iters"] == sum(step["scale"] < 1 for step in r["stoner_trajectory"]) > 0
    assert 0 < r["z_dx2"] < 1 and 0 < r["z_dz2"] < 1
    assert r["lambda_a1g_spm"] > r["lambda_b1g_dwave"] > 0
    assert r["a1g_sign"] == "s±"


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

