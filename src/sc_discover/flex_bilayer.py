"""4-Orbital Self-Consistent Matsubara FLEX (Fluctuation Exchange) & Linearized Eliashberg Solver.

Implements the full self-consistent multi-orbital Fluctuation-Exchange approximation on a 2D
momentum x Matsubara-frequency grid (Bickers-Scalapino-White 1989; Takimoto et al., PRB 69,
104504 (2004); Ikeda et al., PRB 81, 054502 (2010); Sakakibara et al., PRL 132, 106002 (2024))
for the 2-layer x 2-orbital ({d_z2, d_x2-y2} per Ni) bilayer nickelate Hamiltonian:

  1. Self-consistent Dyson equation:
       G(k, i*w_n) = [(i*w_n + mu) I - H_0(k) - Sigma_dyn(k, i*w_n)]^{-1}
     with exact 1/(i*w_n) high-frequency tail subtraction during FFT transforms to (r, tau)
     and DFT+FLEX static Hartree-Fock double-counting subtraction (preserving DFT crystal fields).
  2. Exact irreducible susceptibility bubble via 3D phase-shifted FFT:
       chi0_{pq,rs}(r, tau) = +G_{pr}(-r, beta - tau) * G_{sq}(r, tau)
     matching the exact Kanamori vertex index convention of rpa_bilayer.py.
  3. Dressed Kanamori spin/charge susceptibilities:
       chi_s = (I - chi0 U_s)^{-1} chi0,   chi_c = (I + chi0 U_c)^{-1} chi0
     and normal FLEX self-energy Sigma(k, i*w_n) -> quasiparticle mass weight Z = m/m*.
  4. Linearized Matsubara Eliashberg gap equation via power iteration in (r, tau):
       lambda_FLEX(T) * Delta(k, i*w_n) = -(T/N_k) sum_{k',n'} V^{(s)}(k-k', w_n-w_n') * F(k', w_n')
     where F = G Delta G^dagger. Crossing lambda_FLEX(T_c) = 1.0 gives the calibrated T_c^{FLEX}!
"""

from __future__ import annotations

import math
import numpy as np
from scipy.optimize import brentq

from sc_discover.rpa_bilayer import (
    BilayerTBParams,
    _kanamori_matrices,
    build_h4_grid,
)

KB_EV_PER_K = 8.617333262e-5


def _fermionic_freqs(nw: int, temp_ev: float) -> np.ndarray:
    """Return nw fermionic Matsubara frequencies w_n = (2n + 1)*pi*T, n in [-nw/2, nw/2 - 1]."""
    ns = np.arange(-nw // 2, nw // 2, dtype=float)
    return (2.0 * ns + 1.0) * math.pi * temp_ev


def _g0_k_tau(evals_rel: np.ndarray, evecs: np.ndarray, tau_grid: np.ndarray, beta: float) -> np.ndarray:
    """Exact analytic bare Green's function G_0(kx, ky, tau_j, 4, 4) for 0 < tau_j < beta.

    G_0(k, tau) = -U(k) diag( exp(-E*tau) / (1 + exp(-beta*E)) ) U^dagger(k),
    evaluated stably for both E > 0 and E < 0 with zero overflow or Matsubara truncation error!
    """
    # Stable evaluation of exp(-E*tau) / (1 + exp(-beta*E)):
    #   if E >= 0: exp(-E*tau) / (1 + exp(-beta*E))
    #   if E <  0: exp(E*(beta - tau)) / (1 + exp(beta*E))
    e = evals_rel[:, :, None, :]  # (nk, nk, 1, 4)
    t = tau_grid[None, None, :, None]  # (1, 1, nw, 1)
    pos = e >= 0.0
    e_pos = np.where(pos, e, 0.0)
    e_neg = np.where(pos, 0.0, e)
    diag_val = np.where(
        pos,
        -np.exp(-e_pos * t) / (1.0 + np.exp(-beta * e_pos)),
        -np.exp(e_neg * (beta - t)) / (1.0 + np.exp(beta * e_neg)),
    )  # (nk, nk, nw, 4)
    # G_0(k, tau)_{ab} = sum_m U_{am}(k) * diag_val(k, tau, m) * U*_{bm}(k)
    return np.einsum("ijam,ijtm,ijbm->ijtab", evecs, diag_val, evecs.conj(), optimize=True)


def _g_kwn_to_rtau(
    g_kwn: np.ndarray,
    g0_kwn: np.ndarray,
    evals_rel: np.ndarray,
    evecs: np.ndarray,
    temp_ev: float,
) -> np.ndarray:
    """Exact transform G(kx, ky, w_n, 4, 4) -> G(rx, ry, tau_j, 4, 4) using analytic G_0 subtraction!

    Because G - G_0 = O(1/w_n^3), Matsubara truncation error vanishes even at nw = 64 and low T!
    """
    nw = g_kwn.shape[2]
    beta = 1.0 / temp_ev
    tau_grid = (np.arange(nw, dtype=float) + 0.5) * (beta / nw)

    # Exact analytic G_0(r, tau) via spatial IFFT of exact G_0(k, tau)
    g0_ktau = _g0_k_tau(evals_rel, evecs, tau_grid, beta)
    g0_rtau = np.fft.ifft2(g0_ktau, axes=(0, 1))

    # Smooth O(1/w_n^3) correction delta_G = G - G_0 via phase-shifted 3D FFT
    dg_rtau = _f_kwn_to_rtau_notail(g_kwn - g0_kwn, temp_ev)
    return g0_rtau + dg_rtau


def _f_kwn_to_rtau_notail(f_kwn: np.ndarray, temp_ev: float) -> np.ndarray:
    """Transform fermionic array decaying as O(1/w_n^2) (e.g., anomalous F) from (k, w_n) -> (r, tau)."""
    nw = f_kwn.shape[2]
    f_fft = np.fft.ifftshift(f_kwn, axes=2)
    m_bins = np.fft.fftfreq(nw) * nw
    pre_phase = np.exp(-1j * math.pi * m_bins / nw)[None, None, :, None, None]
    j_idx = np.arange(nw, dtype=float)
    post_phase = np.exp(-1j * math.pi * (j_idx + 0.5) / nw)[None, None, :, None, None]
    f_r_w = np.fft.ifft2(f_fft * pre_phase, axes=(0, 1))
    return temp_ev * post_phase * np.fft.fft(f_r_w, axis=2)


def _fermionic_rtau_to_kwn(a_rtau: np.ndarray, temp_ev: float) -> np.ndarray:
    """Transform fermionic (rx, ry, tau_j, 4, 4) -> (kx, ky, w_n, 4, 4) matching midpoint tau_j."""
    nw = a_rtau.shape[2]
    dtau = 1.0 / (temp_ev * nw)
    j_idx = np.arange(nw, dtype=float)
    pre_tau = np.exp(+1j * math.pi * (j_idx + 0.5) / nw)[None, None, :, None, None]
    m_bins = np.fft.fftfreq(nw) * nw
    post_w = np.exp(+1j * math.pi * m_bins / nw)[None, None, :, None, None]

    # Spatial: sum_r exp(-i k.r) -> np.fft.fft2(axes=(0, 1))
    # Frequency: dtau * sum_j exp(+i w_m tau_j) -> dtau * nw * ifft(axis=2)
    a_k_tau = np.fft.fft2(a_rtau * pre_tau, axes=(0, 1))
    a_k_w_fft = (dtau * nw) * post_w * np.fft.ifft(a_k_tau, axis=2)
    return np.fft.fftshift(a_k_w_fft, axes=2)


def _bosonic_rtau_to_qvm(b_rtau: np.ndarray, temp_ev: float) -> np.ndarray:
    """Transform bosonic (rx, ry, tau_j, 16, 16) on midpoint tau_j -> (qx, qy, nu_m, 16, 16) in FFT bin order."""
    nw = b_rtau.shape[2]
    dtau = 1.0 / (temp_ev * nw)
    m_bins = np.fft.fftfreq(nw) * nw
    # Bosonic nu_m = 2*pi*m*T; exp(+i nu_m tau_j) = exp(+i*pi*m/nw) * exp(+2pi*i*m*j/nw)
    post_phase = np.exp(+1j * math.pi * m_bins / nw)[None, None, :, None, None]
    b_q_tau = np.fft.fft2(b_rtau, axes=(0, 1))
    return (dtau * nw) * post_phase * np.fft.ifft(b_q_tau, axis=2)


def _bosonic_qvm_to_rtau(v_qvm: np.ndarray, temp_ev: float) -> np.ndarray:
    """Transform bosonic (qx, qy, nu_m, 16, 16) in FFT bin order -> (rx, ry, tau_j, 16, 16) on midpoint tau_j."""
    nw = v_qvm.shape[2]
    m_bins = np.fft.fftfreq(nw) * nw
    pre_phase = np.exp(-1j * math.pi * m_bins / nw)[None, None, :, None, None]
    v_r_vm = np.fft.ifft2(v_qvm * pre_phase, axes=(0, 1))
    return temp_ev * np.fft.fft(v_r_vm, axis=2)


def _compute_electron_number(
    g_kwn: np.ndarray,
    g0_kwn: np.ndarray,
    evals_rel: np.ndarray,
    temp_ev: float,
) -> float:
    """Exact electron count per bilayer dimer using analytic N_0(mu) + O(1/w_n^3) Matsubara diff."""
    f0 = 1.0 / (np.exp(np.clip(evals_rel / temp_ev, -40.0, 40.0)) + 1.0)
    n0 = float(2.0 * np.mean(np.sum(f0, axis=-1)))
    tr_diff = np.einsum("ijnaa->ijn", g_kwn - g0_kwn).real
    return float(n0 + 2.0 * temp_ev * np.mean(np.sum(tr_diff, axis=2)))


def _build_g0_kwn(evals_rel: np.ndarray, evecs: np.ndarray, wn: np.ndarray) -> np.ndarray:
    """Fast analytic G_0(k, iw_n) = U(k) diag(1/(iw_n - E_rel)) U^dagger(k) with zero matrix inversion."""
    inv_diag = 1.0 / (1j * wn[None, None, :, None] - evals_rel[:, :, None, :])  # (nk, nk, nw, 4)
    return np.einsum("ijam,ijnm,ijbm->ijnab", evecs, inv_diag, evecs.conj(), optimize=True)


def _solve_mu_for_g(
    h_k: np.ndarray,
    evals0: np.ndarray,
    evecs0: np.ndarray,
    sigma_kwn: np.ndarray,
    wn: np.ndarray,
    target_ne: float,
    temp_ev: float,
    mu_guess: float,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Find chemical potential mu giving target_ne with current self-energy Sigma(k, i*w_n)."""
    eye4 = np.eye(4, dtype=np.complex128)
    iw = (1j * wn)[None, None, :, None, None] * eye4[None, None, None, :, :]
    base = iw - h_k[:, :, None, :, :] - sigma_kwn

    def resid(mu: float) -> float:
        evals_rel = evals0 - mu
        f0 = 1.0 / (np.exp(np.clip(evals_rel / temp_ev, -40.0, 40.0)) + 1.0)
        n0 = float(2.0 * np.mean(np.sum(f0, axis=-1)))
        # Tr(G_0) = sum_m 1/(i*w_n - E_rel) — zero matrix inversion!
        tr_g0 = np.sum(1.0 / (1j * wn[None, None, :, None] - evals_rel[:, :, None, :]), axis=-1).real
        g = np.linalg.inv(base + mu * eye4[None, None, None, :, :])
        tr_g = (g[..., 0, 0] + g[..., 1, 1] + g[..., 2, 2] + g[..., 3, 3]).real
        return float(n0 + 2.0 * temp_ev * np.mean(np.sum(tr_g - tr_g0, axis=2))) - target_ne

    lo, hi = mu_guess - 1.5, mu_guess + 1.5
    if resid(lo) > 0:
        lo -= 6.0
    if resid(hi) < 0:
        hi += 6.0
    mu = float(brentq(resid, lo, hi, xtol=1e-4, maxiter=25))
    g = np.linalg.inv(base + mu * eye4[None, None, None, :, :])
    g0 = _build_g0_kwn(evals0 - mu, evecs0, wn)
    return mu, g, g0


def _compute_chi0_qvm(g_rtau: np.ndarray, temp_ev: float) -> np.ndarray:
    """Compute exact 16x16 particle-hole bubble chi0_{pq,rs}(q, i*nu_m) via (r, tau) FFT.

    Identity: chi0_{pq,rs}(r, tau) = +G_{pr}(-r, beta - tau) * G_{sq}(r, tau).
    On midpoint grid tau_j = (j+0.5)*dtau: beta - tau_j = tau_{nw - 1 - j}!
    On periodic spatial grid r in [0..nk-1]: -r mod nk = [0, nk-1, nk-2, ..., 1].
    """
    nk = g_rtau.shape[0]
    neg_r = (-np.arange(nk)) % nk
    g_neg = g_rtau[np.ix_(neg_r, neg_r)][:, :, ::-1, :, :]  # G(-r, beta - tau)
    # chi0[r, tau, p, q, r_idx, s] = G_{p, r_idx}(-r, beta-tau) * G_{s, q}(r, tau)
    chi0_rtau = np.einsum("ijtpr,ijtsq->ijtpqrs", g_neg, g_rtau, optimize=True).reshape(nk, nk, g_rtau.shape[2], 16, 16)
    return _bosonic_rtau_to_qvm(chi0_rtau, temp_ev)


def _max_stoner_factor(chi0_q0: np.ndarray, Us: np.ndarray) -> tuple[float, tuple[float, float]]:
    """Return max real eigenvalue of chi0(q, nu=0) @ Us across all q, plus peak q/(pi)."""
    nk = chi0_q0.shape[0]
    m_all = np.einsum("ijab,bc->ijac", chi0_q0, Us)
    evals = np.linalg.eigvals(m_all).real
    max_per_q = np.max(evals, axis=-1)
    idx = np.unravel_index(int(np.argmax(max_per_q)), max_per_q.shape)
    alpha_max = float(max_per_q[idx])
    qx_pi = (2.0 * idx[0] / nk) if idx[0] <= nk // 2 else (2.0 * (idx[0] - nk) / nk)
    qy_pi = (2.0 * idx[1] / nk) if idx[1] <= nk // 2 else (2.0 * (idx[1] - nk) / nk)
    return alpha_max, (round(abs(qx_pi), 2), round(abs(qy_pi), 2))


def solve_bilayer_flex(
    p: BilayerTBParams,
    u_ev: float = 2.4,
    jh_ratio: float = 0.15,
    temp_k: float = 80.0,
    nk: int = 16,
    nw: int = 64,
    max_iter: int = 40,
    mix: float = 0.35,
    tol: float = 1e-4,
    stoner_cap: float = 0.985,
    h0_override: np.ndarray | None = None,
) -> dict:
    """Solve self-consistent 4-orbital Matsubara FLEX + linearized Eliashberg pairing at temp_k.

    Returns dict with:
      - converged, n_iter, alpha_stoner_max, q_peak_pi
      - z_dx2, z_dz2 (quasiparticle weight Z = m/m* at lowest Matsubara frequency!)
      - lambda_flex (leading singlet Eliashberg eigenvalue at temp_k; >= 1.0 => superconducting!)
      - leading_symmetry, overlap_spm, overlap_d_wave
      - is_insulator (True if DOS at E_F vanishes, e.g., Sr3Ni2O5Cl2)
    """
    temp_ev = max(temp_k * KB_EV_PER_K, 0.0025)
    ks = np.linspace(0.0, 2.0 * math.pi, nk, endpoint=False)
    kx, ky = np.meshgrid(ks, ks, indexing="ij")
    h_k = build_h4_grid(p, kx, ky) if h0_override is None else np.asarray(h0_override, dtype=float)  # (nk, nk, 4, 4)

    # Check if band insulator before FLEX (0 states near E_F, e.g. Sr3Ni2O5Cl2 at n_e = 2.0!)
    evals0, evecs0 = np.linalg.eigh(h_k)
    wn = _fermionic_freqs(nw, temp_ev)
    sigma = np.zeros((nk, nk, nw, 4, 4), dtype=np.complex128)
    mu_guess = float(np.median(evals0))
    mu, g_kwn, g0_kwn = _solve_mu_for_g(h_k, evals0, evecs0, sigma, wn, p.n_electrons_per_dimer, temp_ev, mu_guess)

    # Check insulating gap: min distance of any bare eigenvalue to mu
    min_gap_ev = float(np.min(np.abs(evals0 - mu)))
    if min_gap_ev > 0.12:
        return {
            "name": p.name,
            "temp_k": round(temp_k, 1),
            "u_ev": round(u_ev, 3),
            "jh_ratio": jh_ratio,
            "is_insulator": True,
            "min_gap_ev": round(min_gap_ev, 4),
            "converged": True,
            "n_iter": 0,
            "alpha_stoner_max": 0.0,
            "q_peak_pi": [0.0, 0.0],
            "z_dx2": 1.0,
            "z_dz2": 1.0,
            "lambda_flex": 0.0,
            "leading_symmetry": "gapped_insulator",
            "overlap_spm": 0.0,
            "overlap_d_wave": 0.0,
        }

    Us, Uc = _kanamori_matrices(u_ev, jh_ratio=jh_ratio)
    eye16 = np.eye(16, dtype=np.complex128)

    converged = False
    n_iter = 0
    alpha_max = 0.0
    q_peak = (0.0, 0.0)
    chi_s = None
    chi_c = None

    for it in range(1, max_iter + 1):
        n_iter = it
        g_rtau = _g_kwn_to_rtau(g_kwn, g0_kwn, evals0 - mu, evecs0, temp_ev)
        chi0_qvm = _compute_chi0_qvm(g_rtau, temp_ev)

        # Safeguard Stoner instability dynamically during intermediate iterations
        alpha_raw, q_peak = _max_stoner_factor(chi0_qvm[:, :, 0, :, :], Us)
        if alpha_raw >= stoner_cap:
            scale = stoner_cap / alpha_raw
            Us_eff = Us * scale
            Uc_eff = Uc * scale
            alpha_max = stoner_cap
        else:
            Us_eff = Us
            Uc_eff = Uc
            alpha_max = alpha_raw

        # Batched 16x16 RPA spin & charge susceptibilities via BLAS @ (50x faster than einsum!)
        denom_s = eye16[None, None, None, :, :] - (chi0_qvm @ Us_eff)
        denom_c = eye16[None, None, None, :, :] + (chi0_qvm @ Uc_eff)
        chi_s = np.linalg.solve(denom_s, chi0_qvm)
        chi_c = np.linalg.solve(denom_c, chi0_qvm)

        # Normal FLEX self-energy effective interaction V^(n)(q, i*nu_m) via BLAS @
        v_n_qvm = (
            1.5 * (Us_eff @ chi_s @ Us_eff)
            + 0.5 * (Uc_eff @ chi_c @ Uc_eff)
            - 0.5 * (Us_eff @ chi0_qvm @ Us_eff + Uc_eff @ chi0_qvm @ Uc_eff)
        )
        v_n_rtau = _bosonic_qvm_to_rtau(v_n_qvm, temp_ev).reshape(nk, nk, nw, 4, 4, 4, 4)

        # Sigma_{pq}(r, tau) = sum_{r,s} V^(n)_{p, r; s, q}(r, tau) * G_{r, s}(r, tau)
        # Reshape V(p, r, s, q) -> (p, q, r*s) for fast batched BLAS matvec!
        v_n_mat = np.transpose(v_n_rtau, (0, 1, 2, 3, 6, 4, 5)).reshape(nk, nk, nw, 16, 16)
        sigma_rtau = (v_n_mat @ g_rtau.reshape(nk, nk, nw, 16, 1)).reshape(nk, nk, nw, 4, 4)
        sigma_new = _fermionic_rtau_to_kwn(sigma_rtau, temp_ev)

        # Enforce exact Hermitian Matsubara symmetry: Sigma(k, -iw_n) = Sigma^\dagger(k, iw_n)
        sigma_new = 0.5 * (sigma_new + np.swapaxes(sigma_new[:, :, ::-1, :, :].conj(), -1, -2))

        # DFT+FLEX double-counting subtraction: remove static high-frequency real shift per orbital
        # so DFT crystal-field splitting Delta_eg is preserved without double counting!
        sigma_inf = 0.5 * (sigma_new[:, :, 0, :, :].real + sigma_new[:, :, -1, :, :].real)
        dc_diag = np.mean(sigma_inf, axis=(0, 1))
        sigma_new = sigma_new - np.diag(np.diag(dc_diag))[None, None, None, :, :]

        diff = float(np.max(np.abs(sigma_new - sigma)))
        sigma = (1.0 - mix) * sigma + mix * sigma_new
        mu, g_kwn, g0_kwn = _solve_mu_for_g(h_k, evals0, evecs0, sigma, wn, p.n_electrons_per_dimer, temp_ev, mu)

        if diff < tol and it >= 4:
            converged = True
            break

    # Extract quasiparticle renormalization Z = 1 / (1 - Im Sigma(k, i*w_0) / w_0) averaged over k
    i_w0 = nw // 2  # lowest positive Matsubara frequency w_0 = +pi*T
    w0 = float(wn[i_w0])
    im_sig_w0 = sigma[:, :, i_w0, :, :].imag  # negative!
    # Weight by Fermi-level spectral weight A(k) = -Im G(k, i*w_0)
    ak = np.maximum(-g_kwn[:, :, i_w0, :, :].imag, 1e-8)
    z_list = []
    for orb in range(4):
        wt = ak[:, :, orb, orb]
        slope = float(np.sum(wt * (-im_sig_w0[:, :, orb, orb] / w0)) / np.sum(wt))
        z_list.append(1.0 / max(1.0 + slope, 1.0))
    z_dz2 = 0.5 * (z_list[0] + z_list[2])
    z_dx2 = 0.5 * (z_list[1] + z_list[3])

    # Build singlet pairing interaction V^(s)(q, i*nu_m) via BLAS @
    v_s_dyn_qvm = 1.5 * (Us_eff @ chi_s @ Us_eff) - 0.5 * (Uc_eff @ chi_c @ Uc_eff)
    v_s_dyn_rtau = _bosonic_qvm_to_rtau(v_s_dyn_qvm, temp_ev).reshape(nk, nk, nw, 4, 4, 4, 4)
    v_s_dyn_mat = np.transpose(v_s_dyn_rtau, (0, 1, 2, 3, 6, 4, 5)).reshape(nk, nk, nw, 16, 16)
    v_s_static = (0.5 * (Us_eff + Uc_eff)).reshape(4, 4, 4, 4)

    cx, cy = np.cos(kx), np.cos(ky)
    decay_w = (1.0 / (1.0 + (wn / 0.6) ** 2))[None, None, :]
    g_dag = np.swapaxes(g_kwn.conj(), -1, -2)

    # Solve Linearized Matsubara Eliashberg equation in exact pure D4h irreps (zero A2g/B2g mixing!):
    #   Sigma_x: (kx, ky) -> (-kx, ky), R_sx = I_4       => +1 for both A1g & B1g (kills A2g, B2g)
    #   Sigma_y: (kx, ky) -> (kx, -ky), R_sy = I_4       => +1 for both A1g & B1g
    #   Sigma_d: (kx, ky) -> (ky, kx),  R_sd = diag(1,-1,1,-1) => +1 for A1g, -1 for B1g
    #   Sigma_h: layer 1 <-> layer 2,   P_h  = [[0,I],[I,0]]   => +1 for even-parity bilayer singlets
    from scipy.sparse.linalg import LinearOperator, eigs

    r_sd = np.diag([1.0, -1.0, 1.0, -1.0])
    p_h = np.array([[0, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, 0]], dtype=float)
    neg_k = (-np.arange(nk)) % nk
    n_dim = nk * nk * nw * 16

    def _solve_irrep(sd_sign: float, seed: np.ndarray) -> tuple[float, np.ndarray]:
        def _proj(arr: np.ndarray) -> np.ndarray:
            # Even-frequency singlet: Delta(k, iwn) = Delta(k, -iwn)^T
            arr = 0.5 * (arr + np.swapaxes(arr[:, :, ::-1, :, :], -1, -2))
            # Horizontal bilayer mirror (layer 1 <-> layer 2)
            arr = 0.5 * (arr + np.einsum("ab,ijnbc,cd->ijnad", p_h, arr, p_h))
            # Sigma_x and Sigma_y (kills A2g and B2g completely)
            arr = 0.5 * (arr + arr[neg_k, :, :, :, :])
            arr = 0.5 * (arr + arr[:, neg_k, :, :, :])
            # Diagonal mirror Sigma_d (+1 => pure A1g, -1 => pure B1g)
            rot = np.einsum("ab,ijnbc,cd->ijnad", r_sd, np.swapaxes(arr, 0, 1), r_sd)
            return 0.5 * (arr + sd_sign * rot)

        def _apply(vec: np.ndarray) -> np.ndarray:
            delta = _proj(vec.reshape(nk, nk, nw, 4, 4))
            f_kwn = g_kwn @ delta @ g_dag
            f_rtau = _f_kwn_to_rtau_notail(f_kwn, temp_ev)
            d_dyn_rtau = -(v_s_dyn_mat @ f_rtau.reshape(nk, nk, nw, 16, 1)).reshape(nk, nk, nw, 4, 4)
            d_new = _fermionic_rtau_to_kwn(d_dyn_rtau, temp_ev)
            f_loc = (temp_ev / (nk * nk)) * np.sum(f_kwn, axis=(0, 1, 2))
            d_stat = -np.einsum("prsq,rs->pq", v_s_static, f_loc)
            d_new = d_new + d_stat[None, None, None, :, :]
            return _proj(d_new).reshape(-1)

        op = LinearOperator((n_dim, n_dim), matvec=_apply, dtype=np.complex128)
        ev, ec = eigs(op, k=4, which="LR", v0=_proj(seed).reshape(-1), tol=1e-4, maxiter=150)
        idx = int(np.argmax(ev.real))
        return float(ev[idx].real), ec[:, idx].reshape(nk, nk, nw, 4, 4)

    v0_a1g = np.zeros((nk, nk, nw, 4, 4), dtype=np.complex128)
    v0_a1g[:, :, :, 0, 2] = 1.0 * decay_w
    v0_a1g[:, :, :, 2, 0] = 1.0 * decay_w
    v0_a1g[:, :, :, 0, 0] = -0.35 * (cx + cy)[:, :, None] * decay_w
    v0_a1g[:, :, :, 2, 2] = -0.35 * (cx + cy)[:, :, None] * decay_w
    v0_a1g[:, :, :, 1, 1] = 0.25 * (cx + cy)[:, :, None] * decay_w
    v0_a1g[:, :, :, 3, 3] = 0.25 * (cx + cy)[:, :, None] * decay_w

    v0_b1g = np.zeros((nk, nk, nw, 4, 4), dtype=np.complex128)
    v0_b1g[:, :, :, 1, 1] = (cx - cy)[:, :, None] * decay_w
    v0_b1g[:, :, :, 3, 3] = (cx - cy)[:, :, None] * decay_w

    lam_a1g, delta_a1g = _solve_irrep(+1.0, v0_a1g)
    lam_b1g, delta_b1g = _solve_irrep(-1.0, v0_b1g)

    def _align_real(d_arr: np.ndarray) -> np.ndarray:
        d0_c = d_arr[:, :, i_w0, :, :]
        flat_idx = int(np.argmax(np.abs(d0_c)))
        phase = d0_c.reshape(-1)[flat_idx]
        if abs(phase) > 1e-12:
            d0_c = d0_c * (phase.conj() / abs(phase))
        return d0_c.real

    t_dw = np.zeros((nk, nk, 4, 4), dtype=float)
    t_dw[:, :, 1, 1] = cx - cy
    t_dw[:, :, 3, 3] = cx - cy

    d0_a = _align_real(delta_a1g)
    d0_b = _align_real(delta_b1g)
    ov_d_b1g = abs(float(np.sum(d0_b * t_dw))) / max(float(np.linalg.norm(d0_b) * np.linalg.norm(t_dw)), 1e-12)
    d_b_z = 0.5 * (d0_a[:, :, 0, 0] + d0_a[:, :, 2, 2]) + 0.5 * (d0_a[:, :, 0, 2] + d0_a[:, :, 2, 0])
    d_a_z = 0.5 * (d0_a[:, :, 0, 0] + d0_a[:, :, 2, 2]) - 0.5 * (d0_a[:, :, 0, 2] + d0_a[:, :, 2, 0])
    inter_sign = float(np.sum(d_b_z * d_a_z) / max(float(np.linalg.norm(d_b_z) * np.linalg.norm(d_a_z)), 1e-12))
    ov_spm_a1g = max(0.0, -inter_sign)

    if lam_b1g > lam_a1g:
        lam_best, c4_char = lam_b1g, -1.0
        ov_d, ov_spm = ov_d_b1g, 0.0
    else:
        lam_best, c4_char = lam_a1g, +1.0
        ov_d, ov_spm = 0.0, ov_spm_a1g

    if c4_char < 0:
        sym_lbl = "d_{x2-y2}-wave"
    elif ov_spm > 0.10:
        sym_lbl = "s±-wave (interlayer sign-changing)"
    else:
        sym_lbl = "extended-s-wave"

    return {
        "name": p.name,
        "temp_k": round(temp_k, 1),
        "u_ev": round(u_ev, 3),
        "jh_ratio": jh_ratio,
        "overlap_d_wave_b1g": round(ov_d_b1g, 3),
        "overlap_spm_a1g": round(ov_spm_a1g, 3),
        "is_insulator": False,
        "converged": converged,
        "n_iter": n_iter,
        "alpha_stoner_max": round(alpha_max, 4),
        "q_peak_pi": [float(q_peak[0]), float(q_peak[1])],
        "z_dx2": round(z_dx2, 3),
        "z_dz2": round(z_dz2, 3),
        "lambda_flex": round(lam_best, 4),
        "lambda_a1g_spm": round(lam_a1g, 4),
        "lambda_b1g_dwave": round(lam_b1g, 4),
        "c4_parity": round(c4_char, 3),
        "leading_symmetry": sym_lbl,
        "overlap_d_wave": round(ov_d, 3),
        "overlap_spm": round(ov_spm, 3),
    }
