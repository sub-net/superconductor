"""Exact coupled two-gap anisotropic Migdal-Eliashberg solver on the Matsubara axis.

Implements the standard linearized two-band imaginary-axis Eliashberg equations
(Liu, Mazin & Kortus, PRL 87, 087005 (2001); Choi et al., Nature 418, 758 (2002);
Margine & Giustino, PRB 87, 024505 (2013)):

  Z_I(n) = 1 + (1/(2n+1)) * sum_J [ lam_IJ(0) + 2 * sum_{k=1..n} lam_IJ(k) ]
  sum_{J,m>=0} [ lam_IJ(|n-m|) + lam_IJ(n+m+1) - 2*mu*_IJ(w_c) ] * Delta_J(m)/(2m+1)
      = Z_I(n) * Delta_I(n)

Using detailed balance w_I * lam_IJ = w_J * lam_JI and w_I * mu*_IJ = w_J * mu*_JI
(where w_I = N_I / (N_1 + N_2) is the Fermi-level DOS fraction of band I), the
2M x 2M kernel symmetrizes exactly via similarity scaling by sqrt(w_I / (Z_I(n)*(2n+1))).
"""

from __future__ import annotations

import math
import numpy as np
from scipy.linalg import eigvalsh
from scipy.optimize import brentq

from sc_discover.eliashberg import (
    _scale_mu_star_to_cutoff,
    spectral_moments,
)


def two_gap_max_eigenvalue(
    temp_k: float,
    omega: np.ndarray,
    a2f_iso: np.ndarray,
    lambda_matrix: np.ndarray,
    dos_weights: tuple[float, float],
    mu_star_matrix: np.ndarray | None = None,
    mu_star_iso: float = 0.10,
    cutoff_multiplier: float = 8.0,
    max_matsubara: int = 240,
    mu_star_is_cutoff_defined: bool = True,
) -> float:
    """Largest eigenvalue of the symmetrized two-band linearized Eliashberg kernel at T (K).

    Parameters
    ----------
    omega : array of phonon frequencies in K (> 0).
    a2f_iso : isotropic Eliashberg spectral function alpha^2 F(omega) defining the phonon shape.
    lambda_matrix : 2x2 coupling matrix [[lam_11, lam_12], [lam_21, lam_22]] obeying
        w_0 * lam_01 == w_1 * lam_10 (detailed balance).
    dos_weights : (w_0, w_1) positive Fermi-level DOS fractions summing to 1.0.
    mu_star_matrix : optional 2x2 Coulomb matrix at omega_log; if None, uses standard
        DOS-weighted isotropic screening mu*_IJ = mu_star_iso * w_J (exact detailed balance).
    """
    if temp_k <= 1e-4:
        return 10.0

    lam_iso, w_log, w2 = spectral_moments(omega, a2f_iso)
    if lam_iso <= 1e-6:
        return 0.0

    lam_mat = np.asarray(lambda_matrix, dtype=float)
    w_vec = np.asarray(dos_weights, dtype=float)
    w_vec = w_vec / np.sum(w_vec)

    if mu_star_matrix is None:
        # Exact DOS-proportional Coulomb matrix: reduces strictly to single-band mu_star_iso
        # when bands are identical (sum_J mu*_IJ = mu_star_iso for each I).
        mu_mat = np.array(
            [[mu_star_iso * w_vec[0], mu_star_iso * w_vec[1]],
             [mu_star_iso * w_vec[0], mu_star_iso * w_vec[1]]],
            dtype=float,
        )
    else:
        mu_mat = np.asarray(mu_star_matrix, dtype=float)

    w_cut = max(cutoff_multiplier * w2, 6.0 * w_log)
    n_mat = int(math.ceil((w_cut / (2.0 * math.pi * temp_k)) - 0.5))
    n_mat = max(16, min(n_mat, max_matsubara))
    actual_w_cut = (2 * n_mat) * math.pi * temp_k

    # Scale Coulomb matrix to actual Matsubara cutoff only when mu* is defined at omega_log
    if mu_star_is_cutoff_defined or mu_star_iso <= 1e-8:
        mu_eff = mu_mat
    else:
        mu_scale = _scale_mu_star_to_cutoff(mu_star_iso, w_log, actual_w_cut) / mu_star_iso
        mu_eff = mu_mat * mu_scale

    # Normalized spectral shape g(omega) such that 2 * int (g / omega) d_omega = 1
    g_norm = a2f_iso / lam_iso
    m_vals = np.arange(0, 2 * n_mat, dtype=float)
    bosonic_sq = (2.0 * math.pi * temp_k * m_vals) ** 2
    w_col = omega[None, :]
    g_m = np.trapezoid((2.0 * g_norm[None, :] * w_col) / (w_col**2 + bosonic_sq[:, None]), omega, axis=1)

    # Band total couplings: lam_tot[I] = sum_J lam_IJ
    lam_tot = np.sum(lam_mat, axis=1)
    n_idx = np.arange(n_mat)
    prefix_g = np.cumsum(g_m[:n_mat])
    z_band = np.empty((2, n_mat), dtype=float)
    for b in range(2):
        z_band[b] = 1.0 + lam_tot[b] * (2.0 * prefix_g - g_m[0]) / (2.0 * n_idx + 1.0)

    diff_idx = np.abs(n_idx[:, None] - n_idx[None, :])
    sum_idx = n_idx[:, None] + n_idx[None, :] + 1
    g_kernel = g_m[diff_idx] + g_m[sum_idx]

    # Assemble 2N x 2N symmetrized kernel K[(I,n), (J,m)]
    # Original operator: A[(I,n),(J,m)] = (lam_IJ * g_kernel[n,m] - 2*mu_eff[I,J]) / (Z_I(n) * (2m+1))
    # Symmetrized via S_(I,n) = sqrt(w_I * Z_I(n) / (2n+1)):
    # Wait: w_I * (lam_IJ * g - 2 mu_IJ) is symmetric in (I,J)!
    # Multiply row by sqrt(w_I / (Z_I(n)*(2n+1))) and col by sqrt(w_J / (Z_J(m)*(2m+1))) ->
    # Wait: S_I * A_IJ * S_J^{-1} where S_I = sqrt(w_I * Z_I(n) / (2n+1)) gives
    #   [w_I * (lam_IJ * g - 2 mu_IJ)] / sqrt(w_I * Z_I(n)*(2n+1) * w_J * Z_J(m)*(2m+1))
    k_full = np.empty((2 * n_mat, 2 * n_mat), dtype=float)
    d_sqrt = [np.sqrt(w_vec[b] * z_band[b] * (2.0 * n_idx + 1.0)) for b in range(2)]
    for i in range(2):
        for j in range(2):
            block = w_vec[i] * (lam_mat[i, j] * g_kernel - 2.0 * mu_eff[i, j])
            # Symmetrize numerically to guard tiny detailed-balance rounding
            block_t = w_vec[j] * (lam_mat[j, i] * g_kernel - 2.0 * mu_eff[j, i])
            sym_num = 0.5 * (block + block_t)
            k_sym_ij = sym_num / (d_sqrt[i][:, None] * d_sqrt[j][None, :])
            k_full[i * n_mat : (i + 1) * n_mat, j * n_mat : (j + 1) * n_mat] = k_sym_ij

    eig_max = eigvalsh(k_full, subset_by_index=[2 * n_mat - 1, 2 * n_mat - 1])[0]
    return float(eig_max)


def solve_two_gap_eliashberg_tc(
    omega: np.ndarray,
    a2f_iso: np.ndarray,
    lambda_matrix: np.ndarray,
    dos_weights: tuple[float, float],
    mu_star_iso: float = 0.10,
    mu_star_matrix: np.ndarray | None = None,
    max_matsubara: int = 240,
    mu_star_is_cutoff_defined: bool = True,
) -> float:
    """Solve coupled two-gap Matsubara Eliashberg equations for exact Tc (K)."""
    lam_iso, w_log, _ = spectral_moments(omega, a2f_iso)
    if lam_iso <= 0.05 or w_log <= 1.0:
        return 0.0

    def f(t: float) -> float:
        return (
            two_gap_max_eigenvalue(
                t,
                omega,
                a2f_iso,
                lambda_matrix=lambda_matrix,
                dos_weights=dos_weights,
                mu_star_matrix=mu_star_matrix,
                mu_star_iso=mu_star_iso,
                max_matsubara=max_matsubara,
                mu_star_is_cutoff_defined=mu_star_is_cutoff_defined,
            )
            - 1.0
        )

    t_low = 0.5
    if f(t_low) <= 0.0:
        if f(0.15) <= 0.0:
            return 0.0
        t_low = 0.15

    t_high = max(20.0, 0.25 * w_log)
    while f(t_high) > 0.0 and t_high < 600.0:
        t_high *= 1.6
    if f(t_high) > 0.0:
        return float(t_high)
    return float(brentq(f, t_low, t_high, xtol=1e-2, maxiter=50))


def build_scaled_two_gap_matrix(
    lambda_iso: float,
    dos_weights: tuple[float, float] = (0.42, 0.58),
    anisotropy_ratio: float = 2.25,
    interband_fraction: float = 0.19,
) -> np.ndarray:
    """Build a detailed-balance 2x2 coupling matrix reproducing exact isotropic average `lambda_iso`.

    Defaults match MgB2 (w_sigma=0.42, w_pi=0.58; Liu/Mazin/Kortus PRL 2001 & Choi Nature 2002):
    anisotropy_ratio = lam_11 / lam_22 ≈ 2.25, interband_fraction = lam_12 / (lam_11 + lam_12) ≈ 0.19.
    Guarantees:
      1. w_0 * lam_01 == w_1 * lam_10  (exact detailed balance)
      2. w_0 * (lam_00 + lam_01) + w_1 * (lam_10 + lam_11) == lambda_iso  (exact isotropic average)
    """
    w0, w1 = dos_weights
    s = w0 + w1
    w0, w1 = w0 / s, w1 / s

    # Parameterize unscaled matrix: lam_22 = 1.0, lam_11 = anisotropy_ratio
    l22 = 1.0
    l11 = float(anisotropy_ratio)
    # interband_fraction = l12 / (l11 + l12) => l12 = f / (1 - f) * l11
    f = max(0.01, min(interband_fraction, 0.45))
    l12 = (f / (1.0 - f)) * l11
    l21 = (w0 / w1) * l12

    raw_iso = w0 * (l11 + l12) + w1 * (l21 + l22)
    scale = lambda_iso / raw_iso
    return scale * np.array([[l11, l12], [l21, l22]], dtype=float)
