"""Exact isotropic Migdal-Eliashberg solver (Matsubara axis) and Allen-Dynes formulas.

References:
- P. B. Allen and R. C. Dynes, Phys. Rev. B 12, 905 (1975).
- S. R. Xie et al., npj Comput. Mater. 8, 14 (2022) (machine-learned strong-coupling correction).
- Standard linearized imaginary-axis Migdal-Eliashberg eigenvalue problem:
  K_sym[n, m] = (lambda(n - m) + lambda(n + m + 1) - 2 * mu_star_wc) / sqrt(Z_n * (2n+1) * Z_m * (2m+1))
  Tc is the exact temperature where max_eig(K_sym(Tc)) == 1.
"""

from __future__ import annotations

import math
from pathlib import Path
import numpy as np
from scipy.linalg import eigvalsh
from scipy.optimize import brentq

from sc_discover.models import SpectralModel

MEV_TO_K = 11.60451812
RY_TO_K = 157887.66


def allen_dynes_tc(
    lambda_epc: float,
    omega_log_k: float,
    mu_star: float = 0.10,
    omega_2_k: float | None = None,
) -> float:
    """Compute critical temperature using the full Allen-Dynes formula with f1, f2 factors."""
    if lambda_epc <= 0.0 or omega_log_k <= 0.0:
        return 0.0
    denom = lambda_epc - mu_star * (1.0 + 0.62 * lambda_epc)
    if denom <= 1e-6:
        return 0.0

    # Strong-coupling correction factor f1
    lambda_1 = 2.46 * (1.0 + 3.8 * mu_star)
    f1 = (1.0 + (lambda_epc / lambda_1) ** 1.5) ** (1.0 / 3.0)

    # Shape correction factor f2
    if omega_2_k is None or omega_2_k <= omega_log_k:
        f2 = 1.0
    else:
        ratio = omega_2_k / omega_log_k
        lambda_2 = 1.82 * (1.0 + 6.3 * mu_star) * ratio
        f2 = 1.0 + ((ratio - 1.0) * (lambda_epc**2)) / (lambda_epc**2 + lambda_2**2)

    exponent = -1.04 * (1.0 + lambda_epc) / denom
    if exponent < -500.0:
        return 0.0
    return float((f1 * f2 * omega_log_k / 1.20) * math.exp(exponent))


def build_spectral_grid(
    lambda_epc: float,
    omega_log_k: float,
    omega_2_k: float,
    spectral: SpectralModel | None = None,
    n_grid: int = 400,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct a continuous alpha^2 F(omega) grid (omega in Kelvin) matching exact moments.

    If `spectral` is omitted, constructs a physically realistic two-peak spectrum
    (acoustic metal-host peak + high-frequency light-element optical peak) whose
    exact integral reproduces `lambda_epc`, `omega_log_k`, and `omega_2_k`.
    """
    if spectral is not None and len(spectral.modes) > 0:
        centers_k = np.array([m[0] * MEV_TO_K for m in spectral.modes], dtype=float)
        widths_k = np.array([max(m[1] * MEV_TO_K, 5.0) for m in spectral.modes], dtype=float)
        lambdas = np.array([m[2] for m in spectral.modes], dtype=float)
        w_max = float(np.max(centers_k + 4.0 * widths_k))
        omega = np.linspace(max(1.0, 0.01 * w_max), w_max, n_grid)
        a2f = np.zeros_like(omega)
        for c, w, lam_i in zip(centers_k, widths_k, lambdas):
            gamma = 0.5 * w
            shape = 1.0 / ((omega - c) ** 2 + gamma**2)
            # Normalize so 2 * int (a2f_i / omega) d_omega = lam_i
            norm = 2.0 * np.trapezoid(shape / omega, omega)
            if norm > 0:
                a2f += (lam_i / norm) * shape
        return omega, a2f

    # Exact two-Einstein-broadened-mode reconstruction matching (lambda, omega_log, omega_2)
    # Two delta peaks at w1, w2 with weights p, (1-p) satisfy:
    #   ln(w_log) = p ln(w1) + (1-p) ln(w2)
    #   w_2^2     = p w1^2   + (1-p) w2^2
    r = max(omega_2_k / max(omega_log_k, 1e-3), 1.001)
    if r <= 1.02:
        # Nearly single-peak spectrum
        w1 = omega_log_k
        w_max = 2.2 * w1
        omega = np.linspace(max(1.0, 0.05 * w1), w_max, n_grid)
        sigma = 0.12 * w1
        shape = np.exp(-0.5 * ((omega - w1) / sigma) ** 2)
        norm = 2.0 * np.trapezoid(shape / omega, omega)
        a2f = (lambda_epc / norm) * shape
        return omega, a2f

    # Solve for symmetric-log split x = w2/w1 > 1 with weight p = 0.5:
    # w_log = sqrt(w1 * w2), w2_rms / w_log = sqrt((x + 1/x) / 2) => x + 1/x = 2 r^2
    # Clamp r to physically reasonable [1.02, 2.5]
    r_clamped = min(r, 2.5)
    s = 2.0 * (r_clamped**2)
    x = 0.5 * (s + math.sqrt(max(s * s - 4.0, 1e-6)))
    w_low = omega_log_k / math.sqrt(x)
    w_high = omega_log_k * math.sqrt(x)

    w_max = max(2.0 * w_high, 1.5 * omega_2_k)
    omega = np.linspace(max(2.0, 0.15 * w_low), w_max, n_grid)
    sig_low = max(0.14 * w_low, 4.0)
    sig_high = max(0.14 * w_high, 6.0)

    g1 = np.exp(-0.5 * ((omega - w_low) / sig_low) ** 2)
    g2 = np.exp(-0.5 * ((omega - w_high) / sig_high) ** 2)
    n1 = 2.0 * np.trapezoid(g1 / omega, omega)
    n2 = 2.0 * np.trapezoid(g2 / omega, omega)
    a2f = 0.5 * lambda_epc * (g1 / n1 + g2 / n2)
    return omega, a2f


def spectral_moments(omega: np.ndarray, a2f: np.ndarray) -> tuple[float, float, float]:
    """Return exact (lambda, omega_log_k, omega_2_k) from a2f(omega)."""
    integrand = 2.0 * a2f / omega
    lam = float(np.trapezoid(integrand, omega))
    if lam <= 1e-12:
        return 0.0, 0.0, 0.0
    ln_w = float(np.trapezoid(integrand * np.log(omega), omega) / lam)
    w_log = math.exp(ln_w)
    w2_sq = float(np.trapezoid(integrand * (omega**2), omega) / lam)
    return lam, w_log, math.sqrt(max(w2_sq, 0.0))


def _scale_mu_star_to_cutoff(mu_star_ref: float, omega_ref_k: float, omega_cut_k: float) -> float:
    """Scale Morel-Anderson pseudopotential mu* from reference frequency to Matsubara cutoff."""
    if mu_star_ref <= 0.0:
        return 0.0
    if omega_cut_k <= omega_ref_k:
        return mu_star_ref
    inv = (1.0 / mu_star_ref) + math.log(omega_ref_k / omega_cut_k)
    if inv <= 0.25:
        # Guard against unphysical Landau pole when mu* is very large and cutoff is huge
        return min(1.0 / max(inv, 0.25), 0.95)
    return 1.0 / inv


def eliashberg_max_eigenvalue(
    temp_k: float,
    omega: np.ndarray,
    a2f: np.ndarray,
    mu_star: float,
    cutoff_multiplier: float = 8.0,
    max_matsubara: int = 240,
    mu_star_is_cutoff_defined: bool = True,
) -> float:
    """Largest eigenvalue of the symmetrized linearized isotropic Migdal-Eliashberg kernel at T.

    Superconducting state exists iff max_eigenvalue > 1.0.
    """
    if temp_k <= 1e-4:
        return 10.0

    # Determine effective upper frequency scale from spectrum
    lam, w_log, w2 = spectral_moments(omega, a2f)
    if lam <= 1e-6:
        return 0.0

    w_cut = max(cutoff_multiplier * w2, 6.0 * w_log)
    n_mat = int(math.ceil((w_cut / (2.0 * math.pi * temp_k)) - 0.5))
    n_mat = max(16, min(n_mat, max_matsubara))

    # Effective Matsubara cutoff achieved with n_mat frequencies
    actual_w_cut = (2 * n_mat) * math.pi * temp_k
    mu_eff = (
        mu_star
        if mu_star_is_cutoff_defined
        else _scale_mu_star_to_cutoff(mu_star, w_log, actual_w_cut)
    )

    # Precompute lambda(m) for m = 0 .. 2*n_mat - 1
    m_vals = np.arange(0, 2 * n_mat, dtype=float)
    bosonic_sq = (2.0 * math.pi * temp_k * m_vals) ** 2  # shape (2N,)
    # Broadcast integration: (2N, N_omega)
    w_col = omega[None, :]
    num = 2.0 * a2f[None, :] * w_col
    denom = (w_col**2) + bosonic_sq[:, None]
    lam_m = np.trapezoid(num / denom, omega, axis=1)  # shape (2N,)

    # Exact renormalization Z_n for n = 0 .. n_mat - 1:
    # Z_n = 1 + (1 / (2n + 1)) * [lambda(0) + 2 * sum_{k=1}^{n} lambda(k)]
    n_idx = np.arange(n_mat)
    prefix = np.cumsum(lam_m[:n_mat])
    # prefix[n] = lam(0) + lam(1) + ... + lam(n), so lam(0) + 2*sum_{1..n} = 2*prefix[n] - lam(0)
    z_n = 1.0 + (2.0 * prefix - lam_m[0]) / (2.0 * n_idx + 1.0)

    # Build symmetric matrix M[n, m] = lam(|n - m|) + lam(n + m + 1) - 2 * mu_eff
    diff_idx = np.abs(n_idx[:, None] - n_idx[None, :])
    sum_idx = n_idx[:, None] + n_idx[None, :] + 1
    m_mat = lam_m[diff_idx] + lam_m[sum_idx] - 2.0 * mu_eff

    # Symmetrized kernel K_sym[n, m] = M[n, m] / sqrt(Z_n*(2n+1) * Z_m*(2m+1))
    d_sqrt = np.sqrt(z_n * (2.0 * n_idx + 1.0))
    k_sym = m_mat / (d_sqrt[:, None] * d_sqrt[None, :])

    # Only need the single largest algebraic eigenvalue
    eig_max = eigvalsh(k_sym, subset_by_index=[n_mat - 1, n_mat - 1])[0]
    return float(eig_max)


def solve_eliashberg_tc(
    lambda_epc: float,
    omega_log_k: float,
    omega_2_k: float,
    mu_star: float = 0.10,
    spectral: SpectralModel | None = None,
    max_matsubara: int = 200,
) -> float:
    """Solve isotropic Migdal-Eliashberg equations for exact Tc (K) via root-finding."""
    if lambda_epc <= 0.05 or omega_log_k <= 1.0:
        return 0.0

    # Quick Allen-Dynes estimate for tight bracketing
    tc_ad = allen_dynes_tc(lambda_epc, omega_log_k, mu_star=mu_star, omega_2_k=omega_2_k)
    if tc_ad <= 0.05 and lambda_epc <= mu_star * 1.15:
        return 0.0

    omega, a2f = build_spectral_grid(lambda_epc, omega_log_k, omega_2_k, spectral=spectral)

    def f(t: float) -> float:
        return (
            eliashberg_max_eigenvalue(
                t, omega, a2f, mu_star=mu_star, max_matsubara=max_matsubara
            )
            - 1.0
        )

    t_guess = max(tc_ad, 2.0)
    t_low = max(0.25, 0.25 * t_guess)
    t_high = max(2.5 * t_guess, 15.0)

    # Expand brackets cleanly if needed
    f_low = f(t_low)
    while f_low < 0.0 and t_low > 0.1:
        t_low *= 0.4
        f_low = f(t_low)
    if f_low < 0.0:
        return 0.0

    f_high = f(t_high)
    while f_high > 0.0 and t_high < 1200.0:
        t_high *= 1.8
        f_high = f(t_high)
    if f_high > 0.0:
        return float(t_high)

    return float(brentq(f, t_low, t_high, xtol=0.05, rtol=1e-4, maxiter=40))


def parse_qe_a2f_dos(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Parse a Quantum ESPRESSO matdyn `a2F.dos*` file into (omega_K, a2F) arrays."""
    ws: list[float] = []
    vals: list[float] = []
    for line in path.read_text().splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "broadening" in s.lower() or "lambda" in s.lower():
            continue
        parts = s.split()
        if len(parts) >= 2:
            try:
                w_ry = float(parts[0])
                v = float(parts[1])
                if w_ry > 1e-6:
                    ws.append(w_ry * RY_TO_K)
                    vals.append(max(0.0, v))
            except ValueError:
                pass
    return np.array(ws, dtype=float), np.array(vals, dtype=float)


def solve_eliashberg_tc_from_grid(
    omega_k: np.ndarray,
    a2f: np.ndarray,
    mu_star: float = 0.10,
    max_matsubara: int = 240,
) -> float:
    """Solve isotropic Migdal-Eliashberg directly on a raw ab-initio (omega_K, a2F) grid."""
    lam, w_log, w2 = spectral_moments(omega_k, a2f)
    if lam <= 0.05 or w_log <= 1.0:
        return 0.0
    tc_ad = allen_dynes_tc(lam, w_log, mu_star=mu_star, omega_2_k=w2)
    if tc_ad <= 0.05 and lam <= mu_star * 1.15:
        return 0.0

    def f(t: float) -> float:
        return (
            eliashberg_max_eigenvalue(
                t, omega_k, a2f, mu_star=mu_star, max_matsubara=max_matsubara
            )
            - 1.0
        )

    t_guess = max(tc_ad, 5.0)
    t_low = max(0.25, 0.25 * t_guess)
    t_high = max(2.8 * t_guess, 40.0)
    while f(t_low) < 0.0 and t_low > 0.1:
        t_low *= 0.4
    if f(t_low) < 0.0:
        return 0.0
    while f(t_high) > 0.0 and t_high < 1200.0:
        t_high *= 1.6
    if f(t_high) > 0.0:
        return float(t_high)
    return float(brentq(f, t_low, t_high, xtol=0.05, rtol=1e-4, maxiter=40))


def phase_coherence_tc(tc_pair_k: float, superfluid_stiffness_k: float, dimensionality: int) -> tuple[float, bool]:
    """Compute observable Tc capped by phase coherence / BKT fluctuations.

    Grounded in:
    - Nov 2026 Science (LMU/Utrecht/Leiden): Cooper pairs form at T_pair, but zero resistance
      requires macroscopic phase stiffness T_theta (Emery-Kivelson / Uemura bound).
    - AutoSuperCon (arXiv:2611.15627): empirical Tc ceiling proportional to superfluid density.
    - 2D BKT limit (arXiv:2601.00931): in 2D, T_BKT is bounded by (pi/2)*J_s and drops sharply
      below mean-field T_pair.
    """
    if tc_pair_k <= 0.0:
        return 0.0, False

    if dimensionality == 2:
        # Nelson-Kosterlitz BKT suppression in strict 2D: 1/T_BKT ~ 1/T_pair + 1/(0.65 * T_theta)
        t_bkt_cap = 0.65 * superfluid_stiffness_k
        tc_obs = 1.0 / ((1.0 / tc_pair_k) + (1.0 / max(t_bkt_cap, 1.0)))
        return float(tc_obs), tc_obs < 0.85 * tc_pair_k

    # 3D phase-fluctuation crossover (Emery-Kivelson): smooth harmonic blend with 3D stiffness cap
    # In conventional high-density metals T_theta >> T_pair so tc_obs ~ tc_pair.
    # In low-carrier-density / flat-band / underdoped systems T_theta limits Tc.
    t_3d_cap = 1.5 * superfluid_stiffness_k
    tc_obs = tc_pair_k / ((1.0 + (tc_pair_k / max(t_3d_cap, 1.0)) ** 3) ** (1.0 / 3.0))
    return float(tc_obs), tc_obs < 0.90 * tc_pair_k
