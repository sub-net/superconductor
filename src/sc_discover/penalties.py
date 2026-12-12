"""Explicit 2026 failure-mode models from recent arXiv (scribe-archive) findings.

Models implemented:
1. RPA-informed Coulomb pseudopotential mu* (Bozier & Pickard, arXiv:2610.12563):
   High Fermi-level DOS N(E_F) drives strong screened repulsion mu and elevated mu*_ME.
   Calibrated so Mg2IrH6 (N_F ~ 1.45 states/eV/atom/spin, high-DOS hydride) reproduces
   mu ~ 0.62 and mu*_ME ~ 0.39 (~40 K Tc suppression vs empirical mu*=0.16), while
   standard metals / MgB2 remain near mu* ~ 0.10-0.13.
2. Anharmonicity & nonadiabatic vertex corrections (Mishra, Belli, Zurek, Margine,
   arXiv:2608.14949; and XYB6C6 quantum anharmonicity, arXiv:2512.05497):
   Computes material-specific diagnostics A_lambda and R_V = omega_ph / E_F.
3. Convex-hull reference-set uncertainty & metastability risk (Gadallah & Ismail,
   arXiv:2611.39233):
   Reproduces the empirical finding that synthesized hydrides lie within <= 9.1 meV/atom
   of a complete hull, and penalizes sparse reference sets where one missing competing
   phase flips a "stable" verdict.
"""

from __future__ import annotations

import math

from sc_discover.eliashberg import phase_coherence_tc, solve_eliashberg_tc
from sc_discover.models import FailureAudit, MaterialCandidate, VerificationTier

K_TO_EV = 8.617333262e-5


def estimate_rpa_mu_star(
    dos_ef_states_ev_atom: float,
    omega_log_k: float,
    fermi_energy_ev: float,
    has_light_hydrogen_modes: bool = True,
) -> tuple[float, float]:
    """Estimate first-principles RPA Coulomb parameter mu and Morel-Anderson mu*.

    Thomas-Fermi / RPA screening gives mu ~ N_F * V_screened, which rises strongly
    with Fermi-level DOS N_F (especially in localized d/H-cage peaks like Mg2IrH6).
    Then Morel-Anderson renormalization gives:
        mu* = mu / (1 + mu * ln(E_F / omega_ph))
    """
    # Calibrated effective screened matrix element V_c (eV * atom * spin)
    # Normal s/p metals & B-C cages: N_F ~ 0.25-0.55 -> mu ~ 0.16-0.28 -> mu* ~ 0.10-0.15
    # High-DOS transition-metal hydrides (e.g. Mg2IrH6, N_F ~ 1.45): mu ~ 0.62 -> mu* ~ 0.37-0.40
    v_eff = 0.44 if has_light_hydrogen_modes else 0.36
    # Saturating RPA screening curve: mu = (N_F * v_eff) / (1 + 0.08 * N_F * v_eff)
    raw = dos_ef_states_ev_atom * v_eff
    mu_rpa = raw / (1.0 + 0.08 * raw)
    mu_rpa = max(0.14, min(mu_rpa, 0.85))

    omega_ph_ev = max(omega_log_k * K_TO_EV, 0.01)
    # Effective retardation ratio E_F / omega_ph
    log_ratio = math.log(max(fermi_energy_ev / omega_ph_ev, 2.0))
    # High-DOS narrow van Hove peaks have reduced effective bandwidth for Coulomb retardation
    if dos_ef_states_ev_atom > 0.9:
        narrowing = 1.0 / (1.0 + 1.15 * (dos_ef_states_ev_atom - 0.9))
        log_ratio = max(0.85, log_ratio * narrowing)

    mu_star = mu_rpa / (1.0 + mu_rpa * log_ratio)
    mu_star = max(0.08, min(mu_star, 0.55))
    return float(mu_rpa), float(mu_star)


def anharmonic_and_vertex_corrections(
    candidate: MaterialCandidate,
) -> tuple[float, float, float, float]:
    """Compute (A_lambda, R_V, lambda_eff, omega_log_eff_k).

    Based on arXiv:2608.14949 (Mishra et al.) and arXiv:2512.05497 (clathrate guest anharmonicity):
    - Strong hydrogen anharmonicity hardens soft harmonic H modes (raising omega_log slightly
      and reducing lambda via A_lambda < 1), e.g., PdH and high-pressure hydrides.
    - Guest-metal quantum fluctuations in B-C clathrates (RbPbB6C6) stabilize soft modes
      with a smaller net suppression of lambda.
    - Nonadiabatic vertex ratio R_V = omega_2 / E_F suppresses effective coupling when R_V > 0.05.
    """
    omega_2_ev = candidate.omega_2_k * K_TO_EV
    r_v = omega_2_ev / max(candidate.fermi_energy_ev, 0.2)

    anh = candidate.anharmonicity_index
    if candidate.anharmonic_stabilizes_lattice:
        # Quantum zero-point motion removes imaginary modes with mild lambda shift (~5-12%)
        a_lambda = max(0.82, 1.0 - 0.14 * anh)
        omega_hardening = 1.0 + 0.06 * anh
    elif candidate.has_light_hydrogen_modes:
        # Harmonic phonon softening overestimates lambda in metastable H-rich lattices
        a_lambda = max(0.62, 1.0 - 0.32 * anh)
        omega_hardening = 1.0 + 0.12 * anh
    else:
        a_lambda = max(0.85, 1.0 - 0.12 * anh)
        omega_hardening = 1.0 + 0.04 * anh

    # Vertex correction suppresses pairing when Migdal ratio R_V is non-negligible
    # Calibrated to LaBeH8 (~4 K drop at modest R_V) and stronger drop for narrow bands
    vertex_factor = 1.0 / (1.0 + 1.4 * max(0.0, r_v - 0.015))

    lam_eff = candidate.lambda_epc * a_lambda * vertex_factor
    w_log_eff = candidate.omega_log_k * omega_hardening
    return float(a_lambda), float(r_v), float(lam_eff), float(w_log_eff)


def hull_reference_audit(candidate: MaterialCandidate) -> tuple[float, float, str]:
    """Audit thermodynamic stability against reference-set completeness (arXiv:2611.39233).

    Empirical benchmark from Gadallah & Ismail (Nov 2026):
    - Synthesized hydrides lie within <= 9.1 meV/atom of a complete hull (3 of 4 within 0.4 meV/atom).
    - Sparse reference sets (< 1000 competing phases in ternary/quaternary space) carry a
      one-phase flip penalty because one omitted competing phase can shift E_hull upward by 15-40 meV/atom.
    """
    # Estimate reference-set under-sampling buffer (meV/atom)
    ref_n = max(candidate.hull_reference_size, 1)
    if ref_n >= 1200:
        ref_uncertainty = 2.0
    else:
        # Monotonic uncertainty shrinking as ~ 1 / sqrt(N)
        ref_uncertainty = min(38.0, 2.0 + 36.0 * math.sqrt(max(0.0, 1.0 - ref_n / 1200.0)) * (120.0 / (ref_n + 120.0)))

    # Steric packing penalty: severe cage mismatch raises true hull distance
    steric_dev = abs(candidate.steric_tolerance - 1.0)
    steric_penalty = 60.0 * max(0.0, steric_dev - 0.08)

    eff_hull = candidate.e_hull_mev_atom + ref_uncertainty + steric_penalty

    # Probability-like risk [0, 1] that a "stable/metastable" verdict flips to unsynthesizable
    # 0 meV -> low risk, 10 meV -> ~0.25, 35 meV -> ~0.65, >80 meV -> ~0.92+
    flip_risk = 1.0 - math.exp(-eff_hull / 38.0)
    if candidate.anharmonic_stabilizes_lattice:
        # Quantum stabilization improves dynamical viability slightly
        flip_risk = max(0.05, flip_risk * 0.88)

    if eff_hull <= 10.0:
        tier = "Tier-1 (synthesizable: <=10 meV/atom)"
    elif eff_hull <= 35.0:
        tier = "Tier-2 (metastable / precursor or quench route)"
    elif eff_hull <= 75.0:
        tier = "Tier-3 (high-risk metastable; thin-film/non-eq only)"
    else:
        tier = "Tier-4 (likely unsynthesizable at 1 atm)"

    return float(eff_hull), float(min(1.0, flip_risk)), tier


def mlip_kohn_anomaly_audit(
    mace_min_thz: float,
    dfpt_min_optical_asr_thz: float | None = None,
    dos_ef_states_ev_atom: float = 0.08,
    imag_mode_h_weight_pct: float = 0.0,
) -> tuple[VerificationTier, str]:
    """Failure Mode 4: Audit MLIP Kohn-anomaly blind spot discovered on KB3C3.

    Universal MLIPs (e.g. MACE-MP-0) lack explicit Fermi-surface nesting / Kohn-anomaly
    physics. In this campaign, MACE-MP-0 predicted KB3C3 dynamically stable (-0.01 THz)
    while real QE 7.6 DFPT + crystal ASR exposed 6 optical instabilities down to -12.49 THz.
    """
    if dfpt_min_optical_asr_thz is None:
        if mace_min_thz < -0.5:
            return VerificationTier.MACE_ONLY, "mlip_unstable"
        if dos_ef_states_ev_atom >= 0.11:
            return VerificationTier.MACE_ONLY, "high_kohn_anomaly_risk_needs_dfpt"
        return VerificationTier.MACE_ONLY, "unverified_by_dfpt"

    if dfpt_min_optical_asr_thz >= -0.5:
        return VerificationTier.DFPT_GAMMA_ASR_VERIFIED, "verified_optical_real"

    # Distinguish pure molecular H-rotor librational saddle (>90% H) from framework collapse
    if imag_mode_h_weight_pct >= 90.0:
        return (
            VerificationTier.DFPT_GAMMA_CAGE_REAL_ROTOR_SADDLE,
            "cage_real_molecular_rotor_saddle",
        )
    return VerificationTier.DFPT_FAILED, "dfpt_optical_instability"


def audit_candidate(
    candidate: MaterialCandidate,
    tc_me_naive_k: float,
    naive_mu_star: float = 0.10,
) -> tuple[float, float, FailureAudit]:
    """Run full 2026 failure-mode audit and return (tc_eliashberg_corrected, tc_realistic, audit)."""
    # 1. RPA mu* penalty
    mu_rpa, mu_star_rpa = estimate_rpa_mu_star(
        candidate.dos_ef_states_ev_atom,
        candidate.omega_log_k,
        candidate.fermi_energy_ev,
        has_light_hydrogen_modes=candidate.has_light_hydrogen_modes,
    )
    tc_after_mu = solve_eliashberg_tc(
        candidate.lambda_epc,
        candidate.omega_log_k,
        candidate.omega_2_k,
        mu_star=mu_star_rpa,
        spectral=candidate.spectral,
    )
    delta_mu = tc_after_mu - tc_me_naive_k

    # 2. Anharmonic + nonadiabatic vertex corrections
    a_lam, r_v, lam_eff, w_log_eff = anharmonic_and_vertex_corrections(candidate)
    w_2_eff = candidate.omega_2_k * (w_log_eff / candidate.omega_log_k)
    tc_corrected = solve_eliashberg_tc(
        lam_eff,
        w_log_eff,
        w_2_eff,
        mu_star=mu_star_rpa,
        spectral=None,  # Reconstruct shifted spectrum with renormalized moments
    )
    delta_anh = tc_corrected - tc_after_mu

    # 3a. Phase coherence / BKT cap
    tc_realistic, phase_limited = phase_coherence_tc(
        tc_corrected,
        candidate.superfluid_stiffness_k,
        candidate.dimensionality,
    )

    # 3b. Convex-hull completeness audit
    eff_hull, flip_risk, tier = hull_reference_audit(candidate)

    audit = FailureAudit(
        mu_rpa=round(mu_rpa, 4),
        mu_star_rpa=round(mu_star_rpa, 4),
        delta_tc_mu_star_k=round(delta_mu, 2),
        a_lambda=round(a_lam, 4),
        r_vertex=round(r_v, 4),
        lambda_effective=round(lam_eff, 4),
        omega_log_effective_k=round(w_log_eff, 1),
        delta_tc_anharm_vertex_k=round(delta_anh, 2),
        tc_phase_ceiling_k=round(tc_realistic, 2),
        phase_limited=phase_limited,
        effective_hull_mev_atom=round(eff_hull, 2),
        hull_flip_risk=round(flip_risk, 4),
        synthesis_tier=tier,
    )
    return float(tc_corrected), float(tc_realistic), audit
