"""End-to-end superconductor screening, inverse-design analysis, and report exporter."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from sc_discover.benchmarks import get_benchmarks
from sc_discover.eliashberg import allen_dynes_tc, solve_eliashberg_tc
from sc_discover.generator import generate_all_candidates
from sc_discover.literature import check_formula_novelty
from sc_discover.models import MaterialCandidate, ScreeningResult
from sc_discover.penalties import audit_candidate
from sc_discover.qe_export import write_cif, write_qe_deck


def screen_one(candidate: MaterialCandidate, naive_mu_star: float = 0.10) -> ScreeningResult:
    """Evaluate one candidate with Allen-Dynes, exact Migdal-Eliashberg, and 2026 failure audit."""
    tc_ad = allen_dynes_tc(
        candidate.lambda_epc,
        candidate.omega_log_k,
        mu_star=naive_mu_star,
        omega_2_k=candidate.omega_2_k,
    )
    tc_me_naive = solve_eliashberg_tc(
        candidate.lambda_epc,
        candidate.omega_log_k,
        candidate.omega_2_k,
        mu_star=naive_mu_star,
        spectral=candidate.spectral,
    )
    tc_corrected, tc_realistic, audit = audit_candidate(
        candidate, tc_me_naive, naive_mu_star=naive_mu_star
    )

    # Composite discovery score balances realistic Tc (K) against synthesis viability (1 - hull_flip_risk)
    viability = max(0.05, 1.0 - audit.hull_flip_risk)
    score = tc_realistic * (viability ** 0.85)

    return ScreeningResult(
        candidate=candidate,
        tc_allen_dynes_naive_k=round(tc_ad, 2),
        tc_eliashberg_naive_k=round(tc_me_naive, 2),
        tc_eliashberg_corrected_k=round(tc_corrected, 2),
        tc_realistic_k=round(tc_realistic, 2),
        audit=audit,
        composite_score=round(score, 2),
    )


def run_benchmark_calibration() -> list[ScreeningResult]:
    """Run all primary-literature benchmarks through the exact Eliashberg + 2026 audit stack."""
    return [screen_one(b) for b in get_benchmarks()]


def run_screening_pipeline(
    out_dir: Path,
    top_n_novelty: int = 20,
    top_n_export: int = 12,
    check_literature: bool = True,
) -> tuple[list[ScreeningResult], list[ScreeningResult]]:
    """Run full local pre-screen, novelty check via scribe-archive, and export CIF + QE decks."""
    out_dir.mkdir(parents=True, exist_ok=True)
    benchmarks = run_benchmark_calibration()
    candidates = generate_all_candidates()
    results = [screen_one(c) for c in candidates]
    results.sort(key=lambda r: r.composite_score, reverse=True)

    if check_literature:
        for res in results[:top_n_novelty]:
            n_hits, ids, status = check_formula_novelty(res.candidate.formula)
            res.arxiv_hits = n_hits
            res.arxiv_top_ids = ids
            res.novelty_status = status

    # Export CIF + QE input decks for top candidates
    cif_dir = out_dir / "cifs"
    qe_dir = out_dir / "qe_decks"
    for res in results[:top_n_export]:
        write_cif(res.candidate, cif_dir / f"{res.candidate.formula}.cif")
        write_qe_deck(res.candidate, qe_dir / res.candidate.formula)

    # Save structured results (JSON + CSV)
    rows = []
    for r in results:
        rows.append(
            {
                "formula": r.candidate.formula,
                "family": r.candidate.family.value,
                "space_group": r.candidate.space_group,
                "a_angstrom": r.candidate.lattice_a_angstrom,
                "lambda_naive": r.candidate.lambda_epc,
                "omega_log_k": r.candidate.omega_log_k,
                "dos_ef": r.candidate.dos_ef_states_ev_atom,
                "tc_ad_naive_k": r.tc_allen_dynes_naive_k,
                "tc_me_naive_k": r.tc_eliashberg_naive_k,
                "mu_star_rpa": r.audit.mu_star_rpa,
                "delta_tc_mu_k": r.audit.delta_tc_mu_star_k,
                "delta_tc_anh_k": r.audit.delta_tc_anharm_vertex_k,
                "tc_realistic_k": r.tc_realistic_k,
                "e_hull_eff_mev": r.audit.effective_hull_mev_atom,
                "hull_flip_risk": r.audit.hull_flip_risk,
                "synthesis_tier": r.audit.synthesis_tier,
                "composite_score": r.composite_score,
                "novelty_status": r.novelty_status,
                "arxiv_hits": r.arxiv_hits,
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "candidates_screened.csv", index=False)
    (out_dir / "candidates_top25.json").write_text(
        json.dumps([r.model_dump() for r in results[:25]], indent=2)
    )
    return benchmarks, results


def inverse_design_293k_frontier() -> list[dict[str, float | str]]:
    """Compute exact physical parameter combinations required to hit realistic Tc >= 293 K at 1 atm.

    Sweeps (omega_log, lambda, dos_ef) under exact Migdal-Eliashberg + 2026 RPA mu* + anharmonic
    penalties to quantify the exact room-temperature design envelope.
    """
    solutions: list[dict[str, float | str]] = []
    for omega_log in (800.0, 1100.0, 1400.0, 1700.0, 2000.0):
        for dos_ef in (0.35, 0.55, 0.90, 1.40):
            # Binary search minimum harmonic lambda needed for realistic Tc >= 293 K
            lo, hi = 0.8, 5.5
            feasible = False
            for _ in range(18):
                mid = 0.5 * (lo + hi)
                cand = MaterialCandidate(
                    formula="DesignTarget",
                    family=generate_all_candidates()[0].family,
                    space_group="Pm-3n",
                    lattice_a_angstrom=5.0,
                    volume_per_atom_a3=8.5,
                    lambda_epc=mid,
                    omega_log_k=omega_log,
                    omega_2_k=omega_log * 1.32,
                    dos_ef_states_ev_atom=dos_ef,
                    fermi_energy_ev=8.0,
                    superfluid_stiffness_k=2400.0,
                    e_hull_mev_atom=5.0,
                    hull_reference_size=1300,
                    has_light_hydrogen_modes=(omega_log >= 1200.0),
                    anharmonicity_index=0.22,
                )
                res = screen_one(cand)
                if res.tc_realistic_k >= 293.0:
                    feasible = True
                    hi = mid
                else:
                    lo = mid
            if feasible:
                solutions.append(
                    {
                        "omega_log_k": omega_log,
                        "dos_ef_states_ev_atom": dos_ef,
                        "min_lambda_required": round(hi, 3),
                        "regime": (
                            "Achievable covalent/hybrid"
                            if hi <= 2.6 and dos_ef <= 0.6
                            else ("Extreme coupling (lattice instability risk)" if hi > 3.0 else "Borderline high-mu*")
                        ),
                    }
                )
    return solutions
