"""CLI entry point for `sc-discover`."""

from __future__ import annotations

import argparse
from pathlib import Path

from rich.console import Console
from rich.table import Table

from sc_discover.colab_runner import colab_sessions_summary, colab_usage_summary, stop_all_colab_sessions
from sc_discover.pipeline import (
    inverse_design_293k_frontier,
    run_benchmark_calibration,
    run_screening_pipeline,
)

console = Console()


def cmd_benchmark() -> None:
    results = run_benchmark_calibration()
    table = Table(title="2026 Superconductor Benchmarks (Exact ME + 3-Trap Audit)")
    for col in ("Formula", "P(GPa)", "Ref Tc", "AD(0.1)", "ME(0.1)", "RPA mu*", "dTc_mu*", "dTc_anh", "Realistic Tc", "Eff Hull"):
        table.add_column(col, justify="right" if col != "Formula" else "left")

    for r in results:
        c = r.candidate
        ref = (
            f"{c.experimental_tc_k:.0f} (exp)"
            if c.experimental_tc_k is not None
            else (f"{c.published_dft_tc_k:.0f} (DFT)" if c.published_dft_tc_k is not None else "-")
        )
        table.add_row(
            c.formula,
            f"{c.pressure_gpa:.0f}",
            ref,
            f"{r.tc_allen_dynes_naive_k:.1f}",
            f"{r.tc_eliashberg_naive_k:.1f}",
            f"{r.audit.mu_star_rpa:.3f}",
            f"{r.audit.delta_tc_mu_star_k:+.1f}",
            f"{r.audit.delta_tc_anharm_vertex_k:+.1f}",
            f"[bold]{r.tc_realistic_k:.1f}[/bold]",
            f"{r.audit.effective_hull_mev_atom:.1f} meV",
        )
    console.print(table)


def cmd_run(out_dir: Path, top_k: int, skip_lit: bool) -> None:
    _, results = run_screening_pipeline(
        out_dir=out_dir,
        top_n_novelty=top_k,
        top_n_export=min(15, top_k),
        check_literature=not skip_lit,
    )
    table = Table(title=f"Top {top_k} Ambient-Pressure Candidates (Pareto Ranked)")
    for col in ("#", "Formula", "Family", "ME Naive", "RPA mu*", "Realistic Tc", "Eff Hull", "Score", "Novelty"):
        table.add_column(col, justify="right" if col in ("#", "ME Naive", "RPA mu*", "Realistic Tc", "Eff Hull", "Score") else "left")

    for i, r in enumerate(results[:top_k], 1):
        table.add_row(
            str(i),
            r.candidate.formula,
            r.candidate.family.value,
            f"{r.tc_eliashberg_naive_k:.1f} K",
            f"{r.audit.mu_star_rpa:.3f}",
            f"[bold green]{r.tc_realistic_k:.1f} K[/bold green]",
            f"{r.audit.effective_hull_mev_atom:.1f} meV",
            f"{r.composite_score:.1f}",
            r.novelty_status,
        )
    console.print(table)
    console.print(f"Exported CSV, JSON, CIFs, and QE decks to: {out_dir}")


def cmd_inverse() -> None:
    sols = inverse_design_293k_frontier()
    table = Table(title="Inverse Design Envelope: Minimum Coupling for Realistic Tc >= 293 K at 1 atm")
    for col in ("omega_log (K)", "N(E_F) (st/eV/at)", "Min lambda required", "Physical Regime"):
        table.add_column(col)
    for s in sols:
        table.add_row(
            f"{s['omega_log_k']:.0f}",
            f"{s['dos_ef_states_ev_atom']:.2f}",
            f"{s['min_lambda_required']:.3f}",
            str(s["regime"]),
        )
    console.print(table)


def main() -> None:
    parser = argparse.ArgumentParser(prog="sc-discover")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("benchmark", help="Verify Eliashberg solver and 2026 failure modes on benchmarks")

    p_run = sub.add_parser("run", help="Generate, screen, audit, and export ambient-pressure candidates")
    p_run.add_argument("--out", type=Path, default=Path("results"), help="Output directory")
    p_run.add_argument("--top", type=int, default=20, help="Top candidates to display & check in scribe-archive")
    p_run.add_argument("--no-lit", action="store_true", help="Skip scribe-archive novelty lookup")

    sub.add_parser("inverse-design", help="Compute minimum physical envelope for realistic Tc >= 293 K")

    p_cb = sub.add_parser("colab-status", help="Inspect Colab usage/sessions or emergency stop all")
    p_cb.add_argument("--stop-all", action="store_true", help="Stop all active Colab sessions immediately")

    args = parser.parse_args()
    if args.cmd == "benchmark":
        cmd_benchmark()
    elif args.cmd == "run":
        cmd_run(args.out, args.top, args.no_lit)
    elif args.cmd == "inverse-design":
        cmd_inverse()
    elif args.cmd == "colab-status":
        if args.stop_all:
            console.print(stop_all_colab_sessions())
        console.print(colab_usage_summary())
        console.print(colab_sessions_summary())


if __name__ == "__main__":
    main()
