"""CLI entry point for `sc-discover`."""

from __future__ import annotations

import argparse
import json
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


def cmd_summary(results_dir: Path) -> None:
    """Print unified morning dashboard across all 5 rounds, DFPT ASR, Hull/H(P), 300 K MD, and ab-initio EPC."""
    ledger_p = results_dir / "overnight_ledger.json"
    if ledger_p.exists():
        led = json.loads(ledger_p.read_text())
        stages = led.get("stages", [])
        spent = stages[-1].get("total_spent_cu", 0.0) if stages else 0.0
        console.print(
            f"[bold cyan]Overnight Campaign Ledger[/bold cyan]: "
            f"stages={len(stages)}, CU spent={spent:.2f} / {led.get('max_spend_cu', 40.0):.1f}"
        )

    # 1. DFPT crystal-ASR table
    asr_p = results_dir / "round4_dfpt_out" / "asr_audit.json"
    nh4_p = results_dir / "obj3_nh4_dfpt_out" / "obj3_nh4_asr_audit.json"
    t_dfpt = Table(title="First-Principles QE DFPT Gamma + Crystal-ASR Verdicts")
    for col in ("Formula", "Min Optical ASR (THz)", "Imag Optical", "Verification Tier"):
        t_dfpt.add_column(col)
    if asr_p.exists():
        for row in json.loads(asr_p.read_text()).get("verdicts", []):
            opt = row.get("asr_min_optical_thz")
            n_im = row.get("asr_n_imag_optical", 0)
            tier = "DFPT-Gamma-ASR-verified" if row.get("gamma_optical_stable") else "DFPT-FAILED (Kohn anomaly)"
            t_dfpt.add_row(row["formula"], f"{opt:+.2f}" if opt is not None else "-", str(n_im), tier)
    if nh4_p.exists():
        for f, d in json.loads(nh4_p.read_text()).items():
            t_dfpt.add_row(
                f,
                f"{d['asr_imag_modes_thz'][0]:+.2f} (H-rotor) / {d['min_real_cage_mode_thz']:+.2f} (cage)",
                "3 (98.6% H)",
                d["verdict"],
            )
    console.print(t_dfpt)

    # 2. Hull + H(P) + 300 K MD table
    obj4_p = results_dir / "obj4_hull_hp_md_out" / "obj4_hull_hp_md.json"
    if obj4_p.exists():
        o4 = json.loads(obj4_p.read_text())
        md_by_f = {r["formula"]: r for r in o4.get("md_300k", [])}
        t_o4 = Table(title="Competing-Phase Hull dH(P) [meV/at] & 300 K NVT MD")
        for col in ("Formula", "dH@0 GPa", "dH@15 GPa", "dH@30 GPa", "dH@50 GPa", "300 K BC RMSD", "300 K Intact"):
            t_o4.add_column(col, justify="right" if col != "Formula" else "left")
        for row in o4.get("hull_and_hp", []):
            md = md_by_f.get(row["formula"])
            rmsd_s = f"{md['framework_rmsd_angstrom']:.3f} A" if md else "-"
            intact_s = ("PASS" if md["cage_intact_300k"] else "SOFT/FAIL") if md else "-"
            t_o4.add_row(
                row["formula"],
                f"{row['dh_hull_0gpa_mev']:+.1f}",
                f"{row['dh_hull_15gpa_mev']:+.1f}",
                f"{row['dh_hull_30gpa_mev']:+.1f}",
                f"{row['dh_hull_50gpa_mev']:+.1f}",
                rmsd_s,
                intact_s,
            )
        console.print(t_o4)

    # 3. Uncalibrated Ab-Initio EPC summary
    epc_in_p = results_dir / "obj5_epc_out" / "obj5_inb2c8_eliashberg.json"
    epc_pb_p = results_dir / "obj5b_pbb3c7_epc_out" / "obj5b_pbb3c7_epc.json"
    if epc_in_p.exists() or epc_pb_p.exists():
        t_epc = Table(title="Uncalibrated QE 7.2 Ab-Initio Electron-Phonon Coupling")
        for col in ("Formula", "Scope", "sigma (Ry)", "lambda", "omega_log (K)", "Tc (mu*=0.10 / 0.13)"):
            t_epc.add_column(col)
        if epc_in_p.exists():
            rows = json.loads(epc_in_p.read_text())
            r20 = next((r for r in rows if abs(r["sigma_ry"] - 0.02) < 1e-4), rows[0])
            t_epc.add_row(
                "InB2C8 (benchmark)",
                "Full 2x2x2 BZ + matdyn a2F",
                f"{r20['sigma_ry']:.3f}",
                f"{r20['lambda']:.3f}",
                f"{r20['wlog_k']:.1f}",
                f"{r20['tc_me_010']:.1f} K / {r20['tc_me_013']:.1f} K (ME)",
            )
        if epc_pb_p.exists():
            d = json.loads(epc_pb_p.read_text())
            qrows = d.get("qpoint_epc_by_sigma", [])
            r15 = next((r for r in qrows if abs(r["sigma_ry"] - 0.015) < 1e-4), qrows[0] if qrows else None)
            if r15:
                t_epc.add_row(
                    "PbB3C7 (novel)",
                    "Gamma q-point (uncalibrated)",
                    f"{r15['sigma_ry']:.3f}",
                    f"{r15['lambda_qavg']:.3f}",
                    f"{r15['omega_log_k']:.1f}",
                    f"{r15['tc_ad_010_k']:.1f} K (AD, Gamma-only)",
                )
        console.print(t_epc)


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

    p_sum = sub.add_parser("summary", help="Print unified multi-round discovery & verification dashboard")
    p_sum.add_argument("--results", type=Path, default=Path("results"), help="Results directory")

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
    elif args.cmd == "summary":
        cmd_summary(args.results)


if __name__ == "__main__":
    main()
