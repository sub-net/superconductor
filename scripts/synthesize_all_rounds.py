"""Synthesize Rounds 1, 2, and 3 (80 crystals total) across MACE-MP-0 + phonopy, QE 7.6 DFT, and QE 7.6 DFPT."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main() -> None:
    rows = []

    # Load all MACE-MP-0 + phonopy rounds
    r1 = json.loads(Path("results/colab_gpu_out/gpu_screen_results.json").read_text())["results"]
    r1_extra = json.loads(Path("results/colab_dft_out/extra_clathrate_screen.json").read_text())
    r2 = json.loads(Path("results/round2_gpu_out/round2_gpu_results.json").read_text())["results"]
    r3 = json.loads(Path("results/round3_gpu_out/round2_gpu_results.json").read_text())["results"]

    # Load all QE 7.6 electronic DFT results
    qe_map = {}
    for p in (
        "results/qe76_out/dft_results.json",
        "results/round2_qe76_out/round2_dft_results.json",
        "results/round3_qe76_part1.json",
        "results/round3_qe76_out/round3_dft_results.json",
    ):
        for rec in json.loads(Path(p).read_text())["results"]:
            if rec.get("status") == "ok":
                qe_map[rec["formula"]] = rec

    # Load real DFPT Gamma-point verdicts
    dfpt_map = {}
    for rec in json.loads(Path("results/kb3c3_dfpt_out/kb3c3_dfpt_summary.json").read_text())["results"]:
        dfpt_map[rec["formula"]] = rec

    all_batches = [
        ("Round1", r1),
        ("Round1b", r1_extra),
        ("Round2", r2),
        ("Round3", r3),
    ]
    seen = set()
    for bname, items in all_batches:
        for m in items:
            f = m["formula"]
            if f in seen or m.get("status", "ok") != "ok":
                continue
            seen.add(f)
            q = qe_map.get(f, {})
            dp = dfpt_map.get(f, {})
            rows.append(
                {
                    "round": bname,
                    "formula": f,
                    "family": m.get("family", "XYB6C6_clathrate"),
                    "mace_ef_ev_at": m.get("e_formation_ev_atom"),
                    "mace_w_min_thz": m.get("omega_min_thz"),
                    "mace_w_log_k": m.get("omega_log_phonon_dos_k"),
                    "mace_stable": m.get("dynamically_stable"),
                    "qe_n_ef_at_sp": q.get("dos_ef_states_ev_atom_spin"),
                    "qe_n_ef_cell": q.get("dos_ef_cell_states_ev"),
                    "qe_c_over_b": q.get("c_to_b_pdos_ratio"),
                    "qe_bc_frac": q.get("bc_dos_fraction", q.get("framework_dos_fraction")),
                    "qe_p_gpa": q.get("dft_pressure_gpa"),
                    "dfpt_gamma_min_thz": dp.get("dft_min_thz"),
                    "dfpt_gamma_stable": dp.get("dft_dynamically_stable"),
                }
            )

    df = pd.DataFrame(rows)
    df.to_csv("results/master_80_crystals.csv", index=False)
    print(f"Master table saved: {len(df)} unique crystals | MACE-stable: {df['mace_stable'].sum()} | QE-DFT measured: {df['qe_n_ef_at_sp'].notna().sum()}")

    # Plot unified 80-crystal landscape
    fig, ax = plt.subplots(figsize=(10.5, 6.2), dpi=160)
    for _, r in df.iterrows():
        ef = r["mace_ef_ev_at"]
        wl = r["mace_w_log_k"]
        if pd.isna(ef) or pd.isna(wl):
            continue
        f = r["formula"]
        if r["dfpt_gamma_stable"] is False:
            ax.scatter(ef, wl, s=120, c="#ff7f0e", marker="D", edgecolors="black", zorder=6)
            ax.annotate(f"{f} (DFPT imag!)", (ef, wl), xytext=(6, -10), textcoords="offset points", fontsize=8, fontweight="bold", color="#b84a00")
        elif pd.notna(r["qe_n_ef_at_sp"]) and r["mace_stable"]:
            ax.scatter(ef, wl, s=110, c="#1f77b4", edgecolors="black", zorder=5)
            if f in ("SnB3C7", "PbB3C7", "NH4SrB6C6", "NH4CaB6C6", "NH4PbB6C6", "NaSrB6C6", "KCaB6C6", "SrB3C3", "RbPbB6C6", "NaSrB8C4", "SrB3C7", "CaB3C3"):
                ax.annotate(f, (ef, wl), xytext=(5, 4), textcoords="offset points", fontsize=8, fontweight="bold")
        elif r["mace_stable"]:
            ax.scatter(ef, wl, s=60, c="#2ca02c", alpha=0.85, edgecolors="black", zorder=4)
        else:
            ax.scatter(ef, wl, s=45, c="#d62728", marker="x", alpha=0.65, zorder=3)
            if f in ("TlB2C8", "NH4B2C8", "Mg2IrH6", "PdH4", "PH4B2C8"):
                ax.annotate(f, (ef, wl), xytext=(5, 3), textcoords="offset points", fontsize=7.5, color="#901010")

    ax.axvline(0.0, color="gray", linestyle="--", linewidth=1.0)
    ax.scatter([], [], s=110, c="#1f77b4", edgecolors="black", label="MACE-stable + QE 7.6 DFT metallic")
    ax.scatter([], [], s=120, c="#ff7f0e", marker="D", edgecolors="black", label="MACE false positive caught by real QE DFPT (KB3C3, NaCaB6C6)")
    ax.scatter([], [], s=60, c="#2ca02c", edgecolors="black", label="MACE + phonopy stable (untested in QE DFPT)")
    ax.scatter([], [], s=45, c="#d62728", marker="x", label="MACE + phonopy unstable (imaginary modes)")
    ax.set_xlabel("MACE-MP-0 Formation Energy, $E_f$ (eV / atom)")
    ax.set_ylabel("Phonopy 2×2×2 Phonon DOS $\\omega_{\\log}$ (K)")
    ax.set_title("80-Crystal Ambient-Pressure Superconductor Discovery Landscape (Rounds 1–3)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=True, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig("results/master_landscape_80.png")
    plt.close(fig)
    print("Saved results/master_landscape_80.png")


if __name__ == "__main__":
    main()
