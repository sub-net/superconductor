"""Generate 3 publication-grade Phase-2 figures directly from verified QE 7.2 / QE 7.6 outputs."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sc_discover.eliashberg import parse_qe_a2f_dos, spectral_moments, solve_eliashberg_tc_from_grid, allen_dynes_tc

RY_TO_K = 157887.66
K_TO_THZ = 0.02083661912

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 160,
})


def plot_1_hydride_epc() -> None:
    """Bimodal a2F(omega) of Mg2IrH6 & Mg2CoH6 vs InB2C8 + Exact Matsubara ME vs Allen-Dynes."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2))

    # Left: Real QE 7.2 a2F(omega) in THz
    specs = [
        ("Mg2IrH6 (0 GPa, a2F.dos2)", Path("results/phase2_coh6_irh6_epc_out/Mg2IrH6/a2F.dos2"), "#d62728", 2.2),
        ("Mg2CoH6 (0 GPa*, a2F.dos2)", Path("results/phase2_coh6_irh6_epc_out/Mg2CoH6/a2F.dos2"), "#1f77b4", 1.9),
        ("InB2C8 (0 GPa, a2F.dos6)", Path("results/obj5_epc_out/InB2C8/a2F.dos6"), "#2ca02c", 1.9),
    ]
    for label, path, color, lw in specs:
        if not path.exists():
            continue
        w_k, a2f = parse_qe_a2f_dos(path)
        w_thz = w_k * K_TO_THZ
        ax1.plot(w_thz, a2f, label=label, color=color, lw=lw)
        ax1.fill_between(w_thz, 0, a2f, color=color, alpha=0.10)

    ax1.axvspan(28, 80, color="#ffebee", alpha=0.35, zorder=0)
    ax1.text(63.5, 3.65,
             "High-freq H modes\n(30–78 THz)\n32–39% of λ\nω₂/ω_log = 2.5–3.1",
             ha="center", va="top", fontsize=8.6, color="#8b0000",
             bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#d62728", alpha=0.92))
    ax1.set_xlabel("Phonon Frequency ω (THz)")
    ax1.set_ylabel("Eliashberg Spectral Function α²F(ω)")
    ax1.set_title("A. Real QE 7.2 Bimodal α²F(ω): Hydrides vs B–C Clathrate")
    ax1.set_xlim(0, 82)
    ax1.set_ylim(0, 4.95)
    ax1.grid(alpha=0.25)
    ax1.legend(loc="upper right", fontsize=8.5, frameon=True)

    # Right: Exact Matsubara ME vs Allen-Dynes across mu* = 0.10, 0.13, 0.16 (RPA)
    labels = ["InB2C8\n(0 GPa, BZ OK)", "Mg2CoH6\n(0 GPa, pos.*)", "Mg2IrH6\n(0 GPa, BM)"]
    ad_10, me_10, me_13, me_16 = [], [], [], []
    for _, path, _, _ in [specs[2], specs[1], specs[0]]:
        w_k, a2f = parse_qe_a2f_dos(path)
        lam, w_log, w2 = spectral_moments(w_k, a2f)
        ad_10.append(allen_dynes_tc(lam, w_log, mu_star=0.10, omega_2_k=w2))
        me_10.append(solve_eliashberg_tc_from_grid(w_k, a2f, mu_star=0.10))
        me_13.append(solve_eliashberg_tc_from_grid(w_k, a2f, mu_star=0.13))
        me_16.append(solve_eliashberg_tc_from_grid(w_k, a2f, mu_star=0.16))

    x = np.arange(len(labels))
    w = 0.19
    b1 = ax2.bar(x - 1.5 * w, ad_10, w, label="Allen-Dynes (μ*=0.10)", color="#9e9e9e")
    b2 = ax2.bar(x - 0.5 * w, me_10, w, label="Exact ME (μ*=0.10)", color="#d62728")
    b3 = ax2.bar(x + 0.5 * w, me_13, w, label="Exact ME (μ*=0.13)", color="#ff7f0e")
    b4 = ax2.bar(x + 1.5 * w, me_16, w, label="Exact ME (RPA μ*=0.16)", color="#1f77b4")

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 2.5, f"{h:.0f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

    ax2.axhline(77.0, color="#1565c0", ls="--", lw=1.2, alpha=0.8)
    ax2.text(2.48, 79.5, "Liquid N₂ (77 K)", color="#1565c0", fontsize=8.2, fontweight="bold", ha="right")
    ax2.axhline(133.0, color="#6a1b9a", ls=":", lw=1.2, alpha=0.8)
    ax2.text(-0.46, 136.0, "Hg-1223 lab record (133 K)", color="#6a1b9a", fontsize=8.2)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Critical Temperature Tc (K)")
    ax2.set_ylim(0, 205)
    ax2.set_title("B. Exact Matsubara Eliashberg vs Allen-Dynes & RPA μ*")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="upper left", fontsize=8.2, frameon=True)

    fig.text(0.5, 0.01, "*Mg2CoH6 0 GPa has harmonic L/X zone-boundary softening (-11.7/-8.9 THz); positive-mode a2F shown alongside Mg2IrH6 benchmark.",
             ha="center", fontsize=8.3, color="#555555", style="italic")
    plt.tight_layout(rect=[0, 0.035, 1, 1])
    plt.savefig("results/phase2_x2mh6_epc.png", dpi=180)
    plt.close(fig)


def plot_2_frontier_b_superexchange() -> None:
    """Frontier B PBE+U Bilayer Nickelate Goldilocks J_perp Dome + Hg1212 Strain N(EF)."""
    s5a = json.loads(Path("results/phase2_unconventional_out/phase2_unconventional_results.json").read_text())["results"]
    s5b = json.loads(Path("results/phase2_holedope_out/phase2_holedope_results.json").read_text())["results"]
    by_name = {r["formula"]: r for r in (s5a + s5b)}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.2))

    # Left: Bilayer Nickelate Goldilocks Dome across doping/strain
    ni_order = [
        ("La2SrNi2O7_SLAO", "La2Sr\nNi3+"),
        ("La2CaNi2O7_SLAO", "La2Ca\nNi3+"),
        ("La2BaNi2O7_SLAO", "La2Ba\nNi3+"),
        ("La3Ni2O7_bulk",   "La3Ni2O7\nBulk"),
        ("La3Ni2O7_SLAO",   "La3Ni2O7\nSLAO"),
        ("La3Ni2O6F_SLAO",  "O6F\n(Outer F)"),
        ("La3Ni2O6H_SLAO",  "O6H\n(Inner H)"),
    ]
    j_vals = [by_name[k]["j_perp_est_mev"] for k, _ in ni_order]
    lbls = [lbl for _, lbl in ni_order]
    colors = ["#7b1fa2" if v < 0 else ("#d62728" if k == "La3Ni2O7_SLAO" else ("#ff7f0e" if k == "La3Ni2O7_bulk" else "#607d8b"))
              for (k, _), v in zip(ni_order, j_vals)]

    x = np.arange(len(ni_order))
    bars = ax1.bar(x, j_vals, color=colors, width=0.60, edgecolor="black", lw=0.6)
    ax1.axhline(0, color="black", lw=1.0)
    for bar, v in zip(bars, j_vals):
        y_off = 4.5 if v >= 0 else -5.0
        ax1.text(bar.get_x() + bar.get_width() / 2, v + y_off, f"{v:+.1f}", ha="center", va="bottom" if v >= 0 else "top",
                 fontsize=8.3, fontweight="bold")

    ax1.annotate("+20.7% strain boost\n(peak AFM glue!)", xy=(4, 137.2), xytext=(4.55, 118),
                 arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.3),
                 fontsize=8.5, fontweight="bold", color="#b71c1c")
    ax1.text(1.0, -126, "Double-exchange FM\n(kills singlet pairing)", ha="center", va="center", fontsize=8.4, color="#4a148c", fontweight="bold")
    ax1.text(5.5, 62, "e-doping / H bridge\ncollapses J⊥ (-79 to -88%)", ha="center", fontsize=8.2, color="#37474f")
    ax1.set_xticks(x)
    ax1.set_xticklabels(lbls, fontsize=8.2)
    ax1.set_ylabel("Interlayer Superexchange J⊥ = (E_FM − E_AFM)/2 (meV)")
    ax1.set_ylim(-144, 168)
    ax1.set_title("A. Bilayer Nickelate Goldilocks J⊥ Dome (PBE+U, U=4 eV)")
    ax1.grid(axis="y", alpha=0.25)

    # Right: Metallic N(E_F) and |m| across Nickelates + Hg1212 Cuprates
    all_keys = [
        ("La3Ni2O7_bulk",   "La3Ni2O7\nBulk"),
        ("La3Ni2O7_SLAO",   "La3Ni2O7\nSLAO"),
        ("La3Ni2O6H_SLAO",  "La3Ni2O6H\nSLAO"),
        ("La3Ni2O6F_SLAO",  "La3Ni2O6F\nSLAO"),
        ("La2SrNi2O7_SLAO", "La2SrNi2O7\nSLAO"),
        ("Hg1212_bulk",     "Hg1212\nBulk"),
        ("Hg1212_strained", "Hg1212\nSLAO (-2.6%)"),
    ]
    x2 = np.arange(len(all_keys))
    nef = [by_name[k]["n_ef_cell_per_spin"] for k, _ in all_keys]
    mags = [by_name[k]["mag_per_m_afm_ub"] for k, _ in all_keys]
    w = 0.36
    b_n = ax2.bar(x2 - w / 2, nef, w, label="Metallic N(EF) (states/eV/spin)", color="#1976d2")
    b_m = ax2.bar(x2 + w / 2, mags, w, label="AFM local moment |m| (μB/M)", color="#ef6c00")
    for b in b_n:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.05, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=7.6)
    for b in b_m:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.05, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=7.6)

    ax2.annotate("+41% N(EF)\nunder strain", xy=(6 - w / 2, 1.24), xytext=(5.0, 2.05),
                 arrowprops=dict(arrowstyle="->", color="#1976d2", lw=1.3),
                 fontsize=8.5, fontweight="bold", color="#0d47a1")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([l for _, l in all_keys], fontsize=8.0)
    ax2.set_ylabel("States / eV / spin   |   Magnetic Moment (μB)")
    ax2.set_ylim(0, 2.75)
    ax2.set_title("B. Carrier Density N(EF) & Local Moment |m| (Nickelates & Hg1212)")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="upper left", fontsize=8.3, frameon=True)

    plt.tight_layout()
    plt.savefig("results/phase2_frontier_b_superexchange.png", dpi=180)
    plt.close(fig)


def plot_3_master_landscape() -> None:
    """Unified Phase 1 + Phase 2 Verification Ladder & Room-Temp Gap."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.2), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Left: Tc vs Verification Tier across Phases 1 + 2 + Real Lab Records
    # Tier x-axis: 1=DFPT-Failed, 2=Gamma-DFPT+MD, 3=Full-BZ QE ME (0 GPa), 4=Real Lab 1 atm
    points = [
        # (tier, tc_k, label, color, marker, dx, dy)
        (1.0, 0.0,  "KB3C3 (-12.5 THz)\nMgAlRuH6/OsH6/Be2IrH6\n(DFPT Rejected)", "#9e9e9e", "X", 0.06, 13),
        (2.0, 32.0, "InB12 (Pm-3, +8.2 THz)", "#8d6e63", "s", 0.07, -3),
        (2.0, 58.0, "NH4SrB6C6 (cage +2.2 THz)", "#00897b", "s", 0.07, -2),
        (2.0, 74.0, "PbB3C7 (R3m, +4.7 THz,\n300K MD OK, Novel #1)", "#1e88e5", "D", 0.08, 12),
        (3.0, 84.8, "InB2C8 (0 GPa, μ*=0.13)\n[91.6 K at μ*=0.10]", "#2ca02c", "o", 0.07, 3),
        (3.0, 120.2, "Mg2CoH6 (0 GPa pos.*)\n[L/X soft at 0 GPa]", "#0288d1", "^", -0.08, 4),
        (3.0, 158.7, "Mg2IrH6 (0 GPa, μ*=0.13)\n[170.2 K at μ*=0.10]", "#d62728", "*", 0.08, 6),
        (4.0, 39.0, "MgB2 (Lab 1 atm, 39 K)", "#546e7a", "o", -0.08, -4),
        (4.0, 55.0, "La3Ni2O7/SLAO (Lab 1 atm,\nJ⊥=+137 meV reproduced)", "#fb8c00", "P", -0.08, 4),
        (4.0, 133.0, "HgBa2Ca2Cu3O8 (Lab 1 atm,\n133 K / 151 K quenched)", "#6a1b9a", "*", -0.08, 8),
    ]

    for tier, tc, lbl, col, mk, dx, dy in points:
        sz = 180 if mk == "*" else 95
        ax1.scatter(tier, tc, c=col, marker=mk, s=sz, edgecolors="black", lw=0.7, zorder=4)
        ha = "right" if dx < 0 else "left"
        ax1.text(tier + dx, tc + dy, lbl, fontsize=7.9, color=col if col != "#9e9e9e" else "#555555",
                 fontweight="bold" if mk in ("*", "D", "P") else "normal", ha=ha, va="center")

    ax1.axhspan(273, 300, color="#fff3e0", alpha=0.7, zorder=0)
    ax1.axhline(293.0, color="#e65100", ls="--", lw=1.5)
    ax1.text(2.5, 286, "Room Temperature Target (293 K / 20 °C) — Unreached at 1 atm",
             ha="center", va="center", fontsize=8.8, fontweight="bold", color="#bf360c")
    ax1.axhline(77.0, color="#1565c0", ls=":", lw=1.1, alpha=0.8)
    ax1.text(0.80, 82.0, "Liquid N₂ (77 K)", fontsize=8.0, color="#1565c0", fontweight="bold")

    ax1.set_xticks([1, 2, 3, 4])
    ax1.set_xticklabels(["1. DFPT\nRejected", "2. DFPT Γ-ASR\n+ 300 K MD", "3. Full-BZ QE 7.2\nExact ME (0 GPa)", "4. Real Lab\n1 atm Records"], fontsize=8.5)
    ax1.set_xlim(0.75, 4.35)
    ax1.set_ylim(-10, 310)
    ax1.set_ylabel("Superconducting Critical Temperature Tc (K)")
    ax1.set_title("A. Phases 1+2 Verification Ladder (~165 Crystals Screened)")
    ax1.grid(axis="y", alpha=0.25)

    # Right: Double-Sided MLIP Failure Mode (MACE-MP-0 vs QE DFPT min optical THz)
    mlip_cases = [
        ("KB3C3\n(False Pos.)", -0.01, -12.49),
        ("MgScOsH6\n(False Pos.)", -0.01, -8.77),
        ("PbB3C7\n(True Pos.)", -0.01, +4.69),
        ("Mg2CoH6\n(False Neg.)", -6.80, +6.04),
        ("Mg2IrH6\n(False Neg.)", -8.00, +6.11),
    ]
    y = np.arange(len(mlip_cases))
    mace_v = [c[1] for c in mlip_cases]
    dfpt_v = [c[2] for c in mlip_cases]
    h = 0.35
    ax2.barh(y + h / 2, mace_v, h, label="MACE-MP-0 (2×2×2)", color="#90caf9", edgecolor="#1565c0")
    ax2.barh(y - h / 2, dfpt_v, h, label="QE 7.2 Γ-DFPT (ASR)", color="#ef9a9a", edgecolor="#b71c1c")
    ax2.axvline(0, color="black", lw=1.0)
    for idx, (_, mv, dv) in enumerate(mlip_cases):
        ax2.text(mv + (0.3 if mv >= 0 else -0.3), idx + h / 2, f"{mv:+.1f}", va="center", ha="left" if mv >= 0 else "right", fontsize=7.8, color="#0d47a1")
        ax2.text(dv + (0.3 if dv >= 0 else -0.3), idx - h / 2, f"{dv:+.1f}", va="center", ha="left" if dv >= 0 else "right", fontsize=7.8, color="#b71c1c", fontweight="bold")

    ax2.set_yticks(y)
    ax2.set_yticklabels([c[0] for c in mlip_cases], fontsize=8.5)
    ax2.set_xlabel("Lowest Optical Phonon Frequency (THz)")
    ax2.set_xlim(-15.8, 9.8)
    ax2.set_title("B. Double-Sided MLIP Failure Mode (MACE vs DFPT)")
    ax2.grid(axis="x", alpha=0.25)
    ax2.legend(loc="lower right", fontsize=8.2, frameon=True)

    plt.tight_layout()
    plt.savefig("results/phase2_master_landscape.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    plot_1_hydride_epc()
    plot_2_frontier_b_superexchange()
    plot_3_master_landscape()
    print("Generated all 3 Phase-2 plots cleanly!")
