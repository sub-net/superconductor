"""Generate 3 publication-grade Phase-5 figures (Ambient Honeycombs + 5-pt Li2BH6 Dome + Grand Ultra-Light Map)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sc_discover.eliashberg import parse_qe_a2f_dos


def plot_ambient_honeycombs_and_hulls() -> None:
    hulls_raw = json.loads(Path("results/phase5_stage4b_hulls_out/phase5_stage4b_hulls_cab3c7.json").read_text())["layered_hulls"]
    dh_map = {r["formula"]: r["dH_elem_mev_per_atom"] for r in hulls_raw}

    # Full-BZ min phonons (THz) from Phases 4-5
    bz_map = {
        "MgB2": 0.244, "MgLiB4": 0.127, "LiB2": 0.260, "LiB2C2": 0.177,
        "KB2C2": -1.976, "LiB3C3": -3.085, "MgB3C3": -3.112, "CaB3C3": -11.252, "LiB2N2": -11.877,
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.5), dpi=180)
    fig.patch.set_facecolor("white")

    # Left: dH_elem vs bz_min quadrant map (green quadrant strictly below dH=0 -> ymax = 360 / 825 = 0.436)
    ax1.axvspan(0.0, 2.5, ymin=0.0, ymax=360.0 / 825.0, color="#d4edda", alpha=0.38)
    ax1.axhline(0.0, color="#2c3e50", ls="--", lw=1.1, alpha=0.75)
    ax1.axvline(0.0, color="#2c3e50", ls="--", lw=1.1, alpha=0.75)
    ax1.text(0.15, -280, "EXOTHERMIC +\nFULL-BZ STABLE\n(All 4 Winners!)", fontsize=8.3, fontweight="bold", color="#1e8449")

    pts_off = {
        "MgB2": (9, -12), "MgLiB4": (9, -16), "LiB2C2": (-82, -22), "LiB2": (9, 6),
        "KB2C2": (-46, -12), "LiB3C3": (-46, -12), "MgB3C3": (-54, 6), "CaB3C3": (8, -4), "LiB2N2": (8, 5),
    }
    for name, bz in bz_map.items():
        dh = dh_map[name]
        ok = bz > 0 and dh < 0
        col = "#1e8449" if ok else "#c0392b"
        mk = "o" if ok else "X"
        ms = 9 if ok else 8
        y_plot = max(dh, -330.0)
        ax1.plot(bz, y_plot, marker=mk, color=col, ms=ms, mec="#1c2833", mew=0.7, zorder=5)
        dx, dy = pts_off[name]
        lbl = f"{name} ({dh:+.0f})" if name != "LiB2N2" else "LiB2N2 (-662*)"
        kw = dict(arrowprops=dict(arrowstyle="->", color=col, lw=0.9)) if name == "LiB2C2" else {}
        ax1.annotate(lbl, (bz, y_plot), xytext=(dx, dy), textcoords="offset points",
                     fontsize=7.9, fontweight="bold", color=col, **kw)

    ax1.set_xlabel(r"Full-BZ Minimum Phonon $\omega_{\min}$ at 0 GPa (THz)", fontsize=10.8, fontweight="bold")
    ax1.set_ylabel(r"Exact 46 Ry Formation Enthalpy $\Delta H_{\mathrm{elem}}$ (meV/atom)", fontsize=10.5, fontweight="bold")
    ax1.set_xlim(-13.2, 2.5)
    ax1.set_ylim(-360, 465)
    ax1.grid(True, alpha=0.25)
    ax1.set_title("Phase-5 Exact 46 Ry Hull vs 0 GPa Phonon Stability (9 Honeycombs)", fontsize=10.8, fontweight="bold", pad=10)

    # Right: Smooth Mg_{1-x}Li_xB2 alloy progression vs LiB2C2 (all 4 exothermic + full-BZ stable!)
    p45 = {r["formula"]: r for r in json.loads(Path("results/phase4_stage5_layered_out/phase4_stage5_eliashberg.json").read_text())}
    mglib4 = json.loads(Path("results/phase5_stage3_layered_out/phase5_stage3_mglib4_eliashberg.json").read_text())
    all_win = {"MgB2": p45["MgB2"], "MgLiB4": mglib4, "LiB2": p45["LiB2"], "LiB2C2": p45["LiB2C2"]}

    names = ["MgB2", "MgLiB4", "LiB2", "LiB2C2"]
    x = np.arange(len(names))
    tc02_10, tc02_16, tc01_10, tc01_16 = [], [], [], []
    for nm in names:
        m = {round(row["sigma_ry"], 2): row for row in all_win[nm]["me_summary"]}
        tc02_10.append(m[0.02]["tc_me_010_k"])
        tc02_16.append(m[0.02]["tc_me_016_k"])
        tc01_10.append(m[0.01]["tc_me_010_k"])
        tc01_16.append(m[0.01]["tc_me_016_k"])

    wbar = 0.34
    ax2.bar(x - wbar / 2, tc02_10, width=wbar, color="#1b6ca8", edgecolor="#1c2833", lw=0.8,
            label=r"$T_c^{\mathrm{ME}}$ ($\sigma=0.02$ Ry, $\mu^*=0.10$; bar = $\mu^*=0.16$)")
    ax2.bar(x + wbar / 2, tc01_10, width=wbar, color="#e67e22", edgecolor="#1c2833", lw=0.8, alpha=0.88,
            label=r"$T_c^{\mathrm{ME}}$ ($\sigma=0.01$ Ry, $\mu^*=0.10$; bar = $\mu^*=0.16$)")
    # Show RPA mu*=0.16 floor markers inside each bar
    ax2.plot(x - wbar / 2, tc02_16, "_", color="white", ms=12, mew=2.4)
    ax2.plot(x + wbar / 2, tc01_16, "_", color="white", ms=12, mew=2.4)

    ax2.axhline(77.0, color="#2e86c1", ls="--", lw=1.4, label="Liquid N$_2$ (77 K)")
    ax2.axhline(39.0, color="#27ae60", ls=":", lw=1.5, label="MgB$_2$ Real Lab Value (39 K)")

    sub_tags = [
        "39 K lab\n−135 meV/at",
        "x = 0.50\n−64 meV/at",
        "x = 1.00\n−11 meV/at",
        "Li$_{0.5}$BC\n−49 meV/at",
    ]
    for i, (v2, v1, st) in enumerate(zip(tc02_10, tc01_10, sub_tags)):
        y_txt = 79.0 if i == 1 else max(v2, v1) + 2.5
        ax2.text(i, y_txt, f"{v2:.0f}–{v1:.0f} K\n({st})", ha="center", va="bottom",
                 fontsize=7.9, fontweight="bold", color="#1c2833")

    ax2.set_xticks(x)
    ax2.set_xticklabels(["MgB$_2$\n(control)", "MgLiB$_4$\n(novel alloy)", "LiB$_2$\n(novel)", "LiB$_2$C$_2$\n(1 atm #1)"], fontsize=9.3, fontweight="bold")
    ax2.set_ylabel(r"Exact Matsubara $T_c^{\mathrm{ME}}$ at 0 GPa (K)", fontsize=10.8, fontweight="bold")
    ax2.set_ylim(0, 120)
    ax2.grid(True, axis="y", alpha=0.25)
    ax2.legend(loc="upper left", fontsize=7.6, framealpha=0.93)
    ax2.set_title("All 4 Exothermic + Full-BZ-Stable 0 GPa Honeycombs (Zero Heavy Metals)", fontsize=10.5, fontweight="bold", pad=10)

    fig.tight_layout(pad=1.6)
    fig.savefig("results/phase5_ambient_honeycomb_stability_and_hulls.png", dpi=180)
    plt.close(fig)


def plot_li2bh6_5pt_dome() -> None:
    p46 = json.loads(Path("results/phase4_stage6_li2bh6_dome_out/phase4_stage6_eliashberg.json").read_text())["dome"]
    p54 = json.loads(Path("results/phase5_stage4_dense_clathrates_out/phase5_stage4_li2bh6_6p2gpa_eliashberg.json").read_text())

    # Assemble sorted 5-point dome: 1.19, 5.16, 6.23, 10.23, 16.26 GPa
    pts = sorted(p46 + [p54], key=lambda d: d["p_verified_gpa"])
    ps_all = [d["p_verified_gpa"] for d in pts]
    bz_all = [d["bz_crystal_asr_min_thz"] for d in pts]

    ps_tc, tc01_10, tc01_16, tc02_10, tc02_16 = [], [], [], [], []
    for d in pts:
        if not d.get("me_summary"):
            continue
        m = {round(x["sigma_ry"], 2): x for x in d["me_summary"]}
        ps_tc.append(d["p_verified_gpa"])
        tc01_10.append(m[0.01]["tc_me_010_k"])
        tc01_16.append(m[0.01]["tc_me_016_k"])
        tc02_10.append(m[0.02]["tc_me_010_k"])
        tc02_16.append(m[0.02]["tc_me_016_k"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.5), dpi=180)
    fig.patch.set_facecolor("white")

    # Left: 5-point dome highlighting P_c ~ 5.6 GPa industrial-press threshold!
    ax1.axvspan(0.0, 5.6, color="#f8d7da", alpha=0.35, label=r"Harmonic zone-edge softening ($P < P_c \approx 5.6$ GPa)")
    ax1.axvspan(5.6, 18.0, color="#d4edda", alpha=0.32, label=r"100% Full-BZ Stable ($\omega_{\min} > +0.27$ THz)")
    ax1.axhline(195.0, color="#6c3483", ls="--", lw=1.2, alpha=0.8)
    ax1.text(17.7, 197.5, "Dry Ice (195 K)", ha="right", va="bottom", fontsize=8.4, color="#6c3483", fontweight="bold")
    ax1.axhline(77.0, color="#2e86c1", ls="--", lw=1.2, alpha=0.8)
    ax1.text(17.7, 79.5, "Liquid N$_2$ (77 K)", ha="right", va="bottom", fontsize=8.4, color="#2e86c1", fontweight="bold")

    ax1.fill_between(ps_tc, tc01_16, tc01_10, color="#c0392b", alpha=0.20)
    ax1.plot(ps_tc, tc01_10, "o-", color="#c0392b", lw=2.2, ms=7.5, label=r"$T_c^{\mathrm{ME}}$ ($\sigma=0.01$ Ry, $\mu^*=0.10$–$0.16$)")
    ax1.fill_between(ps_tc, tc02_16, tc02_10, color="#1b6ca8", alpha=0.22)
    ax1.plot(ps_tc, tc02_10, "s-", color="#1b6ca8", lw=2.2, ms=7.5, label=r"$T_c^{\mathrm{ME}}$ ($\sigma=0.02$ Ry, $\mu^*=0.10$–$0.16$)")

    ax1.annotate("6.2 GPa: STABLE (+0.27 THz!)\n140–199 K ME", xy=(6.23, 199.0), xytext=(1.0, 221.0),
                 fontsize=8.1, fontweight="bold", color="#1e8449",
                 arrowprops=dict(arrowstyle="->", color="#1e8449", lw=1.2))
    ax1.annotate("10.2 GPa peak:\n143–207 K ME", xy=(10.23, 207.0), xytext=(11.6, 222.0),
                 fontsize=8.1, fontweight="bold", color="#922b21",
                 arrowprops=dict(arrowstyle="->", color="#922b21", lw=1.2))

    ax1.set_xlabel("Pressure $P$ (GPa) [Industrial Multi-Anvil Press $\\approx 6$–$10$ GPa]", fontsize=10.4, fontweight="bold")
    ax1.set_ylabel(r"Exact Matsubara $T_c^{\mathrm{ME}}$ (K)", fontsize=10.8, fontweight="bold")
    ax1.set_xlim(0.0, 18.0)
    ax1.set_ylim(0, 255)
    ax1.grid(True, alpha=0.25)

    ax1r = ax1.twinx()
    ax1r.plot(ps_all, bz_all, "^--", color="#2c3e50", lw=1.6, ms=6, label=r"Min BZ phonon $\omega_{\min}$ (THz)")
    ax1r.axhline(0.0, color="#2c3e50", ls=":", lw=1.0, alpha=0.7)
    ax1r.set_ylabel(r"Full-BZ Minimum Phonon $\omega_{\min}$ (THz)", fontsize=10.2, fontweight="bold", color="#2c3e50")
    ax1r.set_ylim(-3.8, 2.3)

    h1, lb1 = ax1.get_legend_handles_labels()
    h2, lb2 = ax1r.get_legend_handles_labels()
    ax1.legend(h1 + h2, lb1 + lb2, loc="lower right", fontsize=7.2, framealpha=0.93)
    ax1.set_title(r"5-Point Ultra-Light Li$_2$BH$_6$ Dome (3.4 u/atom; $P_c \approx 5.6$ GPa)", fontsize=10.8, fontweight="bold", pad=10)

    # Right: Dense 3x3x3 a2F(w) at 6.23 GPa vs 10.23 GPa + failed ultra-light hydride box
    w6, a6 = parse_qe_a2f_dos(Path("results/phase5_stage4_dense_clathrates_out/Li2BH6_7p5GPa/a2F.dos4"))
    w10, a10 = parse_qe_a2f_dos(Path("results/phase4_stage6_li2bh6_dome_out/Li2BH6_10GPa/a2F.dos4"))
    ax2.fill_between(w6, 0, a6, color="#27ae60", alpha=0.24, label=r"Li$_2$BH$_6$ @ 6.23 GPa ($\lambda=1.96, \omega_{\log}=733$ K, STABLE)")
    ax2.plot(w6, a6, color="#1e8449", lw=1.9)
    ax2.plot(w10, a10, color="#1b6ca8", lw=1.7, ls="--", label=r"Li$_2$BH$_6$ @ 10.23 GPa ($\lambda=1.83, \omega_{\log}=821$ K, STABLE)")

    fail_box = (
        "Phase-5 Ultra-Light Hydride Audit (Failed DFPT):\n"
        "• Li$_2$BeH$_6$ (0 GPa): −8.96 THz\n"
        "• KB$_2$H$_8$ (12 GPa): −8.84 THz\n"
        "• LiMgBeH$_6$ (0 GPa): −15.32 THz\n"
        "• Mg$_2$BH$_6$ (0 GPa): −17.05 THz\n"
        "• LiB$_2$H$_8$ (0–10 GPa): −20.0 THz\n"
        "• Be$_2$CH$_6$ (0 GPa): −38.66 THz"
    )
    ax2.text(1360, 1.24, fail_box, fontsize=7.8,
             bbox=dict(boxstyle="round,pad=0.45", facecolor="#fdedec", edgecolor="#c0392b", alpha=0.92))
    ax2.set_xlabel(r"Phonon Frequency $\omega$ (K)", fontsize=10.8, fontweight="bold")
    ax2.set_ylabel(r"Eliashberg Spectral Function $\alpha^2F(\omega)$ ($\sigma=0.02$ Ry)", fontsize=10.5, fontweight="bold")
    ax2.set_xlim(0, 2600)
    ax2.set_ylim(0, 2.22)
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="upper right", fontsize=8.0, framealpha=0.93)
    ax2.set_title(r"Dense $3\times3\times3$ $\alpha^2F(\omega)$: Why Li$_2$BH$_6$ Uniquely Survives at 6–10 GPa", fontsize=10.5, fontweight="bold", pad=10)

    fig.tight_layout(pad=1.6)
    fig.savefig("results/phase5_li2bh6_complete_5pt_dome.png", dpi=180)
    plt.close(fig)


def plot_grand_ultralight_map() -> None:
    fig, ax = plt.subplots(figsize=(10.5, 5.8), dpi=180)
    fig.patch.set_facecolor("white")

    # (label, mean_mass_u, tc_hi, tc_lo, p_gpa, color, marker, dx, dy)
    entries = [
        ("Li$_2$BH$_6$ (6.2 GPa, P5)",   3.43, 199.0, 139.6, 6.2,  "#16a085", "*", 10, -14),
        ("Li$_2$BH$_6$ (10.2 GPa, P4)",  3.43, 207.0, 142.8, 10.2, "#1b6ca8", "o", 10, 6),
        ("LiB$_2$ (0 GPa, P4)",          9.52, 81.1,  46.8,  0.0,  "#27ae60", "s", -102, 2),
        ("LiB$_2$C$_2$ (0 GPa, P4/P5)", 10.52, 83.2,  65.9,  0.0,  "#27ae60", "D", 9, 4),
        ("MgLiB$_4$ (0 GPa, P5)",       12.41, 70.2,  42.9,  0.0,  "#27ae60", "^", 9, -6),
        ("MgB$_2$ (0 GPa, 39 K lab)",   15.31, 41.6,  36.2,  0.0,  "#2e4053", "P", 9, 4),
        ("InB$_2$C$_8$ (0 GPa, P1)",    21.14, 91.6,  84.8,  0.0,  "#8e44ad", "D", -115, 6),
        ("PdH$_4$ (0→10 GPa, P3)",      22.09, 141.9, 135.6, 0.0,  "#2980b9", "^", -115, 6),
        ("Mg$_2$IrH$_6$ (0 GPa, P2)",   27.43, 170.2, 158.7, 0.0,  "#d35400", "P", -120, 6),
    ]

    ax.axvspan(1.5, 16.5, color="#e8f8f5", alpha=0.45, label="Ultra-Light Zero-Heavy-Metal Zone (Mean Mass < 16 u/atom)")
    ax.axhline(195.0, color="#6c3483", ls="--", lw=1.2, alpha=0.8)
    ax.text(29.2, 197.5, "Dry Ice (195 K)", ha="right", va="bottom", fontsize=8.8, color="#6c3483", fontweight="bold")
    ax.axhline(77.0, color="#2e86c1", ls="--", lw=1.2, alpha=0.8)
    ax.text(29.2, 79.5, "Liquid N$_2$ (77 K)", ha="right", va="bottom", fontsize=8.8, color="#2e86c1", fontweight="bold")
    ax.axhline(39.0, color="#27ae60", ls=":", lw=1.2, alpha=0.8)
    ax.text(29.2, 41.0, "MgB$_2$ Lab (39 K)", ha="right", va="bottom", fontsize=8.5, color="#27ae60", fontweight="bold")

    for lbl, mm, hi, lo, p, col, mk, dx, dy in entries:
        ax.vlines(mm, lo, hi, color=col, lw=2.4, alpha=0.72)
        ms = 13 if mk == "*" else 8.5
        ax.plot(mm, hi, marker=mk, color=col, ms=ms, mec="#1c2833", mew=0.7, zorder=5)
        ax.plot(mm, lo, marker=mk, color=col, ms=ms * 0.72, alpha=0.72, zorder=4)
        ax.annotate(lbl, (mm, hi), xytext=(dx, dy), textcoords="offset points",
                    fontsize=8.3, fontweight="bold", color=col)

    ax.set_xlabel("Mean Atomic Mass (u / atom)  [Lighter = Higher Phonon Scale & Zero Heavy Metals]", fontsize=10.8, fontweight="bold")
    ax.set_ylabel(r"Exact Matsubara $T_c^{\mathrm{ME}}$ (K)  [Range: $\sigma=0.02$–$0.01$ Ry]", fontsize=10.8, fontweight="bold")
    ax.set_xlim(1.5, 29.8)
    ax.set_ylim(20, 232)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper center", fontsize=8.8, framealpha=0.93)
    ax.set_title("Phases 1–5 Grand Frontier (~270 Crystals): Ultra-Light & Ambient-Pressure Champions", fontsize=11.5, fontweight="bold", pad=10)

    fig.tight_layout(pad=1.6)
    fig.savefig("results/phase5_grand_ambient_ultralight_map.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    plot_ambient_honeycombs_and_hulls()
    plot_li2bh6_5pt_dome()
    plot_grand_ultralight_map()
    print("Generated all 3 Phase-5 figures successfully.")
