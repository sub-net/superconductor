"""Generate 3 publication-grade Phase-4 discovery figures from exact QE 7.2 & MACE data."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RY_TO_K = 157887.66


import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sc_discover.eliashberg import parse_qe_a2f_dos


def load_a2f(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    w, a = parse_qe_a2f_dos(path)
    lam_cum = np.zeros_like(w)
    for i in range(1, len(w)):
        dw = w[i] - w[i - 1]
        wm = 0.5 * (w[i] + w[i - 1])
        am = 0.5 * (a[i] + a[i - 1])
        lam_cum[i] = lam_cum[i - 1] + 2.0 * am / wm * dw
    return w, a, lam_cum


def plot_li2bh6_dome() -> None:
    p6 = json.loads(Path("results/phase4_stage6_li2bh6_dome_out/phase4_stage6_eliashberg.json").read_text())
    dome = p6["dome"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=180)
    fig.patch.set_facecolor("white")

    # Left: Dense 3x3x3 a2F(w) and cumulative lambda(w) for Li2BH6 @ 10.23 GPa vs 5.16 GPa
    w10, a10, l10 = load_a2f(Path("results/phase4_stage6_li2bh6_dome_out/Li2BH6_10GPa/a2F.dos4"))
    w5, a5, l5 = load_a2f(Path("results/phase4_stage6_li2bh6_dome_out/Li2BH6_5GPa/a2F.dos4"))
    ax1.fill_between(w10, 0, a10, color="#1b6ca8", alpha=0.28, label=r"$\alpha^2F(\omega)$ @ 10.2 GPa ($\sigma=0.02$ Ry, STABLE)")
    ax1.plot(w10, a10, color="#1b6ca8", lw=1.9)
    ax1.plot(w5, a5, color="#e67e22", lw=1.4, ls="--", alpha=0.85, label=r"$\alpha^2F(\omega)$ @ 5.2 GPa (near $P_c$)")
    ax1.set_xlabel(r"Phonon Frequency $\omega$ (K)", fontsize=11, fontweight="bold")
    ax1.set_ylabel(r"Eliashberg Spectral Function $\alpha^2F(\omega)$", fontsize=11, fontweight="bold", color="#1b6ca8")
    ax1.set_xlim(0, 2600)
    ax1.set_ylim(0, max(a10.max(), a5.max()) * 1.18)
    ax1.grid(True, alpha=0.25)

    ax1r = ax1.twinx()
    ax1r.plot(w10, l10, color="#0d3b66", lw=2.2, label=r"Cumulative $\lambda(\omega)$ @ 10.2 GPa ($\lambda=1.83$)")
    ax1r.plot(w5, l5, color="#b85d00", lw=1.5, ls=":", label=r"Cumulative $\lambda(\omega)$ @ 5.2 GPa ($\lambda=2.19$)")
    ax1r.set_ylabel(r"Cumulative Coupling $\lambda(\omega)$", fontsize=11, fontweight="bold", color="#0d3b66")
    ax1r.set_ylim(0, max(l10.max(), l5.max()) * 1.18)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1r.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8.3, framealpha=0.92)
    ax1.set_title(r"Dense $3\times3\times3$ QE 7.2 $\alpha^2F(\omega)$ of Ultra-Light Li$_2$BH$_6$ (3.4 u/atom)", fontsize=11, fontweight="bold", pad=10)

    # Right: Pressure dome Tc_ME(P) + bz_min(P) stability boundary
    ps_all = [d["p_verified_gpa"] for d in dome]
    bz_all = [d["bz_crystal_asr_min_thz"] for d in dome]
    ps_tc, tc01_10, tc01_16, tc02_10, tc02_16 = [], [], [], [], []
    for d in dome:
        if not d["me_summary"]:
            continue
        m = {round(x["sigma_ry"], 2): x for x in d["me_summary"]}
        ps_tc.append(d["p_verified_gpa"])
        tc01_10.append(m[0.01]["tc_me_010_k"])
        tc01_16.append(m[0.01]["tc_me_016_k"])
        tc02_10.append(m[0.02]["tc_me_010_k"])
        tc02_16.append(m[0.02]["tc_me_016_k"])

    ax2.axvspan(0, 7.6, color="#f8d7da", alpha=0.35, label="Harmonic zone-edge softening ($P < P_c \\approx 7.6$ GPa)")
    ax2.axvspan(7.6, 18.0, color="#d4edda", alpha=0.32, label="100% Full-BZ Dynamically Stable ($\\omega_{min} > 0$)")
    ax2.axhline(195.0, color="#6c3483", ls="--", lw=1.2, alpha=0.8)
    ax2.text(17.7, 197.5, "Dry Ice (195 K)", ha="right", va="bottom", fontsize=8.5, color="#6c3483", fontweight="bold")
    ax2.axhline(77.0, color="#2e86c1", ls="--", lw=1.2, alpha=0.8)
    ax2.text(17.7, 79.5, "Liquid N$_2$ (77 K)", ha="right", va="bottom", fontsize=8.5, color="#2e86c1", fontweight="bold")

    ax2.fill_between(ps_tc, tc01_16, tc01_10, color="#c0392b", alpha=0.20)
    ax2.plot(ps_tc, tc01_10, "o-", color="#c0392b", lw=2.2, ms=7, label=r"$T_c^{\mathrm{ME}}$ ($\sigma=0.01$ Ry, $\mu^*=0.10$–$0.16$)")
    ax2.fill_between(ps_tc, tc02_16, tc02_10, color="#1b6ca8", alpha=0.22)
    ax2.plot(ps_tc, tc02_10, "s-", color="#1b6ca8", lw=2.2, ms=7, label=r"$T_c^{\mathrm{ME}}$ ($\sigma=0.02$ Ry, $\mu^*=0.10$–$0.16$)")

    ax2.annotate("207 K (0.01 Ry)\n143 K (0.02 Ry)\nFull-BZ +0.28 THz", xy=(10.23, 207.0), xytext=(11.3, 214.0),
                 fontsize=8.3, fontweight="bold", color="#922b21",
                 arrowprops=dict(arrowstyle="->", color="#922b21", lw=1.1))
    ax2.set_xlabel("Pressure $P$ (GPa)", fontsize=11, fontweight="bold")
    ax2.set_ylabel(r"Exact Matsubara $T_c^{\mathrm{ME}}$ (K)", fontsize=11, fontweight="bold")
    ax2.set_xlim(0.0, 18.0)
    ax2.set_ylim(0, 250)
    ax2.grid(True, alpha=0.25)

    ax2r = ax2.twinx()
    ax2r.plot(ps_all, bz_all, "^--", color="#2c3e50", lw=1.6, ms=6, label=r"Min BZ phonon $\omega_{\min}$ (THz)")
    ax2r.axhline(0.0, color="#2c3e50", ls=":", lw=1.0, alpha=0.7)
    ax2r.set_ylabel(r"Full-BZ Minimum Phonon $\omega_{\min}$ (THz)", fontsize=10.5, fontweight="bold", color="#2c3e50")
    ax2r.set_ylim(-3.8, 2.3)

    h1, lb1 = ax2.get_legend_handles_labels()
    h2, lb2 = ax2r.get_legend_handles_labels()
    ax2.legend(h1 + h2, lb1 + lb2, loc="lower left", bbox_to_anchor=(0.01, 0.01), fontsize=7.2, framealpha=0.94)
    ax2.set_title(r"Li$_2$BH$_6$ Stability Onset & $T_c^{\mathrm{ME}}(P)$ Dome ($\Delta H_{\mathrm{elem}}=+109$ meV/at)", fontsize=11, fontweight="bold", pad=10)

    fig.tight_layout(pad=1.6)
    fig.savefig("results/phase4_li2bh6_pressure_dome.png", dpi=180)
    plt.close(fig)


def plot_layered_mgb2() -> None:
    p5 = json.loads(Path("results/phase4_stage5_layered_out/phase4_stage5_eliashberg.json").read_text())
    p5_map = {r["formula"]: r for r in p5}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=180)
    fig.patch.set_facecolor("white")

    # Left: Real 0 GPa full-BZ a2F(w) at sigma=0.02 Ry for MgB2, LiB2, LiB2C2
    styles = [
        ("MgB2", "#2e4053", "MgB$_2$ (39 K lab control; ME = 41.6 K)"),
        ("LiB2", "#16a085", "LiB$_2$ (novel 1 atm; ME = 46.8–81.1 K)"),
        ("LiB2C2", "#c0392b", r"LiB$_2$C$_2$ (= Li$_{0.5}$BC; ME = 65.9–83.2 K)"),
    ]
    for name, col, lbl in styles:
        w, a, _ = load_a2f(Path(f"results/phase4_stage5_layered_out/{name}/a2F.dos4"))
        ax1.fill_between(w, 0, a, color=col, alpha=0.16)
        ax1.plot(w, a, color=col, lw=2.0, label=lbl)

    ax1.annotate("Stiff B–C $E_{2g}$ stretch\n($\\omega_2 = 1277$ K)", xy=(1630, 3.8), xytext=(1130, 4.15),
                 fontsize=8.5, fontweight="bold", color="#922b21",
                 arrowprops=dict(arrowstyle="->", color="#922b21", lw=1.2))
    ax1.set_xlabel(r"Phonon Frequency $\omega$ (K)", fontsize=11, fontweight="bold")
    ax1.set_ylabel(r"Eliashberg Spectral Function $\alpha^2F(\omega)$ ($\sigma=0.02$ Ry)", fontsize=11, fontweight="bold")
    ax1.set_xlim(0, 2100)
    ax1.set_ylim(0, 5.4)
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="upper left", fontsize=8.4, framealpha=0.94)
    ax1.set_title(r"Ambient-Pressure (0 GPa) Full-BZ QE 7.2 $\alpha^2F(\omega)$ of Layered Honeycombs", fontsize=11, fontweight="bold", pad=10)

    # Right: Bar comparison of exact ME Tc (0.02 Ry & 0.01 Ry) + stability verdicts for all 6 layered systems
    order = ["LiB2C2", "LiB2", "MgB2", "BeB2", "BeBC", "MgB2H"]
    x = np.arange(len(order))
    tc02 = []
    tc01 = []
    stable_flags = []
    bz_vals = []
    for nm in order:
        r = p5_map[nm]
        bz = r["bz_crystal_asr_min_thz"]
        bz_vals.append(bz)
        stable_flags.append(bz is not None and bz > 0)
        ms = {round(m["sigma_ry"], 2): m for m in r["me_summary"]}
        tc02.append(ms[0.02]["tc_me_010_k"] if 0.02 in ms else 0.0)
        tc01.append(ms[0.01]["tc_me_010_k"] if 0.01 in ms else 0.0)

    wbar = 0.36
    cols02 = ["#c0392b" if s else "#95a5a6" for s in stable_flags]
    cols01 = ["#e67e22" if s else "#bdc3c7" for s in stable_flags]
    bars1 = ax2.bar(x - wbar / 2, tc02, width=wbar, color=cols02, edgecolor="#2c3e50", lw=0.8, label=r"$T_c^{\mathrm{ME}}$ ($\sigma=0.02$ Ry, $\mu^*=0.10$)")
    bars2 = ax2.bar(x + wbar / 2, tc01, width=wbar, color=cols01, edgecolor="#2c3e50", lw=0.8, alpha=0.82, label=r"$T_c^{\mathrm{ME}}$ ($\sigma=0.01$ Ry, $\mu^*=0.10$)")

    ax2.axhline(77.0, color="#2e86c1", ls="--", lw=1.4, label="Liquid N$_2$ (77 K)")
    ax2.axhline(39.0, color="#27ae60", ls=":", lw=1.4, label="MgB$_2$ Real Lab Benchmark (39 K)")

    for i, (v2, v1, ok, bz) in enumerate(zip(tc02, tc01, stable_flags, bz_vals)):
        top = max(v2, v1)
        pad = 9.0 if i == 4 else 3.0
        tag = f"PASS\n{bz:+.2f} THz" if ok else f"UNSTABLE\n{bz:.1f} THz"
        tcol = "#1e8449" if ok else "#922b21"
        ax2.text(i, top + pad, tag, ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=tcol)

    ax2.set_xticks(x)
    ax2.set_xticklabels(["LiB$_2$C$_2$\n(Li$_{0.5}$BC)", "LiB$_2$\n(novel)", "MgB$_2$\n(control)", "BeB$_2$", "BeBC", "MgB$_2$H"], fontsize=9.2, fontweight="bold")
    ax2.set_ylabel(r"Exact Matsubara $T_c^{\mathrm{ME}}$ at 0 GPa (K)", fontsize=11, fontweight="bold")
    ax2.set_ylim(0, 118)
    ax2.grid(True, axis="y", alpha=0.25)
    ax2.legend(loc="upper right", fontsize=8.0, framealpha=0.92)
    ax2.set_title("Phase-4 Stage P4-5: 0 GPa Layered Honeycomb Verdict (3 Full-BZ Stable)", fontsize=11, fontweight="bold", pad=10)

    fig.tight_layout(pad=1.6)
    fig.savefig("results/phase4_layered_mgb2_analogs.png", dpi=180)
    plt.close(fig)


def plot_cuprates_and_grand_summary() -> None:
    p44 = json.loads(Path("results/phase4_stage4_out/phase4_stage4_mott_cuprate_jpar.json").read_text())["results"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=180)
    fig.patch.set_facecolor("white")

    # Left: True Mott-AFM cuprate J_par(a) power law
    ca = [r for r in p44 if r["formula"].startswith("CaCuO2")]
    sr = [r for r in p44 if r["formula"].startswith("SrCuO2")]
    a_ca, j_ca = np.array([r["a_sub_a"] for r in ca]), np.array([r["j_par_mev"] for r in ca])
    a_sr, j_sr = np.array([r["a_sub_a"] for r in sr]), np.array([r["j_par_mev"] for r in sr])
    # Fit J = C * a^(-alpha) across all 8 points
    all_a = np.concatenate([a_ca, a_sr])
    all_j = np.concatenate([j_ca, j_sr])
    slope, intercept = np.polyfit(np.log(all_a), np.log(all_j), 1)
    a_grid = np.linspace(3.66, 3.95, 100)
    j_fit = np.exp(intercept) * a_grid**slope

    ax1.plot(a_grid, j_fit, "--", color="#7f8c8d", lw=1.6, label=f"Universal fit: $J_\\parallel \\propto a^{{{slope:.2f}}}$")
    ax1.plot(a_ca, j_ca, "o-", color="#c0392b", lw=2.2, ms=8, label="CaCuO$_2$ (Mott-AFM, $U=8$ eV)")
    ax1.plot(a_sr, j_sr, "s-", color="#1b6ca8", lw=2.2, ms=8, label="SrCuO$_2$ (Mott-AFM, $U=8$ eV)")

    offsets_ca = {"bulk": (-26, 7), "LAO": (-24, 7), "SLAO": (-30, 8), "YAO": (-24, 8), "LuAO": (6, -4)}
    for r in ca:
        sub = r["formula"].split("_")[1]
        dx, dy = offsets_ca[sub]
        ax1.annotate(sub, (r["a_sub_a"], r["j_par_mev"]), xytext=(dx, dy), textcoords="offset points",
                     fontsize=8.2, fontweight="bold", color="#922b21")
    offsets_sr = {"bulk": (7, -4), "SLAO": (8, -11), "YAO": (8, -10)}
    for r in sr:
        sub = r["formula"].split("_")[1]
        dx, dy = offsets_sr[sub]
        ax1.annotate(sub, (r["a_sub_a"], r["j_par_mev"]), xytext=(dx, dy), textcoords="offset points",
                     fontsize=8.2, fontweight="bold", color="#154360")

    ax1.text(3.675, 355, "CaCuO$_2$/LuAO: +20.9%\nSrCuO$_2$/YAO: +25.4%\n(|m| = 0.51–0.54 $\\mu_B$)",
             fontsize=8.6, bbox=dict(boxstyle="round,pad=0.35", facecolor="#f4f6f7", edgecolor="#bdc3c7"))
    ax1.set_xlabel(r"In-Plane Lattice Parameter $a$ ($\mathrm{\AA}$)", fontsize=11, fontweight="bold")
    ax1.set_ylabel(r"In-Plane Mott Superexchange $J_\parallel$ (meV)", fontsize=11, fontweight="bold")
    ax1.set_xlim(3.66, 3.96)
    ax1.set_ylim(335, 475)
    ax1.invert_xaxis()
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="upper left", fontsize=8.5, framealpha=0.92)
    ax1.set_title(r"Phase-4 Stage P4-4: Universal Cuprate Superexchange $J_\parallel(a)$ Strain Law", fontsize=11, fontweight="bold", pad=10)

    # Right: Grand 4-Phase Superconductor Map (Exact Matsubara Tc_ME vs Pressure)
    pts = [
        # (name, P_gpa, Tc_ME_010_hi, Tc_ME_010_lo, color, marker, dx, dy)
        ("MgB$_2$ (39 K lab)", 0.0, 41.6, 36.2, "#2e4053", "D", 8, -4),
        ("LiB$_2$ (P4 novel)", 0.1, 46.8, 41.3, "#16a085", "o", 8, 6),
        ("LiB$_2$C$_2$ (P4 1 atm)", 0.0, 83.2, 65.9, "#c0392b", "s", 8, -12),
        ("InB$_2$C$_8$ (P1 bench)", 0.0, 91.6, 86.0, "#8e44ad", "D", 8, 6),
        ("PdH$_4$ (P3 0 GPa)", 0.0, 135.6, 127.0, "#2980b9", "^", 8, -6),
        ("Mg$_2$IrH$_6$ (P2 0 GPa)", 0.0, 170.2, 160.0, "#d35400", "P", 8, -4),
        ("PdH$_4$ (P3 10 GPa)", 10.0, 141.9, 134.0, "#2980b9", "^", -24, -18),
        ("Li$_2$BH$_6$ (P4 10.2 GPa)", 10.2, 207.0, 142.8, "#e74c3c", "*", -82, 8),
        ("Li$_2$BH$_6$ (P4 16.3 GPa)", 16.3, 180.1, 123.0, "#e74c3c", "o", -112, -2),
    ]
    ax2.axhline(295.0, color="#c0392b", ls=":", lw=1.3, alpha=0.8)
    ax2.text(17.7, 297.5, "Room Temp (295 K)", ha="right", va="bottom", fontsize=8.3, color="#c0392b", fontweight="bold")
    ax2.axhline(195.0, color="#6c3483", ls="--", lw=1.2, alpha=0.8)
    ax2.text(17.7, 197.5, "Dry Ice (195 K)", ha="right", va="bottom", fontsize=8.3, color="#6c3483", fontweight="bold")
    ax2.axhline(77.0, color="#2e86c1", ls="--", lw=1.2, alpha=0.8)
    ax2.text(17.7, 79.5, "Liquid N$_2$ (77 K)", ha="right", va="bottom", fontsize=8.3, color="#2e86c1", fontweight="bold")

    for name, p, hi, lo, col, mk, dx, dy in pts:
        ax2.vlines(p, lo, hi, color=col, lw=2.2, alpha=0.7)
        ms = 12 if mk == "*" else 7.5
        ax2.plot(p, hi, marker=mk, color=col, ms=ms, mec="#1c2833", mew=0.6)
        ax2.plot(p, lo, marker=mk, color=col, ms=ms * 0.72, alpha=0.7)
        ax2.annotate(name, (p, hi), xytext=(dx, dy), textcoords="offset points",
                     fontsize=7.9, fontweight="bold", color=col)

    ax2.set_xlabel("Pressure $P$ (GPa) [Standard Multi-Anvil Press $\\leq 20$ GPa]", fontsize=10.5, fontweight="bold")
    ax2.set_ylabel(r"Exact Matsubara $T_c^{\mathrm{ME}}$ (K)", fontsize=11, fontweight="bold")
    ax2.set_xlim(-1.0, 18.2)
    ax2.set_ylim(15, 315)
    ax2.grid(True, alpha=0.25)
    ax2.set_title("Grand 4-Phase Map (~245 Crystals; QE 7.2 + Exact ME)", fontsize=10.8, fontweight="bold", pad=10)

    fig.tight_layout(pad=1.6)
    fig.savefig("results/phase4_mott_cuprate_jpar_and_grand_summary.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    plot_li2bh6_dome()
    plot_layered_mgb2()
    plot_cuprates_and_grand_summary()
    print("Generated all 3 Phase-4 figures successfully.")
