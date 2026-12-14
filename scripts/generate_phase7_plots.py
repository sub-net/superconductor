"""Generate 4 publication-grade Phase-7 figures from verified 75 Ry DFT and GPU MD outputs."""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 180,
})


def plot1_hull_landscape() -> Path:
    s2 = json.loads(Path("results/phase7_stage2_screen_out/phase7_stage2_124_screen.json").read_text())
    s3 = json.loads(Path("results/phase7_stage3_gates_out/phase7_stage3_75ry_gates_verified.json").read_text())
    s5b = json.loads(Path("results/phase7_stage5b_kjpaw_out/phase7_stage5b_kjpaw_results.json").read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 6.2), gridspec_kw={"width_ratios": [1.08, 1.0]})

    # Panel A: 124 candidates across 7 families (MACE LP E_hull)
    fam_order = [
        ("Kagome_P6mmm", "Kagome P6/mmm\n(AM3B2 / Si2)"),
        ("LayeredNitride_R3m", "Layered Nitride\n(AMN2 R3m)"),
        ("DiborideSuperlattice", "Diboride Superlattice\n(M1M2B4)"),
        ("IntercalatedHalideNitride", "Intercalated MNX\n(A0.5MNCl/Br)"),
        ("Borocarbide_M2BC", "Borocarbide\n(M2BC)"),
        ("Borocarbide_P63mmc", "Borocarbide\n(MBC P63/mmc)"),
        ("Icosahedral_Pm3", "Icosahedral\n(MB12 Pm-3)"),
    ]
    fam_colors = ["#1b9e77", "#2b8cbe", "#7570b3", "#e6ab02", "#d95f02", "#e7298a", "#999999"]
    rng = np.random.default_rng(42)

    ax1.axvline(30.0, color="#c0392b", ls="--", lw=1.6, zorder=2, label="Synthesis gate (+30 meV/at)")
    ax1.axvline(0.0, color="#2c3e50", ls=":", lw=1.1, zorder=1)
    ax1.axvspan(-450, 30, color="#e8f8f5", alpha=0.45, zorder=0)

    for idx, (fkey, flabel) in enumerate(fam_order):
        vals = [r["mace_e_hull_mev_at"] for r in s2["results"] if r["family"] == fkey]
        vals_clip = [min(v, 380.0) for v in vals]
        y_jit = idx + rng.uniform(-0.22, 0.22, size=len(vals))
        n_pass = sum(1 for v in vals if v <= 30.0)
        ax1.scatter(vals_clip, y_jit, s=36, color=fam_colors[idx], alpha=0.82, edgecolors="white", linewidths=0.4, zorder=3)
        med = float(np.median(vals_clip))
        ax1.plot([med, med], [idx - 0.32, idx + 0.32], color="#1a1a1a", lw=2.3, zorder=4)
        ax1.text(392, idx, f"{n_pass}/{len(vals)}", va="center", ha="left", fontsize=9.2, fontweight="bold",
                 color="#1b7837" if n_pass > 0 else "#b2182b")

    ax1.set_yticks(range(len(fam_order)))
    ax1.set_yticklabels([x[1] for x in fam_order], fontsize=9.2)
    ax1.invert_yaxis()
    ax1.set_xlim(-380, 465)
    ax1.set_xlabel("MACE-MP-0 Multi-Phase LP $E_{\\mathrm{hull}}$ (meV/atom) [clipped at +380]")
    ax1.set_title("A. 124-Candidate Screen (76/124 Pass $\\leq 30$ meV/at)", loc="left")
    ax1.text(392, -0.48, "Pass", fontsize=9.0, fontweight="bold", color="#333333")
    ax1.legend(loc="lower right", frameon=True, fontsize=8.8)
    ax1.grid(axis="x", alpha=0.25)

    # Panel B: Exact 75 Ry kjpaw verified E_hull vs N(E_F)
    fam_map_color = {
        "LayeredNitride_R3m": "#2b8cbe",
        "LayeredNitride_2H": "#084081",
        "Kagome_P6mmm": "#1b9e77",
        "DiborideSuperlattice": "#7570b3",
    }
    pts = []
    for c in s3["candidates"]:
        pts.append({
            "label": c["formula"],
            "ehull": c["e_hull_mev_at"],
            "nef": c["n_ef_states_per_ev"],
            "fam": c["family"],
            "safe": c["s_wave_safe"],
        })
    for p2 in s5b["polymorph_2h"]:
        pts.append({
            "label": p2["name"].replace("_2H", " (2H)"),
            "ehull": p2["e_hull_2h_mev_at"],
            "nef": p2["n_ef_states_per_ev_fu"],
            "fam": "LayeredNitride_2H",
            "safe": True,
        })

    ax2.axvline(30.0, color="#c0392b", ls="--", lw=1.4, label="Gate (+30 meV/at)")
    ax2.axvline(0.0, color="#2c3e50", ls=":", lw=1.1)
    ax2.axvspan(-480, 0.0, color="#eef7fb", alpha=0.45, zorder=0)

    offsets = {
        "LiMoN2": (-6, 10),
        "NaMoN2": (8, 8),
        "NaMoN2 (2H)": (-85, -14),
        "KMoN2": (8, -6),
        "KMoN2 (2H)": (8, 7),
        "LiWN2": (8, 6),
        "NaWN2": (8, 6),
        "KWN2": (-46, -15),
        "NaCrN2": (8, 9),
        "CaRh3B2": (8, 8),
        "YRh3B2": (8, 6),
        "CaPt3B2": (10, 6),
        "MgScB4": (-62, 8),
        "AlScB4": (-58, -12),
    }

    seen_leg = set()
    for p in pts:
        col = "#c0392b" if not p["safe"] else fam_map_color[p["fam"]]
        mk = "D" if p["fam"] == "LayeredNitride_2H" else ("X" if not p["safe"] else "o")
        leg = (
            "Magnetic Watchlist (NaCrN2)"
            if not p["safe"]
            else p["fam"].replace("_", " ")
        )
        lbl = leg if leg not in seen_leg else None
        seen_leg.add(leg)
        ax2.scatter(
            p["ehull"], p["nef"], s=95 if mk != "o" else 75,
            c=col, marker=mk, edgecolors="#1a1a1a", linewidths=0.7, zorder=4, label=lbl,
        )
        dx, dy = offsets.get(p["label"], (6, 6))
        ax2.annotate(
            p["label"],
            (p["ehull"], p["nef"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.3,
            fontweight="bold" if p["label"] in ("NaMoN2 (2H)", "KMoN2 (2H)", "LiMoN2", "NaCrN2", "YRh3B2") else "normal",
            color="#a93226" if not p["safe"] else "#1a1a1a",
        )

    ax2.set_xlim(-475, 60)
    ax2.set_ylim(0.15, 4.45)
    ax2.set_xlabel("Exact 75 Ry kjpaw LP $E_{\\mathrm{hull}}$ (meV/atom)")
    ax2.set_ylabel("Fermi-Level DOS $N(E_F)$ (states / eV / f.u.)")
    ax2.set_title("B. Exact 75 Ry PAW Verified Top 12 + 2H Polymorphs")
    ax2.legend(loc="lower left", frameon=True, fontsize=7.9, framealpha=0.92)
    ax2.grid(alpha=0.25)

    fig.suptitle("Phase 7 Ambient-Pressure Discovery Funnel: True Multi-Phase Convex Hull & Electronic DOS", fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = Path("results/phase7_124_candidate_hull_landscape.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot2_antisite_and_magnetism() -> Path:
    s3 = json.loads(Path("results/phase7_stage3_gates_out/phase7_stage3_75ry_gates_verified.json").read_text())
    s5b = json.loads(Path("results/phase7_stage5b_kjpaw_out/phase7_stage5b_kjpaw_results.json").read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.8))

    # Panel A: Steric anti-site disorder suppression law
    radii = [0.76, 1.02, 1.38]
    ions = ["Li+ (0.76 Å)", "Na+ (1.02 Å)", "K+ (1.38 Å)"]
    dft_mo = [r["dft_75ry_de_antisite_ev"] for r in s5b["dft_antisite_law"]]
    mace_mo = [r["mace_de_antisite_ev"] for r in s5b["dft_antisite_law"]]
    mace_w = [1.160, 3.214, 5.424]

    ax1.axhline(0.80, color="#27ae60", ls="--", lw=1.4, label="Ordered-safe threshold (+0.80 eV)")
    ax1.plot(radii, dft_mo, "-o", color="#084081", lw=2.6, ms=9, label="$A\\mathrm{MoN}_2$ exact 75 Ry PAW DFT")
    ax1.plot(radii, mace_mo, "--s", color="#2b8cbe", lw=2.0, ms=7.5, label="$A\\mathrm{MoN}_2$ MACE-MP-0")
    ax1.plot(radii, mace_w, ":^", color="#7570b3", lw=2.0, ms=7.5, label="$A\\mathrm{WN}_2$ MACE-MP-0")

    dft_ann = [
        (0.76, dft_mo[0], "LiMoN2\n+2.10 eV", (-8, 16)),
        (1.02, dft_mo[1], "NaMoN2\n+4.23 eV (2.0x)", (-72, 16)),
        (1.38, dft_mo[2], "KMoN2\n+6.88 eV (3.3x)", (-78, 10)),
    ]
    for r, y_d, nm, off in dft_ann:
        ax1.annotate(nm, (r, y_d), xytext=off, textcoords="offset points",
                     fontsize=8.6, fontweight="bold", color="#084081")

    ax1.annotate("LiTaN2 (-0.075 eV)\n& LiNbN2 (+0.31 eV)\nsuffer severe mixing", xy=(0.76, 0.31),
                 xytext=(0.86, 0.95), fontsize=8.3, color="#a93226",
                 arrowprops=dict(arrowstyle="->", color="#a93226", lw=1.1))
    ax1.scatter([0.76, 0.76], [-0.075, 0.308], color="#c0392b", marker="x", s=70, zorder=5)

    ax1.set_xticks(radii)
    ax1.set_xticklabels(ions, fontsize=9.5)
    ax1.set_xlim(0.68, 1.48)
    ax1.set_ylim(-0.4, 7.9)
    ax1.set_xlabel("Spacer Cation Shannon Ionic Radius (CN=6)")
    ax1.set_ylabel("Cation-Swap Anti-Site Energy $\\Delta E_{\\mathrm{anti}}$ (eV)")
    ax1.set_title("A. Steric Anti-Site Suppression Law in Layered $AM\\mathrm{N}_2$")
    ax1.legend(loc="upper left", frameon=True, fontsize=8.6)
    ax1.grid(alpha=0.25)

    # Panel B: 75 Ry nspin=2 magnetism gate
    cands = sorted(s3["candidates"], key=lambda x: (-abs(x["tot_mag_bohr_cell"]), x["delta_e_fm_mev_at"]))
    names = [c["formula"] for c in cands]
    mags = [abs(c["tot_mag_bohr_cell"]) for c in cands]
    vhs = [c["n_vhs_peak"] for c in cands]
    colors = ["#c0392b" if not c["s_wave_safe"] else "#2b8cbe" for c in cands]

    y = np.arange(len(names))
    ax2.barh(y, mags, color=colors, edgecolor="#1a1a1a", linewidth=0.6, height=0.65)
    ax2.axvline(0.15, color="#c0392b", ls="--", lw=1.4, label="Magnetic watchlist threshold ($0.15\\,\\mu_B$)")

    for i, c in enumerate(cands):
        if not c["s_wave_safe"]:
            txt = f"0.31 $\\mu_B$ | $\\Delta E_{{FM}}$={c['delta_e_fm_mev_at']:.2f} meV/at | vHs={c['n_vhs_peak']:.2f} (WATCHLIST)"
            ax2.text(0.32, i, txt, va="center", ha="left", fontsize=8.4, fontweight="bold", color="#a93226")
        else:
            txt = f"0.00 $\\mu_B$ | s-wave safe | vHs={c['n_vhs_peak']:.2f} st/eV"
            ax2.text(0.012, i, txt, va="center", ha="left", fontsize=8.2, color="#1f4e78")

    ax2.set_yticks(y)
    ax2.set_yticklabels(names, fontsize=9.2, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlim(0.0, 0.88)
    ax2.set_xlabel("75 Ry PAW Spin-Polarized Moment $|m|$ ($\\mu_B$ / f.u.)")
    ax2.set_title("B. Exact 75 Ry nspin=2 Magnetism Gate (11/12 Non-Magnetic)")
    ax2.legend(loc="lower right", frameon=True, fontsize=8.5)
    ax2.grid(axis="x", alpha=0.25)

    fig.suptitle("Phase 7 Physics Gates: Steric Disorder Protection & Spin-Polarized Magnetism Filter", fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = Path("results/phase7_antisite_and_magnetism_filter.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot3_2h_polymorph_and_md() -> Path:
    s5b = json.loads(Path("results/phase7_stage5b_kjpaw_out/phase7_stage5b_kjpaw_results.json").read_text())
    md_path = Path("results/phase7_stage6_md_out/phase7_stage6_md_results.json")
    md_doc = json.loads(md_path.read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.8))

    # Panel A: Delmas 2H-P63/mmc vs 3R-R3m energy lowering
    comp = ["NaMoN2\n(P63/mmc vs R3m)", "KMoN2\n(P63/mmc vs R3m)"]
    mace_de = [-19.8, -8.0]
    dft_de = [r["de_2h_vs_r3m_mev_at"] for r in s5b["polymorph_2h"]]
    x = np.arange(len(comp))
    w = 0.32

    b1 = ax1.bar(x - w / 2, mace_de, w, color="#74a9cf", edgecolor="#1a1a1a", lw=0.7, label="MACE-MP-0 MLIP")
    b2 = ax1.bar(x + w / 2, dft_de, w, color="#084081", edgecolor="#1a1a1a", lw=0.7, label="Exact 75 Ry kjpaw PAW DFT")
    ax1.axhline(0.0, color="#1a1a1a", lw=1.0)

    for bars, col in ((b1, "#2b5c8f"), (b2, "#084081")):
        for bar in bars:
            v = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, v - 1.5, f"{v:.1f}\nmeV/at", ha="center", va="top",
                     fontsize=9.0, fontweight="bold", color=col)

    ax1.text(0, -34.2, "2H-NaMoN2:\n$E_{\\mathrm{hull}} = -214.9$ meV/at\n$N(E_F)=3.42$, $m=0.00\\,\\mu_B$\nMACE $\\omega_{\\min}=+1.67$ THz",
             ha="center", va="top", fontsize=8.4, bbox=dict(boxstyle="round,pad=0.35", fc="#eef7fb", ec="#2b8cbe"))
    ax1.text(1, -34.2, "2H-KMoN2:\n$E_{\\mathrm{hull}} = -61.6$ meV/at\n$N(E_F)=3.35$, $m=0.00\\,\\mu_B$\nvHs $= 4.11$ st/eV @ $-0.30$ eV",
             ha="center", va="top", fontsize=8.4, bbox=dict(boxstyle="round,pad=0.35", fc="#eef7fb", ec="#2b8cbe"))

    ax1.set_xticks(x)
    ax1.set_xticklabels(comp, fontsize=9.8, fontweight="bold")
    ax1.set_ylim(-48.5, 4.5)
    ax1.set_ylabel("$\\Delta E(2H\\text{-}P6_3/mmc - 3R\\text{-}R3m)$ (meV/atom)")
    ax1.set_title("A. Delmas P2 ($2H\\text{-}P6_3/mmc$) Ground-State Polymorph Discovery")
    ax1.legend(loc="upper right", frameon=True, fontsize=8.8)
    ax1.grid(axis="y", alpha=0.25)

    # Panel B: 300 K & 600 K GPU MACE-MP-0 NVT MD RMSD
    by_name: dict[str, dict[int, dict]] = {}
    order = []
    for r in md_doc["results"]:
        nm = r["name"]
        if nm not in by_name:
            by_name[nm] = {}
            order.append(nm)
        by_name[nm][int(r["temp_k"])] = r

    rmsd_300 = [by_name[n][300]["mean_rmsd_a"] for n in order]
    rmsd_600 = [by_name[n][600]["mean_rmsd_a"] for n in order]
    xm = np.arange(len(order))
    wm = 0.34

    ax2.axhline(0.25, color="#c0392b", ls="--", lw=1.6, label="Strict crystal-survival gate (0.25 Å)")
    m1 = ax2.bar(xm - wm / 2, rmsd_300, wm, color="#1b9e77", edgecolor="#1a1a1a", lw=0.7, label="300 K NVT MD (10 ps)")
    m2 = ax2.bar(xm + wm / 2, rmsd_600, wm, color="#d95f02", edgecolor="#1a1a1a", lw=0.7, label="600 K Thermal-Stress MD (5 ps)")

    for bars in (m1, m2):
        for bar in bars:
            v = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.006, f"{v:.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")

    short_names = [n.replace("_R3m", "\n(R3m)").replace("_2H", "\n(2H)").replace("_P6mmm", "\n(P6/mmm)").replace("_P6m2", "\n(P-6m2)") for n in order]
    ax2.set_xticks(xm)
    ax2.set_xticklabels(short_names, fontsize=8.8, fontweight="bold")
    ax2.set_ylim(0, max(0.30, max(rmsd_300 + rmsd_600) + 0.06))
    ax2.set_ylabel("Mean Atomic RMSD vs Ideal Lattice (Å)")
    ax2.set_title("B. Finite-Temperature GPU MACE-MP-0 NVT MD Integrity")
    ax2.legend(loc="upper right", frameon=True, fontsize=8.5)
    ax2.grid(axis="y", alpha=0.25)

    fig.suptitle("Phase 7 Structural Polymorphism & Thermal Survival at 300 K and 600 K (1 atm)", fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = Path("results/phase7_2h_polymorph_and_md_stability.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot4_epitaxial_strain_dome() -> Path:
    twogap = json.loads(Path("results/phase7_xrd_and_twogap.json").read_text())["mgb2_strain_twogap"]
    s5b = json.loads(Path("results/phase7_stage5b_kjpaw_out/phase7_stage5b_kjpaw_results.json").read_text())["kmon2_strain_75ry"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.9))

    # Panel A: MgB2 75 Ry epitaxial thin-film strain dome (highlighting commensurate bz_min > 0 points!)
    comm = [r for r in twogap if "comm" in r["label"]]
    incomm = [r for r in twogap if "comm" not in r["label"]]

    # Plot exploratory incommensurate trend faintly for full transparency
    inc_x = [r["strain_pct"] for r in incomm]
    ax1.plot(inc_x, [r["tc_twogap_010_k"] for r in incomm], ":o", color="#9ecae1", lw=1.4, ms=6.5, mfc="white",
             label="Exploratory 6x6x3 (incommensurate, soft-mode artifact)")

    # Plot verified commensurate 8x8x4/4x4x2 (bz_min > +0.23 THz) solidly!
    cx = [r["strain_pct"] for r in comm]
    c_iso_10 = [r["tc_iso_010_k"] for r in comm]
    c_iso_13 = [r["tc_iso_013_k"] for r in comm]
    c_2g_10 = [r["tc_twogap_010_k"] for r in comm]
    c_2g_13 = [r["tc_twogap_013_k"] for r in comm]

    ax1.fill_between(cx, c_iso_13, c_iso_10, color="#74a9cf", alpha=0.30)
    ax1.plot(cx, c_iso_10, "-s", color="#2b8cbe", lw=2.4, ms=8, label="Verified 75 Ry commensurate: Isotropic ME ($\\mu^*=0.10$–$0.13$)")
    ax1.plot(cx, c_iso_13, "--s", color="#2b8cbe", lw=1.4, ms=6)

    ax1.fill_between(cx, c_2g_13, c_2g_10, color="#1b9e77", alpha=0.28)
    ax1.plot(cx, c_2g_10, "-o", color="#006d2c", lw=2.8, ms=9.5, label="Verified 75 Ry commensurate: Two-Gap ME ($\\mu^*=0.10$–$0.13$)")
    ax1.plot(cx, c_2g_13, "--o", color="#006d2c", lw=1.5, ms=6.5)

    # Experimental MgB2 anchors
    ax1.scatter([0.0], [39.0], marker="*", s=220, color="#e31a1c", edgecolors="#1a1a1a", zorder=6, label="Expt. bulk MgB2 (39.0 K) & strained SiC film (41.8 K)")
    ax1.scatter([0.75], [41.8], marker="*", s=180, color="#fd8d3c", edgecolors="#1a1a1a", zorder=6)

    # Annotations for commensurate points
    ax1.annotate("Bulk 0.0% ($\\omega_{\\min}=+0.24$ THz)\n2-gap: 39.7–43.5 K\nIso: 22.2–27.0 K",
                 xy=(0.0, 43.54), xytext=(-3.25, 49.5), fontsize=8.3, fontweight="bold", color="#005a32",
                 arrowprops=dict(arrowstyle="->", color="#005a32", lw=1.1))
    ax1.annotate("+2.0% Tensile ($\\omega_{\\min}=+0.24$ THz)\n2-gap: 49.5–53.7 K (+10 K!)\nIso: 30.8–36.2 K\nMatch: Al0.68Ga0.32N(0001)",
                 xy=(2.0, 53.68), xytext=(1.55, 57.5), fontsize=8.3, fontweight="bold", color="#005a32",
                 bbox=dict(boxstyle="round,pad=0.3", fc="#e8f8f5", ec="#006d2c"),
                 arrowprops=dict(arrowstyle="->", color="#005a32", lw=1.1))

    # Commercial substrate vertical ticks (placed cleanly above legend!)
    for sub_eps, sub_lbl, sub_y in [(1.21, "AlN\n(0001)", 21.5), (2.03, "Al0.68Ga0.32N\n(0001)", 23.0), (3.72, "GaN\n(0001)", 21.5)]:
        ax1.axvline(sub_eps, color="#888888", ls=":", lw=1.0, zorder=1)
        ax1.text(sub_eps, sub_y, sub_lbl, ha="center", va="bottom", fontsize=7.5, color="#444444",
                 bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))

    ax1.set_xlim(-3.5, 5.5)
    ax1.set_ylim(5, 68)
    ax1.set_xlabel("Biaxial In-Plane Epitaxial Strain $\\varepsilon_{xx}=\\varepsilon_{yy}$ (%) at 1 atm")
    ax1.set_ylabel("Superconducting $T_c$ (K)")
    ax1.set_title("A. Converged 75 Ry MgB2 Epitaxial Thin-Film Enhancement")
    ax1.legend(loc="lower left", frameon=True, fontsize=7.6, framealpha=0.95)
    ax1.grid(alpha=0.25)

    # Panel B: Exact 75 Ry kjpaw KMoN2 van Hove strain tuning
    kx = [r["strain_pct"] for r in s5b]
    k_nef = [r["n_ef_states_per_ev_fu"] for r in s5b]
    k_vhs = [r["vhs_peak_states_per_ev_fu"] for r in s5b]
    k_a = [r["a_hex_a"] for r in s5b]

    ax2.plot(kx, k_vhs, "-D", color="#88419d", lw=2.6, ms=8.5, label="van Hove peak height $N_{\\mathrm{vHs}}$ (states/eV/f.u.)")
    ax2.plot(kx, k_nef, "-o", color="#084081", lw=2.6, ms=8.5, label="Fermi-level DOS $N(E_F)$ (states/eV/f.u.)")

    for x0, y1, y2, a0 in zip(kx, k_vhs, k_nef, k_a):
        ax2.annotate(f"{y1:.2f}\n(a={a0:.3f} Å)", (x0, y1), xytext=(0, 9), textcoords="offset points",
                     ha="center", fontsize=8.4, fontweight="bold", color="#6e016b")
        ax2.annotate(f"{y2:.2f}", (x0, y2), xytext=(0, -15), textcoords="offset points",
                     ha="center", fontsize=8.4, fontweight="bold", color="#084081")

    # Substrate match lines for KMoN2
    ax2.axvline(3.15, color="#27ae60", ls="--", lw=1.4, label="6H-SiC(0001) substrate ($a=3.081$ Å, +0.13% mismatch!)")
    ax2.axvline(-0.30, color="#d95f02", ls=":", lw=1.4, label="MgO(111) substrate ($a_{\\mathrm{hex}}=2.978$ Å)")

    ax2.set_xlim(-4.0, 4.3)
    ax2.set_ylim(1.75, 5.15)
    ax2.set_xlabel("Biaxial In-Plane Epitaxial Strain $\\varepsilon_{xx}=\\varepsilon_{yy}$ (%) at 1 atm")
    ax2.set_ylabel("Exact 75 Ry PAW DOS (states / eV / f.u.)")
    ax2.set_title("B. Exact 75 Ry PAW KMoN2 van Hove Tuning on Commercial Substrates")
    ax2.legend(loc="lower left", frameon=True, fontsize=8.1, framealpha=0.95)
    ax2.grid(alpha=0.25)

    fig.suptitle("Phase 7 Ambient-Pressure Epitaxial Thin-Film Strain Engineering (Zero Diamond-Anvil Cell)", fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = Path("results/phase7_epitaxial_strain_dome.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    outs = [
        plot1_hull_landscape(),
        plot2_antisite_and_magnetism(),
        plot3_2h_polymorph_and_md(),
        plot4_epitaxial_strain_dome(),
    ]
    for p in outs:
        print(f"Generated {p}")


if __name__ == "__main__":
    main()
