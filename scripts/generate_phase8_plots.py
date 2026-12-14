"""Generate 3 publication-grade Phase-8 unconventional superconductor figures."""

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


def _load_pbeu() -> list[dict]:
    out = []
    for fn in ("phase8_stage2a_benchmarks.json", "phase8_stage2b_pbeu_results.json", "phase8_stage2c_pbeu_results.json"):
        out.extend(json.loads((Path("results/phase8_stage2_pbeu_out") / fn).read_text())["results"])
    return out


def plot1_jperp_and_hull() -> Path:
    pbeu = _load_pbeu()
    hulls = json.loads(Path("results/phase8_stage3_hull_out/phase8_stage3_verified_hulls.json").read_text())["hulls"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.9), gridspec_kw={"width_ratios": [1.08, 1.0]})

    # Panel A: J_perp vs inner d(M-O_in) for all bilayer RP crystals
    bilayers = [r for r in pbeu if r["name"] != "NaCrN2_2H"]
    ax1.axhline(98.37, color="#c0392b", ls="--", lw=1.6, zorder=1, label="La3Ni2O7 @ 20 GPa (80 K exp benchmark: 98.4 meV)")

    colors = {
        "Benchmark_RP": "#636363",
        "Benchmark_Wu2024": "#d95f02",
        "FamilyA_NiO5Cl2": "#08519c",
        "FamilyA_NiO5F2": "#1b9e77",
        "FamilyA_CoO5F2": "#7570b3",
    }
    markers = {
        "Benchmark_RP": "s",
        "Benchmark_Wu2024": "^",
        "FamilyA_NiO5Cl2": "o",
        "FamilyA_NiO5F2": "D",
        "FamilyA_CoO5F2": "P",
    }
    offsets = {
        "La3Ni2O7_0GPa_bench": (10, -4),
        "La3Ni2O7_20GPa_bench": (-70, 12),
        "La2BaNi2O6F_bench": (-28, 12),
        "LaSr2Ni2O5Cl2": (10, -6),
        "LaBa2Ni2O5F2": (10, -6),
        "LaBa2Ni2O5Cl2": (-65, -26),
        "LaBa2Co2O5F2": (10, -6),
    }
    nice = {
        "La3Ni2O7_0GPa_bench": "La3Ni2O7 (0 GPa)\n+52.3 meV",
        "La3Ni2O7_20GPa_bench": "La3Ni2O7 (20 GPa, 80 K!)\n+98.4 meV",
        "La2BaNi2O6F_bench": "La2BaNi2O6F (Wu 2024)\n+111.7 meV",
        "LaSr2Ni2O5Cl2": "LaSr2Ni2O5Cl2 (NEW, 0 GPa)\n+192.3 meV (1.96x!)",
        "LaBa2Ni2O5F2": "LaBa2Ni2O5F2 (NEW, 0 GPa)\n+250.3 meV (2.54x!)",
        "LaBa2Ni2O5Cl2": "LaBa2Ni2O5Cl2 (NEW, 0 GPa)\n+235.2 meV (2.39x!)",
        "LaBa2Co2O5F2": "LaBa2Co2O5F2 (NEW, Co)\n+68.2 meV",
    }

    seen = set()
    for r in bilayers:
        fam = r["family"]
        leg_lbl = {
            "Benchmark_RP": "La3Ni2O7 benchmarks",
            "Benchmark_Wu2024": "Wu 2024 benchmark (polar I4mm)",
            "FamilyA_NiO5Cl2": "NEW symmetric NiO5Cl2 (0 GPa)",
            "FamilyA_NiO5F2": "NEW symmetric NiO5F2 (0 GPa)",
            "FamilyA_CoO5F2": "NEW symmetric CoO5F2 (0 GPa)",
        }[fam]
        lbl = leg_lbl if leg_lbl not in seen else None
        seen.add(leg_lbl)
        x = r["d_m_xin_a"]
        y = r["j_perp_mev_per_dimer"]
        ax1.scatter(x, y, s=115, c=colors[fam], marker=markers[fam], edgecolors="#1a1a1a", lw=0.8, zorder=4, label=lbl)
        dx, dy = offsets[r["name"]]
        is_new = fam.startswith("FamilyA")
        ax1.annotate(
            nice[r["name"]], (x, y), xytext=(dx, dy), textcoords="offset points",
            fontsize=8.3, fontweight="bold" if is_new else "normal",
            color=colors[fam] if is_new else "#333333",
        )

    ax1.set_xlim(1.885, 2.095)
    ax1.set_ylim(25, 286)
    ax1.invert_xaxis()  # Shorter inner M-O bond -> stronger trans-influence compression to the right!
    ax1.set_xlabel("Inner Bridging Apical Bond Length $d(M\\text{–}O_{\\mathrm{in}})$ (Å) [shorter $\\rightarrow$]")
    ax1.set_ylabel("55 Ry PBE+U Interlayer Superexchange $J_\\perp$ (meV / dimer)")
    ax1.set_title("A. Trans-Influence Boost of $J_\\perp$ at 0 GPa vs 20 GPa La3Ni2O7")
    ax1.legend(loc="upper left", frameon=True, fontsize=7.6, framealpha=0.95)
    ax1.grid(alpha=0.25)

    # Panel B: Exact 55 Ry PBE+U Multi-Phase LP Convex Hull E_hull
    h_order = sorted(hulls, key=lambda x: x["e_hull_55ry_pbeu_mev_at"])
    h_names = [
        h["name"].replace("_0GPa_bench", " (0 GPa ref)").replace("_bench", " (Wu 2024)").replace("NaCrN2_2H", "2H-NaCrN2 (NEW)")
        for h in h_order
    ]
    h_vals = [h["e_hull_55ry_pbeu_mev_at"] for h in h_order]
    bar_cols = [
        "#636363" if "ref" in nm else ("#d95f02" if "Wu 2024" in nm else ("#1b9e77" if v <= 0 else "#2b8cbe"))
        for nm, v in zip(h_names, h_vals)
    ]

    y = np.arange(len(h_names))
    ax2.axvline(30.0, color="#c0392b", ls="--", lw=1.6, label="Synthesis gate (+30 meV/at)")
    ax2.axvline(0.0, color="#1a1a1a", lw=1.0)
    ax2.axvspan(-95, 30.0, color="#e8f8f5", alpha=0.40, zorder=0)
    bars = ax2.barh(y, h_vals, color=bar_cols, edgecolor="#1a1a1a", lw=0.7, height=0.60, zorder=3)

    for bar, v in zip(bars, h_vals):
        if v < -5.0:
            ax2.text(v - 2.2, bar.get_y() + bar.get_height() / 2, f"{v:+.1f}", va="center", ha="right", fontsize=8.8, fontweight="bold", color="#005a32")
        else:
            ax2.text(max(v, 0.0) + 2.2, bar.get_y() + bar.get_height() / 2, f"{v:+.1f}", va="center", ha="left", fontsize=8.8, fontweight="bold",
                     color="#b2182b" if v > 30 else "#1f4e78")

    ax2.set_yticks(y)
    ax2.set_yticklabels(h_names, fontsize=9.1, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlim(-98, 52)
    ax2.set_xlabel("Exact 55 Ry PAW PBE+U Multi-Phase LP $E_{\\mathrm{hull}}$ (meV/atom)")
    ax2.set_title("B. Exact 55 Ry PBE+U Convex Hull (20 Competing Refs)")
    ax2.legend(loc="lower left", frameon=True, fontsize=8.4)
    ax2.grid(axis="x", alpha=0.25)

    fig.suptitle("Phase 8 Discovery: Centrosymmetric Di-Apical Bilayer Oxyhalides Double $J_\\perp$ at 1 atm & Pass True Hull", fontsize=12.8, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = Path("results/phase8_unconventional_jperp_and_hull.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot2_orbital_and_tilt() -> Path:
    pbeu = _load_pbeu()
    s1 = json.loads(Path("results/phase8_stage1_screen_out/phase8_stage1_unconventional_screen.json").read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.8))

    # Panel A: Orbital-projected projwfc.x DOS at E_F (d_z2 vs d_x2-y2)
    short_map = {
        "La3Ni2O7_0GPa_bench": "La3Ni2O7\n(0 GPa)",
        "La3Ni2O7_20GPa_bench": "La3Ni2O7\n(20 GPa)",
        "La2BaNi2O6F_bench": "La2Ba\nNi2O6F",
        "LaSr2Ni2O5Cl2": "LaSr2\nNi2O5Cl2",
        "LaBa2Ni2O5F2": "LaBa2\nNi2O5F2",
        "LaBa2Ni2O5Cl2": "LaBa2\nNi2O5Cl2",
        "LaBa2Co2O5F2": "LaBa2\nCo2O5F2",
        "NaCrN2_2H": "2H-\nNaCrN2",
    }
    labels = [short_map.get(r["name"], r["name"]) for r in pbeu]
    dz2 = [r["pdos_ef"]["m_3dz2_ef"] for r in pbeu]
    dx2 = [r["pdos_ef"]["m_3dx2y2_ef"] for r in pbeu]
    l2p = [int(round(100 * r["pdos_ef"]["ligand_2p_frac"])) for r in pbeu]

    x = np.arange(len(labels))
    w = 0.36
    b1 = ax1.bar(x - w / 2, dz2, w, color="#d95f02", edgecolor="#1a1a1a", lw=0.6, label="$M\\text{-}3d_{z^2}$ DOS at $E_F$")
    b2 = ax1.bar(x + w / 2, dx2, w, color="#2b8cbe", edgecolor="#1a1a1a", lw=0.6, label="$M\\text{-}3d_{x^2-y^2}$ DOS at $E_F$")

    for i, (v1, v2, p) in enumerate(zip(dz2, dx2, l2p)):
        ax1.text(i, max(v1, v2) + 0.022, f"{p}% 2p", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#444444")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.0, fontweight="bold")
    ax1.set_ylim(0, 0.62)
    ax1.set_ylabel("Orbital-Projected DOS at $E_F$ (states / eV / cell)")
    ax1.set_title("A. Orbital Balance: $d_{z^2}$ Interlayer Singlet vs $d_{x^2-y^2}$ Metal")
    ax1.legend(loc="upper left", frameon=True, fontsize=8.5)
    ax1.grid(axis="y", alpha=0.25)

    # Panel B: Octahedral tilt energy dE_tilt across benchmarks & symmetric oxyhalides
    by_n = {r["name"]: r for r in s1["results"]}
    tilt_items = [
        ("La3Ni2O7_0GPa_bench", "La3Ni2O7 (0 GPa)", "#636363"),
        ("La2BaNi2O6F_bench", "La2BaNi2O6F (Wu24)", "#d95f02"),
        ("LaBa2Ni2O5Cl2", "LaBa2Ni2O5Cl2 (NEW)", "#08519c"),
        ("LaBa2Co2O5F2", "LaBa2Co2O5F2 (NEW)", "#7570b3"),
        ("LaBa2Ni2O5F2", "LaBa2Ni2O5F2 (NEW)", "#1b9e77"),
        ("LaSr2Ni2O5Cl2", "LaSr2Ni2O5Cl2 (NEW)", "#08519c"),
        ("La3Ni2O7_20GPa_bench", "La3Ni2O7 (20 GPa)", "#c0392b"),
        ("La2SrNi2O7_bench", "La2SrNi2O7 (2026 ref)", "#8c510a"),
    ]
    tnames = [t[1] for t in tilt_items]
    tvals = [by_n[t[0]]["de_tilt_mev_at"] for t in tilt_items]
    tcols = [t[2] for t in tilt_items]

    yt = np.arange(len(tnames))
    ax2.axvline(0.0, color="#1a1a1a", lw=1.0)
    bars2 = ax2.barh(yt, tvals, color=tcols, edgecolor="#1a1a1a", lw=0.6, height=0.60)
    for bar, v in zip(bars2, tvals):
        if v < -0.5:
            ax2.text(v - 0.35, bar.get_y() + bar.get_height() / 2, f"{v:+.2f}", va="center", ha="right", fontsize=8.5, fontweight="bold")
        else:
            ax2.text(v + 0.35, bar.get_y() + bar.get_height() / 2, f"{v:+.2f} (180°!)", va="center", ha="left", fontsize=8.5, fontweight="bold", color="#005a32")

    ax2.set_yticks(yt)
    ax2.set_yticklabels(tnames, fontsize=8.8, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlim(-19.5, 5.2)
    ax2.set_xlabel("Octahedral Tilt Driving Energy $\\Delta E_{\\mathrm{tilt}} = E(Amam) - E(I4/mmm)$ (meV/at)")
    ax2.set_title("B. Chemical-Pressure Suppression of Octahedral Tilt at 0 GPa")
    ax2.grid(axis="x", alpha=0.25)

    fig.suptitle("Phase 8 Electronic & Structural Mechanism: $t\\text{–}J\\text{–}J_\\perp$ Orbital Physics & Tilt Suppression", fontsize=12.8, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = Path("results/phase8_orbital_pdos_and_tilt_control.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot3_md_and_xrd() -> Path:
    md_doc = json.loads(Path("results/phase8_stage4_md_out/phase8_stage4_md_results.json").read_text())
    xrd_doc = json.loads(Path("results/phase8_xrd_peaks.json").read_text())["xrd_cu_kalpha_deg"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.8))

    # Panel A: 300 K & 600 K GPU MACE-MP-0 MD RMSD
    by_n: dict[str, dict[int, dict]] = {}
    order = []
    for r in md_doc["results"]:
        nm = r["name"]
        if nm not in by_n:
            by_n[nm] = {}
            order.append(nm)
        by_n[nm][int(r["temp_k"])] = r

    r300 = [by_n[n][300]["mean_rmsd_a"] for n in order]
    r600 = [by_n[n][600]["mean_rmsd_a"] for n in order]
    x = np.arange(len(order))
    w = 0.35

    ax1.axhline(0.25, color="#c0392b", ls="--", lw=1.6, label="Strict crystal-survival gate (0.25 Å)")
    m1 = ax1.bar(x - w / 2, r300, w, color="#1b9e77", edgecolor="#1a1a1a", lw=0.7, label="300 K NVT MD (10 ps)")
    m2 = ax1.bar(x + w / 2, r600, w, color="#d95f02", edgecolor="#1a1a1a", lw=0.7, label="600 K Thermal-Stress MD (5 ps)")
    for bars in (m1, m2):
        for bar in bars:
            v = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.005, f"{v:.3f}", ha="center", va="bottom", fontsize=8.1, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels([n.replace("NaCrN2_2H", "2H-NaCrN2") for n in order], fontsize=8.5, fontweight="bold", rotation=10)
    ax1.set_ylim(0, max(0.32, max(r300 + r600) + 0.10))
    ax1.set_ylabel("Mean Atomic RMSD vs Ideal Lattice (Å)")
    ax1.set_title("A. 300 K & 600 K GPU MACE-MP-0 Thermal Integrity (1 atm)")
    ax1.legend(loc="upper left", frameon=True, fontsize=8.4)
    ax1.grid(axis="y", alpha=0.25)

    # Panel B: Stacked Cu-Kalpha powder XRD signatures
    xrd_items = [
        ("La3Ni2O7_0GPa_bench", "La3Ni2O7 (ref)", "#636363"),
        ("LaBa2Ni2O5F2", "LaBa2Ni2O5F2", "#1b9e77"),
        ("LaSr2Ni2O5Cl2", "LaSr2Ni2O5Cl2", "#08519c"),
        ("LaBa2Co2O5F2", "LaBa2Co2O5F2", "#7570b3"),
        ("NaCrN2_2H", "2H-NaCrN2", "#d95f02"),
    ]
    for idx, (key, lbl, col) in enumerate(xrd_items):
        y0 = idx * 1.25
        ax2.axhline(y0, color="#cccccc", lw=0.8)
        top_peaks = sorted([p for p in xrd_doc[key] if p["rel_intensity"] >= 64.0], key=lambda p: p["two_theta_deg"])
        labeled_x = []
        for p in xrd_doc[key]:
            h = 0.90 * (p["rel_intensity"] / 100.0)
            ax2.vlines(p["two_theta_deg"], y0, y0 + h, color=col, lw=2.2)
            if p["rel_intensity"] >= 64.0:
                dy = 0.14 if any(abs(p["two_theta_deg"] - lx) < 2.0 for lx in labeled_x) else 0.03
                ax2.text(p["two_theta_deg"], y0 + h + dy, f"{p['two_theta_deg']:.1f}°", ha="center", va="bottom", fontsize=7.3, color=col, fontweight="bold")
                labeled_x.append(p["two_theta_deg"])
        ax2.text(15.2, y0 + 0.50, lbl, fontsize=8.8, fontweight="bold", color=col)

    ax2.set_xlim(14.5, 65.0)
    ax2.set_ylim(-0.1, len(xrd_items) * 1.25 + 0.15)
    ax2.set_yticks([])
    ax2.set_xlabel("Cu-$K_\\alpha$ Powder XRD $2\\theta$ (deg, $\\lambda = 1.5406$ Å)")
    ax2.set_title("B. Simulated Cu-$K_\\alpha$ XRD Fingerprints for Lab Verification")
    ax2.grid(axis="x", alpha=0.22)

    fig.suptitle("Phase 8 Experimental Readiness: Finite-Temperature MD Survival & Cu-$K_\\alpha$ XRD Blueprint", fontsize=12.8, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = Path("results/phase8_thermal_md_and_xrd.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    for fn in (plot1_jperp_and_hull, plot2_orbital_and_tilt, plot3_md_and_xrd):
        print(f"Generated {fn()}")


if __name__ == "__main__":
    main()
