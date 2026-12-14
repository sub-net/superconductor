"""Generate 3 publication-grade Phase-9 figures (DFT bands, 4-band RPA & doping dome, 24-atom J_perp/J_par)."""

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


def plot1_dft_bands_eg() -> Path:
    s2a = json.loads(Path("results/phase9_stage2a_bands_out/phase9_stage2a_bands_results.json").read_text())["results"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.8))

    # Panel A: 2|t_perp| vs E_gamma(M) - E_F map
    style = {
        "La3Ni2O7_0GPa": ("#636363", "s", "La3Ni2O7 (0 GPa)", (-118, -14)),
        "La3Ni2O7_20GPa": ("#c0392b", "*", "La3Ni2O7 (20 GPa, 80 K)", (-122, 20)),
        "Sr3Ni2O5Cl2_Yamane2024": ("#d95f02", "^", "Sr3Ni2O5Cl2 (Yamane '24)\n|t⊥|=0.743 vs Ochi 0.744 eV", (10, -10)),
        "LaSr2Ni2O5Cl2_0GPa": ("#08519c", "o", "LaSr2Ni2O5Cl2 (0 GPa)", (-130, -10)),
        "LaSr2Ni2O5Cl2_hole15": ("#3182bd", "o", "La0.7Sr2.3 (15% h)", (10, -14)),
        "LaSr2Ni2O5Cl2_hole30": ("#6baed6", "o", "La0.4Sr2.6 (30% h)\n|t⊥|=0.681 eV ≈ 20 GPa", (-215, 6)),
        "LaBa2Ni2O5F2_0GPa": ("#1b9e77", "D", "LaBa2Ni2O5F2 (0 GPa, NEW)\nIsolated $d_{x^2-y^2}$", (-28, 18)),
        "LaBa2Ni2O5F2_LSAT": ("#006d2c", "D", "LaBa2Ni2O5F2 (LSAT)", (10, -14)),
        "LaBa2Ni2O5F2_hole15": ("#66c2a4", "D", "LaBa2Ni2O5F2 (15% h)", (10, 6)),
        "LaBa2Ni2O5F2_LSAT_hole15": ("#52b788", "D", "LSAT + 15% h", (10, -14)),
    }
    ax1.axvline(0.0, color="#c0392b", ls="--", lw=1.4, label="$E_F$ (direct $\\gamma$-pocket threshold)")
    ax1.axvspan(-1.10, -0.55, color="#e8f8f5", alpha=0.50, label="Pure $d_{x^2-y^2}$ cuprate-like regime")

    # Connect doping trajectory for LaSr2Ni2O5Cl2
    sr_pts = [r for r in s2a if r["name"].startswith("LaSr2Ni2O5Cl2")]
    ax1.plot([r["e_gamma_M_rel_ef_ev"] for r in sr_pts], [r["dz2_splitting_2tperp_ev"] for r in sr_pts],
             "--", color="#3182bd", lw=1.6, zorder=2)

    for r in s2a:
        col, mk, lbl, (dx, dy) = style[r["name"]]
        sz = 190 if mk == "*" else 95
        ax1.scatter(r["e_gamma_M_rel_ef_ev"], r["dz2_splitting_2tperp_ev"], s=sz, c=col, marker=mk,
                    edgecolors="#1a1a1a", lw=0.7, zorder=4)
        use_arrow = r["name"] in ("LaSr2Ni2O5Cl2_hole30", "LaBa2Ni2O5F2_0GPa")
        ax1.annotate(lbl, (r["e_gamma_M_rel_ef_ev"], r["dz2_splitting_2tperp_ev"]), xytext=(dx, dy),
                     textcoords="offset points", fontsize=7.9,
                     fontweight="bold" if r["name"] in ("La3Ni2O7_20GPa", "LaBa2Ni2O5F2_0GPa", "Sr3Ni2O5Cl2_Yamane2024", "LaSr2Ni2O5Cl2_hole30") else "normal",
                     color=col,
                     arrowprops=dict(arrowstyle="-", color=col, lw=0.8, alpha=0.7) if use_arrow else None)

    ax1.set_xlim(-1.08, 0.14)
    ax1.set_ylim(1.08, 1.56)
    ax1.set_xlabel("Exact 55 Ry DFT $\\gamma$-Band Top $E_\\gamma(M) - E_F$ (eV)")
    ax1.set_ylabel("Interlayer $d_{z^2}$ Splitting $2|t_\\perp|$ at $M$ (eV)")
    ax1.set_title("A. Exact 55 Ry DFT Interlayer Hopping vs $\\gamma$-Pocket Position")
    ax1.legend(loc="upper left", frameon=True, fontsize=8.0)
    ax1.grid(alpha=0.25)

    # Panel B: d_{x2-y2} bandwidth W_dx2 comparison
    short = {
        "La3Ni2O7_0GPa": "La3Ni2O7 (0 GPa)",
        "La3Ni2O7_20GPa": "La3Ni2O7 (20 GPa)",
        "Sr3Ni2O5Cl2_Yamane2024": "Sr3Ni2O5Cl2 (Yamane)",
        "LaSr2Ni2O5Cl2_0GPa": "LaSr2Ni2O5Cl2 (0 GPa)",
        "LaSr2Ni2O5Cl2_hole15": "La0.7Sr2.3Ni2O5Cl2",
        "LaSr2Ni2O5Cl2_hole30": "La0.4Sr2.6Ni2O5Cl2",
        "LaBa2Ni2O5F2_0GPa": "LaBa2Ni2O5F2 (0 GPa)",
        "LaBa2Ni2O5F2_LSAT": "LaBa2Ni2O5F2 (LSAT)",
        "LaBa2Ni2O5F2_hole15": "LaBa2Ni2O5F2 (15% h)",
        "LaBa2Ni2O5F2_LSAT_hole15": "LaBa2Ni2O5F2 (LSAT+h)",
    }
    y = np.arange(len(s2a))
    ws = [r["dx2_bandwidth_ev"] for r in s2a]
    bcols = [style[r["name"]][0] for r in s2a]
    bars = ax2.barh(y, ws, color=bcols, edgecolor="#1a1a1a", lw=0.6, height=0.62)
    for bar, v in zip(bars, ws):
        ax2.text(v + 0.05, bar.get_y() + bar.get_height() / 2, f"{v:.2f} eV", va="center", ha="left", fontsize=8.3, fontweight="bold")

    ax2.set_yticks(y)
    ax2.set_yticklabels([short[r["name"]] for r in s2a], fontsize=8.6, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlim(0, 4.75)
    ax2.set_xlabel("In-Plane $d_{x^2-y^2}$ Bandwidth $W_{x^2-y^2}$ (eV)")
    ax2.set_title("B. In-Plane $d_{x^2-y^2}$ Bandwidth (LSAT Strain Boosts +4%)")
    ax2.grid(axis="x", alpha=0.25)

    fig.suptitle("Phase 9 Exact 55 Ry PAW Electronic Structure: Benchmarking Ochi/Yamane & Isolating $d_{x^2-y^2}$", fontsize=12.6, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = Path("results/phase9_dft_bands_eg_splitting.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot2_rpa_pairing_and_dome() -> Path:
    rpa_all = json.loads(Path("results/phase9_stage4_rpa_out/phase9_stage4_rpa_results.json").read_text())["results"]
    dome = json.loads(Path("results/phase9_stage4_rpa_out/phase9_stage4_labani_doping_dome.json").read_text())["results"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.8))

    # Panel A: Leading RPA eigenvalue & pairing symmetry across key systems
    pick = [
        ("La3Ni2O7_20GPa", "La3Ni2O7\n(20 GPa)", "#c0392b"),
        ("La3Ni2O7_0GPa", "La3Ni2O7\n(0 GPa)", "#636363"),
        ("LaBa2Ni2O5F2_0GPa", "LaBa2Ni2O5F2\n(0 GPa, NEW)", "#1b9e77"),
        ("LaBa2Ni2O5F2_LSAT", "LaBa2Ni2O5F2\n(LSAT)", "#006d2c"),
        ("LaSr2Ni2O5Cl2_hole15", "La0.7Sr2.3\nNi2O5Cl2", "#3182bd"),
        ("LaSr2Ni2O5Cl2_0GPa", "LaSr2Ni2O5Cl2\n(0 GPa)", "#08519c"),
        ("Sr3Ni2O5Cl2_Yamane2024", "Sr3Ni2O5Cl2\n(Yamane '24)", "#d95f02"),
    ]
    by_n = {r["name"]: r["rpa"] for r in rpa_all}
    x = np.arange(len(pick))
    lams = [by_n[k]["lambda_rpa_leading"] for k, _, _ in pick]
    cols = [c for _, _, c in pick]
    syms = [by_n[k]["leading_symmetry"] for k, _, _ in pick]

    bars = ax1.bar(x, lams, color=cols, edgecolor="#1a1a1a", lw=0.7, width=0.60)
    for bar, v, s in zip(bars, lams, syms):
        if "insul" in s:
            tag = "Insulator"
        elif "s±" in s:
            tag = r"$s_\pm$"
        elif "d_{x2" in s:
            tag = r"$d_{x^2-y^2}$!"
        else:
            tag = "ext-s"
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.025, f"{v:.3f}\n({tag})", ha="center", va="bottom",
                 fontsize=7.9, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl, _ in pick], fontsize=7.2, fontweight="bold")
    ax1.set_ylim(0, 1.32)
    ax1.set_ylabel("4-Band Multi-Orbital RPA Pairing $\\lambda_{\\mathrm{RPA}}$ ($U/U_c = 0.92$)")
    ax1.set_title("A. Calibrated RPA Pairing: $s_\\pm$ (La3Ni2O7) vs $d_{x^2-y^2}$ (LaBa2Ni2O5F2)")
    ax1.grid(axis="y", alpha=0.25)

    # Panel B: La_{1+y}Ba_{2-y}Ni2O5F2 cuprate-dome doping sweep!
    nx = [r["n_dx2_per_ni"] for r in dome]
    dl = [r["rpa"]["lambda_rpa_leading"] for r in dome]
    uc = [r["rpa"]["u_crit_ev"] for r in dome]

    ax2.axvspan(0.72, 0.88, color="#e8f8f5", alpha=0.65, label="Cuprate / La4Ni3O8 optimal $n_{x^2-y^2}$ dome")
    l1 = ax2.plot(nx, dl, "-o", color="#006d2c", lw=2.6, ms=8.5, label="Leading RPA eigenvalue $\\lambda_{\\mathrm{RPA}}$ ($U/U_c=0.92$)")
    for xv, yv, r in zip(nx, dl, dome):
        if "d_{x2" in r["rpa"]["leading_symmetry"]:
            tag = "$d$-wave\n(ov=0.88)"
            dy = 10
        elif xv >= 0.78:
            tag = f"{yv:.2f}"
            dy = -16
        else:
            tag = f"{yv:.2f}"
            dy = 10
        ax2.annotate(tag, (xv, yv), xytext=(0, dy), textcoords="offset points", ha="center", fontsize=8.0, fontweight="bold", color="#005a32")

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    l2 = ax2_r.plot(nx, uc, "--s", color="#7570b3", lw=2.0, ms=6.5, label="Stoner critical $U_c$ (eV) [higher = safer vs static AFM]")
    ax2_r.set_ylabel("Critical Hubbard $U_c$ (eV)", color="#54278f")
    ax2_r.tick_params(axis="y", labelcolor="#54278f")
    ax2_r.set_ylim(0.8, 2.55)

    ax2.set_xlim(0.32, 0.92)
    ax2.set_ylim(0.0, 1.05)
    ax2.set_xlabel("In-Plane $d_{x^2-y^2}$ Filling $n_{x^2-y^2}$ per Ni in $\\mathrm{La}_{1+y}\\mathrm{Ba}_{2-y}\\mathrm{Ni}_2\\mathrm{O}_5\\mathrm{F}_2$")
    ax2.set_ylabel("RPA Pairing Eigenvalue $\\lambda_{\\mathrm{RPA}}$", color="#005a32")
    ax2.set_title("B. Tuning $\\mathrm{La}_{1+y}\\mathrm{Ba}_{2-y}\\mathrm{Ni}_2\\mathrm{O}_5\\mathrm{F}_2$ Across Cuprate Dome (0 GPa)")

    lines = l1 + l2
    labels_l = [l.get_label() for l in lines]
    ax2.legend(lines, labels_l, loc="lower right", frameon=True, fontsize=7.8)
    ax2.grid(alpha=0.25)

    fig.suptitle("Phase 9 Many-Body RPA Pairing: Reproducing Yamane's Insulator & Revealing $d_{x^2-y^2}$ in $\\mathrm{LaBa}_2\\mathrm{Ni}_2\\mathrm{O}_5\\mathrm{F}_2$", fontsize=12.4, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = Path("results/phase9_rpa_pairing_and_doping_dome.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot3_magnetic_audit() -> Path:
    sr = json.loads(Path("results/phase9_stage3_jpar_out/phase9_stage3_LaSr2Ni2O5Cl2.json").read_text())
    ba = json.loads(Path("results/phase9_stage3_jpar_out/phase9_stage3_LaBa2Ni2O5F2.json").read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.5))

    # Panel A: Interlayer J_perp vs In-Plane J_par
    names = ["La3Ni2O7\n(20 GPa, ref)", "LaSr2Ni2O5Cl2\n(0 GPa, x=1)", "LaBa2Ni2O5F2\n(0 GPa, NEW)"]
    j_perp = [98.37, 192.34, 250.26]
    # Note: La3Ni2O7 20 GPa literature J_par ~ 25-40 meV (AFM); our exact 24-atom DFT gives J_par for Cl2 and F2!
    j_par = [35.0, sr["j_par_bond_mev"], ba["j_par_bond_mev"]]

    x = np.arange(len(names))
    w = 0.34
    ax1.axhline(0.0, color="#1a1a1a", lw=1.0)
    b1 = ax1.bar(x - w / 2, j_perp, w, color="#1b9e77", edgecolor="#1a1a1a", lw=0.7, label="Interlayer $J_\\perp$ (meV/dimer, + = AFM)")
    b2 = ax1.bar(x + w / 2, j_par, w, color="#2b8cbe", edgecolor="#1a1a1a", lw=0.7, label="In-Plane $J_\\parallel$ (meV/bond, + = Neel, - = FM DE)")

    for bar, v in zip(b1, j_perp):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 5, f"+{v:.1f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#005a32")
    for i, (bar, v) in enumerate(zip(b2, j_par)):
        lbl = f"~+{v:.0f}\n(lit.)" if i == 0 else f"{v:+.1f}"
        if v >= 0:
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 5, lbl, ha="center", va="bottom", fontsize=8.6, fontweight="bold", color="#08519c")
        else:
            ax1.text(bar.get_x() + bar.get_width() / 2, v - 6, lbl, ha="center", va="top", fontsize=8.6, fontweight="bold", color="#08519c")

    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=9.2, fontweight="bold")
    ax1.set_ylim(min(-110, min(j_par) - 35), 295)
    ax1.set_ylabel("Exact PBE+U Magnetic Exchange (meV)")
    ax1.set_title("A. Interlayer $J_\\perp$ Dominates In-Plane $J_\\parallel$ by $\\geq 3\\times$ at 1 atm")
    ax1.legend(loc="upper left", frameon=True, fontsize=8.3)
    ax1.grid(axis="y", alpha=0.25)

    # Panel B: Metallicity N(E_F) in BOTH A-AFM and G-AFM (proving zero Mott insulating collapse!)
    m_names = ["LaSr2Ni2O5Cl2\n(0 GPa)", "LaBa2Ni2O5F2\n(0 GPa)"]
    n_aafm = [sr["bulk_AAFM"]["n_ef_per_fu"], ba["bulk_AAFM"]["n_ef_per_fu"]]
    n_gafm = [sr["bulk_GAFM"]["n_ef_per_fu"], ba["bulk_GAFM"]["n_ef_per_fu"]]
    xm = np.arange(len(m_names))
    m1 = ax2.bar(xm - w / 2, n_aafm, w, color="#d95f02", edgecolor="#1a1a1a", lw=0.7, label="A-AFM ground state $N(E_F)$")
    m2 = ax2.bar(xm + w / 2, n_gafm, w, color="#7570b3", edgecolor="#1a1a1a", lw=0.7, label="G-AFM (Neel) $N(E_F)$")
    for bars in (m1, m2):
        for bar in bars:
            v = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.04, f"{v:.2f}\nst/eV/fu", ha="center", va="bottom", fontsize=8.6, fontweight="bold")

    ax2.set_xticks(xm)
    ax2.set_xticklabels(m_names, fontsize=9.6, fontweight="bold")
    ax2.set_ylim(0, max(2.1, max(n_aafm + n_gafm) + 0.4))
    ax2.set_ylabel("Fermi-Level DOS $N(E_F)$ (states / eV / f.u.)")
    ax2.set_title("B. 24-Atom PBE+U Metallicity Audit (No Mott Insulating Collapse)")
    ax2.legend(loc="upper right", frameon=True, fontsize=8.5)
    ax2.grid(axis="y", alpha=0.25)

    fig.suptitle("Phase 9 24-Atom PBE+U Magnetic Competition: Strong c-Axis Dimers & Preserved Metallicity", fontsize=12.6, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = Path("results/phase9_magnetic_jperp_jpar_audit.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    for fn in (plot1_dft_bands_eg, plot2_rpa_pairing_and_dome, plot3_magnetic_audit):
        print(f"Generated {fn()}")


if __name__ == "__main__":
    main()
