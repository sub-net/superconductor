"""Generate 3 referee-grade figures for the v4.0 bullet-proof manuscript:
  1. results/phase10_flex_converged_pairing.png      (4-Orbital FLEX pairing, 0 GPa negative control, & crossover)
  2. results/phase10_anion_order_tilt_topotactic.png (55/75 Ry anion ordering, 16-phase hull, & PBE+U Γ/M stability)
  3. results/phase10_oxyfluoride_family_design_law.png (Consistent ortho-atomic dE_perp & 300 K MACE MD + 16-phase hull)
"""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 180,
})


def plot1_flex_converged() -> Path:
    data = json.loads(Path("results/phase10_stage4_flex_out/phase10_stage4_flex_converged.json").read_text())
    by_n = {r["name"]: r for r in data["leaderboard_100k"]}
    # Add untilted 0 GPa La3Ni2O7 negative control from referee_flex_convergence.json (identical to leaderboard_100k!)
    ref = json.loads(Path("results/phase10_stage4_flex_out/referee_flex_convergence.json").read_text())
    lno0_nk12 = [r for r in ref["nk_sweep"]["La3Ni2O7_0GPa"] if r["nk"] == 12][0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 5.9))

    order = [
        ("La1.7Ba1.3Ni2O5F2", "La1.7Ba1.3\nNi2O5F2*"),
        ("La1.5Ba1.5Ni2O5F2", "La1.5Ba1.5\nNi2O5F2"),
        ("LaBa2Ni2O5F2_LSAT", "LaBa2Ni2O5F2\n(LSAT)"),
        ("LaBa2Ni2O5F2_0GPa", "LaBa2Ni2O5F2\n(0 GPa)"),
        ("LaSr2Ni2O5Cl2_0GPa", "LaSr2Ni2O5Cl2\n(0 GPa)"),
        ("La3Ni2O7_20GPa", "La3Ni2O7\n(20 GPa)"),
        ("La3Ni2O7_0GPa", "La3Ni2O7\n(0 GPa\nuntilted†)"),
        ("Sr3Ni2O5Cl2_Yamane2024", "Sr3Ni2O5Cl2\n(Insulator)"),
    ]
    x = np.arange(len(order))
    w = 0.36
    s_vals = []
    d_vals = []
    for k, _ in order:
        if k == "La3Ni2O7_0GPa":
            s_vals.append(lno0_nk12["lambda_a1g"])
            d_vals.append(lno0_nk12["lambda_b1g"])
        else:
            s_vals.append(by_n[k]["lambda_a1g_100k"])
            d_vals.append(by_n[k]["lambda_b1g_100k"])

    b1 = ax1.bar(x - w / 2, s_vals, w, color="#2b8cbe", edgecolor="#1a1a1a", lw=0.7,
                 label=r"$A_{1g}$ ($s_\pm$-wave) $\lambda_{\mathrm{FLEX}}$")
    b2 = ax1.bar(x + w / 2, d_vals, w, color="#1b9e77", edgecolor="#1a1a1a", lw=0.7,
                 label=r"$B_{1g}$ ($d_{x^2-y^2}$-wave) $\lambda_{\mathrm{FLEX}}$")
    # Distinguish the non-superconducting 0 GPa untilted negative control with hatching
    b1[6].set_hatch("///")
    b2[6].set_hatch("///")

    ax1.axhline(by_n["La3Ni2O7_20GPa"]["lambda_100k"], color="#c0392b", ls="--", lw=1.15,
                label=r"$\mathrm{La}_3\mathrm{Ni}_2\mathrm{O}_7$ (20 GPa, $n_k=12$: 0.52; $n_k=24$: 0.61)")
    ax1.axhline(lno0_nk12["lambda_a1g"], color="#525252", ls=":", lw=1.15,
                label=r"$\mathrm{La}_3\mathrm{Ni}_2\mathrm{O}_7$ (0 GPa untilted control†: 0.615)")

    for i, (bs, bd, sv, dv) in enumerate(zip(b1, b2, s_vals, d_vals)):
        if sv == 0 and dv == 0:
            ax1.text(x[i], 0.03, "N/A\n(Insulator)", ha="center", va="bottom",
                     fontsize=7.3, fontweight="bold", color="#636363")
        else:
            ax1.text(bs.get_x() + bs.get_width() / 2, sv + 0.015, f"{sv:.2f}",
                     ha="center", va="bottom", fontsize=7.1, fontweight="bold", color="#08519c")
            ax1.text(bd.get_x() + bd.get_width() / 2, dv + 0.015, f"{dv:.2f}",
                     ha="center", va="bottom", fontsize=7.1, fontweight="bold", color="#005a32")

    ax1.annotate("*Capped $\\alpha_S=0.985$ ($U_{\\rm eff}\\approx 1.83$ eV);\nuncapped $U=1.8$: $\\lambda_d=0.74$\n($n_k=24$: $\\lambda_d=0.68$ vs $s_\\pm=0.51$)",
                 xy=(0 + w / 2, 0.777), xytext=(1.35, 0.83),
                 fontsize=7.2, color="#005a32",
                 bbox=dict(boxstyle="round,pad=0.28", fc="#f0faf5", ec="#1b9e77", lw=0.8),
                 arrowprops=dict(arrowstyle="->", color="#005a32", lw=1.0))

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in order], fontsize=6.9, fontweight="bold")
    ax1.set_ylim(0, 1.06)
    ax1.set_ylabel(r"Linearized Eliashberg Eigenvalue $\lambda_{\mathrm{FLEX}}$ ($T=100$ K)")
    ax1.set_title(r"A. 4-Orbital FLEX ($U=2.6$ eV, $J_H/U=0.15$, $n_k=12$, $n_\omega=128$)")
    ax1.legend(loc="upper right", frameon=True, fontsize=6.9)
    ax1.grid(axis="y", alpha=0.25)

    # Panel B: Symmetry crossover across rigid-band filling of La_{1+y}Ba_{2-y}Ni2O5F2
    nxs = [0.50, 0.75, 0.85]
    keys_d = ["LaBa2Ni2O5F2_0GPa", "La1.5Ba1.5Ni2O5F2", "La1.7Ba1.3Ni2O5F2"]
    s100 = [by_n[k]["lambda_a1g_100k"] for k in keys_d]
    d100 = [by_n[k]["lambda_b1g_100k"] for k in keys_d]
    d200 = [data["sweeps"][k][0]["lambda_b1g_dwave"] for k in keys_d]

    ax2.axvspan(0.72, 0.88, color="#e8f8f5", alpha=0.65, label=r"Cuprate-like $n_{x^2-y^2}$ window (0.72–0.88)")
    ax2.plot(nxs, d100, "-o", color="#006d2c", lw=2.5, ms=8.2, label=r"$B_{1g}$ ($d_{x^2-y^2}$) at 100 K ($n_\omega=128$)")
    ax2.plot(nxs, s100, "-s", color="#2b8cbe", lw=2.1, ms=7.2, label=r"$A_{1g}$ ($s_\pm$) at 100 K ($n_\omega=128$)")
    ax2.plot(nxs[:2], d200[:2], ":^", color="#66c2a4", lw=1.8, ms=6.8, label=r"$B_{1g}$ ($d_{x^2-y^2}$) at 200 K ($n_\omega=64$, conv.)")
    ax2.axhline(0.5185, color="#c0392b", ls="--", lw=1.1, label=r"$\mathrm{La}_3\mathrm{Ni}_2\mathrm{O}_7$ (20 GPa, 100 K, $n_k=12$)")
    ax2.axhline(lno0_nk12["lambda_a1g"], color="#525252", ls=":", lw=1.1, label=r"$\mathrm{La}_3\mathrm{Ni}_2\mathrm{O}_7$ (0 GPa untilted control†)")

    for xv, dv, sv in zip(nxs, d100, s100):
        dy_d = 10 if dv >= sv else -16
        dy_s = 10 if sv > dv else -16
        ax2.annotate(f"{dv:.2f}", (xv, dv), xytext=(0, dy_d), textcoords="offset points",
                     ha="center", fontsize=8.2, fontweight="bold", color="#005a32")
        ax2.annotate(f"{sv:.2f}", (xv, sv), xytext=(0, dy_s), textcoords="offset points",
                     ha="center", fontsize=8.0, fontweight="bold", color="#08519c")

    ax2.set_xlim(0.45, 0.90)
    ax2.set_ylim(0.0, 0.96)
    ax2.set_xlabel(r"Rigid-Band $d_{x^2-y^2}$ Filling $n_{x^2-y^2}$/Ni in $\mathrm{La}_{1+y}\mathrm{Ba}_{2-y}\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$ (0 GPa)")
    ax2.set_ylabel(r"FLEX Pairing Eigenvalue $\lambda_{\mathrm{FLEX}}$")
    ax2.set_title(r"B. Predicted $s_\pm \to d_{x^2-y^2}$ Crossover Under Rigid-Band Electron Doping")
    ax2.legend(loc="lower right", frameon=True, fontsize=7.1)
    ax2.grid(alpha=0.25)

    fig.suptitle(r"Self-Consistent Pure-$D_{4h}$ 4-Orbital FLEX Pairing Channels & Controls ($\omega_{\max}=3.45$ eV; †untilted 0 GPa control shows FLEX is non-discriminating)",
                 fontsize=10.8, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = Path("results/phase10_flex_converged_pairing.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot2_anion_tilt_topotactic() -> Path:
    tpath = Path("results/phase10_stage2_anion_tilt_out/phase10_stage2a_anion_tilt_results.json")
    d = json.loads(tpath.read_text())
    an = d["anion_site_preference"]
    t3 = json.loads(Path("results/phase10_referee_out/referee_dft_tilt_doped_results.json").read_text())
    pes = t3["tilt_curve_24atom_50ry"]
    gph = json.loads(Path("results/phase10_referee_out/audit_phonons_gamma_pbeu.json").read_text())
    mph = json.loads(Path("results/phase10_referee_out/audit_phonons_m_modes_pbeu.json").read_text())
    v4_vc = json.loads(Path("results/phase10_v4_out/v4_lbnof_pbeu_vcrelax_zmodes.json").read_text())
    v4_m = json.loads(Path("results/phase10_v4_out/v4_m_modes_4x4x2_and_dos.json").read_text())
    v41_c = json.loads(Path("results/phase10_v4_out/v41_ccce_relax_pbeu.json").read_text())
    hull = json.loads(Path("results/phase10_referee_out/hull_lp_audit.json").read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 5.8))

    # Panel A: Anion Site-Preference Energy + 16-phase pure ortho-atomic hull
    lbls = ["Outer Apical F2\n(I4/mmm)", "Inner Bridge F\n(Ni–F–Ni Swap)", "Equatorial Plane F\n(NiO2 Swap)"]
    vals = [0.0, an["de_inner_minus_outer_ev_per_fu"], an["de_eq_minus_outer_ev_per_fu"]]
    cols = ["#1b9e77", "#d95f02", "#c0392b"]
    x = np.arange(len(lbls))
    bars = ax1.bar(x, vals, color=cols, edgecolor="#1a1a1a", lw=0.8, width=0.55)
    for i, (b, v) in enumerate(zip(bars, vals)):
        txt = "0.000 eV/f.u.\n(Lowest energy)" if i == 0 else f"+{v + 1e-9:.3f} eV/f.u.\n(+{v*1000/12 + 1e-9:.1f} meV/atom)"
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.025, txt, ha="center", va="bottom",
                 fontsize=8.3, fontweight="bold", color=cols[i])

    po = hull["pure_ortho_atomic_hull"]
    rx = hull["balanced_reactions_ortho_atomic"]
    ax1.text(0.50, 0.85,
             "Pure 55 Ry PBE+U (ortho-atomic) 15-Phase Hull (incl. BaNiO2, 2H-BaNiO3):\n"
             f"LaBa2Ni2O6 (inner-vac): borderline (ΔE_dec = {po['LaBa2Ni2O6_inner_vac_precursor']['de_dec_mev_at'] - 1e-9:.1f} meV/at; cal. +20..+49)\n"
             f"LaBa2Ni2O6 + CuF2 → LaBa2Ni2O5F2 + CuO (anion-exch.): ΔH = {rx['cuf2_anion_exchange_ev_fu']:.2f} eV/f.u.\n"
             f"PBE+U-relaxed LaBa2Ni2O5F2: E_hull ≥ +{po['LaBa2Ni2O5F2_pbeu_with_O6']['e_hull_mev_at'] + 1e-9:.1f} meV/at (+{po['LaBa2Ni2O5F2_pbeu_without_O6']['e_hull_mev_at'] + 1e-9:.1f} no O6)",
             transform=ax1.transAxes, ha="center", va="center", fontsize=7.1,
             bbox=dict(boxstyle="round,pad=0.36", fc="#f0faf5", ec="#1b9e77", lw=1.0))

    ax1.set_xticks(x)
    ax1.set_xticklabels(lbls, fontsize=8.6, fontweight="bold")
    ax1.set_ylim(0, 1.40)
    ax1.set_ylabel("55 Ry PBE+U Configuration Energy ΔE (eV / f.u.)")
    ax1.set_title("A. Outer-Apical Fluorine Ordering & 15-Phase Ortho-Atomic Hull")
    ax1.grid(axis="y", alpha=0.25)

    # Panel B: Amam tilt curve (M_tet) + Gamma E_u (MACE 3x3x2 vs PBE+U vc-relaxed 6x6x2!) + M_tet modes
    angs_amam = np.array([180.0 - p["ni_o_ni_angle_deg"] for p in pes], dtype=float)
    des_amam = np.array([p["de_vs_flat_mev_at"] for p in pes], dtype=float)

    sc = gph["soft_mode_curve"]
    angs_g = np.array([0.0] + [180.0 - sc[k]["ni_o_ni_angle_deg"] for k in ("0.12A", "0.24A", "0.36A")], dtype=float)
    des_g = np.array([0.0] + [sc[k]["de_mev_at"] for k in ("0.12A", "0.24A", "0.36A")], dtype=float)

    gm = v4_vc["gamma_6x6x2_modes_on_pbeu_geom"]
    eu_pbeu = gm["Gamma_Eu_6x6x2_12A"]["de_mev_at"]
    b1g_pbeu = gm["Gamma_B1g_Oeq_z_0p08A"]["de_mev_at"]
    a2u_pbeu = gm["Gamma_A2u_Oin_La_z_0p08A"]["de_mev_at"]

    ax2.axhline(0.0, color="#636363", ls="--", lw=1.0)
    ax2.axvline(12.0, color="#c0392b", ls=":", lw=1.35, label=r"Exp. $\mathrm{La}_3\mathrm{Ni}_2\mathrm{O}_7$ (0 GPa) $Amam$ tilt ($168^\circ$)")
    ax2.plot(angs_amam, des_amam, "-o", color="#1b9e77", lw=2.4, ms=8.0, zorder=5,
             label=r"$M_{\rm tet}$ $Amam$ tilt (24-at, 4×4×2, MACE geom)")
    ax2.plot(angs_g, des_g, "--s", color="#3182bd", lw=2.0, ms=7.2, zorder=6,
             label=r"$\Gamma$ $E_u$ (12-at, 3×3×2, MACE geom)")
    # Compute exact bridge deviation for 0.12 A O_in shift on d(Ni-Oap)=1.9191 A: 2*atan(0.12/1.9191) = 7.16 deg
    ang_eu_pbeu = 2.0 * np.degrees(np.arctan(0.12 / v4_vc["vcrelax"]["bonds_a"]["d_Ni_Oap"]))
    ax2.scatter([ang_eu_pbeu], [eu_pbeu], marker="D", s=85, color="#e6ab02", edgecolor="#1a1a1a", lw=1.0, zorder=8,
                label=r"$\Gamma$ $E_u$ (12-at, 6×6×2, PBE+$U$ vc-relax: +0.47)")

    ax2.annotate(f"176.3°\n(+1.32)", (angs_amam[1], des_amam[1]), xytext=(-2, 11), textcoords="offset points",
                 ha="center", fontsize=7.6, fontweight="bold", color="#005a32")
    ax2.annotate(f"172.6°\n(+4.04)", (angs_amam[2], des_amam[2]), xytext=(-6, 10), textcoords="offset points",
                 ha="center", fontsize=7.6, fontweight="bold", color="#005a32")
    ax2.annotate("PBE+U vc-relax (6×6×2):\n+0.47 meV/at (>0!)", (ang_eu_pbeu, eu_pbeu), xytext=(62, 52),
                 textcoords="offset points", ha="center", fontsize=7.1, fontweight="bold", color="#8c510a",
                 bbox=dict(boxstyle="round,pad=0.22", fc="#fffbe6", ec="#e6ab02", lw=0.8),
                 arrowprops=dict(arrowstyle="->", color="#8c510a", lw=1.0))
    ax2.annotate("MACE geom 3×3×2:\n-0.12 meV/at", (angs_g[1], des_g[1]), xytext=(48, -24),
                 textcoords="offset points", ha="center", fontsize=7.1, fontweight="bold", color="#08519c",
                 arrowprops=dict(arrowstyle="->", color="#08519c", lw=0.9))
    ax2.annotate("168.0°\n(+1.40)", (angs_g[2], des_g[2]), xytext=(-12, 10), textcoords="offset points",
                 ha="center", fontsize=7.5, fontweight="bold", color="#08519c")
    ax2.annotate("162.1°\n(+9.60)", (angs_g[3], des_g[3]), xytext=(-22, -4), textcoords="offset points",
                 ha="center", fontsize=7.5, fontweight="bold", color="#08519c")

    md = mph["delta_e_mev_per_atom"]
    m3 = v4_m["delta_e_mev_per_atom_3x3x1"]
    cc = v41_c["ccce_relax_derived"]
    ax2.text(0.42, 0.66,
             "Additional PBE+$U$ modes (meV/atom):\n"
             f"PBE+$U$ 6×6×2 $\\Gamma$: $B_{{1g}}$(z) +{b1g_pbeu:.2f} | $A_{{2u}}$(z) +{a2u_pbeu:.2f} | $E_u$ +{eu_pbeu:.2f}\n"
             f"PBE+$U$ 3×3×1 $Ccce$ (relax): $\\theta$={cc['theta_rot_deg']:.2f}°, {cc['de_ccce_minus_i4mmm_mev_fu']:.1f} meV/f.u. ({cc['de_ccce_minus_i4mmm_mev_at']:.2f}, 180°)\n"
             f"MACE $M_{{\\rm tet}}$: $\\mathrm{{O_{{in}}/La}}$ +{m3['M_Oin_La_counter_3x3x1']:.2f} | $a^0a^0c^+$ +{md['M_rot_c_inphase']:.2f} | F-AFD +{md['M_F_lateral_AFD']:.2f} | breath. +{md['M_breathing_JT'] + 1e-9:.2f}",
             transform=ax2.transAxes, ha="center", va="center", fontsize=6.4,
             bbox=dict(boxstyle="round,pad=0.28", fc="#f7f7f7", ec="#636363", lw=0.8))

    ax2.set_xlim(-0.8, 19.8)
    ax2.set_ylim(-1.7, 11.2)
    ax2.set_xlabel(r"Bridge Angle Deviation $180^\circ - \angle(\mathrm{Ni\text{-}O_{ap}\text{-}Ni})$ (deg)")
    ax2.set_ylabel("PBE+U Energy ΔE vs 180° I4/mmm (meV/atom)")
    ax2.set_title(r"B. Ab-Initio PBE+$U$ Lattice Stability ($\Gamma$ & $M_{\rm tet}$ Modes)")
    ax2.legend(loc="upper left", frameon=True, fontsize=6.9)
    ax2.grid(alpha=0.25)

    fig.suptitle(r"Anion Ordering, 15-Phase Ortho-Atomic Hull, and Ab-Initio PBE+$U$ Lattice Stability of $\mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$",
                 fontsize=11.4, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = Path("results/phase10_anion_order_tilt_topotactic.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot3_family_design_law() -> Path:
    fam_json = json.loads(Path("results/phase10_stage3_frontier_out/phase10_stage3_frontier_summary.json").read_text())
    fam = {r["name"]: r for r in fam_json["oxyfluoride_family"]}
    tri = json.loads(Path("results/phase10_stage3_frontier_out/trilayer.json").read_text())
    mace = json.loads(Path("results/phase10_stage1_mace_out/phase10_stage1_mace_results.json").read_text())["md_300k"]
    v4_vc = json.loads(Path("results/phase10_v4_out/v4_lbnof_pbeu_vcrelax_zmodes.json").read_text())
    dop = json.loads(Path("results/phase10_referee_out/referee_doped_supercell.json").read_text())
    lno = json.loads(Path("results/phase10_referee_out/audit_la3ni2o7_ortho.json").read_text())["derived"]
    hull = json.loads(Path("results/phase10_referee_out/hull_lp_audit.json").read_text())["pure_ortho_atomic_hull"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 5.6))

    # Panel A: ALL values strictly 55/50 Ry HUBBARD (ortho-atomic), U_Ni=4.0 eV — including PBE+U vc-relaxed LBNOF!
    dE_lbnof_pbeu = v4_vc["scf_6x6x2_on_pbeu_geom"]["dE_perp_mev_per_bridge"]
    d_oap_pbeu = v4_vc["vcrelax"]["bonds_a"]["d_Ni_Oap"]
    ratio_lbnof = dE_lbnof_pbeu / lno["La3Ni2O7_20GPa_dE_perp_ortho_mev"]
    items = [
        ("La1.5Ba1.5\nNi2O5F2\n(24-at)", dop["dE_perp_mev_per_bridge"], "#006d2c", "4.38× LNO\nmetallic*"),
        ("LaBa2Ni2\nO5F2\n(PBE+U rel)", dE_lbnof_pbeu, "#1b9e77", f"{ratio_lbnof:.2f}× LNO\nd={d_oap_pbeu:.3f} Å"),
        ("LaBaSrNi2\nO5F2\n(0 GPa)", fam["LaBaSrNi2O5F2"]["j_perp_mev_per_bridge"], "#3182bd", "2.92× LNO\nd=1.971 Å"),
        ("LaSr2Ni2\nO5F2\n(0 GPa)", fam["LaSr2Ni2O5F2"]["j_perp_mev_per_bridge"], "#6baed6", "2.71× LNO\nd=1.981 Å"),
        ("La3Ni2O7\n(20 GPa\northo)", lno["La3Ni2O7_20GPa_dE_perp_ortho_mev"], "#756bb1", "1.00× ref.\n(80 K exp)"),
        ("La3Ni2O7\n(0 GPa\northo)", lno["La3Ni2O7_0GPa_dE_perp_ortho_mev"], "#6a51a3", "0.43× ref.\n(untilted)"),
        ("La2Ba2Ni3\nO8F2\n(Trilayer)", tri["j_perp_mev_per_bridge"], "#d95f02", "FM flip\nd=1.927 Å"),
    ]
    x = np.arange(len(items))
    vals = [v for _, v, _, _ in items]
    cols = [c for _, _, c, _ in items]
    ax1.axhline(0.0, color="#1a1a1a", lw=1.0)
    ax1.axhline(lno["La3Ni2O7_20GPa_dE_perp_ortho_mev"], color="#756bb1", ls="--", lw=1.0, alpha=0.65, zorder=1)
    bars = ax1.bar(x, vals, color=cols, edgecolor="#1a1a1a", lw=0.8, width=0.62, zorder=2)
    for b, (_, v, c, note) in zip(bars, items):
        if v >= 0:
            ax1.text(b.get_x() + b.get_width() / 2, v + 5, f"+{v:.1f}\n({note})",
                     ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=c,
                     bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none", alpha=0.85), zorder=3)
        else:
            ax1.text(b.get_x() + b.get_width() / 2, v - 5, f"{v:.1f}\n({note})",
                     ha="center", va="top", fontsize=7.0, fontweight="bold", color=c, zorder=3)

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for lbl, _, _, _ in items], fontsize=7.2, fontweight="bold")
    ax1.set_ylim(-95, 255)
    ax1.set_ylabel(r"Interlayer Magnetic Splitting $\Delta E_\perp = E_{\mathrm{FM}} - E_{\mathrm{AFM}}$ (meV / bridge)")
    ax1.set_title(r"A. Pure PBE+$U$ ($U=4$ eV, ortho-atomic) Interlayer Exchange")
    ax1.grid(axis="y", alpha=0.25)

    # Panel B: 300 K (10 ps, 2.5 fs, 48-at) MACE-MP-0 MD Mean RMSD + 15-phase pure ortho-atomic E_hull (w/ O6 on hull)
    e_h_bi = hull["LaBa2Ni2O5F2_pbeu_with_O6"]["e_hull_mev_at"]
    e_h_tri = hull["La2Ba2Ni3O8F2_trilayer_with_O6"]["e_hull_mev_at"]
    md_items = [
        (f"LaBa2Ni2O5F2\n(E_hull≥{e_h_bi + 1e-6:.1f})", fam["LaBa2Ni2O5F2"]["md_300k_rmsd_a"], "#1b9e77", True),
        ("LaBaSrNi2O5F2\n(Sr-doped)", mace["LaBaSrNi2O5F2"]["mean_rmsd_a"], "#3182bd", True),
        ("LaSr2Ni2O5F2\n(Sr-analog)", mace["LaSr2Ni2O5F2"]["mean_rmsd_a"], "#6baed6", True),
        (f"La2Ba2Ni3O8F2\n(E_hull≥{e_h_tri + 1e-6:.1f})", mace["La2Ba2Ni3O8F2"]["mean_rmsd_a"], "#d95f02", False),
        ("YBa2Ni2O5F2\n(Soft lattice)", mace["YBa2Ni2O5F2"]["mean_rmsd_a"], "#c0392b", False),
    ]
    xm = np.arange(len(md_items))
    rm = [v for _, v, _, _ in md_items]
    mc = [c for _, _, c, _ in md_items]
    mbars = ax2.bar(xm, rm, color=mc, edgecolor="#1a1a1a", lw=0.8, width=0.58)
    ax2.axhline(0.25, color="#c0392b", ls="--", lw=1.3, label="Screening RMSD threshold (0.25 Å)")
    for b, (_, v, c, ok) in zip(mbars, md_items):
        tag = "< 0.25 Å" if ok else "> 0.25 Å"
        if ok:
            ax2.text(b.get_x() + b.get_width() / 2, v - 0.012, f"{v:.3f} Å\n({tag})",
                     ha="center", va="top", fontsize=7.9, fontweight="bold", color="white")
        else:
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f} Å\n({tag})",
                     ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=c)

    ax2.set_xticks(xm)
    ax2.set_xticklabels([lbl for lbl, _, _, _ in md_items], fontsize=7.8, fontweight="bold")
    ax2.set_ylim(0, 0.44)
    ax2.set_ylabel("300 K (10 ps, 48-at) MACE-MP-0 Mean Atomic RMSD (Å)")
    ax2.set_title(r"B. 300 K MD Survival & 15-Phase Ortho-Atomic $E_{\mathrm{hull}}$ (meV/at)")
    ax2.legend(loc="upper left", frameon=True, fontsize=8.0)
    ax2.grid(axis="y", alpha=0.25)

    fig.suptitle(r"Chemical Trends Across Ambient-Pressure Bilayer and Trilayer Nickelate Oxyfluorides",
                 fontsize=12.0, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = Path("results/phase10_oxyfluoride_family_design_law.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    for fn in (plot1_flex_converged, plot2_anion_tilt_topotactic, plot3_family_design_law):
        print(f"Generated {fn()}")


if __name__ == "__main__":
    main()
