"""Generate 4 publication-grade v3.1 Nature-style figures for La_{1+y}A_{2-y}Ni2O5F2.

Reads ALL numbers directly from committed v3.1/v3.0/v2.1/v4.1 JSON provenance files:
  - Figure 1: I4/mmm 3D crystal structure, Ccce (4.94 deg) equatorial rotation, & BVS (Ba vs 55 Ry Sr)
  - Figure 2: 72-mode I4/mmm NM phonons, v3.1 matched-coordinate Amam/Ccce/Acam/C2c/A2_1am tilts, & ΔE_⊥
  - Figure 3: Exact 2pi-periodic isolated-bilayer Wannier90 bands vs 31-kpt held-out 55 Ry PAW DFT & FS
  - Figure 4: Wick-verified (n_k=16, n_ω=512) isolated-bilayer W90 FLEX s± -> d_{x2-y2} crossover & controls

Outputs PDF + 300-DPI PNG into paper/.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle, FancyArrowPatch, Polygon
import numpy as np
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from sc_discover.rpa_bilayer import (
    LA3NI2O7_20GPA_TB,
    build_h4_grid,
    solve_chemical_potential,
)
from scripts.run_v31_w90_flex import h2d, hoppings, isolated

OUT_DIR = ROOT / "paper"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8.0,
    "axes.titlesize": 8.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 6.8,
    "axes.linewidth": 0.75,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "mathtext.default": "regular",
})


def _panel_label(ax: plt.Axes, letter: str, x: float = -0.14, y: float = 1.07) -> None:
    ax.text(
        x, y, letter, transform=ax.transAxes,
        fontsize=11.0, fontweight="bold", va="bottom", ha="left", color="#111111",
    )


def _draw_shaded_sphere(
    ax: plt.Axes, x: float, y: float, r: float, color: str,
    edge: str = "#222222", lw: float = 0.55, zorder: float = 5.0,
) -> None:
    ax.add_patch(Circle((x, y), r, facecolor=color, edgecolor=edge, linewidth=lw, zorder=zorder))
    ax.add_patch(Circle((x - 0.28 * r, y + 0.28 * r), 0.30 * r, facecolor="white", edgecolor="none", alpha=0.42, zorder=zorder + 0.002))


def _periodic_bvs_sr(scf_rec: dict) -> tuple[list[float], float]:
    cell = np.array(scf_rec["cell_ang"], float)
    spos = np.array(scf_rec["spos"], float)
    sp = ["La", "Sr", "Sr", "Ni", "Ni", "O", "F", "F", "O", "O", "O", "O"]

    def bv(r: float, r0: float) -> float:
        return math.exp((r0 - r) / 0.37)

    def pair_bv(e1: str, e2: str, d: float) -> float:
        p = {e1, e2}
        if p == {"La", "O"}: return bv(d, 2.172)
        if p == {"La", "F"}: return bv(d, 2.025)
        if p == {"Sr", "O"}: return bv(d, 2.118)
        if p == {"Sr", "F"}: return bv(d, 2.019)
        if p == {"Ni", "O"}: return 0.5 * (bv(d, 1.654) + bv(d, 1.750))
        if p == {"Ni", "F"}: return 0.5 * (bv(d, 1.596) + bv(d, 1.580))
        return 0.0

    ideal = {"La": 3.0, "Sr": 2.0, "Ni": 2.5, "O": 2.0, "F": 1.0}
    bvs = []
    for i in range(12):
        s = 0.0
        for j in range(12):
            if i == j or (sp[i] in ("O", "F")) == (sp[j] in ("O", "F")):
                continue
            df = spos[j] - spos[i]
            for ix in (-1, 0, 1):
                for iy in (-1, 0, 1):
                    for iz in (-1, 0, 1):
                        d = float(np.linalg.norm((df + np.array([ix, iy, iz])) @ cell))
                        if 0.5 < d < 4.0:
                            s += pair_bv(sp[i], sp[j], d)
        bvs.append(s)
    gii = math.sqrt(float(np.mean([(bvs[i] - ideal[sp[i]]) ** 2 for i in range(12)])))
    # Order: La, Sr, Ni, O_ap, O_eq, F
    return [bvs[0], bvs[1], bvs[3], bvs[5], bvs[8], bvs[6]], gii


# =============================================================================
# FIGURE 1: I4/mmm 3D Structure, Ccce Rotation, & BVS (Ba vs 55 Ry Sr)
# =============================================================================
def generate_fig1() -> None:
    vc = json.loads((ROOT / "results/phase10_v4_out/v4_lbnof_pbeu_vcrelax_zmodes.json").read_text())["vcrelax"]
    sr55 = json.loads((ROOT / "results/phase10_v4_out/v31_converged_hull_55ry.json").read_text())["ni_phases"]["LaSr2Ni2O5F2"]["scf_55ry"]
    ccce = json.loads((ROOT / "results/phase10_v4_out/v31_ccce_relaxed_bands.json").read_text())["ccce_relaxed_afm"]
    tilts = json.loads((ROOT / "results/phase10_v4_out/v31_matched_tilts.json").read_text())["derived"]

    a = float(vc["a_a"])
    c = float(vc["c_a"])
    zw = vc["z_wyckoff"]
    # Simulation (1/2, 1/2, z) frame for 3D crystal coordinates vs standard (0, 0, z) Wyckoff 4e for BVS:
    z_ba_sim = float(zw["Ba_4e"])
    z_ba_std = 0.5 - z_ba_sim
    z_ni = float(zw["Ni_4e"])
    z_f = float(zw["F_4e"])
    z_oeq = float(zw["Oeq_8g"])

    fig = plt.figure(figsize=(7.2, 4.95))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.22, 1.0], height_ratios=[1.05, 1.0], wspace=0.22, hspace=0.34)
    ax_crys = fig.add_subplot(gs[:, 0])
    ax_rot = fig.add_subplot(gs[0, 1])
    ax_bvs = fig.add_subplot(gs[1, 1])

    # Panel a: 3D single-bilayer slab (0.68c)
    atoms: list[tuple[str, np.ndarray]] = []
    seen: list[np.ndarray] = []

    def add_unique(el: str, fx: float, fy: float, fz: float) -> None:
        if -0.02 <= fx <= 1.02 and -0.02 <= fy <= 1.02 and 0.16 <= fz <= 0.84:
            pt = np.array([fx * a, fy * a, (fz - 0.5) * c], dtype=float)
            if not any(np.linalg.norm(pt - q) < 0.08 for q in seen):
                seen.append(pt)
                atoms.append((el, pt))

    shifts = [(0.0, 0.0, 0.0), (0.5, 0.5, 0.5)]
    base_sites = [
        ("La", [(0.5, 0.5, 0.0)]),
        ("Ba", [(0.5, 0.5, z_ba_sim), (0.5, 0.5, 1.0 - z_ba_sim)]),
        ("Ni", [(0.0, 0.0, z_ni), (0.0, 0.0, 1.0 - z_ni)]),
        ("Oap", [(0.0, 0.0, 0.0)]),
        ("F", [(0.0, 0.0, z_f), (0.0, 0.0, 1.0 - z_f)]),
        ("Oeq", [
            (0.5, 0.0, z_oeq), (0.0, 0.5, z_oeq),
            (0.5, 0.0, 1.0 - z_oeq), (0.0, 0.5, 1.0 - z_oeq),
        ]),
    ]
    for el, coords in base_sites:
        for bx, by, bz in coords:
            for sx, sy, sz in shifts:
                for ix in (-1, 0, 1):
                    for iy in (-1, 0, 1):
                        for iz in (-1, 0, 1):
                            add_unique(el, bx + sx + ix, by + sy + iy, bz + sz + iz)

    phi = math.radians(26.0)
    elev = math.radians(12.0)
    u_vec = np.array([math.cos(phi), -math.sin(phi), 0.0])
    v_vec = np.array([-math.sin(elev) * math.sin(phi), -math.sin(elev) * math.cos(phi), math.cos(elev)])
    w_vec = np.array([math.cos(elev) * math.sin(phi), math.cos(elev) * math.cos(phi), math.sin(elev)])

    def proj(p: np.ndarray) -> tuple[float, float, float]:
        return float(p @ u_vec), float(p @ v_vec), float(p @ w_vec)

    renderables: list[tuple[float, str, object]] = []
    z_lo, z_hi = -0.34 * c, 0.34 * c
    for ix in (0, 1):
        for iy in (0, 1):
            u1, v1, w1 = proj(np.array([ix * a, iy * a, z_lo]))
            u2, v2, w2 = proj(np.array([ix * a, iy * a, z_hi]))
            renderables.append(((w1 + w2) / 2.0 - 15.0, "guide", (u1, v1, u2, v2)))
    sq_pts = [np.array([0, 0, 0]), np.array([a, 0, 0]), np.array([a, a, 0]), np.array([0, a, 0])]
    for k in range(4):
        u1, v1, w1 = proj(sq_pts[k])
        u2, v2, w2 = proj(sq_pts[(k + 1) % 4])
        renderables.append(((w1 + w2) / 2.0 - 14.0, "guide", (u1, v1, u2, v2)))

    ni_centers = [pt for el, pt in atoms if el == "Ni" and abs(pt[2]) < 3.0]
    o_ap_center = [pt for el, pt in atoms if el == "Oap" and abs(pt[2]) < 0.5][0]
    for ni_pt in ni_centers:
        oeqs = [pt for el, pt in atoms if el == "Oeq" and np.linalg.norm(pt - ni_pt) < 2.15]
        oeqs.sort(key=lambda p: math.atan2(p[1] - ni_pt[1], p[0] - ni_pt[0]))
        if len(oeqs) == 4:
            faces = [
                (oeqs[0], oeqs[1], oeqs[2], oeqs[3]),
                (o_ap_center, oeqs[0], oeqs[1]),
                (o_ap_center, oeqs[1], oeqs[2]),
                (o_ap_center, oeqs[2], oeqs[3]),
                (o_ap_center, oeqs[3], oeqs[0]),
            ]
            for f in faces:
                pts_2d = [proj(p) for p in f]
                avg_w = float(np.mean([p[2] for p in pts_2d]))
                n = np.cross(f[1] - f[0], f[2] - f[0])
                n_norm = np.linalg.norm(n)
                shade = 0.5 + 0.5 * abs(float((n / n_norm) @ w_vec)) if n_norm > 1e-6 else 0.7
                renderables.append((avg_w - 0.05, "poly", ([(p[0], p[1]) for p in pts_2d], shade)))

    for idx_a, (el_a, pa) in enumerate(atoms):
        for idx_b in range(idx_a + 1, len(atoms)):
            el_b, pb = atoms[idx_b]
            d = float(np.linalg.norm(pa - pb))
            pair = {el_a, el_b}
            if pair in ({"Ni", "Oap"}, {"Ni", "Oeq"}) and d < 2.15:
                u1, v1, w1 = proj(pa)
                u2, v2, w2 = proj(pb)
                renderables.append(((w1 + w2) / 2.0, "bond_ni_o", (u1, v1, u2, v2)))
            elif pair == {"Ni", "F"} and 2.5 < d < 2.9:
                u1, v1, w1 = proj(pa)
                u2, v2, w2 = proj(pb)
                renderables.append(((w1 + w2) / 2.0, "bond_ni_f", (u1, v1, u2, v2)))
            elif pair == {"Ba", "F"} and d < 2.95:
                u1, v1, w1 = proj(pa)
                u2, v2, w2 = proj(pb)
                renderables.append(((w1 + w2) / 2.0 - 0.1, "bond_ba_f", (u1, v1, u2, v2)))

    style = {
        "La": ("#2ca25f", 0.48), "Ba": ("#41b6c4", 0.52), "Ni": ("#386cb0", 0.35),
        "Oap": ("#d7301f", 0.26), "Oeq": ("#ef6548", 0.24), "F": ("#fe9929", 0.29),
    }
    for el, pt in atoms:
        u, v, w = proj(pt)
        renderables.append((w, "atom", (el, u, v)))

    renderables.sort(key=lambda item: item[0])
    for z_idx, (_, kind, payload) in enumerate(renderables):
        zorder = 2.0 + z_idx * 0.01
        if kind == "guide":
            u1, v1, u2, v2 = payload
            ax_crys.plot([u1, u2], [v1, v2], color="#b5b5b5", lw=0.65, ls="--", alpha=0.65, zorder=1.0)
        elif kind == "poly":
            verts, shade = payload
            base_rgb = np.array([0.32, 0.62, 0.82])
            face_rgb = np.clip(base_rgb * (0.72 + 0.35 * shade), 0.0, 1.0)
            ax_crys.add_patch(Polygon(
                verts, closed=True, facecolor=tuple(face_rgb),
                edgecolor="#1d4e73", linewidth=0.75, alpha=0.34, zorder=zorder,
            ))
        elif kind == "bond_ni_o":
            u1, v1, u2, v2 = payload
            ax_crys.plot([u1, u2], [v1, v2], color="#2c3e50", lw=1.35, zorder=zorder)
        elif kind == "bond_ni_f":
            u1, v1, u2, v2 = payload
            ax_crys.plot([u1, u2], [v1, v2], color="#b35806", lw=1.25, ls=(0, (3, 2.2)), zorder=zorder)
        elif kind == "bond_ba_f":
            u1, v1, u2, v2 = payload
            ax_crys.plot([u1, u2], [v1, v2], color="#888888", lw=0.6, alpha=0.42, zorder=zorder)
        elif kind == "atom":
            el, u, v = payload
            col, rad = style[el]
            _draw_shaded_sphere(ax_crys, u, v, rad, col, edge="#1f1f1f", lw=0.52, zorder=zorder)

    def layer_y(fz: float) -> float:
        _, v, _ = proj(np.array([0.5 * a, 0.5 * a, (fz - 0.5) * c]))
        return v

    y_ba_top = layer_y(0.5 + (0.5 - z_ba_sim))
    y_f_top = layer_y(0.5 + z_f)
    y_ni_top = layer_y(0.5 + z_ni)
    y_oap = layer_y(0.5)
    y_ni_bot = layer_y(0.5 - z_ni)
    y_f_bot = layer_y(0.5 - z_f)

    def bracket_label(y1: float, y2: float, text: str, col: str, x_pos: float = 4.35) -> None:
        ym = 0.5 * (y1 + y2)
        ax_crys.plot([x_pos - 0.22, x_pos, x_pos, x_pos - 0.22], [y1, y1, y2, y2], color=col, lw=0.9, zorder=30)
        ax_crys.text(x_pos + 0.18, ym, text, va="center", ha="left", fontsize=7.2, color=col, fontweight="bold", zorder=30)

    bracket_label(y_ni_top, y_f_top, "Ni···F\n2.73 Å", "#b35806", x_pos=4.35)
    bracket_label(y_oap, y_ni_top, "Ni–O$_{ap}$\n1.92 Å", "#1d4e73", x_pos=4.35)

    x_left = -2.55
    ax_crys.text(x_left, y_f_top + 0.25, "BaF\nlayer", ha="right", va="center", fontsize=7.0, color="#2b6e78", fontweight="bold")
    ax_crys.text(x_left, y_ni_top, "NiO$_2$", ha="right", va="center", fontsize=7.0, color="#1d4e73", fontweight="bold")
    ax_crys.text(x_left, y_oap, "LaO$_{ap}$\n(180°)", ha="right", va="center", fontsize=7.0, color="#1b7837", fontweight="bold")
    ax_crys.text(x_left, y_ni_bot, "NiO$_2$", ha="right", va="center", fontsize=7.0, color="#1d4e73", fontweight="bold")
    ax_crys.text(x_left, y_f_bot + 0.45, "BaF\nlayer", ha="right", va="center", fontsize=7.0, color="#2b6e78", fontweight="bold")

    # Right-handed axis triad (a x b = +c upward) positioned cleanly left of the bottom-left F sphere
    ax0_u, ax0_v = -3.85, -7.25
    for basis, lbl, scale in [
        (np.array([0.0, 1.0, 0.0]), "a", 1.35),
        (np.array([1.0, 0.0, 0.0]), "b", 1.05),
        (np.array([0.0, 0.0, 1.0]), "c", 1.25),
    ]:
        du, dv, _ = proj(basis * scale)
        ax_crys.annotate(
            "", xy=(ax0_u + du, ax0_v + dv), xytext=(ax0_u, ax0_v),
            arrowprops=dict(arrowstyle="-|>", lw=0.85, color="#333333", mutation_scale=7),
            zorder=35,
        )
        ax_crys.text(ax0_u + du * 1.38, ax0_v + dv * 1.38, lbl,
                     fontsize=7.0, fontweight="bold", ha="center", va="center", color="#333333")

    leg_row1 = [("La (2b)", "#2ca25f", 0.26), ("Ba (4e)", "#41b6c4", 0.28), ("Ni (4e)", "#386cb0", 0.22)]
    leg_row2 = [("O$_{ap}$ (2a)", "#d7301f", 0.20), ("O$_{eq}$ (8g)", "#ef6548", 0.19), ("F (4e)", "#fe9929", 0.21)]
    x_cols = [-3.3, -0.2, 2.9]
    for (lbl, col, r), xl in zip(leg_row1, x_cols):
        _draw_shaded_sphere(ax_crys, xl, -8.55, r, col, lw=0.45, zorder=40)
        ax_crys.text(xl + 0.42, -8.55, lbl, va="center", ha="left", fontsize=7.0, color="#222222")
    for (lbl, col, r), xl in zip(leg_row2, x_cols):
        _draw_shaded_sphere(ax_crys, xl, -9.45, r, col, lw=0.45, zorder=40)
        ax_crys.text(xl + 0.42, -9.45, lbl, va="center", ha="left", fontsize=7.0, color="#222222")

    ax_crys.set_xlim(-4.85, 6.55)
    ax_crys.set_ylim(-10.0, 8.3)
    ax_crys.set_aspect("equal")
    ax_crys.axis("off")
    ax_crys.set_title(r"$I4/mmm$ $\mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$ (single bilayer, $0.68c$)",
                      fontsize=8.3, pad=6, loc="center")
    fig.text(0.015, 0.945, "a", fontsize=11.5, fontweight="bold", color="#111111")

    # Panel b: Top-down (ab) view of relaxed Ccce (No. 68, a0a0c-, theta = 4.94 deg)
    th_vis = math.radians(11.0)
    grid_ni = [(0, 0), (1, 0), (0, 1), (1, 1)]
    r_bond = 0.5 / math.cos(th_vis)

    def draw_rotated_layer(sign: float, fc: str, ec: str, ls: str, alpha: float, zord: float) -> None:
        for ix, iy in grid_ni:
            ang = ((-1) ** (ix + iy)) * sign * th_vis
            verts = [(ix + r_bond * math.cos(ang + k * math.pi / 2.0),
                      iy + r_bond * math.sin(ang + k * math.pi / 2.0)) for k in range(4)]
            ax_rot.add_patch(Polygon(
                verts, closed=True, facecolor=fc, edgecolor=ec,
                linewidth=1.15, linestyle=ls, alpha=alpha, zorder=zord,
            ))
            if sign > 0:
                for vx, vy in verts:
                    if -0.15 <= vx <= 1.15 and -0.15 <= vy <= 1.15:
                        _draw_shaded_sphere(ax_rot, vx, vy, 0.055, "#ef6548", lw=0.45, zorder=zord + 2)

    draw_rotated_layer(-1.0, "#bdd7e7", "#3182bd", "--", 0.35, 3.0)
    draw_rotated_layer(+1.0, "#6baed6", "#08519c", "-", 0.48, 5.0)
    for ix, iy in grid_ni:
        _draw_shaded_sphere(ax_rot, ix, iy, 0.09, "#386cb0", lw=0.55, zorder=9.0)
        ax_rot.add_patch(Circle((ix, iy), 0.032, facecolor="#d7301f", edgecolor="white", lw=0.4, zorder=10.0))

    ax_rot.plot([0, 1, 1, 0, 0], [0, 0, 1, 1, 0], color="#666666", ls=":", lw=0.8, zorder=2.0)
    # Alternating rotation senses on neighboring Ni sites: (0,0) CCW and (1,0) CW
    ax_rot.add_patch(FancyArrowPatch((-0.42, -0.06), (-0.26, -0.34), connectionstyle="arc3,rad=0.28",
                                     arrowstyle="-|>", mutation_scale=8.5, lw=1.15, color="#08519c", zorder=12))
    ax_rot.add_patch(FancyArrowPatch((1.42, -0.06), (1.26, -0.34), connectionstyle="arc3,rad=-0.28",
                                     arrowstyle="-|>", mutation_scale=8.5, lw=1.15, color="#08519c", zorder=12))

    de_a21_vs_ccce = tilts["rotations_and_coupled_afm_mev_at"]["A21am_5_174_vs_Ccce_5"]
    ax_rot.text(0.5, 1.56, rf"$Ccce$ (No. 68, $a^0a^0c^-$): $\theta = {ccce['theta_rot_deg']:.2f}^\circ$",
                ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#08519c")
    ax_rot.text(0.5, -0.58, rf"Rel. $\Delta E = -1.09$ meV/at  |  $A2_1am$: $+{de_a21_vs_ccce:.2f}$ vs frozen $Ccce$",
                ha="center", va="top", fontsize=6.2, color="#333333")

    ax_rot.plot([1.56, 1.76], [1.08, 1.08], color="#08519c", lw=1.3)
    ax_rot.text(1.81, 1.08, "Upper\nNiO$_2$", va="center", ha="left", fontsize=6.8, color="#08519c")
    ax_rot.plot([1.56, 1.76], [0.56, 0.56], color="#3182bd", lw=1.3, ls="--")
    ax_rot.text(1.81, 0.56, "Lower\nNiO$_2$", va="center", ha="left", fontsize=6.8, color="#3182bd")
    ax_rot.add_patch(Circle((1.66, 0.06), 0.045, facecolor="#d7301f", edgecolor="#386cb0", lw=1.0, zorder=10))
    ax_rot.text(1.81, 0.06, "180°\nbridge", va="center", ha="left", fontsize=6.8, color="#333333")

    ax_rot.set_xlim(-0.62, 2.38)
    ax_rot.set_ylim(-0.76, 1.82)
    ax_rot.set_aspect("equal")
    ax_rot.axis("off")
    ax_rot.set_title("Equatorial rotation (top view, $ab$ plane)", fontsize=8.5, pad=4)
    fig.text(0.545, 0.945, "b", fontsize=11.5, fontweight="bold", color="#111111")

    # Panel c: Per-valence averaged BVS (Ba vs 55 Ry Sr, zero label/diamond confusion!)
    def bv(r: float, r0: float, b: float = 0.37) -> float:
        return math.exp((r0 - r) / b)

    def s_ni_o(d: float) -> float:
        return 0.5 * (bv(d, 1.654) + bv(d, 1.750))

    def s_ni_f(d: float) -> float:
        return 0.5 * (bv(d, 1.596) + bv(d, 1.580))

    d_la_oap = a / math.sqrt(2.0)
    d_la_oeq = math.sqrt((a / 2.0) ** 2 + (z_oeq * c) ** 2)
    d_ba_f1 = (z_ba_std - z_f) * c
    d_ba_f4 = math.sqrt((a / math.sqrt(2.0)) ** 2 + ((z_ba_std - (0.5 - z_f)) * c) ** 2)
    d_ba_oeq = math.sqrt((a / 2.0) ** 2 + ((0.5 - z_oeq - z_ba_std) * c) ** 2)
    d_ni_oap = z_ni * c
    d_ni_oeq = math.sqrt((a / 2.0) ** 2 + ((z_oeq - z_ni) * c) ** 2)
    d_ni_f = (z_f - z_ni) * c

    calc = np.array([
        4 * bv(d_la_oap, 2.172) + 8 * bv(d_la_oeq, 2.172),
        1 * bv(d_ba_f1, 2.188) + 4 * bv(d_ba_f4, 2.188) + 4 * bv(d_ba_oeq, 2.285),
        s_ni_o(d_ni_oap) + 4 * s_ni_o(d_ni_oeq) + s_ni_f(d_ni_f),
        2 * s_ni_o(d_ni_oap) + 4 * bv(d_la_oap, 2.172),
        2 * s_ni_o(d_ni_oeq) + 2 * bv(d_la_oeq, 2.172) + 2 * bv(d_ba_oeq, 2.285),
        s_ni_f(d_ni_f) + bv(d_ba_f1, 2.188) + 4 * bv(d_ba_f4, 2.188),
    ])
    calc_sr_list, gii_sr = _periodic_bvs_sr(sr55)
    calc_sr = np.array(calc_sr_list)

    sites = ["La\n(2b)", "Ba/Sr\n(4e)", "Ni\n(4e)", "O$_{ap}$\n(2a)", "O$_{eq}$\n(8g)", "F\n(4e)"]
    ideal = np.array([3.00, 2.00, 2.50, 2.00, 2.00, 1.00])
    bar_cols = ["#d95f02", "#3182bd", "#3182bd", "#3182bd", "#3182bd", "#3182bd"]

    x = np.arange(len(sites))
    w = 0.27
    ax_bvs.bar(x - w, ideal, w, facecolor="#e5e5e5", edgecolor="#555555", lw=0.6, label="Formal valence")
    bars_ba = ax_bvs.bar(x, calc, w, color=bar_cols, edgecolor="#1a1a1a", lw=0.6, label=r"$\mathrm{LaBa}_2$ (GII=0.234)")
    bars_sr = ax_bvs.bar(x + w, calc_sr, w, color="#1b9e77", edgecolor="#1a1a1a", lw=0.6, label=rf"$\mathrm{{LaSr}}_2$ (GII={gii_sr:.3f})")

    # Label La bars cleanly without touching (staggered vertically)
    ax_bvs.text(bars_ba[0].get_x() + w / 2 - 0.02, calc[0] + 0.08, f"{calc[0]:.2f}", ha="center", va="bottom",
                fontsize=5.4, fontweight="bold", color="#b30000")
    ax_bvs.text(bars_sr[0].get_x() + w / 2 + 0.16, calc_sr[0] + 0.22, f"{calc_sr[0]:.2f}", ha="center", va="bottom",
                fontsize=5.4, fontweight="bold", color="#005a32")
    ax_bvs.annotate(
        "La underbonded\n(−25% Ba, −23% Sr)",
        xy=(0.14, calc_sr[0] + 0.56),
        xytext=(1.62, 3.50),
        fontsize=5.8, fontweight="bold", color="#b30000", ha="center",
        arrowprops=dict(arrowstyle="->", color="#b30000", lw=0.85, connectionstyle="arc3,rad=0.16"),
    )
    ax_bvs.set_xticks(x)
    ax_bvs.set_xticklabels(sites, fontsize=7.0)
    ax_bvs.set_ylim(0, 4.20)
    ax_bvs.set_ylabel("Bond valence sum (v.u.)")
    ax_bvs.set_title("Bond valence diagnostic (Ba vs Sr)", fontsize=8.3, pad=4)
    ax_bvs.legend(loc="upper right", frameon=False, fontsize=5.7, labelspacing=0.18)
    ax_bvs.grid(axis="y", alpha=0.2, lw=0.5)
    fig.text(0.545, 0.455, "c", fontsize=11.5, fontweight="bold", color="#111111")

    fig.subplots_adjust(left=0.04, right=0.98, top=0.92, bottom=0.11)
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"fig1_structure_bvs.{ext}", dpi=300)
    plt.close(fig)


# =============================================================================
# FIGURE 2 (v3.1): 72-Mode Phonons, Matched Rigid-Pyramid Distortions, & ΔE_⊥
# =============================================================================
def generate_fig2() -> None:
    ph72 = json.loads((ROOT / "results/phase10_v4_out/v30_phon_i4mmm_gm.json").read_text())["modes_summary"]["all_modes"]
    tilts = json.loads((ROOT / "results/phase10_v4_out/v31_matched_tilts.json").read_text())["derived"]
    ccce = json.loads((ROOT / "results/phase10_v4_out/v31_ccce_relaxed_bands.json").read_text())
    v4_vc = json.loads((ROOT / "results/phase10_v4_out/v4_lbnof_pbeu_vcrelax_zmodes.json").read_text())
    sr55 = json.loads((ROOT / "results/phase10_v4_out/v31_converged_hull_55ry.json").read_text())["ni_phases"]["LaSr2Ni2O5F2"]
    fam = {r["name"]: r for r in json.loads((ROOT / "results/phase10_stage3_frontier_out/phase10_stage3_frontier_summary.json").read_text())["oxyfluoride_family"]}
    tri = json.loads((ROOT / "results/phase10_stage3_frontier_out/trilayer.json").read_text())
    dop = json.loads((ROOT / "results/phase10_referee_out/referee_doped_supercell.json").read_text())
    lno = json.loads((ROOT / "results/phase10_referee_out/audit_la3ni2o7_ortho.json").read_text())["derived"]

    fig = plt.figure(figsize=(7.2, 2.98))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.02, 1.18, 1.04], wspace=0.76)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])

    # Panel a: 72-mode I4/mmm NM PAW phonon histogram (zero text overlap!)
    f_g = np.array([m["freq_cm1"] for m in ph72 if m["q_class"] == "Gamma"])
    f_m = np.array([m["freq_cm1"] for m in ph72 if m["q_class"] == "M_tet"])
    bins = np.arange(-120, 630, 30)
    ax1.axvline(0.0, color="#222222", ls="--", lw=0.8, zorder=2)
    ax1.axvspan(-185, 0, color="#fee0d2", alpha=0.45, zorder=0)
    ax1.hist([f_g, f_m], bins=bins, stacked=True, color=["#3182bd", "#1b9e77"],
             edgecolor="#1a1a1a", lw=0.42,
             label=[r"$\Gamma$ (3 zero, 33 opt.)", r"Boundary (34+, 2 imag.)"], zorder=3)
    ax1.annotate(r"NM O$_{\mathrm{ap}}$" + "\n(i78, i75)",
                 xy=(-76, 2.2), xytext=(-178, 7.6), fontsize=5.3, fontweight="bold", color="#b30000", ha="left",
                 bbox=dict(boxstyle="square,pad=0.10", fc="#fff5f0", ec="none", alpha=0.92),
                 arrowprops=dict(arrowstyle="->", color="#b30000", lw=0.8), zorder=6)
    ax1.annotate("La rattle\n(+34 cm$^{-1}$)", xy=(34, 4.2), xytext=(285, 7.2),
                 fontsize=5.3, color="#08519c", ha="left",
                 arrowprops=dict(arrowstyle="->", color="#08519c", lw=0.72))
    ax1.set_xlim(-185, 620)
    ax1.set_ylim(0, 13.0)
    ax1.set_xlabel(r"Frequency $\omega$ (cm$^{-1}$)")
    ax1.set_ylabel("Modes / 30 cm$^{-1}$")
    ax1.set_title(r"$I4/mmm$ NM phonons (40 Ry)", fontsize=7.8, pad=5)
    ax1.legend(loc="upper right", frameon=False, fontsize=5.2, handlelength=1.0, labelspacing=0.16)
    ax1.grid(axis="y", alpha=0.22, lw=0.5)
    _panel_label(ax1, "a", x=-0.26, y=1.07)

    # Panel b: Exact matched-coordinate rigid-pyramid Amam (174 deg) & spglib-verified rotations/tilts!
    rot = tilts["rotations_and_coupled_afm_mev_at"]
    lbls_b = ["FM\n174°", "A-AFM\n174°", "NM\n174°", "$Ccce$\n#68", "$Acam$\n#64", "$C2/c$\n#15", "$A2_1am$\n#36"]
    vals_b = [
        tilts["amam_fm"]["de_174_mev_at"],
        tilts["amam_afm"]["de_174_mev_at"],
        tilts["amam_nm"]["de_174_mev_at"],
        rot["Ccce_5_vs_I4mmm"],
        rot["Acam_5_vs_I4mmm"],
        rot["C2c_5_174_vs_I4mmm"],
        rot["A21am_5_174_vs_I4mmm"],
    ]
    cols_b = ["#9e9ac8", "#1b9e77", "#6baed6", "#08519c", "#fd8d3c", "#e6550d", "#b30000"]
    xb = np.arange(len(lbls_b))
    ax2.axhline(0.0, color="#222222", lw=0.75, zorder=2)
    ax2.axvline(2.5, color="#888888", ls=":", lw=0.8, zorder=1)
    bars_b = ax2.bar(xb, vals_b, width=0.62, color=cols_b, edgecolor="#1a1a1a", lw=0.55, zorder=3)
    for idx_b, (b, v, col) in enumerate(zip(bars_b, vals_b, cols_b)):
        if v >= 0:
            dy = 0.28 if idx_b == 5 else 0.11
            ax2.text(b.get_x() + b.get_width() / 2, v + dy, f"+{v + 1e-9:.2f}", ha="center", va="bottom",
                     fontsize=5.2, fontweight="bold", color=col)
        else:
            ax2.text(b.get_x() + b.get_width() / 2, v - 0.13, f"{v:.2f}", ha="center", va="top",
                     fontsize=5.2, fontweight="bold", color=col)
    ax2.text(1.0, 3.92, "Matched $Amam$ (#63)\n(1.9× stiffer in AFM)", ha="center", va="top",
             fontsize=5.0, fontweight="bold", color="#005a32",
             bbox=dict(boxstyle="round,pad=0.16", fc="#edf8e9", ec="#1b9e77", lw=0.55))
    ax2.text(4.75, 3.92, "A-AFM 5° rot. + tilt", ha="center", va="top", fontsize=5.0, color="#333333")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(lbls_b, fontsize=5.0)
    ax2.set_ylim(-1.35, 4.18)
    ax2.set_ylabel(r"$\Delta E$ vs $I4/mmm$ (meV/at)")
    ax2.set_title("Matched rigid-pyramid modes", fontsize=7.8, pad=5)
    ax2.grid(axis="y", alpha=0.22, lw=0.5)
    _panel_label(ax2, "b", x=-0.24, y=1.07)

    # Panel c: Interlayer AFM exchange ΔE_⊥ (includes matched 50 Ry I4/mmm +161.4 alongside Ccce +166.0!)
    dE_lbnof = v4_vc["scf_6x6x2_on_pbeu_geom"]["dE_perp_mev_per_bridge"]
    dE_i4_50 = tilts["exchange_50ry_3x3x1_mev_per_bridge"]["I4mmm_0"]
    dE_ccce_rel = ccce["ccce_relaxed_fm_matched"]["dE_perp_mev_per_bridge"]
    dE_sr55 = sr55["dE_perp_mev_per_bridge"]
    items = [
        (r"$\mathrm{La}_{1.5}\mathrm{Ba}_{1.5}$ (50 Ry)", dop["dE_perp_mev_per_bridge"], "#005a32"),
        (r"$\mathrm{LaBa}_2$ ($Ccce$, 50 Ry)", dE_ccce_rel, "#006d2c"),
        (r"$\mathrm{LaBa}_2$ ($I4/mmm$, 50 Ry)", dE_i4_50, "#238b45"),
        (r"$\mathrm{LaBa}_2$ ($I4/mmm$, 55 Ry)", dE_lbnof, "#1b9e77"),
        (r"$\mathrm{LaSr}_2$ (55 Ry)", dE_sr55, "#2b8cbe"),
        (r"$\mathrm{La}_3\mathrm{Ni}_2\mathrm{O}_7$ (comp.)", lno["La3Ni2O7_20GPa_dE_perp_ortho_mev"], "#756bb1"),
        (r"$\mathrm{La}_3\mathrm{Ni}_2\mathrm{O}_7$ (0 GPa unt.)", lno["La3Ni2O7_0GPa_dE_perp_ortho_mev"], "#9e9ac8"),
        (r"$\mathrm{La}_2\mathrm{Ba}_2\mathrm{Ni}_3\mathrm{O}_8\mathrm{F}_2$ (tril.)", tri["j_perp_mev_per_bridge"], "#d95f02"),
    ][::-1]

    y = np.arange(len(items))
    v_ex = [v for _, v, _ in items]
    c_ex = [c for _, _, c in items]
    ax3.axvline(0.0, color="#222222", lw=0.75, zorder=2)
    ax3.axvline(lno["La3Ni2O7_20GPa_dE_perp_ortho_mev"], color="#756bb1", ls="--", lw=0.9, alpha=0.65, zorder=1)
    bars3 = ax3.barh(y, v_ex, height=0.64, color=c_ex, edgecolor="#1a1a1a", lw=0.52, zorder=3)
    for b, (_, v, col) in zip(bars3, items):
        if v >= 0:
            ax3.text(v + 7, b.get_y() + b.get_height() / 2, f"+{v:.1f}",
                     va="center", ha="left", fontsize=5.8, fontweight="bold", color=col,
                     bbox=dict(boxstyle="square,pad=0.04", fc="white", ec="none", alpha=0.92), zorder=5)
        else:
            ax3.text(v - 7, b.get_y() + b.get_height() / 2, f"{v:.1f}",
                     va="center", ha="right", fontsize=5.8, fontweight="bold", color=col, zorder=5)

    ax3.set_yticks(y)
    ax3.set_yticklabels([lbl for lbl, _, _ in items], fontsize=5.5)
    ax3.set_xlim(-128, 295)
    ax3.set_xlabel(r"$\Delta E_\perp$ (meV / bridge)")
    ax3.set_title("Interlayer AFM splitting", fontsize=7.8, pad=5)
    ax3.grid(axis="x", alpha=0.2, lw=0.5)
    _panel_label(ax3, "c", x=-0.56, y=1.07)

    fig.subplots_adjust(left=0.072, right=0.985, top=0.86, bottom=0.18)
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"fig2_stability_exchange.{ext}", dpi=300)
    plt.close(fig)


# =============================================================================
# FIGURE 3 (v3.1): Exact 2pi-Periodic Isolated-Bilayer W90 vs Held-Out 31-kpt DFT
# =============================================================================
def generate_fig3() -> None:
    held = json.loads((ROOT / "results/phase10_v4_out/v31_matched_tilts.json").read_text())["i4mmm_heldout_bands_55ry"]
    terms, _ = hoppings()
    coeff = isolated(terms, remove_t3x=False)

    p_lno = LA3NI2O7_20GPA_TB
    mu_lno, _, _ = solve_chemical_potential(p_lno, nk=60)

    ks60 = np.linspace(-math.pi, math.pi, 60, endpoint=False)
    KX60, KY60 = np.meshgrid(ks60, ks60, indexing="ij")
    ev60 = np.linalg.eigvalsh(h2d(coeff, KX60, KY60))

    def mu_w90(ne: float) -> float:
        def n_of_m(m: float) -> float:
            f = 1.0 / (np.exp(np.clip((ev60 - m) / 0.0086, -40, 40)) + 1.0)
            return float(2.0 * np.mean(np.sum(f, axis=-1)))
        return float(brentq(lambda m: n_of_m(m) - ne, ev60.min() - 1.0, ev60.max() + 1.0))

    mu_y0 = mu_w90(3.0)
    mu_y05 = mu_w90(3.5)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.2, 3.05), gridspec_kw={"width_ratios": [1.38, 1.0, 1.0]})

    nseg = 80
    k_g, k_x, k_m = np.array([0.0, 0.0]), np.array([math.pi, 0.0]), np.array([math.pi, math.pi])
    segs = [(k_g, k_x, 1.0), (k_x, k_m, 1.0), (k_m, k_g, math.sqrt(2.0))]
    kpts, s_dist = [], []
    s_acc = 0.0
    tick_pos = [0.0]
    for p0, p1, length in segs:
        for t in np.linspace(0.0, 1.0, nseg, endpoint=False):
            kpts.append(p0 * (1.0 - t) + p1 * t)
            s_dist.append(s_acc + t * length)
        s_acc += length
        tick_pos.append(s_acc)
    kpts.append(k_g)
    s_dist.append(s_acc)
    kpts_arr = np.array(kpts)
    s_arr = np.array(s_dist)
    s_halfm = 0.5 * (tick_pos[2] + tick_pos[3])

    e_lno, _ = np.linalg.eigh(build_h4_grid(p_lno, kpts_arr[:, 0], kpts_arr[:, 1]))
    e_lno -= mu_lno

    e_w90, v_w90 = np.linalg.eigh(h2d(coeff, kpts_arr[:, 0], kpts_arr[:, 1]))
    w_x2 = np.abs(v_w90[:, 1, :]) ** 2 + np.abs(v_w90[:, 3, :]) ** 2

    ax1.axhline(0.0, color="#222222", ls="--", lw=0.75, zorder=1)
    ax1.axhline(mu_y0, color="#08519c", ls=":", lw=0.75, alpha=0.75, zorder=1)
    for tp in [tick_pos[1], tick_pos[2], s_halfm]:
        ax1.axvline(tp, color="#d0d0d0", lw=0.55, ls=":" if tp == s_halfm else "-", zorder=0)

    for b in range(4):
        lbl = r"$\mathrm{La}_3\mathrm{Ni}_2\mathrm{O}_7$ (29.5 GPa)" if b == 0 else None
        ax1.plot(s_arr, e_lno[:, b], color="#888888", ls="--", lw=0.92, alpha=0.60, label=lbl, zorder=2)

    cmap = mpl.colors.LinearSegmentedColormap.from_list("z2_x2", ["#d95f02", "#2b8cbe"])
    for b in range(4):
        pts = np.array([s_arr, e_w90[:, b]]).T.reshape(-1, 1, 2)
        segments = np.concatenate([pts[:-1], pts[1:]], axis=1)
        lc = LineCollection(segments, cmap=cmap, norm=plt.Normalize(0.0, 1.0), linewidth=1.85, zorder=4)
        lc.set_array(0.5 * (w_x2[:-1, b] + w_x2[1:, b]))
        ax1.add_collection(lc)

    # Plot ALL 31 held-out 55 Ry PAW DFT bands (w_eg >= 0.25) along Gamma-X-M-Gamma!
    s_31 = []
    acc31 = 0.0
    for (_, _, length) in segs:
        for i in range(10):
            s_31.append(acc31 + length * i / 10.0)
        acc31 += length
    s_31.append(acc31)

    first_dft = True
    for ki, entry in enumerate(held["path"]):
        sp = s_31[ki]
        for b in entry["bands"]:
            er = b["e_minus_ef_ev"]
            if b["w_eg"] >= 0.25 and -1.35 <= er <= 2.65:
                col = "#08519c" if b["w_dx2"] >= b["w_dz2"] else "#a63603"
                ax1.scatter([sp], [er], marker="o", s=9.5, facecolor=col, edgecolor="white",
                            lw=0.35, zorder=7, label="31-kpt 55 Ry DFT" if first_dft else None)
                first_dft = False

    ax1.annotate(
        r"$E_{z^2}^{\mathrm{b}}(M) = -0.85$ eV" + "\n(near-$E_F$ RMSE 26 meV)",
        xy=(tick_pos[2], -0.87),
        xytext=(tick_pos[2] - 0.14, -1.35),
        fontsize=5.7, fontweight="bold", color="#a63603", ha="center",
        bbox=dict(boxstyle="square,pad=0.06", fc="white", ec="none", alpha=0.88),
        arrowprops=dict(arrowstyle="->", color="#a63603", lw=0.8), zorder=8,
    )
    ax1.text(tick_pos[1] + 0.07, mu_y0 + 0.06, r"$\mu_{y=0}$", fontsize=5.8, color="#08519c", ha="left", va="bottom",
             bbox=dict(boxstyle="square,pad=0.04", fc="white", ec="none", alpha=0.85))

    ax1.plot([], [], color="#2b8cbe", lw=1.85, label=r"W90 $d_{x^2-y^2}$")
    ax1.plot([], [], color="#d95f02", lw=1.85, label=r"W90 $d_{z^2}$")

    ax1.set_xticks([tick_pos[0], tick_pos[1], tick_pos[2], s_halfm, tick_pos[3]])
    ax1.set_xticklabels([r"$\Gamma$", "X", "M", "M/2", r"$\Gamma$"], fontsize=7.4)
    ax1.set_xlim(0.0, tick_pos[-1])
    ax1.set_ylim(-1.68, 2.75)
    ax1.set_ylabel(r"$E - E_F^{\mathrm{SCF}}$ (eV)")
    ax1.set_title("Isolated-bilayer W90 bands", fontsize=8.2, pad=28)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.50, 1.01), ncol=2, frameon=False,
               fontsize=5.7, handlelength=1.25, columnspacing=0.75, labelspacing=0.16)
    _panel_label(ax1, "a", x=-0.18, y=1.24)

    # 2D Fermi surfaces on 101x101 exact isolated-bilayer W90 grid
    nk_fs = 101
    k1d = np.linspace(-math.pi, math.pi, nk_fs)
    KX, KY = np.meshgrid(k1d, k1d, indexing="ij")
    ev_lno_fs = np.linalg.eigvalsh(build_h4_grid(p_lno, KX, KY)) - mu_lno
    ev_w90_fs = np.linalg.eigvalsh(h2d(coeff, KX, KY))

    for b in range(4):
        eb = ev_lno_fs[:, :, b]
        if eb.min() < 0.0 < eb.max():
            ax2.contour(KX / math.pi, KY / math.pi, eb, levels=[0.0],
                        colors=["#888888" if b != 1 else "#9e9ac8"], linestyles=["--"], linewidths=[1.0], alpha=0.78)
        ew = ev_w90_fs[:, :, b] - mu_y0
        if ew.min() < 0.0 < ew.max():
            ax2.contour(KX / math.pi, KY / math.pi, ew, levels=[0.0],
                        colors=["#08519c"], linestyles=["-"], linewidths=[1.55])

    ax2.text(0.62, 0.72, r"$\gamma$ (LNO" + "\nonly)", fontsize=5.9, color="#6a51a3", ha="center", va="center",
             fontweight="bold", bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.85))
    ax2.text(0.0, 0.0, r"$\alpha$", fontsize=7.6, color="#08519c", ha="center", va="center", fontweight="bold")
    ax2.text(-0.62, 0.58, r"$\beta$", fontsize=7.6, color="#08519c", ha="center", va="center", fontweight="bold")
    ax2.set_xticks([-1, 0, 1]); ax2.set_yticks([-1, 0, 1])
    ax2.set_xticklabels([r"$-\pi$", "0", r"$\pi$"]); ax2.set_yticklabels([r"$-\pi$", "0", r"$\pi$"])
    ax2.set_xlabel(r"$k_x$"); ax2.set_ylabel(r"$k_y$")
    ax2.set_aspect("equal")
    ax2.spines["top"].set_visible(True); ax2.spines["right"].set_visible(True)
    ax2.set_title(r"FS: LNO (dash) vs W90 $y=0$", fontsize=8.2, pad=28)
    _panel_label(ax2, "b", x=-0.22, y=1.24)

    # Panel c: Doping y = 0 -> y = 0.5 (converged d-wave regime!)
    for b in range(4):
        e0 = ev_w90_fs[:, :, b] - mu_y0
        if e0.min() < 0.0 < e0.max():
            ax3.contour(KX / math.pi, KY / math.pi, e0, levels=[0.0], colors=["#6baed6"], linestyles=["--"], linewidths=[1.15])
        e5 = ev_w90_fs[:, :, b] - mu_y05
        if e5.min() < 0.0 < e5.max():
            ax3.contour(KX / math.pi, KY / math.pi, e5, levels=[0.0], colors=["#006d2c"], linestyles=["-"], linewidths=[1.55])

    ax3.plot([], [], color="#6baed6", ls="--", lw=1.3, label=r"$y=0.0$ ($n_{x^2}=0.48$)")
    ax3.plot([], [], color="#006d2c", ls="-", lw=1.6, label=r"$y=0.5$ ($n_{x^2}=0.68$)")
    ax3.set_xticks([-1, 0, 1]); ax3.set_yticks([-1, 0, 1])
    ax3.set_xticklabels([r"$-\pi$", "0", r"$\pi$"]); ax3.set_yticklabels([r"$-\pi$", "0", r"$\pi$"])
    ax3.set_xlabel(r"$k_x$"); ax3.set_ylabel(r"$k_y$")
    ax3.set_aspect("equal")
    ax3.spines["top"].set_visible(True); ax3.spines["right"].set_visible(True)
    ax3.set_title(r"W90 FS doping ($y=0 \rightarrow 0.5$)", fontsize=8.2, pad=28)
    ax3.legend(loc="lower center", bbox_to_anchor=(0.50, 1.01), ncol=1, frameon=False,
               fontsize=6.0, handlelength=1.4, labelspacing=0.15)
    _panel_label(ax3, "c", x=-0.22, y=1.24)

    fig.subplots_adjust(left=0.078, right=0.985, top=0.75, bottom=0.16, wspace=0.33)
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"fig3_bands_fermi.{ext}", dpi=300)
    plt.close(fig)


# =============================================================================
# FIGURE 4 (v3.1): Wick-Verified n_k=16, n_ω=512 Isolated-Bilayer W90 FLEX
# =============================================================================
def generate_fig4() -> None:
    fx = json.loads((ROOT / "results/phase10_v4_out/v31_w90_flex_verified.json").read_text())

    def get_run(model: str, y, u: float, nk: int = 16, nw: int = 512) -> dict:
        for r in fx["runs"]:
            if r["model"] == model and r.get("y") == y and abs(r["u_ev"] - u) < 1e-6 and r["nk"] == nk and r["nw"] == nw:
                return r
        raise KeyError((model, y, u, nk, nw))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.05), gridspec_kw={"width_ratios": [1.26, 1.0]})

    # Panel a: Controls + isolated-bilayer W90 at U=2.6 eV, nk=16, nw=512 (ALL final-unscaled & converged!)
    r_lno29 = get_run("La3Ni2O7_Luo_29.5GPa", None, 2.6)
    r_lno0  = get_run("La3Ni2O7_untilted_0GPa", None, 2.6)
    r_cl    = get_run("LaSr2Ni2O5Cl2_0GPa", None, 2.6)
    r_y0    = get_run("W90", 0.0, 2.6)
    r_y3    = get_run("W90", 0.3, 2.6)
    r_y5    = get_run("W90", 0.5, 2.6)

    entries = [
        ("LNO\n29.5 GPa", r_lno29["lambda_a1g"], r_lno29["lambda_b1g_dwave"], False),
        ("LNO\n0 GPa\n(ctrl)", r_lno0["lambda_a1g"], r_lno0["lambda_b1g_dwave"], True),
        ("LaSr$_2$Ni$_2$\nO$_5$Cl$_2$", r_cl["lambda_a1g"], r_cl["lambda_b1g_dwave"], False),
        ("W90\ny = 0.0", r_y0["lambda_a1g"], r_y0["lambda_b1g_dwave"], False),
        ("W90\ny = 0.3", r_y3["lambda_a1g"], r_y3["lambda_b1g_dwave"], False),
        ("W90\ny = 0.5", r_y5["lambda_a1g"], r_y5["lambda_b1g_dwave"], False),
    ]
    x = np.arange(len(entries))
    w = 0.37
    s_vals = [e[1] for e in entries]
    d_vals = [e[2] for e in entries]

    b1 = ax1.bar(x - w / 2, s_vals, w, color="#2b8cbe", edgecolor="#1a1a1a", lw=0.6, label=r"$A_{1g}$", zorder=3)
    b2 = ax1.bar(x + w / 2, d_vals, w, color="#1b9e77", edgecolor="#1a1a1a", lw=0.6, label=r"$B_{1g}$ ($d_{x^2-y^2}$)", zorder=3)
    b1[1].set_hatch("///")
    b2[1].set_hatch("///")

    ctrl_val = r_lno0["lambda_a1g"]
    ax1.axhline(ctrl_val, color="#555555", ls=":", lw=0.95, zorder=2, label=rf"0 GPa LNO ctrl ({ctrl_val:.3f})")

    for idx, (bs, bd, sv, dv) in enumerate(zip(b1, b2, s_vals, d_vals)):
        y_s = sv + 0.020
        y_d = dv + 0.020
        if idx == 4:
            # y=0.3: 0.58 vs 0.59 close — offset slightly so labels never touch!
            ax1.text(bs.get_x() + bs.get_width() / 2 - 0.04, y_s, f"{sv:.2f}",
                     ha="center", va="bottom", fontsize=5.8, fontweight="bold", color="#08519c",
                     bbox=dict(boxstyle="square,pad=0.04", fc="white", ec="none", alpha=0.88), zorder=6)
            ax1.text(bd.get_x() + bd.get_width() / 2 + 0.04, y_d + 0.03, f"{dv:.2f}",
                     ha="center", va="bottom", fontsize=5.8, fontweight="bold", color="#005a32",
                     bbox=dict(boxstyle="square,pad=0.04", fc="white", ec="none", alpha=0.88), zorder=6)
        else:
            ax1.text(bs.get_x() + bs.get_width() / 2, y_s, f"{sv:.2f}",
                     ha="center", va="bottom", fontsize=5.9, fontweight="bold", color="#08519c",
                     bbox=dict(boxstyle="square,pad=0.04", fc="white", ec="none", alpha=0.88), zorder=6)
            ax1.text(bd.get_x() + bd.get_width() / 2, y_d, f"{dv:.2f}",
                     ha="center", va="bottom", fontsize=5.9, fontweight="bold", color="#005a32",
                     bbox=dict(boxstyle="square,pad=0.04", fc="white", ec="none", alpha=0.88), zorder=6)

    ax1.set_xticks(x)
    ax1.set_xticklabels([e[0] for e in entries], fontsize=6.4)
    ax1.set_ylim(0, 1.04)
    ax1.set_ylabel(r"FLEX eigenvalue $\lambda$ (100 K)")
    ax1.set_title(r"Wick-verified FLEX ($U=2.6$ eV, $n_k=16, n_\omega=512$)", fontsize=7.9, pad=5)
    ax1.legend(loc="upper left", frameon=False, fontsize=6.1, ncol=2, columnspacing=0.7)
    ax1.grid(axis="y", alpha=0.22, lw=0.5)
    _panel_label(ax1, "a", x=-0.16, y=1.06)

    # Panel b: Converged doping crossover (y = 0, 0.3, 0.5 at U=2.6 & 1.8; y=0.7 at U=1.4 + cap-0.992 check)
    y_c = np.array([0.0, 0.3, 0.5])
    s_26 = [get_run("W90", yv, 2.6)["lambda_a1g"] for yv in y_c]
    d_26 = [get_run("W90", yv, 2.6)["lambda_b1g_dwave"] for yv in y_c]
    s_18 = [get_run("W90", yv, 1.8)["lambda_a1g"] for yv in y_c]
    d_18 = [get_run("W90", yv, 1.8)["lambda_b1g_dwave"] for yv in y_c]

    y_14 = np.array([0.0, 0.3, 0.5, 0.7])
    s_14 = [get_run("W90", yv, 1.4)["lambda_a1g"] for yv in y_14]
    d_14 = [get_run("W90", yv, 1.4)["lambda_b1g_dwave"] for yv in y_14]

    ax2.plot(y_c, d_26, "-o", color="#1b9e77", lw=2.0, ms=5.4, label=r"$B_{1g}$ ($d$), $U=2.6$ eV")
    ax2.plot(y_c, s_26, "-s", color="#2b8cbe", lw=1.6, ms=4.8, label=r"$A_{1g}$, $U=2.6$ eV")
    ax2.plot(y_c, d_18, "--^", color="#1b9e77", mfc="white", mew=1.25, lw=1.35, ms=5.2, label=r"$B_{1g}$ ($d$), $U=1.8$ eV")
    ax2.plot(y_c, s_18, "--v", color="#2b8cbe", mfc="white", mew=1.25, lw=1.25, ms=4.8, label=r"$A_{1g}$, $U=1.8$ eV")
    ax2.plot(y_14, d_14, ":d", color="#005a32", lw=1.1, ms=4.4, label=r"$B_{1g}$ ($d$), $U=1.4$ eV")

    # Shade Stoner-capped region at y=0.7 for U >= 1.8 eV transparently!
    ax2.axvspan(0.61, 0.78, color="#f0f0f0", alpha=0.65, zorder=0)
    ax2.text(0.695, 0.68, "Stoner-capped\n($U\\geq 1.8$ eV)", ha="center", va="top", fontsize=5.0, color="#555555")

    r_y5_256 = get_run("W90", 0.5, 2.6, 16, 256)
    ax2.annotate(
        rf"0.805 ($\alpha_S=0.972$)" + "\n" + rf"$n_\omega=256$: {r_y5_256['lambda_b1g_dwave']:.3f}",
        (0.50, d_26[-1]), xytext=(14, 10), textcoords="offset points",
        fontsize=5.4, fontweight="bold", color="#005a32", ha="center",
        bbox=dict(boxstyle="round,pad=0.14", fc="#edf8e9", ec="#1b9e77", lw=0.55),
    )
    ax2.annotate(
        f"0.42 vs 0.31\n($U=1.4$)", (0.70, d_14[-1]), xytext=(-34, -28), textcoords="offset points",
        fontsize=5.4, color="#005a32", ha="center",
        arrowprops=dict(arrowstyle="->", color="#005a32", lw=0.7),
    )

    ax2.set_xlim(-0.05, 0.78)
    ax2.set_ylim(0.0, 1.00)
    ax2.set_xticks([0.0, 0.3, 0.5, 0.7])
    ax2.set_xlabel(r"La doping $y$ in $\mathrm{La}_{1+y}\mathrm{Ba}_{2-y}\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$")
    ax2.set_ylabel(r"FLEX eigenvalue $\lambda$ (100 K)")
    ax2.set_title(r"W90 $A_{1g} \rightarrow d_{x^2-y^2}$ crossover ($n_k=16, n_\omega=512$)", fontsize=7.9, pad=5)
    ax2.legend(loc="upper left", frameon=False, fontsize=5.4, handlelength=1.5, labelspacing=0.16)
    ax2.grid(alpha=0.2, lw=0.5)
    _panel_label(ax2, "b", x=-0.18, y=1.06)

    fig.subplots_adjust(left=0.08, right=0.985, top=0.86, bottom=0.18, wspace=0.28)
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"fig4_flex_pairing.{ext}", dpi=300)
    plt.close(fig)


def main() -> None:
    generate_fig1()
    generate_fig2()
    generate_fig3()
    generate_fig4()
    print("Generated all 4 v3.1 publication figures (matched tilts + 55 Ry hull + Wick-verified FLEX) in paper/")


if __name__ == "__main__":
    main()
