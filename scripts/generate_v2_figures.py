"""Generate publication-grade Nature-style figures for v2.1 manuscript (Wannier90 + Ccce/A2_1am + La/Ba swap).

Outputs (vector PDF for LaTeX + 300 DPI PNG for visual inspection):
  - paper/fig1_structure_bvs.{pdf,png}
  - paper/fig2_stability_exchange.{pdf,png}
  - paper/fig3_bands_fermi.{pdf,png}
  - paper/fig4_flex_pairing.{pdf,png}
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle, FancyArrowPatch, Polygon
import numpy as np
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from sc_discover.rpa_bilayer import (
    LA3NI2O7_20GPA_TB,
    build_h4_grid,
    solve_chemical_potential,
)
from run_v21_w90_flex import build_w90_h2d_grid, load_w90_hr

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "mathtext.fontset": "dejavusans",
    "font.size": 8.2,
    "axes.titlesize": 8.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.2,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 6.9,
    "axes.linewidth": 0.75,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.dpi": 300,
})

OUT_DIR = ROOT / "paper"
OUT_DIR.mkdir(exist_ok=True)


def _panel_label(ax: plt.Axes, letter: str, x: float = -0.14, y: float = 1.05) -> None:
    ax.text(
        x, y, letter,
        transform=ax.transAxes,
        fontsize=11.5,
        fontweight="bold",
        va="bottom",
        ha="left",
        color="#111111",
    )


def _draw_shaded_sphere(
    ax: plt.Axes,
    x: float,
    y: float,
    radius: float,
    color: str,
    edge: str = "#222222",
    lw: float = 0.55,
    zorder: float = 10.0,
) -> None:
    ax.add_patch(Circle((x, y), radius, facecolor=color, edgecolor=edge, linewidth=lw, zorder=zorder))
    ax.add_patch(Circle(
        (x - 0.24 * radius, y + 0.24 * radius),
        radius * 0.52,
        facecolor="white", edgecolor="none", alpha=0.28, zorder=zorder + 0.01,
    ))
    ax.add_patch(Circle(
        (x - 0.32 * radius, y + 0.32 * radius),
        radius * 0.24,
        facecolor="white", edgecolor="none", alpha=0.55, zorder=zorder + 0.02,
    ))


# =============================================================================
# FIGURE 1: Single-bilayer slab (0.68c), Ccce rotation, and Per-valence BVS
# =============================================================================
def generate_fig1() -> None:
    fig = plt.figure(figsize=(7.2, 4.55))
    gs = fig.add_gridspec(
        2, 2,
        width_ratios=[1.26, 1.0],
        height_ratios=[1.08, 1.0],
        wspace=0.28,
        hspace=0.42,
    )
    ax_crys = fig.add_subplot(gs[:, 0])
    ax_rot = fig.add_subplot(gs[0, 1])
    ax_bvs = fig.add_subplot(gs[1, 1])

    a = 3.9142
    c = 22.6520
    z_ba = 0.32939
    z_ni = 0.08472
    z_f = 0.20512
    z_oeq = 0.08854

    atoms: list[tuple[str, np.ndarray]] = []

    def add_unique(el: str, fx: float, fy: float, fz: float) -> None:
        if not (-0.01 <= fx <= 1.01 and -0.01 <= fy <= 1.01 and 0.14 <= fz <= 0.86):
            return
        pt = np.array([fx * a, fy * a, (fz - 0.5) * c])
        for _, existing in atoms:
            if np.linalg.norm(pt - existing) < 0.1:
                return
        atoms.append((el, pt))

    shifts = [(0.0, 0.0, 0.0), (0.5, 0.5, 0.5)]
    base_sites = [
        ("La", [(0.0, 0.0, 0.5)]),
        ("Ba", [(0.0, 0.0, z_ba), (0.0, 0.0, 1.0 - z_ba)]),
        ("Ni", [(0.0, 0.0, z_ni), (0.0, 0.0, 1.0 - z_ni)]),
        ("Oap", [(0.0, 0.0, 0.0)]),
        ("F", [(0.0, 0.0, z_f), (0.0, 0.0, 1.0 - z_f)]),
        ("Oeq", [
            (0.0, 0.5, z_oeq), (0.5, 0.0, z_oeq),
            (0.0, 0.5, 1.0 - z_oeq), (0.5, 0.0, 1.0 - z_oeq),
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
        "La":  ("#2ca25f", 0.48),
        "Ba":  ("#41b6c4", 0.52),
        "Ni":  ("#386cb0", 0.35),
        "Oap": ("#d7301f", 0.26),
        "Oeq": ("#ef6548", 0.24),
        "F":   ("#fe9929", 0.29),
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

    y_ba_top = layer_y(0.5 + (0.5 - z_ba))
    y_f_top = layer_y(0.5 + z_f)
    y_ni_top = layer_y(0.5 + z_ni)
    y_oap = layer_y(0.5)
    y_ni_bot = layer_y(0.5 - z_ni)
    y_f_bot = layer_y(0.5 - z_f)

    def bracket_label(y1: float, y2: float, text: str, col: str, x_pos: float = 4.35) -> None:
        ym = 0.5 * (y1 + y2)
        ax_crys.plot([x_pos - 0.22, x_pos, x_pos, x_pos - 0.22], [y1, y1, y2, y2],
                     color=col, lw=0.9, zorder=30)
        ax_crys.text(x_pos + 0.18, ym, text, va="center", ha="left",
                     fontsize=7.2, color=col, fontweight="bold", zorder=30)

    bracket_label(y_ni_top, y_f_top, "Ni···F\n2.73 Å", "#b35806", x_pos=4.35)
    bracket_label(y_oap, y_ni_top, "Ni–O$_{ap}$\n1.92 Å", "#1d4e73", x_pos=4.35)

    x_left = -2.55
    ax_crys.text(x_left, y_ba_top + 1.50, "BaF\nlayer", ha="right", va="center", fontsize=7.0, color="#2b6e78", fontweight="bold")
    ax_crys.text(x_left, y_ni_top, "NiO$_2$", ha="right", va="center", fontsize=7.0, color="#1d4e73", fontweight="bold")
    ax_crys.text(x_left, y_oap, "LaO$_{ap}$\n(180°)", ha="right", va="center", fontsize=7.0, color="#1b7837", fontweight="bold")
    ax_crys.text(x_left, y_ni_bot, "NiO$_2$", ha="right", va="center", fontsize=7.0, color="#1d4e73", fontweight="bold")
    ax_crys.text(x_left, y_f_bot + 0.45, "BaF\nlayer", ha="right", va="center", fontsize=7.0, color="#2b6e78", fontweight="bold")

    ax0_u, ax0_v = -3.35, -7.25
    for basis, lbl, scale in [
        (np.array([1.0, 0.0, 0.0]), "a", 1.25),
        (np.array([0.0, 1.0, 0.0]), "b", 1.65),
        (np.array([0.0, 0.0, 1.0]), "c", 1.25),
    ]:
        du, dv, _ = proj(basis * scale)
        ax_crys.annotate(
            "", xy=(ax0_u + du, ax0_v + dv), xytext=(ax0_u, ax0_v),
            arrowprops=dict(arrowstyle="-|>", lw=0.85, color="#333333", mutation_scale=7),
            zorder=35,
        )
        ax_crys.text(ax0_u + du * 1.32, ax0_v + dv * 1.32, lbl,
                     fontsize=7.1, fontweight="bold", ha="center", va="center", color="#333333")

    leg_row1 = [("La (2b)", "#2ca25f", 0.26), ("Ba (4e)", "#41b6c4", 0.28), ("Ni (4e)", "#386cb0", 0.22)]
    leg_row2 = [("O$_{ap}$ (2a)", "#d7301f", 0.20), ("O$_{eq}$ (8g)", "#ef6548", 0.19), ("F (4e)", "#fe9929", 0.21)]
    x_cols = [-3.3, -0.2, 2.9]
    for (lbl, col, r), xl in zip(leg_row1, x_cols):
        _draw_shaded_sphere(ax_crys, xl, -8.55, r, col, lw=0.45, zorder=40)
        ax_crys.text(xl + 0.42, -8.55, lbl, va="center", ha="left", fontsize=7.0, color="#222222")
    for (lbl, col, r), xl in zip(leg_row2, x_cols):
        _draw_shaded_sphere(ax_crys, xl, -9.45, r, col, lw=0.45, zorder=40)
        ax_crys.text(xl + 0.42, -9.45, lbl, va="center", ha="left", fontsize=7.0, color="#222222")

    ax_crys.set_xlim(-4.65, 6.55)
    ax_crys.set_ylim(-10.0, 8.3)
    ax_crys.set_aspect("equal")
    ax_crys.axis("off")
    ax_crys.set_title(r"$I4/mmm$ $\mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$ (single-bilayer slab, $0.68c$)",
                      fontsize=8.3, pad=6, loc="center")
    fig.text(0.015, 0.945, "a", fontsize=11.5, fontweight="bold", color="#111111")

    # Panel b: Top-down (ab) view of Ccce (No. 68, a0a0c-) equatorial rotation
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
    ax_rot.add_patch(FancyArrowPatch((-0.26, -0.34), (-0.42, -0.06), connectionstyle="arc3,rad=-0.28",
                                     arrowstyle="-|>", mutation_scale=8.5, lw=1.15, color="#08519c", zorder=12))
    ax_rot.add_patch(FancyArrowPatch((1.42, -0.06), (1.26, -0.34), connectionstyle="arc3,rad=-0.28",
                                     arrowstyle="-|>", mutation_scale=8.5, lw=1.15, color="#08519c", zorder=12))

    ax_rot.text(0.5, 1.56, r"$Ccce$ (No. 68, $a^0a^0c^-$): $\theta_{\mathrm{rot}} = 4.97^\circ$",
                ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#08519c")
    ax_rot.text(0.5, -0.58, r"$\Delta E = -9$ to $-13$ meV/f.u.  |  $A2_1am$ tilt: $+8.99$ meV/at",
                ha="center", va="top", fontsize=6.7, color="#333333")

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

    # Panel c: Per-valence averaged BVS
    def bv(r: float, r0: float, b: float = 0.37) -> float:
        return math.exp((r0 - r) / b)

    def s_ni_o(d: float) -> float:
        return 0.5 * (bv(d, 1.654) + bv(d, 1.750))

    def s_ni_f(d: float) -> float:
        return 0.5 * (bv(d, 1.596) + bv(d, 1.580))

    d_la_oap = a / math.sqrt(2.0)
    d_la_oeq = math.sqrt((a / 2.0) ** 2 + (z_oeq * c) ** 2)
    d_ba_f1 = (z_ba - z_f) * c
    d_ba_f4 = math.sqrt((a / math.sqrt(2.0)) ** 2 + ((z_ba - (0.5 - z_f)) * c) ** 2)
    d_ba_oeq = math.sqrt((a / 2.0) ** 2 + ((0.5 - z_oeq - z_ba) * c) ** 2)
    d_ni_oap = z_ni * c
    d_ni_oeq = math.sqrt((a / 2.0) ** 2 + ((z_oeq - z_ni) * c) ** 2)
    d_ni_f = (z_f - z_ni) * c

    bvs_la = 4 * bv(d_la_oap, 2.172) + 8 * bv(d_la_oeq, 2.172)
    bvs_ba = 1 * bv(d_ba_f1, 2.188) + 4 * bv(d_ba_f4, 2.188) + 4 * bv(d_ba_oeq, 2.285)
    bvs_ni = s_ni_o(d_ni_oap) + 4 * s_ni_o(d_ni_oeq) + s_ni_f(d_ni_f)
    bvs_oap = 2 * s_ni_o(d_ni_oap) + 4 * bv(d_la_oap, 2.172)
    bvs_oeq = 2 * s_ni_o(d_ni_oeq) + 2 * bv(d_la_oeq, 2.172) + 2 * bv(d_ba_oeq, 2.285)
    bvs_f = s_ni_f(d_ni_f) + bv(d_ba_f1, 2.188) + 4 * bv(d_ba_f4, 2.188)

    sites = ["La\n(2b)", "Ba\n(4e)", "Ni\n(4e)", "O$_{ap}$\n(2a)", "O$_{eq}$\n(8g)", "F\n(4e)"]
    ideal = np.array([3.00, 2.00, 2.50, 2.00, 2.00, 1.00])
    calc = np.array([bvs_la, bvs_ba, bvs_ni, bvs_oap, bvs_oeq, bvs_f])
    bar_cols = ["#d95f02", "#3182bd", "#3182bd", "#3182bd", "#3182bd", "#3182bd"]

    x = np.arange(len(sites))
    w = 0.36
    ax_bvs.bar(x - w / 2, ideal, w, facecolor="#e5e5e5", edgecolor="#555555", lw=0.65, label="Formal valence")
    bars = ax_bvs.bar(x + w / 2, calc, w, color=bar_cols, edgecolor="#1a1a1a", lw=0.65, label="Calculated BVS")
    ax_bvs.bar([], [], color="#d95f02", edgecolor="#1a1a1a", lw=0.65, label="Severe mismatch")

    for i, (b, val, idv) in enumerate(zip(bars, calc, ideal)):
        col = "#b30000" if i == 0 else "#222222"
        y_txt = val + 0.09
        x_txt = b.get_x() + b.get_width() / 2
        if val < idv and i > 0:
            x_txt += 0.08
            y_txt = max(val + 0.08, idv + 0.06 if i == 3 else val + 0.08)
        ax_bvs.text(x_txt, y_txt, f"{val:.2f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=col)

    ax_bvs.annotate(
        "Underbonded\n(−25%)",
        xy=(0 + w / 2, bvs_la + 0.36),
        xytext=(1.42, 3.15),
        fontsize=6.7, fontweight="bold", color="#b30000", ha="center",
        arrowprops=dict(arrowstyle="->", color="#b30000", lw=0.85, connectionstyle="arc3,rad=0.18"),
    )
    ax_bvs.set_xticks(x)
    ax_bvs.set_xticklabels(sites, fontsize=7.2)
    ax_bvs.set_ylim(0, 3.85)
    ax_bvs.set_ylabel("Bond valence sum (v.u.)")
    ax_bvs.set_title("Bond valence diagnostic (GII = 0.234 v.u.)", fontsize=8.3, pad=4)
    ax_bvs.legend(loc="upper right", frameon=False, fontsize=6.5, labelspacing=0.22)
    ax_bvs.grid(axis="y", alpha=0.2, lw=0.5)
    fig.text(0.545, 0.455, "c", fontsize=11.5, fontweight="bold", color="#111111")

    fig.subplots_adjust(left=0.04, right=0.98, top=0.92, bottom=0.11)
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"fig1_structure_bvs.{ext}", dpi=300)
    plt.close(fig)


# =============================================================================
# FIGURE 2: Anion+Cation Site Ordering, PBE+U Tilts/A2_1am, and Ccce Exchange
# =============================================================================
def generate_fig2() -> None:
    an = json.loads((ROOT / "results/phase10_stage2_anion_tilt_out/phase10_stage2a_anion_tilt_results.json").read_text())["anion_site_preference"]
    pes = json.loads((ROOT / "results/phase10_referee_out/referee_dft_tilt_doped_results.json").read_text())["tilt_curve_24atom_50ry"]
    gph = json.loads((ROOT / "results/phase10_referee_out/audit_phonons_gamma_pbeu.json").read_text())
    v4_vc = json.loads((ROOT / "results/phase10_v4_out/v4_lbnof_pbeu_vcrelax_zmodes.json").read_text())
    v41_c = json.loads((ROOT / "results/phase10_v4_out/v41_ccce_relax_pbeu.json").read_text())
    pA = json.loads((ROOT / "results/phase10_v4_out/v21_partA_w90_and_swap.json").read_text())
    pB = json.loads((ROOT / "results/phase10_v4_out/v21_partB_ccce_a21am.json").read_text())
    fam = {r["name"]: r for r in json.loads((ROOT / "results/phase10_stage3_frontier_out/phase10_stage3_frontier_summary.json").read_text())["oxyfluoride_family"]}
    tri = json.loads((ROOT / "results/phase10_stage3_frontier_out/trilayer.json").read_text())
    dop = json.loads((ROOT / "results/phase10_referee_out/referee_doped_supercell.json").read_text())
    lno = json.loads((ROOT / "results/phase10_referee_out/audit_la3ni2o7_ortho.json").read_text())["derived"]

    fig = plt.figure(figsize=(7.2, 2.86))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.84, 1.06, 1.18], wspace=0.70)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])

    # Panel a: Anion AND La/Ba cation site-ordering penalties
    lbls = ["Std.\nI4/mmm", "Inner\nF", "Equat.\nF", "La/Ba\nswap"]
    vals = [
        0.0,
        an["runs"]["LaBa2Ni2O5F2_inner_F_swap"]["e_tot_ev"] - an["runs"]["LaBa2Ni2O5F2_outer_F2"]["e_tot_ev"],
        an["runs"]["LaBa2Ni2O5F2_eq_F_swap"]["e_tot_ev"] - an["runs"]["LaBa2Ni2O5F2_outer_F2"]["e_tot_ev"],
        pA["la_ba_swap"]["de_swap_relaxed_ev_per_fu"],
    ]
    cols = ["#1b9e77", "#d95f02", "#c0392b", "#756bb1"]
    x = np.arange(4)
    bars = ax1.bar(x, vals, width=0.58, color=cols, edgecolor="#1a1a1a", lw=0.65)
    for i, (b, v) in enumerate(zip(bars, vals)):
        txt = "0.00" if i == 0 else (f"+{v:.3f}" if v < 1.0 else f"+{v:.2f}")
        dx = -0.07 if i == 1 else (0.07 if i == 2 else 0.0)
        ax1.text(b.get_x() + b.get_width() / 2 + dx, v + 0.04, txt, ha="center", va="bottom",
                 fontsize=5.7, fontweight="bold", color=cols[i])
    ax1.set_xticks(x)
    ax1.set_xticklabels(lbls, fontsize=6.4)
    ax1.set_ylim(0, 1.98)
    ax1.set_ylabel(r"$\Delta E$ (eV / f.u.)")
    ax1.set_title("Anion & cation ordering", fontsize=8.3, pad=5)
    ax1.grid(axis="y", alpha=0.22, lw=0.5)
    _panel_label(ax1, "a", x=-0.26, y=1.06)

    # Panel b: Bridge tilt stability (MACE curves + NEW direct PBE+U Amam & coupled A2_1am!)
    angs_amam = np.array([180.0 - p["ni_o_ni_angle_deg"] for p in pes], dtype=float)
    des_amam = np.array([p["de_vs_flat_mev_at"] for p in pes], dtype=float)
    sc = gph["soft_mode_curve"]
    angs_g = np.array([0.0] + [180.0 - sc[k]["ni_o_ni_angle_deg"] for k in ("0.12A", "0.24A", "0.36A")], dtype=float)
    des_g = np.array([0.0] + [sc[k]["de_mev_at"] for k in ("0.12A", "0.24A", "0.36A")], dtype=float)
    eu_pbeu = v4_vc["gamma_6x6x2_modes_on_pbeu_geom"]["Gamma_Eu_6x6x2_12A"]["de_mev_at"]
    ang_eu_pbeu = 2.0 * np.degrees(np.arctan(0.12 / v4_vc["vcrelax"]["bonds_a"]["d_Ni_Oap"]))
    de_ccce_lo = v41_c["ccce_relax_derived"]["de_ccce_minus_i4mmm_mev_at"]
    de_ccce_hi = v41_c["ccce_rot5_derived"]["de_rot5_minus_i4mmm_mev_at"]
    ang_pbeu_tilt = 180.0 - pB["pbeu_tilts"]["bridge_angle_deg"]
    de_amam_pbeu = pB["pbeu_tilts"]["de_amam_vs_i4mmm_mev_at"]
    de_a21_vs_ccce = pB["pbeu_tilts"]["de_a21am_vs_ccce_mev_at"]

    ax2.axhline(0.0, color="#666666", ls="-", lw=0.7)
    ax2.axhspan(de_ccce_lo, de_ccce_hi, color="#9ecae1", alpha=0.45, label=r"$Ccce$ ($-0.75$ to $-1.09$)")
    ax2.axhline(de_ccce_lo, color="#08519c", ls=":", lw=0.95)
    ax2.axvline(12.0, color="#c0392b", ls="--", lw=0.9, alpha=0.75, zorder=1)
    ax2.text(12.4, 5.2, "Exp. LNO\n(168°)", fontsize=6.1, color="#c0392b", va="top", ha="left")

    ax2.plot(angs_amam, des_amam, "-o", color="#1b9e77", lw=1.6, ms=4.4, label=r"$M_{\mathrm{tet}}$ $Amam$ (MACE)")
    ax2.plot(angs_g, des_g, "--s", color="#4292c6", lw=1.3, ms=3.9, label=r"$\Gamma$ $E_u$ (MACE)")
    ax2.scatter([ang_eu_pbeu], [eu_pbeu], marker="D", s=34, color="#fe9929", edgecolor="#1a1a1a", lw=0.7, zorder=8,
                label=r"$\Gamma$ $E_u$ (PBE+$U$: $+0.47$)")
    ax2.scatter([ang_pbeu_tilt], [de_amam_pbeu], marker="^", s=44, color="#006d2c", edgecolor="#1a1a1a", lw=0.7, zorder=9,
                label=r"$Amam$ (PBE+$U$: $+8.22$)")
    ax2.scatter([ang_pbeu_tilt], [de_a21_vs_ccce], marker="*", s=62, color="#b30000", edgecolor="#1a1a1a", lw=0.55, zorder=10,
                label=r"$A2_1am$ vs $Ccce$: $+8.99$")

    ax2.set_xlim(-0.8, 19.2)
    ax2.set_ylim(-1.8, 16.5)
    ax2.set_xlabel(r"$180^\circ - \angle(\mathrm{Ni\text{-}O_{ap}\text{-}Ni})$ (deg)")
    ax2.set_ylabel(r"$\Delta E$ (meV / atom)")
    ax2.set_title("Bridge-tilt stability", fontsize=8.3, pad=5)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92,
               edgecolor="none", fontsize=5.7, handlelength=1.4, labelspacing=0.18, borderpad=0.2)
    ax2.grid(alpha=0.2, lw=0.5)
    _panel_label(ax2, "b", x=-0.22, y=1.06)

    # Panel c: Interlayer AFM exchange INCLUDING fresh Ccce (+166.2 meV/bridge)!
    dE_lbnof = v4_vc["scf_6x6x2_on_pbeu_geom"]["dE_perp_mev_per_bridge"]
    dE_ccce = pB["ccce_exchange"]["dE_perp_ccce_5deg_mev_per_bridge"]
    items = [
        (r"$\mathrm{La}_{1.5}\mathrm{Ba}_{1.5}\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$", dop["dE_perp_mev_per_bridge"], "#005a32"),
        (r"$\mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$ ($Ccce$)", dE_ccce, "#006d2c"),
        (r"$\mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$ ($I4/mmm$)", dE_lbnof, "#1b9e77"),
        (r"$\mathrm{LaBaSrNi}_2\mathrm{O}_5\mathrm{F}_2$", fam["LaBaSrNi2O5F2"]["j_perp_mev_per_bridge"], "#3182bd"),
        (r"$\mathrm{LaSr}_2\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$", fam["LaSr2Ni2O5F2"]["j_perp_mev_per_bridge"], "#6baed6"),
        (r"$\mathrm{La}_3\mathrm{Ni}_2\mathrm{O}_7$ (20 GPa)", lno["La3Ni2O7_20GPa_dE_perp_ortho_mev"], "#756bb1"),
        (r"$\mathrm{La}_3\mathrm{Ni}_2\mathrm{O}_7$ (0 GPa unt.)", lno["La3Ni2O7_0GPa_dE_perp_ortho_mev"], "#9e9ac8"),
        (r"$\mathrm{La}_2\mathrm{Ba}_2\mathrm{Ni}_3\mathrm{O}_8\mathrm{F}_2$ (tril.)", tri["j_perp_mev_per_bridge"], "#d95f02"),
    ][::-1]

    y = np.arange(len(items))
    v_ex = [v for _, v, _ in items]
    c_ex = [c for _, _, c in items]
    ax3.axvline(0.0, color="#222222", lw=0.75, zorder=2)
    ax3.axvline(lno["La3Ni2O7_20GPa_dE_perp_ortho_mev"], color="#756bb1", ls="--", lw=0.9, alpha=0.65, zorder=1)
    bars3 = ax3.barh(y, v_ex, height=0.64, color=c_ex, edgecolor="#1a1a1a", lw=0.55, zorder=3)
    for b, (_, v, col) in zip(bars3, items):
        if v >= 0:
            ax3.text(v + 7, b.get_y() + b.get_height() / 2, f"+{v:.1f}",
                     va="center", ha="left", fontsize=6.5, fontweight="bold", color=col,
                     bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.92), zorder=5)
        else:
            ax3.text(v - 7, b.get_y() + b.get_height() / 2, f"{v:.1f}",
                     va="center", ha="right", fontsize=6.5, fontweight="bold", color=col, zorder=5)

    ax3.set_yticks(y)
    ax3.set_yticklabels([lbl for lbl, _, _ in items], fontsize=6.2)
    ax3.set_xlim(-128, 285)
    ax3.set_xlabel(r"$\Delta E_\perp$ (meV / bridge)")
    ax3.set_title("Interlayer AFM exchange", fontsize=8.3, pad=5)
    ax3.grid(axis="x", alpha=0.2, lw=0.5)
    _panel_label(ax3, "c", x=-0.54, y=1.06)

    fig.subplots_adjust(left=0.075, right=0.985, top=0.86, bottom=0.18)
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"fig2_stability_exchange.{ext}", dpi=300)
    plt.close(fig)


# =============================================================================
# FIGURE 3: EXACT Ab-Initio Wannier90 MLWF Bands (5.7 meV RMSE!) & Fermi Surfaces
# =============================================================================
def generate_fig3() -> None:
    pbeu_bands = json.loads((ROOT / "results/phase10_v4_out/v41_ccce_and_pbeu_bands.json").read_text())["pbeu_geom_nm_bands_pdos"]
    hr, dmap = load_w90_hr(ROOT / "results/phase10_v4_out/lbnof_eg_hr.dat")
    ef_scf = 10.3878
    ef_shift = pbeu_bands["ef_nscf_12x12x4_ev"] - ef_scf  # -0.0621 eV aligning PAW NSCF -> SCF E_F!

    p_lno = LA3NI2O7_20GPA_TB
    mu_lno, _, _ = solve_chemical_potential(p_lno, nk=60)

    # Helper: exact D4h-symmetrized Wannier90 H(kx, ky)
    S = np.diag([1.0, -1.0, 1.0, -1.0])
    def eval_w90_sym(kx_arr: np.ndarray, ky_arr: np.ndarray) -> np.ndarray:
        acc = np.zeros(np.broadcast_shapes(kx_arr.shape, ky_arr.shape) + (4, 4), dtype=float)
        for sx in (1.0, -1.0):
            for sy in (1.0, -1.0):
                h1, _ = build_w90_h2d_grid(hr, dmap, sx * kx_arr, sy * ky_arr, ef_scf)
                h2, _ = build_w90_h2d_grid(hr, dmap, sx * ky_arr, sy * kx_arr, ef_scf)
                acc += h1 + (S @ h2 @ S)
        return acc / 8.0

    # Solve exact Wannier90 chemical potentials for y = 0.0 and y = 0.7 on 60x60 grid
    ks60 = np.linspace(-math.pi, math.pi, 60, endpoint=False)
    KX60, KY60 = np.meshgrid(ks60, ks60, indexing="ij")
    H60 = eval_w90_sym(KX60, KY60)
    ev60, _ = np.linalg.eigh(H60)
    def mu_w90(ne: float) -> float:
        def n_of_m(m: float) -> float:
            f = 1.0 / (np.exp(np.clip((ev60 - m) / 0.0086, -40, 40)) + 1.0)
            return float(2.0 * np.mean(np.sum(f, axis=-1)))
        return float(brentq(lambda m: n_of_m(m) - ne, ev60.min() - 1.0, ev60.max() + 1.0))

    mu_y0 = mu_w90(3.0)
    mu_y07 = mu_w90(3.7)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.2, 3.00), gridspec_kw={"width_ratios": [1.38, 1.0, 1.0]})

    # Panel a: Exact Wannier90 MLWF bands vs 55 Ry PAW DFT diamonds (5.7 meV RMSE!)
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

    H_w90_path = eval_w90_sym(kpts_arr[:, 0], kpts_arr[:, 1])
    e_w90, v_w90 = np.linalg.eigh(H_w90_path)
    # Shift both Wannier90 & PAW DFT to the exact same SCF Fermi level (0.0 = E_F(SCF))!
    w_x2 = np.abs(v_w90[:, 1, :]) ** 2 + np.abs(v_w90[:, 3, :]) ** 2

    ax1.axhline(0.0, color="#222222", ls="--", lw=0.75, zorder=1)
    for tp in [tick_pos[1], tick_pos[2], s_halfm]:
        ax1.axvline(tp, color="#d0d0d0", lw=0.55, ls=":" if tp == s_halfm else "-", zorder=0)

    for b in range(4):
        lbl = r"$\mathrm{La}_3\mathrm{Ni}_2\mathrm{O}_7$ (29.5 GPa)" if b == 0 else None
        ax1.plot(s_arr, e_lno[:, b], color="#888888", ls="--", lw=0.95, alpha=0.62, label=lbl, zorder=2)

    cmap = mpl.colors.LinearSegmentedColormap.from_list("z2_x2", ["#d95f02", "#2b8cbe"])
    for b in range(4):
        pts = np.array([s_arr, e_w90[:, b]]).T.reshape(-1, 1, 2)
        segments = np.concatenate([pts[:-1], pts[1:]], axis=1)
        lc = LineCollection(segments, cmap=cmap, norm=plt.Normalize(0.0, 1.0), linewidth=1.9, zorder=4)
        lc.set_array(0.5 * (w_x2[:-1, b] + w_x2[1:, b]))
        ax1.add_collection(lc)

    # Exact 55 Ry PAW DFT eigenvalues aligned to E_F(SCF)
    dft_pos = {"Gamma": [tick_pos[0], tick_pos[3]], "X": [tick_pos[1]], "M": [tick_pos[2]], "HalfM": [s_halfm]}
    first_dft = True
    for kname, s_list in dft_pos.items():
        for rec in pbeu_bands["sym_bands"][kname]:
            er = rec["e_rel_ev"] + ef_shift
            if -1.35 <= er <= 2.65:
                is_x2 = rec["w_dx2"] >= rec["w_dz2"]
                col = "#08519c" if is_x2 else "#a63603"
                for sp in s_list:
                    ax1.scatter([sp], [er], marker="D", s=16, facecolor=col, edgecolor="white",
                                lw=0.45, zorder=7, label="55 Ry PAW DFT" if first_dft else None)
                    first_dft = False

    ax1.annotate(
        r"$E_{z^2}^{\mathrm{b}}(M) = -0.84$ eV" + "\n(RMSE 5.7 meV)",
        xy=(tick_pos[2], -0.86),
        xytext=(tick_pos[2] - 0.10, -1.48),
        fontsize=6.1, fontweight="bold", color="#a63603", ha="center",
        arrowprops=dict(arrowstyle="->", color="#a63603", lw=0.8),
    )

    ax1.plot([], [], color="#2b8cbe", lw=1.9, label=r"W90 $d_{x^2-y^2}$")
    ax1.plot([], [], color="#d95f02", lw=1.9, label=r"W90 $d_{z^2}$")

    ax1.set_xticks([tick_pos[0], tick_pos[1], tick_pos[2], s_halfm, tick_pos[3]])
    ax1.set_xticklabels([r"$\Gamma$", "X", "M", "M/2", r"$\Gamma$"], fontsize=7.4)
    ax1.set_xlim(0.0, tick_pos[-1])
    ax1.set_ylim(-1.62, 2.75)
    ax1.set_ylabel(r"$E - E_F$ (eV)")
    ax1.set_title("Wannier90 bands ($I4/mmm$)", fontsize=8.3, pad=28)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.50, 1.01), ncol=2, frameon=False,
               fontsize=5.9, handlelength=1.3, columnspacing=0.8, labelspacing=0.18)
    _panel_label(ax1, "a", x=-0.18, y=1.24)

    # 2D Fermi surfaces on 101x101 exact Wannier90 grid
    nk_fs = 101
    k1d = np.linspace(-math.pi, math.pi, nk_fs)
    KX, KY = np.meshgrid(k1d, k1d, indexing="ij")
    H_lno_fs = build_h4_grid(p_lno, KX, KY)
    ev_lno_fs, _ = np.linalg.eigh(H_lno_fs)
    ev_lno_fs -= mu_lno

    H_w90_fs = eval_w90_sym(KX, KY)
    ev_w90_fs, _ = np.linalg.eigh(H_w90_fs)

    # Panel b: LNO (29.5 GPa) vs Wannier90 LaBa2Ni2O5F2 (y=0)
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
    ax2.set_title(r"FS: LNO (dash) vs W90 $y=0$", fontsize=8.3, pad=28)
    _panel_label(ax2, "b", x=-0.22, y=1.24)

    # Panel c: Wannier90 FS doping (y=0 -> y=0.7; exact fillings n_{x2} = 0.48 -> 0.76!)
    for b in range(4):
        e0 = ev_w90_fs[:, :, b] - mu_y0
        if e0.min() < 0.0 < e0.max():
            ax3.contour(KX / math.pi, KY / math.pi, e0, levels=[0.0], colors=["#6baed6"], linestyles=["--"], linewidths=[1.15])
        e7 = ev_w90_fs[:, :, b] - mu_y07
        if e7.min() < 0.0 < e7.max():
            ax3.contour(KX / math.pi, KY / math.pi, e7, levels=[0.0], colors=["#006d2c"], linestyles=["-"], linewidths=[1.55])

    ax3.plot([], [], color="#6baed6", ls="--", lw=1.3, label=r"$y=0$ ($n_{x^2}=0.48$)")
    ax3.plot([], [], color="#006d2c", ls="-", lw=1.6, label=r"$y=0.7$ ($n_{x^2}=0.76$)")
    ax3.set_xticks([-1, 0, 1]); ax3.set_yticks([-1, 0, 1])
    ax3.set_xticklabels([r"$-\pi$", "0", r"$\pi$"]); ax3.set_yticklabels([r"$-\pi$", "0", r"$\pi$"])
    ax3.set_xlabel(r"$k_x$"); ax3.set_ylabel(r"$k_y$")
    ax3.set_aspect("equal")
    ax3.spines["top"].set_visible(True); ax3.spines["right"].set_visible(True)
    ax3.set_title(r"W90 FS doping ($y=0 \rightarrow 0.7$)", fontsize=8.3, pad=28)
    ax3.legend(loc="lower center", bbox_to_anchor=(0.50, 1.01), ncol=1, frameon=False,
               fontsize=6.0, handlelength=1.4, labelspacing=0.15)
    _panel_label(ax3, "c", x=-0.22, y=1.24)

    fig.subplots_adjust(left=0.075, right=0.985, top=0.75, bottom=0.16, wspace=0.33)
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"fig3_bands_fermi.{ext}", dpi=300)
    plt.close(fig)


# =============================================================================
# FIGURE 4: Exact Ab-Initio Wannier90 FLEX (Cap-Free d-Wave Crossover!)
# =============================================================================
def generate_fig4() -> None:
    data = json.loads((ROOT / "results/phase10_stage4_flex_out/phase10_stage4_flex_converged.json").read_text())
    by_n = {r["name"]: r for r in data["leaderboard_100k"]}
    ref = json.loads((ROOT / "results/phase10_stage4_flex_out/referee_flex_convergence.json").read_text())
    lno0_nk12 = [r for r in ref["nk_sweep"]["La3Ni2O7_0GPa"] if r["nk"] == 12][0]
    w90 = json.loads((ROOT / "results/phase10_v4_out/v21_w90_flex_results.json").read_text())["runs"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.02), gridspec_kw={"width_ratios": [1.26, 1.0]})

    # Panel a: Controls + Exact Wannier90 La_{1+y}Ba_{2-y}Ni2O5F2 (all uncapped at nk=12, U=2.6 eV!)
    entries = [
        ("LNO\n29.5 GPa", by_n["La3Ni2O7_20GPa"]["lambda_a1g_100k"], by_n["La3Ni2O7_20GPa"]["lambda_b1g_100k"], False),
        ("LNO\n0 GPa\n(ctrl)", lno0_nk12["lambda_a1g"], lno0_nk12["lambda_b1g"], True),
        ("LaSr$_2$\nO$_5$Cl$_2$", by_n["LaSr2Ni2O5Cl2_0GPa"]["lambda_a1g_100k"], by_n["LaSr2Ni2O5Cl2_0GPa"]["lambda_b1g_100k"], False),
        ("W90\ny = 0", w90["y0p0_U2p6_nk12"]["lambda_a1g"], w90["y0p0_U2p6_nk12"]["lambda_b1g"], False),
        ("W90\ny = 0.5", w90["y0p5_U2p6_nk12"]["lambda_a1g"], w90["y0p5_U2p6_nk12"]["lambda_b1g"], False),
        ("W90\ny = 0.7", w90["y0p7_U2p6_nk12"]["lambda_a1g"], w90["y0p7_U2p6_nk12"]["lambda_b1g"], False),
    ]
    x = np.arange(len(entries))
    w = 0.37
    s_vals = [e[1] for e in entries]
    d_vals = [e[2] for e in entries]

    b1 = ax1.bar(x - w / 2, s_vals, w, color="#2b8cbe", edgecolor="#1a1a1a", lw=0.6, label=r"$A_{1g}$ ($s_\pm$)", zorder=3)
    b2 = ax1.bar(x + w / 2, d_vals, w, color="#1b9e77", edgecolor="#1a1a1a", lw=0.6, label=r"$B_{1g}$ ($d_{x^2-y^2}$)", zorder=3)
    b1[1].set_hatch("///")
    b2[1].set_hatch("///")

    ctrl_val = lno0_nk12["lambda_a1g"]
    ax1.axhline(ctrl_val, color="#555555", ls=":", lw=0.95, zorder=2, label=rf"0 GPa LNO ctrl ({ctrl_val:.3f})")

    for idx, (bs, bd, sv, dv) in enumerate(zip(b1, b2, s_vals, d_vals)):
        y_s = sv + 0.018 if abs(sv - ctrl_val) > 0.07 else max(sv, ctrl_val) + 0.024
        y_d = dv + 0.018 if abs(dv - ctrl_val) > 0.07 else max(dv, ctrl_val) + 0.024
        ax1.text(bs.get_x() + bs.get_width() / 2, y_s, f"{sv + 1e-9:.2f}",
                 ha="center", va="bottom", fontsize=6.2, fontweight="bold", color="#08519c",
                 bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.88), zorder=6)
        ax1.text(bd.get_x() + bd.get_width() / 2, y_d, f"{dv + 1e-9:.2f}",
                 ha="center", va="bottom", fontsize=6.2, fontweight="bold", color="#005a32",
                 bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.88), zorder=6)

    ax1.set_xticks(x)
    ax1.set_xticklabels([e[0] for e in entries], fontsize=6.7)
    ax1.set_ylim(0, 0.98)
    ax1.set_ylabel(r"FLEX eigenvalue $\lambda$ (100 K)")
    ax1.set_title(r"Pure-$D_{4h}$ FLEX ($U=2.6$ eV, all uncapped)", fontsize=8.2, pad=5)
    ax1.legend(loc="upper left", frameon=False, fontsize=6.5, ncol=2, columnspacing=0.8)
    ax1.grid(axis="y", alpha=0.22, lw=0.5)
    _panel_label(ax1, "a", x=-0.16, y=1.06)

    # Panel b: Cap-free Wannier90 s± -> d_{x2-y2} doping crossover at U = 2.6 eV & U = 1.8 eV!
    y_pts = np.array([0.0, 0.5, 0.7])
    s_26 = [w90["y0p0_U2p6_nk12"]["lambda_a1g"], w90["y0p5_U2p6_nk12"]["lambda_a1g"], w90["y0p7_U2p6_nk12"]["lambda_a1g"]]
    d_26 = [w90["y0p0_U2p6_nk12"]["lambda_b1g"], w90["y0p5_U2p6_nk12"]["lambda_b1g"], w90["y0p7_U2p6_nk12"]["lambda_b1g"]]
    y_18 = np.array([0.5, 0.7])
    s_18 = [w90["y0p5_U1p8_nk12"]["lambda_a1g"], w90["y0p7_U1p8_nk12"]["lambda_a1g"]]
    d_18 = [w90["y0p5_U1p8_nk12"]["lambda_b1g"], w90["y0p7_U1p8_nk12"]["lambda_b1g"]]

    ax2.plot(y_pts, d_26, "-o", color="#1b9e77", lw=2.0, ms=5.6, label=r"$B_{1g}$ ($d$), W90 $U=2.6$ eV")
    ax2.plot(y_pts, s_26, "-s", color="#2b8cbe", lw=1.7, ms=5.0, label=r"$A_{1g}$ ($s_\pm$), W90 $U=2.6$ eV")
    ax2.plot(y_18, d_18, "--^", color="#1b9e77", mfc="white", mew=1.3, lw=1.35, ms=5.6, label=r"$B_{1g}$ ($d$), W90 $U=1.8$ eV")
    ax2.plot(y_18, s_18, "--v", color="#2b8cbe", mfc="white", mew=1.3, lw=1.35, ms=5.2, label=r"$A_{1g}$ ($s_\pm$), W90 $U=1.8$ eV")

    # Show nk=16 check at y=0.7, U=2.6 eV as subtle diamond
    ax2.scatter([0.725], [w90["y0p7_U2p6_nk16"]["lambda_b1g"]], marker="D", s=26, color="#005a32", zorder=7)
    ax2.scatter([0.725], [w90["y0p7_U2p6_nk16"]["lambda_a1g"]], marker="D", s=26, color="#08519c", zorder=7)
    ax2.annotate("0.74\n($\\alpha_S=0.97$)", (0.7, 0.743), xytext=(-32, 6), textcoords="offset points",
                 fontsize=6.2, fontweight="bold", color="#005a32", ha="center")
    ax2.annotate("Diamonds ($n_k=16$):\n0.73 vs 0.55", (0.725, 0.545), xytext=(-52, -74), textcoords="offset points",
                 fontsize=5.9, color="#333333", ha="center",
                 bbox=dict(boxstyle="round,pad=0.2", fc="#f8f9fa", ec="#cccccc", lw=0.6),
                 arrowprops=dict(arrowstyle="->", color="#555555", lw=0.75))

    ax2.set_xlim(-0.06, 0.80)
    ax2.set_ylim(0.0, 0.94)
    ax2.set_xticks([0.0, 0.25, 0.50, 0.70])
    ax2.set_xlabel(r"La doping $y$ in $\mathrm{La}_{1+y}\mathrm{Ba}_{2-y}\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$")
    ax2.set_ylabel(r"FLEX eigenvalue $\lambda$ (100 K)")
    ax2.set_title("Cap-free W90 $d$-wave crossover", fontsize=8.2, pad=5)
    ax2.legend(loc="upper left", frameon=False, fontsize=5.9, handlelength=1.6, labelspacing=0.20)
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
    print("Generated all 4 v2.1 publication figures (Wannier90 + Ccce/A2_1am + La/Ba swap) in paper/")


if __name__ == "__main__":
    main()
