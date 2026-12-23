"""Generate all 7 publication-grade v4.0 Nature-style figures (Main Figs. 1-4 and Extended Data Figs. 1-3).

Visual grammar (Nature artwork spec + Bhatt et al. 2026 style):
  - Width: 183 mm (Main), 180 mm (Extended Data)
  - Typeface: Arial / Helvetica / Liberation Sans / DejaVu Sans, embedded vector fonts (Type 42)
  - Panel letters: 8 pt bold upright lowercase; axis labels 7 pt; ticks 6.3 pt; legends 6.0-6.5 pt
  - Okabe-Ito colour grammar: blue #0072B2 (d_{x2-y2}, A1g), vermilion #D55E00 (d_{z2}, B1g),
    green #009E73 (secondary), purple #CC79A7 (B2g), orange #E69F00 (A2g), dark grey #555555 (Eu)
  - Exports vector PDF + 600-DPI PNG for visual inspection into paper/
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from sc_discover.rpa_bilayer import (
    LA3NI2O7_20GPA_TB,
    build_h4_grid,
    solve_chemical_potential,
)
from scripts.run_v31_w90_flex import h2d, hoppings, isolated
from scripts.archive_v40_ws_bound import eval_hk, parse_hr_and_wsvec

OUT_DIR = ROOT / "paper"
V4_DIR = ROOT / "results/phase10_v4_out"

MM_TO_IN = 1.0 / 25.4

# Okabe-Ito fixed colour grammar
C_BLUE = "#0072B2"
C_VERM = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_ORANGE = "#E69F00"
C_DGREY = "#555555"
C_GREY = "#888888"
C_LGREY = "#E6E6E6"

CMAP_DIV = LinearSegmentedColormap.from_list(
    "oi_blue_white_verm", ["#005B96", "#0072B2", "#8EC4E8", "#FFFFFF", "#F4A582", "#D55E00", "#9E3B00"]
)
CMAP_ORB = LinearSegmentedColormap.from_list(
    "oi_x2_to_z2", ["#0072B2", "#4BA3D6", "#9E9E9E", "#E68A4C", "#D55E00"]
)

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 7.0,
    "axes.titlesize": 7.2,
    "axes.titleweight": "normal",
    "axes.labelsize": 7.0,
    "xtick.labelsize": 6.3,
    "ytick.labelsize": 6.3,
    "legend.fontsize": 6.2,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.6,
    "ytick.major.size": 2.6,
    "xtick.major.pad": 2.2,
    "ytick.major.pad": 2.2,
    "axes.labelpad": 2.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "mathtext.default": "regular",
})


def _panel_label(ax: plt.Axes, letter: str, dx_mm: float = -7.0, dy_mm: float = 2.0) -> None:
    """Place crisp 8 pt bold upright lowercase panel label at consistent offset."""
    fig = ax.figure
    bbox = ax.get_position()
    fw_mm = fig.get_figwidth() / MM_TO_IN
    fh_mm = fig.get_figheight() / MM_TO_IN
    fx = bbox.x0 + dx_mm / fw_mm
    fy = bbox.y1 + dy_mm / fh_mm
    fig.text(fx, fy, letter, fontsize=8.0, fontweight="bold", va="bottom", ha="left", color="#000000")


def _save_fig(fig: plt.Figure, stem: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf = OUT_DIR / f"{stem}.pdf"
    png = OUT_DIR / f"{stem}.png"
    fig.savefig(pdf, format="pdf")
    fig.savefig(png, format="png", dpi=600)
    plt.close(fig)
    print(f"[OK] Saved {pdf.name} + {png.name}", flush=True)


def _periodic_bvs_i4mmm(a: float, c: float, z_ba_sim: float, z_ni: float, z_f: float, z_oeq: float) -> tuple[list[float], float]:
    """Compute exact periodic BVS (4.0 A cutoff) for I4/mmm LaBa2Ni2O5F2."""
    cell = np.diag([a, a, c])
    # Conventional 24-atom cell (2 f.u.)
    shifts = [(0.0, 0.0, 0.0), (0.5, 0.5, 0.5)]
    base = [
        ("La", [(0.5, 0.5, 0.0)]),
        ("Ba", [(0.5, 0.5, z_ba_sim), (0.5, 0.5, 1.0 - z_ba_sim)]),
        ("Ni", [(0.0, 0.0, z_ni), (0.0, 0.0, 1.0 - z_ni)]),
        ("Oap", [(0.0, 0.0, 0.0)]),
        ("F", [(0.0, 0.0, z_f), (0.0, 0.0, 1.0 - z_f)]),
        ("Oeq", [(0.5, 0.0, z_oeq), (0.0, 0.5, z_oeq), (0.5, 0.0, 1.0 - z_oeq), (0.0, 0.5, 1.0 - z_oeq)]),
    ]
    sp, frac = [], []
    for el, coords in base:
        for bx, by, bz in coords:
            for sx, sy, sz in shifts:
                sp.append(el)
                frac.append([(bx + sx) % 1.0, (by + sy) % 1.0, (bz + sz) % 1.0])
    frac = np.array(frac, float)

    def bv(r: float, r0: float) -> float:
        return math.exp((r0 - r) / 0.37)

    def pair_bv(e1: str, e2: str, d: float) -> float:
        k1 = "O" if e1.startswith("O") else e1
        k2 = "O" if e2.startswith("O") else e2
        p = {k1, k2}
        if p == {"La", "O"}: return bv(d, 2.172)
        if p == {"La", "F"}: return bv(d, 2.025)
        if p == {"Ba", "O"}: return bv(d, 2.285)
        if p == {"Ba", "F"}: return bv(d, 2.188)
        if p == {"Ni", "O"}: return 0.5 * (bv(d, 1.654) + bv(d, 1.750))
        if p == {"Ni", "F"}: return 0.5 * (bv(d, 1.596) + bv(d, 1.580))
        return 0.0

    ideal = {"La": 3.0, "Ba": 2.0, "Ni": 2.5, "Oap": 2.0, "Oeq": 2.0, "F": 1.0}
    anions = {"Oap", "Oeq", "F"}
    bvs = []
    for i in range(len(sp)):
        s = 0.0
        for j in range(len(sp)):
            if i == j or (sp[i] in anions) == (sp[j] in anions):
                continue
            df = frac[j] - frac[i]
            for ix in (-1, 0, 1):
                for iy in (-1, 0, 1):
                    for iz in (-1, 0, 1):
                        d = float(np.linalg.norm((df + np.array([ix, iy, iz])) @ cell))
                        if 0.5 < d < 4.0:
                            s += pair_bv(sp[i], sp[j], d)
        bvs.append(s)
    gii = math.sqrt(float(np.mean([(bvs[i] - ideal[sp[i]]) ** 2 for i in range(len(sp))])))
    by_el = {k: float(np.mean([bvs[i] for i in range(len(sp)) if sp[i] == k])) for k in ["La", "Ba", "Ni", "Oap", "Oeq", "F"]}
    return [by_el["La"], by_el["Ba"], by_el["Ni"], by_el["Oap"], by_el["Oeq"], by_el["F"]], gii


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
    return [bvs[0], bvs[1], bvs[3], bvs[5], bvs[8], bvs[6]], gii


# =============================================================================
# MAIN FIG. 1 | Outer fluorination preserves the inner nickel-oxygen bridge
# Dimensions: 183 x 110 mm, 4 panels (a-d)
# =============================================================================
def generate_fig1() -> None:
    vc = json.loads((V4_DIR / "v4_lbnof_pbeu_vcrelax_zmodes.json").read_text())["vcrelax"]
    sr55 = json.loads((V4_DIR / "v31_converged_hull_55ry.json").read_text())["ni_phases"]["LaSr2Ni2O5F2"]["scf_55ry"]
    ccce = json.loads((V4_DIR / "v31_ccce_relaxed_bands.json").read_text())["ccce_relaxed_afm"]
    st2a = json.loads((ROOT / "results/phase10_stage2_anion_tilt_out/phase10_stage2a_anion_tilt_results.json").read_text())["anion_site_preference"]

    a = float(vc["a_a"])
    c = float(vc["c_a"])
    zw = vc["z_wyckoff"]
    z_ba_sim = float(zw["Ba_4e"])
    z_ni = float(zw["Ni_4e"])
    z_f = float(zw["F_4e"])
    z_oeq = float(zw["Oeq_8g"])

    fig = plt.figure(figsize=(183.0 * MM_TO_IN, 110.0 * MM_TO_IN))
    # Explicit mm-accurate placement for generous 6-7 mm gutters
    ax_a = fig.add_axes([0.025, 0.06, 0.415, 0.87])
    ax_b = fig.add_axes([0.505, 0.54, 0.215, 0.39])
    ax_c = fig.add_axes([0.785, 0.56, 0.195, 0.36])
    ax_d = fig.add_axes([0.525, 0.11, 0.455, 0.33])

    # ---- Panel a: side view from -y (+x right, +z up, origin at inner O) ----
    # Build one bilayer centred at z=0 (O_ap at (0,0,0), Ni at (0,0,+/-z_ni*c), F at (0,0,+/-z_f*c),
    # O_eq at (+/-0.5a,0,+/-z_oeq*c) & (0,+/-0.5a,+/-z_oeq*c), La at (+/-0.5a,+/-0.5a,0),
    # Ba at (+/-0.5a,+/-0.5a,+/- (0.5-z_ba_sim)*c)) -> wait: verify Ba z relative to O_ap!
    # In v4_lbnof: Oap=(0,0,0), Ni=(0,0,0.08472), Oeq=(0.5,0,0.08854), F=(0,0,0.20512),
    # La=(0.5,0.5,0), Ba=(0.5,0.5,0.17061) (since Ba_4e in sim frame is 0.17061 -> d(Ba-Oeq)=2.699 A!).
    # Verify: dz(Ba-Oeq) = (0.17061 - 0.08854)*22.652 = 1.859 A; dx = 0.5*3.914 = 1.957 A -> d = sqrt(1.859^2+1.957^2) = 2.699 A! EXACT!
    atoms = []
    seen = []
    def add_pt(el: str, fx: float, fy: float, fz: float):
        if -0.55 <= fx <= 1.05 and -0.55 <= fy <= 0.55 and -0.24 <= fz <= 0.24:
            p = np.array([fx * a, fy * a, fz * c], float)
            if not any(np.linalg.norm(p - q) < 0.08 for q in seen):
                seen.append(p)
                atoms.append((el, p))

    for ix in (-1, 0, 1):
        for iy in (-1, 0, 1):
            add_pt("Oap", ix, iy, 0.0)
            for sgn in (-1.0, 1.0):
                add_pt("Ni", ix, iy, sgn * z_ni)
                add_pt("F", ix, iy, sgn * z_f)
                add_pt("Oeq", ix + 0.5, iy, sgn * z_oeq)
                add_pt("Oeq", ix, iy + 0.5, sgn * z_oeq)
            add_pt("La", ix + 0.5, iy + 0.5, 0.0)
            for sgn in (-1.0, 1.0):
                add_pt("Ba", ix + 0.5, iy + 0.5, sgn * z_ba_sim)

    # Side view from -y with gentle 12 deg yaw and 6 deg pitch so pyramids read 3D without obscuring 180 deg bridge
    yaw = math.radians(13.0)
    pitch = math.radians(6.5)
    u_vec = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    v_vec = np.array([-math.sin(pitch) * math.sin(yaw), math.sin(pitch) * math.cos(yaw), math.cos(pitch)])
    w_vec = np.array([-math.cos(pitch) * math.sin(yaw), math.cos(pitch) * math.cos(yaw), -math.sin(pitch)])
    # Depth: viewer is at -y, so smaller y is CLOSER (larger zorder -> depth = -w_vec)
    def proj(p: np.ndarray) -> tuple[float, float, float]:
        return float(p @ u_vec), float(p @ v_vec), float(-p @ w_vec)

    # Filter to clean single-column bilayer motif: x in [-0.55a, 1.05a], y in [-0.55a, 0.55a]
    renderables = []
    # Highlight the central NiO5 square pyramids at x=0, y=0
    oap0 = np.array([0.0, 0.0, 0.0])
    for sgn in (-1.0, 1.0):
        ni_c = np.array([0.0, 0.0, sgn * z_ni * c])
        oeqs = [
            np.array([0.5 * a, 0.0, sgn * z_oeq * c]),
            np.array([0.0, 0.5 * a, sgn * z_oeq * c]),
            np.array([-0.5 * a, 0.0, sgn * z_oeq * c]),
            np.array([0.0, -0.5 * a, sgn * z_oeq * c]),
        ]
        faces = [
            (oeqs[0], oeqs[1], oeqs[2], oeqs[3]),
            (oap0, oeqs[0], oeqs[1]),
            (oap0, oeqs[1], oeqs[2]),
            (oap0, oeqs[2], oeqs[3]),
            (oap0, oeqs[3], oeqs[0]),
        ]
        for fc in faces:
            pts2 = [proj(p) for p in fc]
            avg_d = float(np.mean([p[2] for p in pts2]))
            renderables.append((avg_d - 0.08, "poly", [(p[0], p[1]) for p in pts2]))

    # Bonds
    for i, (ea, pa) in enumerate(atoms):
        for j in range(i + 1, len(atoms)):
            eb, pb = atoms[j]
            d = float(np.linalg.norm(pa - pb))
            pair = {ea, eb}
            if pair in ({"Ni", "Oap"}, {"Ni", "Oeq"}) and d < 2.15:
                u1, v1, d1 = proj(pa)
                u2, v2, d2 = proj(pb)
                renderables.append((0.5 * (d1 + d2), "bond_nio", (u1, v1, u2, v2)))
            elif pair == {"Ni", "F"} and 2.5 < d < 2.9:
                u1, v1, d1 = proj(pa)
                u2, v2, d2 = proj(pb)
                renderables.append((0.5 * (d1 + d2), "bond_nif", (u1, v1, u2, v2)))

    # Matte Okabe-Ito-harmonized atom colours (no glossy bubble highlight)
    atom_style = {
        "La": ("#009E73", 0.42),
        "Ba": ("#56B4E9", 0.46),
        "Ni": ("#0072B2", 0.30),
        "Oap": ("#D55E00", 0.23),
        "Oeq": ("#E68A4C", 0.21),
        "F": ("#E69F00", 0.25),
    }
    for el, p in atoms:
        u, v, d = proj(p)
        renderables.append((d, "atom", (el, u, v)))

    renderables.sort(key=lambda x: x[0])
    for idx, (_, kind, payload) in enumerate(renderables):
        zord = 2.0 + idx * 0.01
        if kind == "poly":
            ax_a.add_patch(Polygon(payload, closed=True, facecolor="#8EC4E8", edgecolor=C_BLUE, lw=0.65, alpha=0.28, zorder=zord))
        elif kind == "bond_nio":
            u1, v1, u2, v2 = payload
            ax_a.plot([u1, u2], [v1, v2], color="#222222", lw=1.15, zorder=zord)
        elif kind == "bond_nif":
            u1, v1, u2, v2 = payload
            ax_a.plot([u1, u2], [v1, v2], color="#8C4E00", lw=0.95, ls=(0, (2.5, 2.0)), zorder=zord)
        elif kind == "atom":
            el, u, v = payload
            col, rad = atom_style[el]
            ax_a.add_patch(Circle((u, v), rad, facecolor=col, edgecolor="#222222", lw=0.45, zorder=zord))

    # Crisp crystallographic callouts on right side of column x=a
    u_col, v_oap, _ = proj(np.array([a, 0.0, 0.0]))
    _, v_ni_t, _ = proj(np.array([a, 0.0, z_ni * c]))
    _, v_f_t, _ = proj(np.array([a, 0.0, z_f * c]))
    _, v_ni_b, _ = proj(np.array([a, 0.0, -z_ni * c]))
    u0, v0, _ = proj(np.array([0.0, 0.0, 0.0]))
    ux_a, vx_a, _ = proj(np.array([a, 0.0, 0.0]))

    # Dimension brackets on right
    xb = u_col + 1.05
    # Ni-O_ap = 1.919 A
    ax_a.plot([xb - 0.14, xb, xb, xb - 0.14], [v_oap + 0.06, v_oap + 0.06, v_ni_t - 0.06, v_ni_t - 0.06], color="#222222", lw=0.6)
    ax_a.text(xb + 0.14, 0.5 * (v_oap + v_ni_t), "Ni–O$_{\\mathrm{ap}}$\n1.919 Å", fontsize=6.0, va="center", ha="left", color="#111111")
    # Ni...F = 2.727 A
    ax_a.plot([xb - 0.14, xb, xb, xb - 0.14], [v_ni_t + 0.06, v_ni_t + 0.06, v_f_t - 0.06, v_f_t - 0.06], color="#8C4E00", lw=0.6)
    ax_a.text(xb + 0.14, 0.5 * (v_ni_t + v_f_t), "Ni···F\n2.727 Å", fontsize=6.0, va="center", ha="left", color="#8C4E00")
    # 180 deg bridge callout on lower half
    ax_a.text(u_col + 0.48, v_oap - 0.65, "180°", fontsize=6.2, fontweight="bold", color=C_VERM, va="center", ha="left")
    ax_a.annotate("", xy=(u_col + 0.14, v_oap - 0.05), xytext=(u_col + 0.45, v_oap - 0.55),
                  arrowprops=dict(arrowstyle="->", color=C_VERM, lw=0.6, shrinkA=0, shrinkB=2))
    # Lattice parameter a = 3.914 A along bottom
    y_dim = -5.75
    ax_a.annotate("", xy=(ux_a, y_dim), xytext=(u0, y_dim),
                  arrowprops=dict(arrowstyle="<->", color="#222222", lw=0.65))
    ax_a.text(0.5 * (u0 + ux_a), y_dim - 0.38, "$a = 3.914$ Å", fontsize=6.2, ha="center", va="top")

    # Small orientation triad in bottom-left
    ox, oy = -2.45, -5.85
    ax_a.annotate("", xy=(ox + 0.95, oy), xytext=(ox, oy), arrowprops=dict(arrowstyle="->", color="#333333", lw=0.65))
    ax_a.annotate("", xy=(ox, oy + 0.95), xytext=(ox, oy), arrowprops=dict(arrowstyle="->", color="#333333", lw=0.65))
    ax_a.text(ox + 1.05, oy, "$x$", fontsize=6.0, va="center", ha="left")
    ax_a.text(ox, oy + 1.05, "$z$", fontsize=6.0, va="bottom", ha="center")

    # Clean element legend along top of panel a
    leg_items = [("La", "#009E73"), ("Ba", "#56B4E9"), ("Ni", "#0072B2"), ("O$_{\\mathrm{ap}}$", "#D55E00"), ("O$_{\\mathrm{eq}}$", "#E68A4C"), ("F", "#E69F00")]
    for k, (lbl, col) in enumerate(leg_items):
        lx = -2.55 + k * 1.55
        ly = 5.75
        ax_a.add_patch(Circle((lx, ly), 0.21, facecolor=col, edgecolor="#222222", lw=0.4, zorder=30))
        ax_a.text(lx + 0.30, ly, lbl, fontsize=5.8, va="center", ha="left", color="#111111")

    ax_a.set_xlim(-2.95, 7.25)
    ax_a.set_ylim(-6.55, 6.35)
    ax_a.set_aspect("equal")
    ax_a.axis("off")

    # ---- Panel b: Top view from +z (+x right, +y up), 2x2 Ni plaquettes, TRUE 4.94 deg Ccce ----
    theta_rad = math.radians(float(ccce["theta_rot_deg"]))
    d_eq = float(ccce["d_ni_oeq_a"])
    half_s = a / 2.0
    # 2x2 Ni plaquettes at (0,0), (a,0), (0,a), (a,a)
    for ix in (0, 1):
        for iy in (0, 1):
            cx, cy = ix * a, iy * a
            checker = 1.0 if (ix + iy) % 2 == 0 else -1.0
            for layer_sgn, col, ls, alpha_f, zord in [(-1.0, C_VERM, "--", 0.10, 2.0), (1.0, C_BLUE, "-", 0.16, 4.0)]:
                ang = layer_sgn * checker * theta_rad
                # True rotated O_eq positions around (cx, cy)
                pts = []
                for base_ang in (0.0, math.pi / 2, math.pi, 3 * math.pi / 2):
                    r_xy = half_s / math.cos(theta_rad)
                    pts.append((cx + r_xy * math.cos(base_ang + ang), cy + r_xy * math.sin(base_ang + ang)))
                ax_b.add_patch(Polygon(pts, closed=True, facecolor=col, edgecolor=col, lw=0.95, ls=ls, alpha=alpha_f, zorder=zord))
                xs = [p[0] for p in pts] + [pts[0][0]]
                ys = [p[1] for p in pts] + [pts[0][1]]
                ax_b.plot(xs, ys, color=col, lw=0.95, ls=ls, zorder=zord + 0.5)
                if layer_sgn > 0:
                    for px, py in pts:
                        ax_b.add_patch(Circle((px, py), 0.16, facecolor="#E68A4C", edgecolor="#222222", lw=0.35, zorder=6.0))
            ax_b.add_patch(Circle((cx, cy), 0.24, facecolor=C_BLUE, edgecolor="#222222", lw=0.45, zorder=7.0))

    # Curved rotation arrows on (0,0) plaquette
    arr_up = FancyArrowPatch((0.55, 0.55), (-0.55, 0.55), connectionstyle="arc3,rad=0.45",
                             arrowstyle="-|>", mutation_scale=6.5, lw=0.85, color=C_BLUE, zorder=9)
    arr_dn = FancyArrowPatch((-0.55, -0.55), (0.55, -0.55), connectionstyle="arc3,rad=0.45",
                             arrowstyle="-|>", mutation_scale=6.5, lw=0.85, color=C_VERM, ls="--", zorder=9)
    ax_b.add_patch(arr_up)
    ax_b.add_patch(arr_dn)
    ax_b.text(0.5 * a, -2.35, "$Ccce$ ($\\theta = 4.94^\\circ$, true scale)\nNi–O$_{\\mathrm{ap}} = 1.923$ Å", fontsize=5.8, ha="center", va="top")
    # Clean non-overlapping legend above top edge
    ax_b.plot([-2.15, -1.25], [a + 2.45, a + 2.45], color=C_BLUE, lw=0.95)
    ax_b.text(-1.10, a + 2.45, "Upper", fontsize=5.8, va="center", ha="left")
    ax_b.plot([2.20, 3.10], [a + 2.45, a + 2.45], color=C_VERM, lw=0.95, ls="--")
    ax_b.text(3.25, a + 2.45, "Lower", fontsize=5.8, va="center", ha="left")
    ax_b.set_xlim(-2.45, a + 2.45)
    ax_b.set_ylim(-3.45, a + 2.95)
    ax_b.set_aspect("equal")
    ax_b.axis("off")

    # ---- Panel c: Fluorine site preference (horizontal bars, 0 to 0.95 eV/f.u.) ----
    # Compute from raw e_tot_ev so 0.810516 rounds strictly to +0.811 (avoiding 0.8105 banker's rounding)
    r_out = float(st2a["runs"]["LaBa2Ni2O5F2_outer_F2"]["e_tot_ev"])
    de_in = float(st2a["runs"]["LaBa2Ni2O5F2_inner_F_swap"]["e_tot_ev"]) - r_out
    de_eq = float(st2a["runs"]["LaBa2Ni2O5F2_eq_F_swap"]["e_tot_ev"]) - r_out
    cats_c = ["Outer F\n(reference)", "Bridge F\n(inner)", "Equatorial F\n(plane)"]
    vals_c = [0.0, de_in, de_eq]
    cols_c = [C_BLUE, C_VERM, C_ORANGE]
    y_pos = np.arange(len(cats_c))
    ax_c.barh(y_pos, vals_c, height=0.55, color=cols_c, edgecolor="#222222", linewidth=0.5, alpha=0.88)
    ax_c.scatter([0.0], [0.0], color=C_BLUE, s=16, zorder=5)
    ax_c.text(0.04, 0.0, "0.000", fontsize=5.8, va="center", ha="left", color=C_BLUE, fontweight="bold")
    ax_c.text(de_in + 0.03, 1.0, f"+{de_in:.3f}", fontsize=5.8, va="center", ha="left")
    ax_c.text(de_eq + 0.03, 2.0, f"+{de_eq:.3f}", fontsize=5.8, va="center", ha="left")
    ax_c.set_yticks(y_pos)
    ax_c.set_yticklabels(cats_c, fontsize=6.0)
    ax_c.invert_yaxis()
    ax_c.set_xlim(0.0, 1.06)
    ax_c.set_xticks([0.0, 0.3, 0.6, 0.9])
    ax_c.set_xlabel("$\\Delta E$ (eV per f.u.)")

    # ---- Panel d: Bond-valence mismatch V - V_formal across Ba I4/mmm, Ba Ccce, Sr I4/mmm ----
    bvs_ba_i4, gii_ba_i4 = _periodic_bvs_i4mmm(a, c, z_ba_sim, z_ni, z_f, z_oeq)
    bvs_sr_i4, gii_sr_i4 = _periodic_bvs_sr(sr55)
    cc_bvs = ccce["bvs"]
    ps = cc_bvs["per_site"]
    # Order in 24-at Ccce cell: 0=La, 1=O_ap, 2..3=Ba, 4..5=Ni, 6..7=F, 8..11=O_eq
    bvs_ba_ccce = [float(ps[0]), float(cc_bvs["by_element_mean"]["Ba"]), float(cc_bvs["by_element_mean"]["Ni"]),
                   float(ps[1]), float(ps[8]), float(cc_bvs["by_element_mean"]["F"])]
    gii_ba_ccce = float(cc_bvs["gii_vu"])
    formal = np.array([3.0, 2.0, 2.5, 2.0, 2.0, 1.0])

    d_ba_i4 = np.array(bvs_ba_i4) - formal
    d_ba_cc = np.array(bvs_ba_ccce) - formal
    d_sr_i4 = np.array(bvs_sr_i4) - formal

    x = np.arange(6)
    offs = [-0.20, 0.0, 0.20]
    series = [
        (d_ba_i4, C_BLUE, "o", f"Ba $I4/mmm$ (GII = {gii_ba_i4:.3f})"),
        (d_ba_cc, C_VERM, "D", f"Ba $Ccce$ (GII = {gii_ba_ccce:.3f})"),
        (d_sr_i4, C_GREEN, "s", f"Sr $I4/mmm$ (GII = {gii_sr_i4:.3f})"),
    ]
    ax_d.axhline(0.0, color=C_GREY, lw=0.65, ls="--", zorder=1)
    for (vals, col, mk, lbl), dx in zip(series, offs):
        xs = x + dx
        for xi, yi in zip(xs, vals):
            ax_d.plot([xi, xi], [0.0, yi], color=col, lw=0.9, alpha=0.8, zorder=2)
        ax_d.scatter(xs, vals, color=col, marker=mk, s=22, edgecolors="#222222", linewidths=0.4, label=lbl, zorder=4)

    ax_d.annotate("La underbonding\n($-0.67$ to $-0.74$ v.u.)", xy=(0.25, -0.71), xytext=(1.25, -0.68),
                  fontsize=5.8, color="#222222", va="center",
                  arrowprops=dict(arrowstyle="->", color="#444444", lw=0.55, shrinkA=2, shrinkB=3))
    ax_d.set_xticks(x)
    ax_d.set_xticklabels(["La", "Ba/Sr", "Ni", "O$_{\\mathrm{ap}}$", "O$_{\\mathrm{eq}}$", "F"])
    ax_d.set_xlim(-0.55, 5.55)
    ax_d.set_ylim(-0.85, 0.35)
    ax_d.set_yticks([-0.8, -0.6, -0.4, -0.2, 0.0, 0.2])
    ax_d.set_ylabel("$V - V_{\\mathrm{formal}}$ (v.u.)")
    ax_d.legend(loc="lower right", frameon=False, handletextpad=0.3, borderaxespad=0.3)

    _panel_label(ax_a, "a", dx_mm=-2.5, dy_mm=1.0)
    _panel_label(ax_b, "b", dx_mm=-4.5, dy_mm=1.5)
    _panel_label(ax_c, "c", dx_mm=-7.5, dy_mm=2.5)
    _panel_label(ax_d, "d", dx_mm=-8.5, dy_mm=2.0)

    _save_fig(fig, "fig1_structure_site")


# =============================================================================
# MAIN FIG. 3 | Interlayer hopping and the loss of the d_{z^2} pocket
# Dimensions: 183 x 132 mm, 6 panels (a-f)
# =============================================================================
def generate_fig3() -> None:
    v31m = json.loads((V4_DIR / "v31_matched_tilts.json").read_text())["i4mmm_heldout_bands_55ry"]
    gdata = json.loads((V4_DIR / "v40_gamma_phase_and_ccce_bound.json").read_text())["fig3d_lifshitz"]
    ws_bnd = json.loads((V4_DIR / "v40_ccce_ws_bound.json").read_text())["models"]["rot_hr_ws"]["bound_128x128x24"]

    fig = plt.figure(figsize=(183.0 * MM_TO_IN, 132.0 * MM_TO_IN))
    # Row 1: a (41%), b (23%), c (23%) + narrow orbital colorbar
    ax_a = fig.add_axes([0.065, 0.57, 0.365, 0.37])
    ax_b = fig.add_axes([0.485, 0.59, 0.205, 0.33])
    ax_c = fig.add_axes([0.725, 0.59, 0.205, 0.33])
    cax_orb = fig.add_axes([0.942, 0.59, 0.011, 0.33])
    # Row 2: d (24%), e (24%), f (23%) with generous gutter after cax_d
    ax_d = fig.add_axes([0.065, 0.10, 0.220, 0.34])
    cax_d = fig.add_axes([0.292, 0.10, 0.010, 0.34])
    ax_e = fig.add_axes([0.450, 0.10, 0.230, 0.34])
    ax_f = fig.add_axes([0.755, 0.10, 0.225, 0.34])

    # ---- Panel a: Tetragonal W90 bands vs 31-pt PAW (E_F^SCF = 10.3878 eV; already shifted in hoppings()) ----
    hops, _ = hoppings()
    h_iso = isolated(hops)

    # Build dense Gamma-X-M-Gamma path (lengths 1 : 1 : sqrt(2))
    n_seg = 120
    s1 = np.linspace(0.0, 1.0, n_seg, endpoint=False)
    s2 = np.linspace(0.0, 1.0, n_seg, endpoint=False)
    s3 = np.linspace(0.0, 1.0, int(round(n_seg * math.sqrt(2))) + 1)
    k_list = (
        [(math.pi * t, 0.0) for t in s1]
        + [(math.pi, math.pi * t) for t in s2]
        + [(math.pi * (1.0 - t), math.pi * (1.0 - t)) for t in s3]
    )
    x_path = np.concatenate([
        s1,
        1.0 + s2,
        2.0 + math.sqrt(2) * s3,
    ])
    e_w90 = np.zeros((len(k_list), 4))
    w_z2 = np.zeros((len(k_list), 4))
    for i, (kx, ky) in enumerate(k_list):
        hk = h2d(h_iso, kx, ky)
        ev, vec = np.linalg.eigh(hk)
        e_w90[i] = ev
        w_z2[i] = np.abs(vec[0, :]) ** 2 + np.abs(vec[2, :]) ** 2

    for b in range(4):
        pts = np.array([x_path, e_w90[:, b]]).T.reshape(-1, 1, 2)
        segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
        lc = LineCollection(segs, cmap=CMAP_ORB, norm=plt.Normalize(0.0, 1.0), linewidths=1.35, zorder=3)
        lc.set_array(0.5 * (w_z2[:-1, b] + w_z2[1:, b]))
        ax_a.add_collection(lc)

    # Overlay 31-pt PAW bands (open black circles)
    paw_x, paw_e = [], []
    # Path indices 0..10 (G->X), 10..20 (X->M), 20..30 (M->G)
    for pt in v31m["path"]:
        idx = int(pt["k_idx"])
        if idx <= 10:
            xp = idx / 10.0
        elif idx <= 20:
            xp = 1.0 + (idx - 10) / 10.0
        else:
            xp = 2.0 + math.sqrt(2) * (idx - 20) / 10.0
        for bd in pt["bands"]:
            if float(bd["w_dz2"]) + float(bd["w_dx2"]) >= 0.25:
                ee = float(bd["e_minus_ef_ev"])
                if -1.30 <= ee <= 2.65:
                    paw_x.append(xp)
                    paw_e.append(ee)
    ax_a.scatter(paw_x, paw_e, s=11, facecolors="none", edgecolors="#111111", linewidths=0.55, zorder=4, label="PAW")
    ax_a.axhline(0.0, color=C_GREY, lw=0.6, ls="--", zorder=1)
    for xv in (1.0, 2.0):
        ax_a.axvline(xv, color=C_LGREY, lw=0.6, zorder=0)
    ax_a.set_xlim(0.0, 2.0 + math.sqrt(2))
    ax_a.set_ylim(-1.30, 2.65)
    ax_a.set_xticks([0.0, 1.0, 2.0, 2.0 + math.sqrt(2)])
    ax_a.set_xticklabels(["$\\Gamma$", "$X$", "$M$", "$\\Gamma$"])
    ax_a.set_ylabel("$E - E_{\\mathrm{F}}^{\\mathrm{SCF}}$ (eV)")
    ax_a.text(0.04, 0.94, "$\\Delta_{e_g} = 0.741$ eV\n$|t_\\perp^z| = 0.716$ eV",
              transform=ax_a.transAxes, fontsize=5.9, va="top", ha="left",
              bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="none", alpha=0.85))
    ax_a.legend(loc="upper right", frameon=False, markerscale=1.0, handletextpad=0.2)

    # ---- Panels b & c: 512^2 zero-T fixed-filling (n_e = 3) Fermi surfaces ----
    nk_fs = 512
    k1d = np.linspace(-math.pi, math.pi, nk_fs, endpoint=False)
    kx_g, ky_g = np.meshgrid(k1d, k1d, indexing="ij")

    def plot_fs(ax: plt.Axes, evals: np.ndarray, wz2_g: np.ndarray, mu: float, labels: list[tuple[str, float, float]]):
        k_ext = np.linspace(-1.0, 1.0, nk_fs + 1)
        for b in range(4):
            z = np.pad(evals[:, :, b] - mu, ((0, 1), (0, 1)), mode="wrap")
            w = np.pad(wz2_g[:, :, b], ((0, 1), (0, 1)), mode="wrap")
            cs = ax.contour(k_ext, k_ext, z.T, levels=[0.0], linewidths=0.0)
            for segs in cs.allsegs[0]:
                if len(segs) < 2:
                    continue
                # Bilinear weight lookup
                ix = np.clip(((segs[:, 0] + 1.0) * 0.5 * nk_fs).astype(int), 0, nk_fs)
                iy = np.clip(((segs[:, 1] + 1.0) * 0.5 * nk_fs).astype(int), 0, nk_fs)
                wv = w[ix, iy]
                pts = segs.reshape(-1, 1, 2)
                lsegs = np.concatenate([pts[:-1], pts[1:]], axis=1)
                lc = LineCollection(lsegs, cmap=CMAP_ORB, norm=plt.Normalize(0.0, 1.0), linewidths=1.35, zorder=3)
                lc.set_array(0.5 * (wv[:-1] + wv[1:]))
                ax.add_collection(lc)
        ax.set_xlim(-1.0, 1.0)
        ax.set_ylim(-1.0, 1.0)
        ax.set_xticks([-1, 0, 1])
        ax.set_yticks([-1, 0, 1])
        ax.set_xlabel("$k_x/\\pi$")
        ax.set_aspect("equal")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(True)
            ax.spines[sp].set_linewidth(0.5)
        for txt, tx, ty in labels:
            ax.text(tx, ty, txt, fontsize=6.5, fontweight="bold", ha="center", va="center", color="#111111")

    def _mu_zero_t(evals_3d: np.ndarray, n_elec: float = 3.0) -> float:
        e_sorted = np.sort(evals_3d.ravel())
        n_occ = int(round(len(e_sorted) * (n_elec / 8.0)))
        return float(0.5 * (e_sorted[n_occ - 1] + e_sorted[n_occ]))

    # Oxide (Luo 29.5 GPa)
    h_luo = build_h4_grid(LA3NI2O7_20GPA_TB, kx_g, ky_g)
    ev_luo, vec_luo = np.linalg.eigh(h_luo)
    mu_luo = _mu_zero_t(ev_luo, 3.0)
    wz2_luo = np.abs(vec_luo[:, :, 0, :]) ** 2 + np.abs(vec_luo[:, :, 2, :]) ** 2
    plot_fs(ax_b, ev_luo, wz2_luo, mu_luo, [("$\\alpha$", 0.0, 0.0), ("$\\beta$", 0.56, 0.56), ("$\\gamma$", 0.85, -0.82)])
    ax_b.set_ylabel("$k_y/\\pi$")
    ax_b.set_title("La$_3$Ni$_2$O$_7$ (Luo)", fontsize=6.6, pad=3.0)

    # Oxyfluoride (isolated W90)
    h_w90_g = np.zeros((nk_fs, nk_fs, 4, 4), dtype=np.complex128)
    for (rx, ry), mat in h_iso.items():
        phase = np.exp(1j * (rx * kx_g + ry * ky_g))
        h_w90_g += phase[:, :, None, None] * mat[None, None, :, :]
    h_w90_g = 0.5 * (h_w90_g + np.swapaxes(h_w90_g.conj(), -1, -2))
    ev_w90, vec_w90 = np.linalg.eigh(h_w90_g)
    mu_w90 = _mu_zero_t(ev_w90, 3.0)
    wz2_w90 = np.abs(vec_w90[:, :, 0, :]) ** 2 + np.abs(vec_w90[:, :, 2, :]) ** 2
    plot_fs(ax_c, ev_w90, wz2_w90, mu_w90, [("$\\alpha$", 0.0, 0.0), ("$\\beta$", 0.56, 0.56)])
    ax_c.set_yticklabels([])
    ax_c.set_title("LaBa$_2$Ni$_2$O$_5$F$_2$ (W90)", fontsize=6.6, pad=3.0)

    sm_orb = plt.cm.ScalarMappable(cmap=CMAP_ORB, norm=plt.Normalize(0.0, 1.0))
    cb_orb = fig.colorbar(sm_orb, cax=cax_orb)
    cb_orb.set_ticks([0.0, 0.5, 1.0])
    cb_orb.set_ticklabels(["$d_{x^2-y^2}$", "0.5", "$d_{z^2}$"])
    cb_orb.ax.tick_params(labelsize=5.8, length=2.0, pad=1.5)
    cb_orb.outline.set_linewidth(0.5)

    # ---- Panel d: Controlled Lifshitz map (Luo hopping background) ----
    lgrid = gdata["luo_lifshitz_grid"]
    d_arr = np.array(lgrid["deltas_ev"], float)
    t_arr = np.array(lgrid["tperps_ev"], float)
    eb_mat = np.array(lgrid["Eb_M_minus_mu_ev"], float) * 1000.0  # shape [tperp, delta], in meV

    im = ax_d.pcolormesh(d_arr, t_arr, eb_mat, cmap=CMAP_DIV,
                         norm=TwoSlopeNorm(vmin=-350.0, vcenter=0.0, vmax=350.0),
                         shading="auto", rasterized=True)
    ax_d.contour(d_arr, t_arr, eb_mat, levels=[0.0], colors="#111111", linewidths=0.9)

    ox_d, ox_t = 0.367, 0.635
    of_d, of_t = 0.741483, 0.715515
    ax_d.scatter([ox_d], [ox_t], s=26, color="#111111", marker="o", zorder=6)
    ax_d.scatter([of_d], [of_t], s=30, facecolors="white", edgecolors="#111111", linewidths=0.9, marker="D", zorder=6)
    # Two thin arrows showing independent parameter substitutions
    ax_d.annotate("", xy=(ox_d, of_t), xytext=(ox_d, ox_t + 0.008),
                  arrowprops=dict(arrowstyle="->", color="#222222", lw=0.65, shrinkA=1, shrinkB=2))
    ax_d.annotate("", xy=(of_d - 0.015, of_t), xytext=(ox_d + 0.010, of_t),
                  arrowprops=dict(arrowstyle="->", color="#222222", lw=0.65, shrinkA=1, shrinkB=2))
    ax_d.text(0.24, 0.48, "$M$-centred\nhole pocket", fontsize=5.7, color="#6B2000", ha="left", va="bottom", fontweight="bold")
    ax_d.text(0.88, 0.83, "Filled bonding\nband", fontsize=5.7, color="#003E6B", ha="right", va="top", fontweight="bold")
    ax_d.text(ox_d, ox_t - 0.025, "Oxide", fontsize=5.6, ha="center", va="top")
    ax_d.text(0.88, 0.70, "Oxyfluoride\nparams", fontsize=5.4, ha="right", va="top", color="#002B4D")
    ax_d.set_xlim(0.20, 0.90)
    ax_d.set_ylim(0.45, 0.85)
    ax_d.set_xticks([0.2, 0.4, 0.6, 0.8])
    ax_d.set_yticks([0.5, 0.6, 0.7, 0.8])
    ax_d.set_xlabel("$\\Delta_{e_g}$ (eV)")
    ax_d.set_ylabel("$|t_\\perp^z|$ (eV)")
    for sp in ("top", "right"):
        ax_d.spines[sp].set_visible(True)
        ax_d.spines[sp].set_linewidth(0.5)

    cb_d = fig.colorbar(im, cax=cax_d)
    cb_d.set_ticks([-300, 0, 300])
    cb_d.set_label("$E_b(M) - \\mu$ (meV)", fontsize=6.2, labelpad=2.0)
    cb_d.ax.tick_params(labelsize=5.8, length=2.0, pad=1.5)
    cb_d.outline.set_linewidth(0.5)

    # ---- Panel e: Eight parameter swaps (Luo vs W90 background) ----
    sw = gdata["parameter_swap_8pt_512x512"]
    def _sw_val(bg: str, dsrc: str, tsrc: str) -> float:
        return float([x["Eb_M_minus_mu_mev"] for x in sw if x["background"] == bg and x["delta_src"] == dsrc and x["tperp_src"] == tsrc][0])
    luo_vals = [
        _sw_val("Luo_29p5GPa", "oxide", "oxide"),
        _sw_val("Luo_29p5GPa", "oxide", "oxyfluoride"),
        _sw_val("Luo_29p5GPa", "oxyfluoride", "oxide"),
        _sw_val("Luo_29p5GPa", "oxyfluoride", "oxyfluoride"),
    ]
    w90_vals = [
        _sw_val("W90_LaBa2Ni2O5F2", "oxide", "oxide"),
        _sw_val("W90_LaBa2Ni2O5F2", "oxide", "oxyfluoride"),
        _sw_val("W90_LaBa2Ni2O5F2", "oxyfluoride", "oxide"),
        _sw_val("W90_LaBa2Ni2O5F2", "oxyfluoride", "oxyfluoride"),
    ]
    xs_e = np.arange(4)
    ax_e.axhline(0.0, color=C_GREY, lw=0.65, ls="--", zorder=1)
    ax_e.plot(xs_e, luo_vals, color=C_BLUE, lw=1.15, marker="o", ms=4.5, markeredgecolor="#111111", markeredgewidth=0.4, label="Luo background")
    ax_e.plot(xs_e, w90_vals, color=C_VERM, lw=1.15, marker="s", ms=4.3, markerfacecolor="white", markeredgecolor=C_VERM, markeredgewidth=0.95, label="W90 background")
    ax_e.set_xticks(xs_e)
    ax_e.set_xticklabels(["Oxide", "+$|t_\\perp^z|$", "+$\\Delta_{e_g}$", "Both"], fontsize=6.0)
    ax_e.set_xlim(-0.35, 3.35)
    ax_e.set_ylim(-850, 210)
    ax_e.set_yticks([-800, -600, -400, -200, 0, 200])
    ax_e.set_ylabel("$E_b(M) - \\mu$ (meV)")
    ax_e.legend(loc="lower left", frameon=False, handlelength=1.4, fontsize=5.8)

    # ---- Panel f: 3D Ccce WS-corrected max d_{z^2} weight vs k_3 + rigorous bound ----
    slices = ws_bnd["k3_slices_0_to_0p5"]
    k3s = np.array([s["k3"] for s in slices], float)
    wmax = np.array([s["max_wz2_near_ef"] for s in slices], float)
    s_max = float(ws_bnd["sampled_max_wz2_pct"]) / 100.0
    r_bnd = float(ws_bnd["rigorous_max_wz2_pct"]) / 100.0

    ax_f.axhline(0.50, color=C_GREY, lw=0.75, ls=":", zorder=1)
    ax_f.axhspan(s_max, r_bnd, color=C_VERM, alpha=0.14, zorder=1)
    ax_f.axhline(r_bnd, color=C_VERM, lw=0.85, ls="--", zorder=2)
    ax_f.plot(k3s, wmax, color=C_BLUE, lw=1.25, marker="o", ms=2.6, zorder=4, label="Sampled ($|E-\\mu|<40$ meV)")
    ax_f.text(0.02, 0.512, "50% majority threshold", fontsize=5.6, color=C_DGREY, va="bottom", ha="left")
    r_bnd_up = math.ceil(r_bnd * 10000.0) / 100.0  # rigorous upward rounding (44.52%)
    ax_f.text(0.02, r_bnd + 0.012, f"3D BZ bound $\\leq {r_bnd_up:.2f}\\%$", fontsize=5.8, color=C_VERM, fontweight="bold", va="bottom", ha="left")
    ax_f.set_xlim(0.0, 0.50)
    ax_f.set_ylim(0.0, 0.56)
    ax_f.set_xticks([0.0, 0.25, 0.50])
    ax_f.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax_f.set_xlabel("Primitive reciprocal $k_3$")
    ax_f.set_ylabel("Max $d_{z^2}$ weight near $\\mu$")
    ax_f.legend(loc="lower right", frameon=False, handlelength=1.3)

    _panel_label(ax_a, "a", dx_mm=-8.5, dy_mm=1.8)
    _panel_label(ax_b, "b", dx_mm=-6.0, dy_mm=2.5)
    _panel_label(ax_c, "c", dx_mm=-4.5, dy_mm=2.5)
    _panel_label(ax_d, "d", dx_mm=-8.5, dy_mm=2.0)
    _panel_label(ax_e, "e", dx_mm=-9.5, dy_mm=2.0)
    _panel_label(ax_f, "f", dx_mm=-8.5, dy_mm=2.0)

    _save_fig(fig, "fig3_bands_lifshitz")


# =============================================================================
# MAIN FIG. 4 | Electron filling changes the leading pairing symmetry
# Dimensions: 183 x 111 mm, 5 panels (a-e)
# =============================================================================
def generate_fig4() -> None:
    f24 = json.loads((V4_DIR / "v40_flex_24_crossover.json").read_text())
    fmc = json.loads((V4_DIR / "v40_multichannel_flex.json").read_text())

    fig = plt.figure(figsize=(183.0 * MM_TO_IN, 111.0 * MM_TO_IN))
    # Top row: a, b, c (generous gap between cax_b and ax_c)
    ax_a = fig.add_axes([0.060, 0.625, 0.228, 0.315])
    ax_b = fig.add_axes([0.352, 0.625, 0.218, 0.315])
    cax_b = fig.add_axes([0.578, 0.625, 0.010, 0.315])
    ax_c = fig.add_axes([0.715, 0.625, 0.262, 0.315])
    # Bottom row: centred equal-sized square d & e + shared colorbar
    sq_h = 0.385
    sq_w = sq_h * (111.0 / 183.0)  # exact square in physical mm!
    ax_d = fig.add_axes([0.215, 0.080, sq_w, sq_h])
    ax_e = fig.add_axes([0.215 + sq_w + 0.068, 0.080, sq_w, sq_h])
    cax_de = fig.add_axes([0.215 + 2 * sq_w + 0.084, 0.080, 0.011, sq_h])

    # ---- Panel a: Pairing eigenvalues at U = 2.6 eV (24^2) ----
    r26 = sorted([r for r in f24["runs_nk24"] if abs(r["u_ev"] - 2.6) < 1e-6], key=lambda r: r["y"])
    ys_a = [r["y"] for r in r26]
    la1 = [r["lambda_A1g"] for r in r26]
    lb1 = [r["lambda_B1g"] for r in r26]
    ax_a.axvspan(0.28, 0.35, color="#EBEBEB", zorder=0)
    ax_a.plot(ys_a, la1, color=C_BLUE, lw=1.3, marker="o", ms=4.5, markeredgecolor="#111111", markeredgewidth=0.35, label="$A_{1g}$ ($s_\\pm$)")
    ax_a.plot(ys_a, lb1, color=C_VERM, lw=1.3, marker="s", ms=4.3, markeredgecolor="#111111", markeredgewidth=0.35, label="$B_{1g}$ ($d_{x^2-y^2}$)")
    ax_a.set_xlim(-0.03, 0.53)
    ax_a.set_ylim(0.15, 0.90)
    ax_a.set_xticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax_a.set_yticks([0.2, 0.4, 0.6, 0.8])
    ax_a.set_xlabel("Electron doping $y$")
    ax_a.set_ylabel("Pairing eigenvalue $\\lambda$")
    ax_a.legend(loc="upper left", frameon=False, handlelength=1.4)

    # ---- Panel b: Homogeneous 24^2 crossover matrix ----
    u_vals = [1.8, 2.2, 2.6]
    y_vals = [0.0, 0.2, 0.3, 0.4, 0.5]
    mat = np.zeros((len(u_vals), len(y_vals)))
    for r in f24["runs_nk24"]:
        iu = u_vals.index(round(r["u_ev"], 1))
        iy = y_vals.index(round(r["y"], 1))
        mat[iu, iy] = float(r["delta_B1g_minus_A1g"])
    im_b = ax_b.imshow(mat, cmap=CMAP_DIV, norm=TwoSlopeNorm(vmin=-0.25, vcenter=0.0, vmax=0.25), aspect="auto", origin="lower")
    for iu in range(len(u_vals)):
        for iy in range(len(y_vals)):
            val = mat[iu, iy]
            txt = f"{val:+.3f}" if abs(val) < 0.01 else f"{val:+.2f}"
            tcol = "white" if abs(val) > 0.17 else "#111111"
            ax_b.text(iy, iu, txt, ha="center", va="center", fontsize=5.7, color=tcol, fontweight="bold" if abs(val) > 0.08 else "normal")
    ax_b.set_xticks(range(len(y_vals)))
    ax_b.set_xticklabels([f"{v:g}" for v in y_vals])
    ax_b.set_yticks(range(len(u_vals)))
    ax_b.set_yticklabels([f"{v:.1f}" for v in u_vals])
    ax_b.set_xlabel("Electron doping $y$")
    ax_b.set_ylabel("$U$ (eV)")
    for sp in ("top", "right"):
        ax_b.spines[sp].set_visible(True)
        ax_b.spines[sp].set_linewidth(0.5)

    cb_b = fig.colorbar(im_b, cax=cax_b)
    cb_b.set_ticks([-0.2, 0.0, 0.2])
    cb_b.set_label("$\\Delta\\lambda = \\lambda_{B_{1g}} - \\lambda_{A_{1g}}$", fontsize=6.0, labelpad=2.0)
    cb_b.ax.tick_params(labelsize=5.7, length=2.0, pad=1.5)
    cb_b.outline.set_linewidth(0.5)

    # ---- Panel c: Five-channel comparison (24^2, U = 2.6 eV, y = 0 vs 0.5) ----
    r_y0 = [r for r in fmc["runs"] if r.get("nk") == 24 and abs(r.get("y", -1) - 0.0) < 1e-6][0]
    r_y5 = [r for r in fmc["runs"] if r.get("nk") == 24 and abs(r.get("y", -1) - 0.5) < 1e-6][0]
    ch_keys = ["A1g", "B1g", "B2g", "A2g", "Eu_triplet"]
    ch_lbls = ["$A_{1g}$", "$B_{1g}$", "$B_{2g}$", "$A_{2g}$", "$E_u$"]
    ch_cols = [C_BLUE, C_VERM, C_PURPLE, C_ORANGE, C_DGREY]
    xc = np.arange(len(ch_keys))
    v0 = [float(r_y0["eigenvalues"][k]) for k in ch_keys]
    v5 = [float(r_y5["eigenvalues"][k]) for k in ch_keys]
    for i in range(len(ch_keys)):
        ax_c.plot([xc[i] - 0.14, xc[i] - 0.14], [0.0, v0[i]], color=ch_cols[i], lw=0.85, ls="--", alpha=0.8)
        ax_c.plot([xc[i] + 0.14, xc[i] + 0.14], [0.0, v5[i]], color=ch_cols[i], lw=1.15)
        ax_c.scatter([xc[i] - 0.14], [v0[i]], s=26, facecolors="white", edgecolors=ch_cols[i], linewidths=1.0, marker="o", zorder=4)
        ax_c.scatter([xc[i] + 0.14], [v5[i]], s=26, color=ch_cols[i], edgecolors="#111111", linewidths=0.4, marker="s", zorder=5)
    # Proxy legend for open vs filled
    ax_c.scatter([], [], s=24, facecolors="white", edgecolors="#222222", linewidths=0.9, marker="o", label="$y = 0$")
    ax_c.scatter([], [], s=24, color="#222222", marker="s", label="$y = 0.5$")
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(ch_lbls)
    ax_c.set_xlim(-0.55, 4.55)
    ax_c.set_ylim(0.0, 0.90)
    ax_c.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax_c.set_ylabel("$\\lambda$")
    ax_c.legend(loc="upper right", frameon=False, handletextpad=0.25)

    # ---- Panels d & e: Dense 384^2 Fermi-surface gap sign (joint normalization across both sheets) ----
    def plot_gap_fs(ax: plt.Axes, run_rec: dict, gap_key: str, title_txt: str, show_nodes: bool = False):
        pts = run_rec["fs_points"]
        kx = np.array([p["kx"] / math.pi for p in pts], float)
        ky = np.array([p["ky"] / math.pi for p in pts], float)
        gp = np.array([p[gap_key] for p in pts], float)
        # Joint normalization across both sheets together; canonical sign so max > 0 on odd / (pi,0)
        gmax = float(np.max(np.abs(gp)))
        gn = gp / gmax
        if gap_key == "Delta_B1g":
            # Fix overall sign so (+k_x, 0) antinode is positive (vermilion)
            m_pos = (np.abs(ky) < 0.12) & (kx > 0.2)
            if np.any(m_pos) and np.mean(gn[m_pos]) < 0:
                gn = -gn
        if show_nodes:
            ax.plot([-1, 1], [-1, 1], color="#888888", lw=0.85, ls="--", zorder=1)
            ax.plot([-1, 1], [1, -1], color="#888888", lw=0.85, ls="--", zorder=1)
        sc = ax.scatter(kx, ky, c=gn, cmap=CMAP_DIV, vmin=-1.0, vmax=1.0, s=2.2, linewidths=0.0, zorder=3, rasterized=True)
        ax.set_xlim(-1.0, 1.0)
        ax.set_ylim(-1.0, 1.0)
        ax.set_xticks([-1, 0, 1])
        ax.set_yticks([-1, 0, 1])
        ax.set_xlabel("$k_x/\\pi$")
        ax.set_aspect("equal")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(True)
            ax.spines[sp].set_linewidth(0.5)
        ax.text(0.05, 0.94, title_txt, transform=ax.transAxes, fontsize=6.4, fontweight="bold", va="top", ha="left",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.85))
        return sc

    sc_d = plot_gap_fs(ax_d, r_y0, "Delta_A1g", "$y = 0$: $s_\\pm$ ($A_{1g}$)", show_nodes=False)
    ax_d.set_ylabel("$k_y/\\pi$")
    plot_gap_fs(ax_e, r_y5, "Delta_B1g", "$y = 0.5$: $d_{x^2-y^2}$ ($B_{1g}$)", show_nodes=True)
    ax_e.set_yticklabels([])

    cb_de = fig.colorbar(sc_d, cax=cax_de)
    cb_de.set_ticks([-1.0, 0.0, 1.0])
    cb_de.set_label("Normalized gap $\\Delta(\\mathbf{k})/\\Delta_{\\max}$", fontsize=6.1, labelpad=2.0)
    cb_de.ax.tick_params(labelsize=5.8, length=2.0, pad=1.5)
    cb_de.outline.set_linewidth(0.5)

    _panel_label(ax_a, "a", dx_mm=-8.5, dy_mm=2.0)
    _panel_label(ax_b, "b", dx_mm=-7.5, dy_mm=2.0)
    _panel_label(ax_c, "c", dx_mm=-8.5, dy_mm=2.0)
    _panel_label(ax_d, "d", dx_mm=-8.0, dy_mm=1.8)
    _panel_label(ax_e, "e", dx_mm=-5.5, dy_mm=1.8)

    _save_fig(fig, "fig4_flex_pairing")


# =============================================================================
# EXTENDED DATA FIG. 2 | Magnetic interactions and electronic structure of rotated Ccce
# Dimensions: 180 x 155 mm, 6 panels (a-f)
# =============================================================================
def generate_ed_fig2() -> None:
    sdw = json.loads((V4_DIR / "v40_sdw_and_ccce_w90.json").read_text())
    v31c = json.loads((V4_DIR / "v31_ccce_relaxed_bands.json").read_text())["ccce_projected_bands"]
    j4c = json.loads((V4_DIR / "v40_job4c_offplane_paw_w90.json").read_text())
    ws_data = json.loads((V4_DIR / "v40_ccce_ws_bound.json").read_text())
    ws_m = ws_data["models"]["rot_hr_ws"]

    fig = plt.figure(figsize=(180.0 * MM_TO_IN, 155.0 * MM_TO_IN))
    # Row 1: a, b, c
    ax_a = fig.add_axes([0.040, 0.62, 0.300, 0.32])
    ax_b = fig.add_axes([0.415, 0.63, 0.225, 0.30])
    ax_c = fig.add_axes([0.720, 0.63, 0.250, 0.30])
    # Row 2: d, e, f (generous gap between d and e)
    ax_d = fig.add_axes([0.062, 0.09, 0.275, 0.39])
    ax_e = fig.add_axes([0.422, 0.09, 0.240, 0.39])
    ax_f = fig.add_axes([0.742, 0.09, 0.235, 0.39])

    # ---- Panel a: Four two-dimer spin schematics (A, FM, G, C) ----
    configs = [
        ("A-AFM", [+1, -1, +1, -1], 0.0, 0.55),
        ("FM",    [+1, +1, +1, +1], 0.52, 0.55),
        ("G-AFM", [+1, -1, -1, +1], 0.0, 0.02),
        ("C-AFM", [+1, +1, -1, -1], 0.52, 0.02),
    ]
    for title, spins, x0, y0 in configs:
        # Subtle card frame
        ax_a.add_patch(Rectangle((x0, y0), 0.45, 0.41, facecolor="#FAFAFA", edgecolor="#CCCCCC", lw=0.55, zorder=0))
        ax_a.text(x0 + 0.225, y0 + 0.355, title, fontsize=6.2, fontweight="bold", ha="center", va="center")
        # 2 dimers: left (x0+0.13), right (x0+0.32); upper (y0+0.25), lower (y0+0.09)
        pos = [(x0 + 0.13, y0 + 0.24), (x0 + 0.13, y0 + 0.09), (x0 + 0.32, y0 + 0.24), (x0 + 0.32, y0 + 0.09)]
        # Interlayer & in-plane connectors
        ax_a.plot([pos[0][0], pos[1][0]], [pos[0][1], pos[1][1]], color="#444444", lw=1.0, zorder=1)
        ax_a.plot([pos[2][0], pos[3][0]], [pos[2][1], pos[3][1]], color="#444444", lw=1.0, zorder=1)
        ax_a.plot([pos[0][0], pos[2][0]], [pos[0][1], pos[2][1]], color="#BBBBBB", lw=0.7, ls="--", zorder=1)
        ax_a.plot([pos[1][0], pos[3][0]], [pos[1][1], pos[3][1]], color="#BBBBBB", lw=0.7, ls="--", zorder=1)
        for (px, py), sp in zip(pos, spins):
            col = C_BLUE if sp > 0 else C_VERM
            ax_a.add_patch(Circle((px, py), 0.026, facecolor="white", edgecolor=col, lw=0.8, zorder=3))
            dy = 0.055 * sp
            ax_a.annotate("", xy=(px, py + dy), xytext=(px, py - dy),
                          arrowprops=dict(arrowstyle="-|>", color=col, lw=1.05, mutation_scale=6.0), zorder=4)
    ax_a.set_xlim(-0.02, 1.00)
    ax_a.set_ylim(-0.01, 0.99)
    ax_a.axis("off")

    # ---- Panel b: Magnetic energies relative to A-AFM (meV/atom) ----
    m24 = sdw["mag_24_50ry"]
    e_a = float(m24["A_AFM_saved"]["e_ev_per_atom"])
    states = ["A-AFM", "FM", "G-AFM", "C-AFM"]
    energies = [
        0.0,
        (float(m24["FM_saved"]["e_ev_per_atom"]) - e_a) * 1000.0,
        (float(m24["G_AFM"]["e_ev_per_atom"]) - e_a) * 1000.0,
        (float(m24["C_AFM"]["e_ev_per_atom"]) - e_a) * 1000.0,
    ]
    xb = np.arange(4)
    cols_b = [C_BLUE, C_VERM, C_GREEN, C_ORANGE]
    ax_b.bar(xb, energies, width=0.56, color=cols_b, edgecolor="#222222", linewidth=0.5, alpha=0.88)
    for i, ev in enumerate(energies):
        ax_b.text(i, ev + 1.2, f"{ev:.2f}", ha="center", va="bottom", fontsize=5.8)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(["A", "FM", "G", "C"])
    ax_b.set_ylim(0.0, 46.5)
    ax_b.set_yticks([0, 10, 20, 30, 40])
    ax_b.set_ylabel("$\\Delta E$ vs A-AFM (meV atom$^{-1}$)")

    # ---- Panel c: Effective collinear exchange JS^2 ----
    hm = m24["heisenberg_mev"]
    jp1, jp2, jp_m = float(hm["2JperpS2_from_FM_A"]) / 2.0, float(hm["2JperpS2_from_C_G"]) / 2.0, float(hm["Jperp_S2_mean_mev"])
    ja1, ja2, ja_m = float(hm["2JparS2_from_FM_C"]) / 2.0, float(hm["2JparS2_from_A_G"]) / 2.0, float(hm["Jpar_S2_mean_mev"])

    ax_c.axvline(0.0, color=C_GREY, lw=0.65, ls="--", zorder=1)
    # Row 1: J_perp S^2, Row 0: J_par S^2
    ax_c.plot([jp1, jp2], [1.0, 1.0], color=C_VERM, lw=1.2, zorder=2)
    ax_c.scatter([jp1, jp2], [1.0, 1.0], s=26, facecolors="white", edgecolors=C_VERM, linewidths=1.0, marker="o", zorder=3, label="Pair estimates")
    ax_c.scatter([jp_m], [1.0], s=32, color=C_VERM, edgecolors="#111111", linewidths=0.45, marker="D", zorder=4, label="Mean")
    ax_c.text(jp_m, 1.18, f"+{jp_m:.1f} meV\n(10.7% spread)", ha="center", va="bottom", fontsize=5.7, color=C_VERM)

    ax_c.plot([ja1, ja2], [0.0, 0.0], color=C_BLUE, lw=1.2, zorder=2)
    ax_c.scatter([ja1, ja2], [0.0, 0.0], s=26, facecolors="white", edgecolors=C_BLUE, linewidths=1.0, marker="o", zorder=3)
    ax_c.scatter([ja_m], [0.0], s=32, color=C_BLUE, edgecolors="#111111", linewidths=0.45, marker="D", zorder=4)
    ax_c.text(ja_m + 14.0, 0.18, f"{ja_m:.1f} meV\n(FM in-plane)", ha="center", va="bottom", fontsize=5.7, color=C_BLUE)

    ax_c.set_yticks([0.0, 1.0])
    ax_c.set_yticklabels(["$J_\\parallel S^2$", "$J_\\perp S^2$"])
    ax_c.set_xlim(-58, 108)
    ax_c.set_ylim(-0.45, 1.65)
    ax_c.set_xlabel("Effective exchange $JS^2$ (meV)")
    ax_c.legend(loc="lower right", frameon=False, handletextpad=0.25)

    # ---- Panel d: 8-orbital WS-corrected Ccce W90 vs 19-pt PAW (E_F = 10.3386 eV) ----
    _, r_ws, h_ws = parse_hr_and_wsvec(V4_DIR / "ccce_eg_rot_hr.dat", V4_DIR / "ccce_eg_rot_wsvec.dat")
    ef_path = float(v31c["ef_ref_ev"])
    froz_lo, froz_hi = ws_data["froz_win_rel_path_ef_ev"]

    # Dense path through the 19-pt path vertices: 0=(0,0,0), 6=(0.5,0,0), 12=(0.5,0.5,0), 18=(0,0,0)
    k0 = np.array(v31c["path"][0]["k_cryst"], float)
    k6 = np.array(v31c["path"][6]["k_cryst"], float)
    k12 = np.array(v31c["path"][12]["k_cryst"], float)
    k18 = np.array(v31c["path"][18]["k_cryst"], float)
    nseg = 60
    t1 = np.linspace(0, 1, nseg, endpoint=False)
    t2 = np.linspace(0, 1, nseg, endpoint=False)
    t3 = np.linspace(0, 1, int(round(nseg * math.sqrt(2))) + 1)
    k_dense = np.vstack([
        k0 + t1[:, None] * (k6 - k0),
        k6 + t2[:, None] * (k12 - k6),
        k12 + t3[:, None] * (k18 - k12),
    ])
    x_dense = np.concatenate([t1, 1.0 + t2, 2.0 + math.sqrt(2) * t3])
    hk_d = eval_hk(k_dense, r_ws, h_ws)
    ev_d, vec_d = np.linalg.eigh(hk_d)
    ev_d -= ef_path
    wz2_d = np.sum(np.abs(vec_d[:, [0, 2, 4, 6], :]) ** 2, axis=1)

    ax_d.axhspan(froz_lo, froz_hi, color="#F2F2F2", zorder=0)
    ax_d.axhline(0.0, color=C_GREY, lw=0.6, ls="--", zorder=1)
    for xv in (1.0, 2.0):
        ax_d.axvline(xv, color=C_LGREY, lw=0.6, zorder=0)
    for b in range(8):
        pts = np.array([x_dense, ev_d[:, b]]).T.reshape(-1, 1, 2)
        segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
        lc = LineCollection(segs, cmap=CMAP_ORB, norm=plt.Normalize(0.0, 1.0), linewidths=1.05, zorder=3)
        lc.set_array(0.5 * (wz2_d[:-1, b] + wz2_d[1:, b]))
        ax_d.add_collection(lc)

    px, pe = [], []
    for pt in v31c["path"]:
        idx = int(pt["k_idx"])
        xp = idx / 6.0 if idx <= 6 else (1.0 + (idx - 6) / 6.0 if idx <= 12 else 2.0 + math.sqrt(2) * (idx - 12) / 6.0)
        for bd in pt["eg_bands"]:
            if float(bd["w_dz2"]) + float(bd["w_dx2"]) >= 0.25:
                ee = float(bd["e_minus_ef_ev"])
                if -1.15 <= ee <= 2.65:
                    px.append(xp)
                    pe.append(ee)
    ax_d.scatter(px, pe, s=11, facecolors="none", edgecolors="#111111", linewidths=0.55, zorder=4, label="PAW")
    ax_d.set_xlim(0.0, 2.0 + math.sqrt(2))
    ax_d.set_ylim(-1.15, 2.65)
    ax_d.set_xticks([0.0, 1.0, 2.0, 2.0 + math.sqrt(2)])
    ax_d.set_xticklabels(["$\\Gamma$", "$X$", "$S$", "$\\Gamma$"])
    ax_d.set_ylabel("$E - E_{\\mathrm{F}}^{\\mathrm{PAW}}$ (eV)")
    ax_d.legend(loc="upper center", bbox_to_anchor=(0.50, 0.99), frameon=False, handletextpad=0.2)

    # ---- Panel e: Six off-plane PAW points vs WS-W90 (E_F = 10.3197 eV) ----
    ef_off = float(j4c["ef_scf_ev"])
    off_pts = ws_m["paw_offplane_6pt"]["per_kpt"]
    ax_e.axhline(0.0, color=C_GREY, lw=0.6, ls="--", zorder=1)
    for idx, krec in enumerate(off_pts):
        x0 = idx + 1
        # W90 levels as horizontal blue ticks
        for ew in krec["w90_e_rel_ef" if "w90_e_rel_ef" in krec else "w90_e_rel_ev"]:
            if -1.10 <= ew <= 1.05:
                ax_e.plot([x0 - 0.24, x0 + 0.24], [ew, ew], color=C_BLUE, lw=1.3, zorder=3)
        # PAW levels as open black circles
        for m in krec["matched"]:
            ep = float(m["e_paw_rel_ev"])
            if -1.10 <= ep <= 1.05:
                ax_e.scatter([x0], [ep], s=18, facecolors="none", edgecolors="#111111", linewidths=0.65, zorder=4)
    # Proxy legend + glide callout on points 5-6
    ax_e.plot([], [], color=C_BLUE, lw=1.3, label="WS-W90")
    ax_e.scatter([], [], s=18, facecolors="none", edgecolors="#111111", linewidths=0.65, label="PAW")
    ax_e.annotate("Glide pair\n(+24.8 / +19.8 meV)", xy=(5.5, 0.025), xytext=(2.7, 0.28),
                  fontsize=5.5, ha="center", va="bottom",
                  arrowprops=dict(arrowstyle="->", color="#333333", lw=0.55))
    ax_e.set_xticks([1, 2, 3, 4, 5, 6])
    ax_e.set_xlim(0.4, 6.6)
    ax_e.set_ylim(-1.10, 1.05)
    ax_e.set_xlabel("Off-plane primitive $\\mathbf{k}$-point")
    ax_e.set_ylabel("$E - E_{\\mathrm{F}}$ (eV)")
    ax_e.legend(loc="center left", bbox_to_anchor=(0.01, 0.39), frameon=False, handlelength=1.2, handletextpad=0.3)

    # ---- Panel f: Matched W90 - PAW residuals vs energy (aligned to common E_F^W90 = 10.3197 eV) ----
    ef_w90 = float(sdw["ccce_w90_55ry"]["ef_scf_ev"])
    ef_shift_path = ef_path - ef_w90
    ef_shift_off = ef_off - ef_w90
    p_e, p_d = [], []
    for krec in ws_m["paw_path_19pt"]["per_kpt"]:
        for m in krec["matched"]:
            p_e.append(float(m["e_paw_rel_ev"]) + ef_shift_path)
            p_d.append(float(m["diff_mev"]))
    o_e, o_d = [], []
    for krec in ws_m["paw_offplane_6pt"]["per_kpt"]:
        for m in krec["matched"]:
            o_e.append(float(m["e_paw_rel_ev"]) + ef_shift_off)
            o_d.append(float(m["diff_mev"]))

    all_d = p_d + o_d
    ymax = max(250.0, math.ceil(max(abs(v) for v in all_d) / 50.0) * 50.0)
    ax_f.axvspan(-0.15, 1.15, color="#F2F2F2", zorder=0)
    ax_f.axhline(0.0, color=C_GREY, lw=0.6, ls="--", zorder=1)
    ax_f.scatter(p_e, p_d, s=9, color=C_BLUE, alpha=0.72, linewidths=0.0, label="In-plane path", zorder=3)
    ax_f.scatter(o_e, o_d, s=14, facecolors="none", edgecolors=C_VERM, linewidths=0.7, marker="D", label="Off-plane (6 pts)", zorder=4)
    ax_f.text(0.50, ymax * 0.88, "Frozen\nwindow", fontsize=5.5, color=C_DGREY, ha="center", va="top")
    ax_f.set_xlim(-1.15, 2.65)
    ax_f.set_ylim(-ymax, ymax)
    ax_f.set_xlabel("$E_{\\mathrm{PAW}} - E_{\\mathrm{F}}^{\\mathrm{W90}}$ (eV)")
    ax_f.set_ylabel("$E_{\\mathrm{W90}} - E_{\\mathrm{PAW}}$ (meV)")
    ax_f.legend(loc="lower right", frameon=False, handletextpad=0.2)

    _panel_label(ax_a, "a", dx_mm=-3.5, dy_mm=1.8)
    _panel_label(ax_b, "b", dx_mm=-8.5, dy_mm=1.8)
    _panel_label(ax_c, "c", dx_mm=-9.5, dy_mm=1.8)
    _panel_label(ax_d, "d", dx_mm=-8.5, dy_mm=1.8)
    _panel_label(ax_e, "e", dx_mm=-8.0, dy_mm=1.8)
    _panel_label(ax_f, "f", dx_mm=-9.0, dy_mm=1.8)

    _save_fig(fig, "ed_fig2_ccce_w90_mag")


# =============================================================================
# EXTENDED DATA FIG. 3 | Pairing channels, momentum resolution and gap anisotropy
# Dimensions: 180 x 158 mm, 6 panels (a-f)
# =============================================================================
def generate_ed_fig3() -> None:
    f24 = json.loads((V4_DIR / "v40_flex_24_crossover.json").read_text())
    fmc = json.loads((V4_DIR / "v40_multichannel_flex.json").read_text())

    fig = plt.figure(figsize=(180.0 * MM_TO_IN, 158.0 * MM_TO_IN))
    # Row 1: a (left 44%) + b (3 small multiples right 36%, generous gutter after cax_a)
    ax_a = fig.add_axes([0.070, 0.71, 0.420, 0.23])
    cax_a = fig.add_axes([0.498, 0.71, 0.010, 0.23])
    ax_b1 = fig.add_axes([0.625, 0.71, 0.105, 0.23])
    ax_b2 = fig.add_axes([0.745, 0.71, 0.105, 0.23])
    ax_b3 = fig.add_axes([0.865, 0.71, 0.105, 0.23])
    # Row 2: c (left 37%), d (right 42%)
    ax_c = fig.add_axes([0.080, 0.395, 0.370, 0.215])
    ax_d = fig.add_axes([0.550, 0.395, 0.420, 0.215])
    # Row 3: e (left 38%), f (right 42%) with shared legend cleanly above
    ax_e = fig.add_axes([0.080, 0.065, 0.380, 0.215])
    ax_f = fig.add_axes([0.550, 0.065, 0.420, 0.215])

    w16 = [r for r in fmc["runs"] if r.get("model") == "W90" and r.get("nk") == 16 and r.get("y") in (0.0, 0.3, 0.5)]
    ch_keys = ["A1g", "B1g", "B2g", "A2g", "Eu_triplet"]
    ch_lbls = ["$A_{1g}$", "$B_{1g}$", "$B_{2g}$", "$A_{2g}$", "$E_u$"]
    ch_cols = [C_BLUE, C_VERM, C_PURPLE, C_ORANGE, C_DGREY]

    # ---- Panel a: 16^2 five-channel matrix (5 x 12 grouped by y=0, 0.3, 0.5 x U=1.4..2.6) ----
    ys_g = [0.0, 0.3, 0.5]
    us_g = [1.4, 1.8, 2.2, 2.6]
    mat_a = np.zeros((5, 12))
    col_lbls = []
    idx_c = 0
    for yv in ys_g:
        for uv in us_g:
            rec = [r for r in w16 if abs(r["y"] - yv) < 1e-6 and abs(r["u_ev"] - uv) < 1e-6][0]
            for ic, ck in enumerate(ch_keys):
                mat_a[ic, idx_c] = float(rec["eigenvalues"][ck])
            col_lbls.append(f"{uv:.1f}")
            idx_c += 1
    cmap_seq = LinearSegmentedColormap.from_list("oi_seq", ["#FFFFFF", "#D4E8F5", "#56B4E9", "#0072B2", "#003C66"])
    im_a = ax_a.imshow(mat_a, cmap=cmap_seq, vmin=0.0, vmax=0.85, aspect="auto")
    for xv in (3.5, 7.5):
        ax_a.axvline(xv, color="#222222", lw=0.85)
    for ic in range(5):
        for j in range(12):
            v = mat_a[ic, j]
            ax_a.text(j, ic, f"{v:.2f}", ha="center", va="center", fontsize=5.0, color="white" if v > 0.48 else "#111111")
    ax_a.set_yticks(range(5))
    ax_a.set_yticklabels(ch_lbls)
    ax_a.set_xticks(range(12))
    ax_a.set_xticklabels(col_lbls, fontsize=5.4)
    ax_a.set_xlabel("$U$ (eV) grouped by doping")
    for gi, yv in enumerate(ys_g):
        ax_a.text(gi * 4 + 1.5, -0.75, f"$y = {yv:g}$", ha="center", va="bottom", fontsize=6.0, fontweight="bold")
    for sp in ("top", "right"):
        ax_a.spines[sp].set_visible(True)
        ax_a.spines[sp].set_linewidth(0.5)
    cb_a = fig.colorbar(im_a, cax=cax_a)
    cb_a.set_ticks([0.0, 0.4, 0.8])
    cb_a.set_label("$\\lambda$", fontsize=6.2, labelpad=3.8)
    cb_a.ax.tick_params(labelsize=5.6, length=2.0, pad=1.2)
    cb_a.outline.set_linewidth(0.5)

    # ---- Panel b: Interaction dependence small multiples (y = 0, 0.3, 0.5) ----
    for ax_b, yv, show_y in [(ax_b1, 0.0, True), (ax_b2, 0.3, False), (ax_b3, 0.5, False)]:
        sub = sorted([r for r in w16 if abs(r["y"] - yv) < 1e-6], key=lambda r: r["u_ev"])
        us = [r["u_ev"] for r in sub]
        for ck, cl, cc in zip(ch_keys, ch_lbls, ch_cols):
            vals = [float(r["eigenvalues"][ck]) for r in sub]
            ax_b.plot(us, vals, color=cc, lw=1.05, marker="o", ms=2.6, label=cl)
        ax_b.set_xlim(1.3, 2.7)
        ax_b.set_ylim(0.0, 0.90)
        ax_b.set_xticks([1.4, 2.0, 2.6])
        ax_b.set_yticks([0.0, 0.3, 0.6, 0.9])
        ax_b.set_title(f"$y = {yv:g}$", fontsize=6.2, pad=2.5)
        ax_b.set_xlabel("$U$ (eV)")
        if show_y:
            ax_b.set_ylabel("$\\lambda$")
        else:
            ax_b.set_yticklabels([])
    ax_b1.legend(loc="upper left", frameon=False, fontsize=5.3, handlelength=1.0, labelspacing=0.18)

    # ---- Panel c: Momentum convergence at y = 0.3 (n_k = 16, 24, 28) ----
    ax_c.axhline(0.0, color=C_GREY, lw=0.65, ls="--", zorder=1)
    for uv, col, mk in [(2.2, C_BLUE, "o"), (2.6, C_VERM, "s")]:
        r16 = [r for r in w16 if abs(r["y"] - 0.3) < 1e-6 and abs(r["u_ev"] - uv) < 1e-6][0]
        d16 = float(r16["eigenvalues"]["B1g"] - r16["eigenvalues"]["A1g"])
        r24 = [r for r in f24["runs_nk24"] if abs(r["y"] - 0.3) < 1e-6 and abs(r["u_ev"] - uv) < 1e-6][0]
        d24 = float(r24["delta_B1g_minus_A1g"])
        r28 = [r for r in f24["checks_nk28"] if abs(r["y"] - 0.3) < 1e-6 and abs(r["u_ev"] - uv) < 1e-6][0]
        d28 = float(r28["delta_B1g_minus_A1g"])
        ax_c.plot([16, 24, 28], [d16, d24, d28], color=col, lw=1.25, marker=mk, ms=4.5,
                  markeredgecolor="#111111", markeredgewidth=0.35, label=f"$U = {uv:.1f}$ eV")
    ax_c.set_xticks([16, 24, 28])
    ax_c.set_xlim(14, 30)
    ax_c.set_ylim(-0.04, 0.04)
    ax_c.set_yticks([-0.04, -0.02, 0.0, 0.02, 0.04])
    ax_c.set_xlabel("Momentum grid $n_k$")
    ax_c.set_ylabel("$\\Delta\\lambda$ at $y = 0.3$")
    ax_c.legend(loc="upper right", frameon=False, handlelength=1.4)

    # ---- Panel d: Stoner proximity (24^2 matrix) ----
    for uv, col, mk in [(1.8, C_GREEN, "^"), (2.2, C_BLUE, "o"), (2.6, C_VERM, "s")]:
        sub = sorted([r for r in f24["runs_nk24"] if abs(r["u_ev"] - uv) < 1e-6], key=lambda r: r["y"])
        ax_d.plot([r["y"] for r in sub], [r["alpha_stoner_final_raw"] for r in sub],
                  color=col, lw=1.2, marker=mk, ms=4.2, markeredgecolor="#111111", markeredgewidth=0.35,
                  label=f"$U = {uv:.1f}$ eV")
    ax_d.axhline(0.985, color=C_GREY, lw=0.65, ls=":", zorder=1)
    ax_d.text(0.01, 0.987, "Cap = 0.985", fontsize=5.5, color=C_DGREY, va="bottom")
    ax_d.set_xlim(-0.03, 0.53)
    ax_d.set_ylim(0.80, 1.005)
    ax_d.set_xticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax_d.set_yticks([0.80, 0.85, 0.90, 0.95, 1.00])
    ax_d.set_xlabel("Electron doping $y$")
    ax_d.set_ylabel("Final raw Stoner $\\alpha_S$")
    ax_d.legend(loc="lower right", frameon=False, handlelength=1.4)

    # ---- Panels e & f: Sheet-local angular gap distribution (shared normalization across both sheets) ----
    r_y0 = [r for r in fmc["runs"] if r.get("nk") == 24 and abs(r.get("y", -1) - 0.0) < 1e-6][0]
    r_y5 = [r for r in fmc["runs"] if r.get("nk") == 24 and abs(r.get("y", -1) - 0.5) < 1e-6][0]

    def plot_ang(ax: plt.Axes, rec: dict, gkey: str, title_txt: str):
        pts = rec["fs_points"]
        g_all = np.array([p[gkey] for p in pts], float)
        gmax = float(np.max(np.abs(g_all)))
        sgn_flip = 1.0
        if gkey == "Delta_B1g":
            kx_a = np.array([p["kx"] / math.pi for p in pts], float)
            ky_a = np.array([p["ky"] / math.pi for p in pts], float)
            m_pos = (np.abs(ky_a) < 0.12) & (kx_a > 0.2)
            if np.any(m_pos) and np.mean(g_all[m_pos]) < 0:
                sgn_flip = -1.0

        ax.axhline(0.0, color=C_GREY, lw=0.65, ls="--", zorder=1)
        for sh_key, lbl, col, centre_M in [("even_1", "Even ($\\alpha$, centred $\\Gamma$)", C_BLUE, False),
                                           ("odd_0", "Odd ($\\beta$, centred $M$)", C_VERM, True)]:
            spts = [p for p in pts if p["sheet"] == sh_key]
            angs, vals = [], []
            for p in spts:
                kx, ky = float(p["kx"]), float(p["ky"])
                if centre_M:
                    # Periodically unwrap around M = (pi, pi)
                    dx = ((kx - math.pi + math.pi) % (2.0 * math.pi)) - math.pi
                    dy = ((ky - math.pi + math.pi) % (2.0 * math.pi)) - math.pi
                else:
                    dx, dy = kx, ky
                th = math.degrees(math.atan2(dy, dx)) % 360.0
                angs.append(th)
                vals.append(sgn_flip * float(p[gkey]) / gmax)
            order = np.argsort(angs)
            ax.plot(np.array(angs)[order], np.array(vals)[order], color=col, lw=1.15, label=lbl, zorder=3)
        ax.set_xlim(0.0, 360.0)
        ax.set_ylim(-1.08, 1.08)
        ax.set_xticks([0, 90, 180, 270, 360])
        ax.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
        ax.set_xlabel("Sheet-local angle $\\phi$ (deg)")
        ax.set_ylabel("Normalized gap")
        ax.set_title(title_txt, fontsize=6.2, fontweight="bold", pad=3.0)

    plot_ang(ax_e, r_y0, "Delta_A1g", "$y = 0$: $s_\\pm$ ($A_{1g}$)")
    plot_ang(ax_f, r_y5, "Delta_B1g", "$y = 0.5$: $d_{x^2-y^2}$ ($B_{1g}$)")
    handles, labels = ax_e.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.52, 0.348),
               ncol=2, frameon=False, fontsize=5.9, handlelength=1.5, columnspacing=1.8)

    _panel_label(ax_a, "a", dx_mm=-9.5, dy_mm=3.5)
    _panel_label(ax_b1, "b", dx_mm=-7.5, dy_mm=3.5)
    _panel_label(ax_c, "c", dx_mm=-10.0, dy_mm=1.8)
    _panel_label(ax_d, "d", dx_mm=-10.0, dy_mm=1.8)
    _panel_label(ax_e, "e", dx_mm=-10.0, dy_mm=1.8)
    _panel_label(ax_f, "f", dx_mm=-10.0, dy_mm=1.8)

    _save_fig(fig, "ed_fig3_flex_multichannel")


# =============================================================================
# MAIN FIG. 2 | Coupled breathing and bending generate a polar force
# Dimensions: 183 x 126 mm, 6 panels (a-f)
# =============================================================================
def generate_fig2() -> None:
    j4a1 = json.loads((V4_DIR / "v40_job4a1_matched_curvature.json").read_text())
    j4d = json.loads((V4_DIR / "v40_job4d_decisive_controls.json").read_text())
    j4e = json.loads((V4_DIR / "v40_job4e_c2_converged_pdos.json").read_text())
    j4g2 = json.loads((V4_DIR / "v40_job4g2_c2_converged.json").read_text())
    j4g3 = json.loads((V4_DIR / "v40_job4g3_c2_polished.json").read_text())
    j4h2 = json.loads((V4_DIR / "v40_job4h2_c2c_converged.json").read_text())
    j4i2 = json.loads((V4_DIR / "v40_job4i2_c222_converged.json").read_text())
    j4j = json.loads((V4_DIR / "v40_job4j_decisive_c2_vs_c2c.json").read_text())
    sdw = json.loads((V4_DIR / "v40_sdw_and_ccce_w90.json").read_text())

    fig = plt.figure(figsize=(183.0 * MM_TO_IN, 126.0 * MM_TO_IN))
    ax_a = fig.add_axes([0.045, 0.560, 0.275, 0.375])
    ax_b = fig.add_axes([0.405, 0.575, 0.220, 0.345])
    ax_c = fig.add_axes([0.730, 0.575, 0.240, 0.345])
    ax_d = fig.add_axes([0.075, 0.105, 0.240, 0.330])
    ax_e = fig.add_axes([0.405, 0.105, 0.220, 0.330])
    ax_f = fig.add_axes([0.730, 0.105, 0.240, 0.330])

    # ---- Panel a: Actual polar bilayer geometry projected into [110]-[001] plane ----
    cell = np.array(j4a1["cell_ang_rh"], float)
    inv_cell = np.linalg.inv(cell)
    c0 = np.array(j4a1["runs"]["parent_polish"]["coords_cart_ang"], float)
    c2 = np.array(j4g3["tight_afm"]["coords_cart_ang"], float)
    # Periodic unwrap relative to parent O1 origin
    origin = c0[1].copy()
    e110 = np.array([1.0, 1.0, 0.0]) / math.sqrt(2.0)

    def proj_xz(cart_arr: np.ndarray, idx: int, ref_idx: int = 1) -> tuple[float, float]:
        # Unwrap relative to origin using parent positions as guide
        df = (cart_arr[idx] - origin) @ inv_cell
        df -= np.round(df)
        p = df @ cell
        # Ensure dimer 2 (atoms 13,16,17) sits at positive X (~2.76 A)
        x_val = float(np.dot(p, e110))
        if idx in (13, 16, 17) and x_val < 0.0:
            # Shift by A2 = (a, a, 0) along [110]
            p = p + cell[1]
            x_val = float(np.dot(p, e110))
        return x_val, float(p[2])

    # Draw straight parent Ccce dimers in thin dashed grey
    for o_idx, n_top, n_bot in [(1, 4, 5), (13, 16, 17)]:
        xo0, zo0 = proj_xz(c0, o_idx)
        xt0, zt0 = proj_xz(c0, n_top)
        xb0, zb0 = proj_xz(c0, n_bot)
        ax_a.plot([xt0, xo0, xb0], [zt0, zo0, zb0], color="#B0B0B0", lw=1.0, ls="--", zorder=1)
        ax_a.scatter([xt0, xb0], [zt0, zb0], s=20, facecolors="none", edgecolors="#B0B0B0", linewidths=0.7, zorder=2)
        ax_a.scatter([xo0], [zo0], s=14, facecolors="none", edgecolors="#B0B0B0", linewidths=0.7, zorder=2)

    # Draw actual C2 buckled dimers in solid colour
    dimers = [
        (1, 4, 5, C_BLUE, "162.4°", -0.10, "Contracted\n($d_{\\mathrm{eq}} = 1.942$ Å)"),
        (13, 16, 17, C_VERM, "163.1°", +0.10, "Expanded\n($d_{\\mathrm{eq}} = 2.002$ Å)"),
    ]
    for o_idx, n_top, n_bot, ni_col, ang_txt, dx_lbl, d_lbl in dimers:
        xo, zo = proj_xz(c2, o_idx)
        xt, zt = proj_xz(c2, n_top)
        xb, zb = proj_xz(c2, n_bot)
        xo0, zo0 = proj_xz(c0, o_idx)
        ax_a.plot([xt, xo, xb], [zt, zo, zb], color="#222222", lw=1.55, zorder=3)
        # Atoms
        ax_a.add_patch(Circle((xt, zt), 0.21, facecolor=ni_col, edgecolor="#111111", lw=0.55, zorder=5))
        ax_a.add_patch(Circle((xb, zb), 0.21, facecolor=ni_col, edgecolor="#111111", lw=0.55, zorder=5))
        ax_a.add_patch(Circle((xo, zo), 0.16, facecolor=C_ORANGE, edgecolor="#111111", lw=0.55, zorder=6))
        # Subtle apical oxygen displacement arrow from parent -> C2
        ax_a.annotate("", xy=(xo, zo + 0.30), xytext=(xo0, zo0 + 0.30),
                      arrowprops=dict(arrowstyle="-|>", color=C_VERM, lw=0.85, mutation_scale=6.5), zorder=7)
        # Angle label cleanly outside
        if o_idx == 1:
            ax_a.text(xo + 0.24, zo - 0.16, ang_txt, fontsize=6.0, fontweight="bold", ha="left", va="top", color="#222222")
            ax_a.text(xt, zt + 0.36, d_lbl, fontsize=5.6, ha="center", va="bottom", color=ni_col, fontweight="bold")
        else:
            ax_a.text(xo - 0.24, zo - 0.16, ang_txt, fontsize=6.0, fontweight="bold", ha="right", va="top", color="#222222")
            ax_a.text(xt, zt + 0.36, d_lbl, fontsize=5.6, ha="center", va="bottom", color=ni_col, fontweight="bold")

    # Small [110] and [001] orientation arrows in lower-left
    ax_a.annotate("", xy=(0.15, -2.42), xytext=(-0.58, -2.42), arrowprops=dict(arrowstyle="->", color="#333333", lw=0.65))
    ax_a.annotate("", xy=(-0.58, -1.72), xytext=(-0.58, -2.42), arrowprops=dict(arrowstyle="->", color="#333333", lw=0.65))
    ax_a.text(0.20, -2.42, "[110]", fontsize=5.6, va="center", ha="left")
    ax_a.text(-0.58, -1.66, "[001]", fontsize=5.6, va="bottom", ha="center")
    # Clean key at bottom right (generous horizontal gap between Ccce and C2)
    ax_a.plot([1.22, 1.68], [-2.42, -2.42], color="#B0B0B0", lw=1.0, ls="--")
    ax_a.text(1.75, -2.42, "$Ccce$", fontsize=5.5, va="center", color="#666666")
    ax_a.plot([2.65, 3.10], [-2.42, -2.42], color="#222222", lw=1.35)
    ax_a.text(3.18, -2.42, "$C2$", fontsize=5.5, va="center", color="#111111", fontweight="bold")

    ax_a.set_xlim(-0.78, 3.55)
    ax_a.set_ylim(-2.72, 2.95)
    ax_a.set_aspect("equal")
    ax_a.axis("off")

    # ---- Panel b: Structural configuration energies (lollipops) ----
    e_inv = float(j4j["runs"]["c2_4g3_inv_sym"]["dE_vs_ccce_mev_cell"])
    e_vals = [
        0.0,
        float(j4i2["dE_vs_ccce_mev_cell"]),
        float(j4j["runs"]["c2c_4h2"]["dE_vs_ccce_mev_cell"]),
        float(j4j["runs"]["c2_4g3"]["dE_vs_ccce_mev_cell"]),
    ]
    cats_b = ["$Ccce$", "$C222$", "$C2/c$", "$C2$"]
    cols_b = [C_GREY, C_BLUE, C_GREEN, C_VERM]
    xb = np.arange(4)
    ax_b.axhline(0.0, color="#333333", lw=0.6, zorder=1)
    for i, (ev, col) in enumerate(zip(e_vals, cols_b)):
        ax_b.plot([i, i], [0.0, ev], color=col, lw=1.4, zorder=2)
        ax_b.scatter([i], [ev], s=32, color=col, edgecolors="#111111", linewidths=0.45, zorder=4)
        dy_t = -6.0 if ev < -10 else (5.5 if i == 0 else -6.0)
        va_t = "top" if dy_t < 0 else "bottom"
        ax_b.text(i, ev + dy_t, f"{ev:.1f}" if ev != 0 else "0", ha="center", va=va_t, fontsize=5.5, color="#111111")
    # Open green square showing exact inversion-averaged C2 control (-65.8 meV)
    ax_b.scatter([2.0], [e_inv], s=26, facecolors="white", edgecolors=C_GREEN, linewidths=1.0, marker="s", zorder=5)
    ax_b.text(1.78, e_inv + 7.5, "inv-$C2$\n($-65.8$)", fontsize=4.6, color=C_GREEN, ha="right", va="bottom")
    # Bracket showing -62.2 meV separation between C2/c and C2
    ax_b.annotate("", xy=(3.28, e_vals[3]), xytext=(3.28, e_vals[2]),
                  arrowprops=dict(arrowstyle="<->", color=C_VERM, lw=0.75, shrinkA=0, shrinkB=0))
    ax_b.text(3.33, 0.5 * (e_vals[2] + e_vals[3]), "$-62.2$", fontsize=5.4, color=C_VERM, va="center", ha="left", fontweight="bold")
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(cats_b)
    ax_b.set_xlim(-0.45, 3.92)
    ax_b.set_ylim(-155, 16)
    ax_b.set_yticks([-150, -100, -50, 0])
    ax_b.set_ylabel("$\\Delta E$ (meV per cell)")

    # ---- Panel c: Polar-force reversal at fixed Q2 = 0.040 A, Q4 = 0 ----
    f4_neg = float(j4d["partA_sh9"]["mix_m1neg_m2pos"]["dF_projs_ev_a"]["u4_dot_F"]) * 1000.0
    f4_zero = float(j4a1["runs"]["m2_p0p040"]["mode_projs_sub"]["u4_dot_F"]) * 1000.0
    f4_pos = float(j4a1["runs"]["mix_m1_m2"]["mode_projs_sub"]["u4_dot_F"]) * 1000.0
    gamma_124 = -(f4_pos - f4_neg) / (2.0 * 0.015 * 0.040) / 1000.0  # eV/A^3

    q1_line = np.linspace(-0.0185, 0.0185, 50)
    f4_line = -gamma_124 * q1_line * 0.040 * 1000.0
    ax_c.axhline(0.0, color="#333333", lw=0.55, zorder=1)
    ax_c.axvline(0.0, color="#333333", lw=0.55, zorder=1)
    ax_c.plot(q1_line, f4_line, color=C_VERM, lw=1.05, ls="--", alpha=0.8, zorder=2)
    ax_c.scatter([-0.015, 0.0, 0.015], [f4_neg, f4_zero, f4_pos], s=32, color=C_VERM, edgecolors="#111111", linewidths=0.45, zorder=4)
    ax_c.text(0.018, 1.48, "$Q_2 = 0.040$ Å\n$\\gamma_{124} \\approx 2.3$ eV Å$^{-3}$", ha="right", va="top", fontsize=5.7, color="#222222")
    ax_c.set_xlim(-0.020, 0.020)
    ax_c.set_ylim(-1.85, 1.85)
    ax_c.set_xticks([-0.015, 0.0, 0.015])
    ax_c.set_yticks([-1.5, 0.0, 1.5])
    ax_c.set_xlabel("Breathing amplitude $Q_1$ (Å)")
    ax_c.set_ylabel("Polar force $\\mathcal{F}_4$ (meV Å$^{-1}$)")

    # ---- Panel d: Bond and moment disproportionation ----
    d_parent = 1.96596
    m_parent = float(j4a1["runs"]["base"]["ni_hubbard"]["atom_4"]["mag"])
    d_c2c = float(j4h2["geom"]["ni_mean_oeq_ang"]["atom_4"])
    m_c2c = abs(float(j4h2["tight_afm"]["ni_hubbard"]["atom_4"]["mag"]))
    d_con = float(j4g3["geom"]["ni_mean_oeq_ang"]["atom_4"])
    m_con = abs(float(j4g3["tight_afm"]["ni_hubbard"]["atom_4"]["mag"]))
    d_exp = float(j4g3["geom"]["ni_mean_oeq_ang"]["atom_16"])
    m_exp = abs(float(j4g3["tight_afm"]["ni_hubbard"]["atom_16"]["mag"]))

    ax_d.plot([d_con, d_exp], [m_con, m_exp], color="#AAAAAA", lw=1.0, zorder=2)
    ax_d.scatter([d_parent], [m_parent], s=28, facecolors="white", edgecolors=C_DGREY, linewidths=0.95, marker="o", label="$Ccce$", zorder=4)
    ax_d.scatter([d_c2c], [m_c2c], s=26, color=C_GREEN, edgecolors="#111111", linewidths=0.4, marker="s", label="$C2/c$", zorder=4)
    ax_d.scatter([d_con], [m_con], s=32, color=C_BLUE, edgecolors="#111111", linewidths=0.45, marker="o", label="$C2$ contr.", zorder=5)
    ax_d.scatter([d_exp], [m_exp], s=32, color=C_VERM, edgecolors="#111111", linewidths=0.45, marker="D", label="$C2$ exp.", zorder=5)
    ax_d.set_xlim(1.930, 2.015)
    ax_d.set_ylim(1.13, 1.54)
    ax_d.set_xticks([1.94, 1.96, 1.98, 2.00])
    ax_d.set_yticks([1.2, 1.3, 1.4, 1.5])
    ax_d.set_xlabel("Mean equatorial Ni–O (Å)")
    ax_d.set_ylabel("Projected Ni $|m_{3d}|$ ($\\mu_B$)")
    ax_d.legend(loc="upper left", frameon=False, fontsize=5.5, handletextpad=0.2, labelspacing=0.22)

    # ---- Panel e: Unoccupied apical oxygen spectral weight ----
    w_o1 = float(j4g3["pdos"]["atom_pdos"]["atom_1_O_p"]["unocc_0_2p5_ev"])
    w_o13 = float(j4g3["pdos"]["atom_pdos"]["atom_13_O_p"]["unocc_0_2p5_ev"])
    pct_inc = (w_o1 - w_o13) / w_o13 * 100.0
    xe = [0, 1]
    ax_e.bar(xe, [w_o1, w_o13], width=0.50, color=[C_BLUE, C_VERM], edgecolor="#222222", linewidth=0.55, alpha=0.88)
    ax_e.text(0, w_o1 + 0.007, f"{w_o1:.4f}", ha="center", va="bottom", fontsize=5.7)
    ax_e.text(1, w_o13 + 0.007, f"{w_o13:.4f}", ha="center", va="bottom", fontsize=5.7)
    # Clean bracket clearing 0.2466 cleanly
    ax_e.plot([0, 0, 1, 1], [0.278, 0.290, 0.290, 0.214], color="#222222", lw=0.65)
    ax_e.text(0.5, 0.293, f"+{pct_inc:.1f}%", ha="center", va="bottom", fontsize=5.9, fontweight="bold", color=C_BLUE)
    ax_e.text(0.98, 0.99, "$[E_{\\mathrm{F}}, E_{\\mathrm{F}}+2.5\\text{ eV}]$", transform=ax_e.transAxes,
              ha="right", va="top", fontsize=5.0, color="#444444")
    ax_e.set_xticks(xe)
    ax_e.set_xticklabels(["Contracted\n(O1)", "Expanded\n(O13)"])
    ax_e.set_xlim(-0.55, 1.55)
    ax_e.set_ylim(0.0, 0.340)
    ax_e.set_yticks([0.0, 0.1, 0.2, 0.3])
    ax_e.set_ylabel("Unoccupied apical O-$2p$ weight")

    # ---- Panel f: Interlayer magnetism survives buckling (180 -> 167 -> 163 deg) ----
    de_ccce = float(sdw["mag_24_50ry"]["heisenberg_mev"]["2JperpS2_from_FM_A"])
    de_c2_167 = float(j4e["c2_delta_e_perp_mev_per_bridge"])
    de_c2_163 = float(j4g2["delta_e_perp_mev_per_bridge"])
    xf = [0, 1, 2]
    vals_f = [de_ccce, de_c2_167, de_c2_163]
    cols_f = [C_BLUE, C_ORANGE, C_VERM]
    ax_f.bar(xf, vals_f, width=0.52, color=cols_f, edgecolor="#222222", linewidth=0.55, alpha=0.88)
    for i, vf in enumerate(vals_f):
        ax_f.text(i, vf + 4.0, f"{vf:.1f}", ha="center", va="bottom", fontsize=5.5, fontweight="bold")
        if i > 0:
            ax_f.text(i, vf - 22.0, f"({vf/de_ccce*100:.1f}%)", ha="center", va="center", fontsize=4.8, color="white", fontweight="bold")
    ax_f.set_xticks(xf)
    ax_f.set_xticklabels(["$Ccce$\n($180^\\circ$)", "$C2$\n($167^\\circ$)", "$C2$\n($163^\\circ$)"])
    ax_f.set_xlim(-0.55, 2.55)
    ax_f.set_ylim(0, 198)
    ax_f.set_yticks([0, 50, 100, 150])
    ax_f.set_ylabel("$\\Delta E_\\perp$ (meV per bridge)")

    _panel_label(ax_a, "a", dx_mm=-5.5, dy_mm=1.8)
    _panel_label(ax_b, "b", dx_mm=-9.5, dy_mm=2.5)
    _panel_label(ax_c, "c", dx_mm=-10.0, dy_mm=2.5)
    _panel_label(ax_d, "d", dx_mm=-9.5, dy_mm=2.0)
    _panel_label(ax_e, "e", dx_mm=-9.5, dy_mm=2.0)
    _panel_label(ax_f, "f", dx_mm=-10.0, dy_mm=2.0)

    _save_fig(fig, "fig2_coupled_distortions")


# =============================================================================
# EXTENDED DATA FIG. 1 | Magnetic lattice instabilities and the polar structural response
# Dimensions: 180 x 165 mm, 9 panels (a-i) in 3x3 layout
# =============================================================================
def generate_ed_fig1() -> None:
    phon = json.loads((V4_DIR / "v40_ccce_pbeu_phonons.json").read_text())
    j4a1 = json.loads((V4_DIR / "v40_job4a1_matched_curvature.json").read_text())
    j4a2 = json.loads((V4_DIR / "v40_job4a2_sensitivity.json").read_text())
    j4b1 = json.loads((V4_DIR / "v40_job4b1_descendants.json").read_text())
    j4b2 = json.loads((V4_DIR / "v40_job4b2_converged_descendants.json").read_text())
    j4d = json.loads((V4_DIR / "v40_job4d_decisive_controls.json").read_text())
    j4g3 = json.loads((V4_DIR / "v40_job4g3_c2_polished.json").read_text())
    j4h2 = json.loads((V4_DIR / "v40_job4h2_c2c_converged.json").read_text())
    j4i2 = json.loads((V4_DIR / "v40_job4i2_c222_converged.json").read_text())
    j4j = json.loads((V4_DIR / "v40_job4j_decisive_c2_vs_c2c.json").read_text())
    psec = json.loads((V4_DIR / "v40_polar_sector_audit.json").read_text())

    fig = plt.figure(figsize=(180.0 * MM_TO_IN, 165.0 * MM_TO_IN))
    # 3x3 grid with generous gutters
    r_y = [0.715, 0.390, 0.065]
    r_h = 0.225
    c_x = [0.075, 0.405, 0.725]
    c_w = 0.245
    ax_a = fig.add_axes([c_x[0], r_y[0], c_w, r_h])
    ax_b = fig.add_axes([c_x[1], r_y[0], c_w, r_h])
    ax_c = fig.add_axes([c_x[2], r_y[0], c_w, r_h])
    ax_d = fig.add_axes([c_x[0] + 0.045, r_y[1], c_w - 0.045, r_h])
    ax_e = fig.add_axes([c_x[1], r_y[1], c_w, r_h])
    ax_f = fig.add_axes([c_x[2], r_y[1], c_w, r_h])
    # Panel g: three adjacent amplitude mini-axes in slot [2, 0] with clean inter-axis gutters
    ax_g1 = fig.add_axes([c_x[0], r_y[2], 0.056, r_h])
    ax_g2 = fig.add_axes([c_x[0] + 0.098, r_y[2], 0.056, r_h])
    ax_g3 = fig.add_axes([c_x[0] + 0.196, r_y[2], 0.056, r_h])
    ax_h = fig.add_axes([c_x[1] - 0.005, r_y[2] - 0.01, c_w + 0.010, r_h + 0.01])
    ax_i = fig.add_axes([c_x[2], r_y[2], c_w, r_h])

    # ---- Panel a: Initial 40 Ry 2x2x1 magnetic phonons (72 modes) ----
    freqs = np.array(phon["phonons_gamma_ccce"]["all_freqs_cm1"], float)
    idx_m = np.arange(len(freqs))
    cols_a = [C_VERM if f < -5.0 else (C_GREY if abs(f) <= 5.0 else C_BLUE) for f in freqs]
    ax_a.axhline(0.0, color="#333333", lw=0.6, zorder=1)
    ax_a.scatter(idx_m, freqs, c=cols_a, s=9, linewidths=0.0, zorder=3)
    ax_a.text(0.96, 0.08, "40 Ry, $2\\times2\\times1$\ntrial eigenvectors", transform=ax_a.transAxes,
              ha="right", va="bottom", fontsize=5.5, color="#333333")
    ax_a.set_xlim(-2, 73)
    ax_a.set_ylim(-760, 760)
    ax_a.set_xticks([0, 20, 40, 60])
    ax_a.set_yticks([-600, -300, 0, 300, 600])
    ax_a.set_xlabel("Mode index")
    ax_a.set_ylabel("Signed $\\omega$ (cm$^{-1}$)")

    # ---- Panel b: Matched projected curvatures (Q0, Q1, Q2, Q4) ----
    m0 = j4a1["derived"]["mode0_central_0p005"]
    m1 = j4d["partA_sh9"]["pure_m1_p0p015"]
    m2 = j4a1["derived"]["mode2_onesided_0p040"]
    m4 = j4d["partA_sh9"]["pure_m4_p0p010"]
    xb = np.arange(4)
    kes = [m0["K_E_ev_a2"], m1["K_E_ev_a2"], m2["K_E_ev_a2"], m4["K_E_ev_a2"]]
    kfs = [m0["K_F_ev_a2"], m1["K_F_ev_a2"], m2["K_F_ev_a2"], m4["K_F_ev_a2"]]
    khs = [m0["K_harm_ev_a2"], m1["K_harm_ev_a2"], m2["K_harm_ev_a2"], m4["K_harm_ev_a2"]]
    ax_b.axhline(0.0, color="#333333", lw=0.6, zorder=1)
    ax_b.scatter(xb - 0.14, kes, s=22, facecolors="white", edgecolors=C_BLUE, linewidths=0.9, marker="o", label="$K_E$", zorder=3)
    ax_b.scatter(xb, kfs, s=22, facecolors="white", edgecolors=C_GREEN, linewidths=0.9, marker="^", label="$K_F$", zorder=3)
    ax_b.scatter(xb + 0.14, khs, s=26, color=C_VERM, edgecolors="#111111", linewidths=0.4, marker="D", label="$K_{\\mathrm{harm}}$", zorder=4)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(["$Q_0$", "$Q_1$", "$Q_2$", "$Q_4$"])
    ax_b.set_xlim(-0.5, 3.5)
    ax_b.set_ylim(-24, 4.5)
    ax_b.set_yticks([-20, -15, -10, -5, 0])
    ax_b.set_ylabel("Curvature (eV Å$^{-2}$)")
    ax_b.legend(loc="lower right", frameon=False, fontsize=5.4, handletextpad=0.15, labelspacing=0.2)

    # ---- Panel c: Small-amplitude frozen-displacement energies ----
    ax_c.axhline(0.0, color="#333333", lw=0.6, zorder=1)
    q0_x = [0.0, 0.005, 0.010]
    q0_y = [0.0, j4a1["runs"]["m0_p0p005"]["dE_mev_cell"], j4a1["runs"]["m0_p0p010"]["dE_mev_cell"]]
    q1_x = [0.0, 0.010, 0.015]
    q1_y = [0.0, j4a1["runs"]["m1_p0p010"]["dE_mev_cell"], j4d["partA_sh9"]["pure_m1_p0p015"]["dE_mev_cell"]]
    q2_x = [0.0, 0.020, 0.040]
    q2_y = [0.0, j4a1["runs"]["m2_p0p020"]["dE_mev_cell"], j4a1["runs"]["m2_p0p040"]["dE_mev_cell"]]
    q4_x = [0.0, 0.010]
    q4_y = [0.0, j4d["partA_sh9"]["pure_m4_p0p010"]["dE_mev_cell"]]
    ax_c.plot(q0_x, q0_y, color=C_GREY, lw=1.0, marker="o", ms=3.4, label="$Q_0$")
    ax_c.plot(q1_x, q1_y, color=C_BLUE, lw=1.15, marker="s", ms=3.4, label="$Q_1$")
    ax_c.plot(q2_x, q2_y, color=C_VERM, lw=1.15, marker="D", ms=3.3, label="$Q_2$")
    ax_c.plot(q4_x, q4_y, color=C_ORANGE, lw=1.0, marker="^", ms=3.6, label="$Q_4$")
    ax_c.set_xlim(-0.001, 0.044)
    ax_c.set_ylim(-3.15, 0.35)
    ax_c.set_xticks([0.0, 0.01, 0.02, 0.03, 0.04])
    ax_c.set_yticks([-3.0, -2.0, -1.0, 0.0])
    ax_c.set_xlabel("Amplitude $Q$ (Å)")
    ax_c.set_ylabel("$\\Delta E$ (meV per cell)")
    ax_c.legend(loc="lower left", frameon=False, fontsize=5.3, ncol=2, handlelength=1.1, columnspacing=0.6)

    # ---- Panel d: Breathing sensitivity (five Q1 = 0.015 A settings) ----
    s_lbls = ["Ref. (50 Ry)", "Smear 0.008", "Smear 0.008,\n$U=3$ eV", "55 Ry", "18-kpt ($2 k_z$)"]
    s_vals = [
        float(j4d["partA_sh9"]["pure_m1_p0p015"]["K_harm_ev_a2"]),
        float(j4a2["suites"]["smear_0p008_U4_50ry"]["m1_0p015"]["K_harm_ev_a2"]),
        float(j4a2["suites"]["smear_0p008_U3_50ry"]["m1_0p015"]["K_harm_ev_a2"]),
        float(j4a2["suites"]["cutoff_55ry_U4_0p015"]["m1_0p015"]["K_harm_ev_a2"]),
        float(j4d["partB_sh18"]["m1_p0p015_sh18"]["K_harm_ev_a2"]),
    ]
    yd = np.arange(len(s_lbls))
    ax_d.axvline(0.0, color="#333333", lw=0.6)
    ax_d.barh(yd, s_vals, height=0.52, color=[C_BLUE, C_ORANGE, C_VERM, C_GREEN, C_PURPLE], edgecolor="#222222", linewidth=0.45, alpha=0.88)
    for i, sv in enumerate(s_vals):
        ax_d.text(sv - 0.5, i, f"{sv:.1f}", ha="right", va="center", fontsize=5.3, color="#111111")
    ax_d.set_yticks(yd)
    ax_d.set_yticklabels(s_lbls, fontsize=5.5)
    ax_d.invert_yaxis()
    ax_d.set_xlim(-26.5, 0.5)
    ax_d.set_xticks([-25, -20, -15, -10, -5, 0])
    ax_d.set_xlabel("$K_{\\mathrm{harm}}(Q_1)$ (eV Å$^{-2}$)")

    # ---- Panel e: Full rank-10 polar-force sector response ----
    pn = psec["polar_force_sector_norms_mev_per_a"]
    e_vals = [pn["pure_Q1_0p015"], pn["pure_Q2_0p040"], pn["mix_posQ1_posQ2"], pn["mix_negQ1_posQ2"]]
    xe = np.arange(4)
    ax_e.bar(xe, e_vals, width=0.54, color=[C_GREY, C_GREY, C_VERM, C_BLUE], edgecolor="#222222", linewidth=0.45, alpha=0.88)
    for i, v in enumerate(e_vals):
        ax_e.text(i, v + 0.16, f"{v:.2f}", ha="center", va="bottom", fontsize=5.4)
    ax_e.text(0.04, 0.92, f"$\\cos\\theta = {psec['mixed_pair_cosine_overlap_matched_base']:.4f}$\n(rank-10 $P_{{\\mathrm{{pol}}}}$)",
              transform=ax_e.transAxes, fontsize=5.4, va="top", ha="left", color="#111111")
    ax_e.set_xticks(xe)
    ax_e.set_xticklabels(["$Q_1$", "$Q_2$", "$+Q_1$\n$+Q_2$", "$-Q_1$\n$+Q_2$"], fontsize=5.6)
    ax_e.set_ylim(0, 7.2)
    ax_e.set_yticks([0, 2, 4, 6])
    ax_e.set_ylabel("$\\|P_{\\mathrm{pol}}\\Delta\\mathbf{F}\\|$ (meV Å$^{-1}$)")

    # ---- Panel f: Honest ionic convergence (fmax vs target) ----
    f_vals = [
        float(j4a1["runs"]["base"]["fmax_ev_a"]),
        float(j4i2["tight_afm"]["fmax_ev_a"]),
        float(j4j["runs"]["c2c_4h2"]["fmax_ev_a"]),
        float(j4j["runs"]["c2_4g3"]["fmax_ev_a"]),
    ]
    xf = np.arange(4)
    f_targets = [0.00386, 0.00771, 0.01028, 0.01028]
    ax_f.bar(xf, f_vals, width=0.52, color=[C_GREY, C_BLUE, C_GREEN, C_VERM], edgecolor="#222222", linewidth=0.45, alpha=0.85, zorder=2)
    for i, (fv, ft) in enumerate(zip(f_vals, f_targets)):
        ax_f.hlines(ft, i - 0.34, i + 0.34, colors=C_VERM, linestyles="--", linewidths=1.05, zorder=4)
        ax_f.text(i, max(fv, ft) + 0.0022, f"{fv:.3f}", ha="center", va="bottom", fontsize=5.3)
    ax_f.plot([], [], color=C_VERM, ls="--", lw=1.05, label="Per-run target")
    ax_f.legend(loc="upper left", frameon=False, fontsize=5.0, handlelength=1.4, borderaxespad=0.2)
    ax_f.set_xticks(xf)
    ax_f.set_xticklabels(["$Ccce$", "$C222$", "$C2/c$", "$C2$"])
    ax_f.set_ylim(0, 0.075)
    ax_f.set_yticks([0.0, 0.02, 0.04, 0.06])
    ax_f.set_ylabel("Max residual force (eV Å$^{-1}$)")

    # ---- Panel g: Mode amplitudes (seed vs returned across Q1, Q2, Q4) ----
    q_c2 = j4g3["geom"]["q_mass_metric_rel_parent"]
    q_4b1_q4 = -0.0001066  # exact mass-metric unbiased 4B1 Q4
    # g1: Q1
    ax_g1.scatter([0], [0.025], s=24, facecolors="white", edgecolors=C_BLUE, linewidths=0.95, zorder=4)
    ax_g1.scatter([1], [q_c2["Q1_ang"]], s=24, color=C_BLUE, edgecolors="#111111", linewidths=0.4, zorder=5)
    ax_g1.plot([0, 1], [0.025, q_c2["Q1_ang"]], color=C_BLUE, lw=0.9)
    ax_g1.set_xlim(-0.4, 1.4); ax_g1.set_ylim(0.020, 0.035)
    ax_g1.set_xticks([0, 1]); ax_g1.set_xticklabels(["S", "F"], fontsize=5.4)
    ax_g1.set_yticks([0.020, 0.027, 0.034]); ax_g1.tick_params(axis="y", labelsize=5.2)
    ax_g1.set_title("$Q_1$ (Å)", fontsize=5.8, pad=2.0)
    # g2: Q2
    ax_g2.scatter([0], [0.220], s=24, facecolors="white", edgecolors=C_GREEN, linewidths=0.95, zorder=4)
    ax_g2.scatter([1], [q_c2["Q2_ang"]], s=24, color=C_GREEN, edgecolors="#111111", linewidths=0.4, zorder=5)
    ax_g2.plot([0, 1], [0.220, q_c2["Q2_ang"]], color=C_GREEN, lw=0.9)
    ax_g2.set_xlim(-0.4, 1.4); ax_g2.set_ylim(0.18, 0.38)
    ax_g2.set_xticks([0, 1]); ax_g2.set_xticklabels(["S", "F"], fontsize=5.4)
    ax_g2.set_yticks([0.20, 0.28, 0.36]); ax_g2.tick_params(axis="y", labelsize=5.2)
    ax_g2.set_title("$Q_2$ (Å)", fontsize=5.8, pad=2.0)
    # g3: Q4 (growing from -3.0 to -5.90 x 10^-3 A, plus unseeded Q4 at -0.11 x 10^-3 A)
    ax_g3.axhline(0.0, color="#888888", lw=0.5, ls=":")
    ax_g3.scatter([0], [-0.0030], s=22, facecolors="white", edgecolors=C_VERM, linewidths=0.9, zorder=4)
    ax_g3.scatter([1], [q_c2["Q4_ang"]], s=22, color=C_VERM, edgecolors="#111111", linewidths=0.4, zorder=5)
    ax_g3.plot([0, 1], [-0.0030, q_c2["Q4_ang"]], color=C_VERM, lw=0.9)
    ax_g3.scatter([1], [q_4b1_q4], s=20, color=C_ORANGE, marker="^", edgecolors="#111111", linewidths=0.35, zorder=5)
    ax_g3.text(1.02, -0.00075, "Unseeded\n$Q_4$", fontsize=4.6, ha="center", va="top", color="#8C4E00")
    ax_g3.set_xlim(-0.4, 1.4); ax_g3.set_ylim(-0.0068, 0.0006)
    ax_g3.set_xticks([0, 1]); ax_g3.set_xticklabels(["S", "F"], fontsize=5.4)
    ax_g3.set_yticks([-0.006, -0.003, 0.0]); ax_g3.set_yticklabels(["-6.0", "-3.0", "0"], fontsize=5.2)
    ax_g3.set_title("$Q_4$ ($10^{-3}$ Å)", fontsize=5.6, pad=2.0)

    # ---- Panel h: Actual periodic upper Ni-O_eq plane (shared O8/9 vs O20/21) ----
    cell = np.array(j4a1["cell_ang_rh"], float)
    c2 = np.array(j4g3["tight_afm"]["coords_cart_ang"], float)
    # Replicate upper layer atoms: Ni4 (blue), Ni16 (vermilion), O8, O9 (162.6 deg), O20, O21 (170.3 deg)
    upper_atoms = [(4, "Ni_c"), (16, "Ni_e"), (8, "O_166"), (9, "O_166"), (20, "O_170"), (21, "O_170")]
    pts_h = []
    for i1 in (-1, 0, 1):
        for i2 in (-1, 0, 1):
            shift = i1 * cell[0] + i2 * cell[1]
            for idx, kind in upper_atoms:
                p = c2[idx] + shift
                if -2.5 <= p[0] <= 6.2 and -2.5 <= p[1] <= 6.2:
                    pts_h.append((idx, kind, p[0], p[1]))
    # Draw bonds: solid for short Ni4-O (<1.96), dashed for long Ni16-O (>1.97)
    for _, ka, xa, ya in pts_h:
        if not ka.startswith("Ni"): continue
        for _, kb, xb, yb in pts_h:
            if not kb.startswith("O"): continue
            d = math.hypot(xa - xb, ya - yb)
            if d < 2.25:
                is_short = (ka == "Ni_c")
                ax_h.plot([xa, xb], [ya, yb], color=C_BLUE if is_short else C_VERM,
                          lw=1.15 if is_short else 0.9, ls="-" if is_short else "--", zorder=2)
    for _, k, xp, yp in pts_h:
        if k == "Ni_c":
            ax_h.add_patch(Circle((xp, yp), 0.30, facecolor=C_BLUE, edgecolor="#111111", lw=0.45, zorder=5))
        elif k == "Ni_e":
            ax_h.add_patch(Circle((xp, yp), 0.30, facecolor=C_VERM, edgecolor="#111111", lw=0.45, zorder=5))
        elif k == "O_166":
            ax_h.add_patch(Circle((xp, yp), 0.21, facecolor=C_ORANGE, edgecolor="#111111", lw=0.65, zorder=4))
        elif k == "O_170":
            ax_h.add_patch(Circle((xp, yp), 0.21, facecolor="white", edgecolor=C_GREEN, lw=1.0, zorder=4))
    # Clean mini-legend at top
    ax_h.scatter([], [], s=24, color=C_BLUE, edgecolors="#111111", linewidths=0.4, label="Ni4 (1.94 Å)")
    ax_h.scatter([], [], s=24, color=C_VERM, edgecolors="#111111", linewidths=0.4, label="Ni16 (2.00 Å)")
    ax_h.scatter([], [], s=20, color=C_ORANGE, edgecolors="#111111", linewidths=0.6, label="O8–11 ($163^\\circ$)")
    ax_h.scatter([], [], s=20, facecolors="white", edgecolors=C_GREEN, linewidths=1.0, label="O20–23 ($170^\\circ$)")
    ax_h.legend(loc="upper center", bbox_to_anchor=(0.50, 1.21), ncol=2, frameon=False, fontsize=5.0, handletextpad=0.15, columnspacing=0.6)
    ax_h.set_xlim(-2.2, 6.0)
    ax_h.set_ylim(-2.2, 5.7)
    ax_h.set_aspect("equal")
    ax_h.axis("off")

    # ---- Panel i: Complete oxygen spectral redistribution (apical + equatorial link classes) ----
    w_o1 = float(j4g3["pdos"]["atom_pdos"]["atom_1_O_p"]["unocc_0_2p5_ev"])
    w_o13 = float(j4g3["pdos"]["atom_pdos"]["atom_13_O_p"]["unocc_0_2p5_ev"])
    w_eq1 = float(psec["c2_equatorial_group_means"]["O8_to_O11_unocc_o2p"])
    w_eq2 = float(psec["c2_equatorial_group_means"]["O20_to_O23_unocc_o2p"])
    xi = [0.0, 0.85, 2.05, 2.90]
    vi = [w_o1, w_o13, w_eq1, w_eq2]
    ci = [C_BLUE, C_VERM, C_ORANGE, C_GREEN]
    ax_i.bar(xi, vi, width=0.58, color=ci, edgecolor="#222222", linewidth=0.45, alpha=0.88)
    for x0, v0 in zip(xi, vi):
        ax_i.text(x0, v0 + 0.007, f"{v0:.3f}", ha="center", va="bottom", fontsize=5.2)
    ax_i.axvline(1.45, color="#CCCCCC", lw=0.65, ls=":")
    ax_i.text(0.42, 0.285, "Apical", ha="center", va="top", fontsize=5.3, color="#333333")
    ax_i.text(2.47, 0.285, "Equatorial", ha="center", va="top", fontsize=5.3, color="#333333")
    ax_i.set_xticks(xi)
    ax_i.set_xticklabels(["O1\n(contr.)", "O13\n(exp.)", "$163^\\circ$\nlinks", "$170^\\circ$\nlinks"], fontsize=5.3)
    ax_i.set_xlim(-0.55, 3.45)
    ax_i.set_ylim(0, 0.305)
    ax_i.set_yticks([0.0, 0.1, 0.2, 0.3])
    ax_i.set_ylabel("Unoccupied O-$2p$ weight")

    _panel_label(ax_a, "a", dx_mm=-9.5, dy_mm=2.0)
    _panel_label(ax_b, "b", dx_mm=-9.5, dy_mm=2.0)
    _panel_label(ax_c, "c", dx_mm=-9.5, dy_mm=2.0)
    _panel_label(ax_d, "d", dx_mm=-17.0, dy_mm=2.0)
    _panel_label(ax_e, "e", dx_mm=-9.5, dy_mm=2.0)
    _panel_label(ax_f, "f", dx_mm=-9.5, dy_mm=2.0)
    _panel_label(ax_g1, "g", dx_mm=-9.5, dy_mm=3.5)
    _panel_label(ax_h, "h", dx_mm=-7.0, dy_mm=3.5)
    _panel_label(ax_i, "i", dx_mm=-9.5, dy_mm=2.0)

    _save_fig(fig, "ed_fig1_phonons_coupling")


def main() -> None:
    generate_fig1()
    generate_fig2()
    generate_fig3()
    generate_fig4()
    generate_ed_fig1()
    generate_ed_fig2()
    generate_ed_fig3()
    print("ALL 7 COMPLETE v4.0 FIGURES GENERATED!", flush=True)


if __name__ == "__main__":
    main()
