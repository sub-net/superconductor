"""Generate master 114-crystal CSV and 4 publication-grade morning plots for DISCOVERY_REPORT.md."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS = Path("results")


def build_master_114_csv() -> list[dict]:
    rows: list[dict] = []
    seen: set[str] = set()

    # Load DFPT ASR & EPC verification metadata
    dfpt_map: dict[str, str] = {
        "KB3C3": "DFPT-FAILED",
        "NaCaB6C6": "DFPT-Gamma-ASR-verified",
        "SnB3C7": "DFPT-Gamma-ASR-verified",
        "PbB3C7": "DFPT-Gamma-ASR-verified+Gamma-EPC",
        "NH4SrB6C6": "DFPT-Gamma-cage-real-rotor-saddle",
        "NH4PbB6C6": "DFPT-Gamma-cage-real-rotor-saddle",
        "InB2C8": "DFPT-full-BZ-verified+ab-initio-EPC",
    }
    dft_formulas: set[str] = set()
    for p in [
        RESULTS / "obj2_qe76_out" / "obj2_dft_results.json",
        RESULTS / "round5_dft_out" / "round5_dft_results.json",
    ]:
        if p.exists():
            for r in json.loads(p.read_text()).get("results", []):
                if r.get("status") == "ok":
                    dft_formulas.add(r["formula"])

    # 1. Existing Rounds 1-3 master 80 crystals
    m80 = RESULTS / "master_80_crystals.csv"
    if m80.exists():
        with m80.open() as fh:
            for r in csv.DictReader(fh):
                f = r["formula"]
                if f in seen:
                    continue
                seen.add(f)
                tier = dfpt_map.get(f)
                if not tier:
                    has_dft = bool(r.get("qe_n_ef_at_sp") or f in dft_formulas)
                    tier = "DFT-electronic-only" if has_dft else "MACE-only"
                rows.append({
                    "round": r.get("round", "R1-R3"),
                    "formula": f,
                    "family": r.get("family", "clathrate"),
                    "ef_mace_ev_at": r.get("mace_ef_ev_at", ""),
                    "mace_wmin_thz": r.get("mace_w_min_thz", ""),
                    "mace_wlog_k": r.get("mace_w_log_k", ""),
                    "mace_stable": r.get("mace_stable", ""),
                    "verification_tier": tier,
                })

    # 2. Round 4a (16 zero-B-B-bond XYB4C16)
    r4_p = RESULTS / "round4_gpu_out" / "round2_gpu_results.json"
    if r4_p.exists():
        for r in json.loads(r4_p.read_text()).get("results", []):
            f = r["formula"]
            if f in seen:
                continue
            seen.add(f)
            tier = dfpt_map.get(f, "DFT-electronic-only" if f in dft_formulas else "MACE-only")
            rows.append({
                "round": "R4a",
                "formula": f,
                "family": "Round4_XYB4C16",
                "ef_mace_ev_at": r.get("e_formation_ev_atom", ""),
                "mace_wmin_thz": r.get("omega_min_thz", ""),
                "mace_wlog_k": r.get("omega_log_phonon_dos_k", ""),
                "mace_stable": r.get("dynamically_stable", ""),
                "verification_tier": tier,
            })

    # 3. Round 5 (18 B-C-N & XB12 superatoms)
    r5_p = RESULTS / "round5_gpu_out" / "round2_gpu_results.json"
    if r5_p.exists():
        for r in json.loads(r5_p.read_text()).get("results", []):
            f = r["formula"]
            if f in seen:
                continue
            seen.add(f)
            fam = "Round5_XB12" if f.endswith("B12") else "Round5_BCN"
            tier = dfpt_map.get(f, "DFT-electronic-only" if f in dft_formulas else "MACE-only")
            rows.append({
                "round": "R5",
                "formula": f,
                "family": fam,
                "ef_mace_ev_at": r.get("e_formation_ev_atom", ""),
                "mace_wmin_thz": r.get("omega_min_thz", ""),
                "mace_wlog_k": r.get("omega_log_phonon_dos_k", ""),
                "mace_stable": r.get("dynamically_stable", ""),
                "verification_tier": tier,
            })

    out_csv = RESULTS / "master_114_crystals.csv"
    fieldnames = ["round", "formula", "family", "ef_mace_ev_at", "mace_wmin_thz", "mace_wlog_k", "mace_stable", "verification_tier"]
    with out_csv.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} unique crystals to {out_csv}")
    return rows


def plot_master_landscape(rows: list[dict]) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(10.5, 6.2), dpi=180)

    tier_style = {
        "DFPT-full-BZ-verified+ab-initio-EPC": ("#0B7285", "*", 220, "DFPT Full-BZ + Ab-Initio EPC"),
        "DFPT-Gamma-ASR-verified+Gamma-EPC": ("#2B8A3E", "D", 130, "DFPT Gamma-ASR + Gamma EPC (Novel)"),
        "DFPT-Gamma-ASR-verified": ("#2F9E44", "s", 110, "DFPT Gamma-ASR Verified"),
        "DFPT-Gamma-cage-real-rotor-saddle": ("#E67700", "^", 120, "DFPT Cage Real / NH4 Rotor Saddle"),
        "DFPT-FAILED": ("#C92A2A", "X", 150, "DFPT FAILED (MLIP False Positive)"),
        "DFT-electronic-only": ("#1971C2", "o", 70, "DFT Electronic Only (needs DFPT)"),
        "MACE-only": ("#ADB5BD", "o", 36, "MACE-MP-0 Only (unverified)"),
    }
    plotted_labels: set[str] = set()
    labels_to_annotate = {
        "PbB3C7", "SnB3C7", "NaCaB6C6", "NH4SrB6C6", "KB3C3", "SrB3C3",
        "KInB4C16", "InB12", "CsB12", "SrB4C5N", "NaSrB6C6", "KCaB6C6", "RbPbB6C6", "InB2C8",
    }
    offsets = {
        "InB2C8": (-0.11, 22),
        "PbB3C7": (-0.11, -30),
        "SnB3C7": (0.03, -24),
        "KB3C3": (0.03, -22),
        "NaCaB6C6": (-0.14, 24),
        "KCaB6C6": (0.03, 18),
        "NaSrB6C6": (-0.15, -24),
        "SrB4C5N": (-0.14, 18),
        "NH4SrB6C6": (0.03, 16),
        "InB12": (-0.11, 18),
        "CsB12": (0.03, -18),
        "SrB3C3": (0.03, -20),
        "KInB4C16": (0.03, 16),
        "RbPbB6C6": (0.03, 12),
    }

    for r in rows:
        try:
            ef = float(r["ef_mace_ev_at"])
            wlog = float(r["mace_wlog_k"])
        except (ValueError, TypeError):
            continue
        if not (-2.0 <= ef <= 1.2 and 150 <= wlog <= 1200):
            continue
        tier = r["verification_tier"]
        color, marker, size, label = tier_style.get(tier, ("#ADB5BD", "o", 30, "Other"))
        alpha = 0.95 if tier != "MACE-only" else 0.45
        lbl = label if label not in plotted_labels else None
        if lbl:
            plotted_labels.add(label)
        ax.scatter(ef, wlog, c=color, marker=marker, s=size, alpha=alpha, edgecolors="black" if tier != "MACE-only" else "none", linewidths=0.7, label=lbl, zorder=4 if tier != "MACE-only" else 2)
        if r["formula"] in labels_to_annotate:
            dx, dy = offsets.get(r["formula"], (0.025, 14))
            ax.annotate(r["formula"], (ef, wlog), xytext=(ef + dx, wlog + dy), fontsize=8.5, fontweight="bold", color=color)

    ax.axvline(0.0, color="#495057", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.set_xlabel("MACE-MP-0 Formation Energy vs Elements (eV/atom)  [more negative = more exothermic]", fontsize=10.5)
    ax.set_ylabel("Phonon Logarithmic Average Frequency ω_log (K)", fontsize=10.5)
    ax.set_title(f"Ambient-Pressure Superconductor Discovery Landscape ({len(rows)} Screened Crystals, Rounds 1–5)", fontsize=12, fontweight="bold")
    ax.legend(loc="lower left", fontsize=8.5, framealpha=0.92)
    plt.tight_layout()
    out = RESULTS / "master_landscape_114.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def plot_dfpt_asr_verdicts() -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=180)

    items = [
        ("KB3C3\n(MACE: -0.01 THz)", -12.49, "#C92A2A", "DFPT-FAILED\n(Kohn anomaly)"),
        ("NH4PbB6C6\n(98.8% H rotor)", -5.71, "#F08C00", "Cage real (+3.85 THz)\nH-libration saddle"),
        ("NH4SrB6C6\n(98.6% H rotor)", -3.60, "#F08C00", "Cage real (+2.24 THz)\nH-libration saddle"),
        ("NaCaB6C6\n(B6C6 clathrate)", +3.75, "#2F9E44", "DFPT-Gamma-ASR\nVERIFIED"),
        ("PbB3C7\n(Novel 10-at)", +4.69, "#2B8A3E", "DFPT-Gamma-ASR\n+ 300 K MD PASS"),
        ("SnB3C7\n(Novel 10-at)", +4.71, "#2F9E44", "DFPT-Gamma-ASR\nVERIFIED"),
    ]
    names = [x[0] for x in items]
    vals = [x[1] for x in items]
    cols = [x[2] for x in items]
    tags = [x[3] for x in items]

    y = np.arange(len(items))
    bars = ax.barh(y, vals, color=cols, edgecolor="black", linewidth=0.8, height=0.58)
    ax.axvline(0.0, color="black", linewidth=1.1)
    ax.axvline(-0.5, color="#C92A2A", linestyle="--", linewidth=0.9, alpha=0.6, label="Instability threshold (-0.5 THz)")

    for bar, val, tag in zip(bars, vals, tags):
        xpos = val + 0.35 if val >= 0 else val - 0.35
        ha = "left" if val >= 0 else "right"
        ax.text(xpos, bar.get_y() + bar.get_height() / 2, f"{val:+.2f} THz  ({tag})", va="center", ha=ha, fontsize=8.3, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=9.5)
    ax.set_xlim(-19.5, 11.5)
    ax.set_xlabel("Minimum Optical Phonon Frequency at Γ after Exact Crystal ASR (THz)", fontsize=10.5)
    ax.set_title("Failure Mode 4: Real QE 7.6 DFPT + Crystal ASR Audits (Exposing MACE-MP-0 False Positives)", fontsize=11.5, fontweight="bold")
    ax.legend(loc="lower right", fontsize=9)
    plt.tight_layout()
    out = RESULTS / "dfpt_asr_verdicts.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def plot_synthesis_pressure_hull() -> None:
    o4 = json.loads((RESULTS / "obj4_hull_hp_md_out" / "obj4_hull_hp_md.json").read_text())
    by_f = {r["formula"]: r for r in o4["hull_and_hp"]}

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(12.0, 5.6), dpi=180)
    pressures = [0, 15, 30, 50]

    series = [
        ("SrB3C3", "SrB3C3 (exp. 50 GPa DAC control)", "#1864AB", "o", "-"),
        ("KCaB6C6", "KCaB6C6 (75 K lit., stabilizes ~12 GPa)", "#0B7285", "s", "-"),
        ("NaSrB6C6", "NaSrB6C6 (72–82 K lit., stabilizes ~16 GPa)", "#2B8A3E", "^", "-"),
        ("NH4SrB6C6", "NH4SrB6C6 (novel rotor; kinetic/ion-exchange)", "#E67700", "D", "--"),
        ("RbPbB6C6", "RbPbB6C6 (88 K lit., stabilizes >50 GPa)", "#862E9C", "v", "--"),
        ("PbB3C7", "PbB3C7 (novel DFPT+MD winner; >50 GPa / non-eq)", "#C92A2A", "P", "-."),
        ("KInB4C16", "KInB4C16 (novel zero-B-B non-toxic; >50 GPa)", "#5C940D", "X", "-."),
        ("InB2C8", "InB2C8 (94.6 K benchmark; high-P / non-eq)", "#495057", "*", ":"),
    ]
    for f, lbl, col, mk, ls in series:
        if f not in by_f:
            continue
        r = by_f[f]
        ys = [r["dh_hull_0gpa_mev"], r["dh_hull_15gpa_mev"], r["dh_hull_30gpa_mev"], r["dh_hull_50gpa_mev"]]
        ax.plot(pressures, ys, label=lbl, color=col, marker=mk, linestyle=ls, linewidth=2.1, markersize=7)

    ax.axhline(0.0, color="black", linewidth=1.2)
    ax.axhspan(-420, 50, color="#D3F9D8", alpha=0.35, label="Thermodynamic DAC synthesis window (ΔH ≤ +50 meV/at)")
    ax.set_xlabel("Hydrostatic Synthesis Pressure P (GPa)", fontsize=10.5)
    ax.set_ylabel("Enthalpy Above Competing-Phase Hull ΔH_hull(P) (meV/atom)", fontsize=10.5)
    ax.set_title("Competing-Phase Convex Hull H(P) = E + PV (vs MB6, MC2, cBN, C_diamond, Elements)", fontsize=11.5, fontweight="bold")
    ax.set_xlim(-2, 52)
    ax.set_ylim(-420, 800)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8.3, framealpha=0.95)
    plt.tight_layout()
    out = RESULTS / "synthesis_pressure_hull.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def plot_md_and_epc() -> None:
    o4 = json.loads((RESULTS / "obj4_hull_hp_md_out" / "obj4_hull_hp_md.json").read_text())
    md_rows = sorted(o4["md_300k"], key=lambda r: r["framework_rmsd_angstrom"])

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.0), dpi=180)

    # Panel A: 300 K NVT MD B-C framework RMSD
    names = [r["formula"] for r in md_rows]
    rmsds = [r["framework_rmsd_angstrom"] for r in md_rows]
    cols = ["#2B8A3E" if r["cage_intact_300k"] else "#C92A2A" for r in md_rows]
    y = np.arange(len(names))
    ax1.barh(y, rmsds, color=cols, edgecolor="black", linewidth=0.7, height=0.6)
    ax1.axvline(0.45, color="#C92A2A", linestyle="--", linewidth=1.1, label="Intact cage threshold (0.45 Å)")
    for i, (val, r) in enumerate(zip(rmsds, md_rows)):
        ax1.text(val + 0.015, i, f"{val:.3f} Å ({'PASS' if r['cage_intact_300k'] else 'SOFT'})", va="center", fontsize=8.2, fontweight="bold")
    ax1.set_yticks(y)
    ax1.set_yticklabels(names, fontsize=9.0)
    ax1.set_xlim(0, 1.02)
    ax1.set_xlabel("300 K NVT MD B–C Framework RMSD (Å)", fontsize=10)
    ax1.set_title("Room-Temperature (300 K) Thermal Stability", fontsize=11, fontweight="bold")
    ax1.legend(loc="lower right", fontsize=8.5)

    # Panel B: Uncalibrated QE 7.2 Full-BZ Ab-Initio a2F(omega) of InB2C8
    a2f_p = RESULTS / "obj5_epc_out" / "InB2C8" / "a2F.dos4"
    if a2f_p.exists():
        RY_TO_MEV = 13605.693
        ws, vals = [], []
        for ln in a2f_p.read_text().splitlines():
            ps = ln.split()
            if len(ps) >= 2:
                try:
                    w, v = float(ps[0]), float(ps[1])
                    if w > 0:
                        ws.append(w * RY_TO_MEV)
                        vals.append(v)
                except ValueError:
                    pass
        ax2.fill_between(ws, vals, color="#1971C2", alpha=0.30)
        ax2.plot(ws, vals, color="#1864AB", linewidth=1.8, label="InB2C8 full-BZ α²F(ω) (QE 7.2, σ=0.02 Ry)")
        ax2.text(
            0.97, 0.94,
            "Uncalibrated QE 7.2 Full-BZ EPC (InB2C8):\n"
            "• λ = 1.960, ω_log = 463.7 K, ω₂ = 743.3 K\n"
            "• Exact ME T_c(μ*=0.10) = 91.6 K (lit. 94.6 K)\n"
            "• Exact ME T_c(μ*=0.13) = 84.8 K (lit. 86.0 K)\n"
            "• RPA μ*=0.16 T_c = 78.7 K (> LN₂ 77 K!)\n\n"
            "Novel PbB3C7 (QE 7.2 Γ-point EPC):\n"
            "• λ_Γ = 1.11–1.84, ω_log = 814 K",
            transform=ax2.transAxes,
            ha="right", va="top", fontsize=8.3,
            bbox={"boxstyle": "round,pad=0.45", "facecolor": "white", "alpha": 0.92, "edgecolor": "#ADB5BD"},
        )
        ax2.set_xlabel("Phonon Energy ħω (meV)", fontsize=10)
        ax2.set_ylabel("Eliashberg Spectral Function α²F(ω)", fontsize=10)
        ax2.set_title("Uncalibrated Ab-Initio α²F(ω) & Matsubara ME T_c", fontsize=11, fontweight="bold")
        ax2.legend(loc="lower right", fontsize=8.3)

    plt.tight_layout()
    out = RESULTS / "md_300k_and_epc.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def main() -> None:
    rows = build_master_114_csv()
    plot_master_landscape(rows)
    plot_dfpt_asr_verdicts()
    plot_synthesis_pressure_hull()
    plot_md_and_epc()


if __name__ == "__main__":
    main()
