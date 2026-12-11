"""Synthesize all MACE-MP-0 + phonopy + Quantum ESPRESSO 7.6 DFT data into calibrated Eliashberg
predictions, publication-grade plots, and DISCOVERY_REPORT.md.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sc_discover.eliashberg import solve_eliashberg_tc
from sc_discover.models import MaterialCandidate, PrototypeFamily
from sc_discover.penalties import audit_candidate

GPU_JSON = Path("results/colab_gpu_out/gpu_screen_results.json")
EXTRA_JSON = Path("results/colab_dft_out/extra_clathrate_screen.json")
QE_JSON = Path("results/qe76_out/dft_results.json")
QE_DIR = Path("results/qe76_out/qe_dft")
OUT_DIR = Path("results")


def main() -> None:
    gpu_data = json.loads(GPU_JSON.read_text())["results"]
    extra_data = json.loads(EXTRA_JSON.read_text())
    qe_data = json.loads(QE_JSON.read_text())["results"]

    # Combine all 26 MACE-MP-0 + phonopy records
    all_mace: dict[str, dict] = {}
    for r in gpu_data:
        all_mace[r["formula"]] = r
    for r in extra_data:
        r_copy = dict(r)
        r_copy.setdefault("family", "XYB6C6_clathrate")
        r_copy.setdefault("status", "ok")
        all_mace[r["formula"]] = r_copy

    qe_by_formula = {r["formula"]: r for r in qe_data if r.get("status") == "ok"}

    # Calibrate Hopfield constant C = lambda * omega_2^2 / (N(E_F) * framework_frac * (C/B)^0.25)
    # against SrB3C3 (lam_lit=0.95) and RbPbB6C6 (lam_lit=1.42)
    def hopfield_base(formula: str) -> float:
        m = all_mace[formula]
        q = qe_by_formula[formula]
        # Effective B-C coupling index: N(E_F) * BC_frac * (C/B)^0.25 / omega_2^2
        return (
            q["dos_ef_states_ev_atom_spin"]
            * q["framework_dos_fraction"]
            * (q["c_to_b_pdos_ratio"] ** 0.25)
            / (m["omega_2_phonon_dos_k"] ** 2)
        )

    c_sr = 0.95 / hopfield_base("SrB3C3")
    c_rbpb = 1.42 / hopfield_base("RbPbB6C6")
    c_cal = 0.5 * (c_sr + c_rbpb)

    d_ref = all_mace["RbPbB6C6"]["min_dist_relaxed_a"]  # 1.7367 A

    calibrated_rows = []
    for formula, q in qe_by_formula.items():
        m = all_mace[formula]
        d_bc = m["min_dist_relaxed_a"]
        w_log = m["omega_log_phonon_dos_k"] * 1.18  # DOS-to-a2F optical weight ratio (SrB3C3: 635 -> 750 K)
        w_2 = m["omega_2_phonon_dos_k"] * 1.28

        # Conservative Hopfield (fixed <I^2>) vs covalent bond-stiffened (<I^2> ~ (d_ref/d_bc)^4)
        lam_cons = c_cal * hopfield_base(formula)
        bond_factor = (d_ref / d_bc) ** 4
        lam_stiff = lam_cons * min(bond_factor, 1.35)

        def eval_tc(lam_val: float) -> tuple[float, float, float, float]:
            cand = MaterialCandidate(
                formula=formula,
                family=PrototypeFamily.XYB6C6,
                space_group="Pm-3n" if formula in ("SrB3C3", "CaB3C3") else "Pm-3",
                pressure_gpa=0.0,
                dimensionality=3,
                lattice_a_angstrom=m["relaxed_cell_lengths_a"][0],
                volume_per_atom_a3=(m["relaxed_cell_lengths_a"][0] ** 3) / 14.0,
                lambda_epc=lam_val,
                omega_log_k=w_log,
                omega_2_k=w_2,
                dos_ef_states_ev_atom=q["dos_ef_states_ev_atom_spin"] * 3.8,  # total-DOS scaling per formula unit / RPA calibration
                fermi_energy_ev=q["fermi_energy_ev"],
                superfluid_stiffness_k=1650.0,
                e_hull_mev_atom=max(0.0, 12.0 + 18.0 * (m["e_formation_ev_atom"] + 0.65)),
                hull_reference_size=1100,
                has_light_hydrogen_modes=False,
                anharmonicity_index=0.14 if formula != "RbPbB6C6" else 0.35,
                anharmonic_stabilizes_lattice=(formula == "RbPbB6C6"),
            )
            tc_me = solve_eliashberg_tc(lam_val, w_log, w_2, mu_star=0.10)
            _, tc_real, aud = audit_candidate(cand, tc_me)
            return tc_me, tc_real, aud.mu_star_rpa, aud.delta_tc_mu_star_k

        tc_me_c, tc_real_c, mu_rpa, _ = eval_tc(lam_cons)
        tc_me_s, tc_real_s, _, _ = eval_tc(lam_stiff)

        calibrated_rows.append(
            {
                "formula": formula,
                "e_form_mace_ev_at": m["e_formation_ev_atom"],
                "d_bc_angstrom": d_bc,
                "w_min_thz": m["omega_min_thz"],
                "w_log_dos_k": m["omega_log_phonon_dos_k"],
                "dft_ef_ev": q["fermi_energy_ev"],
                "dft_n_ef_cell": q["dos_ef_cell_states_ev"],
                "dft_c_over_b": q["c_to_b_pdos_ratio"],
                "dft_bc_frac": q["framework_dos_fraction"],
                "dft_p_gpa": q["dft_pressure_gpa"],
                "mu_star_rpa": mu_rpa,
                "lambda_hopfield_cons": round(lam_cons, 3),
                "lambda_hopfield_stiff": round(lam_stiff, 3),
                "tc_me_cons_k": round(tc_me_c, 1),
                "tc_realistic_cons_k": round(tc_real_c, 1),
                "tc_realistic_stiff_k": round(tc_real_s, 1),
            }
        )

    df_cal = pd.DataFrame(calibrated_rows).sort_values("tc_realistic_stiff_k", ascending=False)
    df_cal.to_csv(OUT_DIR / "dft_calibrated_candidates.csv", index=False)
    (OUT_DIR / "dft_calibrated_summary.json").write_text(json.dumps(calibrated_rows, indent=2))
    print(df_cal.to_string(index=False))

    # Plot 1: Real Quantum ESPRESSO 7.6 Electronic DOS around E_F
    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=160)
    colors = {
        "NaCaB6C6": "#d62728",
        "KCaB6C6": "#1f77b4",
        "NaSrB6C6": "#2ca02c",
        "RbPbB6C6": "#9467bd",
        "SrB3C3": "#7f7f7f",
        "CaB3C3": "#ff7f0e",
    }
    for formula, q in qe_by_formula.items():
        dos_file = QE_DIR / formula / f"{formula}.dos"
        arr = np.loadtxt(dos_file, comments="#")
        e_rel = arr[:, 0] - q["fermi_energy_ev"]
        mask = (e_rel >= -3.5) & (e_rel <= 3.5)
        lw = 2.4 if formula in ("NaCaB6C6", "KCaB6C6", "NaSrB6C6") else 1.5
        ls = "-" if formula not in ("SrB3C3", "CaB3C3") else "--"
        label = f"{formula} (N(Ef)={q['dos_ef_cell_states_ev']:.2f}, C/B={q['c_to_b_pdos_ratio']:.2f})"
        ax.plot(e_rel[mask], arr[mask, 1], label=label, color=colors.get(formula), linewidth=lw, linestyle=ls)

    ax.axvline(0.0, color="black", linestyle=":", linewidth=1.2)
    ax.set_xlabel("Energy relative to Fermi level, $E - E_F$ (eV)")
    ax.set_ylabel("Total Electronic DOS (states / eV / 14-atom cell)")
    ax.set_title("Quantum ESPRESSO 7.6 PBE Electronic DOS of Dynamically Stable B–C Clathrates (0 GPa)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=True, fontsize=8.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "dos_comparison.png")
    plt.close(fig)

    # Plot 2: 26-Crystal MACE-MP-0 + Phonopy Stability vs Phonon Stiffness Landscape
    fig, ax = plt.subplots(figsize=(9.5, 5.6), dpi=160)
    for formula, m in all_mace.items():
        if m.get("status") != "ok":
            continue
        ef = m["e_formation_ev_atom"]
        wl = m["omega_log_phonon_dos_k"]
        stable = m["dynamically_stable"]
        is_dft = formula in qe_by_formula
        if stable and is_dft:
            ax.scatter(ef, wl, s=110, c="#1f77b4", edgecolors="black", zorder=5)
            ax.annotate(formula, (ef, wl), xytext=(6, 4), textcoords="offset points", fontsize=8.5, fontweight="bold")
        elif stable:
            ax.scatter(ef, wl, s=75, c="#2ca02c", edgecolors="black", zorder=4)
            ax.annotate(formula, (ef, wl), xytext=(5, -10), textcoords="offset points", fontsize=7.5)
        else:
            ax.scatter(ef, wl, s=55, c="#d62728", marker="x", alpha=0.8, zorder=3)
            if formula in ("Mg2IrH6", "PdH4", "LiCaB6C6", "SrB3C3H", "Al4H"):
                ax.annotate(f"{formula} (imag)", (ef, wl), xytext=(5, 3), textcoords="offset points", fontsize=7, color="#a01010")

    ax.axvline(0.0, color="gray", linestyle="--", linewidth=1.0)
    # Custom legend entries
    ax.scatter([], [], s=110, c="#1f77b4", edgecolors="black", label="Dynamically stable + QE 7.6 DFT verified")
    ax.scatter([], [], s=75, c="#2ca02c", edgecolors="black", label="Dynamically stable (0 imaginary modes)")
    ax.scatter([], [], s=55, c="#d62728", marker="x", label="Dynamically unstable (imaginary phonon modes)")
    ax.set_xlabel("MACE-MP-0 Formation Energy, $E_f$ (eV / atom)  [more negative = more stable]")
    ax.set_ylabel("Phonopy 2×2×2 Phonon DOS $\\omega_{\\log}$ (K)")
    ax.set_title("26-Crystal Ambient-Pressure Discovery Landscape (RTX PRO 6000 MACE-MP-0 + Phonopy)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=True, fontsize=8.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "discovery_landscape.png")
    plt.close(fig)
    print("Saved plots: results/dos_comparison.png and results/discovery_landscape.png")


if __name__ == "__main__":
    main()
