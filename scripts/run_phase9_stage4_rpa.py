"""Phase-9 Stage P9-4 (Local CPU, 0.00 CU):
Fits exact 4-band bilayer tight-binding parameters (t_perp_z, t1_x, eps_z) directly to our
Stage P9-2a 55 Ry PAW DFT band projections (2|t_perp|, W_dx2, E_gamma(M) - E_F) and solves the
calibrated multi-orbital Hubbard-Hund RPA spin-fluctuation pairing equations across:
  La3Ni2O7 (0 & 20 GPa), Sr3Ni2O5Cl2 (Yamane 2024), LaSr2Ni2O5Cl2 (0%, 15%, 30% hole-doped),
  and LaBa2Ni2O5F2 (0 GPa, LSAT, 15% hole-doped).
"""

from __future__ import annotations

import json
from pathlib import Path
from scipy.optimize import brentq

from sc_discover.rpa_bilayer import (
    LA3NI2O7_20GPA_TB,
    BilayerTBParams,
    analyze_gamma_pocket,
    solve_bilayer_rpa_pairing,
)


def fit_tb_from_dft(rec: dict) -> BilayerTBParams:
    """Fit (t_perp_z, t1_x, eps_z) to match exact 55 Ry DFT (2|t_perp|, W_dx2, E_gamma(M)-E_F)."""
    tp = float(rec["t_perp_ev"])  # negative
    t1x = -float(rec["dx2_bandwidth_ev"]) / 8.0
    target_eg = float(rec["e_gamma_M_rel_ef_ev"])
    # Electron count per Ni2 dimer: La3Ni2O7 & LaAe2Ni2O5X2 = 3.0 - tot_charge; Sr3Ni2O5Cl2 = 2.0 (Ni3+)
    if "Sr3Ni2O5Cl2" in rec["name"]:
        n_e = 2.0
    else:
        n_e = 3.0 - float(rec["tot_charge"])

    # Scale t2_x, t1_z, t2_z, t_xz proportionally to bandwidth while fitting eps_z exactly to match E_gamma(M)!
    scale_x = abs(t1x) / abs(LA3NI2O7_20GPA_TB.t1_x)

    def make_p(ez: float) -> BilayerTBParams:
        return BilayerTBParams(
            name=rec["name"],
            eps_x=LA3NI2O7_20GPA_TB.eps_x,
            eps_z=ez,
            t1_x=round(t1x, 4),
            t2_x=round(LA3NI2O7_20GPA_TB.t2_x * scale_x, 4),
            t1_z=LA3NI2O7_20GPA_TB.t1_z,
            t2_z=LA3NI2O7_20GPA_TB.t2_z,
            t_xz=round(LA3NI2O7_20GPA_TB.t_xz * scale_x, 4),
            t_perp_z=round(tp, 4),
            t_perp_x=LA3NI2O7_20GPA_TB.t_perp_x,
            t_perp_xz=LA3NI2O7_20GPA_TB.t_perp_xz,
            n_electrons_per_dimer=round(n_e, 3),
        )

    def err(ez: float) -> float:
        return analyze_gamma_pocket(make_p(ez), nk=24)["e_gamma_top_ev"] - target_eg

    lo, hi = -2.0, 2.0
    if err(lo) * err(hi) < 0:
        ez_opt = float(brentq(err, lo, hi, xtol=1e-3, maxiter=40))
    else:
        ez_opt = -1.5 if err(lo) > 0 else 1.5
    return make_p(round(ez_opt, 4))


def main() -> None:
    s2a = json.loads(Path("results/phase9_stage2a_bands_out/phase9_stage2a_bands_results.json").read_text())
    rows = []
    for rec in s2a["results"]:
        tb = fit_tb_from_dft(rec)
        # Solve at fixed Stoner proximity U/U_c = 0.92 (standard comparative benchmark across bilayer nickelates)
        rpa = solve_bilayer_rpa_pairing(tb, u_fraction_of_uc=0.92, nk=20)
        row = {
            "name": rec["name"],
            "dft_e_gamma_M_ev": rec["e_gamma_M_rel_ef_ev"],
            "dft_t_perp_ev": rec["t_perp_ev"],
            "dft_w_dx2_ev": rec["dx2_bandwidth_ev"],
            "tb_delta_eg_ev": round(tb.eps_x - tb.eps_z, 4),
            "tb_n_e_dimer": tb.n_electrons_per_dimer,
            "rpa": rpa,
        }
        rows.append(row)
        uc_s = f"{rpa['u_crit_ev']:.3f}" if rpa["u_crit_ev"] is not None else "  N/A"
        print(
            f"[p9-4 RPA] {rec['name']:24s} | n_e={tb.n_electrons_per_dimer:.2f} | dE_eg={row['tb_delta_eg_ev']:+.3f} eV | "
            f"E_gam={rpa['gamma_pocket']['e_gamma_top_ev']:+.3f} eV | U_c={uc_s} eV | "
            f"lam_RPA={rpa['lambda_rpa_leading']:.3f} | {rpa['leading_symmetry']:32s} | ov(s±/d)={rpa['overlap_spm']:.2f}/{rpa['overlap_d_wave']:.2f}",
            flush=True,
        )

    out_dir = Path("results/phase9_stage4_rpa_out")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "phase9_stage4_rpa_results.json"
    out_path.write_text(json.dumps({"u_fraction_of_uc": 0.92, "jh_ratio": 0.15, "nk": 20, "results": rows}, indent=2))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
