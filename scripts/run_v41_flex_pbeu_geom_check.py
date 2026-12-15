"""Local CPU v4.1 check (0.00 CU): Pure-D4h FLEX sensitivity to PBE+U-relaxed I4/mmm band parameters
from results/phase10_v4_out/v41_ccce_and_pbeu_bands.json (E_z2(M)=-0.784 eV, |t_perp|=0.612 eV,
W_dx2=3.541 eV, N_z2/N_eg=0.2285).
Writes: results/phase10_v4_out/v41_flex_pbeu_geom_check.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sc_discover.rpa_bilayer import BilayerTBParams
from sc_discover.flex_bilayer import solve_bilayer_flex
from scripts.run_phase10_flex_sweep import fit_4obs_tb

OUT_PATH = Path("results/phase10_v4_out/v41_flex_pbeu_geom_check.json")


def main() -> None:
    b = json.loads(Path("results/phase10_v4_out/v41_ccce_and_pbeu_bands.json").read_text())["pbeu_geom_nm_bands_pdos"]
    tb0, meta0 = fit_4obs_tb(
        "LaBa2Ni2O5F2_pbeu_geom",
        b["E_z2_b_M_ev"],
        2.0 * b["t_perp_z_M_ev"],
        b["W_dx2_M_minus_Gamma_ev"],
        b["N_dz2_over_N_eg"],
        ne=3.0,
    )
    tb7 = BilayerTBParams(
        name="La1.7Ba1.3Ni2O5F2_pbeu_geom",
        eps_x=tb0.eps_x, eps_z=tb0.eps_z, t1_x=tb0.t1_x, t2_x=tb0.t2_x,
        t1_z=tb0.t1_z, t2_z=tb0.t2_z, t_xz=tb0.t_xz, t_perp_z=tb0.t_perp_z,
        t_perp_x=tb0.t_perp_x, t_perp_xz=tb0.t_perp_xz, n_electrons_per_dimer=3.70,
    )
    runs = {}
    for key, tb, u_ev in [
        ("y0_U2p6", tb0, 2.6),
        ("y0p7_U1p8", tb7, 1.8),
        ("y0p7_U2p6", tb7, 2.6),
    ]:
        r = solve_bilayer_flex(tb, u_ev=u_ev, jh_ratio=0.15, temp_k=100.0, nk=12, nw=128, max_iter=70, mix=0.30, tol=2e-4)
        runs[key] = {
            "converged": r["converged"],
            "n_iter": r["n_iter"],
            "alpha_stoner": round(r["alpha_stoner_max"], 4),
            "stoner_capped": bool(r["alpha_stoner_max"] >= 0.9849),
            "lambda_a1g": round(r["lambda_a1g_spm"], 4),
            "lambda_b1g": round(r["lambda_b1g_dwave"], 4),
            "overlap_spm_a1g": r["overlap_spm_a1g"],
            "overlap_d_wave_b1g": r["overlap_d_wave_b1g"],
            "leading_symmetry": r["leading_symmetry"],
        }
    payload = {
        "method": "Pure-D4h (k=4 ARPACK) FLEX sensitivity on PBE+U-relaxed I4/mmm band parameters (nk=12, nw=128, T=100 K, J_H/U=0.15)",
        "tb_fit_meta": meta0,
        "runs": runs,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
