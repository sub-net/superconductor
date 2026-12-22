"""Local v4.0 homogeneous 24x24 intermediate-doping FLEX crossover matrix (Astra xhigh P5.2):
Computes exact 2pi-periodic isolated-bilayer Wannier90 FLEX at T = 100 K, J_H/U = 0.15,
nk = 24, nw = 512 across y in {0.0, 0.2, 0.3, 0.4, 0.5} and U in {1.8, 2.2, 2.6} eV (15 runs),
plus nk = 28 verification at the two closest crossings (y = 0.3, U = 2.2 & 2.6 eV).

Writes:
  - results/phase10_v4_out/v40_flex_24_crossover.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sc_discover.flex_bilayer import solve_bilayer_flex
from sc_discover.rpa_bilayer import BilayerTBParams
from scripts.run_v31_w90_flex import check_grid, hoppings, isolated

OUT_PATH = Path("results/phase10_v4_out/v40_flex_24_crossover.json")


def main() -> None:
    t0 = time.time()
    coeff = isolated(hoppings()[0])
    h0_24, meta_24 = check_grid(coeff, 24)
    h0_28, meta_28 = check_grid(coeff, 28)

    runs = []
    for y in (0.0, 0.2, 0.3, 0.4, 0.5):
        ne = 3.0 + y
        p = BilayerTBParams(name=f"W90_y{y:.1f}", n_electrons_per_dimer=ne)
        for u in (1.8, 2.2, 2.6):
            ts = time.time()
            res = solve_bilayer_flex(
                p, u_ev=u, jh_ratio=0.15, temp_k=100.0, nk=24, nw=512,
                max_iter=80, mix=0.35, tol=1e-4, stoner_cap=0.985, h0_override=h0_24,
            )
            dt = round(time.time() - ts, 2)
            row = {
                "y": y, "u_ev": u, "nk": 24, "nw": 512, "temp_k": 100.0,
                "converged": res["converged"], "n_iter": res["n_iter"],
                "n_capped_iters": res["n_capped_iters"],
                "alpha_stoner_final_raw": round(res["alpha_stoner_final_raw"], 6),
                "lambda_A1g": round(res["lambda_a1g_spm"], 6),
                "lambda_B1g": round(res["lambda_b1g_dwave"], 6),
                "delta_B1g_minus_A1g": round(res["lambda_b1g_dwave"] - res["lambda_a1g_spm"], 6),
                "leading": res["leading_symmetry"],
                "a1g_sign": res["a1g_sign"],
                "elapsed_s": dt,
            }
            runs.append(row)
            print(f"  [24x24 y={y:.1f} U={u:.1f}] A1g={row['lambda_A1g']:.5f} B1g={row['lambda_B1g']:.5f} d={row['delta_B1g_minus_A1g']:+.5f} conv={row['converged']} aS={row['alpha_stoner_final_raw']:.4f} ({dt}s)", flush=True)

    # nk=28 checks at the two closest crossings (y=0.3, U=2.2 & 2.6 eV)
    nk28_checks = []
    for y, u in ((0.3, 2.2), (0.3, 2.6)):
        ts = time.time()
        p = BilayerTBParams(name=f"W90_y{y:.1f}_nk28", n_electrons_per_dimer=3.0 + y)
        res = solve_bilayer_flex(
            p, u_ev=u, jh_ratio=0.15, temp_k=100.0, nk=28, nw=512,
            max_iter=80, mix=0.35, tol=1e-4, stoner_cap=0.985, h0_override=h0_28,
        )
        dt = round(time.time() - ts, 2)
        row = {
            "y": y, "u_ev": u, "nk": 28, "nw": 512, "temp_k": 100.0,
            "converged": res["converged"], "n_iter": res["n_iter"],
            "alpha_stoner_final_raw": round(res["alpha_stoner_final_raw"], 6),
            "lambda_A1g": round(res["lambda_a1g_spm"], 6),
            "lambda_B1g": round(res["lambda_b1g_dwave"], 6),
            "delta_B1g_minus_A1g": round(res["lambda_b1g_dwave"] - res["lambda_a1g_spm"], 6),
            "leading": res["leading_symmetry"],
            "elapsed_s": dt,
        }
        nk28_checks.append(row)
        print(f"  [28x28 y={y:.1f} U={u:.1f}] A1g={row['lambda_A1g']:.5f} B1g={row['lambda_B1g']:.5f} d={row['delta_B1g_minus_A1g']:+.5f} conv={row['converged']} ({dt}s)", flush=True)

    out = {
        "method": "v4.0 homogeneous 24x24 (nw=512, T=100 K, J_H/U=0.15) isolated-bilayer Wannier90 FLEX crossover matrix + nk=28 boundary checks",
        "meta_24": meta_24,
        "meta_28": meta_28,
        "runs_nk24": runs,
        "checks_nk28": nk28_checks,
        "total_elapsed_s": round(time.time() - t0, 1),
    }
    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n")
    print(f"[OK] Wrote {OUT_PATH} in {out['total_elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
