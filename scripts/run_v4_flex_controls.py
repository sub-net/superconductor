"""Local CPU v4.0 FLEX negative-control & completeness audit (0.00 CU):
Fixes CRITICAL-2, MINOR-1, and MINOR-10 from the independent referee audit:
  - Adds La3Ni2O7_0GPa (fictitious untilted I4/mmm 0 GPa negative control!) and
    LaSr2Ni2O5Cl2_0GPa across nk = 12, 16, 20, 24 (nw=128, U=2.6 eV, J_H/U=0.15, T=100 K)
    into results/phase10_stage4_flex_out/referee_flex_convergence.json.
  - Removes the stale legacy mixed-projector `lp_audit` side-block from
    referee_flex_convergence.json (authoritative pure ortho-atomic LP hull lives in
    results/phase10_referee_out/hull_lp_audit.json).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sc_discover.flex_bilayer import solve_bilayer_flex
from scripts.run_phase10_flex_sweep import fit_4obs_tb

REF_PATH = Path("results/phase10_stage4_flex_out/referee_flex_convergence.json")


def run_pt(tb, nk: int, nw: int = 128, u_ev: float = 2.6, jh: float = 0.15, tk: float = 100.0) -> dict:
    t0 = time.time()
    r = solve_bilayer_flex(tb, u_ev=u_ev, jh_ratio=jh, temp_k=tk, nk=nk, nw=nw, max_iter=70, mix=0.30, tol=2e-4)
    rec = {
        "nk": nk,
        "nw": nw,
        "omega_max_ev": round((nw - 1) * np.pi * tk * 8.617333262e-5, 3),
        "u_ev": u_ev,
        "jh_ratio": jh,
        "temp_k": tk,
        "converged": r["converged"],
        "n_iter": r["n_iter"],
        "alpha_stoner": round(r["alpha_stoner_max"], 4),
        "stoner_capped": bool(r["alpha_stoner_max"] >= 0.9849),
        "z_dx2": round(r["z_dx2"], 3),
        "z_dz2": round(r["z_dz2"], 3),
        "lambda_flex": round(r["lambda_flex"], 4),
        "lambda_a1g": round(r.get("lambda_a1g_spm", 0.0), 4),
        "lambda_b1g": round(r.get("lambda_b1g_dwave", 0.0), 4),
        "leading_symmetry": r["leading_symmetry"],
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(
        f"  {tb.name:20s} nk={nk:2d} | conv={str(rec['converged']):5s}({rec['n_iter']:2d}) "
        f"aS={rec['alpha_stoner']:.3f} lam={rec['lambda_flex']:.4f} "
        f"[s±={rec['lambda_a1g']:.4f}, d={rec['lambda_b1g']:.4f}] sym={rec['leading_symmetry']} [{rec['elapsed_s']}s]",
        flush=True,
    )
    return rec


def main() -> None:
    data = json.loads(REF_PATH.read_text())
    # Remove stale legacy mixed-projector lp_audit side-block (see hull_lp_audit.json for authoritative pure ortho hull)
    data.pop("lp_audit", None)
    data["hull_provenance_note"] = "Authoritative pure ortho-atomic LP convex hull lives in results/phase10_referee_out/hull_lp_audit.json."

    tb_lno0, _ = fit_4obs_tb("La3Ni2O7_0GPa", -0.025, 1.1831, 3.6443, 0.440, ne=3.0)
    tb_cl, _ = fit_4obs_tb("LaSr2Ni2O5Cl2_0GPa", -0.432, 1.2907, 3.4393, 0.194, ne=3.0)

    print("=== v4.0 FLEX Controls (nk = 12, 16, 20, 24; nw=128, U=2.6, JH/U=0.15, T=100 K) ===", flush=True)
    for nm, tb in [("La3Ni2O7_0GPa", tb_lno0), ("LaSr2Ni2O5Cl2_0GPa", tb_cl)]:
        data["nk_sweep"][nm] = [run_pt(tb, nk) for nk in (12, 16, 20, 24)]
        REF_PATH.write_text(json.dumps(data, indent=2) + "\n")

    print(f"Updated {REF_PATH} cleanly.", flush=True)


if __name__ == "__main__":
    main()
