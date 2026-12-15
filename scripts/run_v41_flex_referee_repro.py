"""Unified, deterministic v4.1 pure-D4h (sigma_x, sigma_y, sigma_d, sigma_h; k=4 ARPACK)
re-generation of BOTH:
  - results/phase10_stage4_flex_out/phase10_stage4_flex_converged.json
  - results/phase10_stage4_flex_out/referee_flex_convergence.json
from a single reproducible solver so Table 4, Fig. 3A/B, and both JSONs match identically
with zero A2g/B2g irrep mixing and explicit eigenvector overlaps (overlap_spm_a1g, overlap_d_wave_b1g).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sc_discover.rpa_bilayer import BilayerTBParams, LA3NI2O7_20GPA_TB
from sc_discover.flex_bilayer import solve_bilayer_flex
from scripts.run_phase10_flex_sweep import fit_4obs_tb

OUT_DIR = Path("results/phase10_stage4_flex_out")
CONV_PATH = OUT_DIR / "phase10_stage4_flex_converged.json"
REF_PATH = OUT_DIR / "referee_flex_convergence.json"


def run_pt(tb: BilayerTBParams, nk: int, nw: int = 128, u_ev: float = 2.6, jh: float = 0.15, tk: float = 100.0) -> dict:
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
        "overlap_spm_a1g": r.get("overlap_spm_a1g", 0.0),
        "overlap_d_wave_b1g": r.get("overlap_d_wave_b1g", 0.0),
        "leading_symmetry": r["leading_symmetry"],
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(
        f"  {tb.name:20s} nk={nk:2d} nw={nw:3d} U={u_ev:.1f} JH={jh:.2f} | "
        f"conv={str(rec['converged']):5s}({rec['n_iter']:2d}) aS={rec['alpha_stoner']:.3f} "
        f"s±={rec['lambda_a1g']:.4f}(ov={rec['overlap_spm_a1g']:.2f}) "
        f"d={rec['lambda_b1g']:.4f}(ov={rec['overlap_d_wave_b1g']:.2f}) [{rec['elapsed_s']}s]",
        flush=True,
    )
    return rec


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tb_models: dict[str, BilayerTBParams] = {"La3Ni2O7_20GPa": LA3NI2O7_20GPA_TB}
    tb_meta: dict[str, dict] = {}
    for nm, eg, tp, wx, zf in [
        ("La3Ni2O7_0GPa",      -0.025, 1.1831, 3.6443, 0.440),
        ("LaBa2Ni2O5F2_0GPa",  -0.885, 1.1713, 3.5496, 0.112),
        ("LaBa2Ni2O5F2_LSAT",  -0.989, 1.1355, 3.6954, 0.112),
        ("LaSr2Ni2O5Cl2_0GPa", -0.432, 1.2907, 3.4393, 0.194),
    ]:
        tb, meta = fit_4obs_tb(nm, eg, tp, wx, zf, ne=3.0)
        tb_models[nm] = tb
        tb_meta[nm] = meta

    b_f2 = tb_models["LaBa2Ni2O5F2_0GPa"]

    def _doped_f2(name: str, ne: float) -> BilayerTBParams:
        return BilayerTBParams(
            name=name, eps_x=b_f2.eps_x, eps_z=b_f2.eps_z, t1_x=b_f2.t1_x, t2_x=b_f2.t2_x,
            t1_z=b_f2.t1_z, t2_z=b_f2.t2_z, t_xz=b_f2.t_xz, t_perp_z=b_f2.t_perp_z,
            t_perp_x=b_f2.t_perp_x, t_perp_xz=b_f2.t_perp_xz, n_electrons_per_dimer=ne,
        )

    tb_models["La1.5Ba1.5Ni2O5F2"] = _doped_f2("La1.5Ba1.5Ni2O5F2", 3.50)
    tb_models["La1.7Ba1.3Ni2O5F2"] = _doped_f2("La1.7Ba1.3Ni2O5F2", 3.70)
    tb_models["Sr3Ni2O5Cl2_Yamane2024"] = BilayerTBParams(
        name="Sr3Ni2O5Cl2_Yamane2024", eps_x=0.776, eps_z=-1.50, t_perp_z=-0.743, n_electrons_per_dimer=2.0
    )

    # 1. Regenerate phase10_stage4_flex_converged.json (200 K nw=64 & 100 K nw=128 at nk=12, U=2.6, JH/U=0.15)
    print("=== 1. Unified pure-D4h FLEX leaderboard (nk=12, omega_max=3.45 eV) ===", flush=True)
    sweeps = {}
    for nm in [
        "La3Ni2O7_20GPa", "La3Ni2O7_0GPa", "LaBa2Ni2O5F2_0GPa", "LaBa2Ni2O5F2_LSAT",
        "La1.5Ba1.5Ni2O5F2", "La1.7Ba1.3Ni2O5F2", "LaSr2Ni2O5Cl2_0GPa", "Sr3Ni2O5Cl2_Yamane2024",
    ]:
        tb = tb_models[nm]
        pts = []
        for tk, nw in [(200.0, 64), (100.0, 128)]:
            r = solve_bilayer_flex(tb, u_ev=2.6, jh_ratio=0.15, temp_k=tk, nk=12, nw=nw, max_iter=70, mix=0.30, tol=2e-4)
            r["nw"] = nw
            pts.append(r)
            print(f"  {nm:23s} T={tk:4.0f}K: conv={r['converged']} aS={r['alpha_stoner_max']:.3f} s±={r.get('lambda_a1g_spm',0):.4f} d={r.get('lambda_b1g_dwave',0):.4f} sym={r['leading_symmetry']}", flush=True)
            if r["is_insulator"]:
                break
        sweeps[nm] = pts

    lam_ref_100 = sweeps["La3Ni2O7_20GPa"][-1]["lambda_flex"]
    board = []
    for nm, pts in sweeps.items():
        if pts[0]["is_insulator"]:
            board.append({
                "name": nm, "lambda_200k": 0.0, "lambda_100k": 0.0, "grows_on_cooling": False,
                "lambda_a1g_100k": 0.0, "lambda_b1g_100k": 0.0, "ratio_to_la3ni2o7_20gpa": 0.0,
                "z_dx2_100k": 1.0, "z_dz2_100k": 1.0, "converged_100k": True, "leading_symmetry_100k": "gapped_insulator",
            })
        else:
            p200, p100 = pts[0], pts[1]
            board.append({
                "name": nm,
                "lambda_200k": round(p200["lambda_flex"], 4),
                "lambda_100k": round(p100["lambda_flex"], 4),
                "grows_on_cooling": bool(p100["lambda_flex"] > p200["lambda_flex"]),
                "lambda_a1g_100k": round(p100["lambda_a1g_spm"], 4),
                "lambda_b1g_100k": round(p100["lambda_b1g_dwave"], 4),
                "overlap_spm_a1g_100k": p100.get("overlap_spm_a1g", 0.0),
                "overlap_d_wave_b1g_100k": p100.get("overlap_d_wave_b1g", 0.0),
                "ratio_to_la3ni2o7_20gpa": round(p100["lambda_flex"] / max(lam_ref_100, 1e-6), 3),
                "z_dx2_100k": round(p100["z_dx2"], 3),
                "z_dz2_100k": round(p100["z_dz2"], 3),
                "converged_100k": bool(p100["converged"]),
                "leading_symmetry_100k": p100["leading_symmetry"],
            })
    board.sort(key=lambda r: r["lambda_100k"], reverse=True)
    CONV_PATH.write_text(json.dumps({
        "method": "Self-consistent 4-orbital Matsubara FLEX (pure D4h sigma_x/sigma_y/sigma_d/sigma_h projectors, k=4 ARPACK, constant omega_max=3.45 eV)",
        "u_ev": 2.6, "jh_ratio": 0.15, "nk": 12, "grid_pts": [[200.0, 64], [100.0, 128]],
        "tb_fits": tb_meta, "sweeps": sweeps, "leaderboard_100k": board,
    }, indent=2) + "\n")
    print(f"Wrote {CONV_PATH}", flush=True)

    # 2. Regenerate referee_flex_convergence.json cleanly from the EXACT same pure-D4h solver!
    ref = {
        "method": "Pure-D4h (sigma_x, sigma_y, sigma_d, sigma_h; k=4 ARPACK, tol=1e-4) 4-orbital FLEX convergence & negative-control audit at T=100 K",
        "hull_provenance_note": "Authoritative pure ortho-atomic LP convex hull lives in results/phase10_referee_out/hull_lp_audit.json.",
        "nk_sweep": {}, "nw_sweep": {}, "u_sweep": {}, "jh_sweep": {},
    }

    print("=== 2. nk_sweep (12, 16, 20, 24) ===", flush=True)
    for nm in ["La3Ni2O7_20GPa", "La3Ni2O7_0GPa", "LaSr2Ni2O5Cl2_0GPa", "LaBa2Ni2O5F2_0GPa", "La1.7Ba1.3Ni2O5F2"]:
        ref["nk_sweep"][nm] = [run_pt(tb_models[nm], nk) for nk in (12, 16, 20, 24)]
        REF_PATH.write_text(json.dumps(ref, indent=2) + "\n")

    print("=== 3. nw_sweep (64, 128, 256) ===", flush=True)
    for nm in ["La3Ni2O7_20GPa", "LaBa2Ni2O5F2_0GPa", "La1.7Ba1.3Ni2O5F2"]:
        ref["nw_sweep"][nm] = [run_pt(tb_models[nm], nk=12, nw=nw) for nw in (64, 128, 256)]
        REF_PATH.write_text(json.dumps(ref, indent=2) + "\n")

    print("=== 4. u_sweep ===", flush=True)
    for nm, us in [
        ("La3Ni2O7_20GPa", [2.2, 2.6, 3.0]),
        ("LaBa2Ni2O5F2_0GPa", [2.2, 2.6, 3.0]),
        ("La1.7Ba1.3Ni2O5F2", [1.4, 1.8, 2.0, 2.2, 2.6, 3.0]),
    ]:
        ref["u_sweep"][nm] = [run_pt(tb_models[nm], nk=12, nw=128, u_ev=u) for u in us]
        REF_PATH.write_text(json.dumps(ref, indent=2) + "\n")

    print("=== 5. jh_sweep ===", flush=True)
    for nm in ["La3Ni2O7_20GPa", "LaBa2Ni2O5F2_0GPa", "La1.7Ba1.3Ni2O5F2"]:
        ref["jh_sweep"][nm] = [run_pt(tb_models[nm], nk=12, nw=128, u_ev=2.6, jh=jh) for jh in (0.10, 0.15, 0.20)]
        REF_PATH.write_text(json.dumps(ref, indent=2) + "\n")

    print(f"DONE: {CONV_PATH} and {REF_PATH} regenerated deterministically!", flush=True)


if __name__ == "__main__":
    main()
