"""Referee-proofing local CPU suite (0.00 CU):
1. Self-consistent 4-orbital FLEX convergence & parameter sensitivity:
   - Momentum grid: nk = 12, 16, 20, 24 (T=100 K, nw=128, U=2.6 eV, J_H/U=0.15)
   - Matsubara cutoff: nw = 64, 128, 256 (omega_max = 1.72, 3.45, 6.90 eV; nk=12, T=100 K)
   - Interaction U = 2.2, 2.6, 3.0 eV (J_H/U=0.15)
   - Hund ratio J_H/U = 0.10, 0.15, 0.20 (U=2.6 eV)
   for La3Ni2O7 (20 GPa), LaBa2Ni2O5F2 (0 GPa), and La1.7Ba1.3Ni2O5F2 (0 GPa).
2. Exact LP competing-phase decomposition audit (balanced stoichiometric equations & signed dE_dec).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from sc_discover.flex_bilayer import solve_bilayer_flex
from sc_discover.rpa_bilayer import BilayerTBParams, LA3NI2O7_20GPA_TB
from scripts.run_phase10_flex_sweep import fit_4obs_tb

OUT_PATH = Path("results/phase10_stage4_flex_out/referee_flex_convergence.json")


def _audit_lp_decompositions() -> dict:
    """Recompute exact LP decomposition energies & balanced reactions across the 28-phase set."""
    p8_refs = json.loads(Path("results/phase8_stage3_hull_out/phase8_stage3_all_55ry_refs.json").read_text())["refs"]
    p10_refs = json.loads(Path("results/phase10_stage2_anion_tilt_out/phase10_stage2b_refs_results.json").read_text())["refs"]
    p10_st2a = json.loads(Path("results/phase10_stage2_anion_tilt_out/phase10_stage2a_anion_tilt_results.json").read_text())
    p10_st3 = json.loads(Path("results/phase10_stage3_frontier_out/phase10_stage3_frontier_summary.json").read_text())

    # Merge reference pool (preferring Phase-10 55 Ry relaxed entries where updated)
    pool: dict[str, tuple[dict[str, int], float]] = {}
    for r in p8_refs:
        pool[r["name"]] = (r["counts"], float(r["e_per_atom_ev"]))
    for k, r in p10_refs.items():
        if k == "LaBa2Ni2O6_precursor":
            continue
        name = "LaOF" if k == "LaOF_P4nmm" else k
        # Keep lowest energy if duplicate composition
        if name not in pool or float(r["e_ev_per_atom"]) < pool[name][1]:
            pool[name] = (r["counts"], float(r["e_ev_per_atom"]))

    def solve_lp(target_counts: dict[str, int], target_e_at: float, ref_pool: dict) -> dict:
        els = sorted(set(target_counts.keys()) | {e for c, _ in ref_pool.values() for e in c.keys()})
        names = sorted(ref_pool.keys())
        n_refs = len(names)
        a_eq = np.zeros((len(els), n_refs), dtype=float)
        c_vec = np.zeros(n_refs, dtype=float)
        for j, nm in enumerate(names):
            cnt, e_at = ref_pool[nm]
            nat = sum(cnt.values())
            for i, el in enumerate(els):
                a_eq[i, j] = cnt.get(el, 0) / nat
            c_vec[j] = e_at
        nat_t = sum(target_counts.values())
        b_eq = np.array([target_counts.get(el, 0) / nat_t for el in els], dtype=float)
        res = linprog(c_vec, A_eq=a_eq, b_eq=b_eq, bounds=(0.0, None), method="highs")
        assert res.success, f"LP failed: {res.message}"
        de_dec_mev_at = round((target_e_at - float(res.fun)) * 1000.0, 2)
        e_hull_mev_at = round(max(0.0, de_dec_mev_at), 2)
        # Convert atomic fractions to formula units per 1 f.u. of target
        decomp_fu = {}
        for j, frac in enumerate(res.x):
            if frac > 1e-6:
                nm = names[j]
                nat_r = sum(ref_pool[nm][0].values())
                n_fu = frac * nat_t / nat_r
                decomp_fu[nm] = round(float(n_fu), 4)
        return {
            "n_refs": n_refs,
            "de_dec_mev_at": de_dec_mev_at,
            "e_hull_mev_at": e_hull_mev_at,
            "decomp_per_fu": decomp_fu,
        }

    out = {}
    # 1. Precursor LaBa2Ni2O6
    prec = p10_refs["LaBa2Ni2O6_precursor"]
    out["LaBa2Ni2O6_precursor"] = solve_lp(prec["counts"], float(prec["e_ev_per_atom"]), pool)

    # 2. LaBa2Ni2O5F2 against 28 binary/ternary pool
    e_f2 = float(p10_st2a["anion_site_preference"]["runs"]["LaBa2Ni2O5F2_outer_F2"]["e_ev_per_atom"])
    out["LaBa2Ni2O5F2_28pool"] = solve_lp({"La": 1, "Ba": 2, "Ni": 2, "O": 5, "F": 2}, e_f2, pool)

    # 3. LaBa2Ni2O5F2 against 29 pool (+ LaBa2Ni2O6)
    pool29 = dict(pool)
    pool29["LaBa2Ni2O6"] = (prec["counts"], float(prec["e_ev_per_atom"]))
    out["LaBa2Ni2O5F2_29pool"] = solve_lp({"La": 1, "Ba": 2, "Ni": 2, "O": 5, "F": 2}, e_f2, pool29)

    # 4. Family members from Stage 3
    fam_counts = {
        "LaBaSrNi2O5F2": {"La": 1, "Ba": 1, "Sr": 1, "Ni": 2, "O": 5, "F": 2},
        "LaSr2Ni2O5F2": {"La": 1, "Sr": 2, "Ni": 2, "O": 5, "F": 2},
        "YBa2Ni2O5F2": {"Y": 1, "Ba": 2, "Ni": 2, "O": 5, "F": 2},
        "La2Ba2Ni3O8F2": {"La": 2, "Ba": 2, "Ni": 3, "O": 8, "F": 2},
    }
    for nm, cnt in fam_counts.items():
        if nm in p10_st3.get("candidates", {}):
            e_at = float(p10_st3["candidates"][nm]["e_afm_ev_at"])
            out[nm] = solve_lp(cnt, e_at, pool)

    out["ref_names_28"] = sorted(pool.keys())
    return out


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    print("=== 1. EXACT LP COMPETING-PHASE DECOMPOSITION AUDIT ===", flush=True)
    lp_audit = _audit_lp_decompositions()
    for k, v in lp_audit.items():
        if k == "ref_names_28":
            print(f"  Pool ({len(v)} refs): {', '.join(v)}", flush=True)
        else:
            print(f"  {k:24s}: dE_dec={v['de_dec_mev_at']:+6.2f}, E_hull={v['e_hull_mev_at']:5.2f} meV/at -> {v['decomp_per_fu']}", flush=True)

    # Build 3 key TB models
    tb_f2, _ = fit_4obs_tb("LaBa2Ni2O5F2_0GPa", -0.885, 1.1713, 3.5496, 0.112, ne=3.0)
    tb_17 = BilayerTBParams(
        name="La1.7Ba1.3Ni2O5F2", eps_x=tb_f2.eps_x, eps_z=tb_f2.eps_z,
        t1_x=tb_f2.t1_x, t2_x=tb_f2.t2_x, t1_z=tb_f2.t1_z, t2_z=tb_f2.t2_z,
        t_xz=tb_f2.t_xz, t_perp_z=tb_f2.t_perp_z, t_perp_x=tb_f2.t_perp_x,
        t_perp_xz=tb_f2.t_perp_xz, n_electrons_per_dimer=3.70,
    )
    models = [
        ("La3Ni2O7_20GPa", LA3NI2O7_20GPA_TB),
        ("LaBa2Ni2O5F2_0GPa", tb_f2),
        ("La1.7Ba1.3Ni2O5F2", tb_17),
    ]

    results: dict = {"lp_audit": lp_audit, "nk_sweep": {}, "nw_sweep": {}, "u_sweep": {}, "jh_sweep": {}}

    def _run_pt(tb: BilayerTBParams, nk: int, nw: int, u_ev: float, jh: float, tk: float = 100.0) -> dict:
        t0 = time.time()
        r = solve_bilayer_flex(tb, u_ev=u_ev, jh_ratio=jh, temp_k=tk, nk=nk, nw=nw, max_iter=70, mix=0.30, tol=2e-4)
        rec = {
            "nk": nk, "nw": nw, "omega_max_ev": round((nw - 1) * np.pi * tk * 8.617333262e-5, 3),
            "u_ev": u_ev, "jh_ratio": jh, "temp_k": tk,
            "converged": r["converged"], "n_iter": r["n_iter"],
            "alpha_stoner": round(r["alpha_stoner_max"], 4),
            "stoner_capped": bool(r["alpha_stoner_max"] >= 0.9849),
            "z_dx2": round(r["z_dx2"], 3), "z_dz2": round(r["z_dz2"], 3),
            "lambda_flex": round(r["lambda_flex"], 4),
            "lambda_a1g": round(r.get("lambda_a1g_spm", 0.0), 4),
            "lambda_b1g": round(r.get("lambda_b1g_dwave", 0.0), 4),
            "leading_symmetry": r["leading_symmetry"],
            "elapsed_s": round(time.time() - t0, 1),
        }
        print(
            f"  {tb.name:20s} nk={nk:2d} nw={nw:3d} U={u_ev:.1f} JH/U={jh:.2f} | "
            f"conv={str(rec['converged']):5s}({rec['n_iter']:2d}) aS={rec['alpha_stoner']:.3f} "
            f"lam={rec['lambda_flex']:.3f} [s±={rec['lambda_a1g']:.3f}, d={rec['lambda_b1g']:.3f}] "
            f"sym={rec['leading_symmetry']} [{rec['elapsed_s']}s]",
            flush=True,
        )
        return rec

    print("\n=== 2. MOMENTUM GRID CONVERGENCE (nk = 12, 16, 20, 24; nw=128, U=2.6, JH/U=0.15, T=100 K) ===", flush=True)
    for nm, tb in models:
        results["nk_sweep"][nm] = [_run_pt(tb, nk, 128, 2.6, 0.15) for nk in (12, 16, 20, 24)]
        OUT_PATH.write_text(json.dumps(results, indent=2))

    print("\n=== 3. MATSUBARA CUTOFF CONVERGENCE (nw = 64, 128, 256; nk=12, U=2.6, JH/U=0.15, T=100 K) ===", flush=True)
    for nm, tb in models:
        results["nw_sweep"][nm] = [_run_pt(tb, 12, nw, 2.6, 0.15) for nw in (64, 128, 256)]
        OUT_PATH.write_text(json.dumps(results, indent=2))

    print("\n=== 4. INTERACTION U SENSITIVITY (U = 1.4..3.0 eV; nk=12, nw=128, JH/U=0.15, T=100 K) ===", flush=True)
    for nm, tb in models:
        u_grid = (1.4, 1.8, 2.0, 2.2, 2.6, 3.0) if nm == "La1.7Ba1.3Ni2O5F2" else (2.2, 2.6, 3.0)
        results["u_sweep"][nm] = [_run_pt(tb, 12, 128, u, 0.15) for u in u_grid]
        OUT_PATH.write_text(json.dumps(results, indent=2))

    print("\n=== 5. HUND COUPLING J_H/U SENSITIVITY (J_H/U = 0.10, 0.15, 0.20; nk=12, nw=128, U=2.6, T=100 K) ===", flush=True)
    for nm, tb in models:
        results["jh_sweep"][nm] = [_run_pt(tb, 12, 128, 2.6, jh) for jh in (0.10, 0.15, 0.20)]
        OUT_PATH.write_text(json.dumps(results, indent=2))

    results["total_elapsed_s"] = round(time.time() - t_start, 1)
    OUT_PATH.write_text(json.dumps(results, indent=2))
    print(f"\nDONE! Saved {OUT_PATH} in {results['total_elapsed_s']}s.", flush=True)


if __name__ == "__main__":
    main()
