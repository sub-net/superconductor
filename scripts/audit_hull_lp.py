"""Reproducible LP competing-phase convex hull audit (0.00 CU).

Computes exact stoichiometrically balanced decompositions from the committed 55 Ry PAW JSONs:
  1. Primary 27-phase binary/ternary/molecular competing set (recalculated at 55 Ry PAW).
  2. 28-phase set adding the on-hull bilayer oxide precursor LaBa2Ni2O6.
  3. Sensitivity checks adding unrelaxed FM La2BaNiO5 (55 Ry ortho-atomic, referee_la2banio5_results.json)
     with 0 and -25 meV/atom parametric AFM/relaxation margins, plus La3Ni2O7 (Phase-8 atomic reference).

Writes: results/phase10_referee_out/hull_lp_audit.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

OUT_PATH = Path("results/phase10_referee_out/hull_lp_audit.json")


def solve_lp(target_counts: dict[str, int], target_e_at: float, ref_pool: dict[str, tuple[dict[str, int], float]]) -> dict:
    els = sorted(set(target_counts.keys()) | {e for c, _ in ref_pool.values() for e in c.keys()})
    names = sorted(ref_pool.keys())
    a_eq = np.zeros((len(els), len(names)), dtype=float)
    c_vec = np.zeros(len(names), dtype=float)
    for j, nm in enumerate(names):
        cnt, e_at = ref_pool[nm]
        nat = sum(cnt.values())
        for i, el in enumerate(els):
            a_eq[i, j] = cnt.get(el, 0) / nat
        c_vec[j] = e_at
    nat_t = sum(target_counts.values())
    b_eq = np.array([target_counts.get(el, 0) / nat_t for el in els], dtype=float)
    res = linprog(c_vec, A_eq=a_eq, b_eq=b_eq, bounds=(0.0, None), method="highs")
    if not res.success:
        raise RuntimeError(f"LP failed: {res.message}")
    de_dec = round((target_e_at - float(res.fun)) * 1000.0, 2)
    e_hull = round(max(0.0, de_dec), 2)
    decomp_fu = {}
    for j, frac in enumerate(res.x):
        if frac > 1e-6:
            nm = names[j]
            nat_r = sum(ref_pool[nm][0].values())
            decomp_fu[nm] = round(float(frac * nat_t / nat_r), 4)
    return {
        "n_refs": len(names),
        "de_dec_mev_at": de_dec,
        "e_hull_mev_at": e_hull,
        "decomp_per_fu": decomp_fu,
    }


def main() -> None:
    p8_refs = json.loads(Path("results/phase8_stage3_hull_out/phase8_stage3_all_55ry_refs.json").read_text())["refs"]
    p10_refs = json.loads(Path("results/phase10_stage2_anion_tilt_out/phase10_stage2b_refs_results.json").read_text())["refs"]
    p10_st2a = json.loads(Path("results/phase10_stage2_anion_tilt_out/phase10_stage2a_anion_tilt_results.json").read_text())
    p8_bench = json.loads(Path("results/phase8_stage2_pbeu_out/phase8_stage2a_benchmarks.json").read_text())["results"]
    lbn5 = json.loads(Path("results/phase10_referee_out/referee_la2banio5_results.json").read_text())["runs"]["La2BaNiO5_FM"]

    # Primary 27-phase binary/ternary/molecular competing set
    pool27: dict[str, tuple[dict[str, int], float]] = {}
    for r in p8_refs:
        pool27[r["name"]] = (r["counts"], float(r["e_per_atom_ev"]))
    for k, r in p10_refs.items():
        if k == "LaBa2Ni2O6_precursor":
            continue
        name = "LaOF" if k == "LaOF_P4nmm" else k
        if name not in pool27 or float(r["e_ev_per_atom"]) < pool27[name][1]:
            pool27[name] = (r["counts"], float(r["e_ev_per_atom"]))

    prec = p10_refs["LaBa2Ni2O6_precursor"]
    e_f2 = float(p10_st2a["anion_site_preference"]["runs"]["LaBa2Ni2O5F2_outer_F2"]["e_ev_per_atom"])
    e_lbn5_fm = float(lbn5["e_ev_per_atom"])
    e_lno_0_atomic = float(p8_bench[0]["e_gs_ev_at"])

    pool28 = dict(pool27)
    pool28["LaBa2Ni2O6"] = (prec["counts"], float(prec["e_ev_per_atom"]))

    # Quaternary sensitivity checks (unrelaxed FM La2BaNiO5 + parametric -25 meV/atom margin + Phase-8 atomic La3Ni2O7)
    sensitivity = {}
    for label, margin_mev in [("fm_exact", 0.0), ("fm_minus_25mev_parametric", -25.0)]:
        p_sens = dict(pool27)
        p_sens["La2BaNiO5"] = ({"La": 2, "Ba": 1, "Ni": 1, "O": 5}, e_lbn5_fm + margin_mev / 1000.0)
        p_sens["La3Ni2O7_phase8_atomic"] = ({"La": 3, "Ni": 2, "O": 7}, e_lno_0_atomic)
        p_sens_o6 = dict(p_sens)
        p_sens_o6["LaBa2Ni2O6"] = (prec["counts"], float(prec["e_ev_per_atom"]))
        sensitivity[label] = {
            "la2banio5_margin_mev_at": margin_mev,
            "LaBa2Ni2O6_precursor": solve_lp(prec["counts"], float(prec["e_ev_per_atom"]), p_sens),
            "LaBa2Ni2O5F2_without_O6": solve_lp({"La": 1, "Ba": 2, "Ni": 2, "O": 5, "F": 2}, e_f2, p_sens),
            "LaBa2Ni2O5F2_with_O6": solve_lp({"La": 1, "Ba": 2, "Ni": 2, "O": 5, "F": 2}, e_f2, p_sens_o6),
        }

    payload = {
        "primary_27phase_ref_names": sorted(pool27.keys()),
        "primary_27phase_binary_ternary": {
            "LaBa2Ni2O6_precursor": solve_lp(prec["counts"], float(prec["e_ev_per_atom"]), pool27),
            "LaBa2Ni2O5F2": solve_lp({"La": 1, "Ba": 2, "Ni": 2, "O": 5, "F": 2}, e_f2, pool27),
            "La2BaNiO5_FM_unrelaxed": solve_lp({"La": 2, "Ba": 1, "Ni": 1, "O": 5}, e_lbn5_fm, pool27),
        },
        "primary_28phase_with_O6_precursor": {
            "LaBa2Ni2O5F2": solve_lp({"La": 1, "Ba": 2, "Ni": 2, "O": 5, "F": 2}, e_f2, pool28),
        },
        "quaternary_sensitivity_checks": sensitivity,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
