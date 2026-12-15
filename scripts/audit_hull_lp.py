"""Reproducible LP competing-phase convex hull audit (0.00 CU).

Computes exact stoichiometrically balanced decompositions from committed 55 Ry PAW JSONs:
  1. Pure HUBBARD (ortho-atomic) La-Ba-Ni-O-F competing-phase set (zero projector mixing!):
     - Non-Ni 55 Ry references (O2, F2, BaO, La2O3, BaF2, LaOF_P4nmm, LaF3_tysonite)
     - 55 Ry ortho-atomic Ni-bearing binaries/ternaries (NiO Type-II AFM, NiF2, LaNiO3, 2H-BaNiO3, La2NiO4)
     - 55 Ry ortho-atomic quaternaries (La2BaNiO5 1D-AFM, La3Ni2O7 0 GPa AFM)
     - Evaluated both WITHOUT and WITH the on-hull LaBa2Ni2O6 bilayer oxide precursor.
  2. Balanced precursor synthesis & topotactic fluorination reaction enthalpies (100% ortho-atomic).
  3. Legacy mixed-projector diagnostic (showing why Phase-8 atomic FM NiO + cubic BaNiO3 gave 15.0/54.6 meV/atom).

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
    ortho_refs = json.loads(Path("results/phase10_referee_out/audit_ortho_hull_refs.json").read_text())["runs"]
    lno_ortho = json.loads(Path("results/phase10_referee_out/audit_la3ni2o7_ortho.json").read_text())["runs"]
    lbn5_afm = json.loads(Path("results/phase10_referee_out/audit_dos_and_lbn5.json").read_text())["La2BaNiO5_AFM_55ry"]
    tri = json.loads(Path("results/phase10_stage3_frontier_out/trilayer.json").read_text())

    prec = p10_refs["LaBa2Ni2O6_precursor"]
    e_prec = float(prec["e_ev_per_atom"])
    e_f2 = float(p10_st2a["anion_site_preference"]["runs"]["LaBa2Ni2O5F2_outer_F2"]["e_ev_per_atom"])

    # 1. PURE 55 Ry HUBBARD (ortho-atomic) La-Ba-Ni-O-F pool (zero projector mixing!)
    # Non-Ni references have zero +U dependence; Ni-bearing phases are strictly 55 Ry ortho-atomic.
    allowed_els = {"La", "Ba", "Ni", "O", "F"}
    pool_ortho: dict[str, tuple[dict[str, int], float]] = {}
    for r in p8_refs:
        cnt = r["counts"]
        if set(cnt.keys()) <= allowed_els and "Ni" not in cnt:
            pool_ortho[r["name"]] = (cnt, float(r["e_per_atom_ev"]))
    for k, r in p10_refs.items():
        if k == "LaBa2Ni2O6_precursor":
            continue
        cnt = r["counts"]
        if set(cnt.keys()) <= allowed_els:
            name = "LaOF" if k == "LaOF_P4nmm" else k
            if name not in pool_ortho or float(r["e_ev_per_atom"]) < pool_ortho[name][1]:
                pool_ortho[name] = (cnt, float(r["e_ev_per_atom"]))
    # Replace ALL Phase-8 atomic Ni phases with exact 55 Ry ortho-atomic runs (true ground-state polymorphs/AFM!)
    pool_ortho["NiO_AFM2_ortho"] = ({"Ni": 1, "O": 1}, float(ortho_refs["NiO_AFM2_ortho"]["e_ev_per_atom"]))
    pool_ortho["LaNiO3_cubic_ortho"] = ({"La": 1, "Ni": 1, "O": 3}, float(ortho_refs["LaNiO3_cubic_ortho"]["e_ev_per_atom"]))
    pool_ortho["BaNiO3_2H_ortho"] = ({"Ba": 1, "Ni": 1, "O": 3}, float(ortho_refs["BaNiO3_2H_ortho"]["e_ev_per_atom"]))
    pool_ortho["La2BaNiO5_AFM_ortho"] = ({"La": 2, "Ba": 1, "Ni": 1, "O": 5}, float(lbn5_afm["e_ev_per_atom"]))
    pool_ortho["La3Ni2O7_0GPa_AFM_ortho"] = ({"La": 3, "Ni": 2, "O": 7}, float(lno_ortho["La3Ni2O7_0GPa_AFM_ortho"]["e_ev_per_atom"]))

    pool_ortho_with_o6 = dict(pool_ortho)
    pool_ortho_with_o6["LaBa2Ni2O6"] = (prec["counts"], e_prec)

    # Direct balanced reaction energies (100% ortho-atomic):
    # (a) 2 BaO + NiO(AFM-II) + LaNiO3(ortho) -> LaBa2Ni2O6
    e_bao = pool_ortho["BaO_rs"][1]
    e_nio = pool_ortho["NiO_AFM2_ortho"][1]
    e_lno = pool_ortho["LaNiO3_cubic_ortho"][1]
    e_o2 = pool_ortho["O2_mol"][1]
    e_f2_gas = pool_ortho["F2_mol"][1]
    e_cuf2 = float(p10_refs["CuF2_U4"]["e_ev_per_atom"])
    e_cuo = float(p10_refs["CuO_U4"]["e_ev_per_atom"])
    de_prec_vs_oxides_mev_at = round((11.0 * e_prec - (4.0 * e_bao + 2.0 * e_nio + 5.0 * e_lno)) / 11.0 * 1000.0, 2)
    # (b) LaBa2Ni2O6 + CuF2 -> LaBa2Ni2O5F2 + CuO (solid-state topotactic reagent, 100% ortho-atomic!)
    dh_cuf2_ev_fu = round((12.0 * e_f2 + 2.0 * e_cuo) - (11.0 * e_prec + 3.0 * e_cuf2), 4)
    dh_cuf2_kj_mol = round(dh_cuf2_ev_fu * 96.4853, 1)
    # (c) LaBa2Ni2O6 + F2(g) -> LaBa2Ni2O5F2 + 1/2 O2(g)
    dh_f2gas_ev_fu = round((12.0 * e_f2 + e_o2) - (11.0 * e_prec + 2.0 * e_f2_gas), 4)
    dh_f2gas_kj_mol = round(dh_f2gas_ev_fu * 96.4853, 1)

    # 2. Legacy mixed-projector diagnostic (Phase-8 atomic FM NiO + cubic BaNiO3 + LaNiO3)
    pool_legacy: dict[str, tuple[dict[str, int], float]] = {}
    for r in p8_refs:
        if set(r["counts"].keys()) <= allowed_els:
            pool_legacy[r["name"]] = (r["counts"], float(r["e_per_atom_ev"]))
    for k, r in p10_refs.items():
        if k == "LaBa2Ni2O6_precursor":
            continue
        if set(r["counts"].keys()) <= allowed_els:
            name = "LaOF" if k == "LaOF_P4nmm" else k
            if name not in pool_legacy or float(r["e_ev_per_atom"]) < pool_legacy[name][1]:
                pool_legacy[name] = (r["counts"], float(r["e_ev_per_atom"]))
    pool_legacy_o6 = dict(pool_legacy)
    pool_legacy_o6["LaBa2Ni2O6"] = (prec["counts"], e_prec)

    payload = {
        "projector_policy": "100% consistent 55 Ry PAW PBE+U (U_Ni=4.0 eV, HUBBARD ortho-atomic) for all Ni-bearing phases; zero projector mixing.",
        "pure_ortho_ref_names": sorted(pool_ortho.keys()),
        "pure_ortho_atomic_hull": {
            "LaBa2Ni2O6_precursor": solve_lp(prec["counts"], e_prec, pool_ortho),
            "LaBa2Ni2O5F2_without_O6": solve_lp({"La": 1, "Ba": 2, "Ni": 2, "O": 5, "F": 2}, e_f2, pool_ortho),
            "LaBa2Ni2O5F2_with_O6": solve_lp({"La": 1, "Ba": 2, "Ni": 2, "O": 5, "F": 2}, e_f2, pool_ortho_with_o6),
            "La2Ba2Ni3O8F2_trilayer_without_O6": solve_lp(tri["counts"], float(tri["e_fm_ev_at"]), pool_ortho),
            "La2Ba2Ni3O8F2_trilayer_with_O6": solve_lp(tri["counts"], float(tri["e_fm_ev_at"]), pool_ortho_with_o6),
            "La2BaNiO5_AFM_check": solve_lp({"La": 2, "Ba": 1, "Ni": 1, "O": 5}, float(lbn5_afm["e_ev_per_atom"]), {k: v for k, v in pool_ortho.items() if k != "La2BaNiO5_AFM_ortho"}),
            "La3Ni2O7_0GPa_AFM_check": solve_lp({"La": 3, "Ni": 2, "O": 7}, float(lno_ortho["La3Ni2O7_0GPa_AFM_ortho"]["e_ev_per_atom"]), {k: v for k, v in pool_ortho.items() if k != "La3Ni2O7_0GPa_AFM_ortho"}),
        },
        "balanced_reactions_ortho_atomic": {
            "precursor_vs_2BaO_NiO_LaNiO3_mev_at": de_prec_vs_oxides_mev_at,
            "cuf2_topotactic_fluorination_ev_fu": dh_cuf2_ev_fu,
            "cuf2_topotactic_fluorination_kj_mol": dh_cuf2_kj_mol,
            "f2_gas_fluorination_ev_fu": dh_f2gas_ev_fu,
            "f2_gas_fluorination_kj_mol": dh_f2gas_kj_mol,
        },
        "legacy_mixed_projector_diagnostic": {
            "note": "Mixed Phase-8 HUBBARD {atomic} FM NiO (-1545.8628) & cubic BaNiO3 (-2032.2632) vs ortho-atomic targets; retained solely to explain the +15.0 -> +69.1 meV/atom correction.",
            "LaBa2Ni2O6_precursor": solve_lp(prec["counts"], e_prec, pool_legacy),
            "LaBa2Ni2O5F2_without_O6": solve_lp({"La": 1, "Ba": 2, "Ni": 2, "O": 5, "F": 2}, e_f2, pool_legacy),
            "LaBa2Ni2O5F2_with_O6": solve_lp({"La": 1, "Ba": 2, "Ni": 2, "O": 5, "F": 2}, e_f2, pool_legacy_o6),
        },
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
