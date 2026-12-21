"""Reproducible LP competing-phase convex hull audit (v4.1, 0.00 CU).

Computes exact stoichiometrically balanced decompositions from committed 55 Ry PAW JSONs:
  1. Pure HUBBARD (ortho-atomic) 15-phase La-Ba-Ni-O-F competing-phase set (zero projector mixing!):
     - Non-Ni 55 Ry references (O2, F2, BaO, La2O3, BaF2, LaOF_P4nmm, LaF3_tysonite)
     - 55 Ry ortho-atomic Ni-bearing binaries/ternaries (PBE+U vc-relaxed NiO Type-II AFM,
       NiF2, fixed-cell AFM I4/mmm La2NiO4, fixed-cell FM cubic LaNiO3, PBE+U vc-relaxed
       diamagnetic 2H-BaNiO3, PBE-U0-cell + PBE+U-ion-relaxed diamagnetic Cmcm BaNiO2)
     - 55 Ry ortho-atomic quaternaries (fixed-cell 1D-AFM Immm La2BaNiO5, fixed-cell
       untilted 0 GPa A-AFM La3Ni2O7)
     - Note: hand-built BaNiF4 (F-F=1.97 A, +222 meV/at) is excluded; BaNiF4, Ba2NiO3,
       La4Ni3O10, and competing oxyfluorides remain outside this 15-phase set, making
       E_hull = 78.4 meV/atom (with O6 on hull) a lower bound.
  2. Balanced precursor & anion-exchange reaction enthalpies (100% ortho-atomic), plus true
     apples-to-apples pure ortho-atomic benchmarks and full calibration checks (including
     La2NiO4 +49.2, La2BaNiO5 +48.7, fixed R-3c LaNiO3 +44.3, untilted La3Ni2O7 +19.8).
  3. Legacy mixed-projector diagnostic retained strictly to document the historical +15.0 -> +78.4 meV/atom audit trail.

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

    # v4.0 + v3.0 PBE+U-relaxed & expanded pure ortho-atomic reference JSONs
    v4_lbnof = json.loads(Path("results/phase10_v4_out/v4_lbnof_pbeu_vcrelax_zmodes.json").read_text())
    v4_rel = json.loads(Path("results/phase10_v4_out/v4_relaxed_ortho_hull_refs.json").read_text())["runs"]
    v4_ba = json.loads(Path("results/phase10_v4_out/v4_topotactic_and_ba_phases.json").read_text())["runs"]
    v4_fast = json.loads(Path("results/phase10_v4_out/v4_fast_remaining_refs.json").read_text())["runs"]
    v30_ba = json.loads(Path("results/phase10_v4_out/v30_hull_ba_relaxed.json").read_text())["runs"]
    v30_sr = json.loads(Path("results/phase10_v4_out/v30_sr_and_ccce_bands.json").read_text())
    v30_cln = json.loads(Path("results/phase10_v4_out/v30_cleanup_finish.json").read_text())["runs"]
    v31_h = json.loads(Path("results/phase10_v4_out/v31_converged_hull_55ry.json").read_text())
    v31_bin = v31_h["binaries"]
    v31_ni = v31_h["ni_phases"]

    prec = p10_refs["LaBa2Ni2O6_precursor"]
    e_prec = float(prec["e_ev_per_atom"])
    e_prec_outer = float(v4_fast["LaBa2Ni2O6_outer_vac_AFM"]["e_ev_per_atom"])
    e_f2_pbeu = float(v4_lbnof["scf_6x6x2_on_pbeu_geom"]["A_AFM"]["e_ev_per_atom"])
    e_f2_mace = float(p10_st2a["anion_site_preference"]["runs"]["LaBa2Ni2O5F2_outer_F2"]["e_ev_per_atom"])

    # 1. PURE 55 Ry HUBBARD (ortho-atomic) 15-phase La-Ba-Ni-O-F pool (zero projector mixing!)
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

    # Use lowest-energy verified pure 55 Ry ortho-atomic entries for every Ni-bearing competitor:
    e_nio_afm2 = min(
        float(ortho_refs["NiO_AFM2_ortho"]["e_ev_per_atom"]),
        float(v4_rel["NiO_AFM2_rel"]["e_ev_per_atom"]),
    )
    e_lanio3_cubic = float(ortho_refs["LaNiO3_cubic_ortho"]["e_ev_per_atom"])
    e_lanio3_r3c = float(v4_fast["LaNiO3_R3c_AFM_ortho"]["e_ev_per_atom"])
    e_banio3_2h = min(
        float(ortho_refs["BaNiO3_2H_ortho"]["e_ev_per_atom"]),
        float(v4_rel["BaNiO3_2H_rel"]["e_ev_per_atom"]),
    )
    pool_ortho["NiO_AFM2_rel_ortho"] = ({"Ni": 1, "O": 1}, e_nio_afm2)
    pool_ortho["LaNiO3_cubic_ortho"] = ({"La": 1, "Ni": 1, "O": 3}, e_lanio3_cubic)
    pool_ortho["BaNiO3_2H_rel_ortho"] = ({"Ba": 1, "Ni": 1, "O": 3}, e_banio3_2h)
    pool_ortho["BaNiO2_Cmcm_NM_ortho"] = ({"Ba": 1, "Ni": 1, "O": 2}, float(v4_ba["BaNiO2_Cmcm_NM"]["e_ev_per_atom"]))
    pool_ortho["La2NiO4_AFM_ortho"] = ({"La": 2, "Ni": 1, "O": 4}, float(v4_fast["La2NiO4_AFM_ortho"]["e_ev_per_atom"]))
    pool_ortho["La2BaNiO5_AFM_ortho"] = ({"La": 2, "Ba": 1, "Ni": 1, "O": 5}, float(lbn5_afm["e_ev_per_atom"]))
    pool_ortho["La3Ni2O7_0GPa_AFM_ortho"] = ({"La": 3, "Ni": 2, "O": 7}, float(lno_ortho["La3Ni2O7_0GPa_AFM_ortho"]["e_ev_per_atom"]))
    # Remove superseded unrelaxed 1-Ni FM La2NiO4_U4 if present under p10_refs key
    pool_ortho.pop("La2NiO4_U4", None)
    pool_ortho.pop("La2NiO4_ortho", None)

    pool_ortho_with_o6 = dict(pool_ortho)
    pool_ortho_with_o6["LaBa2Ni2O6_inner_vac"] = (prec["counts"], e_prec)

    # Pure ortho-atomic apples-to-apples benchmarks (zero cross-projector or relaxed-vs-unrelaxed mixing!)
    e_nio_fm_rel_ortho = float(v4_rel["NiO_FM_rel"]["e_ev_per_atom"])
    e_ba_o = pool_ortho["BaO_rs"][1]
    de_nio_afm2_vs_fm_mev_at = round((e_nio_afm2 - e_nio_fm_rel_ortho) * 1000.0, 2)
    de_banio2_vs_bao_nio_mev_at = round(
        (4.0 * float(v4_ba["BaNiO2_Cmcm_NM"]["e_ev_per_atom"]) - (2.0 * e_ba_o + 2.0 * e_nio_afm2)) / 4.0 * 1000.0,
        2,
    )
    de_lbnof_pbeu_vs_mace_mev_at = round((e_f2_pbeu - e_f2_mace) * 1000.0, 2)

    # Direct balanced reaction energies (100% ortho-atomic):
    # (a) 2 BaO + NiO(AFM-II) + LaNiO3(cubic) -> LaBa2Ni2O6(inner-vac)
    e_o2 = pool_ortho["O2_mol"][1]
    e_f2_gas = pool_ortho["F2_mol"][1]
    e_cuf2 = float(p10_refs["CuF2_U4"]["e_ev_per_atom"])
    e_cuo = float(p10_refs["CuO_U4"]["e_ev_per_atom"])
    de_prec_vs_oxides_mev_at = round((11.0 * e_prec - (4.0 * e_ba_o + 2.0 * e_nio_afm2 + 5.0 * e_lanio3_cubic)) / 11.0 * 1000.0, 2)
    # (b) Inner-vac LaBa2Ni2O6 + CuF2 -> LaBa2Ni2O5F2(PBE+U) + CuO (anion-exchange / reorganization, NOT strict topotactic)
    dh_cuf2_ev_fu = round((12.0 * e_f2_pbeu + 2.0 * e_cuo) - (11.0 * e_prec + 3.0 * e_cuf2), 4)
    dh_cuf2_kj_mol = round(dh_cuf2_ev_fu * 96.4853, 1)
    # (c) Inner-vac LaBa2Ni2O6 + F2(g) -> LaBa2Ni2O5F2(PBE+U) + 1/2 O2(g)
    dh_f2gas_ev_fu = round((12.0 * e_f2_pbeu + e_o2) - (11.0 * e_prec + 2.0 * e_f2_gas), 4)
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

    # 3. v3.1 Complete 23-phase uniform 55 Ry relaxed La-Ba-Sr-Ni-O-F pure ortho-atomic hull
    # Uses 55 Ry vc-relaxed binaries (BaO, SrO, BaF2, SrF2, La2O3, LaOF CaF2-P4/nmm, LaF3)
    # and 55 Ry low-stress Ni competitors (LaNiO3 R-3c, BaNiF4, SrNiF4, La2NiO3F2, La2NiO4, LaSr2Ni2O5F2)!
    pool_v30 = dict(pool_ortho)
    pool_v30["BaO_rs"] = ({"Ba": 1, "O": 1}, float(v31_bin["BaO_rs"]["scf_55ry"]["e_ev_per_atom"]))
    pool_v30["SrO_rs"] = ({"Sr": 1, "O": 1}, float(v31_bin["SrO_rs"]["scf_55ry"]["e_ev_per_atom"]))
    pool_v30["BaF2"] = ({"Ba": 1, "F": 2}, float(v31_bin["BaF2"]["scf_55ry"]["e_ev_per_atom"]))
    pool_v30["SrF2"] = ({"Sr": 1, "F": 2}, float(v31_bin["SrF2"]["scf_55ry"]["e_ev_per_atom"]))
    pool_v30["La2O3_hex"] = ({"La": 2, "O": 3}, float(v31_bin["La2O3_hex"]["scf_55ry"]["e_ev_per_atom"]))
    pool_v30["LaOF"] = ({"La": 2, "O": 2, "F": 2}, float(v31_bin["LaOF_P4nmm_CaF2"]["scf_55ry"]["e_ev_per_atom"]))
    pool_v30["LaF3_tysonite"] = ({"La": 2, "F": 6}, float(v31_bin["LaF3_P63mmc"]["scf_55ry"]["e_ev_per_atom"]))
    pool_v30["NiF2_U4"] = ({"Ni": 1, "F": 2}, float(v30_ba["NiF2_rutile_AFM"]["scf_55ry"]["e_ev_per_atom"]))
    pool_v30["LaNiO3_R3c_FM_rel"] = ({"La": 1, "Ni": 1, "O": 3}, float(v31_ni["LaNiO3_R3c_FM"]["scf_55ry"]["e_ev_per_atom"]))
    pool_v30["La2NiO3F2_Cccm_AFM"] = ({"La": 2, "Ni": 1, "O": 3, "F": 2}, float(v31_ni["La2NiO3F2_Cccm_AFM"]["scf_55ry"]["e_ev_per_atom"]))
    pool_v30["BaNiF4_Cmc21_AFM"] = ({"Ba": 1, "Ni": 1, "F": 4}, float(v31_ni["BaNiF4_Cmc21_AFM"]["scf_55ry"]["e_ev_per_atom"]))
    pool_v30["La2NiO4_AFM_ortho"] = ({"La": 2, "Ni": 1, "O": 4}, float(v31_ni["La2NiO4_I4mmm_AFM"]["scf_55ry"]["e_ev_per_atom"]))
    pool_v30["SrNiO3_2H_NM"] = ({"Sr": 1, "Ni": 1, "O": 3}, float(v30_sr["sr_competitors"]["SrNiO3_2H_NM"]["scf_55ry"]["e_ev_per_atom"]))
    pool_v30["SrNiO2_Cmcm_NM"] = ({"Sr": 1, "Ni": 1, "O": 2}, float(v30_sr["sr_competitors"]["SrNiO2_Cmcm_NM"]["scf_55ry"]["e_ev_per_atom"]))
    pool_v30["SrNiF4_Cmc21_AFM"] = ({"Sr": 1, "Ni": 1, "F": 4}, float(v31_ni["SrNiF4_Cmc21_AFM"]["scf_55ry"]["e_ev_per_atom"]))
    pool_v30_with_o6 = dict(pool_v30)
    pool_v30_with_o6["LaBa2Ni2O6_inner_vac"] = (prec["counts"], e_prec)
    e_sr_f2 = float(v31_ni["LaSr2Ni2O5F2"]["scf_55ry"]["e_ev_per_atom"])

    payload = {
        "projector_policy": "100% consistent 55 Ry PAW PBE+U (U_Ni=4.0 eV, HUBBARD ortho-atomic) across 15-ref base and 23-ref v3.1 restricted La-Ba-Sr-Ni-O-F pool (55 Ry vc-relaxed binaries & low-stress Ni phases).",
        "pure_ortho_ref_names": sorted(pool_ortho.keys()),
        "v30_complete_ref_names": sorted(pool_v30.keys()),
        "v30_complete_relaxed_hull": {
            "LaBa2Ni2O5F2_pbeu_without_O6": solve_lp({"La": 1, "Ba": 2, "Ni": 2, "O": 5, "F": 2}, e_f2_pbeu, pool_v30),
            "LaBa2Ni2O5F2_pbeu_with_O6": solve_lp({"La": 1, "Ba": 2, "Ni": 2, "O": 5, "F": 2}, e_f2_pbeu, pool_v30_with_o6),
            "LaSr2Ni2O5F2_pbeu": solve_lp({"La": 1, "Sr": 2, "Ni": 2, "O": 5, "F": 2}, e_sr_f2, pool_v30),
            "La3Ni2O7_0GPa_untilted": solve_lp({"La": 3, "Ni": 2, "O": 7}, float(lno_ortho["La3Ni2O7_0GPa_AFM_ortho"]["e_ev_per_atom"]), {k: v for k, v in pool_v30.items() if k != "La3Ni2O7_0GPa_AFM_ortho"}),
            "LaBa2Ni2O6_inner_vac": solve_lp(prec["counts"], e_prec, pool_v30),
            "competitor_BaNiF4_Cmc21": solve_lp({"Ba": 1, "Ni": 1, "F": 4}, pool_v30["BaNiF4_Cmc21_AFM"][1], {k: v for k, v in pool_v30.items() if k != "BaNiF4_Cmc21_AFM"}),
            "competitor_LaNiO3_R3c_FM_excl_cubic": solve_lp({"La": 1, "Ni": 1, "O": 3}, pool_v30["LaNiO3_R3c_FM_rel"][1], {k: v for k, v in pool_v30.items() if k not in ("LaNiO3_R3c_FM_rel", "LaNiO3_cubic_ortho")}),
            "competitor_LaNiO3_R3c_FM_incl_cubic": solve_lp({"La": 1, "Ni": 1, "O": 3}, pool_v30["LaNiO3_R3c_FM_rel"][1], {k: v for k, v in pool_v30.items() if k != "LaNiO3_R3c_FM_rel"}),
            "competitor_La2NiO3F2_Cccm": solve_lp({"La": 2, "Ni": 1, "O": 3, "F": 2}, pool_v30["La2NiO3F2_Cccm_AFM"][1], {k: v for k, v in pool_v30.items() if k != "La2NiO3F2_Cccm_AFM"}),
            "competitor_La2NiO4_rel": solve_lp({"La": 2, "Ni": 1, "O": 4}, pool_v30["La2NiO4_AFM_ortho"][1], {k: v for k, v in pool_v30.items() if k != "La2NiO4_AFM_ortho"}),
            "competitor_SrNiO3_2H": solve_lp({"Sr": 1, "Ni": 1, "O": 3}, pool_v30["SrNiO3_2H_NM"][1], {k: v for k, v in pool_v30.items() if k != "SrNiO3_2H_NM"}),
            "competitor_SrNiF4_Cmc21": solve_lp({"Sr": 1, "Ni": 1, "F": 4}, pool_v30["SrNiF4_Cmc21_AFM"][1], {k: v for k, v in pool_v30.items() if k != "SrNiF4_Cmc21_AFM"}),
        },
        "pure_ortho_atomic_benchmarks_mev_at": {
            "NiO_AFM2_rel_minus_FM_rel_ortho": de_nio_afm2_vs_fm_mev_at,
            "BaNiO2_Cmcm_minus_BaO_plus_NiO_AFM2": de_banio2_vs_bao_nio_mev_at,
            "LaBa2Ni2O5F2_pbeu_vcrelax_minus_mace_geom": de_lbnof_pbeu_vs_mace_mev_at,
        },
        "pure_ortho_atomic_hull": {
            "LaBa2Ni2O6_inner_vac_precursor": solve_lp(prec["counts"], e_prec, pool_ortho),
            "LaBa2Ni2O5F2_pbeu_with_O6": solve_lp({"La": 1, "Ba": 2, "Ni": 2, "O": 5, "F": 2}, e_f2_pbeu, pool_ortho_with_o6),
            "LaBa2Ni2O5F2_pbeu_without_O6": solve_lp({"La": 1, "Ba": 2, "Ni": 2, "O": 5, "F": 2}, e_f2_pbeu, pool_ortho),
            "LaBa2Ni2O5F2_mace_geom_without_O6": solve_lp({"La": 1, "Ba": 2, "Ni": 2, "O": 5, "F": 2}, e_f2_mace, pool_ortho),
            "La2Ba2Ni3O8F2_trilayer_without_O6": solve_lp(tri["counts"], float(tri["e_fm_ev_at"]), pool_ortho),
            "La2Ba2Ni3O8F2_trilayer_with_O6": solve_lp(tri["counts"], float(tri["e_fm_ev_at"]), pool_ortho_with_o6),
            "calibration_La3Ni2O7_0GPa_untilted_check": solve_lp({"La": 3, "Ni": 2, "O": 7}, float(lno_ortho["La3Ni2O7_0GPa_AFM_ortho"]["e_ev_per_atom"]), {k: v for k, v in pool_ortho.items() if k != "La3Ni2O7_0GPa_AFM_ortho"}),
            "calibration_LaNiO3_R3c_fixed_check": solve_lp({"La": 1, "Ni": 1, "O": 3}, e_lanio3_r3c, {k: v for k, v in pool_ortho.items() if k != "LaNiO3_cubic_ortho"}),
            "calibration_La2BaNiO5_AFM_fixed_check": solve_lp({"La": 2, "Ba": 1, "Ni": 1, "O": 5}, float(lbn5_afm["e_ev_per_atom"]), {k: v for k, v in pool_ortho.items() if k != "La2BaNiO5_AFM_ortho"}),
            "calibration_La2NiO4_AFM_fixed_check": solve_lp({"La": 2, "Ni": 1, "O": 4}, float(v4_fast["La2NiO4_AFM_ortho"]["e_ev_per_atom"]), {k: v for k, v in pool_ortho.items() if k != "La2NiO4_AFM_ortho"}),
        },
        "balanced_reactions_ortho_atomic": {
            "precursor_vs_2BaO_NiO_LaNiO3_cubic_mev_at": de_prec_vs_oxides_mev_at,
            "cuf2_anion_exchange_ev_fu": dh_cuf2_ev_fu,
            "cuf2_anion_exchange_kj_mol": dh_cuf2_kj_mol,
            "f2_gas_anion_exchange_ev_fu": dh_f2gas_ev_fu,
            "f2_gas_anion_exchange_kj_mol": dh_f2gas_kj_mol,
            "mechanism_note": "Inner-vacancy LaBa2Ni2O6 (MACE-relaxed La3Ni2O6-type configuration, empty inner apical bridge) reacting to PBE+U-relaxed LaBa2Ni2O5F2 (occupied inner O_ap bridge + outer F) requires inter-site anion reorganization, not strict site-preserving topotactic insertion; Cu-O/F energies use U_Cu=4 eV without U_Cu sensitivity testing.",
        },
        "legacy_mixed_projector_diagnostic": {
            "note": "Mixed Phase-8 HUBBARD {atomic} FM NiO (-1545.8628) & cubic BaNiO3 (-2032.2632) vs ortho-atomic targets; retained solely to explain the historical +15.0 -> +78.4 meV/atom audit trail.",
            "LaBa2Ni2O6_precursor": solve_lp(prec["counts"], e_prec, pool_legacy),
            "LaBa2Ni2O5F2_without_O6": solve_lp({"La": 1, "Ba": 2, "Ni": 2, "O": 5, "F": 2}, e_f2_mace, pool_legacy),
            "LaBa2Ni2O5F2_with_O6": solve_lp({"La": 1, "Ba": 2, "Ni": 2, "O": 5, "F": 2}, e_f2_mace, pool_legacy_o6),
        },
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
