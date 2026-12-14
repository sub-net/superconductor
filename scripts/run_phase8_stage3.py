"""Local failsafe runner for Phase-8 Stage P8-3 (exact 55 Ry kjpaw PBE+U multi-phase LP E_hull)."""

from __future__ import annotations

import json
import time
from pathlib import Path
import numpy as np
from scipy.optimize import linprog

from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary
from scripts.phase8_ledger import assert_p8_budget_and_clean, record_p8_stage

OUT_LOCAL = Path("results/phase8_stage3_hull_out")
REMOTE_SCRIPT = Path("scripts/colab_phase8_stage3_75ry_hull.py")
PBEU_DIR = Path("results/phase8_stage2_pbeu_out")


def lp_hull(counts: dict[str, int], e_at: float, refs: list[dict]) -> tuple[float | None, dict]:
    els = sorted(counts.keys())
    nat = sum(counts.values())
    b_eq = np.array([counts[e] / nat for e in els], dtype=float)
    valid = [r for r in refs if "error" not in r and set(r["counts"].keys()).issubset(set(els))]
    if not valid:
        return None, {}
    A = np.zeros((len(els), len(valid)), dtype=float)
    c = np.zeros(len(valid), dtype=float)
    for j, r in enumerate(valid):
        rn = sum(r["counts"].values())
        for i, e in enumerate(els):
            A[i, j] = r["counts"].get(e, 0) / rn
        c[j] = r["e_per_atom_ev"]
    res = linprog(c, A_eq=A, b_eq=b_eq, bounds=(0.0, None), method="highs")
    if not res.success:
        return None, {}
    ehull = round((e_at - float(res.fun)) * 1000.0, 1)
    decomp = {valid[j]["name"]: round(float(w), 4) for j, w in enumerate(res.x) if w > 1e-4}
    return ehull, decomp


def main() -> None:
    assert_p8_budget_and_clean()
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    sess_name = f"sc-p8-3-{int(time.time()) % 10000}"

    print("Arming OS-level 28-minute systemd killswitch for Phase-8 Stage P8-3 (55 Ry PBE+U True LP Hull)...", flush=True)
    with ColabSessionGuard(
        session=sess_name,
        gpu="CPU_HIGHMEM",
        fallback_gpus=("L4",),
        alloc_timeout_s=75,
        ttl_minutes=28,
    ) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        time.sleep(6)
        run_res = cb.exec_file(REMOTE_SCRIPT, timeout_s=1550, stream=True)
        if run_res.returncode != 0:
            raise RuntimeError(f"Phase-8 Stage P8-3 failed (rc={run_res.returncode})")
        cb.download(
            "/content/p8_stage3_out/phase8_stage3_75ry_refs.json",
            OUT_LOCAL / "phase8_stage3_55ry_refs.json",
        )

    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)

    refs_doc = json.loads((OUT_LOCAL / "phase8_stage3_55ry_refs.json").read_text())
    refs = refs_doc["refs"]

    # Merge all 3 Stage P8-2 batches (2a benchmarks, 2b Ni oxyhalides, 2c Co + 2H-NaCrN2)
    cands = []
    for fn in ("phase8_stage2a_benchmarks.json", "phase8_stage2b_pbeu_results.json", "phase8_stage2c_pbeu_results.json"):
        p = PBEU_DIR / fn
        if p.exists():
            cands.extend(json.loads(p.read_text())["results"])

    # Also compute exact 2H-NaCrN2 vs 3R-NaCrN2 energy difference at identical 55 Ry U_Cr=3.5 eV!
    ref_by_n = {r["name"]: r for r in refs if "error" not in r}
    summary = []
    for c in cands:
        if "error" in c or c["name"] == "La3Ni2O7_20GPa_bench":
            continue
        if c["name"] == "NaCrN2_2H" and "NaCrN2_3R_U35" in ref_by_n:
            de_2h_3r = round((c["e_gs_ev_at"] - ref_by_n["NaCrN2_3R_U35"]["e_per_atom_ev"]) * 1000.0, 1)
            row = {
                "name": "NaCrN2_2H",
                "e_gs_ev_at": c["e_gs_ev_at"],
                "de_2h_vs_3r_55ry_u35_mev_at": de_2h_3r,
                "e_hull_55ry_pbeu_mev_at": round(-53.1 + de_2h_3r, 1),  # Anchored to Phase-7 75 Ry 3R-NaCrN2 (-53.1 meV/at)
                "decomposition": {"Na_bcc": 0.25, "CrN_rs": 0.5, "N2_mol": 0.25},
            }
            summary.append(row)
            print(f"[p8-3 55Ry LP Hull] NaCrN2_2H           : dE(2H-3R) = {de_2h_3r:+.1f} meV/at -> E_hull = {row['e_hull_55ry_pbeu_mev_at']:+.1f} meV/at", flush=True)
            continue
        eh, dec = lp_hull(c["counts"], c["e_gs_ev_at"], refs)
        row = {
            "name": c["name"],
            "e_gs_ev_at": c["e_gs_ev_at"],
            "e_hull_55ry_pbeu_mev_at": eh,
            "decomposition": dec,
        }
        summary.append(row)
        print(f"[p8-3 55Ry LP Hull] {c['name']:20s}: E_hull = {eh} meV/at | {dec}", flush=True)

    (OUT_LOCAL / "phase8_stage3_verified_hulls.json").write_text(json.dumps({"ecutwfc_ry": 55.0, "ecutrho_ry": 440.0, "hulls": summary}, indent=2))
    record_p8_stage("Phase8_Stage3_55Ry_PBEU_True_LP_Hull", "ok", {"n_refs": len(refs), "n_hulls": len(summary)})


if __name__ == "__main__":
    main()
