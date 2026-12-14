"""Local failsafe runner for Phase-8 Stage P8-3b (final 5 competing 55 Ry PBE+U refs + full LP hull)."""

from __future__ import annotations

import json
import time
from pathlib import Path

from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary
from scripts.phase8_ledger import assert_p8_budget_and_clean, record_p8_stage
from scripts.run_phase8_stage3 import lp_hull

OUT_LOCAL = Path("results/phase8_stage3_hull_out")
REMOTE_SCRIPT = Path("scripts/colab_phase8_stage3b_refs.py")
PBEU_DIR = Path("results/phase8_stage2_pbeu_out")


def main() -> None:
    assert_p8_budget_and_clean()
    sess_name = f"sc-p8-3b-{int(time.time()) % 10000}"

    print("Arming OS-level 22-minute systemd killswitch for Phase-8 Stage P8-3b (Final 5 PBE+U Refs)...", flush=True)
    with ColabSessionGuard(
        session=sess_name,
        gpu="CPU_HIGHMEM",
        fallback_gpus=("L4",),
        alloc_timeout_s=75,
        ttl_minutes=22,
    ) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        time.sleep(6)
        run_res = cb.exec_file(REMOTE_SCRIPT, timeout_s=1150, stream=True)
        if run_res.returncode != 0:
            raise RuntimeError(f"Phase-8 Stage P8-3b failed (rc={run_res.returncode})")
        cb.download(
            "/content/p8_stage3b_out/phase8_stage3b_refs.json",
            OUT_LOCAL / "phase8_stage3b_refs.json",
        )

    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)

    base_refs = json.loads((OUT_LOCAL / "phase8_stage3_55ry_refs.json").read_text())["refs"]
    new_refs = [r for r in json.loads((OUT_LOCAL / "phase8_stage3b_refs.json").read_text())["refs"] if "error" not in r]
    by_name = {r["name"]: r for r in base_refs}
    for r in new_refs:
        by_name[r["name"]] = r
    all_refs = list(by_name.values())
    (OUT_LOCAL / "phase8_stage3_all_55ry_refs.json").write_text(json.dumps({"ecutwfc_ry": 55.0, "ecutrho_ry": 440.0, "refs": all_refs}, indent=2))

    cands = []
    for fn in ("phase8_stage2a_benchmarks.json", "phase8_stage2b_pbeu_results.json", "phase8_stage2c_pbeu_results.json"):
        cands.extend(json.loads((PBEU_DIR / fn).read_text())["results"])

    summary = []
    for c in cands:
        if "error" in c or c["name"] == "La3Ni2O7_20GPa_bench":
            continue
        if c["name"] == "NaCrN2_2H" and "NaCrN2_3R_U35" in by_name:
            de_2h = round((c["e_gs_ev_at"] - by_name["NaCrN2_3R_U35"]["e_per_atom_ev"]) * 1000.0, 1)
            row = {
                "name": "NaCrN2_2H",
                "e_gs_ev_at": c["e_gs_ev_at"],
                "de_2h_vs_3r_55ry_u35_mev_at": de_2h,
                "e_hull_55ry_pbeu_mev_at": round(-53.1 + de_2h, 1),
                "decomposition": {"Na_bcc": 0.25, "CrN_rs": 0.5, "N2_mol": 0.25},
            }
            summary.append(row)
            print(f"[p8-3b FULL HULL] NaCrN2_2H           : dE(2H-3R) = {de_2h:+.1f} meV/at -> E_hull = {row['e_hull_55ry_pbeu_mev_at']:+.1f} meV/at", flush=True)
            continue
        eh, dec = lp_hull(c["counts"], c["e_gs_ev_at"], all_refs)
        row = {
            "name": c["name"],
            "e_gs_ev_at": c["e_gs_ev_at"],
            "e_hull_55ry_pbeu_mev_at": eh,
            "decomposition": dec,
        }
        summary.append(row)
        print(f"[p8-3b FULL HULL] {c['name']:20s}: E_hull = {eh:+6.1f} meV/at | {dec}", flush=True)

    (OUT_LOCAL / "phase8_stage3_verified_hulls.json").write_text(json.dumps({"ecutwfc_ry": 55.0, "ecutrho_ry": 440.0, "hulls": summary}, indent=2))
    record_p8_stage("Phase8_Stage3b_Complete_55Ry_PBEU_LP_Hull", "ok", {"n_refs": len(all_refs), "n_hulls": len(summary)})


if __name__ == "__main__":
    main()
