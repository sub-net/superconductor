"""Local failsafe runner for Phase-6 Stage P6-3 (T4 GPU Near-Hull Ternary Screen, <= 35 meV/at)."""

from __future__ import annotations

import json
from pathlib import Path

from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary
from scripts.phase6_ledger import assert_p6_budget_and_clean, record_p6_stage

OUT_LOCAL = Path("results/phase6_stage3_near_hull_out")
REMOTE_SCRIPT = Path("scripts/colab_phase6_novel_near_hull_screen.py")


def main() -> None:
    assert_p6_budget_and_clean()
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)

    print("Arming OS-level 15-minute systemd killswitch for Phase-6 Stage P6-3 (Near-Hull Ternary Screen)...", flush=True)
    with ColabSessionGuard(
        session="sc-p6-3",
        gpu="T4",
        fallback_gpus=("L4", "G4"),
        alloc_timeout_s=90,
        ttl_minutes=15,
    ) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        run_res = cb.exec_file(REMOTE_SCRIPT, timeout_s=720, stream=True)
        if run_res.returncode != 0:
            raise RuntimeError(f"Phase-6 Stage P6-3 failed (rc={run_res.returncode})")
        cb.download("/content/phase6_stage3_near_hull_screen.json", OUT_LOCAL / "phase6_stage3_near_hull_screen.json")

    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)
    res = json.loads((OUT_LOCAL / "phase6_stage3_near_hull_screen.json").read_text())
    hits = [r for r in res["results"] if r["mace_e_hull_mev_at"] <= 35.0]
    record_p6_stage(
        "Phase6_Stage3_NearHull_Ternary_Screen",
        "ok",
        {"n_screened": res["n_candidates"], "n_hits_le_35mev": len(hits), "top10": [{"formula": r["formula"], "family": r["family"], "e_hull": r["mace_e_hull_mev_at"]} for r in res["results"][:10]]},
    )


if __name__ == "__main__":
    main()
