"""Local failsafe runner for Phase-7 Stage P7-2 (T4 GPU 124-Candidate Near-Hull Screen)."""

from __future__ import annotations

import json
from pathlib import Path

from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary
from scripts.phase7_ledger import assert_p7_budget_and_clean, record_p7_stage

OUT_LOCAL = Path("results/phase7_stage2_screen_out")
REMOTE_SCRIPT = Path("scripts/colab_phase7_stage2_120_screen.py")


def main() -> None:
    assert_p7_budget_and_clean()
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)

    print("Arming OS-level 20-minute systemd killswitch for Phase-7 Stage P7-2 (T4 GPU 124-Candidate Screen)...", flush=True)
    with ColabSessionGuard(
        session="sc-p7-2",
        gpu="T4",
        fallback_gpus=("L4", "G4"),
        alloc_timeout_s=75,
        ttl_minutes=20,
    ) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        run_res = cb.exec_file(REMOTE_SCRIPT, timeout_s=1000, stream=True)
        if run_res.returncode != 0:
            raise RuntimeError(f"Phase-7 Stage P7-2 failed (rc={run_res.returncode})")
        cb.download(
            "/content/p7_stage2_out/phase7_stage2_124_screen.json",
            OUT_LOCAL / "phase7_stage2_124_screen.json",
        )

    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)
    res = json.loads((OUT_LOCAL / "phase7_stage2_124_screen.json").read_text())
    record_p7_stage(
        "Phase7_Stage2_GPU_124_Candidate_NearHull_Screen",
        "ok",
        {
            "n_refs": res["n_refs"],
            "n_candidates": res["n_candidates"],
            "n_near_hull_30mev": res["n_near_hull_30mev"],
            "elapsed_s": res["total_elapsed_s"],
        },
    )


if __name__ == "__main__":
    main()
