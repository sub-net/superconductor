"""Local failsafe runner for Phase-5 Stage P5-4b (Exact 46 Ry Layered Hulls + Lead-Free CaB3C7 Gamma DFPT)."""

from __future__ import annotations

import json
from pathlib import Path

from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary
from scripts.phase5_ledger import assert_p5_budget_and_clean, record_p5_stage

OUT_LOCAL = Path("results/phase5_stage4b_hulls_out")
REMOTE_SCRIPT = Path("scripts/colab_phase5_exact_hulls_and_cab3c7.py")


def main() -> None:
    assert_p5_budget_and_clean()
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)

    print("Arming OS-level 28-minute systemd killswitch for Phase-5 Stage P5-4b (46 Ry Hulls + CaB3C7)...", flush=True)
    with ColabSessionGuard(
        session="sc-p5-4b",
        gpu="CPU_HIGHMEM",
        fallback_gpus=("G4", "L4"),
        alloc_timeout_s=75,
        ttl_minutes=28,
    ) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        run_res = cb.exec_file(REMOTE_SCRIPT, timeout_s=1560, stream=True)
        if run_res.returncode != 0:
            raise RuntimeError(f"Phase-5 Stage P5-4b failed (rc={run_res.returncode})")
        cb.download("/content/phase5_stage4b_hulls_cab3c7.json", OUT_LOCAL / "phase5_stage4b_hulls_cab3c7.json")

    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)
    res = json.loads((OUT_LOCAL / "phase5_stage4b_hulls_cab3c7.json").read_text())
    record_p5_stage(
        "Phase5_Stage4b_Exact_46Ry_Hulls_And_CaB3C7",
        "ok",
        {"n_hulls": len(res["layered_hulls"]), "cab3c7": res["cab3c7"]},
    )


if __name__ == "__main__":
    main()
