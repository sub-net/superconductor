"""Local failsafe runner for Phase-5 Stage P5-5 (GPU MACE-MP-0 300 K NVT MD on Phase-5 winners)."""

from __future__ import annotations

import json
from pathlib import Path

from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary
from scripts.phase5_ledger import assert_p5_budget_and_clean, record_p5_stage

OUT_LOCAL = Path("results/phase5_stage5_md_out")
REMOTE_SCRIPT = Path("scripts/colab_phase5_300k_md.py")


def main() -> None:
    assert_p5_budget_and_clean()
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)

    print("Arming OS-level 20-minute systemd killswitch for Phase-5 Stage P5-5 (300 K MACE MD)...", flush=True)
    with ColabSessionGuard(
        session="sc-p5-5-md",
        gpu="T4",
        fallback_gpus=("L4", "G4"),
        alloc_timeout_s=90,
        ttl_minutes=20,
    ) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        run_res = cb.exec_file(REMOTE_SCRIPT, timeout_s=1080, stream=True)
        if run_res.returncode != 0:
            raise RuntimeError(f"Phase-5 Stage P5-5 MD failed (rc={run_res.returncode})")
        cb.download("/content/phase5_stage5_300k_md.json", OUT_LOCAL / "phase5_stage5_300k_md.json")

    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)
    res = json.loads((OUT_LOCAL / "phase5_stage5_300k_md.json").read_text())
    record_p5_stage(
        "Phase5_Stage5_300K_Thermal_MD",
        "ok",
        {"systems": [{"formula": r["formula"], "rmsd_a": r["rmsd_total_a"], "intact": r["intact_300k"]} for r in res["results"]]},
    )


if __name__ == "__main__":
    main()
