"""Local failsafe runner for Phase-5 GPU MACE-MP-0 Pre-Relaxation Batch (all 14 crystals in ~2 min on T4)."""

from __future__ import annotations

import json
from pathlib import Path

from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary
from scripts.phase5_ledger import assert_p5_budget_and_clean, record_p5_stage

OUT_LOCAL = Path("results/phase5_prerelax_out")
REMOTE_SCRIPT = Path("scripts/colab_phase5_prerelax_all.py")


def main() -> None:
    assert_p5_budget_and_clean()
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)

    print("Arming OS-level 15-minute systemd killswitch for Phase-5 MACE GPU Pre-Relaxation...", flush=True)
    with ColabSessionGuard(
        session="sc-p5-pre",
        gpu="T4",
        fallback_gpus=("L4", "G4"),
        alloc_timeout_s=90,
        ttl_minutes=15,
    ) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        run_res = cb.exec_file(REMOTE_SCRIPT, timeout_s=720, stream=True)
        if run_res.returncode != 0:
            raise RuntimeError(f"Phase-5 pre-relax failed (rc={run_res.returncode})")
        cb.download("/content/phase5_prerelax_all.json", OUT_LOCAL / "phase5_prerelax_all.json")

    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)
    res = json.loads((OUT_LOCAL / "phase5_prerelax_all.json").read_text())
    record_p5_stage("Phase5_MACE_GPU_PreRelax_14_Crystals", "ok", {"n_relaxed": len(res["results"])})


if __name__ == "__main__":
    main()
