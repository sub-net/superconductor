"""Local failsafe runner for Phase-7 Stage P7-6 (T4 GPU 300 K & 600 K MACE-MP-0 MD)."""

from __future__ import annotations

import json
from pathlib import Path

from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary
from scripts.phase7_ledger import assert_p7_budget_and_clean, record_p7_stage

OUT_LOCAL = Path("results/phase7_stage6_md_out")
REMOTE_SCRIPT = Path("scripts/colab_phase7_stage6_md.py")
STAGE2_JSON = Path("results/phase7_stage2_screen_out/phase7_stage2_124_screen.json")


def main() -> None:
    assert_p7_budget_and_clean()
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)

    print("Arming OS-level 28-minute systemd killswitch for Phase-7 Stage P7-6 (300K 10ps & 600K 5ps GPU MD)...", flush=True)
    with ColabSessionGuard(
        session="sc-p7-6-md",
        gpu="L4",
        fallback_gpus=("T4", "G4"),
        alloc_timeout_s=75,
        ttl_minutes=28,
    ) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        cb.upload(STAGE2_JSON, "/content/phase7_stage2_124_screen.json")
        run_res = cb.exec_file(REMOTE_SCRIPT, timeout_s=1550, stream=True)
        if run_res.returncode != 0:
            raise RuntimeError(f"Phase-7 Stage P7-6 MD failed (rc={run_res.returncode})")
        cb.download(
            "/content/p7_stage6_md_out/phase7_stage6_md_results.json",
            OUT_LOCAL / "phase7_stage6_md_results.json",
        )

    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)
    res = json.loads((OUT_LOCAL / "phase7_stage6_md_results.json").read_text())
    record_p7_stage("Phase7_Stage6_300K_600K_GPU_MD", "ok", {"n_runs": len(res["results"]), "elapsed_s": res["total_elapsed_s"]})


if __name__ == "__main__":
    main()
