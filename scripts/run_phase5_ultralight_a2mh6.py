"""Local failsafe runner for Phase-5 Stage P5-1 (Ambient 0 GPa Ultra-Light A2MH6 Chemical Precompression)."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary
from scripts.phase5_ledger import assert_p5_budget_and_clean, record_p5_stage

OUT_LOCAL = Path("results/phase5_stage1_a2mh6_out")
REMOTE_SCRIPT = Path("scripts/colab_phase5_ultralight_a2mh6.py")


def main() -> None:
    assert_p5_budget_and_clean()
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)

    print("Arming OS-level 26-minute systemd killswitch for Phase-5 Stage P5-1 (Ultra-Light A2MH6)...", flush=True)
    with ColabSessionGuard(
        session="sc-p5-1b",
        gpu="L4",
        fallback_gpus=("G4", "A100"),
        alloc_timeout_s=100,
        ttl_minutes=26,
    ) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        run_res = cb.exec_file(REMOTE_SCRIPT, timeout_s=1440, stream=True)
        if run_res.returncode != 0:
            raise RuntimeError(f"Phase-5 Stage P5-1 failed (rc={run_res.returncode})")
        local_tar = OUT_LOCAL / "p5_stage1_out.tar.gz"
        cb.download("/content/p5_stage1_out.tar.gz", local_tar)
        with tarfile.open(local_tar, "r:gz") as tf:
            tf.extractall(OUT_LOCAL, filter="data")

    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)
    res = json.loads((OUT_LOCAL / "phase5_stage1_a2mh6.json").read_text())
    record_p5_stage(
        "Phase5_Stage1_UltraLight_A2MH6_0GPa",
        "ok",
        {
            "systems": [
                {"formula": r["formula"], "p_gpa": r.get("p_verified_gpa"), "bz_min": r.get("bz_crystal_asr_min_thz"), "a2f": r.get("a2f_summary", [])[:2]}
                for r in res["results"]
            ]
        },
    )


if __name__ == "__main__":
    main()
