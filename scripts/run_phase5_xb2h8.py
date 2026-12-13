"""Local failsafe runner for Phase-5 Stage P5-2 (Ultra-Light Fm-3m XB2H8 Borohydrides)."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary
from scripts.phase5_ledger import assert_p5_budget_and_clean, record_p5_stage

OUT_LOCAL = Path("results/phase5_stage2_xb2h8_out")
REMOTE_SCRIPT = Path("scripts/colab_phase5_xb2h8.py")


def main() -> None:
    assert_p5_budget_and_clean()
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)

    print("Arming OS-level 26-minute systemd killswitch for Phase-5 Stage P5-2 (XB2H8 Borohydrides)...", flush=True)
    with ColabSessionGuard(
        session="sc-p5-2",
        gpu="L4",
        fallback_gpus=("G4", "A100"),
        alloc_timeout_s=100,
        ttl_minutes=26,
    ) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        run_res = cb.exec_file(REMOTE_SCRIPT, timeout_s=1440, stream=True)
        if run_res.returncode != 0:
            raise RuntimeError(f"Phase-5 Stage P5-2 failed (rc={run_res.returncode})")
        local_tar = OUT_LOCAL / "p5_stage2_out.tar.gz"
        cb.download("/content/p5_stage2_out.tar.gz", local_tar)
        with tarfile.open(local_tar, "r:gz") as tf:
            tf.extractall(OUT_LOCAL, filter="data")

    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)
    res = json.loads((OUT_LOCAL / "phase5_stage2_xb2h8.json").read_text())
    record_p5_stage(
        "Phase5_Stage2_UltraLight_XB2H8",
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
