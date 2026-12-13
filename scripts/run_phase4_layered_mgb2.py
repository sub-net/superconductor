"""Local failsafe runner for Phase-4 Stage P4-5 (Layered MgB2 / LiB2C2 / BeBC / MgB2H / BeB2 full-BZ EPC)."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary
from scripts.phase4_ledger import assert_p4_budget_and_clean, record_p4_stage

OUT_LOCAL = Path("results/phase4_stage5_layered_out")
REMOTE_SCRIPT = Path("scripts/colab_phase4_layered_mgb2.py")


def main() -> None:
    assert_p4_budget_and_clean()
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)

    print("Arming OS-level 26-minute systemd killswitch for Phase-4 Stage P4-5 (Layered MgB2 Analogs)...", flush=True)
    with ColabSessionGuard(
        session="sc-p4-5c",
        gpu="G4",
        fallback_gpus=("L4", "A100"),
        alloc_timeout_s=100,
        ttl_minutes=26,
    ) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        run_res = cb.exec_file(REMOTE_SCRIPT, timeout_s=1440, stream=True)
        if run_res.returncode != 0:
            raise RuntimeError(f"Phase-4 Stage P4-5 failed (rc={run_res.returncode})")
        local_tar = OUT_LOCAL / "p4_layered_out.tar.gz"
        cb.download("/content/p4_layered_out.tar.gz", local_tar)
        with tarfile.open(local_tar, "r:gz") as tf:
            tf.extractall(OUT_LOCAL, filter="data")

    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)
    res = json.loads((OUT_LOCAL / "phase4_stage5_layered.json").read_text())
    record_p4_stage(
        "Phase4_Stage5_Layered_MgB2_Analogs_FullBZ",
        "ok",
        {
            "systems": [
                {"formula": r["formula"], "bz_min": r.get("bz_crystal_asr_min_thz"), "a2f": r.get("a2f_summary", [])[:2]}
                for r in res["results"]
            ]
        },
    )


if __name__ == "__main__":
    main()
