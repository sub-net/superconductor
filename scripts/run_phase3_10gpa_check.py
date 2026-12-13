"""Local failsafe runner for Phase-3 Stage P3-5b (PdH4 & novel PdPtH8 at 10 GPa full-BZ EPC)."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary
from scripts.phase3_ledger import assert_p3_budget_and_clean, record_p3_stage

OUT_LOCAL = Path("results/phase3_stage5b_10gpa_out")
REMOTE_SCRIPT = Path("scripts/colab_phase3_10gpa_check.py")


def main() -> None:
    assert_p3_budget_and_clean()
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)

    print("Arming OS-level 26-minute systemd killswitch for Phase-3 Stage P3-5b (PdH4 & PdPtH8 @ 10 GPa)...", flush=True)
    with ColabSessionGuard(
        session="sc-p3-5b",
        gpu="L4",
        fallback_gpus=("A100", "G4"),
        alloc_timeout_s=100,
        ttl_minutes=26,
    ) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        run_res = cb.exec_file(REMOTE_SCRIPT, timeout_s=1440, stream=True)
        if run_res.returncode != 0:
            raise RuntimeError(f"Phase-3 Stage P3-5b failed (rc={run_res.returncode})")
        local_tar = OUT_LOCAL / "p3_10gpa_out.tar.gz"
        cb.download("/content/p3_10gpa_out.tar.gz", local_tar)
        with tarfile.open(local_tar, "r:gz") as tf:
            tf.extractall(OUT_LOCAL, filter="data")

    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)
    res = json.loads((OUT_LOCAL / "phase3_stage5b_10gpa.json").read_text())
    record_p3_stage(
        "Phase3_Stage5b_PdH4_PdPtH8_10GPa_FullBZ",
        "ok",
        {
            "systems": [
                {"formula": r["formula"], "p_gpa": r.get("p_verified_gpa"), "bz_min_thz": r.get("bz_crystal_asr_min_thz"), "a2f": r.get("a2f_summary", [])[:2]}
                for r in res["results"]
            ]
        },
    )


if __name__ == "__main__":
    main()
