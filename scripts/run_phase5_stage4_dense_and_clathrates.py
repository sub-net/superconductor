"""Local failsafe runner for Phase-5 Stage P5-4 (Dense 3x3x3 Li2BH6 @ 7.5 GPa + KB2C8 & CaB3C7 0 GPa)."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary
from scripts.phase5_ledger import assert_p5_budget_and_clean, record_p5_stage

OUT_LOCAL = Path("results/phase5_stage4_dense_clathrates_out")
REMOTE_SCRIPT = Path("scripts/colab_phase5_stage4_dense_and_clathrates.py")


def main() -> None:
    assert_p5_budget_and_clean()
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)

    print("Arming OS-level 26-minute systemd killswitch for Phase-5 Stage P5-4 (Li2BH6 7.5GPa + KB2C8/CaB3C7)...", flush=True)
    with ColabSessionGuard(
        session="sc-p5-4",
        gpu="CPU_HIGHMEM",
        fallback_gpus=("G4", "L4"),
        alloc_timeout_s=75,
        ttl_minutes=28,
    ) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        run_res = cb.exec_file(REMOTE_SCRIPT, timeout_s=1560, stream=True)
        if run_res.returncode != 0:
            raise RuntimeError(f"Phase-5 Stage P5-4 failed (rc={run_res.returncode})")
        local_tar = OUT_LOCAL / "p5_stage4_out.tar.gz"
        cb.download("/content/p5_stage4_out.tar.gz", local_tar)
        with tarfile.open(local_tar, "r:gz") as tf:
            tf.extractall(OUT_LOCAL, filter="data")

    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)
    res = json.loads((OUT_LOCAL / "phase5_stage4_dense_clathrates.json").read_text())
    record_p5_stage(
        "Phase5_Stage4_Li2BH6_7p5GPa_And_Light_Clathrates",
        "ok",
        {
            "systems": [
                {"formula": r["formula"], "p_gpa": r.get("p_verified_gpa"), "bz_min": r.get("bz_crystal_asr_min_thz", r.get("gamma_asr_min_opt_thz")), "a2f": r.get("a2f_summary", [])[:2]}
                for r in res["results"]
            ]
        },
    )


if __name__ == "__main__":
    main()
