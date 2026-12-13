"""Local failsafe runner for Phase-4 Stage P4-6 (Dense 3x3x3 Li2BH6 5/10/15 GPa stability & Tc dome)."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary
from scripts.phase4_ledger import assert_p4_budget_and_clean, record_p4_stage

OUT_LOCAL = Path("results/phase4_stage6_li2bh6_dome_out")
REMOTE_SCRIPT = Path("scripts/colab_phase4_li2bh6_dome.py")


def main() -> None:
    assert_p4_budget_and_clean()
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)

    print("Arming OS-level 26-minute systemd killswitch for Phase-4 Stage P4-6 (Li2BH6 3x3x3 P-dome)...", flush=True)
    with ColabSessionGuard(
        session="sc-p4-6b",
        gpu="G4",
        fallback_gpus=("L4", "A100"),
        alloc_timeout_s=100,
        ttl_minutes=26,
    ) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        run_res = cb.exec_file(REMOTE_SCRIPT, timeout_s=1440, stream=True)
        if run_res.returncode != 0:
            raise RuntimeError(f"Phase-4 Stage P4-6 failed (rc={run_res.returncode})")
        local_tar = OUT_LOCAL / "p4_li2bh6_dome_out.tar.gz"
        cb.download("/content/p4_li2bh6_dome_out.tar.gz", local_tar)
        with tarfile.open(local_tar, "r:gz") as tf:
            tf.extractall(OUT_LOCAL, filter="data")

    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)
    res = json.loads((OUT_LOCAL / "phase4_stage6_li2bh6_dome.json").read_text())
    record_p4_stage(
        "Phase4_Stage6_Li2BH6_3x3x3_Pressure_Dome",
        "ok",
        {
            "pressures": [
                {"formula": r["formula"], "p_gpa": r.get("p_verified_gpa"), "bz_min": r.get("bz_crystal_asr_min_thz"), "a2f": r.get("a2f_summary", [])[:2]}
                for r in res["results"]
            ]
        },
    )


if __name__ == "__main__":
    main()
