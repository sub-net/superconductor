"""Local failsafe runner for Phase-2 Stage 6e (Mg2CoH6 15 & 25 GPa EPC + PbBeB2C7 & LaBeB2C7 DFPT)."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary
from scripts.phase2_ledger import assert_p2_budget_and_clean, record_p2_stage

OUT_LOCAL = Path("results/phase2_stage6e_out")
REMOTE_SCRIPT = Path("scripts/colab_phase2_pressure_and_beclath.py")


def main() -> None:
    assert_p2_budget_and_clean()
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)

    print("Arming OS-level 26-minute systemd killswitch for Phase-2 Stage 6e...", flush=True)
    with ColabSessionGuard(
        session="sc-p2-6e",
        gpu="L4",
        fallback_gpus=("G4", "A100"),
        alloc_timeout_s=75,
        ttl_minutes=26,
    ) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        run_res = cb.exec_file(REMOTE_SCRIPT, timeout_s=1440, stream=True)
        if run_res.returncode != 0:
            raise RuntimeError(f"Phase-2 Stage 6e failed (rc={run_res.returncode})")
        local_tar = OUT_LOCAL / "p2_press_beclath_out.tar.gz"
        cb.download("/content/p2_press_beclath_out.tar.gz", local_tar)
        with tarfile.open(local_tar, "r:gz") as tf:
            tf.extractall(OUT_LOCAL, filter="data")

    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)
    res = json.loads((OUT_LOCAL / "phase2_stage6e_results.json").read_text())
    record_p2_stage(
        "Phase2_Stage6e_Mg2CoH6_Pressure_BeClathrates",
        "ok",
        {
            "mg2coh6_pressures": [
                {
                    "P_gpa": r["pressure_gpa"],
                    "bz_min_thz": r["bz_crystal_asr_min_thz"],
                    "a2f": r["a2f_summary"][:2],
                }
                for r in res["mg2coh6_pressure"]
            ],
            "be_clathrates": [
                {
                    "formula": r["formula"],
                    "gamma_min_thz": r.get("gamma_asr_min_opt_thz"),
                    "n_ef": r.get("n_ef_per_spin"),
                }
                for r in res["be_clathrates"]
            ],
        },
    )


if __name__ == "__main__":
    main()
