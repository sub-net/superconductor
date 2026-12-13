"""Local failsafe runner for Phase-3 Stage P3-4 (Extreme Nickelate Strain + Cuprate In-Plane J_parallel)."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary
from scripts.phase3_ledger import assert_p3_budget_and_clean, record_p3_stage

OUT_LOCAL = Path("results/phase3_stage4_out")
REMOTE_SCRIPT = Path("scripts/colab_phase3_frontier_b_extreme.py")


def main() -> None:
    assert_p3_budget_and_clean()
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)

    print("Arming OS-level 24-minute systemd killswitch for Phase-3 Stage P3-4 (Frontier B Extreme Strain)...", flush=True)
    with ColabSessionGuard(
        session="sc-p3-4",
        gpu="L4",
        fallback_gpus=("G4", "A100"),
        alloc_timeout_s=75,
        ttl_minutes=24,
    ) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        run_res = cb.exec_file(REMOTE_SCRIPT, timeout_s=1320, stream=True)
        if run_res.returncode != 0:
            raise RuntimeError(f"Phase-3 Stage P3-4 failed (rc={run_res.returncode})")
        local_tar = OUT_LOCAL / "p3_frontier_b_out.tar.gz"
        cb.download("/content/p3_frontier_b_out.tar.gz", local_tar)
        with tarfile.open(local_tar, "r:gz") as tf:
            tf.extractall(OUT_LOCAL, filter="data")

    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)
    res = json.loads((OUT_LOCAL / "phase3_stage4_frontier_b.json").read_text())
    record_p3_stage(
        "Phase3_Stage4_Extreme_Nickelate_And_Cuprate_Jpar",
        "ok",
        {
            "n_ok": sum(1 for r in res["results"] if r.get("status") == "ok"),
            "highlights": [
                {"formula": r["formula"], "j_mev": r.get("j_est_mev"), "mag": r.get("mag_per_m_afm_ub"), "n_ef": r.get("n_ef_cell_per_spin")}
                for r in res["results"]
                if r.get("status") == "ok"
            ],
        },
    )


if __name__ == "__main__":
    main()
