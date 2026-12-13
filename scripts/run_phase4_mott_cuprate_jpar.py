"""Local failsafe runner for Phase-4 Stage P4-4 (True Mott-Gap In-Plane Cuprate J_parallel vs Strain)."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary
from scripts.phase4_ledger import assert_p4_budget_and_clean, record_p4_stage

OUT_LOCAL = Path("results/phase4_stage4_out")
REMOTE_SCRIPT = Path("scripts/colab_phase4_mott_cuprate_jpar.py")


def main() -> None:
    assert_p4_budget_and_clean()
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)

    print("Arming OS-level 20-minute systemd killswitch for Phase-4 Stage P4-4 (Mott Cuprate J_par)...", flush=True)
    with ColabSessionGuard(
        session="sc-p4-4",
        gpu="L4",
        fallback_gpus=("G4",),
        alloc_timeout_s=90,
        ttl_minutes=20,
    ) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        run_res = cb.exec_file(REMOTE_SCRIPT, timeout_s=1080, stream=True)
        if run_res.returncode != 0:
            raise RuntimeError(f"Phase-4 Stage P4-4 failed (rc={run_res.returncode})")
        local_tar = OUT_LOCAL / "p4_cuprate_jpar_out.tar.gz"
        cb.download("/content/p4_cuprate_jpar_out.tar.gz", local_tar)
        with tarfile.open(local_tar, "r:gz") as tf:
            tf.extractall(OUT_LOCAL, filter="data")

    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)
    res = json.loads((OUT_LOCAL / "phase4_stage4_mott_cuprate_jpar.json").read_text())
    record_p4_stage(
        "Phase4_Stage4_Mott_Cuprate_Jpar_Strain",
        "ok",
        {
            "systems": [
                {"formula": r["formula"], "j_par_mev": r.get("j_par_mev"), "gap_ev": r.get("mott_gap_afm_ev"), "mag_ub": r.get("mag_per_cu_afm_ub")}
                for r in res["results"]
                if r.get("status") == "ok"
            ]
        },
    )


if __name__ == "__main__":
    main()
