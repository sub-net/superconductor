"""Local failsafe runner for Phase-3 Stage P3-2b (4 Group-10/11 ordered cubic Pm-3m M1M2H8 alloys)."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary
from scripts.phase3_ledger import assert_p3_budget_and_clean, record_p3_stage

OUT_LOCAL = Path("results/phase3_stage2b_out")
REMOTE_SCRIPT = Path("scripts/colab_phase3_group10_m1m2h8.py")


def main() -> None:
    assert_p3_budget_and_clean()
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)

    print("Arming OS-level 24-minute systemd killswitch for Phase-3 Stage P3-2b (Group-10/11 M1M2H8)...", flush=True)
    with ColabSessionGuard(
        session="sc-p3-2b",
        gpu="L4",
        fallback_gpus=("G4", "A100"),
        alloc_timeout_s=75,
        ttl_minutes=24,
    ) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        run_res = cb.exec_file(REMOTE_SCRIPT, timeout_s=1320, stream=True)
        if run_res.returncode != 0:
            raise RuntimeError(f"Phase-3 Stage P3-2b failed (rc={run_res.returncode})")
        local_tar = OUT_LOCAL / "p3_g10_out.tar.gz"
        cb.download("/content/p3_g10_out.tar.gz", local_tar)
        with tarfile.open(local_tar, "r:gz") as tf:
            tf.extractall(OUT_LOCAL, filter="data")

    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)
    res = json.loads((OUT_LOCAL / "phase3_stage2b_group10_m1m2h8.json").read_text())
    record_p3_stage(
        "Phase3_Stage2b_Group10_11_M1M2H8",
        "ok",
        {
            "systems": [
                {
                    "formula": r["formula"],
                    "n_ef_at": r.get("n_ef_per_atom_per_spin"),
                    "h_pct": r.get("h_pdos_pct"),
                    "g_min": r.get("gamma_asr_min_opt_thz"),
                    "r_min": r.get("r_point_min_thz"),
                }
                for r in res["results"]
            ]
        },
    )


if __name__ == "__main__":
    main()
