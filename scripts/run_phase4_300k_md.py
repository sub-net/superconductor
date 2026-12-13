"""Local failsafe runner for Phase-4 Stage P4-6b (GPU MACE-MP-0 300 K NVT MD on Phase-4 winners)."""

from __future__ import annotations

import json
from pathlib import Path

from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary
from scripts.phase4_ledger import assert_p4_budget_and_clean, record_p4_stage

OUT_LOCAL = Path("results/phase4_stage6b_md_out")
REMOTE_SCRIPT = Path("scripts/colab_phase4_300k_md.py")


def main() -> None:
    assert_p4_budget_and_clean()
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)

    print("Arming OS-level 20-minute systemd killswitch for Phase-4 Stage P4-6b (300 K MACE MD)...", flush=True)
    with ColabSessionGuard(
        session="sc-p4-6b-md2",
        gpu="T4",
        fallback_gpus=("L4", "G4", "A100"),
        alloc_timeout_s=90,
        ttl_minutes=20,
    ) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        run_res = cb.exec_file(REMOTE_SCRIPT, timeout_s=1080, stream=True)
        if run_res.returncode != 0:
            raise RuntimeError(f"Phase-4 Stage P4-6b MD failed (rc={run_res.returncode})")
        cb.download("/content/phase4_stage6b_300k_md.json", OUT_LOCAL / "phase4_stage6b_300k_md.json")

    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)
    res = json.loads((OUT_LOCAL / "phase4_stage6b_300k_md.json").read_text())
    record_p4_stage(
        "Phase4_Stage6b_300K_Thermal_MD",
        "ok",
        {
            "systems": [
                {"formula": r["formula"], "rmsd_a": r["rmsd_total_a"], "host_rmsd_a": r["rmsd_host_a"], "intact": r["intact_300k"]}
                for r in res["results"]
            ]
        },
    )


if __name__ == "__main__":
    main()
