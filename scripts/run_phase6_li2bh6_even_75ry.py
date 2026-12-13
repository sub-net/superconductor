"""Local failsafe runner for Phase-6 Stage P6-2b (75 Ry Even-Grid Explicit-X Li2BH6 Audit)."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary
from scripts.phase6_ledger import assert_p6_budget_and_clean, record_p6_stage

OUT_LOCAL = Path("results/phase6_stage2b_li2bh6_out")
REMOTE_SCRIPT = Path("scripts/colab_phase6_li2bh6_even_75ry.py")


def main() -> None:
    assert_p6_budget_and_clean()
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)

    print("Arming OS-level 28-minute systemd killswitch for Phase-6 Stage P6-2b (75 Ry Even-Grid Li2BH6)...", flush=True)
    with ColabSessionGuard(
        session="sc-p6-2b",
        gpu="L4",
        fallback_gpus=("CPU_HIGHMEM", "G4"),
        alloc_timeout_s=75,
        ttl_minutes=28,
    ) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        run_res = cb.exec_file(REMOTE_SCRIPT, timeout_s=1560, stream=True)
        if run_res.returncode != 0:
            raise RuntimeError(f"Phase-6 Stage P6-2b failed (rc={run_res.returncode})")
        local_tar = OUT_LOCAL / "p6_stage2b_out.tar.gz"
        cb.download("/content/p6_stage2b_out.tar.gz", local_tar)
        with tarfile.open(local_tar, "r:gz") as tf:
            tf.extractall(OUT_LOCAL, filter="data")

    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)
    res = json.loads((OUT_LOCAL / "phase6_stage2b_li2bh6_even.json").read_text())
    record_p6_stage("Phase6_Stage2b_75Ry_EvenGrid_Li2BH6", "ok", {"n_pressures": len(res["li2bh6_even_75ry"])})


if __name__ == "__main__":
    main()
