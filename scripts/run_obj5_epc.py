"""Local failsafe runner for Objective 5 (Uncalibrated QE 7.6 DFPT EPC on cubic InB2C8)."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary
from scripts.ledger import assert_budget_and_clean, record_stage

OUT_LOCAL = Path("results/obj5_epc_out")
REMOTE_SCRIPT = Path("scripts/colab_obj5_epc.py")


def main() -> None:
    assert_budget_and_clean()
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)

    print("Arming OS-level 22-minute systemd killswitch for Objective 5 (InB2C8 ab-initio EPC)...", flush=True)
    with ColabSessionGuard(
        session="sc-obj5-epc",
        gpu="G4",
        fallback_gpus=("A100", "L4"),
        alloc_timeout_s=50,
        ttl_minutes=24,
    ) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        run_res = cb.exec_file(REMOTE_SCRIPT, timeout_s=1250, stream=True)
        if run_res.returncode != 0:
            raise RuntimeError(f"Objective 5 EPC failed (rc={run_res.returncode})")

        local_tar = OUT_LOCAL / "obj5_out.tar.gz"
        cb.download("/content/obj5_out.tar.gz", local_tar)
        with tarfile.open(local_tar, "r:gz") as tf:
            tf.extractall(OUT_LOCAL, filter="data")

    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)
    res = json.loads((OUT_LOCAL / "obj5_epc_results.json").read_text())
    record_stage("Objective5_InB2C8_AbInitio_EPC", "ok", res)


if __name__ == "__main__":
    main()
