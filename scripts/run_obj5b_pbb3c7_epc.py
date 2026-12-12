"""Local failsafe runner for Objective 5b (Uncalibrated QE 7.2 DFPT EPC on novel winner PbB3C7)."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary
from scripts.ledger import assert_budget_and_clean, record_stage

OUT_LOCAL = Path("results/obj5b_pbb3c7_epc_out")
REMOTE_SCRIPT = Path("scripts/colab_obj5b_pbb3c7_epc.py")


def main() -> None:
    assert_budget_and_clean()
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)

    print("Arming OS-level 24-minute systemd killswitch for Objective 5b (PbB3C7 ab-initio EPC)...", flush=True)
    with ColabSessionGuard(
        session="sc-obj5b-pb",
        gpu="G4",
        fallback_gpus=("L4", "A100", "T4"),
        alloc_timeout_s=70,
        ttl_minutes=24,
    ) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        run_res = cb.exec_file(REMOTE_SCRIPT, timeout_s=1300, stream=True)
        if run_res.returncode != 0:
            raise RuntimeError(f"Objective 5b PbB3C7 EPC failed (rc={run_res.returncode})")
        local_tar = OUT_LOCAL / "obj5b_out.tar.gz"
        cb.download("/content/obj5b_out.tar.gz", local_tar)
        with tarfile.open(local_tar, "r:gz") as tf:
            tf.extractall(OUT_LOCAL, filter="data")

    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)
    res = json.loads((OUT_LOCAL / "obj5b_pbb3c7_epc.json").read_text())
    record_stage("Objective5b_PbB3C7_AbInitio_EPC", "ok", {"ph_done": res["ph_done"], "epc": res["qpoint_epc_by_sigma"][:5]})


if __name__ == "__main__":
    main()
