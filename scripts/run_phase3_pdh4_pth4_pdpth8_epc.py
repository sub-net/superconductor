"""Local failsafe runner for Phase-3 Stage P3-3 (Full-BZ QE 7.2 EPC on PdH4, PtH4, and novel PdPtH8)."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary
from scripts.phase3_ledger import assert_p3_budget_and_clean, record_p3_stage

OUT_LOCAL = Path("results/phase3_stage3_epc_out")
REMOTE_SCRIPT = Path("scripts/colab_phase3_pdh4_pth4_pdpth8_epc.py")


def main() -> None:
    assert_p3_budget_and_clean()
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)

    print("Arming OS-level 26-minute systemd killswitch for Phase-3 Stage P3-3 (PdH4/PtH4/PdPtH8 Full-BZ EPC)...", flush=True)
    with ColabSessionGuard(
        session="sc-p3-3",
        gpu="L4",
        fallback_gpus=("G4", "A100"),
        alloc_timeout_s=75,
        ttl_minutes=26,
    ) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        run_res = cb.exec_file(REMOTE_SCRIPT, timeout_s=1440, stream=True)
        if run_res.returncode != 0:
            raise RuntimeError(f"Phase-3 Stage P3-3 failed (rc={run_res.returncode})")
        local_tar = OUT_LOCAL / "p3_epc_out.tar.gz"
        cb.download("/content/p3_epc_out.tar.gz", local_tar)
        with tarfile.open(local_tar, "r:gz") as tf:
            tf.extractall(OUT_LOCAL, filter="data")

    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)
    res = json.loads((OUT_LOCAL / "phase3_stage3_epc.json").read_text())
    record_p3_stage(
        "Phase3_Stage3_PdH4_PtH4_PdPtH8_FullBZ_EPC",
        "ok",
        {
            "systems": [
                {
                    "formula": r["formula"],
                    "bz_min_thz": r.get("bz_crystal_asr_min_thz"),
                    "a2f": r.get("a2f_summary", [])[:2],
                }
                for r in res["results"]
            ]
        },
    )


if __name__ == "__main__":
    main()
