"""Local failsafe runner for Phase-3 Stage P3-5 (Novel PdPtH8 full 2x2x2 BZ EPC + DFT formation hulls)."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary
from scripts.phase3_ledger import assert_p3_budget_and_clean, record_p3_stage

OUT_LOCAL = Path("results/phase3_stage5_pdpth8_out")
REMOTE_SCRIPT = Path("scripts/colab_phase3_pdpth8_fullbz.py")


def main() -> None:
    assert_p3_budget_and_clean()
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)

    print("Arming OS-level 26-minute systemd killswitch for Phase-3 Stage P3-5 (Novel PdPtH8 Full-BZ EPC + Hull)...", flush=True)
    with ColabSessionGuard(
        session="sc-p3-5",
        gpu="L4",
        fallback_gpus=("G4", "A100"),
        alloc_timeout_s=75,
        ttl_minutes=26,
    ) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        run_res = cb.exec_file(REMOTE_SCRIPT, timeout_s=1440, stream=True)
        if run_res.returncode != 0:
            raise RuntimeError(f"Phase-3 Stage P3-5 failed (rc={run_res.returncode})")
        local_tar = OUT_LOCAL / "p3_pdpth8_out.tar.gz"
        cb.download("/content/p3_pdpth8_out.tar.gz", local_tar)
        with tarfile.open(local_tar, "r:gz") as tf:
            tf.extractall(OUT_LOCAL, filter="data")

    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)
    res = json.loads((OUT_LOCAL / "phase3_stage5_pdpth8.json").read_text())
    record_p3_stage(
        "Phase3_Stage5_PdPtH8_FullBZ_EPC_And_Hulls",
        "ok" if res.get("ph_done") else "partial",
        {
            "bz_min_thz": res.get("bz_crystal_asr_min_thz"),
            "hulls_mev_at": res.get("formation_enthalpy_mev_at"),
            "a2f": res.get("a2f_summary", [])[:2],
        },
    )


if __name__ == "__main__":
    main()
