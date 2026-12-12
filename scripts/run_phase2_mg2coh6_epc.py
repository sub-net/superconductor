"""Local failsafe runner for Phase-2 Stage 6d (Full-BZ QE 7.2 ab-initio EPC & magnetism on Mg2CoH6 & Mg2IrH6)."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary
from scripts.phase2_ledger import assert_p2_budget_and_clean, record_p2_stage

OUT_LOCAL = Path("results/phase2_coh6_irh6_epc_out")
REMOTE_SCRIPT = Path("scripts/colab_phase2_mg2coh6_epc.py")


def main() -> None:
    assert_p2_budget_and_clean()
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)

    print("Arming OS-level 24-minute systemd killswitch for Stage 6d (Mg2CoH6 & Mg2IrH6 full-BZ EPC)...", flush=True)
    with ColabSessionGuard(
        session="sc-p2-coh6",
        gpu="L4",
        fallback_gpus=("G4", "A100"),
        alloc_timeout_s=75,
        ttl_minutes=24,
    ) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        run_res = cb.exec_file(REMOTE_SCRIPT, timeout_s=1300, stream=True)
        if run_res.returncode != 0:
            raise RuntimeError(f"Phase-2 Stage 6d failed (rc={run_res.returncode})")
        local_tar = OUT_LOCAL / "p2_coh6_out.tar.gz"
        cb.download("/content/p2_coh6_out.tar.gz", local_tar)
        with tarfile.open(local_tar, "r:gz") as tf:
            tf.extractall(OUT_LOCAL, filter="data")

    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)
    res = json.loads((OUT_LOCAL / "phase2_coh6_irh6_epc.json").read_text())
    record_p2_stage("Phase2_Stage6d_Mg2CoH6_Mg2IrH6_FullBZ_EPC", "ok", {
        r["formula"]: {"nonmag": r["nonmagnetic"], "done": r["ph_done"], "bz_min": r["bz_crystal_asr_min_thz"], "a2f": r["a2f_summary"][:2]}
        for r in res["results"]
    })


if __name__ == "__main__":
    main()
