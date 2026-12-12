"""Local failsafe runner for Phase-2 Stage 6f (Symmetrized R3m PbB3C7 full-BZ QE 7.2 EPC)."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary
from scripts.phase2_ledger import assert_p2_budget_and_clean, record_p2_stage

OUT_LOCAL = Path("results/phase2_pbb3c7_fullbz_out")
REMOTE_SCRIPT = Path("scripts/colab_phase2_pbb3c7_fullbz.py")


def main() -> None:
    assert_p2_budget_and_clean()
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)

    print("Arming OS-level 26-minute systemd killswitch for Phase-2 Stage 6f (R3m PbB3C7 full-BZ EPC)...", flush=True)
    with ColabSessionGuard(
        session="sc-p2-pbb3c7",
        gpu="L4",
        fallback_gpus=("G4", "A100"),
        alloc_timeout_s=75,
        ttl_minutes=26,
    ) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        run_res = cb.exec_file(REMOTE_SCRIPT, timeout_s=1440, stream=True)
        if run_res.returncode != 0:
            raise RuntimeError(f"Phase-2 Stage 6f PbB3C7 failed (rc={run_res.returncode})")
        local_tar = OUT_LOCAL / "p2_pbb3c7_fullbz_out.tar.gz"
        cb.download("/content/p2_pbb3c7_fullbz_out.tar.gz", local_tar)
        with tarfile.open(local_tar, "r:gz") as tf:
            tf.extractall(OUT_LOCAL, filter="data")

    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)
    res = json.loads((OUT_LOCAL / "phase2_pbb3c7_fullbz.json").read_text())
    record_p2_stage(
        "Phase2_Stage6f_PbB3C7_FullBZ_EPC",
        "ok" if res.get("ph_done") else "partial",
        {
            "n_sym_ops": res.get("n_sym_ops"),
            "n_q_irred": res.get("n_q_irred"),
            "bz_min_thz": res.get("bz_crystal_asr_min_thz"),
            "a2f": res.get("a2f_summary", [])[:2],
        },
    )


if __name__ == "__main__":
    main()
