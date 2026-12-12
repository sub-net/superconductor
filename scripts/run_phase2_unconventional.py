"""Local failsafe runner for Phase-2 Stage 5 (Frontier B: Strained Thin-Film Nickelate & Hg-Cuprate PBE+U)."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary
from scripts.phase2_ledger import assert_p2_budget_and_clean, record_p2_stage

OUT_LOCAL = Path("results/phase2_unconventional_out")
REMOTE_SCRIPT = Path("scripts/colab_phase2_unconventional.py")


def main() -> None:
    assert_p2_budget_and_clean()
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)

    print("Arming OS-level 24-minute systemd killswitch for Phase-2 Stage 5 (Frontier B: Strained PBE+U)...", flush=True)
    with ColabSessionGuard(
        session="sc-p2-unconv",
        gpu="L4",
        fallback_gpus=("G4", "A100"),
        alloc_timeout_s=75,
        ttl_minutes=24,
    ) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        run_res = cb.exec_file(REMOTE_SCRIPT, timeout_s=1300, stream=True)
        if run_res.returncode != 0:
            raise RuntimeError(f"Phase-2 Stage 5 Unconventional failed (rc={run_res.returncode})")
        local_tar = OUT_LOCAL / "p2_unconv_out.tar.gz"
        cb.download("/content/p2_unconv_out.tar.gz", local_tar)
        with tarfile.open(local_tar, "r:gz") as tf:
            tf.extractall(OUT_LOCAL, filter="data")

    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)
    res = json.loads((OUT_LOCAL / "phase2_unconventional_results.json").read_text())
    record_p2_stage("Phase2_Stage5_Unconventional_PBEU", "ok", {"n_ok": sum(1 for r in res["results"] if r.get("status") == "ok")})


if __name__ == "__main__":
    main()
