"""Local failsafe runner for full ab-initio Quantum ESPRESSO 7.6 DFPT on KB3C3."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary

OUT_LOCAL = Path("results/kb3c3_dfpt_out")
REMOTE_SCRIPT = Path("scripts/colab_kb3c3_dfpt.py")


def main() -> None:
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    print("Arming OS-level 20-minute systemd killswitch and starting Colab G4 for KB3C3 full DFPT...", flush=True)
    with ColabSessionGuard(
        session="sc-kb3c3-dfpt",
        gpu="G4",
        fallback_gpus=("A100", "L4"),
        alloc_timeout_s=50,
        ttl_minutes=20,
    ) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        run_res = cb.exec_file(REMOTE_SCRIPT, timeout_s=1000, stream=True)
        if run_res.returncode != 0:
            raise RuntimeError(f"KB3C3 DFPT failed (rc={run_res.returncode})")

        local_tar = OUT_LOCAL / "kb3c3_dfpt_out.tar.gz"
        cb.download("/content/kb3c3_dfpt_out.tar.gz", local_tar)
        with tarfile.open(local_tar, "r:gz") as tf:
            tf.extractall(OUT_LOCAL, filter="data")
        print(f"Downloaded KB3C3 DFPT results to {OUT_LOCAL}", flush=True)

    print("--- Post-run failsafe check ---", flush=True)
    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)
    print(json.dumps(json.loads((OUT_LOCAL / "kb3c3_dfpt_summary.json").read_text()), indent=2))


if __name__ == "__main__":
    main()
