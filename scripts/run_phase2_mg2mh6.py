"""Local failsafe runner for Phase-2 Stage 6c (4 pure Mg2MH6 centrosymmetric Fm-3m QE 7.2 DFPT)."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary
from scripts.phase2_ledger import assert_p2_budget_and_clean, record_p2_stage

OUT_LOCAL = Path("results/phase2_mg2mh6_out")
REMOTE_SCRIPT = Path("scripts/colab_phase2_mg2mh6.py")


def main() -> None:
    assert_p2_budget_and_clean()
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)

    print("Arming OS-level 22-minute systemd killswitch for Phase-2 Stage 6c (4 Fm-3m Mg2MH6 QE 7.2 DFPT)...", flush=True)
    with ColabSessionGuard(
        session="sc-p2-mg2m",
        gpu="L4",
        fallback_gpus=("G4", "A100"),
        alloc_timeout_s=75,
        ttl_minutes=22,
    ) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        run_res = cb.exec_file(REMOTE_SCRIPT, timeout_s=1200, stream=True)
        if run_res.returncode != 0:
            raise RuntimeError(f"Phase-2 Stage 6c failed (rc={run_res.returncode})")
        local_tar = OUT_LOCAL / "p2_mg2m_out.tar.gz"
        cb.download("/content/p2_mg2m_out.tar.gz", local_tar)
        with tarfile.open(local_tar, "r:gz") as tf:
            tf.extractall(OUT_LOCAL, filter="data")

    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)
    res = json.loads((OUT_LOCAL / "phase2_mg2mh6_results.json").read_text())
    st = [r["formula"] for r in res["results"] if r.get("gamma_stable")]
    record_p2_stage("Phase2_Stage6c_Mg2MH6_DFPT", "ok", {"n_stable": len(st), "stable": st})


if __name__ == "__main__":
    main()
