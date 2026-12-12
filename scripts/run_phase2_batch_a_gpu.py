"""Local failsafe runner for Phase-2 Batch A GPU screen (40 ambient-pressure hydrides & Be cages)."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary
from scripts.export_phase2_batch_a import export_phase2_batch_a
from scripts.phase2_ledger import assert_p2_budget_and_clean, record_p2_stage

BATCH_DIR = Path("results/phase2_batch_a")
OUT_DIR = Path("results/phase2_batch_a_gpu_out")
REMOTE_SCRIPT = Path("scripts/colab_round2_gpu.py")


def main() -> None:
    assert_p2_budget_and_clean()
    export_phase2_batch_a()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tar_path = BATCH_DIR / "p2a_batch.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        for p in sorted(BATCH_DIR.iterdir()):
            if p.suffix in (".cif", ".json"):
                tf.add(p, arcname=p.name)

    print("Arming OS-level 20-minute systemd killswitch for Phase-2 Batch A GPU (40 hydrides/Be-cages)...", flush=True)
    with ColabSessionGuard(
        session="sc-p2a-gpu",
        gpu="L4",
        fallback_gpus=("T4", "G4", "A100"),
        alloc_timeout_s=50,
        ttl_minutes=20,
    ) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        cb.upload(tar_path, "/content/r2_batch.tar.gz")
        run_res = cb.exec_file(REMOTE_SCRIPT, timeout_s=950, stream=True)
        if run_res.returncode != 0:
            raise RuntimeError(f"Phase-2 Batch A GPU failed (rc={run_res.returncode})")

        local_tar = OUT_DIR / "p2a_out.tar.gz"
        cb.download("/content/r2_out.tar.gz", local_tar)
        with tarfile.open(local_tar, "r:gz") as tf:
            tf.extractall(OUT_DIR, filter="data")

    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)
    res = json.loads((OUT_DIR / "round2_gpu_results.json").read_text())
    st = [r["formula"] for r in res["results"] if r.get("dynamically_stable")]
    record_p2_stage("Phase2_BatchA_GPU_40Hydrides", "ok", {"n_total": len(res["results"]), "n_stable": len(st), "stable": st})


if __name__ == "__main__":
    main()
