"""Local failsafe runner for Round-5 GPU screen (18 B-C-N clathrates & XB12 superatoms)."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary
from scripts.export_round5_batch import export_round5
from scripts.ledger import assert_budget_and_clean, record_stage

BATCH_DIR = Path("results/round5_batch")
OUT_DIR = Path("results/round5_gpu_out")
REMOTE_SCRIPT = Path("scripts/colab_round2_gpu.py")


def main() -> None:
    assert_budget_and_clean()
    export_round5()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tar_path = BATCH_DIR / "r5_batch.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        for p in sorted(BATCH_DIR.iterdir()):
            if p.suffix in (".cif", ".json"):
                tf.add(p, arcname=p.name)

    print("Arming OS-level 20-minute systemd killswitch for Round-5 GPU (18 B-C-N + XB12)...", flush=True)
    with ColabSessionGuard(
        session="sc-round5-gpu",
        gpu="G4",
        fallback_gpus=("A100", "L4"),
        alloc_timeout_s=50,
        ttl_minutes=20,
    ) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        cb.upload(tar_path, "/content/r2_batch.tar.gz")
        cb.exec_code(
            "import tarfile, pathlib; p=pathlib.Path('/content/r2_work'); p.mkdir(exist_ok=True); "
            "tarfile.open('/content/r2_batch.tar.gz').extractall(p)"
        )
        run_res = cb.exec_file(REMOTE_SCRIPT, timeout_s=900, stream=True)
        if run_res.returncode != 0:
            raise RuntimeError(f"Round-5 GPU failed (rc={run_res.returncode})")

        local_tar = OUT_DIR / "r5_out.tar.gz"
        cb.download("/content/r2_out.tar.gz", local_tar)
        with tarfile.open(local_tar, "r:gz") as tf:
            tf.extractall(OUT_DIR, filter="data")

    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)
    res = json.loads((OUT_DIR / "round2_gpu_results.json").read_text())
    st = [r["formula"] for r in res["results"] if r.get("dynamically_stable")]
    record_stage("Objective6_Round5_GPU", "ok", {"n_stable": len(st), "stable_formulas": st})


if __name__ == "__main__":
    main()
