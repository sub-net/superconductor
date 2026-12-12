"""Local failsafe runner for Round-4a GPU screen (16 zero-B-B-bond XYB4C16 clathrates)."""

from __future__ import annotations

import tarfile
from pathlib import Path

from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary
from scripts.export_round4_batch import export_round4

BATCH_DIR = Path("results/round4_batch")
OUT_DIR = Path("results/round4_gpu_out")
REMOTE_SCRIPT = Path("scripts/colab_round2_gpu.py")


def main() -> None:
    export_round4()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tar_path = BATCH_DIR / "r4_batch.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        for p in sorted(BATCH_DIR.iterdir()):
            if p.suffix in (".cif", ".json"):
                tf.add(p, arcname=p.name)

    print("Arming OS-level 20-minute systemd killswitch and starting Colab GPU for Round-4a (16 XYB4C16)...", flush=True)
    with ColabSessionGuard(
        session="sc-round4-gpu",
        gpu="G4",
        fallback_gpus=("A100", "L4"),
        alloc_timeout_s=50,
        ttl_minutes=20,
    ) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        cb.upload(tar_path, "/content/r2_batch.tar.gz")
        u = cb.exec_code(
            "import tarfile, pathlib; p=pathlib.Path('/content/r2_work'); p.mkdir(exist_ok=True); "
            "tarfile.open('/content/r2_batch.tar.gz').extractall(p); print('Unpacked:', len(list(p.iterdir())))"
        )
        print(u.stdout.strip(), flush=True)

        run_res = cb.exec_file(REMOTE_SCRIPT, timeout_s=900, stream=True)
        if run_res.returncode != 0:
            raise RuntimeError(f"Round-4a GPU script failed (rc={run_res.returncode})")

        local_tar = OUT_DIR / "r4_out.tar.gz"
        cb.download("/content/r2_out.tar.gz", local_tar)
        with tarfile.open(local_tar, "r:gz") as tf:
            tf.extractall(OUT_DIR, filter="data")
        print(f"Downloaded Round-4a GPU outputs to {OUT_DIR}", flush=True)

    print("--- Post-run failsafe check ---", flush=True)
    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)


if __name__ == "__main__":
    main()
