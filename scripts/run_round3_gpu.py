"""Local failsafe runner for Round-3 GPU screen (26 Fm-3m XB2C8, XB3C7, NH4+/PH4+ clathrates)."""

from __future__ import annotations

import tarfile
from pathlib import Path

from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary
from scripts.export_round3_batch import export_round3

BATCH_DIR = Path("results/round3_batch")
OUT_DIR = Path("results/round3_gpu_out")
REMOTE_SCRIPT = Path("scripts/colab_round2_gpu.py")  # Reuses identical MACE-MP-0 + 2x2x2 phonopy engine!


def main() -> None:
    export_round3()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tar_path = BATCH_DIR / "r3_batch.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        for p in sorted(BATCH_DIR.iterdir()):
            if p.suffix in (".cif", ".json"):
                tf.add(p, arcname=p.name)

    print("Arming OS-level 20-minute systemd killswitch and starting Colab GPU for Round-3 (26 crystals)...", flush=True)
    with ColabSessionGuard(
        session="sc-round3-gpu",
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
            raise RuntimeError(f"Round-3 GPU script failed (rc={run_res.returncode})")

        local_tar = OUT_DIR / "r3_out.tar.gz"
        cb.download("/content/r2_out.tar.gz", local_tar)
        with tarfile.open(local_tar, "r:gz") as tf:
            tf.extractall(OUT_DIR, filter="data")
        print(f"Downloaded Round-3 GPU outputs to {OUT_DIR}", flush=True)

    print("--- Post-run failsafe check ---", flush=True)
    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)


if __name__ == "__main__":
    main()
