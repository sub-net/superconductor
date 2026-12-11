"""Local orchestrator: exports CIF batch, runs MACE-MP-0 + phonopy on Colab G4 with failsafe,
and downloads all relaxed CIFs + phonon results before shutting down the VM.
"""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary
from scripts.export_colab_batch import export_batch

BATCH_DIR = Path("results/colab_batch")
OUT_DIR = Path("results/colab_gpu_out")
REMOTE_SCRIPT = Path("scripts/colab_gpu_screen.py")


def main() -> None:
    export_batch(BATCH_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Bundle CIFs + manifest into a single tar.gz for instant upload
    tar_path = BATCH_DIR / "batch.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        for p in sorted(BATCH_DIR.iterdir()):
            if p.suffix in (".cif", ".json"):
                tf.add(p, arcname=p.name)

    print("Arming OS-level 25-minute systemd killswitch and starting Colab GPU (G4 -> A100 -> L4)...", flush=True)
    with ColabSessionGuard(
        session="sc-discover-g4",
        gpu="G4",
        fallback_gpus=("A100", "L4"),
        alloc_timeout_s=50,
        ttl_minutes=25,
    ) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch timer: {cb.timer_unit})", flush=True)
        # Verify GPU hardware immediately
        hw = cb.exec_code("!nvidia-smi --query-gpu=name,memory.total --format=csv,noheader")
        print("Remote GPU:", hw.stdout.strip(), flush=True)

        # Upload bundle and unpack
        cb.upload(tar_path, "/content/batch.tar.gz")
        unpack = cb.exec_code(
            "import tarfile, pathlib; p=pathlib.Path('/content/sc_work'); p.mkdir(exist_ok=True); "
            "tarfile.open('/content/batch.tar.gz').extractall(p); print('Unpacked:', len(list(p.iterdir())))"
        )
        print(unpack.stdout.strip(), flush=True)

        # Run GPU MACE-MP-0 + phonopy + Quantum ESPRESSO DFT validation script
        print("Running MACE-MP-0 relaxation + phonopy 2x2x2 + QE DFT on G4...", flush=True)
        run_res = cb.exec_file(REMOTE_SCRIPT, timeout_s=1300)
        print(run_res.stdout, flush=True)
        if run_res.stderr:
            print("STDERR:", run_res.stderr[-2000:], flush=True)
        if run_res.returncode != 0:
            raise RuntimeError(f"Remote GPU script exited with code {run_res.returncode}")

        # Bundle relaxed CIFs + JSON and download
        pack = cb.exec_code(
            "import tarfile, pathlib\n"
            "with tarfile.open('/content/sc_out.tar.gz', 'w:gz') as tf:\n"
            "    for p in pathlib.Path('/content/sc_out').rglob('*'):\n"
            "        if p.is_file(): tf.add(p, arcname=p.relative_to('/content/sc_out'))\n"
            "print('Packed sc_out.tar.gz')\n"
        )
        print(pack.stdout.strip(), flush=True)
        local_tar = OUT_DIR / "sc_out.tar.gz"
        cb.download("/content/sc_out.tar.gz", local_tar)
        with tarfile.open(local_tar, "r:gz") as tf:
            tf.extractall(OUT_DIR)
        print(f"Downloaded and extracted GPU results to {OUT_DIR}", flush=True)

    # Verify clean shutdown
    print("--- Post-run failsafe check ---", flush=True)
    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)

    data = json.loads((OUT_DIR / "gpu_screen_results.json").read_text())
    stable = [r for r in data["results"] if r.get("dynamically_stable")]
    print(f"\nSummary: {len(stable)}/{len(data['results'])} crystals dynamically stable under MACE-MP-0 + phonopy!")


if __name__ == "__main__":
    main()
