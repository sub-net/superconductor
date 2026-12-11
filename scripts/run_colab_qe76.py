"""Local failsafe runner for Quantum ESPRESSO 7.6 DFT + PDOS + DFPT on Colab."""

from __future__ import annotations

import tarfile
from pathlib import Path

from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary

PREV_CIFS_1 = Path("results/colab_gpu_out/relaxed_cifs")
PREV_CIFS_2 = Path("results/colab_dft_out/relaxed_extra")
OUT_LOCAL = Path("results/qe76_out")
REMOTE_SCRIPT = Path("scripts/colab_qe76_dft.py")


def main() -> None:
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    tar_path = OUT_LOCAL / "qe76_work.tar.gz"

    with tarfile.open(tar_path, "w:gz") as tf:
        for folder in (PREV_CIFS_1, PREV_CIFS_2):
            if folder.exists():
                for p in sorted(folder.glob("*_relaxed.cif")):
                    tf.add(p, arcname=p.name)

    print("Arming OS-level 25-minute systemd killswitch and starting Colab VM for QE 7.6 DFT + DFPT...", flush=True)
    with ColabSessionGuard(
        session="sc-qe76",
        gpu="G4",
        fallback_gpus=("A100", "L4"),
        alloc_timeout_s=50,
        ttl_minutes=15,
    ) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        cb.upload(tar_path, "/content/qe76_work.tar.gz")
        u = cb.exec_code(
            "import tarfile, pathlib; p=pathlib.Path('/content/qe76_work'); p.mkdir(exist_ok=True); "
            "tarfile.open('/content/qe76_work.tar.gz').extractall(p); print('Unpacked CIFs:', len(list(p.glob('*.cif'))))"
        )
        print(u.stdout.strip(), flush=True)

        run_res = cb.exec_file(REMOTE_SCRIPT, timeout_s=720)
        print(run_res.stdout, flush=True)
        if run_res.stderr:
            print("STDERR:", run_res.stderr[-1500:], flush=True)
        if run_res.returncode != 0:
            raise RuntimeError(f"QE 7.6 remote script failed (rc={run_res.returncode})")

        local_tar = OUT_LOCAL / "qe76_out.tar.gz"
        cb.download("/content/qe76_out.tar.gz", local_tar)
        with tarfile.open(local_tar, "r:gz") as tf:
            tf.extractall(OUT_LOCAL, filter="data")
        print(f"Downloaded QE 7.6 DFT/DFPT results to {OUT_LOCAL}", flush=True)

    print("--- Post-run failsafe check ---", flush=True)
    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)


if __name__ == "__main__":
    main()
