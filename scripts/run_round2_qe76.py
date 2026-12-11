"""Local failsafe runner for Round-2 Quantum ESPRESSO 7.6 DFT + PDOS."""

from __future__ import annotations

import tarfile
from pathlib import Path

from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary

R2_CIFS = Path("results/round2_gpu_out/relaxed_cifs")
OUT_LOCAL = Path("results/round2_qe76_out")
REMOTE_SCRIPT = Path("scripts/colab_round2_qe76.py")


def main() -> None:
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    tar_path = OUT_LOCAL / "r2_qe_work.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        for p in sorted(R2_CIFS.glob("*_relaxed.cif")):
            tf.add(p, arcname=p.name)

    print("Arming OS-level 20-minute systemd killswitch and starting Colab VM for Round-2 QE 7.6 DFT...", flush=True)
    with ColabSessionGuard(
        session="sc-round2-qe76",
        gpu="G4",
        fallback_gpus=("A100", "L4"),
        alloc_timeout_s=50,
        ttl_minutes=20,
    ) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        cb.upload(tar_path, "/content/r2_qe_work.tar.gz")
        u = cb.exec_code(
            "import tarfile, pathlib; p=pathlib.Path('/content/r2_qe_work'); p.mkdir(exist_ok=True); "
            "tarfile.open('/content/r2_qe_work.tar.gz').extractall(p); print('Unpacked CIFs:', len(list(p.glob('*.cif'))))"
        )
        print(u.stdout.strip(), flush=True)

        run_res = cb.exec_file(REMOTE_SCRIPT, timeout_s=1000)
        print(run_res.stdout, flush=True)
        if run_res.stderr:
            print("STDERR:", run_res.stderr[-1200:], flush=True)
        if run_res.returncode != 0:
            raise RuntimeError(f"Round-2 QE 7.6 failed (rc={run_res.returncode})")

        local_tar = OUT_LOCAL / "r2_qe_out.tar.gz"
        cb.download("/content/r2_qe_out.tar.gz", local_tar)
        with tarfile.open(local_tar, "r:gz") as tf:
            tf.extractall(OUT_LOCAL, filter="data")
        print(f"Downloaded Round-2 QE 7.6 DFT results to {OUT_LOCAL}", flush=True)

    print("--- Post-run failsafe check ---", flush=True)
    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)


if __name__ == "__main__":
    main()
