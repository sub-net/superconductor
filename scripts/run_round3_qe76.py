"""Local failsafe runner for Round-3 QE 7.6 DFT + PDOS + real DFPT Gamma-point phonon verification."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary

R3_CIFS = Path("results/round3_gpu_out/relaxed_cifs")
OUT_LOCAL = Path("results/round3_qe76_out")
REMOTE_SCRIPT = Path("scripts/colab_round3_qe76.py")


def main() -> None:
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    tar_path = OUT_LOCAL / "r3_qe_work.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        for p in sorted(R3_CIFS.glob("*_relaxed.cif")):
            tf.add(p, arcname=p.name)

    print("Arming OS-level 20-minute systemd killswitch and starting Colab VM for Round-3 QE 7.6 DFT + DFPT-Gamma...", flush=True)
    with ColabSessionGuard(
        session="sc-round3-qe76",
        gpu="G4",
        fallback_gpus=("A100", "L4"),
        alloc_timeout_s=50,
        ttl_minutes=20,
    ) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        cb.upload(tar_path, "/content/r3_qe_work.tar.gz")
        u = cb.exec_code(
            "import tarfile, pathlib; p=pathlib.Path('/content/r3_qe_work'); p.mkdir(exist_ok=True); "
            "tarfile.open('/content/r3_qe_work.tar.gz').extractall(p); print('Unpacked CIFs:', len(list(p.glob('*.cif'))))"
        )
        print(u.stdout.strip(), flush=True)

        run_res = cb.exec_file(REMOTE_SCRIPT, timeout_s=1050, stream=True)
        if run_res.returncode != 0:
            raise RuntimeError(f"Round-3 QE 7.6 failed (rc={run_res.returncode})")

        local_tar = OUT_LOCAL / "r3_qe_out.tar.gz"
        cb.download("/content/r3_qe_out.tar.gz", local_tar)
        with tarfile.open(local_tar, "r:gz") as tf:
            tf.extractall(OUT_LOCAL, filter="data")
        print(f"Downloaded Round-3 QE 7.6 DFT + DFPT results to {OUT_LOCAL}", flush=True)

    print("--- Post-run failsafe check ---", flush=True)
    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)
    print(json.dumps(json.loads((OUT_LOCAL / "round3_dft_results.json").read_text()), indent=2))


if __name__ == "__main__":
    main()
