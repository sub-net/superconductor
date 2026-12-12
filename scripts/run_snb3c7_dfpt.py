"""Local failsafe runner for dedicated QE 7.6 DFPT Gamma-point check on SnB3C7 and PbB3C7."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary

from scripts.ledger import assert_budget_and_clean, record_stage

OUT_LOCAL = Path("results/round4_dfpt_out")
REMOTE_SCRIPT = Path("scripts/colab_snb3c7_dfpt.py")


def main() -> None:
    assert_budget_and_clean()
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    tar_path = OUT_LOCAL / "r4_dfpt_work.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(OUT_LOCAL / "SnB3C7/scf_ph.in", arcname="SnB3C7_scf_ph.in")
        tf.add(OUT_LOCAL / "PbB3C7/scf_ph.in", arcname="PbB3C7_scf_ph.in")

    print("Arming OS-level 25-minute systemd killswitch for Objective 1 (SnB3C7 & PbB3C7 33/33 DFPT)...", flush=True)
    with ColabSessionGuard(
        session="sc-r4-dfpt",
        gpu="G4",
        fallback_gpus=("A100", "L4"),
        alloc_timeout_s=50,
        ttl_minutes=25,
    ) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        cb.upload(tar_path, "/content/r4_dfpt_work.tar.gz")
        u = cb.exec_code(
            "import tarfile, pathlib; p=pathlib.Path('/content/r4_dfpt_work'); p.mkdir(exist_ok=True); "
            "tarfile.open('/content/r4_dfpt_work.tar.gz').extractall(p); print('Unpacked:', list(p.iterdir()))"
        )
        print(u.stdout.strip(), flush=True)

        run_res = cb.exec_file(REMOTE_SCRIPT, timeout_s=1350, stream=True)
        if run_res.returncode != 0:
            raise RuntimeError(f"SnB3C7/PbB3C7 DFPT failed (rc={run_res.returncode})")

        local_tar = OUT_LOCAL / "r4_dfpt_out.tar.gz"
        cb.download("/content/r4_dfpt_out.tar.gz", local_tar)
        with tarfile.open(local_tar, "r:gz") as tf:
            tf.extractall(OUT_LOCAL, filter="data")
        print(f"Downloaded DFPT outputs to {OUT_LOCAL}", flush=True)

    print("--- Post-run failsafe check ---", flush=True)
    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)
    res = json.loads((OUT_LOCAL / "snb3c7_pbb3c7_dfpt.json").read_text())
    record_stage("Objective1_SnB3C7_PbB3C7_DFPT", "ok", res)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
