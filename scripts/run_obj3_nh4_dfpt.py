"""Local failsafe runner for Objective 3 (QE 7.6 vc-relax + Gamma DFPT on NH4SrB6C6 & NH4PbB6C6)."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary
from scripts.ledger import assert_budget_and_clean, record_stage

R3_CIFS = Path("results/round3_gpu_out/relaxed_cifs")
OUT_LOCAL = Path("results/obj3_nh4_dfpt_out")
REMOTE_SCRIPT = Path("scripts/colab_obj3_nh4_dfpt.py")


def main() -> None:
    assert_budget_and_clean()
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    tar_path = OUT_LOCAL / "obj3_work.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        for name in ("NH4SrB6C6_relaxed.cif", "NH4PbB6C6_relaxed.cif"):
            tf.add(R3_CIFS / name, arcname=name)

    print("Arming OS-level 25-minute systemd killswitch for Objective 3 (NH4SrB6C6 & NH4PbB6C6 DFPT)...", flush=True)
    with ColabSessionGuard(
        session="sc-obj3-nh4",
        gpu="G4",
        fallback_gpus=("A100", "L4"),
        alloc_timeout_s=50,
        ttl_minutes=25,
    ) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        cb.upload(tar_path, "/content/obj3_work.tar.gz")
        cb.exec_code(
            "import tarfile, pathlib; p=pathlib.Path('/content/obj3_work'); p.mkdir(exist_ok=True); "
            "tarfile.open('/content/obj3_work.tar.gz').extractall(p)"
        )
        run_res = cb.exec_file(REMOTE_SCRIPT, timeout_s=1300, stream=True)
        if run_res.returncode != 0:
            raise RuntimeError(f"Objective 3 failed (rc={run_res.returncode})")

        local_tar = OUT_LOCAL / "obj3_out.tar.gz"
        cb.download("/content/obj3_out.tar.gz", local_tar)
        with tarfile.open(local_tar, "r:gz") as tf:
            tf.extractall(OUT_LOCAL, filter="data")

    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)
    res = json.loads((OUT_LOCAL / "obj3_nh4_dfpt.json").read_text())
    record_stage("Objective3_NH4_DFPT", "ok", res)


if __name__ == "__main__":
    main()
