"""Local failsafe runner for Round-5 QE 7.6 DFT + PDOS on top 6 MACE-stable B-C-N & XB12 winners."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary
from scripts.ledger import assert_budget_and_clean, record_stage

R5_CIFS = Path("results/round5_gpu_out/relaxed_cifs")
OUT_LOCAL = Path("results/round5_dft_out")
REMOTE_SCRIPT = Path("scripts/colab_round5_dft.py")
TARGETS = ["SrB4C5N", "KB3C6N", "PbB4C5N", "CsB12", "TlB12", "InB12"]


def main() -> None:
    assert_budget_and_clean()
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    tar_path = OUT_LOCAL / "r5_dft_work.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        for f in TARGETS:
            p = R5_CIFS / f"{f}_relaxed.cif"
            if p.exists():
                tf.add(p, arcname=p.name)

    with ColabSessionGuard(
        session="sc-r5-dft",
        gpu="L4",
        fallback_gpus=("T4", "G4", "A100"),
        alloc_timeout_s=60,
        ttl_minutes=18,
    ) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        cb.upload(tar_path, "/content/r5_dft_work.tar.gz")
        res = cb.exec_file(REMOTE_SCRIPT, timeout_s=900, stream=True)
        if res.returncode != 0:
            raise RuntimeError(f"Round-5 DFT failed (rc={res.returncode})")
        local_tar = OUT_LOCAL / "r5_dft_out.tar.gz"
        cb.download("/content/r5_dft_out.tar.gz", local_tar)
        with tarfile.open(local_tar, "r:gz") as tf:
            tf.extractall(OUT_LOCAL, filter="data")

    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)
    data = json.loads((OUT_LOCAL / "round5_dft_results.json").read_text())
    record_stage("Objective6b_Round5_DFT", "ok", {"n_ok": sum(1 for r in data["results"] if r.get("status") == "ok")})


if __name__ == "__main__":
    main()
