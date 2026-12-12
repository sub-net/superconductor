"""Local failsafe runner to finish q=3 (X-point) of InB2C8 and run q2r.x + matdyn.x (la2F=.true.)."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary
from scripts.ledger import assert_budget_and_clean, record_stage

OUT_LOCAL = Path("results/obj5_epc_out")
REMOTE_SCRIPT = Path("scripts/colab_obj5_q3_finish.py")


def main() -> None:
    assert_budget_and_clean()
    in_dir = OUT_LOCAL / "InB2C8"
    q12_tar = OUT_LOCAL / "obj5_q12.tar.gz"
    with tarfile.open(q12_tar, "w:gz") as tf:
        for fn in ("InB2C8.dyn0", "InB2C8.dyn1", "InB2C8.dyn2"):
            tf.add(in_dir / fn, arcname=fn)
        for p in sorted((in_dir / "elph_dir").glob("*")):
            tf.add(p, arcname=f"elph_dir/{p.name}")

    print("Arming OS-level 18-minute systemd killswitch for Objective 5 q=3 finish (InB2C8 X-point + matdyn a2F)...", flush=True)
    with ColabSessionGuard(
        session="sc-obj5-q3",
        gpu="L4",
        fallback_gpus=("T4", "G4", "A100"),
        alloc_timeout_s=75,
        ttl_minutes=18,
    ) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        cb.upload(q12_tar, "/content/obj5_q12.tar.gz")
        run_res = cb.exec_file(REMOTE_SCRIPT, timeout_s=950, stream=True)
        if run_res.returncode != 0:
            raise RuntimeError(f"Objective 5 q3 finish failed (rc={run_res.returncode})")
        local_tar = OUT_LOCAL / "obj5_q3_out.tar.gz"
        cb.download("/content/obj5_q3_out.tar.gz", local_tar)
        with tarfile.open(local_tar, "r:gz") as tf:
            tf.extractall(OUT_LOCAL, filter="data")

    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)
    res = json.loads((OUT_LOCAL / "obj5_inb2c8_full_epc.json").read_text())
    record_stage("Objective5_InB2C8_FullBZ_AbInitio_EPC", "ok", {"bz_min_thz": res["bz_crystal_asr_min_thz"], "a2f": res["matdyn_a2f_by_sigma"][:5]})


if __name__ == "__main__":
    main()
