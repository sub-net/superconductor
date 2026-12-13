"""Local failsafe runner for Phase-4 Stage P4-2 (10 metallic cubic perovskite hydrides ABH3 full-BZ)."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary
from scripts.phase4_ledger import assert_p4_budget_and_clean, record_p4_stage

OUT_LOCAL = Path("results/phase4_stage2_out")
REMOTE_SCRIPT = Path("scripts/colab_phase4_perovskite_abh3.py")


def main() -> None:
    assert_p4_budget_and_clean()
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)

    print("Arming OS-level 26-minute systemd killswitch for Phase-4 Stage P4-2 (10 ABH3 perovskites)...", flush=True)
    with ColabSessionGuard(
        session="sc-p4-2",
        gpu="L4",
        fallback_gpus=("A100", "G4"),
        alloc_timeout_s=90,
        ttl_minutes=26,
    ) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        run_res = cb.exec_file(REMOTE_SCRIPT, timeout_s=1440, stream=True)
        if run_res.returncode != 0:
            raise RuntimeError(f"Phase-4 Stage P4-2 failed (rc={run_res.returncode})")
        local_tar = OUT_LOCAL / "p4_abh3_out.tar.gz"
        cb.download("/content/p4_abh3_out.tar.gz", local_tar)
        with tarfile.open(local_tar, "r:gz") as tf:
            tf.extractall(OUT_LOCAL, filter="data")

    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)
    res = json.loads((OUT_LOCAL / "phase4_stage2_abh3.json").read_text())
    passed = [
        {"formula": r["formula"], "h_pct": r.get("h_pdos_pct"), "bz_min": r.get("bz_crystal_asr_min_thz"), "n_ef": r.get("n_ef_per_atom_per_spin")}
        for r in res["results"]
        if r.get("bz_stable") and r.get("nonmagnetic")
    ]
    record_p4_stage("Phase4_Stage2_10_Perovskite_ABH3_FullBZ", "ok", {"n_total": len(res["results"]), "n_bz_pass": len(passed), "passed": passed})


if __name__ == "__main__":
    main()
