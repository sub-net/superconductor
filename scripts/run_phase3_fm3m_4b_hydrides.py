"""Local failsafe runner for Phase-3 Stage P3-1 (16 centrosymmetric Fm-3m 4b-doped complex hydrides)."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary
from scripts.phase3_ledger import assert_p3_budget_and_clean, record_p3_stage

OUT_LOCAL = Path("results/phase3_stage1_out")
REMOTE_SCRIPT = Path("scripts/colab_phase3_fm3m_4b_hydrides.py")


def main() -> None:
    assert_p3_budget_and_clean()
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)

    print("Arming OS-level 26-minute systemd killswitch for Phase-3 Stage P3-1 (16 Fm-3m hydrides)...", flush=True)
    with ColabSessionGuard(
        session="sc-p3-1",
        gpu="L4",
        fallback_gpus=("G4", "A100"),
        alloc_timeout_s=75,
        ttl_minutes=26,
    ) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        run_res = cb.exec_file(REMOTE_SCRIPT, timeout_s=1440, stream=True)
        if run_res.returncode != 0:
            raise RuntimeError(f"Phase-3 Stage P3-1 failed (rc={run_res.returncode})")
        local_tar = OUT_LOCAL / "p3_fm3m_4b_out.tar.gz"
        cb.download("/content/p3_fm3m_4b_out.tar.gz", local_tar)
        with tarfile.open(local_tar, "r:gz") as tf:
            tf.extractall(OUT_LOCAL, filter="data")

    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)
    res = json.loads((OUT_LOCAL / "phase3_stage1_fm3m_4b.json").read_text())
    passed = [
        {
            "formula": r["formula"],
            "n_ef": r.get("n_ef_cell_per_spin"),
            "h_pct": r.get("h_pdos_pct"),
            "g_min_thz": r.get("gamma_asr_min_opt_thz"),
            "abs_mag": r.get("abs_mag_ub"),
        }
        for r in res["results"]
        if r.get("gamma_stable") and (r.get("n_ef_cell_per_spin") or 0) > 0.25
    ]
    record_p3_stage("Phase3_Stage1_16_Fm3m_4b_Hydrides", "ok", {"n_total": len(res["results"]), "n_gamma_metallic_pass": len(passed), "passed": passed})


if __name__ == "__main__":
    main()
