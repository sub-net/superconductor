"""Local failsafe runner for Pm-3 icosahedral InB12 vs Fm-3m InB12 QE 7.2 DFT + DFPT + EPC check."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary
from scripts.ledger import assert_budget_and_clean, record_stage

OUT_LOCAL = Path("results/inb12_pm3_out")
REMOTE_SCRIPT = Path("scripts/colab_inb12_pm3.py")


def main() -> None:
    assert_budget_and_clean()
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)

    print("Arming OS-level 20-minute systemd killswitch for Pm-3 InB12 QE 7.2 DFT + DFPT + EPC...", flush=True)
    with ColabSessionGuard(
        session="sc-inb12-pm3",
        gpu="L4",
        fallback_gpus=("G4", "T4"),
        alloc_timeout_s=45,
        ttl_minutes=20,
    ) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        run_res = cb.exec_file(REMOTE_SCRIPT, timeout_s=1100, stream=True)
        if run_res.returncode != 0:
            raise RuntimeError(f"InB12 Pm-3 run failed (rc={run_res.returncode})")
        local_tar = OUT_LOCAL / "inb12_out.tar.gz"
        cb.download("/content/inb12_out.tar.gz", local_tar)
        with tarfile.open(local_tar, "r:gz") as tf:
            tf.extractall(OUT_LOCAL, filter="data")

    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)
    res = json.loads((OUT_LOCAL / "inb12_pm3_results.json").read_text())
    record_stage("InB12_Pm3_vs_Fm3m_DFPT_EPC", "ok", {
        "pm3_ef_mev": res["pm3_ef_vs_alphaB12_In_mev_at"],
        "fm3m_ef_mev": res["fm3m_ef_vs_alphaB12_In_mev_at"],
        "pm3_n_ef": res["pm3_n_ef_atom_per_spin"],
        "gamma_asr_first_8": res["gamma_asr_first_8_thz"],
        "bz_min_thz": res["bz_crystal_asr_min_thz"],
    })


if __name__ == "__main__":
    main()
