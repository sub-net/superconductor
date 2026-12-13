"""Local failsafe runner for Phase-7 Stage P7-3 (75 Ry kjpaw E_hull + nspin=2 Magnetism + N(EF)/vHs + PAW Gamma check)."""

from __future__ import annotations

import json
from pathlib import Path

from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary
from scripts.phase7_ledger import assert_p7_budget_and_clean, record_p7_stage

OUT_LOCAL = Path("results/phase7_stage3_gates_out")
REMOTE_SCRIPT = Path("scripts/colab_phase7_stage3_75ry_gates.py")
STAGE2_JSON = Path("results/phase7_stage2_screen_out/phase7_stage2_124_screen.json")


def main() -> None:
    assert_p7_budget_and_clean()
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)

    print("Arming OS-level 28-minute systemd killswitch for Phase-7 Stage P7-3 (75 Ry kjpaw Hull + Magnetism + DOS)...", flush=True)
    with ColabSessionGuard(
        session="sc-p7-3",
        gpu="CPU_HIGHMEM",
        fallback_gpus=("L4", "G4"),
        alloc_timeout_s=75,
        ttl_minutes=28,
    ) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        cb.upload(STAGE2_JSON, "/content/phase7_stage2_124_screen.json")
        run_res = cb.exec_file(REMOTE_SCRIPT, timeout_s=1560, stream=True)
        if run_res.returncode != 0:
            raise RuntimeError(f"Phase-7 Stage P7-3 failed (rc={run_res.returncode})")
        cb.download(
            "/content/p7_stage3_out/phase7_stage3_75ry_gates.json",
            OUT_LOCAL / "phase7_stage3_75ry_gates.json",
        )

    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)
    res = json.loads((OUT_LOCAL / "phase7_stage3_75ry_gates.json").read_text())
    record_p7_stage(
        "Phase7_Stage3_75Ry_kjpaw_Hull_Magnetism_DOS",
        "ok",
        {"n_refs": len(res["refs"]), "n_cands": len(res["candidates"]), "elapsed_s": res["total_elapsed_s"]},
    )


if __name__ == "__main__":
    main()
