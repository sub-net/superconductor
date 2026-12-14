"""Local failsafe runner for Phase-8 Stage P8-1 (T4 GPU MACE-MP-0 unconventional screen & tilt test)."""

from __future__ import annotations

import json
from pathlib import Path

from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary
from scripts.phase8_ledger import assert_p8_budget_and_clean, record_p8_stage

OUT_LOCAL = Path("results/phase8_stage1_screen_out")
REMOTE_SCRIPT = Path("scripts/colab_phase8_stage1_mace_screen.py")


def main() -> None:
    assert_p8_budget_and_clean()
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)

    print("Arming OS-level 22-minute systemd killswitch for Phase-8 Stage P8-1 (Unconventional GPU Screen)...", flush=True)
    with ColabSessionGuard(
        session="sc-p8-1-screen",
        gpu="T4",
        fallback_gpus=("L4", "G4"),
        alloc_timeout_s=75,
        ttl_minutes=22,
    ) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        run_res = cb.exec_file(REMOTE_SCRIPT, timeout_s=1150, stream=True)
        if run_res.returncode != 0:
            raise RuntimeError(f"Phase-8 Stage P8-1 failed (rc={run_res.returncode})")
        cb.download(
            "/content/p8_stage1_out/phase8_stage1_unconventional_screen.json",
            OUT_LOCAL / "phase8_stage1_unconventional_screen.json",
        )

    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)
    res = json.loads((OUT_LOCAL / "phase8_stage1_unconventional_screen.json").read_text())
    n_ok = sum(1 for r in res["results"] if "error" not in r and r.get("mace_e_hull_mev_at", 999) <= 50.0)
    n_180 = sum(1 for r in res["results"] if r.get("snaps_to_180") and r.get("mace_e_hull_mev_at", 999) <= 50.0)
    print(f"[p8-1 summary] {len(res['results'])} candidates screened | {n_ok} near-hull (<=50 meV/at) | {n_180} snap to 180 deg I4/mmm!", flush=True)
    record_p8_stage("Phase8_Stage1_GPU_Unconventional_Screen_And_TiltTest", "ok", {
        "n_refs": res["n_refs"],
        "n_candidates": res["n_candidates"],
        "n_near_hull_50mev": n_ok,
        "n_snaps_180": n_180,
        "elapsed_s": res["total_elapsed_s"],
    })


if __name__ == "__main__":
    main()
