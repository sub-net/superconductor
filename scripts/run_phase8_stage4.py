"""Local failsafe runner for Phase-8 Stage P8-4 (300 K 10 ps & 600 K 5 ps GPU MACE-MP-0 MD)."""

from __future__ import annotations

import json
from pathlib import Path

from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary
from scripts.phase8_ledger import assert_p8_budget_and_clean, record_p8_stage

OUT_LOCAL = Path("results/phase8_stage4_md_out")
REMOTE_SCRIPT = Path("scripts/colab_phase8_stage4_md.py")
STAGE1_JSON = Path("results/phase8_stage1_screen_out/phase8_stage1_unconventional_screen.json")


def main() -> None:
    assert_p8_budget_and_clean()
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    s1 = json.loads(STAGE1_JSON.read_text())
    wanted = ["LaSr2Ni2O5Cl2", "LaBa2Ni2O5F2", "LaBa2Ni2O5Cl2", "LaBa2Co2O5F2", "NaCrN2_2H"]
    by_n = {r["name"]: r for r in s1["results"]}
    mini_json = json.dumps({"results": [by_n[k] for k in wanted]})
    merged_script = OUT_LOCAL / "_run_p8_stage4_remote.py"
    merged_script.write_text(REMOTE_SCRIPT.read_text().replace("__TARGETS_JSON__", mini_json))

    import time
    sess_name = f"sc-p8-4-{int(time.time()) % 10000}"
    print("Arming OS-level 28-minute systemd killswitch for Phase-8 Stage P8-4 (300K & 600K GPU MD)...", flush=True)
    with ColabSessionGuard(
        session=sess_name,
        gpu="T4",
        fallback_gpus=("L4", "G4"),
        alloc_timeout_s=75,
        ttl_minutes=28,
    ) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        time.sleep(5)
        run_res = cb.exec_file(merged_script, timeout_s=1550, stream=True)
        if run_res.returncode != 0:
            raise RuntimeError(f"Phase-8 Stage P8-4 MD failed (rc={run_res.returncode})")
        cb.download(
            "/content/p8_stage4_md_out/phase8_stage4_md_results.json",
            OUT_LOCAL / "phase8_stage4_md_results.json",
        )

    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)
    res = json.loads((OUT_LOCAL / "phase8_stage4_md_results.json").read_text())
    record_p8_stage("Phase8_Stage4_300K_600K_GPU_MD", "ok", {"n_runs": len(res["results"]), "elapsed_s": res["total_elapsed_s"]})


if __name__ == "__main__":
    main()
