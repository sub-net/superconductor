"""Local failsafe runner for Phase-8 Stage P8-2 batches (2b: 3 novel Ni oxyhalides, 2c: Co + 2H-NaCrN2)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary
from scripts.phase8_ledger import assert_p8_budget_and_clean, record_p8_stage

OUT_LOCAL = Path("results/phase8_stage2_pbeu_out")
REMOTE_SCRIPT = Path("scripts/colab_phase8_stage2_75ry_pbeu.py")
STAGE1_JSON = Path("results/phase8_stage1_screen_out/phase8_stage1_unconventional_screen.json")

BATCHES = {
    "2b": ["LaSr2Ni2O5Cl2", "LaBa2Ni2O5F2", "LaBa2Ni2O5Cl2"],
    "2c": ["LaBa2Co2O5F2", "NaCrN2_2H"],
}


def main() -> None:
    batch = sys.argv[1] if len(sys.argv) > 1 else "2b"
    wanted = BATCHES[batch]
    assert_p8_budget_and_clean()
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)

    s1 = json.loads(STAGE1_JSON.read_text())
    by_n = {r["name"]: r for r in s1["results"]}
    mini_json = json.dumps({"results": [by_n[k] for k in wanted]})
    merged_script = OUT_LOCAL / f"_run_p8_stage{batch}_remote.py"
    merged_script.write_text(REMOTE_SCRIPT.read_text().replace("__TARGETS_JSON__", mini_json))

    sess_name = f"sc-p8-{batch}-{int(time.time()) % 10000}"
    ttl = 42 if batch == "2b" else 28
    t_exec = 2300 if batch == "2b" else 1500
    print(f"Arming OS-level {ttl}-minute systemd killswitch for Phase-8 Batch {batch} ({wanted})...", flush=True)
    with ColabSessionGuard(
        session=sess_name,
        gpu="CPU_HIGHMEM",
        fallback_gpus=("L4",),
        alloc_timeout_s=75,
        ttl_minutes=ttl,
    ) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        time.sleep(6)
        run_res = cb.exec_file(merged_script, timeout_s=t_exec, stream=True)
        if run_res.returncode != 0:
            raise RuntimeError(f"Phase-8 Batch {batch} failed (rc={run_res.returncode})")
        cb.download(
            "/content/p8_stage2_out/phase8_stage2_75ry_pbeu_results.json",
            OUT_LOCAL / f"phase8_stage{batch}_pbeu_results.json",
        )

    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)
    res = json.loads((OUT_LOCAL / f"phase8_stage{batch}_pbeu_results.json").read_text())
    record_p8_stage(f"Phase8_Stage{batch}_55Ry_PBEU_Jperp_Projwfc", "ok", {
        "batch": batch,
        "n_done": len([r for r in res["results"] if "error" not in r]),
        "elapsed_s": res["total_elapsed_s"],
    })


if __name__ == "__main__":
    main()
