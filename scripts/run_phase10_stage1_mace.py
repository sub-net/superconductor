"""Local failsafe runner for Phase-10 Stage P10-1 (Colab T4 GPU MACE-MP-0 pre-relax + 300 K MD, ~4 min)."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary
from scripts.phase10_ledger import record_stage

OUT_LOCAL = Path("results/phase10_stage1_mace_out")
REMOTE_SCRIPT = Path("scripts/colab_phase10_stage1_mace.py")
STAGE1_JSON = Path("results/phase8_stage1_screen_out/phase8_stage1_unconventional_screen.json")


def main() -> None:
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    s1 = json.loads(STAGE1_JSON.read_text())
    rec = next(r for r in s1["results"] if r["name"] == "LaBa2Ni2O5F2")

    merged = OUT_LOCAL / "_run_p10_1_mace.py"
    merged.write_text(REMOTE_SCRIPT.read_text().replace("__SEED_JSON__", json.dumps(rec), 1))

    sess_name = f"sc-p10-mace-{int(time.time()) % 10000}"
    print("Arming OS-level 18-minute systemd killswitch for Phase-10 Stage P10-1 (T4 MACE pre-relax + 300K MD)...", flush=True)
    with ColabSessionGuard(
        session=sess_name,
        gpu="T4",
        fallback_gpus=("L4",),
        alloc_timeout_s=75,
        ttl_minutes=18,
    ) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        time.sleep(14)
        run_res = cb.exec_file(merged, timeout_s=960, stream=True)
        if run_res.returncode != 0:
            raise RuntimeError(f"Phase-10 Stage P10-1 MACE failed (rc={run_res.returncode})")
        cb.download(
            "/content/p10_stage1_mace_out/phase10_stage1_mace_results.json",
            OUT_LOCAL / "phase10_stage1_mace_results.json",
        )

    merged.unlink(missing_ok=True)
    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)

    bal = None
    try:
        u = subprocess.check_output(["colab", "usage"], stdin=subprocess.DEVNULL, text=True)
        for ln in u.splitlines():
            if "Current balance:" in ln:
                bal = float(ln.split(":")[1].split()[0])
    except Exception:
        pass

    d = json.loads((OUT_LOCAL / "phase10_stage1_mace_results.json").read_text())
    record_stage("Phase10_Stage1_T4_MACE_PreRelax17_and_300K_MD", "ok", bal, {
        "n_relaxed": len(d["relaxed"]),
        "md_300k": {k: {"mean_rmsd_a": v["mean_rmsd_a"], "pass": v["passed_strict_gate"]} for k, v in d["md_300k"].items()},
    })


if __name__ == "__main__":
    main()
