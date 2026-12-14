"""Local failsafe runner for Phase-10 Stage P10-2b (55 Ry PBE+U strict 5-element refs & topotactic CuF2, ~10 min)."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary
from scripts.phase10_ledger import record_stage

OUT_LOCAL = Path("results/phase10_stage2_anion_tilt_out")
REMOTE_SCRIPT = Path("scripts/colab_phase10_stage2b_refs.py")
MACE_JSON = Path("results/phase10_stage1_mace_out/phase10_stage1_mace_results.json")


def main() -> None:
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    mace = json.loads(MACE_JSON.read_text())["relaxed"]
    keys = ("LaOF_P4nmm", "LaF3_tysonite", "SrF2", "YOF", "Y2O3", "NiF2_U4", "La2NiO4_U4", "CuF2_U4", "CuO_U4", "LaBa2Ni2O6_precursor")
    subset = {k: mace[k] for k in keys}

    merged = OUT_LOCAL / "_run_p10_2b_remote.py"
    merged.write_text(REMOTE_SCRIPT.read_text().replace("__INPUT_JSON__", json.dumps(subset), 1))

    sess_name = f"sc-p10-2b-{int(time.time()) % 10000}"
    print("Arming OS-level 35-minute systemd killswitch for Phase-10 Stage P10-2b (10 strict refs)...", flush=True)
    with ColabSessionGuard(session=sess_name, gpu="CPU_HIGHMEM", fallback_gpus=("L4",), alloc_timeout_s=75, ttl_minutes=35) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        time.sleep(6)
        run_res = cb.exec_file(merged, timeout_s=1950, stream=True)
        if run_res.returncode != 0:
            raise RuntimeError(f"Phase-10 Stage P10-2b failed (rc={run_res.returncode})")
        cb.download("/content/p10_stage2b_out/phase10_stage2b_refs_results.json", OUT_LOCAL / "phase10_stage2b_refs_results.json")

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
    d = json.loads((OUT_LOCAL / "phase10_stage2b_refs_results.json").read_text())
    record_stage("Phase10_Stage2b_55Ry_Strict5ElemRefs_Topotactic", "ok", bal, {"n_refs": len(d["refs"])})


if __name__ == "__main__":
    main()
