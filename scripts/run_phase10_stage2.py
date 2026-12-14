"""Local failsafe runner for Phase-10 Stage P10-2a (55 Ry PBE+U anion order + 24-atom tilt PES, ~18 min)."""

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
REMOTE_SCRIPT = Path("scripts/colab_phase10_stage2_scf.py")
MACE_JSON = Path("results/phase10_stage1_mace_out/phase10_stage1_mace_results.json")


def main() -> None:
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    mace = json.loads(MACE_JSON.read_text())["relaxed"]
    subset = {k: mace[k] for k in ("LaBa2Ni2O5F2_outer_F2", "LaBa2Ni2O5F2_inner_F_swap", "LaBa2Ni2O5F2_eq_F_swap")}

    merged = OUT_LOCAL / "_run_p10_2a_remote.py"
    merged.write_text(REMOTE_SCRIPT.read_text().replace("__INPUT_JSON__", json.dumps(subset), 1))

    sess_name = f"sc-p10-2a-{int(time.time()) % 10000}"
    print("Arming OS-level 45-minute systemd killswitch for Phase-10 Stage P10-2a (pure SCF)...", flush=True)
    with ColabSessionGuard(session=sess_name, gpu="CPU_HIGHMEM", fallback_gpus=("L4",), alloc_timeout_s=75, ttl_minutes=45) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        time.sleep(6)
        run_res = cb.exec_file(merged, timeout_s=2550, stream=True)
        if run_res.returncode != 0:
            raise RuntimeError(f"Phase-10 Stage P10-2a failed (rc={run_res.returncode})")
        cb.download("/content/p10_stage2a_out/phase10_stage2a_anion_tilt_results.json", OUT_LOCAL / "phase10_stage2a_anion_tilt_results.json")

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
    d = json.loads((OUT_LOCAL / "phase10_stage2a_anion_tilt_results.json").read_text())
    record_stage("Phase10_Stage2a_55Ry_AnionOrder_24atTiltPES", "ok", bal, {
        "de_inner_F_ev_fu": d["anion_site_preference"]["de_inner_minus_outer_ev_per_fu"],
        "de_eq_F_ev_fu": d["anion_site_preference"]["de_eq_minus_outer_ev_per_fu"],
        "tilt_pes_mev_at": {r["tag"]: r["de_vs_flat_mev_at"] for r in d["tilt_pes_24atom_50ry"]},
    })


if __name__ == "__main__":
    main()
