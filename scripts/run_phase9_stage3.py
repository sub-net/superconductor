"""Local failsafe runner for Phase-9 Stage P9-3 (24-atom PBE+U J_par, G-AFM metallicity & LSAT DFT tilt test)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary
from scripts.phase9_ledger import assert_p9_budget_and_clean, record_p9_stage

OUT_LOCAL = Path("results/phase9_stage3_jpar_out")
REMOTE_SCRIPT = Path("scripts/colab_phase9_stage3_jpar_tilt.py")
STAGE1_JSON = Path("results/phase8_stage1_screen_out/phase8_stage1_unconventional_screen.json")


def main() -> None:
    target = sys.argv[1] if len(sys.argv) > 1 else "LaSr2Ni2O5Cl2"
    assert_p9_budget_and_clean()
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    s1 = json.loads(STAGE1_JSON.read_text())
    rec = next(r for r in s1["results"] if r["name"] == target)

    merged = OUT_LOCAL / f"_run_p9_3_{target}.py"
    merged.write_text(REMOTE_SCRIPT.read_text().replace("__TARGET_JSON__", json.dumps(rec), 1))

    sess_name = f"sc-p9-3-{int(time.time()) % 10000}"
    print(f"Arming OS-level 35-minute systemd killswitch for Phase-9 Stage P9-3 ({target}: J_par, G-AFM, LSAT tilt)...", flush=True)
    with ColabSessionGuard(
        session=sess_name,
        gpu="CPU_HIGHMEM",
        fallback_gpus=("L4",),
        alloc_timeout_s=75,
        ttl_minutes=35,
    ) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        time.sleep(6)
        run_res = cb.exec_file(merged, timeout_s=1950, stream=True)
        if run_res.returncode != 0:
            raise RuntimeError(f"Phase-9 Stage P9-3 ({target}) failed (rc={run_res.returncode})")
        cb.download(
            f"/content/p9_stage3_out/phase9_stage3_{target}.json",
            OUT_LOCAL / f"phase9_stage3_{target}.json",
        )

    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)
    res = json.loads((OUT_LOCAL / f"phase9_stage3_{target}.json").read_text())
    record_p9_stage(f"Phase9_Stage3_24atom_Jpar_GAFM_{target}", "ok", {
        "j_par_bond_mev": res["j_par_bond_mev"],
        "gs_inplane_order": res["gs_inplane_order"],
        "n_ef_aafm": res["bulk_AAFM"]["n_ef_per_fu"],
        "n_ef_gafm": res["bulk_GAFM"]["n_ef_per_fu"],
        "elapsed_s": res["total_elapsed_s"],
    })


if __name__ == "__main__":
    main()
