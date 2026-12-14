"""Local failsafe runner for Phase-9 Stage P9-2a (exact 55 Ry DFT bands, gamma pocket, 2|t_perp|, LSAT strain & hole doping)."""

from __future__ import annotations

import json
import time
from pathlib import Path

from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary
from scripts.phase9_ledger import assert_p9_budget_and_clean, record_p9_stage

OUT_LOCAL = Path("results/phase9_stage2a_bands_out")
REMOTE_SCRIPT = Path("scripts/colab_phase9_stage2a_bands.py")
STAGE1_JSON = Path("results/phase8_stage1_screen_out/phase8_stage1_unconventional_screen.json")


def main() -> None:
    assert_p9_budget_and_clean()
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    s1 = json.loads(STAGE1_JSON.read_text())
    by_n = {r["name"]: r for r in s1["results"]}

    def mk(src: str, run_name: str, target_a: float | None = None, tot_charge: float = 0.0) -> dict:
        r = by_n[src]
        return {
            "run_name": run_name,
            "cell_sym": r["cell_sym"],
            "scaled_pos_sym": r["scaled_pos_sym"],
            "symbols_sym": r["symbols_sym"],
            "target_a": target_a,
            "tot_charge": tot_charge,
        }

    # Also build Yamane et al. (arXiv:2412.09093) real synthesized Sr3Ni2O5Cl2 (all 3 A-sites = Sr) for 1-to-1 comparison!
    sr3_rec = dict(by_n["LaSr2Ni2O5Cl2"])
    sr3_syms = ["Sr" if s == "La" else s for s in sr3_rec["symbols_sym"]]

    specs = [
        mk("La3Ni2O7_0GPa_bench",  "La3Ni2O7_0GPa"),
        mk("La3Ni2O7_20GPa_bench", "La3Ni2O7_20GPa"),
        {"run_name": "Sr3Ni2O5Cl2_Yamane2024", "cell_sym": sr3_rec["cell_sym"], "scaled_pos_sym": sr3_rec["scaled_pos_sym"], "symbols_sym": sr3_syms, "target_a": 3.90, "tot_charge": 0.0},
        mk("LaSr2Ni2O5Cl2",        "LaSr2Ni2O5Cl2_0GPa"),
        mk("LaSr2Ni2O5Cl2",        "LaSr2Ni2O5Cl2_hole15", tot_charge=+0.30),
        mk("LaSr2Ni2O5Cl2",        "LaSr2Ni2O5Cl2_hole30", tot_charge=+0.60),
        mk("LaBa2Ni2O5F2",         "LaBa2Ni2O5F2_0GPa"),
        mk("LaBa2Ni2O5F2",         "LaBa2Ni2O5F2_LSAT", target_a=3.868),
        mk("LaBa2Ni2O5F2",         "LaBa2Ni2O5F2_hole15", tot_charge=+0.30),
        mk("LaBa2Ni2O5F2",         "LaBa2Ni2O5F2_LSAT_hole15", target_a=3.868, tot_charge=+0.30),
    ]
    merged = OUT_LOCAL / "_run_p9_2a_remote.py"
    merged.write_text(REMOTE_SCRIPT.read_text().replace("__TARGETS_JSON__", json.dumps({"specs": specs}), 1))

    sess_name = f"sc-p9-2a-{int(time.time()) % 10000}"
    print(f"Arming OS-level 28-minute systemd killswitch for Phase-9 Stage P9-2a ({len(specs)} band/gamma runs)...", flush=True)
    with ColabSessionGuard(
        session=sess_name,
        gpu="CPU_HIGHMEM",
        fallback_gpus=("L4",),
        alloc_timeout_s=75,
        ttl_minutes=28,
    ) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        time.sleep(6)
        run_res = cb.exec_file(merged, timeout_s=1550, stream=True)
        if run_res.returncode != 0:
            raise RuntimeError(f"Phase-9 Stage P9-2a failed (rc={run_res.returncode})")
        cb.download(
            "/content/p9_stage2a_out/phase9_stage2a_bands_results.json",
            OUT_LOCAL / "phase9_stage2a_bands_results.json",
        )

    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)
    res = json.loads((OUT_LOCAL / "phase9_stage2a_bands_results.json").read_text())
    record_p9_stage("Phase9_Stage2a_55Ry_Bands_GammaPocket_LSAT_Doping", "ok", {
        "n_done": len([r for r in res["results"] if "error" not in r]),
        "elapsed_s": res["total_elapsed_s"],
    })


if __name__ == "__main__":
    main()
