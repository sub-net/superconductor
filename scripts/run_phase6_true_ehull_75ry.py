"""Local failsafe runner for Phase-6 Stage P6-1 (75 Ry True Multi-Phase Convex Hull Audit)."""

from __future__ import annotations

import json
from pathlib import Path

from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary
from sc_discover.hull import compute_true_e_hull
from scripts.phase6_ledger import assert_p6_budget_and_clean, record_p6_stage

OUT_LOCAL = Path("results/phase6_stage1_ehull_out")
REMOTE_SCRIPT = Path("scripts/colab_phase6_true_ehull_75ry.py")


def main() -> None:
    assert_p6_budget_and_clean()
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)

    print("Arming OS-level 26-minute systemd killswitch for Phase-6 Stage P6-1 (75 Ry True E_hull)...", flush=True)
    with ColabSessionGuard(
        session="sc-p6-1",
        gpu="CPU_HIGHMEM",
        fallback_gpus=("G4", "L4"),
        alloc_timeout_s=75,
        ttl_minutes=26,
    ) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        run_res = cb.exec_file(REMOTE_SCRIPT, timeout_s=1440, stream=True)
        if run_res.returncode != 0:
            raise RuntimeError(f"Phase-6 Stage P6-1 failed (rc={run_res.returncode})")
        cb.download("/content/phase6_stage1_75ry_ehull.json", OUT_LOCAL / "phase6_stage1_75ry_ehull.json")

    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)

    raw = json.loads((OUT_LOCAL / "phase6_stage1_75ry_ehull.json").read_text())
    phase_map = {p["name"]: p for p in raw["phases"]}
    competing = [
        (p["name"], p["comp"], p["e_per_atom_ev"])
        for p in raw["phases"]
        if p["name"] not in ("LiB2C2", "LiB2", "MgLiB4", "Li2BH6_0GPa")
    ]
    audited = []
    for target in ("MgB2", "LiB2C2", "LiB2", "MgLiB4", "Li2BH6_0GPa"):
        p = phase_map[target]
        comp_list = [c for c in competing if c[0] != target]
        hr = compute_true_e_hull(target, p["comp"], p["e_per_atom_ev"], comp_list)
        audited.append({
            "formula": hr.formula,
            "e_per_atom_ev": hr.e_per_atom_ev,
            "e_elem_mev_per_atom": hr.e_elem_mev_per_atom,
            "e_hull_mev_per_atom": hr.e_hull_mev_per_atom,
            "decomposition": hr.decomposition,
        })
        print(f"[TRUE 75 Ry E_hull] {hr.formula:12s}: dH_elem={hr.e_elem_mev_per_atom:+7.1f} meV/at | TRUE E_hull={hr.e_hull_mev_per_atom:+7.1f} meV/at -> {hr.decomposition}", flush=True)

    (OUT_LOCAL / "phase6_stage1_true_ehull_summary.json").write_text(json.dumps({"ecutwfc_ry": 75.0, "audited": audited}, indent=2))
    record_p6_stage("Phase6_Stage1_True_75Ry_EHull_Audit", "ok", {"audited": audited})


if __name__ == "__main__":
    main()
