"""Local failsafe runner for Phase-10 Stage P10-3 (pure 55 Ry SCF J_perp + full-BZ e_g bands, ~22 min)."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary
from scripts.phase10_ledger import record_stage

OUT_LOCAL = Path("results/phase10_stage3_frontier_out")
REMOTE_SCRIPT = Path("scripts/colab_phase10_stage3_scf_bands.py")
MACE_JSON = Path("results/phase10_stage1_mace_out/phase10_stage1_mace_results.json")


def main() -> None:
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    mace = json.loads(MACE_JSON.read_text())["relaxed"]
    subset = {k: mace[k] for k in ("LaBa2Ni2O5F2_outer_F2", "LaSr2Ni2O5F2", "LaBaSrNi2O5F2", "YBa2Ni2O5F2", "La2Ba2Ni3O8F2")}

    # Canonical 20 GPa I4/mmm La3Ni2O7 cell (a=3.72 A, c=19.72 A, d_NiOap=1.92 A)
    a20, c20 = 3.720, 19.720
    c_l20 = [[a20, 0.0, 0.0], [0.0, a20, 0.0], [0.5 * a20, 0.5 * a20, 0.5 * c20]]
    def bct(x, y, z):
        return [(x - z) % 1.0, (y - z) % 1.0, (2.0 * z) % 1.0]
    subset["La3Ni2O7_20GPa"] = {
        "cell": c_l20,
        "symbols": ["La", "La", "La", "Ni", "Ni", "O", "O", "O", "O", "O", "O", "O"],
        "spos": [
            bct(0.5, 0.5, 0.0), bct(0.5, 0.5, 0.320), bct(0.5, 0.5, 0.680),
            bct(0.0, 0.0, 0.0974), bct(0.0, 0.0, 0.9026),
            bct(0.0, 0.0, 0.0), bct(0.0, 0.0, 0.205), bct(0.0, 0.0, 0.795),
            bct(0.5, 0.0, 0.0974), bct(0.0, 0.5, 0.0974),
            bct(0.5, 0.0, 0.9026), bct(0.0, 0.5, 0.9026),
        ],
    }

    merged = OUT_LOCAL / "_run_p10_3_remote.py"
    merged.write_text(REMOTE_SCRIPT.read_text().replace("__INPUT_JSON__", json.dumps(subset), 1))

    sess_name = f"sc-p10-3-{int(time.time()) % 10000}"
    print("Arming OS-level 45-minute systemd killswitch for Phase-10 Stage P10-3 (pure SCF + full-BZ bands)...", flush=True)
    with ColabSessionGuard(session=sess_name, gpu="CPU_HIGHMEM", fallback_gpus=("L4",), alloc_timeout_s=75, ttl_minutes=45) as cb:
        print(f"Active session '{cb.session}' on {cb.allocated_gpu} (killswitch: {cb.timer_unit})", flush=True)
        time.sleep(6)
        run_res = cb.exec_file(merged, timeout_s=2550, stream=True)
        if run_res.returncode != 0:
            raise RuntimeError(f"Phase-10 Stage P10-3 failed (rc={run_res.returncode})")
        cb.download("/content/p10_stage3_out/phase10_stage3_frontier_bands.json", OUT_LOCAL / "phase10_stage3_frontier_bands.json")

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
    d = json.loads((OUT_LOCAL / "phase10_stage3_frontier_bands.json").read_text())
    record_stage("Phase10_Stage3_55Ry_NextGenFrontier_Trilayer_FullBZBands", "ok", bal, {
        r["name"]: {"a": r["a_a"], "d_NiOap": r["d_ni_oap_a"], "J_perp": r["j_perp_mev_per_bridge"]}
        for r in d["frontier"]
    })


if __name__ == "__main__":
    main()
