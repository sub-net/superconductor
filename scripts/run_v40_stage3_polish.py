"""Colab L4/CPU_HIGHMEM v4.0 Stage-3 final BFGS polish (ttl=115 min):
Converges polar C2, centrosymmetric C2/c, and pure-Q1 C222 to forc_conv_thr = 4.0d-4 Ry/au
(0.01028 eV/A) with bfgs_ndim = 5 and second-order wfc/pot extrapolation, followed by tight
conv_thr = 1.0d-8 matched A-AFM SCF (plus tight FM SCF and projwfc.x PDOS for C2).

Writes:
  - results/phase10_v4_out/v40_job4g3_c2_polished.json
  - results/phase10_v4_out/v40_job4h3_c2c_polished.json
  - results/phase10_v4_out/v40_job4i3_c222_polished.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sc_discover.colab_runner import ColabSessionGuard, colab_sessions_summary, colab_usage_summary
from run_v40_linesearch_converge import REMOTE_TEMPLATE

OUT_LOCAL = Path("results/phase10_v4_out")
J4A1_JSON = OUT_LOCAL / "v40_job4a1_matched_curvature.json"

STAGE3_SPECS = {
    "c2": {
        "job_id": "4g3",
        "out_name": "v40_job4g3_c2_polished.json",
        "need_parent_seed": True,
        "do_fm_pdos": True,
        "direct_alpha": 0.0,
        "desc": "Stage-3 final BFGS polish (forc_conv_thr=4.0d-4 Ry/au, bfgs_ndim=5) of polar C2 + tight AFM/FM SCF + projwfc PDOS",
    },
    "c2c": {
        "job_id": "4h3",
        "out_name": "v40_job4h3_c2c_polished.json",
        "need_parent_seed": False,
        "do_fm_pdos": False,
        "direct_alpha": 0.8,
        "desc": "Stage-3 final BFGS polish (forc_conv_thr=4.0d-4 Ry/au, bfgs_ndim=5) of centrosymmetric C2/c + tight AFM SCF",
    },
    "c222": {
        "job_id": "4i3",
        "out_name": "v40_job4i3_c222_polished.json",
        "need_parent_seed": False,
        "do_fm_pdos": False,
        "direct_alpha": 0.0,
        "desc": "Stage-3 final BFGS polish (forc_conv_thr=4.0d-4 Ry/au, bfgs_ndim=5) of pure-Q1 C222 + tight AFM SCF",
    },
}


def load_stage3_base(target: str, cell: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    inv_cell = np.linalg.inv(cell)
    if target == "c2":
        c_curr = np.array(json.loads((OUT_LOCAL / "v40_job4g2_c2_converged.json").read_text())["tight_afm"]["coords_cart_ang"], float)
        return c_curr, np.zeros_like(c_curr)
    if target == "c2c":
        c_prev = np.array(json.loads((OUT_LOCAL / "v40_job4h_c2c_full_conv.json").read_text())["relax"]["coords_cart_ang"], float)
        c_curr = np.array(json.loads((OUT_LOCAL / "v40_job4h2_c2c_converged.json").read_text())["tight_afm"]["coords_cart_ang"], float)
        df = (c_curr - c_prev) @ inv_cell
        df -= np.round(df)
        return c_curr, df @ cell
    if target == "c222":
        c_curr = np.array(json.loads((OUT_LOCAL / "v40_job4i2_c222_converged.json").read_text())["tight_afm"]["coords_cart_ang"], float)
        return c_curr, np.zeros_like(c_curr)
    raise ValueError(target)


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage-3 final BFGS polish for C2, C2/c, C222.")
    ap.add_argument("--target", choices=("c2", "c2c", "c222"), required=True)
    ap.add_argument("--gpu", default="L4", help="Primary Colab machine shape (default L4)")
    args = ap.parse_args()

    spec = STAGE3_SPECS[args.target]
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    j4a1 = json.loads(J4A1_JSON.read_text())
    cell = np.array(j4a1["cell_ang_rh"], float)
    c_base, dr_vec = load_stage3_base(args.target, cell)
    seed = {
        "target": args.target,
        "out_name": spec["out_name"],
        "desc": spec["desc"],
        "alphas": [],
        "direct_alpha": spec["direct_alpha"],
        "max_alpha": 2.0,
        "need_parent_seed": spec["need_parent_seed"],
        "do_fm_pdos": spec["do_fm_pdos"],
        "cell_ang_rh": j4a1["cell_ang_rh"],
        "species_afm": j4a1["species_afm"],
        "parent_cart_ang": j4a1["runs"]["parent_polish"]["coords_cart_ang"],
        "parent_e_ry": j4a1["runs"]["parent_polish"]["e_tot_ry"],
        "base_cart_ang": np.round(c_base, 8).tolist(),
        "dr_vec_ang": np.round(dr_vec, 8).tolist(),
        "u_modes": j4a1["fixed_trial_modes_max1"],
    }

    # Tune BFGS parameters for Stage-3 final polish (forc_conv_thr=4.0e-4 Ry/au = 0.01028 eV/A, bfgs_ndim=5)
    tpl = REMOTE_TEMPLATE.replace("bfgs_ndim = 3", "bfgs_ndim = 5")
    tpl = tpl.replace("trust_radius_ini = 0.60", "trust_radius_ini = 0.80")
    tpl = tpl.replace("trust_radius_max = 1.20", "trust_radius_max = 1.50")
    tpl = tpl.replace("forc_thr=3.0e-4", "forc_thr=4.0e-4")
    tpl = tpl.replace("timeout_s=1100)", "timeout_s=1400)")

    remote = OUT_LOCAL / f"_run_v40_s3_{args.target}.py"
    remote.write_text(tpl.replace("__SEED_JSON__", json.dumps(seed)))

    sess = f"sc-v40-{spec['job_id']}-{int(time.time()) % 10000}"
    print(f"Arming 115-min killswitch for v4.0 Stage-3 Job {spec['job_id'].upper()} ({args.target}, {sess})...", flush=True)
    fallbacks = tuple(g for g in ("A100", "L4", "CPU_HIGHMEM") if g != args.gpu)
    with ColabSessionGuard(session=sess, gpu=args.gpu, fallback_gpus=fallbacks, alloc_timeout_s=75, ttl_minutes=115) as cb:
        print(f"Active '{cb.session}' on {cb.allocated_gpu}", flush=True)
        time.sleep(5)
        rc = 1
        try:
            res = cb.exec_file(remote, timeout_s=6500, stream=True)
            rc = res.returncode
        finally:
            try:
                cb.download(f"/content/p10_v40_ls_{args.target}/{spec['out_name']}", OUT_LOCAL / spec["out_name"])
                print(f"[OK] Downloaded {spec['out_name']}", flush=True)
            except Exception as e:
                print(f"[WARN] download failed: {e}", flush=True)
        if rc != 0:
            raise RuntimeError(f"v4.0 Stage-3 Job {spec['job_id']} ({args.target}) failed rc={rc}")
    remote.unlink(missing_ok=True)
    print(colab_sessions_summary(), flush=True)
    print(colab_usage_summary(), flush=True)


if __name__ == "__main__":
    main()
