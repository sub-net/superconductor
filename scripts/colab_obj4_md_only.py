"""Fast Stage-3 finish for Objective 4: 300 K NVT MD with proper dt=0.5 fs for H-bearing NH4 and dt=1.5 fs for B-C cages."""

from __future__ import annotations

import json
import subprocess
import sys
import tarfile
import time
from pathlib import Path

WORK_DIR = Path("/content/obj4_md_work")
OUT_DIR = Path("/content/obj4_md_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def ensure_deps() -> None:
    import importlib
    needed = []
    for mod, pkg in [("ase", "ase"), ("mace", "mace-torch")]:
        try:
            importlib.import_module(mod)
        except ImportError:
            needed.append(pkg)
    if needed:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-input", *needed])


def run_300k_md(formula: str, atoms, calc_md) -> dict:
    import numpy as np
    from ase import units
    from ase.filters import FrechetCellFilter
    from ase.md.langevin import Langevin
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
    from ase.optimize import LBFGS

    t1 = time.time()
    sc = atoms.copy()
    sc.calc = calc_md
    # Quick local pre-relax so initial force is ~0 (avoids unrelaxed-geometry heating like InB2C8!)
    LBFGS(FrechetCellFilter(sc), maxstep=0.04, logfile=None).run(fmax=0.03, steps=40)

    pos0 = sc.get_positions().copy()
    syms = sc.get_chemical_symbols()
    has_h = "H" in syms
    fw_idx = [i for i, s in enumerate(syms) if s in ("B", "C")]

    dt_fs = 0.5 if has_h else 1.5
    n_chunks = 20  # 20 x 100 steps -> 1.0 ps (for H @ 0.5 fs) or 3.0 ps (for non-H @ 1.5 fs)
    MaxwellBoltzmannDistribution(sc, temperature_K=300.0)
    dyn = Langevin(sc, timestep=dt_fs * units.fs, temperature_K=300.0, friction=0.02 / units.fs)

    temps = []
    rmsd_fw_list = []
    min_dist_min = 99.0
    exploded = False
    for step_idx in range(n_chunks):
        dyn.run(100)
        t_cur = float(sc.get_temperature())
        temps.append(t_cur)
        dp = sc.get_positions() - pos0
        dp -= np.mean(dp, axis=0, keepdims=True)
        rmsd_fw = float(np.sqrt(np.mean(np.sum(dp[fw_idx] ** 2, axis=1))))
        rmsd_fw_list.append(rmsd_fw)
        d = sc.get_all_distances(mic=True)
        np.fill_diagonal(d, 99.0)
        dmin_now = float(np.min(d))
        min_dist_min = min(min_dist_min, dmin_now)
        if not np.isfinite(t_cur) or t_cur > 2500.0 or rmsd_fw > 2.0:
            exploded = True
            break

    rmsd_final = float(np.mean(rmsd_fw_list[-8:]))
    intact = (not exploded) and (rmsd_final < 0.45) and (min_dist_min > 0.85)
    rec = {
        "formula": formula,
        "n_atoms_md": len(sc),
        "timestep_fs": dt_fs,
        "duration_ps": round(len(temps) * 100 * dt_fs / 1000.0, 2),
        "avg_temp_k": round(float(np.mean(temps[-10:])), 1),
        "framework_rmsd_angstrom": round(rmsd_final, 4),
        "min_dist_during_md_a": round(min_dist_min, 4),
        "cage_intact_300k": bool(intact),
        "elapsed_s": round(time.time() - t1, 1),
    }
    print(
        f"[obj4-md] {formula:10s} (N={len(sc):2d}, dt={dt_fs}fs, {rec['duration_ps']}ps): T={rec['avg_temp_k']:5.1f} K, "
        f"BC_RMSD={rec['framework_rmsd_angstrom']:.3f} A, d_min={rec['min_dist_during_md_a']:.3f} A, "
        f"INTACT={rec['cage_intact_300k']} ({rec['elapsed_s']}s)",
        flush=True,
    )
    return rec


def main() -> None:
    t0 = time.time()
    WORK_DIR.mkdir(exist_ok=True)
    with tarfile.open("/content/obj4_md_work.tar.gz", "r:gz") as tf:
        tf.extractall(WORK_DIR)
    ensure_deps()
    import torch
    from ase.io import read
    from mace.calculators import mace_mp

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[obj4-md] Running on {device} ({torch.cuda.get_device_name(0) if device=='cuda' else 'CPU'})", flush=True)
    calc_md = mace_mp(model="medium", dispersion=False, default_dtype="float32", device=device)

    md_results = []
    for cf_path in sorted(WORK_DIR.glob("*.cif")):
        md_results.append(run_300k_md(cf_path.stem, read(cf_path), calc_md))

    (OUT_DIR / "obj4_md_rest.json").write_text(json.dumps({"elapsed_s": round(time.time() - t0, 1), "md_300k": md_results}, indent=2))
    with tarfile.open("/content/obj4_md_out.tar.gz", "w:gz") as tf:
        tf.add(OUT_DIR / "obj4_md_rest.json", arcname="obj4_md_rest.json")
    print(f"[obj4-md] ALL DONE in {round(time.time() - t0, 1)}s!", flush=True)


if __name__ == "__main__":
    main()
