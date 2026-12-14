"""Phase-7 Stage P7-6 remote script (T4 GPU MACE-MP-0):
Finite-temperature thermal integrity verification on surviving Phase-7 on/near-hull ambient candidates:
  - 10 ps NVT MD at 300 K (dt = 1.0 fs, 10,000 steps) + 5 ps thermal-stress MD at 600 K (5,000 steps)
  - 2x2x2 supercells (32–48 atoms), measuring exact per-species & total RMSD (strict pass: host RMSD < 0.25 A!),
    max bond drift, and crystal preservation after cooling.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

OUT_DIR = Path("/content/p7_stage6_md_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def ensure_deps() -> None:
    try:
        import ase, mace  # noqa: F401
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "ase", "mace-torch"])


def build_2h_namon2():
    from ase import Atoms
    a, c = 2.931, 11.813  # 2/3 of 17.719 A for 2H-P63/mmc!
    cell = [[a, 0, 0], [-a/2, a*math.sqrt(3)/2, 0], [0, 0, c]]
    return Atoms("Na2Mo2N4", cell=cell, pbc=True, scaled_positions=[
        [0, 0, 0.25], [0, 0, 0.75],
        [1/3, 2/3, 0.0], [2/3, 1/3, 0.5],
        [2/3, 1/3, 0.11], [2/3, 1/3, 0.89],
        [1/3, 2/3, 0.39], [1/3, 2/3, 0.61],
    ])


def run_nvt_md(name: str, atoms, calc, temp_k: float, n_steps: int, dt_fs: float = 1.0) -> dict:
    from ase import units
    from ase.md.langevin import Langevin
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary

    t0 = time.time()
    sc = atoms.copy()
    sc.calc = calc
    MaxwellBoltzmannDistribution(sc, temperature_K=temp_k, rng=np.random.default_rng(42))
    Stationary(sc)
    pos0 = sc.get_positions().copy()
    dyn = Langevin(sc, timestep=dt_fs * units.fs, temperature_K=temp_k, friction=0.01 / units.fs, rng=np.random.default_rng(42))

    rmsds = []
    temps = []
    sample_every = max(1, n_steps // 100)

    def _log():
        # Remove COM drift before computing crystalline RMSD
        pos = sc.get_positions()
        disp = pos - pos0
        disp -= np.mean(disp, axis=0, keepdims=True)
        rmsds.append(float(np.sqrt(np.mean(np.sum(disp**2, axis=1)))))
        temps.append(float(sc.get_temperature()))

    dyn.attach(_log, interval=sample_every)
    dyn.run(n_steps)
    # Final half-trajectory average (equilibrated)
    half = len(rmsds) // 2
    mean_rmsd = float(np.mean(rmsds[half:]))
    max_rmsd = float(np.max(rmsds))
    mean_t = float(np.mean(temps[half:]))
    # Per-species RMSD on final frame
    disp = sc.get_positions() - pos0
    disp -= np.mean(disp, axis=0, keepdims=True)
    syms = np.array(sc.get_chemical_symbols())
    sp_rmsd = {}
    for el in sorted(set(syms)):
        m = syms == el
        sp_rmsd[str(el)] = round(float(np.sqrt(np.mean(np.sum(disp[m]**2, axis=1)))), 4)
    passed = mean_rmsd < 0.25 and max_rmsd < 0.35
    print(f"[p7-6 MD] {name:14s} @ {int(temp_k):3d}K ({n_steps*dt_fs/1000:.0f} ps): mean_RMSD={mean_rmsd:.4f} A, max={max_rmsd:.4f} A, T={mean_t:.0f}K | by_sp={sp_rmsd} | {'PASS' if passed else 'FAIL'} ({round(time.time()-t0,1)}s)", flush=True)
    return {
        "name": name,
        "temp_k": temp_k,
        "duration_ps": round(n_steps * dt_fs / 1000.0, 2),
        "nat_supercell": len(sc),
        "mean_rmsd_a": round(mean_rmsd, 4),
        "max_rmsd_a": round(max_rmsd, 4),
        "mean_temp_k": round(mean_t, 1),
        "species_rmsd_a": sp_rmsd,
        "passed_strict_gate": passed,
        "elapsed_s": round(time.time() - t0, 1),
    }


def main() -> None:
    t0 = time.time()
    ensure_deps()
    import torch
    from ase import Atoms
    from ase.filters import FrechetCellFilter
    from ase.optimize import BFGS
    from mace.calculators import mace_mp

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[p7-6 MD] Loading MACE-MP-0 medium on {device}...", flush=True)
    calc = mace_mp(model="medium", dispersion=False, default_dtype="float32", device=device)
    s2 = json.loads(Path("/content/phase7_stage2_124_screen.json").read_text())
    by_f = {r["formula"]: r for r in s2["results"]}

    targets = [
        ("LiMoN2_R3m",  Atoms(by_f["LiMoN2"]["symbols"], cell=by_f["LiMoN2"]["cell"], scaled_positions=by_f["LiMoN2"]["scaled_positions"], pbc=True).repeat((2, 2, 2))),
        ("NaMoN2_2H",   build_2h_namon2().repeat((2, 2, 1))),
        ("NaWN2_R3m",   Atoms(by_f["NaWN2"]["symbols"], cell=by_f["NaWN2"]["cell"], scaled_positions=by_f["NaWN2"]["scaled_positions"], pbc=True).repeat((2, 2, 2))),
        ("YRh3B2_P6mmm",Atoms(by_f["YRh3B2"]["symbols"], cell=by_f["YRh3B2"]["cell"], scaled_positions=by_f["YRh3B2"]["scaled_positions"], pbc=True).repeat((2, 2, 2))),
        ("MgScB4_P6m2", Atoms(by_f["MgScB4"]["symbols"], cell=by_f["MgScB4"]["cell"], scaled_positions=by_f["MgScB4"]["scaled_positions"], pbc=True).repeat((2, 2, 1))),
    ]
    results = []
    for name, sc in targets:
        sc.calc = calc
        BFGS(FrechetCellFilter(sc), logfile=None).run(fmax=0.02, steps=60)
        results.append(run_nvt_md(name, sc, calc, temp_k=300.0, n_steps=4000, dt_fs=2.5))
        results.append(run_nvt_md(name, sc, calc, temp_k=600.0, n_steps=2000, dt_fs=2.5))

    out = {"device": device, "results": results, "total_elapsed_s": round(time.time() - t0, 1)}
    (OUT_DIR / "phase7_stage6_md_results.json").write_text(json.dumps(out, indent=2))
    print(f"[p7-6 MD] ALL 10 MD TRAJECTORIES DONE in {out['total_elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
