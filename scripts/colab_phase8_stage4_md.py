"""Phase-8 Stage P8-4 remote GPU script (T4/L4 MACE-MP-0):
Finite-temperature thermal survival verification (10 ps @ 300 K + 5 ps @ 600 K, dt = 2.5 fs)
on our top 5 genuinely novel Phase-8 ambient unconventional crystals:
  LaSr2Ni2O5Cl2, LaBa2Ni2O5F2, LaBa2Ni2O5Cl2, LaBa2Co2O5F2, and 2H-NaCrN2!
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

OUT_DIR = Path("/content/p8_stage4_md_out")
TARGETS_JSON = """__TARGETS_JSON__"""


def ensure_deps() -> None:
    try:
        import ase, mace  # noqa: F401
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "ase", "mace-torch"])


def run_nvt_md(name: str, atoms, calc, temp_k: float, n_steps: int, dt_fs: float = 2.5) -> dict:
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

    rmsds, temps = [], []
    sample_every = max(1, n_steps // 100)

    def _log():
        disp = sc.get_positions() - pos0
        disp -= np.mean(disp, axis=0, keepdims=True)
        rmsds.append(float(np.sqrt(np.mean(np.sum(disp**2, axis=1)))))
        temps.append(float(sc.get_temperature()))

    dyn.attach(_log, interval=sample_every)
    dyn.run(n_steps)
    half = len(rmsds) // 2
    mean_rmsd = float(np.mean(rmsds[half:]))
    max_rmsd = float(np.max(rmsds))
    mean_t = float(np.mean(temps[half:]))

    disp = sc.get_positions() - pos0
    disp -= np.mean(disp, axis=0, keepdims=True)
    syms = np.array(sc.get_chemical_symbols())
    sp_rmsd = {str(el): round(float(np.sqrt(np.mean(np.sum(disp[syms == el] ** 2, axis=1)))), 4) for el in sorted(set(syms))}
    passed = mean_rmsd < 0.25 and max_rmsd < 0.35
    print(
        f"[p8-4 MD] {name:16s} @ {int(temp_k):3d}K ({n_steps*dt_fs/1000:.0f} ps): "
        f"mean_RMSD={mean_rmsd:.4f} A, max={max_rmsd:.4f} A, T={mean_t:.0f}K | {'PASS' if passed else 'FAIL'} ({round(time.time()-t0,1)}s)",
        flush=True,
    )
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
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ensure_deps()
    import torch
    from ase import Atoms
    from ase.filters import FrechetCellFilter
    from ase.optimize import BFGS
    from mace.calculators import mace_mp

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[p8-4 MD] Loading MACE-MP-0 medium on {device}...", flush=True)
    calc = mace_mp(model="medium", dispersion=False, default_dtype="float32", device=device)

    doc = json.loads(TARGETS_JSON)
    results = []
    out_file = OUT_DIR / "phase8_stage4_md_results.json"
    for r in doc["results"]:
        at = Atoms(r["symbols_sym"], cell=r["cell_sym"], scaled_positions=r["scaled_pos_sym"], pbc=True)
        # 2x2x1 supercell: 48 atoms for bilayer RP (c ~ 21 A!), 32 atoms for 2H-NaCrN2 (c ~ 11.7 A)
        sc = at.repeat((2, 2, 1))
        sc.calc = calc
        BFGS(FrechetCellFilter(sc), logfile=None).run(fmax=0.02, steps=60)
        results.append(run_nvt_md(r["name"], sc, calc, temp_k=300.0, n_steps=4000, dt_fs=2.5))
        results.append(run_nvt_md(r["name"], sc, calc, temp_k=600.0, n_steps=2000, dt_fs=2.5))
        out_file.write_text(json.dumps({"device": device, "results": results, "total_elapsed_s": round(time.time() - t0, 1)}, indent=2))
    print(f"[p8-4 MD] ALL 10 TRAJECTORIES DONE in {round(time.time() - t0, 1)}s!", flush=True)


if __name__ == "__main__":
    main()
