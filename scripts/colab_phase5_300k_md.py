"""Phase-5 Stage P5-5 remote script (T4 GPU, ~6 min, ~0.15 CU):
300 K room-temperature MACE-MP-0 NVT molecular dynamics thermal-stability proof on all new Phase-5 winners:
1. MgLiB4_0GPa   (Mg_{0.5}Li_{0.5}B2, 3x3x1 = 54 atoms, 5.0 ps, dt=1.0 fs @ 300 K)
2. Li2BH6_6p2GPa (a=5.5290 A, 2x2x2 prim = 72 atoms, 2.0 ps, dt=0.5 fs @ 300 K — verifies stability at 6.23 GPa!)
3. CaB3C7_0GPa   (novel lead-free 39e B-C clathrate, 2x2x2 prim = 88 atoms, 3.0 ps, dt=1.0 fs @ 300 K)
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path
import numpy as np


def ensure_deps() -> None:
    try:
        import mace  # noqa: F401
        import ase  # noqa: F401
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "mace-torch", "ase"])


def build_mglib4(rep=(3, 3, 1)):
    from ase import Atoms
    a, c = 3.0045, 6.7760
    cell = np.array([[a, 0.0, 0.0], [-0.5 * a, 0.5 * math.sqrt(3.0) * a, 0.0], [0.0, 0.0, c]])
    pts = [
        ("Mg", 0, 0, 0), ("Li", 0, 0, 0.5),
        ("B", 1/3, 2/3, 0.25), ("B", 2/3, 1/3, 0.25),
        ("B", 1/3, 2/3, 0.75), ("B", 2/3, 1/3, 0.75),
    ]
    return Atoms(symbols=[s for s, *_ in pts], scaled_positions=[[x, y, z] for _, x, y, z in pts], cell=cell, pbc=True).repeat(rep)


def build_li2bh6(a: float, xh: float, rep=(2, 2, 2)):
    from ase import Atoms
    cell = 0.5 * a * np.array([[-1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [-1.0, 1.0, 0.0]])
    pts = [
        ("B", (0, 0, 0)), ("Li", (0.25, 0.25, 0.25)), ("Li", (0.75, 0.75, 0.75)),
        ("H", (xh, 0, 0)), ("H", (-xh, 0, 0)), ("H", (0, xh, 0)), ("H", (0, -xh, 0)), ("H", (0, 0, xh)), ("H", (0, 0, -xh)),
    ]
    at = Atoms(symbols=[s for s, _ in pts], positions=[[a * p[0], a * p[1], a * p[2]] for _, p in pts], cell=cell, pbc=True)
    at.wrap()
    return at.repeat(rep)


def build_cab3c7(rep=(2, 2, 2)):
    from ase import Atoms
    cell = np.array([
        [-3.477353, 0.000000, 3.477353],
        [-0.048689, 3.428663, 3.428663],
        [-3.477353, 3.477353, 0.000000],
    ])
    syms = ["Ca", "B", "B", "B", "C", "C", "C", "C", "C", "C", "C"]
    frac = [
        [0.002164, 0.993508, 0.002164],
        [0.759404, 0.721789, 0.759404],
        [0.247490, 0.257529, 0.247490],
        [0.612313, 0.163062, 0.612313],
        [0.386443, 0.840671, 0.386443],
        [0.621275, 0.602226, 0.621275],
        [0.371409, 0.405588, 0.371409],
        [0.621275, 0.602226, 0.155224],
        [0.371409, 0.405588, 0.851593],
        [0.155224, 0.602226, 0.621275],
        [0.851593, 0.405588, 0.371409],
    ]
    return Atoms(symbols=syms, scaled_positions=frac, cell=cell, pbc=True).repeat(rep)


def run_nvt_300k(name: str, atoms, calc, dt_fs: float, n_steps: int) -> dict:
    from ase import units
    from ase.md.langevin import Langevin
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary

    t0 = time.time()
    atoms = atoms.copy()
    atoms.calc = calc
    pos0 = atoms.get_positions().copy()
    cell = atoms.get_cell().array
    inv_cell = np.linalg.inv(cell)
    syms = atoms.get_chemical_symbols()
    unique_syms = sorted(set(syms))

    MaxwellBoltzmannDistribution(atoms, temperature_K=300.0, rng=np.random.default_rng(42))
    Stationary(atoms)
    dyn = Langevin(atoms, dt_fs * units.fs, temperature_K=300.0, friction=0.02 / units.fs, rng=np.random.default_rng(42))

    prev_pos = pos0.copy()
    cum_disp = np.zeros_like(pos0)
    temps = []
    stride = max(1, n_steps // 20)

    def _step_cb():
        nonlocal prev_pos, cum_disp
        cur = atoms.get_positions()
        df = (cur - prev_pos) @ inv_cell
        df -= np.round(df)
        cum_disp += df @ cell
        prev_pos = cur.copy()
        if dyn.nsteps % stride == 0:
            temps.append(round(float(atoms.get_temperature()), 1))

    dyn.attach(_step_cb, interval=1)
    dyn.run(n_steps)

    d_c = cum_disp - cum_disp.mean(axis=0, keepdims=True)
    dists = np.linalg.norm(d_c, axis=1)
    rmsd_total = round(float(np.sqrt(np.mean(dists**2))), 4)
    max_disp = round(float(np.max(dists)), 4)
    per_sp = {s: round(float(np.sqrt(np.mean(dists[[i for i, x in enumerate(syms) if x == s]]**2))), 4) for s in unique_syms}
    non_h_idx = [i for i, x in enumerate(syms) if x != "H"]
    rmsd_host = round(float(np.sqrt(np.mean(dists[non_h_idx]**2))), 4)
    intact = (rmsd_host < 0.50) and (rmsd_total < 0.90)
    dt_ps = round(n_steps * dt_fs / 1000.0, 2)
    el = round(time.time() - t0, 1)
    print(f"[p5-5-md] {name:14s} ({len(atoms):2d} at, {dt_ps:.1f} ps @ 300 K): RMSD={rmsd_total:.3f} A (host={rmsd_host:.3f} A, max={max_disp:.3f} A, sp={per_sp}) | intact={intact} ({el}s)", flush=True)
    return {
        "formula": name, "n_atoms": len(atoms), "duration_ps": dt_ps, "dt_fs": dt_fs,
        "temp_mean_k": round(float(np.mean(temps[len(temps)//4:])), 1) if temps else 300.0,
        "rmsd_total_a": rmsd_total, "rmsd_host_a": rmsd_host, "max_disp_a": max_disp,
        "rmsd_by_species_a": per_sp, "intact_300k": intact, "elapsed_s": el,
    }


def main() -> None:
    t0 = time.time()
    ensure_deps()
    import torch
    from mace.calculators import mace_mp

    device = "cuda" if torch.cuda.is_available() else "cpu"
    calc = mace_mp(model="medium", dispersion=False, default_dtype="float32", device=device)

    specs = [
        ("MgLiB4_0GPa",   build_mglib4((3, 3, 1)),              1.0, 5000),
        ("Li2BH6_6p2GPa", build_li2bh6(5.5290, 0.25155, (2, 2, 2)), 0.5, 4000),
        ("CaB3C7_0GPa",   build_cab3c7((2, 2, 2)),              1.0, 3000),
    ]
    results = [run_nvt_300k(nm, at, calc, dt, ns) for nm, at, dt, ns in specs]
    out = {"device": device, "total_elapsed_s": round(time.time() - t0, 1), "results": results}
    Path("/content/phase5_stage5_300k_md.json").write_text(json.dumps(out, indent=2))
    print(f"[p5-5-md] ALL 3 MD RUNS DONE in {out['total_elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
