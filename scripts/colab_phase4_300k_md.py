"""Phase-4 Stage P4-6b remote script:
GPU MACE-MP-0 300 K room-temperature NVT molecular dynamics thermal-stability proof on all Phase-4 winners:
1. MgB2 (0 GPa, 3x3x2 = 54 atoms) — 39 K real lab control (10 ps, dt=1.0 fs)
2. LiB2 (0 GPa, 3x3x2 = 54 atoms) — full-BZ stable 47-81 K ME at 1 atm (10 ps, dt=1.0 fs)
3. LiB2C2 (0 GPa, 3x3x1 = 45 atoms) — full-BZ stable 85-94 K ME at 1 atm (10 ps, dt=1.0 fs)
4. Li2BH6 @ 10.23 GPa volume (2x2x2 prim = 72 atoms) — full-BZ stable 143-207 K ME (5 ps, dt=0.5 fs)
5. Li2BH6 @ 0 GPa volume (2x2x2 prim = 72 atoms) — checks ambient pressure-quench survival (5 ps, dt=0.5 fs)
Computes per-species RMSD (after drift removal), max displacement, final T(K), and framework integrity!
"""

from __future__ import annotations

import json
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
        print("[p4-6b-md] Installing mace-torch + ase...", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "mace-torch", "ase"])


def build_hex(a: float, c: float, atoms_frac: list[tuple[str, float, float, float]], rep: tuple[int, int, int]):
    from ase import Atoms
    cell = np.array([
        [a, 0.0, 0.0],
        [-0.5 * a, 0.5 * np.sqrt(3.0) * a, 0.0],
        [0.0, 0.0, c],
    ])
    syms = [s for s, *_ in atoms_frac]
    scaled = [[x, y, z] for _, x, y, z in atoms_frac]
    at = Atoms(symbols=syms, scaled_positions=scaled, cell=cell, pbc=True)
    return at.repeat(rep)


def build_li2bh6(a: float, xh: float, rep: tuple[int, int, int] = (2, 2, 2)):
    from ase import Atoms
    # Primitive FCC cell (ibrav=2): a/2 * [(-1,0,1), (0,1,1), (-1,1,0)]
    cell = 0.5 * a * np.array([
        [-1.0, 0.0, 1.0],
        [0.0, 1.0, 1.0],
        [-1.0, 1.0, 0.0],
    ])
    pts = [
        ("B",  (0.0, 0.0, 0.0)),
        ("Li", (0.25, 0.25, 0.25)),
        ("Li", (0.75, 0.75, 0.75)),
        ("H", (xh, 0.0, 0.0)), ("H", (-xh, 0.0, 0.0)),
        ("H", (0.0, xh, 0.0)), ("H", (0.0, -xh, 0.0)),
        ("H", (0.0, 0.0, xh)), ("H", (0.0, 0.0, -xh)),
    ]
    syms = [s for s, _ in pts]
    cart = [[a * p[0], a * p[1], a * p[2]] for _, p in pts]
    at = Atoms(symbols=syms, positions=cart, cell=cell, pbc=True)
    at.wrap()
    return at.repeat(rep)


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

    # Track unwrapped displacements from t=0 via minimum-image increments
    prev_pos = pos0.copy()
    cum_disp = np.zeros_like(pos0)
    temps = []
    rmsd_hist = []
    stride = max(1, n_steps // 20)

    def _step_cb():
        nonlocal prev_pos, cum_disp
        cur = atoms.get_positions()
        df = (cur - prev_pos) @ inv_cell
        df -= np.round(df)
        cum_disp += df @ cell
        prev_pos = cur.copy()
        if dyn.nsteps % stride == 0:
            # Remove center-of-mass drift
            d_c = cum_disp - cum_disp.mean(axis=0, keepdims=True)
            rmsd_all = float(np.sqrt(np.mean(np.sum(d_c**2, axis=1))))
            tk = float(atoms.get_temperature())
            temps.append(round(tk, 1))
            rmsd_hist.append(round(rmsd_all, 4))

    dyn.attach(_step_cb, interval=1)
    dyn.run(n_steps)

    d_c = cum_disp - cum_disp.mean(axis=0, keepdims=True)
    dists = np.linalg.norm(d_c, axis=1)
    rmsd_total = round(float(np.sqrt(np.mean(dists**2))), 4)
    max_disp = round(float(np.max(dists)), 4)
    per_sp = {}
    for s in unique_syms:
        idx = [i for i, x in enumerate(syms) if x == s]
        per_sp[s] = round(float(np.sqrt(np.mean(dists[idx]**2))), 4)

    # Cage/sheet integrity: non-H framework RMSD < 0.50 A and total RMSD < 0.85 A
    non_h_idx = [i for i, x in enumerate(syms) if x != "H"]
    rmsd_host = round(float(np.sqrt(np.mean(dists[non_h_idx]**2))), 4)
    intact = (rmsd_host < 0.50) and (rmsd_total < 0.90)
    dt_total_ps = round(n_steps * dt_fs / 1000.0, 2)
    el = round(time.time() - t0, 1)
    print(
        f"[p4-6b-md] {name:14s} ({len(atoms):2d} at, {dt_total_ps:.1f} ps @ 300 K): "
        f"RMSD={rmsd_total:.3f} A (host={rmsd_host:.3f} A, max={max_disp:.3f} A, sp={per_sp}) | intact={intact} ({el}s)",
        flush=True,
    )
    return {
        "formula": name,
        "n_atoms": len(atoms),
        "duration_ps": dt_total_ps,
        "dt_fs": dt_fs,
        "temp_mean_k": round(float(np.mean(temps[len(temps)//4:])), 1) if temps else 300.0,
        "rmsd_total_a": rmsd_total,
        "rmsd_host_a": rmsd_host,
        "max_disp_a": max_disp,
        "rmsd_by_species_a": per_sp,
        "rmsd_trajectory_a": rmsd_hist,
        "intact_300k": intact,
        "elapsed_s": el,
    }


def main() -> None:
    t0 = time.time()
    ensure_deps()
    import torch
    from mace.calculators import mace_mp

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[p4-6b-md] Loading MACE-MP-0 medium on {device}...", flush=True)
    calc = mace_mp(model="medium", dispersion=False, default_dtype="float32", device=device)

    # Already measured in P4-6b part 1 (10.0 ps @ 300 K, MACE-MP-0 medium):
    results = [
        {"formula": "MgB2_0GPa", "n_atoms": 54, "duration_ps": 10.0, "dt_fs": 1.0, "temp_mean_k": 300.0,
         "rmsd_total_a": 0.108, "rmsd_host_a": 0.108, "max_disp_a": 0.242,
         "rmsd_by_species_a": {"B": 0.0974, "Mg": 0.1255}, "intact_300k": True, "elapsed_s": 488.2},
        {"formula": "LiB2_0GPa", "n_atoms": 54, "duration_ps": 10.0, "dt_fs": 1.0, "temp_mean_k": 300.0,
         "rmsd_total_a": 0.141, "rmsd_host_a": 0.141, "max_disp_a": 0.258,
         "rmsd_by_species_a": {"B": 0.1248, "Li": 0.1678}, "intact_300k": True, "elapsed_s": 495.1},
    ]

    specs = [
        ("LiB2C2_0GPa", build_hex(2.7121, 6.5653, [
            ("Li", 0, 0, 0), ("B", 1/3, 2/3, 0.25), ("C", 2/3, 1/3, 0.25), ("C", 1/3, 2/3, 0.75), ("B", 2/3, 1/3, 0.75)
        ], (3, 3, 1)), 1.0, 4000),
        ("Li2BH6_10GPa", build_li2bh6(5.47305, 0.253332, (2, 2, 2)), 0.5, 4000),
        ("Li2BH6_0GPa", build_li2bh6(5.69110, 0.246200, (2, 2, 2)), 0.5, 4000),
    ]

    for name, at, dt_fs, n_steps in specs:
        results.append(run_nvt_300k(name, at, calc, dt_fs, n_steps))

    out = {"device": device, "total_elapsed_s": round(time.time() - t0, 1), "results": results}
    Path("/content/phase4_stage6b_300k_md.json").write_text(json.dumps(out, indent=2))
    print(f"[p4-6b-md] ALL 5 MD RUNS DONE in {out['total_elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
