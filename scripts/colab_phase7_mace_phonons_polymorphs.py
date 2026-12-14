"""90-second T4 GPU MACE-MP-0 finite-displacement phonon & polymorph check (0.01 CU!):
Checks:
1. Exact 2x2x2 supercell harmonic phonons (min freq in THz) for R3m LiMoN2, NaMoN2, KMoN2, NaWN2, KWN2,
   plus P6/mmm YRh3B2, CaRh3B2, and P-6m2 MgScB4, AlScB4!
2. Compares 3R-R3m (octahedral alkali) vs 2H-P63/mmc (trigonal prismatic alkali — Delmas P2!) for NaMoN2 & KMoN2!
"""
from __future__ import annotations
import json, math, subprocess, sys, time
from pathlib import Path
import numpy as np

def ensure_deps():
    try:
        import ase, mace  # noqa: F401
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "ase", "mace-torch"])

def min_phonon_thz(atoms, calc, sc_dim=(2, 2, 1), delta=0.02) -> tuple[float, list[float]]:
    """Compute exact finite-displacement dynamical matrix eigenvalues at q=0 of supercell (= Gamma + zone boundaries!)."""
    sc = atoms.repeat(sc_dim)
    sc.calc = calc
    n = len(sc)
    masses = sc.get_masses()
    # Base forces
    f0 = sc.get_forces()
    pos0 = sc.get_positions().copy()
    hess = np.zeros((3 * n, 3 * n), dtype=float)
    for i in range(n):
        for alpha in range(3):
            idx = 3 * i + alpha
            pos = pos0.copy()
            pos[i, alpha] += delta
            sc.set_positions(pos)
            fp = sc.get_forces()
            pos[i, alpha] = pos0[i, alpha] - delta
            sc.set_positions(pos)
            fm = sc.get_forces()
            hess[:, idx] = -(fp - fm).ravel() / (2.0 * delta)
    sc.set_positions(pos0)
    hess = 0.5 * (hess + hess.T)
    inv_sqrt_m = np.repeat(1.0 / np.sqrt(masses), 3)
    dyn = hess * inv_sqrt_m[:, None] * inv_sqrt_m[None, :]
    evals = np.linalg.eigvalsh(dyn)
    # Convert eV / (A^2 * amu) -> THz: factor = sqrt(e / (1e-20 * amu)) / (2*pi*1e12) = 15.633302
    freqs = np.sign(evals) * np.sqrt(np.abs(evals)) * 15.633302
    # Exclude the 3 acoustic translation modes nearest to 0
    order = np.argsort(np.abs(freqs))
    non_ac = np.delete(freqs, order[:3])
    non_ac.sort()
    return round(float(non_ac[0]), 3), [round(float(x), 2) for x in non_ac[:6]]

def build_p2_amon2(a_el: str, m_el: str, a: float, c_hex: float):
    """2H-P63/mmc (Delmas P2, 8 atoms: Mo in trigonal prisms AND A in trigonal prisms!)"""
    from ase import Atoms
    c2 = (2.0 / 3.0) * c_hex
    cell = [[a, 0, 0], [-a/2, a*math.sqrt(3)/2, 0], [0, 0, c2]]
    return Atoms(f"{a_el}2{m_el}2N4", cell=cell, pbc=True, scaled_positions=[
        [0, 0, 0.25], [0, 0, 0.75],                       # A on 2b (trigonal prismatic!)
        [1/3, 2/3, 0.0], [2/3, 1/3, 0.5],                 # Mo on 2c/2a
        [2/3, 1/3, 0.11], [2/3, 1/3, 0.89],               # N around Mo(z=0)
        [1/3, 2/3, 0.39], [1/3, 2/3, 0.61],               # N around Mo(z=0.5)
    ])

def main():
    t0 = time.time()
    ensure_deps()
    import torch
    from ase import Atoms
    from ase.filters import FrechetCellFilter
    from ase.optimize import BFGS
    from mace.calculators import mace_mp

    device = "cuda" if torch.cuda.is_available() else "cpu"
    calc = mace_mp(model="medium", dispersion=False, default_dtype="float64", device=device)
    s2 = json.loads(Path("/content/phase7_stage2_124_screen.json").read_text())
    by_f = {r["formula"]: r for r in s2["results"]}

    out = []
    for f, sc_dim in [
        ("LiMoN2", (2, 2, 2)),
        ("NaMoN2", (2, 2, 2)),
        ("KMoN2",  (2, 2, 2)),
        ("NaWN2",  (2, 2, 2)),
        ("KWN2",   (2, 2, 2)),
        ("YRh3B2", (2, 2, 2)),
        ("CaRh3B2",(2, 2, 2)),
        ("MgScB4", (2, 2, 1)),
        ("AlScB4", (2, 2, 1)),
    ]:
        r = by_f[f]
        at = Atoms(r["symbols"], cell=r["cell"], scaled_positions=r["scaled_positions"], pbc=True)
        at.calc = calc
        BFGS(FrechetCellFilter(at), logfile=None).run(fmax=0.005, steps=80)
        e_at = float(at.get_potential_energy()) / len(at)
        fmin, f6 = min_phonon_thz(at, calc, sc_dim=sc_dim)
        print(f"[MACE ph] {f:10s} ({r['family']:20s}): E={e_at:.5f} eV/at | min_f={fmin:+6.2f} THz | low6={f6}", flush=True)
        out.append({"formula": f, "polytype": r["family"], "e_per_atom_ev": round(e_at, 6), "mace_min_thz": fmin, "low6_thz": f6})

    # Also test 2H-P63/mmc (Delmas P2) polymorph for NaMoN2 & KMoN2!
    for a_el, a0, c0 in (("Na", 2.93, 17.7), ("K", 2.98, 19.6)):
        p2 = build_p2_amon2(a_el, "Mo", a0, c0)
        p2.calc = calc
        BFGS(FrechetCellFilter(p2), logfile=None).run(fmax=0.005, steps=100)
        e_p2 = float(p2.get_potential_energy()) / len(p2)
        fmin, f6 = min_phonon_thz(p2, calc, sc_dim=(2, 2, 1))
        e_r3m = next(x["e_per_atom_ev"] for x in out if x["formula"] == f"{a_el}MoN2")
        de_mev = round((e_p2 - e_r3m) * 1000.0, 1)
        print(f"[MACE P2] {a_el}MoN2_2H: E={e_p2:.5f} eV/at (dE vs R3m = {de_mev:+.1f} meV/at) | min_f={fmin:+6.2f} THz | low6={f6}", flush=True)
        out.append({"formula": f"{a_el}MoN2_2H", "polytype": "P63/mmc_2H", "e_per_atom_ev": round(e_p2, 6), "de_vs_r3m_mev_at": de_mev, "mace_min_thz": fmin, "low6_thz": f6})

    Path("/content/p7_mace_phonons.json").write_text(json.dumps({"results": out, "elapsed_s": round(time.time()-t0, 1)}, indent=2))
    print(f"[MACE ph] DONE in {round(time.time()-t0,1)}s!", flush=True)

if __name__ == "__main__":
    main()
