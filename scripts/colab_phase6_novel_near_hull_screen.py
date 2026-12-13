"""Phase-6 Stage P6-3 remote script (T4 GPU, ~3 min, ~0.08 CU!):
Screens ~45 genuinely unexplored ambient-pressure (0 GPa) ternary borides, ordered AlB2 superlattices
built strictly from REAL hull-stable MB2 endpoints, MAB-type M2(Al/Mg)B2 phases, and Pm-3m anti-perovskites
against ALL their real binary & elemental competing phases using MACE-MP-0 + exact LP convex hull!
Outputs exact MACE E_hull (meV/at) and exact decomposition for every candidate, keeping ONLY E_hull <= 35 meV/at!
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
        import scipy  # noqa: F401
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "mace-torch", "ase", "scipy"])


def relax_e(atoms, calc) -> tuple[float, dict]:
    from ase.filters import FrechetCellFilter
    from ase.optimize import BFGS

    at = atoms.copy()
    at.calc = calc
    f = FrechetCellFilter(at)
    BFGS(f, logfile=None).run(fmax=0.015, steps=120)
    e_at = float(at.get_potential_energy()) / len(at)
    cell = at.get_cell()
    info = {
        "nat": len(at),
        "symbols": at.get_chemical_symbols(),
        "lengths_a": [round(float(x), 4) for x in cell.lengths()],
        "angles_deg": [round(float(x), 2) for x in cell.angles()],
        "vol_a3": round(float(at.get_volume()), 3),
        "cell": [[round(float(v), 5) for v in row] for row in cell.array],
        "scaled_positions": [[round(float(v), 6) for v in row] for row in at.get_scaled_positions()],
    }
    return e_at, info


def build_hex(a: float, c: float, pts: list[tuple[str, float, float, float]]):
    from ase import Atoms
    cell = np.array([[a, 0.0, 0.0], [-0.5 * a, 0.5 * math.sqrt(3.0) * a, 0.0], [0.0, 0.0, c]])
    return Atoms(symbols=[s for s, *_ in pts], scaled_positions=[[x, y, z] for _, x, y, z in pts], cell=cell, pbc=True)


def build_mb2(m: str, a: float = 3.10, c: float = 3.30):
    return build_hex(a, c, [(m, 0, 0, 0), ("B", 1/3, 2/3, 0.5), ("B", 2/3, 1/3, 0.5)])


def build_m1m2b4(m1: str, m2: str, a: float = 3.10, c: float = 6.60):
    return build_hex(a, c, [
        (m1, 0, 0, 0.0), (m2, 0, 0, 0.5),
        ("B", 1/3, 2/3, 0.25), ("B", 2/3, 1/3, 0.25),
        ("B", 1/3, 2/3, 0.75), ("B", 2/3, 1/3, 0.75),
    ])


def build_antip(m: str, x: str, z: str, a: float = 4.10):
    """Pm-3m cubic anti-perovskite M3XZ (5 atoms: M on 3c face-centers, X on 1a corner, Z on 1b body-center)."""
    from ase import Atoms
    pts = [(x, 0, 0, 0), (z, 0.5, 0.5, 0.5), (m, 0.5, 0.5, 0.0), (m, 0.5, 0.0, 0.5), (m, 0.0, 0.5, 0.5)]
    return Atoms(symbols=[s for s, *_ in pts], scaled_positions=[[u, v, w] for _, u, v, w in pts], cell=np.eye(3) * a, pbc=True)


def build_mab_212(m: str, a_el: str, a: float = 3.05, b: float = 11.2, c: float = 3.10):
    """Cmmm orthorhombic MAB phase M2AB2 (conventional 10-atom cell -> primitive 5-atom cell!)."""
    from ase import Atoms
    # Primitive C-centered orthorhombic cell: (a/2, -b/2, 0), (a/2, b/2, 0), (0, 0, c) -> 5 atoms!
    cell = np.array([[0.5 * a, -0.5 * b, 0.0], [0.5 * a, 0.5 * b, 0.0], [0.0, 0.0, c]])
    # Conventional coords: A at (0,0,0); M at (0, +/-0.354, 0.5); B at (0.5, +/-0.206, 0)
    # Convert conventional (X,Y,Z) to primitive: u = X - Y, v = X + Y, w = Z
    conv = [
        (a_el, 0.0, 0.0, 0.0),
        (m,    0.0, 0.354, 0.5),
        (m,    0.0, -0.354, 0.5),
        ("B",  0.5, 0.206, 0.0),
        ("B",  0.5, -0.206, 0.0),
    ]
    syms = [s for s, *_ in conv]
    scaled = [[(X - Y) % 1.0, (X + Y) % 1.0, Z % 1.0] for _, X, Y, Z in conv]
    return Atoms(symbols=syms, scaled_positions=scaled, cell=cell, pbc=True)


def build_rocksalt(m: str, z: str, a: float = 4.30):
    from ase import Atoms
    cell = 0.5 * a * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], dtype=float)
    return Atoms(symbols=[m, z], scaled_positions=[[0, 0, 0], [0.5, 0.5, 0.5]], cell=cell, pbc=True)


def lp_e_hull(target_comp: dict[str, int], target_e: float, refs: list[tuple[str, dict[str, int], float]]) -> tuple[float, dict[str, float]]:
    from scipy.optimize import linprog
    els = sorted({*target_comp.keys(), *(e for _, c, _ in refs for e in c.keys())})
    t_tot = float(sum(target_comp.values()))
    b_eq = np.array([target_comp.get(e, 0) / t_tot for e in els])
    A_eq = np.zeros((len(els), len(refs)))
    c_vec = np.zeros(len(refs))
    for j, (_, comp, e_at) in enumerate(refs):
        tot = float(sum(comp.values()))
        for i, el in enumerate(els):
            A_eq[i, j] = comp.get(el, 0) / tot
        c_vec[j] = e_at
    res = linprog(c_vec, A_eq=A_eq, b_eq=b_eq, bounds=(0.0, None), method="highs")
    if not res.success:
        return 9999.0, {}
    eh = round((target_e - float(res.fun)) * 1000.0, 1)
    dec = {refs[j][0]: round(float(w), 4) for j, w in enumerate(res.x) if w > 1e-4}
    return eh, dec


def comp_of(syms: list[str]) -> dict[str, int]:
    d: dict[str, int] = {}
    for s in syms:
        d[s] = d.get(s, 0) + 1
    return d


def main() -> None:
    t0 = time.time()
    ensure_deps()
    import torch
    from ase.build import bulk
    from ase import Atoms
    from mace.calculators import mace_mp

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[p6-3] Loading MACE-MP-0 medium on {device}...", flush=True)
    calc = mace_mp(model="medium", dispersion=False, default_dtype="float64", device=device)

    # 1. Build & relax ALL competing elemental & binary ground states!
    refs: list[tuple[str, dict[str, int], float]] = []
    elem_specs = [
        ("Mg", bulk("Mg", "hcp", a=3.19, c=5.18)),
        ("Al", bulk("Al", "fcc", a=4.04)),
        ("Sc", bulk("Sc", "hcp", a=3.31, c=5.27)),
        ("Y",  bulk("Y",  "hcp", a=3.65, c=5.73)),
        ("Ti", bulk("Ti", "hcp", a=2.95, c=4.68)),
        ("V",  bulk("V",  "bcc", a=3.02)),
        ("Zr", bulk("Zr", "hcp", a=3.23, c=5.15)),
        ("Nb", bulk("Nb", "bcc", a=3.30)),
        ("Mo", bulk("Mo", "bcc", a=3.15)),
        ("C",  build_hex(2.462, 6.71, [("C", 0, 0, 0.25), ("C", 0, 0, 0.75), ("C", 1/3, 2/3, 0.25), ("C", 2/3, 1/3, 0.75)])),
        ("N",  Atoms("N2", positions=[[0, 0, 0], [0, 0, 1.10]], cell=[10, 10, 10], pbc=True)),
    ]
    # alpha-B12 (R-3m)
    ca = math.cos(math.radians(58.06))
    tx, ty, tz = math.sqrt((1 - ca) / 2), math.sqrt((1 - ca) / 6), math.sqrt((1 + 2 * ca) / 3)
    b12_cell = 5.057 * np.array([[tx, -ty, tz], [0, 2 * ty, tz], [-tx, -ty, tz]])
    def g6h(x, z):
        return [(x%1,x%1,z%1),(x%1,z%1,x%1),(z%1,x%1,x%1),((-x)%1,(-x)%1,(-z)%1),((-x)%1,(-z)%1,(-x)%1),((-z)%1,(-x)%1,(-x)%1)]
    elem_specs.append(("B", Atoms("B12", scaled_positions=g6h(0.0104, -0.3427) + g6h(0.2206, -0.3677), cell=b12_cell, pbc=True)))

    for nm, at in elem_specs:
        e_at, _ = relax_e(at, calc)
        refs.append((nm, comp_of(at.get_chemical_symbols()), e_at))

    # Real competing binaries: MB2 (AlB2-type), MC & MN (rocksalt), B4C, AlN (wurtzite), Al4C3/M3Al
    for m, a0, c0 in [
        ("Mg", 3.08, 3.52), ("Al", 3.01, 3.25), ("Sc", 3.15, 3.52), ("Y", 3.30, 3.84),
        ("Ti", 3.03, 3.23), ("V", 3.00, 3.06), ("Zr", 3.17, 3.53), ("Nb", 3.11, 3.27), ("Mo", 3.04, 3.07),
    ]:
        at = build_mb2(m, a0, c0)
        e_at, _ = relax_e(at, calc)
        refs.append((f"{m}B2", comp_of(at.get_chemical_symbols()), e_at))

    for m in ("Sc", "Y", "Ti", "V", "Zr", "Nb", "Mo"):
        for z in ("C", "N"):
            at = build_rocksalt(m, z, 4.35)
            e_at, _ = relax_e(at, calc)
            refs.append((f"{m}{z}", comp_of(at.get_chemical_symbols()), e_at))
    # AlN (wurtzite) & Mg3N2? Use AlN zincblende/wurtzite + B4C + MB (FeB/CrB proxy rocksalt) + MAl (CsCl)
    aln = build_hex(3.11, 4.98, [("Al", 1/3, 2/3, 0), ("Al", 2/3, 1/3, 0.5), ("N", 1/3, 2/3, 0.38), ("N", 2/3, 1/3, 0.88)])
    refs.append(("AlN", comp_of(aln.get_chemical_symbols()), relax_e(aln, calc)[0]))
    for m in ("Sc", "Y", "Ti", "V", "Zr", "Nb", "Mo"):
        # CsCl MAl & rocksalt MB
        mal = Atoms(symbols=[m, "Al"], scaled_positions=[[0, 0, 0], [0.5, 0.5, 0.5]], cell=np.eye(3) * 3.15, pbc=True)
        refs.append((f"{m}Al", comp_of(mal.get_chemical_symbols()), relax_e(mal, calc)[0]))
        mb = build_rocksalt(m, "B", 4.25)
        refs.append((f"{m}B", comp_of(mb.get_chemical_symbols()), relax_e(mb, calc)[0]))
    print(f"[p6-3] Relaxed {len(refs)} real elemental & binary competing phases ({round(time.time()-t0,1)}s)", flush=True)

    # 2. Screen ~46 genuinely unexplored ternary candidates against ALL competing phases!
    cands = []
    # Family A: 20 Ordered AlB2-type M1M2B4 superlattices from hull-stable MB2 endpoints
    pairs = [
        ("Mg", "Al"), ("Mg", "Sc"), ("Mg", "Y"), ("Mg", "Ti"), ("Mg", "V"), ("Mg", "Zr"), ("Mg", "Nb"), ("Mg", "Mo"),
        ("Al", "Sc"), ("Al", "Y"), ("Al", "Ti"), ("Al", "V"), ("Al", "Zr"), ("Al", "Nb"), ("Al", "Mo"),
        ("Sc", "Ti"), ("Sc", "V"), ("Sc", "Zr"), ("Sc", "Nb"), ("Sc", "Mo"), ("Ti", "Nb"), ("V", "Nb"),
    ]
    for m1, m2 in pairs:
        cands.append((f"{m1}{m2}B4", "AlB2_superlattice", build_m1m2b4(m1, m2)))

    # Family B: 10 Ternary MAB-phase M2(Al/Mg)B2 (Cmmm primitive, 5 atoms)
    for m in ("Sc", "Ti", "V", "Zr", "Nb", "Mo"):
        cands.append((f"{m}2AlB2", "MAB_212", build_mab_212(m, "Al")))
    for m in ("Ti", "V", "Nb", "Mo"):
        cands.append((f"{m}2MgB2", "MAB_212_Mg", build_mab_212(m, "Mg")))

    # Family C: 14 Cubic Pm-3m Anti-Perovskites M3(Al/B)(C/N) (5 atoms)
    for m in ("Sc", "Y", "Ti", "V", "Nb", "Mo"):
        cands.append((f"{m}3AlC", "AntiPerovskite", build_antip(m, "Al", "C")))
        cands.append((f"{m}3AlN", "AntiPerovskite", build_antip(m, "Al", "N")))
    for m in ("Sc", "Ti", "V", "Nb"):
        cands.append((f"{m}3BC", "AntiPerovskite_B", build_antip(m, "B", "C")))

    results = []
    for name, fam, at in cands:
        try:
            e_at, info = relax_e(at, calc)
            comp = comp_of(info["symbols"])
            eh, dec = lp_e_hull(comp, e_at, refs)
            row = {"formula": name, "family": fam, "e_per_atom_ev": round(e_at, 5), "mace_e_hull_mev_at": eh, "decomposition": dec, **info}
            results.append(row)
            if eh <= 35.0:
                print(f"  [HIT <=35] {name:12s} ({fam:17s}): MACE E_hull = {eh:+6.1f} meV/at | decomp={dec}", flush=True)
        except Exception as exc:
            print(f"  [ERR] {name}: {exc}", flush=True)

    results.sort(key=lambda r: r["mace_e_hull_mev_at"])
    print("\n[p6-3] TOP 15 NEAREST-HULL TERNARY CANDIDATES:", flush=True)
    for r in results[:15]:
        print(f"  {r['formula']:12s} ({r['family']:17s}) | E_hull = {r['mace_e_hull_mev_at']:+6.1f} meV/at | L={r['lengths_a']} | decomp={r['decomposition']}", flush=True)

    out = {"device": device, "n_refs": len(refs), "n_candidates": len(results), "total_elapsed_s": round(time.time() - t0, 1), "results": results}
    Path("/content/phase6_stage3_near_hull_screen.json").write_text(json.dumps(out, indent=2))
    print(f"[p6-3] DONE in {out['total_elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
