"""Phase-7 Stage P7-2 remote script (T4 GPU MACE-MP-0):
Massive near-hull (E_hull <= 30 meV/at) ambient-pressure screen of 124 genuinely unexplored/under-tested
candidates across 3 high-upside families against ~80 real elemental/binary/ternary competing ground states:
  1. Anti-site-proof layered nitrides & halide-nitrides: A M N2 (R3m, 30) + A M2 N2 Cl2 (15)
  2. Kagome flat-band & icosahedral frameworks: P6/mmm A M3 B2 (36) + Pm-3 M B12 (10)
  3. Covalent borocarbides & flat-sheet diborides: M B C (10) + M2 B C (8) + M1 M2 B4 (15)
Computes exact multi-phase LP E_hull + fast MACE anti-site swap energies on top A M N2 hits!
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

OUT_DIR = Path("/content/p7_stage2_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def ensure_deps() -> None:
    try:
        import ase  # noqa: F401
        import mace  # noqa: F401
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "ase", "mace-torch"])


def build_element(el: str):
    from ase.build import bulk
    from ase import Atoms
    if el == "N":
        return Atoms("N2", positions=[[0, 0, 0], [0, 0, 1.10]], cell=[10, 10, 10], pbc=True)
    if el == "Cl":
        return Atoms("Cl2", positions=[[0, 0, 0], [0, 0, 2.00]], cell=[10, 10, 10], pbc=True)
    if el == "C":
        cell = [[2.462, 0, 0], [-1.231, 2.132, 0], [0, 0, 6.71]]
        return Atoms("C4", cell=cell, pbc=True, scaled_positions=[[0, 0, 0.25], [0, 0, 0.75], [1/3, 2/3, 0.25], [2/3, 1/3, 0.75]])
    if el == "B":
        # alpha-B12 R-3m
        a, cos_ab = 5.057, 0.52903
        tx = math.sqrt((1.0 - cos_ab) / 2.0)
        ty = math.sqrt((1.0 - cos_ab) / 6.0)
        tz = math.sqrt((1.0 + 2.0 * cos_ab) / 3.0)
        cell = a * np.array([[tx, -ty, tz], [0.0, 2.0 * ty, tz], [-tx, -ty, tz]])
        def g6h(x, z):
            return [(x%1, x%1, z%1), (x%1, z%1, x%1), (z%1, x%1, x%1),
                    ((-x)%1, (-x)%1, (-z)%1), ((-x)%1, (-z)%1, (-x)%1), ((-z)%1, (-x)%1, (-x)%1)]
        return Atoms("B12", cell=cell, pbc=True, scaled_positions=g6h(0.0104, -0.3427) + g6h(0.2206, -0.3677))
    try:
        return bulk(el)
    except Exception:
        return bulk(el, "bcc", a=4.0)


def build_mb2(m: str, a: float = 3.10, c: float = 3.35):
    from ase import Atoms
    cell = [[a, 0, 0], [-a/2, a*math.sqrt(3)/2, 0], [0, 0, c]]
    return Atoms(f"{m}B2", cell=cell, pbc=True, scaled_positions=[[0, 0, 0], [1/3, 2/3, 0.5], [2/3, 1/3, 0.5]])


def build_rocksalt(m: str, x: str, a: float = 4.40):
    from ase import Atoms
    cell = [[0, a/2, a/2], [a/2, 0, a/2], [a/2, a/2, 0]]
    return Atoms(f"{m}{x}", cell=cell, pbc=True, scaled_positions=[[0, 0, 0], [0.5, 0.5, 0.5]])


def build_wc(m: str, x: str, a: float = 2.90, c: float = 2.85):
    from ase import Atoms
    cell = [[a, 0, 0], [-a/2, a*math.sqrt(3)/2, 0], [0, 0, c]]
    return Atoms(f"{m}{x}", cell=cell, pbc=True, scaled_positions=[[0, 0, 0], [1/3, 2/3, 0.5]])


def build_a3n(a_el: str, a: float = 4.5, c: float = 4.8):
    from ase import Atoms
    cell = [[a, 0, 0], [-a/2, a*math.sqrt(3)/2, 0], [0, 0, c]]
    return Atoms(f"N{a_el}3", cell=cell, pbc=True, scaled_positions=[[0, 0, 0], [0, 0, 0.5], [1/3, 2/3, 0], [2/3, 1/3, 0]])


def build_mb6(m: str, a: float = 4.15):
    from ase import Atoms
    pos = [[0, 0, 0], [0.5, 0.5, 0.2], [0.5, 0.5, 0.8], [0.5, 0.2, 0.5], [0.5, 0.8, 0.5], [0.2, 0.5, 0.5], [0.8, 0.5, 0.5]]
    return Atoms(f"{m}B6", cell=[[a, 0, 0], [0, a, 0], [0, 0, a]], pbc=True, scaled_positions=pos)


def build_nias(m: str, x: str, a: float = 3.35, c: float = 4.30):
    from ase import Atoms
    cell = [[a, 0, 0], [-a/2, a*math.sqrt(3)/2, 0], [0, 0, c]]
    return Atoms(f"{m}2{x}2", cell=cell, pbc=True, scaled_positions=[[0, 0, 0], [0, 0, 0.5], [1/3, 2/3, 0.25], [2/3, 1/3, 0.75]])


def build_mcl2_cdi2(m: str, x: str = "Cl", a: float = 3.60, c: float = 6.20):
    from ase import Atoms
    cell = [[a, 0, 0], [-a/2, a*math.sqrt(3)/2, 0], [0, 0, c]]
    return Atoms(f"{m}{x}2", cell=cell, pbc=True, scaled_positions=[[0, 0, 0], [1/3, 2/3, 0.25], [2/3, 1/3, 0.75]])


def build_amon2_r3m(a_el: str, m_el: str):
    from ase import Atoms
    r_map = {"Li": (2.88, 15.9), "Na": (2.93, 17.7), "K": (2.98, 19.6), "Rb": (3.02, 20.6), "Cs": (3.06, 21.8)}
    a, c = r_map.get(a_el, (2.95, 17.5))
    cell = [[a/2, -a/(2*math.sqrt(3)), c/3], [0, a/math.sqrt(3), c/3], [-a/2, -a/(2*math.sqrt(3)), c/3]]
    return Atoms(f"{m_el}{a_el}N2", cell=cell, pbc=True, scaled_positions=[
        [0.0, 0.0, 0.0], [0.1667, 0.1667, 0.1667], [0.748, 0.748, 0.748], [0.585, 0.585, 0.585]
    ])


def build_am2n2cl2(a_el: str, m_el: str):
    """Ordered A_0.5 M N Cl (= A M2 N2 Cl2, P-3m1, 7 atoms) intercalated beta-MNCl bilayer."""
    from ase import Atoms
    a = 3.60 if m_el in ("Zr", "Hf") else 3.35
    c = 10.6 if a_el in ("K", "Sr") else 9.6
    cell = [[a, 0, 0], [-a/2, a*math.sqrt(3)/2, 0], [0, 0, c]]
    return Atoms(f"{a_el}{m_el}2N2Cl2", cell=cell, pbc=True, scaled_positions=[
        [0.0, 0.0, 0.0],               # Intercalant A in van der Waals gallery
        [1/3, 2/3, 0.42], [2/3, 1/3, 0.58],   # M2N2 double honeycomb slab
        [2/3, 1/3, 0.40], [1/3, 2/3, 0.60],   # N atoms
        [1/3, 2/3, 0.18], [2/3, 1/3, 0.82],   # Cl outer capping layers
    ])


def build_kagome_am3b2(a_el: str, m_el: str):
    """P6/mmm CeCo3B2-type kagome boride (6 atoms)."""
    from ase import Atoms
    a = 5.45 if a_el in ("Ca", "Sr", "Ba", "La") else 5.20
    c = 3.15
    cell = [[a, 0, 0], [-a/2, a*math.sqrt(3)/2, 0], [0, 0, c]]
    return Atoms(f"{a_el}{m_el}3B2", cell=cell, pbc=True, scaled_positions=[
        [0, 0, 0], [0.5, 0, 0.5], [0, 0.5, 0.5], [0.5, 0.5, 0.5], [1/3, 2/3, 0], [2/3, 1/3, 0]
    ])


def build_pm3_mb12(m_el: str):
    """Pm-3 superatomic icosahedral MB12 (13 atoms: M on 1a, B12 icosahedron on 12j)."""
    from ase import Atoms
    a = 5.25 if m_el in ("K", "Rb", "Cs", "Ba") else 5.05
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    # 12j cyclic permutations of (0, ±y, ±z) with z/y = phi -> centered at (0.5, 0.5, 0.5)
    y = 0.165
    z = y * phi
    pts = [[0.0, 0.0, 0.0]]
    for s1 in (-1, 1):
        for s2 in (-1, 1):
            pts.append([0.5, (0.5 + s1*y)%1, (0.5 + s2*z)%1])
            pts.append([(0.5 + s2*z)%1, 0.5, (0.5 + s1*y)%1])
            pts.append([(0.5 + s1*y)%1, (0.5 + s2*z)%1, 0.5])
    return Atoms(f"{m_el}B12", cell=[[a, 0, 0], [0, a, 0], [0, 0, a]], pbc=True, scaled_positions=pts)


def build_mbc_hex(m_el: str):
    """LiBC-type layered P63/mmc borocarbide (6 atoms)."""
    from ase import Atoms
    a = 2.85 if m_el in ("Li", "Mg") else 3.05
    c = 7.40 if m_el in ("Li", "Mg") else 8.60
    cell = [[a, 0, 0], [-a/2, a*math.sqrt(3)/2, 0], [0, 0, c]]
    return Atoms(f"{m_el}2B2C2", cell=cell, pbc=True, scaled_positions=[
        [0, 0, 0], [0, 0, 0.5],
        [1/3, 2/3, 0.25], [2/3, 1/3, 0.25],
        [2/3, 1/3, 0.75], [1/3, 2/3, 0.75],
    ])


def build_m2bc(m_el: str):
    """Mo2BC-type layered orthorhombic primitive (4 atoms: 2M + 1B + 1C)."""
    from ase import Atoms
    a, b, c = 3.12, 3.12, 8.70
    cell = [[a, 0, 0], [0, b, 0], [a/2, 0, c]]
    return Atoms(f"{m_el}2BC", cell=cell, pbc=True, scaled_positions=[
        [0.0, 0.0, 0.14], [0.5, 0.5, 0.64], [0.0, 0.5, 0.38], [0.5, 0.0, 0.88]
    ])


def build_m1m2b4(m1: str, m2: str):
    from ase import Atoms
    a, c = 3.09, 6.80
    cell = [[a, 0, 0], [-a/2, a*math.sqrt(3)/2, 0], [0, 0, c]]
    return Atoms(f"{m1}{m2}B4", cell=cell, pbc=True, scaled_positions=[
        [0, 0, 0], [0, 0, 0.5],
        [1/3, 2/3, 0.25], [2/3, 1/3, 0.25],
        [1/3, 2/3, 0.75], [2/3, 1/3, 0.75],
    ])


def relax_mace(atoms, calc, fmax: float = 0.03, steps: int = 90) -> tuple[float, object]:
    from ase.filters import FrechetCellFilter
    from ase.optimize import BFGS
    at = atoms.copy()
    at.calc = calc
    # Keep molecular boxes fixed-cell; relax crystals with FrechetCellFilter
    if len(at) == 2 and at.cell.lengths()[0] > 9.0:
        opt = BFGS(at, logfile=None)
    else:
        opt = BFGS(FrechetCellFilter(at), logfile=None)
    opt.run(fmax=fmax, steps=steps)
    return float(at.get_potential_energy()) / len(at), at


def compute_lp_ehull(counts: dict[str, int], e_per_at: float, ref_list: list[dict]) -> tuple[float, dict[str, float]]:
    els = sorted(counts.keys())
    tot = float(sum(counts.values()))
    b_eq = np.array([counts[e] / tot for e in els], dtype=float)
    valid = [r for r in ref_list if set(r["counts"].keys()).issubset(set(els))]
    A_eq = np.zeros((len(els), len(valid)), dtype=float)
    c_vec = np.zeros(len(valid), dtype=float)
    for j, r in enumerate(valid):
        rtot = float(sum(r["counts"].values()))
        c_vec[j] = r["e_per_atom_ev"]
        for i, e in enumerate(els):
            A_eq[i, j] = r["counts"].get(e, 0) / rtot
    res = linprog(c_vec, A_eq=A_eq, b_eq=b_eq, bounds=(0, None), method="highs")
    if not res.success:
        return 999.0, {}
    ehull_mev = (e_per_at - float(res.fun)) * 1000.0
    decomp = {valid[j]["name"]: round(float(w), 4) for j, w in enumerate(res.x) if w > 1e-4}
    return round(ehull_mev, 1), decomp


def main() -> None:
    t0 = time.time()
    ensure_deps()
    import torch
    from mace.calculators import mace_mp

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[p7-2] Loading MACE-MP-0 medium on {device}...", flush=True)
    calc = mace_mp(model="medium", dispersion=False, default_dtype="float64", device=device)

    # 1. Build & relax comprehensive competing ground-state reference pool (~80 phases)
    elements = [
        "Li", "Na", "K", "Rb", "Cs", "Mg", "Ca", "Sr", "Ba", "Al",
        "Sc", "Y", "La", "Ti", "Zr", "Hf", "V", "Nb", "Ta", "Cr", "Mo", "W",
        "Ru", "Os", "Rh", "Ir", "Pd", "Pt", "In", "Tl", "B", "C", "N", "Cl",
    ]
    ref_specs: list[tuple[str, object]] = [(el, build_element(el)) for el in elements]
    # Binary diborides
    for m in ("Mg", "Al", "Sc", "Y", "Ti", "Zr", "Hf", "V", "Nb", "Ta", "Cr", "Mo", "W"):
        ref_specs.append((f"{m}B2", build_mb2(m)))
    # Hexaborides
    for m in ("Ca", "Sr", "Ba", "La", "Y", "K", "Rb", "Cs"):
        ref_specs.append((f"{m}B6", build_mb6(m)))
    # Platinum-group monoborides (NiAs-type)
    for m in ("Rh", "Ir", "Ru", "Os", "Pd", "Pt"):
        ref_specs.append((f"{m}B", build_nias(m, "B")))
    # Transition-metal nitrides & carbides (rocksalt + WC)
    for m in ("Ti", "Zr", "Hf", "V", "Nb", "Ta", "Cr", "Mo", "W"):
        ref_specs.append((f"{m}N_rs", build_rocksalt(m, "N", 4.35)))
        ref_specs.append((f"{m}N_wc", build_wc(m, "N", 2.90, 2.85)))
        ref_specs.append((f"{m}C_rs", build_rocksalt(m, "C", 4.45)))
    # Alkali nitrides & chlorides + TM chlorides
    for a in ("Li", "Na", "K", "Rb", "Cs"):
        ref_specs.append((f"{a}3N", build_a3n(a)))
        ref_specs.append((f"{a}Cl", build_rocksalt(a, "Cl", 5.60)))
    for a in ("Ca", "Sr", "Mg"):
        ref_specs.append((f"{a}Cl2", build_mcl2_cdi2(a, "Cl")))
    for m in ("Zr", "Hf", "Ti"):
        ref_specs.append((f"{m}Cl2", build_mcl2_cdi2(m, "Cl")))
    # Known B4C & LiBC references
    ref_specs.append(("LiBC_ref", build_mbc_hex("Li")))

    refs: list[dict] = []
    for name, at in ref_specs:
        try:
            e_at, _ = relax_mace(at, calc, fmax=0.04, steps=70)
            refs.append({"name": name, "counts": dict(Counter(at.get_chemical_symbols())), "e_per_atom_ev": round(e_at, 6)})
        except Exception as exc:
            print(f"[p7-2 ref ERR] {name}: {exc}", flush=True)
    print(f"[p7-2] Relaxed {len(refs)} competing ground-state references in {round(time.time()-t0,1)}s", flush=True)

    # 2. Build 124 genuinely unexplored / under-tested candidates
    cand_specs: list[tuple[str, str, object]] = []
    # Family 1a: Layered A M N2 (R3m, 30 phases)
    for a_el in ("Li", "Na", "K", "Rb", "Cs"):
        for m_el in ("Mo", "W", "Nb", "Ta", "V", "Cr"):
            cand_specs.append((f"{a_el}{m_el}N2", "LayeredNitride_R3m", build_amon2_r3m(a_el, m_el)))
    # Family 1b: Intercalated A_0.5 M N Cl (15 phases)
    for a_el in ("Li", "Na", "K", "Ca", "Sr"):
        for m_el in ("Zr", "Hf", "Ti"):
            cand_specs.append((f"{a_el}{m_el}2N2Cl2", "IntercalatedHalideNitride", build_am2n2cl2(a_el, m_el)))
    # Family 2a: Kagome A M3 B2 (P6/mmm, 36 phases)
    for a_el in ("Ca", "Sr", "Ba", "La", "Y", "Sc"):
        for m_el in ("Rh", "Ir", "Pd", "Pt", "Ru", "Os"):
            cand_specs.append((f"{a_el}{m_el}3B2", "Kagome_P6mmm", build_kagome_am3b2(a_el, m_el)))
    # Family 2b: Superatomic Pm-3 M B12 (10 phases)
    for m_el in ("K", "Rb", "Cs", "Ca", "Sr", "Ba", "Y", "La", "In", "Tl"):
        cand_specs.append((f"{m_el}B12", "Icosahedral_Pm3", build_pm3_mb12(m_el)))
    # Family 3a: Layered M B C (10 phases)
    for m_el in ("Li", "Na", "K", "Mg", "Ca", "Sr", "Ba", "Sc", "Y", "La"):
        cand_specs.append((f"{m_el}BC", "Borocarbide_P63mmc", build_mbc_hex(m_el)))
    # Family 3b: Layered M2 B C (8 phases)
    for m_el in ("Ti", "Zr", "Hf", "V", "Nb", "Ta", "Mo", "W"):
        cand_specs.append((f"{m_el}2BC", "Borocarbide_M2BC", build_m2bc(m_el)))
    # Family 3c: Flat-sheet AlB2 superlattices M1 M2 B4 (15 phases)
    for m1, m2 in (
        ("Mg", "Al"), ("Mg", "Sc"), ("Mg", "Ti"), ("Mg", "Zr"), ("Mg", "Hf"),
        ("Mg", "V"), ("Mg", "Nb"), ("Mg", "Ta"), ("Al", "Sc"), ("Al", "Ti"),
        ("Al", "Nb"), ("Sc", "Nb"), ("Sc", "Ta"), ("Ti", "Nb"), ("V", "Nb"),
    ):
        cand_specs.append((f"{m1}{m2}B4", "DiborideSuperlattice", build_m1m2b4(m1, m2)))

    results: list[dict] = []
    for formula, family, at in cand_specs:
        try:
            e_at, rel = relax_mace(at, calc, fmax=0.03, steps=90)
            counts = dict(Counter(rel.get_chemical_symbols()))
            ehull, decomp = compute_lp_ehull(counts, e_at, refs)
            # Fast MACE anti-site swap defect energy on near-hull LayeredNitride_R3m (2x2x1 supercell = 16 atoms)
            de_antisite = None
            if family == "LayeredNitride_R3m" and ehull <= 40.0:
                sc = rel.repeat((2, 2, 1))
                sc.calc = calc
                e_ord = float(sc.get_potential_energy())
                sc_sw = sc.copy()
                syms = list(sc_sw.get_chemical_symbols())
                # Swap one M (idx 0) with one A (idx 1)
                syms[0], syms[1] = syms[1], syms[0]
                sc_sw.set_chemical_symbols(syms)
                from ase.optimize import BFGS
                sc_sw.calc = calc
                BFGS(sc_sw, logfile=None).run(fmax=0.05, steps=45)
                de_antisite = round(float(sc_sw.get_potential_energy()) - e_ord, 3)

            results.append({
                "formula": formula,
                "family": family,
                "nat": len(rel),
                "counts": counts,
                "e_per_atom_ev": round(e_at, 6),
                "mace_e_hull_mev_at": ehull,
                "decomposition": decomp,
                "mace_de_antisite_ev": de_antisite,
                "lengths_a": [round(float(x), 4) for x in rel.cell.lengths()],
                "angles_deg": [round(float(x), 2) for x in rel.cell.angles()],
                "vol_a3": round(float(rel.get_volume()), 3),
                "cell": [[round(float(v), 5) for v in row] for row in rel.cell.array],
                "symbols": list(rel.get_chemical_symbols()),
                "scaled_positions": [[round(float(v), 6) for v in row] for row in rel.get_scaled_positions()],
            })
        except Exception as exc:
            print(f"[p7-2 cand ERR] {formula}: {exc}", flush=True)

    results.sort(key=lambda r: r["mace_e_hull_mev_at"])
    near_hull = [r for r in results if r["mace_e_hull_mev_at"] <= 30.0]
    print(f"[p7-2] Screened {len(results)} candidates in {round(time.time()-t0,1)}s | {len(near_hull)} pass MACE E_hull <= 30 meV/at!", flush=True)
    for r in near_hull[:30]:
        anti = f" | dE_anti={r['mace_de_antisite_ev']} eV" if r["mace_de_antisite_ev"] is not None else ""
        print(f"  {r['formula']:12s} ({r['family']:24s}): E_hull={r['mace_e_hull_mev_at']:6.1f} meV/at{anti} | decomp={r['decomposition']}", flush=True)

    out = {
        "device": device,
        "n_refs": len(refs),
        "n_candidates": len(results),
        "n_near_hull_30mev": len(near_hull),
        "total_elapsed_s": round(time.time() - t0, 1),
        "refs": refs,
        "results": results,
    }
    (OUT_DIR / "phase7_stage2_124_screen.json").write_text(json.dumps(out, indent=2))
    print(f"[p7-2] SAVED {OUT_DIR / 'phase7_stage2_124_screen.json'}", flush=True)


if __name__ == "__main__":
    main()
