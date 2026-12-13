"""Exact linear-programming multi-phase convex hull solver (E_hull in meV/atom)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping
import numpy as np
from scipy.optimize import linprog


@dataclass(frozen=True)
class HullResult:
    formula: str
    e_per_atom_ev: float
    e_hull_mev_per_atom: float
    e_elem_mev_per_atom: float
    decomposition: dict[str, float]


def compute_true_e_hull(
    target_formula: str,
    target_comp: Mapping[str, float],
    target_e_per_atom_ev: float,
    competing_phases: list[tuple[str, Mapping[str, float], float]],
) -> HullResult:
    """Compute exact distance above the multi-phase convex hull via linear programming.

    Each competing phase is `(name, composition_counts, e_per_atom_ev)`.
    Solves: min sum_i x_i * e_i  subject to  sum_i x_i * f_{i,el} = f_{target,el}, x_i >= 0, sum_i x_i = 1.
    """
    elements = sorted({*target_comp.keys(), *(el for _, comp, _ in competing_phases for el in comp.keys())})
    t_tot = float(sum(target_comp.values()))
    b_eq = np.array([float(target_comp.get(el, 0.0)) / t_tot for el in elements], dtype=float)

    n_phases = len(competing_phases)
    A_eq = np.zeros((len(elements), n_phases), dtype=float)
    c = np.zeros(n_phases, dtype=float)
    for j, (_, comp, e_at) in enumerate(competing_phases):
        tot = float(sum(comp.values()))
        for i, el in enumerate(elements):
            A_eq[i, j] = float(comp.get(el, 0.0)) / tot
        c[j] = float(e_at)

    res = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=(0.0, None), method="highs")
    if not res.success:
        raise RuntimeError(f"Convex-hull LP failed for {target_formula}: {res.message}")

    hull_e_at = float(res.fun)
    e_hull_mev = round((target_e_per_atom_ev - hull_e_at) * 1000.0, 1)

    decomp: dict[str, float] = {}
    for j, w in enumerate(res.x):
        if w > 1e-4:
            decomp[competing_phases[j][0]] = round(float(w), 4)

    # Also compute elemental formation energy if pure elements are present
    elem_e = {}
    for name, comp, e_at in competing_phases:
        nonzero = [el for el, cnt in comp.items() if cnt > 0]
        if len(nonzero) == 1:
            el = nonzero[0]
            if el not in elem_e or e_at < elem_e[el]:
                elem_e[el] = e_at
    if all(el in elem_e for el in target_comp if target_comp[el] > 0):
        e_ref = sum((cnt / t_tot) * elem_e[el] for el, cnt in target_comp.items() if cnt > 0)
        e_elem_mev = round((target_e_per_atom_ev - e_ref) * 1000.0, 1)
    else:
        e_elem_mev = float("nan")

    return HullResult(
        formula=target_formula,
        e_per_atom_ev=round(target_e_per_atom_ev, 5),
        e_hull_mev_per_atom=e_hull_mev,
        e_elem_mev_per_atom=e_elem_mev,
        decomposition=decomp,
    )
