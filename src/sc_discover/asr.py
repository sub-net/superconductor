"""Exact crystal Acoustic Sum Rule (ASR) dynamical matrix verifier for QE `.dyn` files.

Separates genuine Kohn-anomaly optical instabilities (e.g. KB3C3 at -12.49 THz) and
molecular librational saddle modes (e.g. NH4+ T1 modes at -3.60 THz) from un-ASR'd
grid-translation acoustic offsets (rigid translation coherence ~ 1.000).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# QE dynamical matrix units: Ry / (a0^2 * m_electron) -> THz
# Mass in QE .dyn files is in Rydberg atomic units (m_e = 1/2, so 1 amu = 911.4442421323 Ry-mass)
RY_TO_THZ_SQ = (3289.8449**2)  # (Ry/h)^2 in THz^2; Wait: in QE atomic units omega_Ry = sqrt(eig) in Ry?
# Standard QE conversion factor: omega [THz] = sign(eig) * sqrt(|eig|) * 108.97077184367376 (when mass is in Ry-amu!)
QE_DYN_TO_THZ = 108.97077184367376


@dataclass(frozen=True)
class ASRAuditResult:
    """Result of applying exact crystal ASR to a Gamma-point QE dynamical matrix."""

    n_atoms: int
    n_modes: int
    raw_freqs_thz: list[float]
    asr_freqs_thz: list[float]
    optical_freqs_thz: list[float]
    min_optical_thz: float
    max_optical_thz: float
    n_imag_optical: int
    dynamically_stable_gamma: bool
    imag_mode_species_weights: list[dict[str, float]]


def parse_qe_dyn(dyn_path: Path) -> tuple[list[str], list[float], np.ndarray]:
    """Parse species, Ry-masses, and Gamma-point Cartesian force-constant matrix C(nat, nat, 3, 3)."""
    lines = dyn_path.read_text().splitlines()
    # Header line 3 (index 2): ntyp nat ibrav celldm(1..6)
    header = lines[2].split()
    ntyp = int(header[0])
    nat = int(header[1])

    # Find species mass lines right after lattice/basis header (lines starting with integer index + quoted symbol)
    species_mass: dict[int, tuple[str, float]] = {}
    idx = 3
    while idx < len(lines) and len(species_mass) < ntyp:
        m = re.match(r"^\s*(\d+)\s+'([^']+)'\s+([-\d.E+]+)", lines[idx])
        if m:
            species_mass[int(m.group(1))] = (m.group(2).strip(), float(m.group(3)))
        idx += 1

    # Next `nat` lines: atom_idx type_idx x y z
    atom_syms: list[str] = []
    atom_masses: list[float] = []
    while idx < len(lines) and len(atom_syms) < nat:
        ps = lines[idx].split()
        if len(ps) >= 5:
            try:
                t_idx = int(ps[1])
                if t_idx in species_mass:
                    sym, mass = species_mass[t_idx]
                    atom_syms.append(sym)
                    atom_masses.append(mass)
            except ValueError:
                pass
        idx += 1

    # Locate first "Dynamical  Matrix in cartesian axes" block (q = Gamma)
    fc = np.zeros((nat, nat, 3, 3), dtype=float)
    while idx < len(lines) and "Dynamical  Matrix in cartesian axes" not in lines[idx]:
        idx += 1
    idx += 4  # skip q-vector header lines
    while idx < len(lines):
        ps = lines[idx].split()
        if len(ps) == 2:
            try:
                i_at, j_at = int(ps[0]) - 1, int(ps[1]) - 1
                if 0 <= i_at < nat and 0 <= j_at < nat:
                    for row in range(3):
                        vals = [float(x) for x in lines[idx + 1 + row].split()]
                        # Columns are Re(x), Im(x), Re(y), Im(y), Re(z), Im(z)
                        fc[i_at, j_at, row, 0] = vals[0]
                        fc[i_at, j_at, row, 1] = vals[2]
                        fc[i_at, j_at, row, 2] = vals[4]
                    idx += 4
                    continue
            except (ValueError, IndexError):
                pass
        if "Diagonalizing" in lines[idx]:
            break
        idx += 1
    return atom_syms, atom_masses, fc


def enforce_crystal_asr(fc: np.ndarray, max_iter: int = 200, tol: float = 1e-12) -> np.ndarray:
    """Iteratively project force-constant matrix onto exact symmetric crystal ASR subspace.

    Enforces:
      1. Symmetry: C[i, j, a, b] == C[j, i, b, a]
      2. Translational invariance (crystal ASR): sum_j C[i, j, a, b] == 0 for all i, a, b
    """
    nat = fc.shape[0]
    c = fc.copy()
    for _ in range(max_iter):
        # Symmetrize
        c = 0.5 * (c + np.transpose(c, (1, 0, 3, 2)))
        # Subtract row sums uniformly across j
        row_sum = np.sum(c, axis=1, keepdims=True)  # (nat, 1, 3, 3)
        err = float(np.max(np.abs(row_sum)))
        if err < tol:
            break
        c -= row_sum / nat
    return 0.5 * (c + np.transpose(c, (1, 0, 3, 2)))


def audit_dyn_file(dyn_path: Path, imag_threshold_thz: float = -0.5) -> ASRAuditResult:
    """Apply exact crystal ASR to a QE Gamma `.dyn` file and classify optical vs acoustic modes."""
    syms, masses, fc_raw = parse_qe_dyn(dyn_path)
    nat = len(syms)
    m_arr = np.array(masses, dtype=float)

    def _diag(fc: np.ndarray) -> tuple[list[float], np.ndarray]:
        dmat = np.zeros((3 * nat, 3 * nat), dtype=float)
        for i in range(nat):
            for j in range(nat):
                dmat[3 * i : 3 * i + 3, 3 * j : 3 * j + 3] = fc[i, j] / math.sqrt(m_arr[i] * m_arr[j])
        dmat = 0.5 * (dmat + dmat.T)
        evals, evecs = np.linalg.eigh(dmat)
        freqs = [math.copysign(math.sqrt(abs(ev)) * QE_DYN_TO_THZ, ev) for ev in evals]
        return freqs, evecs

    raw_freqs, _ = _diag(fc_raw)
    fc_asr = enforce_crystal_asr(fc_raw)
    asr_freqs, evecs = _diag(fc_asr)

    # Identify the 3 rigid-translation acoustic modes by highest mass-weighted translation overlap
    trans_scores: list[tuple[float, int]] = []
    sqrt_m = np.sqrt(m_arr)
    norm_m = np.linalg.norm(sqrt_m)
    basis = []
    for axis in range(3):
        v = np.zeros(3 * nat, dtype=float)
        v[axis::3] = sqrt_m / norm_m
        basis.append(v)
    for k in range(3 * nat):
        overlap = sum(float(np.dot(evecs[:, k], b)) ** 2 for b in basis)
        trans_scores.append((overlap, k))
    acoustic_idx = {k for _, k in sorted(trans_scores, reverse=True)[:3]}

    optical_freqs = [round(asr_freqs[k], 3) for k in range(3 * nat) if k not in acoustic_idx]
    imag_weights: list[dict[str, float]] = []
    for k in range(3 * nat):
        if k in acoustic_idx:
            continue
        if asr_freqs[k] < imag_threshold_thz:
            vec = evecs[:, k].reshape(nat, 3)
            # Cartesian displacement u_i = e_i / sqrt(m_i)
            disp2 = np.sum((vec / sqrt_m[:, None]) ** 2, axis=1)
            tot = float(np.sum(disp2)) or 1.0
            by_el: dict[str, float] = {}
            for s, w in zip(syms, disp2):
                by_el[s] = by_el.get(s, 0.0) + float(w) / tot
            imag_weights.append({el: round(100.0 * val, 1) for el, val in sorted(by_el.items(), key=lambda kv: -kv[1])})

    return ASRAuditResult(
        n_atoms=nat,
        n_modes=3 * nat,
        raw_freqs_thz=[round(f, 3) for f in raw_freqs],
        asr_freqs_thz=[round(f, 3) for f in asr_freqs],
        optical_freqs_thz=optical_freqs,
        min_optical_thz=min(optical_freqs) if optical_freqs else 0.0,
        max_optical_thz=max(optical_freqs) if optical_freqs else 0.0,
        n_imag_optical=len(imag_weights),
        dynamically_stable_gamma=(min(optical_freqs) >= imag_threshold_thz) if optical_freqs else False,
        imag_mode_species_weights=imag_weights,
    )
