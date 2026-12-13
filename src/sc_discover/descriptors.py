"""Condensed-matter physics descriptors: van Hove proximity, Stoner magnetism,
anti-site disorder Boltzmann risk, harmonic ZPE, and powder XRD signature peaks.
"""

from __future__ import annotations

import math
from pathlib import Path
import numpy as np

KB_EV_PER_K = 8.617333262e-5
CM1_TO_EV = 1.239841984e-4
RY_TO_EV = 13.605693122994

# Atomic numbers for simplified XRD form-factor weighting
ATOMIC_Z: dict[str, int] = {
    "H": 1, "Li": 3, "Be": 4, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9,
    "Na": 11, "Mg": 12, "Al": 13, "Si": 14, "P": 15, "S": 16, "Cl": 17,
    "K": 19, "Ca": 20, "Sc": 21, "Ti": 22, "V": 23, "Cr": 24, "Mn": 25,
    "Fe": 26, "Co": 27, "Ni": 28, "Cu": 29, "Zn": 30, "Ga": 31, "Ge": 32,
    "Br": 35, "Rb": 37, "Sr": 38, "Y": 39, "Zr": 40, "Nb": 41, "Mo": 42,
    "Ru": 44, "Rh": 45, "Pd": 46, "Ag": 47, "In": 49, "Sn": 50, "Sb": 51,
    "Cs": 55, "Ba": 56, "La": 57, "Hf": 72, "Ta": 73, "W": 74, "Re": 75,
    "Os": 76, "Ir": 77, "Pt": 78, "Au": 79, "Tl": 81, "Pb": 82,
}


def parse_qe_dos(dos_path: Path, ef_ev: float | None = None, window_ev: float = 0.5) -> dict:
    """Parse a QE dos.x file and measure N(E_F) and van Hove peak proximity."""
    energies, dos_vals = [], []
    ef_found = ef_ev
    for ln in dos_path.read_text().splitlines():
        if ln.strip().startswith("#"):
            if ef_found is None and "EFermi" in ln:
                for tok in ln.replace("=", " ").split():
                    try:
                        ef_found = float(tok)
                    except ValueError:
                        pass
            continue
        ps = ln.split()
        if len(ps) >= 2:
            try:
                energies.append(float(ps[0]))
                dos_vals.append(float(ps[1]))
            except ValueError:
                pass
    if not energies:
        raise ValueError(f"Empty DOS file: {dos_path}")
    e_arr = np.asarray(energies, dtype=float)
    d_arr = np.asarray(dos_vals, dtype=float)
    ef = 0.0 if ef_found is None else float(ef_found)
    e_rel = e_arr - ef
    n_ef = float(np.interp(0.0, e_rel, d_arr))
    mask = np.abs(e_rel) <= window_ev
    if np.any(mask):
        e_win = e_rel[mask]
        d_win = d_arr[mask]
        i_max = int(np.argmax(d_win))
        e_vhs = float(e_win[i_max])
        n_max = float(d_win[i_max])
    else:
        e_vhs, n_max = 0.0, n_ef
    return {
        "ef_ev": round(ef, 4),
        "n_ef_states_per_ev": round(n_ef, 4),
        "e_vhs_rel_ef_ev": round(e_vhs, 4),
        "n_vhs_peak": round(n_max, 4),
        "vhs_ratio": round(n_max / max(n_ef, 1e-6), 3),
        "near_vhs": abs(e_vhs) <= 0.15 and n_ef > 0.5,
    }


def classify_magnetism(
    e_nm_ev_at: float,
    e_fm_ev_at: float,
    tot_mag_bohr_per_fu: float,
    e_afm_ev_at: float | None = None,
) -> dict:
    """Classify spin-polarized DFT outcome for conventional vs unconventional pairing."""
    d_fm_mev = (e_fm_ev_at - e_nm_ev_at) * 1000.0
    d_afm_mev = (e_afm_ev_at - e_nm_ev_at) * 1000.0 if e_afm_ev_at is not None else None
    mag = abs(tot_mag_bohr_per_fu)

    if d_fm_mev < -5.0 and mag > 0.30:
        status = "ferromagnetic_killer"
        s_wave_safe = False
    elif d_afm_mev is not None and d_afm_mev < -2.0:
        status = "afm_spin_fluctuation_watchlist"
        s_wave_safe = False
    elif d_fm_mev < -1.0 or mag > 0.15:
        status = "weak_magnetic_watchlist"
        s_wave_safe = False
    else:
        status = "nonmagnetic_swave_safe"
        s_wave_safe = True

    return {
        "status": status,
        "s_wave_safe": s_wave_safe,
        "delta_e_fm_mev_at": round(d_fm_mev, 2),
        "delta_e_afm_mev_at": round(d_afm_mev, 2) if d_afm_mev is not None else None,
        "abs_mag_bohr_per_fu": round(mag, 3),
    }


def antisite_disorder_risk(de_antisite_ev: float, t_synth_k: float = 900.0) -> dict:
    """Assess cation anti-site disorder from explicit swap defect formation energy (eV)."""
    # Pairwise site-exchange Boltzmann estimate: x = exp(-DeltaE / (2 * kB * T))
    x_mix = math.exp(-max(de_antisite_ev, 0.0) / (2.0 * KB_EV_PER_K * t_synth_k))
    if de_antisite_ev >= 0.80:
        verdict = "ordered_safe"
    elif de_antisite_ev >= 0.35:
        verdict = "moderate_disorder"
    else:
        verdict = "high_disorder_risk"
    return {
        "delta_e_antisite_ev": round(de_antisite_ev, 4),
        "t_synth_k": t_synth_k,
        "est_mixing_pct": round(100.0 * min(x_mix, 0.5), 3),
        "verdict": verdict,
    }


def compute_zpe_mev_per_atom(phdos_path: Path, nat: int) -> float:
    """Compute harmonic Zero-Point Energy E_ZPE = (1/2) int hbar*w * g(w) dw in meV/atom.

    Reads standard QE matdyn .phdos (col 0: frequency in cm^-1, col 1: total phDOS in states/cm^-1).
    Normalizes integrated DOS strictly to 3 * nat modes so grid spacing noise cannot bias ZPE.
    """
    ws, gs = [], []
    for ln in phdos_path.read_text().splitlines():
        if ln.strip().startswith("#"):
            continue
        ps = ln.split()
        if len(ps) >= 2:
            try:
                w, g = float(ps[0]), float(ps[1])
                if w > 0.0 and g >= 0.0:
                    ws.append(w)
                    gs.append(g)
            except ValueError:
                pass
    if len(ws) < 5:
        raise ValueError(f"Insufficient phDOS points in {phdos_path}")
    w_arr = np.asarray(ws, dtype=float)
    g_arr = np.asarray(gs, dtype=float)
    area = float(np.trapezoid(g_arr, w_arr))
    if area <= 1e-8:
        return 0.0
    # Normalize g(w) to 3*nat modes
    g_norm = g_arr * (3.0 * nat / area)
    e_zpe_ev_cell = 0.5 * float(np.trapezoid(w_arr * CM1_TO_EV * g_norm, w_arr))
    return round((e_zpe_ev_cell / nat) * 1000.0, 2)


def compute_xrd_peaks(
    cell: np.ndarray,
    species: list[str],
    frac_coords: np.ndarray,
    wavelength_a: float = 1.5406,
    max_2theta: float = 75.0,
    max_index: int = 5,
    top_n: int = 8,
) -> list[dict]:
    """Compute Cu-Kalpha powder XRD peak positions (2theta deg, d_hkl A, rel intensity)."""
    cell = np.asarray(cell, dtype=float)
    frac = np.asarray(frac_coords, dtype=float)
    recip = 2.0 * math.pi * np.linalg.inv(cell).T  # rows are b1, b2, b3
    z_arr = np.array([ATOMIC_Z.get(s, 20) for s in species], dtype=float)

    raw_peaks: list[tuple[float, float, tuple[int, int, int], float]] = []
    for h in range(-max_index, max_index + 1):
        for k in range(-max_index, max_index + 1):
            for l in range(-max_index, max_index + 1):
                if h == 0 and k == 0 and l == 0:
                    continue
                g_vec = h * recip[0] + k * recip[1] + l * recip[2]
                g_norm = float(np.linalg.norm(g_vec))
                d_hkl = 2.0 * math.pi / g_norm
                sin_th = wavelength_a / (2.0 * d_hkl)
                if sin_th >= 0.999:
                    continue
                two_th = math.degrees(2.0 * math.asin(sin_th))
                if two_th < 5.0 or two_th > max_2theta:
                    continue
                th = math.radians(two_th / 2.0)
                # Simple atomic form factor decay + Lorentz-polarization factor
                s_val = sin_th / wavelength_a
                f_q = z_arr * np.exp(-0.4 * (s_val**2))
                phases = 2.0 * math.pi * (frac @ np.array([h, k, l], dtype=float))
                f_hkl = np.sum(f_q * np.exp(1j * phases))
                lp = (1.0 + math.cos(2.0 * th) ** 2) / (math.sin(th) ** 2 * math.cos(th))
                intensity = float((abs(f_hkl) ** 2) * lp)
                if intensity > 1e-3:
                    raw_peaks.append((two_th, d_hkl, (h, k, l), intensity))

    # Merge symmetry-equivalent peaks within 0.08 deg
    raw_peaks.sort(key=lambda x: x[0])
    merged: list[dict] = []
    for two_th, d_hkl, hkl, inten in raw_peaks:
        if merged and abs(two_th - merged[-1]["two_theta_deg"]) < 0.08:
            merged[-1]["intensity"] += inten
        else:
            merged.append({
                "two_theta_deg": two_th,
                "d_hkl_a": d_hkl,
                "hkl": hkl,
                "intensity": inten,
            })
    if not merged:
        return []
    max_i = max(p["intensity"] for p in merged)
    for p in merged:
        p["rel_intensity"] = round(100.0 * p["intensity"] / max_i, 1)
        p["two_theta_deg"] = round(p["two_theta_deg"], 2)
        p["d_hkl_a"] = round(p["d_hkl_a"], 4)
        del p["intensity"]
    merged.sort(key=lambda x: -x["rel_intensity"])
    return sorted(merged[:top_n], key=lambda x: x["two_theta_deg"])
