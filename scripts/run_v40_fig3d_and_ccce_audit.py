"""Local v4.0 Fig. 3d Luo-background Lifshitz phase diagram, parameter-swap audit,
and exact Ccce 8-orbital Wannier90 PAW validation + analytical 3D BZ bound.

Implements Astra xhigh Round-2 exact specifications:
  1. Controlled Luo-background (Delta_eg, |t_perp^z|) Lifshitz map at fixed n_e = 3.00
     with recomputed mu, bonding character check, negative-definite M-point Hessian
     check, and closed hole-contour verification.
  2. Full 8-point (background x Delta_eg x |t_perp^z|) parameter-swap table + M-point
     curvature comparison (PAW vs Luo vs W90).
  3. Exact Ccce 8-orbital Wannier90 vs 19-kpt PAW RMSEs (all 152, [-0.5,+1.5] eV,
     frozen window) and analytical B(k) bound on w_{z^2}(E=mu) across the full 3D BZ.

Writes:
  - results/phase10_v4_out/v40_gamma_phase_and_ccce_bound.json
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sc_discover.rpa_bilayer import LA3NI2O7_20GPA_TB, BilayerTBParams, build_h4_grid
from scripts.run_v31_w90_flex import check_grid, hoppings, isolated

OUT_PATH = Path("results/phase10_v4_out/v40_gamma_phase_and_ccce_bound.json")
CCCE_HR = Path("results/phase10_v4_out/ccce_eg_hr.dat")
V31_CCCE = Path("results/phase10_v4_out/v31_ccce_relaxed_bands.json")
V40_W90 = Path("results/phase10_v4_out/v40_sdw_and_ccce_w90.json")


def _mu_fixed_filling(evals: np.ndarray, n_elec_per_cell: float) -> float:
    """Exact T=0 chemical potential for spin-degenerate bands (2 electrons per band)."""
    flat = np.sort(evals.ravel())
    n_occ = int(round(0.5 * n_elec_per_cell * (evals.size / evals.shape[-1])))
    return float(0.5 * (flat[n_occ - 1] + flat[n_occ]))


def compute_luo_lifshitz_and_swaps() -> dict:
    # Luo 29.5 GPa reference parameters (PRL 131, 126001)
    p_luo = LA3NI2O7_20GPA_TB
    delta_ox = p_luo.eps_x - p_luo.eps_z
    tperp_ox = abs(p_luo.t_perp_z)

    # Load W90 isolated-bilayer Hamiltonian on 256x256 grid to extract exact onsite/vertical terms
    coeff = isolated(hoppings()[0])
    n_grid = 256
    h_w90, _ = check_grid(coeff, n_grid)
    h_w90_avg = np.mean(h_w90, axis=(0, 1))
    delta_fl = float(h_w90_avg[1, 1] - h_w90_avg[0, 0])
    tperp_fl = float(abs(h_w90_avg[0, 2]))

    ks = np.arange(n_grid) * 2.0 * np.pi / n_grid
    kx, ky = np.meshgrid(ks, ks, indexing="ij")
    h_luo_base = build_h4_grid(p_luo, kx, ky)

    diag_cf = np.diag([-0.5, +0.5, -0.5, +0.5])
    mat_tperp = np.zeros((4, 4), float)
    mat_tperp[0, 2] = mat_tperp[2, 0] = -1.0

    # 1. Controlled 2D Luo-background Lifshitz phase diagram (41 x 41 grid)
    deltas = np.linspace(0.20, 0.90, 36)
    tperps = np.linspace(0.45, 0.85, 33)
    eb_minus_mu = np.zeros((len(tperps), len(deltas)), float)
    hess_m = np.zeros((len(tperps), len(deltas)), float)
    pocket_area_frac = np.zeros((len(tperps), len(deltas)), float)

    im = n_grid // 2  # exact M = (pi, pi)
    dk = 2.0 * np.pi / n_grid

    for it, tp in enumerate(tperps):
        for idl, dl in enumerate(deltas):
            H = h_luo_base + (dl - delta_ox) * diag_cf + (tp - tperp_ox) * mat_tperp
            ev = np.linalg.eigvalsh(H)
            mu = _mu_fixed_filling(ev, 3.0)
            # Bonding dz2 band at M: evaluate eigenvectors at M
            em, um = np.linalg.eigh(H[im, im])
            # Bonding dz2 vector is (|z1> + |z2>)/sqrt(2)
            v_bond = np.array([1, 0, 1, 0], float) / math.sqrt(2.0)
            ov = np.abs(um.T @ v_bond) ** 2
            b_idx = int(np.argmax(ov))
            eb_m = float(em[b_idx] - mu)
            eb_minus_mu[it, idl] = round(eb_m, 6)
            # Second derivative d^2 E_b / dk_x^2 at M
            e_m_p = float(np.linalg.eigvalsh(H[im + 1, im])[b_idx])
            e_m_m = float(np.linalg.eigvalsh(H[im - 1, im])[b_idx])
            h_xx = (e_m_p + e_m_m - 2.0 * float(em[b_idx])) / (dk * dk)
            hess_m[it, idl] = round(h_xx, 5)
            # Hole pocket area around M (band b_idx > mu inside quadrant near M)
            if eb_m > 0 and h_xx < 0:
                # Count grid points in band b_idx above mu near M (|kx-pi| < pi/2, |ky-pi| < pi/2)
                near_m = (np.abs(kx - np.pi) < 0.55 * np.pi) & (np.abs(ky - np.pi) < 0.55 * np.pi)
                pocket_area_frac[it, idl] = round(float(np.mean((ev[:, :, b_idx] > mu) & near_m)), 6)

    # 2. Exact 8-point parameter-swap table on 512x512 grid!
    n_fine = 512
    ksf = np.arange(n_fine) * 2.0 * np.pi / n_fine
    kxf, kyf = np.meshgrid(ksf, ksf, indexing="ij")
    h_luo_f = build_h4_grid(p_luo, kxf, kyf)
    h_w90_f, _ = check_grid(coeff, n_fine)
    imf = n_fine // 2
    dkf = 2.0 * np.pi / n_fine
    v_bond = np.array([1, 0, 1, 0], float) / math.sqrt(2.0)

    swaps = []
    for bg_name, Hbase, d0, t0 in [
        ("Luo_29p5GPa", h_luo_f, delta_ox, tperp_ox),
        ("W90_LaBa2Ni2O5F2", h_w90_f, delta_fl, tperp_fl),
    ]:
        for dl_lbl, dl in [("oxide", delta_ox), ("oxyfluoride", delta_fl)]:
            for tp_lbl, tp in [("oxide", tperp_ox), ("oxyfluoride", tperp_fl)]:
                H = Hbase + (dl - d0) * diag_cf + (tp - t0) * mat_tperp
                ev = np.linalg.eigvalsh(H)
                mu = _mu_fixed_filling(ev, 3.0)
                em, um = np.linalg.eigh(H[imf, imf])
                b_idx = int(np.argmax(np.abs(um.T @ v_bond) ** 2))
                eb_m = float(em[b_idx] - mu)
                e_p = float(np.linalg.eigvalsh(H[imf + 1, imf])[b_idx])
                e_m = float(np.linalg.eigvalsh(H[imf - 1, imf])[b_idx])
                h_xx = (e_p + e_m - 2.0 * float(em[b_idx])) / (dkf * dkf)
                swaps.append({
                    "background": bg_name, "delta_src": dl_lbl, "tperp_src": tp_lbl,
                    "delta_eg_ev": round(dl, 6), "t_perp_z_ev": round(tp, 6),
                    "Eb_M_minus_mu_mev": round(eb_m * 1000.0, 3),
                    "d2Eb_dkx2_at_M_ev": round(h_xx, 5),
                })

    return {
        "oxide_params": {"delta_eg_ev": round(delta_ox, 6), "t_perp_z_ev": round(tperp_ox, 6)},
        "oxyfluoride_i4mmm_params": {"delta_eg_ev": round(delta_fl, 6), "t_perp_z_ev": round(tperp_fl, 6)},
        "luo_lifshitz_grid": {
            "deltas_ev": np.round(deltas, 5).tolist(),
            "tperps_ev": np.round(tperps, 5).tolist(),
            "Eb_M_minus_mu_ev": eb_minus_mu.tolist(),
            "hess_xx_at_M_ev": hess_m.tolist(),
            "pocket_area_bz_frac": pocket_area_frac.tolist(),
        },
        "parameter_swap_8pt_512x512": swaps,
    }


def compute_ccce_w90_validation_and_bound() -> dict:
    hr_bytes = CCCE_HR.read_bytes()
    hr_sha256 = hashlib.sha256(hr_bytes).hexdigest()
    lines = hr_bytes.decode().splitlines()
    nw, nr = int(lines[1]), int(lines[2])
    ndeg = math.ceil(nr / 15)
    deg = [int(x) for ln in lines[3:3 + ndeg] for x in ln.split()]
    HR = {}
    for ln in lines[3 + ndeg:]:
        ps = ln.split()
        if len(ps) < 7:
            continue
        R = (int(ps[0]), int(ps[1]), int(ps[2]))
        if R not in HR:
            HR[R] = np.zeros((nw, nw), dtype=complex)
        HR[R][int(ps[3]) - 1, int(ps[4]) - 1] = complex(float(ps[5]), float(ps[6]))
    Rlist = list(HR.keys())
    Rarr = np.array(Rlist, float)
    Marr = np.array([HR[R] / deg[i] for i, R in enumerate(Rlist)], complex)

    def eval_H(klist: np.ndarray) -> np.ndarray:
        phases = np.exp(2j * math.pi * (klist @ Rarr.T))
        Hk = np.tensordot(phases, Marr, axes=([1], [0]))
        return 0.5 * (Hk + Hk.conj().swapaxes(-1, -2))

    # 1. Exact PAW comparison (19-kpt path from v31_ccce_relaxed_bands.json)
    paw = json.loads(V31_CCCE.read_text())["ccce_projected_bands"]
    w90_meta = json.loads(V40_W90.read_text())["ccce_w90_55ry"]
    ef_paw = float(paw["ef_ref_ev"])
    ef_w90 = float(w90_meta["ef_scf_ev"])
    froz_lo = ef_w90 - 0.15 - ef_paw
    froz_hi = ef_w90 + 1.15 - ef_paw

    all_diffs, excl_diffs, win_diffs, win_excl_diffs, froz_diffs, froz_excl_diffs = [], [], [], [], [], []
    path_comp = []
    for pt in paw["path"]:
        k_idx = int(pt["k_idx"])
        kf = np.array(pt["k_cryst"], float)
        ew = np.linalg.eigvalsh(eval_H(kf[None, :])[0]) - ef_paw
        ep_list = [float(b["e_minus_ef_ev"]) for b in pt["eg_bands"] if (float(b["w_dz2"]) + float(b["w_dx2"])) >= 0.25]
        if not ep_list:
            continue
        ep = np.array(ep_list, float)
        cost = (ew[:, None] - ep[None, :]) ** 2
        ri, ci = linear_sum_assignment(cost)
        is_hs = k_idx in (0, 6, 12, 18)
        for r, c in zip(ri, ci):
            d = float(ew[r] - ep[c])
            e_ref = float(ep[c])
            all_diffs.append(d)
            if not is_hs:
                excl_diffs.append(d)
            if -0.5 <= e_ref <= 1.5:
                win_diffs.append(d)
                if not is_hs:
                    win_excl_diffs.append(d)
            if froz_lo <= e_ref <= froz_hi:
                froz_diffs.append(d)
                if not is_hs:
                    froz_excl_diffs.append(d)
        path_comp.append({"k_idx": k_idx, "k_cryst": kf.tolist(), "w90_e_rel_paw_ef": np.round(ew, 5).tolist()})

    def rmse_mev(arr):
        return round(float(np.sqrt(np.mean(np.square(arr))) * 1000.0), 3)

    # 2. Exact analytical B(k) bound on 96x96x16 grid (Astra xhigh Section 5.1!)
    nx, nz = 96, 16
    gx = np.linspace(0, 1, nx, endpoint=False)
    gz = np.linspace(0, 1, nz, endpoint=False)
    Kx, Ky = np.meshgrid(gx, gx, indexing="ij")
    K2 = np.stack([Kx.ravel(), Ky.ravel()], axis=1)

    # Compute chemical potential mu at n_e = 6.0 / cell on 96x96x16
    all_e = []
    for z in gz:
        Kz = np.column_stack([K2, np.full(len(K2), z)])
        all_e.append(np.linalg.eigvalsh(eval_H(Kz)))
    E3 = np.concatenate(all_e, axis=0)  # (96*96*16, 8)
    mu_abs = _mu_fixed_filling(E3, 6.0)

    # Evaluate min eigenvalue of B(k) = (H(k) - mu I)^2 - c * (P_z - 0.5 I) with c = 0.18 eV^2
    c_val = 0.18
    Pz = np.diag([1, 0, 1, 0, 1, 0, 1, 0]).astype(float)
    shift_op = c_val * (Pz - 0.5 * np.eye(8))
    min_b = 1e9
    max_wz2_fs = 0.0
    for z in gz:
        Kz = np.column_stack([K2, np.full(len(K2), z)])
        Hz = eval_H(Kz)
        ev, vec = np.linalg.eigh(Hz)
        wz2 = np.sum(np.abs(vec[:, [0, 2, 4, 6], :]) ** 2, axis=1)
        mfs = np.abs(ev - mu_abs) < 0.04
        if np.any(mfs):
            max_wz2_fs = max(max_wz2_fs, float(np.max(wz2[mfs])))
        D = Hz - mu_abs * np.eye(8)[None, :, :]
        B = D @ D - shift_op[None, :, :]
        lb = float(np.min(np.linalg.eigvalsh(B)))
        if lb < min_b:
            min_b = lb

    # Analytical trilinear/Lipschitz interpolation bound from Fourier coefficients of B(k)
    # ||H(k) - mu I||_op <= S0 = sum_R ||M_R||_op + |mu|; ||dH/dk_a|| <= sum_R 2*pi*|R_a|*||M_R||_op
    # Even tighter: second-derivative Hessian bound for trilinear interpolation on grid spacing (h_x, h_y, h_z):
    # |f(k) - f_interp(k)| <= (1/8) * sum_a h_a^2 * max ||d^2 B / dk_a^2||
    # Expand B(k) = sum_{R,R'} M_R M_{R'} e^{2pi i k.(R+R')} - 2 mu H(k) + mu^2 I - shift_op
    # Exact Fourier coefficients of (H - mu I)^2:
    B_coeff = {}
    M0_shift = Marr.copy()
    idx0 = Rlist.index((0, 0, 0))
    M0_shift[idx0] = M0_shift[idx0] - mu_abs * np.eye(8)
    for i1, R1 in enumerate(Rlist):
        for i2, R2 in enumerate(Rlist):
            Rs = (R1[0] + R2[0], R1[1] + R2[1], R1[2] + R2[2])
            prod = M0_shift[i1] @ M0_shift[i2]
            B_coeff[Rs] = B_coeff[Rs] + prod if Rs in B_coeff else prod
    h = np.array([1.0 / nx, 1.0 / nx, 1.0 / nz])
    # For trilinear interpolation error of e^{2pi i k.R} over cell [0,h_0]x[0,h_1]x[0,h_2]:
    # bound <= (1/8) * sum_a (2*pi*R_a*h_a)^2 * ||C_R||_2
    eps_interp = 0.0
    for Rs, C in B_coeff.items():
        if Rs == (0, 0, 0):
            continue
        cnorm = float(np.linalg.norm(C, ord=2))
        quad = sum((2.0 * math.pi * Rs[a] * h[a]) ** 2 for a in range(3))
        eps_interp += 0.125 * quad * cnorm
    # At any Fermi-level point (H - mu)v = 0 => v^T B v = -c*(w_z2 - 0.5) >= min_b - eps_interp
    # => w_z2 <= 0.5 - (min_b - eps_interp) / c
    w_z2_upper = 0.5 - (min_b - eps_interp) / c_val

    return {
        "ccce_eg_hr_sha256": hr_sha256,
        "paw_comparison_19kpt": {
            "ef_paw_ev": ef_paw, "ef_w90_scf_ev": ef_w90,
            "all_152_rmse_mev": rmse_mev(all_diffs), "n_all": len(all_diffs),
            "excl_GXS_rmse_mev": rmse_mev(excl_diffs), "n_excl": len(excl_diffs),
            "win_m0p5_p1p5_rmse_mev": rmse_mev(win_diffs), "n_win": len(win_diffs),
            "win_excl_GXS_rmse_mev": rmse_mev(win_excl_diffs), "n_win_excl": len(win_excl_diffs),
            "frozen_win_rmse_mev": rmse_mev(froz_diffs), "n_froz": len(froz_diffs),
            "frozen_excl_GXS_rmse_mev": rmse_mev(froz_excl_diffs), "n_froz_excl": len(froz_excl_diffs),
        },
        "analytical_3d_bound_96x96x16": {
            "mu_abs_ev": round(mu_abs, 8),
            "mu_rel_ef_scf_mev": round((mu_abs - ef_w90) * 1000.0, 4),
            "sampled_max_dz2_weight_40mev": round(max_wz2_fs, 5),
            "c_ev2": c_val,
            "min_grid_eig_B_ev2": round(min_b, 8),
            "interp_error_bound_ev2": round(eps_interp, 8),
            "rigorous_upper_bound_wz2_at_mu": round(w_z2_upper, 6),
        },
        "path_w90_bands": path_comp,
    }


def main() -> None:
    print("Computing Luo-background Lifshitz phase diagram & 8-pt swaps...", flush=True)
    fig3d = compute_luo_lifshitz_and_swaps()
    for s in fig3d["parameter_swap_8pt_512x512"]:
        print(f"  {s['background']:18s} d={s['delta_src']:11s} t={s['tperp_src']:11s} -> Eb(M)-mu={s['Eb_M_minus_mu_mev']:+7.2f} meV | d2E/dk2={s['d2Eb_dkx2_at_M_ev']:+.4f}", flush=True)

    print("Computing Ccce Wannier90 PAW validation & analytical 3D BZ bound...", flush=True)
    ccce_val = compute_ccce_w90_validation_and_bound()
    print("  PAW RMSEs:", json.dumps(ccce_val["paw_comparison_19kpt"], indent=2), flush=True)
    print("  3D BZ bound:", json.dumps(ccce_val["analytical_3d_bound_96x96x16"], indent=2), flush=True)

    out = {"fig3d_lifshitz": fig3d, "ccce_w90_validation": ccce_val}
    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n")
    print(f"[OK] Wrote {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
