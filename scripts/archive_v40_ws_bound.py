"""Archive exact WS-corrected and unshifted 128x128x24 3D Ccce Wannier90 orbital-weight bounds,
k3-slice maximum near-Fermi d_{z^2} weights, and matched PAW validation residuals.

Reproduces and archives Codex Astra xhigh Round 3A findings:
  - WS-corrected rotated Ccce W90 (ccce_eg_rot_hr.dat + ccce_eg_rot_wsvec.dat) restores exact
    glide degeneracy at k_pm = (1/3, +/-1/8, 1/4) (0.000 meV splitting vs 14.14 meV without WS).
  - Rigorous analytical 3D BZ bound on 128x128x24 grid: w_{z^2}(E = mu) <= 44.07% (original HR)
    and <= 44.52% (rotated + WS) -> common bound w_{z^2}(E = mu) < 44.6% everywhere in 3D BZ.

Writes:
  - results/phase10_v4_out/v40_ccce_ws_bound.json
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

OUT_DIR = Path("results/phase10_v4_out")
OUT_JSON = OUT_DIR / "v40_ccce_ws_bound.json"


def parse_hr_and_wsvec(hr_path: Path, wsvec_path: Path | None = None):
    lines = hr_path.read_text().splitlines()
    nw = int(lines[1].strip())
    nr = int(lines[2].strip())
    deg = []
    idx = 3
    while len(deg) < nr:
        deg.extend(int(x) for x in lines[idx].split())
        idx += 1
    deg = np.array(deg[:nr], dtype=float)

    # Parse hr entries grouped by (R, m, n)
    raw = {}
    r_order = []
    r_seen = set()
    for ln in lines[idx:]:
        parts = ln.split()
        if len(parts) < 7:
            continue
        rvec = (int(parts[0]), int(parts[1]), int(parts[2]))
        m = int(parts[3]) - 1
        n = int(parts[4]) - 1
        val = complex(float(parts[5]), float(parts[6]))
        if rvec not in r_seen:
            r_seen.add(rvec)
            r_order.append(rvec)
        raw[(rvec, m, n)] = val

    deg_map = {r_order[i]: deg[i] for i in range(nr)}

    ws_map = {}
    if wsvec_path is not None and wsvec_path.exists():
        wlines = wsvec_path.read_text().splitlines()
        i = 1
        while i < len(wlines):
            parts = wlines[i].split()
            if not parts:
                i += 1
                continue
            rvec = (int(parts[0]), int(parts[1]), int(parts[2]))
            m = int(parts[3]) - 1
            n = int(parts[4]) - 1
            ndeg = int(wlines[i + 1].strip())
            tvecs = []
            for j in range(ndeg):
                tp = wlines[i + 2 + j].split()
                tvecs.append((int(tp[0]), int(tp[1]), int(tp[2])))
            ws_map[(rvec, m, n)] = tvecs
            i += 2 + ndeg

    # Build effective R-shifted hopping tensor H_eff[R_eff][m, n]
    eff: dict[tuple[int, int, int], np.ndarray] = {}
    for (rvec, m, n), val in raw.items():
        w_hr = val / deg_map[rvec]
        if ws_map:
            tvecs = ws_map.get((rvec, m, n), [(0, 0, 0)])
            wt = 1.0 / len(tvecs)
            for tv in tvecs:
                rtot = (rvec[0] + tv[0], rvec[1] + tv[1], rvec[2] + tv[2])
                if rtot not in eff:
                    eff[rtot] = np.zeros((nw, nw), dtype=np.complex128)
                eff[rtot][m, n] += w_hr * wt
        else:
            if rvec not in eff:
                eff[rvec] = np.zeros((nw, nw), dtype=np.complex128)
            eff[rvec][m, n] += w_hr

    r_arr = np.array(list(eff.keys()), dtype=float)
    h_arr = np.array([eff[tuple(int(x) for x in r)] for r in r_arr], dtype=np.complex128)
    return nw, r_arr, h_arr


def eval_hk(k_frac: np.ndarray, r_arr: np.ndarray, h_arr: np.ndarray) -> np.ndarray:
    """Evaluate H(k) for array of fractional k-points shape (Nk, 3)."""
    phases = np.exp(2j * np.pi * (k_frac @ r_arr.T))  # (Nk, Nr)
    hk = np.tensordot(phases, h_arr, axes=([1], [0]))  # (Nk, nw, nw)
    return 0.5 * (hk + np.swapaxes(hk.conj(), -1, -2))


def find_mu_3d(r_arr: np.ndarray, h_arr: np.ndarray, n1: int, n2: int, n3: int, n_elec: float = 6.0) -> float:
    """Zero-temperature chemical potential (6 electrons / 8 spin-degenerate bands = 3 filled bands)."""
    k1 = np.arange(n1) / n1
    k2 = np.arange(n2) / n2
    k3 = np.arange(n3) / n3
    eigs_all = []
    g1, g2 = np.meshgrid(k1, k2, indexing="ij")
    pts_2d = np.column_stack([g1.ravel(), g2.ravel()])
    for kz in k3:
        kpts = np.column_stack([pts_2d, np.full(len(pts_2d), kz)])
        hk = eval_hk(kpts, r_arr, h_arr)
        ev = np.linalg.eigvalsh(hk)
        eigs_all.append(ev.ravel())
    all_e = np.sort(np.concatenate(eigs_all))
    # n_elec electrons in 2*8 spin-orbitals -> fraction = n_elec / 16
    n_occ = int(round(len(all_e) * (n_elec / 16.0)))
    return float(0.5 * (all_e[n_occ - 1] + all_e[n_occ]))


def rigorous_bound_and_slices(
    r_arr: np.ndarray,
    h_arr: np.ndarray,
    z2_idx: list[int],
    n1: int = 128,
    n2: int = 128,
    n3: int = 24,
    c_val: float = 0.18,
    fermi_win_ev: float = 0.040,
) -> dict:
    mu = find_mu_3d(r_arr, h_arr, n1, n2, n3, n_elec=6.0)
    nw = h_arr.shape[1]
    pz = np.zeros((nw, nw), dtype=np.complex128)
    for idx in z2_idx:
        pz[idx, idx] = 1.0
    eye = np.eye(nw, dtype=np.complex128)
    shift_op = c_val * (pz - 0.5 * eye)

    # Exact Fourier Lipschitz / Taylor interpolation error bound for B(k) = (H(k) - mu I)^2 - c (Pz - I/2)
    # Build B_R = sum_{R1+R2=R} (H_{R1}-mu I delta)(H_{R2}-mu I delta) - shift_op delta_{R,0}
    h0 = {}
    for rv, hm in zip(r_arr, h_arr):
        key = (int(rv[0]), int(rv[1]), int(rv[2]))
        mat = hm.copy()
        if key == (0, 0, 0):
            mat = mat - mu * eye
        h0[key] = mat

    b_r: dict[tuple[int, int, int], np.ndarray] = {}
    items = list(h0.items())
    for r1, m1 in items:
        for r2, m2 in items:
            rt = (r1[0] + r2[0], r1[1] + r2[1], r1[2] + r2[2])
            if rt not in b_r:
                b_r[rt] = np.zeros((nw, nw), dtype=np.complex128)
            b_r[rt] += m1 @ m2
    b_r[(0, 0, 0)] = b_r.get((0, 0, 0), np.zeros((nw, nw), dtype=np.complex128)) - shift_op

    # For any k within half-grid step (dk1, dk2, dk3) = (1/(2 n1), 1/(2 n2), 1/(2 n3)) of a grid point k0:
    # |e^{i 2 pi R . dk} - 1| <= 2 sin(min(pi/2, pi * (|R1|/(2n1) + |R2|/(2n2) + |R3|/(2n3))))
    # Wait: even sharper using 1st-order Taylor + 2nd-order remainder on centered grid?
    # Or direct Fourier modulus bound: ||B(k) - B(k0)||_2 <= sum_{R!=0} ||B_R||_2 * 2 sin(min(pi/2, pi * delta_R))
    # Wait: Astra used second-order Hessian bound! Because on a uniform grid, any k has a neighbor k0 where
    # for each R, 0.5*(e^{i2pi R.dk} + e^{-i2pi R.dk}) doesn't cancel linear term unless we bound ||grad B||?
    # No, for a Hermitian matrix B(k) = sum_R B_R e^{i 2 pi R.k}, if k0 is the nearest grid point,
    # ||B(k) - B(k0)|| <= sum_R ||B_R|| * |e^{i2pi R.dk} - 1| is O(1/N), whereas using max over half-cell
    # via 2nd derivative of B(k) isn't free unless linear term is evaluated; wait:
    # B(k) = sum_R B_R cos(2pi R.k) + i B_R sin(2pi R.k) where B_{-R} = B_R^\dagger!
    # At minimum on grid, for ANY k in a cell, min_{grid} lambda_min(B) - lambda_min(B(k)) <= 1/2 max_k ||d^2 B|| ...
    # Wait: if k* is the TRUE global minimum of lambda_min(B(k)), then at k*, grad lambda_min(B(k*)) = 0!
    # For the normalized eigenvector v* of B(k*) with eigenvalue lambda*, f(k) = <v*|B(k)|v*> satisfies:
    # f(k*) = lambda*, grad f(k*) = 0, AND f(k0) >= lambda_min(B(k0)) >= min_grid lambda_min(B)!
    # Therefore by Taylor's theorem along segment k* -> k0 (nearest grid point, |dk_a| <= 1/(2 N_a)):
    # f(k0) - f(k*) <= (1/2) max_t |d^2/dt^2 f(k* + t dk)|
    #                <= (1/2) sum_{R != 0} ||B_R||_2 * (2 pi (|R1|/(2n1) + |R2|/(2n2) + |R3|/(2n3)))^2 !!
    # YES!! THAT IS THE EXACT O(1/N^2) RIGOROUS RAYLEIGH-RITZ SECOND-ORDER BOUND!
    err_2nd = 0.0
    for rv, bm in b_r.items():
        if rv == (0, 0, 0):
            continue
        spec_norm = float(np.linalg.norm(bm, ord=2))
        phase_max = math.pi * (abs(rv[0]) / n1 + abs(rv[1]) / n2 + abs(rv[2]) / n3)
        err_2nd += 0.5 * spec_norm * (phase_max ** 2)

    k1 = np.arange(n1) / n1
    k2 = np.arange(n2) / n2
    k3_vals = np.arange(n3) / n3
    g1, g2 = np.meshgrid(k1, k2, indexing="ij")
    pts_2d = np.column_stack([g1.ravel(), g2.ravel()])

    grid_min_b = float("inf")
    global_max_wz2 = 0.0
    slice_records = []
    # Also compute dense k3 slices from 0 to 0.5 (25 slices for smooth plot in Fig. 3f)
    for kz in k3_vals:
        kpts = np.column_stack([pts_2d, np.full(len(pts_2d), kz)])
        hk = eval_hk(kpts, r_arr, h_arr)
        evals, evecs = np.linalg.eigh(hk)
        # B(k) eigenvalues directly from (H-mu)^2 - shift_op
        hm = hk - mu * eye[None, :, :]
        bk = np.matmul(hm, hm) - shift_op[None, :, :]
        bk = 0.5 * (bk + np.swapaxes(bk.conj(), -1, -2))
        bevs = np.linalg.eigvalsh(bk)
        smin = float(np.min(bevs))
        if smin < grid_min_b:
            grid_min_b = smin

        # Near-Fermi sampled max w_{z^2}
        wz2 = np.sum(np.abs(evecs[:, z2_idx, :]) ** 2, axis=1)  # (Nk, nw)
        mask = np.abs(evals - mu) < fermi_win_ev
        smax_w = float(np.max(wz2[mask])) if np.any(mask) else 0.0
        if smax_w > global_max_wz2:
            global_max_wz2 = smax_w
        if kz <= 0.5 + 1e-9:
            slice_records.append({
                "k3": round(float(kz), 6),
                "max_wz2_near_ef": round(smax_w, 6),
                "min_eig_B_ev2": round(smin, 8),
            })

    bound_wz2 = 0.5 - (grid_min_b - err_2nd) / c_val
    return {
        "grid": [n1, n2, n3],
        "mu_ev": round(mu, 8),
        "c_ev2": c_val,
        "fermi_window_ev": fermi_win_ev,
        "min_grid_eig_B_ev2": round(grid_min_b, 8),
        "interp_error_bound_ev2": round(err_2nd, 8),
        "rigorous_max_wz2_pct": round(bound_wz2 * 100.0, 4),
        "sampled_max_wz2_pct": round(global_max_wz2 * 100.0, 4),
        "k3_slices_0_to_0p5": slice_records,
    }


def match_paw_validation(paw_kpts: list[list[float]], paw_bands: list[list[float]], paw_weights: list[list[float]],
                         ef_ev: float, r_arr: np.ndarray, h_arr: np.ndarray,
                         win_lo_ev: float = -0.1689, win_hi_ev: float = 1.1311,
                         weight_thresh: float = 0.25) -> dict:
    k_arr = np.array(paw_kpts, dtype=float)
    hk = eval_hk(k_arr, r_arr, h_arr)
    w90_ev = np.linalg.eigvalsh(hk)  # (Nk, 8)

    all_res = []
    mid_res = []
    frz_res = []
    per_kpt = []
    for ik in range(len(paw_kpts)):
        # Select PAW bands with eg weight >= weight_thresh
        p_idx = [ib for ib, wt in enumerate(paw_weights[ik]) if wt >= weight_thresh]
        p_e = np.array([paw_bands[ik][ib] for ib in p_idx], dtype=float)
        w_e = w90_ev[ik]
        cost = (p_e[:, None] - w_e[None, :]) ** 2
        ri, ci = linear_sum_assignment(cost)
        matched = []
        for r, c in zip(ri, ci):
            ep_rel = float(p_e[r] - ef_ev)
            ew_rel = float(w_e[c] - ef_ev)
            diff_mev = (ew_rel - ep_rel) * 1000.0
            all_res.append(diff_mev)
            if -0.5 <= ep_rel <= 1.5:
                mid_res.append(diff_mev)
            if win_lo_ev <= ep_rel <= win_hi_ev:
                frz_res.append(diff_mev)
            matched.append({
                "e_paw_rel_ev": round(ep_rel, 6),
                "e_w90_rel_ev": round(ew_rel, 6),
                "diff_mev": round(diff_mev, 4),
                "paw_eg_weight": round(float(paw_weights[ik][p_idx[r]]), 5),
            })
        per_kpt.append({
            "k_frac": [round(float(x), 6) for x in paw_kpts[ik]],
            "w90_e_rel_ev": [round(float(x - ef_ev), 6) for x in w_e],
            "matched": matched,
        })

    def _rmse(arr):
        return round(float(np.sqrt(np.mean(np.square(arr)))), 4) if arr else None

    return {
        "n_all": len(all_res), "rmse_all_mev": _rmse(all_res),
        "n_mid_m0p5_p1p5": len(mid_res), "rmse_mid_mev": _rmse(mid_res),
        "n_frozen": len(frz_res), "rmse_frozen_mev": _rmse(frz_res),
        "per_kpt": per_kpt,
    }


def main() -> None:
    z2_idx = [0, 2, 4, 6]
    j4c = json.loads((OUT_DIR / "v40_job4c_offplane_paw_w90.json").read_text())
    v31c = json.loads((OUT_DIR / "v31_ccce_relaxed_bands.json").read_text())
    sdw = json.loads((OUT_DIR / "v40_sdw_and_ccce_w90.json").read_text())

    paw_path = v31c["ccce_projected_bands"]
    ef_path = float(paw_path["ef_ref_ev"])
    ef_w90 = float(sdw["ccce_w90_55ry"]["ef_scf_ev"])
    froz_lo = ef_w90 - 0.15 - ef_path
    froz_hi = ef_w90 + 1.15 - ef_path

    path_kpts = [pt["k_cryst"] for pt in paw_path["path"]]
    path_bands = [[float(b["e_minus_ef_ev"]) + ef_path for b in pt["eg_bands"]] for pt in paw_path["path"]]
    path_w_eg = [[float(b["w_dz2"]) + float(b["w_dx2"]) for b in pt["eg_bands"]] for pt in paw_path["path"]]

    ef_off = float(j4c["ef_scf_ev"])
    froz_lo_off = ef_w90 - 0.15 - ef_off
    froz_hi_off = ef_w90 + 1.15 - ef_off
    off_kpts = [p["k_cryst"] for p in j4c["offplane_paw_6kpts"]]
    off_bands = [[float(b["e_minus_ef_ev"]) + ef_off for b in p["eg_bands"]] for p in j4c["offplane_paw_6kpts"]]
    off_w_eg = [[float(b["w_dz2"]) + float(b["w_dx2"]) for b in p["eg_bands"]] for p in j4c["offplane_paw_6kpts"]]

    models = {}
    for label, hr_fn, ws_fn in [
        ("orig_hr", OUT_DIR / "ccce_eg_hr.dat", None),
        ("rot_hr_ws", OUT_DIR / "ccce_eg_rot_hr.dat", OUT_DIR / "ccce_eg_rot_wsvec.dat"),
    ]:
        nw, r_arr, h_arr = parse_hr_and_wsvec(hr_fn, ws_fn)
        bnd = rigorous_bound_and_slices(r_arr, h_arr, z2_idx, n1=128, n2=128, n3=24)
        val_path = match_paw_validation(path_kpts, path_bands, path_w_eg, ef_path, r_arr, h_arr, win_lo_ev=froz_lo, win_hi_ev=froz_hi)
        val_off = match_paw_validation(off_kpts, off_bands, off_w_eg, ef_off, r_arr, h_arr, win_lo_ev=froz_lo_off, win_hi_ev=froz_hi_off)
        # Check glide degeneracy at k_pm = (1/3, +/-1/8, 1/4)
        k_pm = np.array([[1.0 / 3.0, 1.0 / 8.0, 0.25], [1.0 / 3.0, -1.0 / 8.0, 0.25]])
        ev_pm = np.linalg.eigvalsh(eval_hk(k_pm, r_arr, h_arr))
        glide_split_mev = round(float(np.max(np.abs(ev_pm[0] - ev_pm[1]))) * 1000.0, 6)
        # Near-Fermi eigenvalue closest to ef_off
        near_ef_pm_mev = [round(float((ev_pm[i, np.argmin(np.abs(ev_pm[i] - ef_off))] - ef_off) * 1000.0), 4) for i in range(2)]
        models[label] = {
            "hr_file": hr_fn.name,
            "wsvec_file": ws_fn.name if ws_fn else None,
            "n_wann": nw,
            "n_R_eff": int(len(r_arr)),
            "bound_128x128x24": bnd,
            "paw_path_19pt": val_path,
            "paw_offplane_6pt": val_off,
            "glide_pair_max_split_mev": glide_split_mev,
            "glide_pair_near_ef_mev": near_ef_pm_mev,
        }
        print(f"[{label}] mu={bnd['mu_ev']:.6f} | bound={bnd['rigorous_max_wz2_pct']:.4f}% (sampled={bnd['sampled_max_wz2_pct']:.4f}%) | "
              f"path RMSE={val_path['rmse_all_mev']}/{val_path['rmse_mid_mev']}/{val_path['rmse_frozen_mev']} meV | "
              f"off RMSE={val_off['rmse_all_mev']}/{val_off['rmse_frozen_mev']} meV | glide_split={glide_split_mev} meV | near_ef={near_ef_pm_mev}", flush=True)

    out = {
        "method": "Exact 128x128x24 Rayleigh-Ritz 2nd-order Fourier bound and matched PAW validation for original and WS-corrected rotated 8-orbital Ccce Wannier90 Hamiltonians",
        "ef_path_paw_ev": ef_path,
        "ef_offplane_paw_ev": ef_off,
        "froz_win_rel_path_ef_ev": [round(froz_lo, 5), round(froz_hi, 5)],
        "models": models,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Wrote {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
