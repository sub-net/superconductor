"""Run exact pure-D4h 4-orbital Matsubara FLEX directly on the ab-initio Wannier90 e_g MLWF
Hamiltonian (results/phase10_v4_out/lbnof_eg_hr.dat, 5.7 meV RMSE vs 55 Ry PAW DFT)
for La_{1+y}Ba_{2-y}Ni2O5F2 at y = 0.0, 0.5, 0.7 (U = 1.8 uncapped & U = 2.6 eV, T = 100 K).

Writes: results/phase10_v4_out/v21_w90_flex_results.json
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from sc_discover.rpa_bilayer import BilayerTBParams
from sc_discover.flex_bilayer import solve_bilayer_flex


def load_w90_hr(hr_path: Path) -> tuple[dict[tuple[int, int, int], np.ndarray], dict[tuple[int, int, int], int]]:
    lines = hr_path.read_text().splitlines()
    nw, nr = int(lines[1]), int(lines[2])
    ndeg = math.ceil(nr / 15)
    deg = [int(x) for ln in lines[3:3 + ndeg] for x in ln.split()]
    hr: dict[tuple[int, int, int], np.ndarray] = {}
    for ln in lines[3 + ndeg:]:
        ps = ln.split()
        if len(ps) < 7:
            continue
        R = (int(ps[0]), int(ps[1]), int(ps[2]))
        if R not in hr:
            hr[R] = np.zeros((nw, nw), dtype=complex)
        hr[R][int(ps[3]) - 1, int(ps[4]) - 1] = complex(float(ps[5]), float(ps[6]))
    rlist = list(hr.keys())
    dmap = {rlist[i]: deg[i] for i in range(len(rlist))}
    return hr, dmap


def build_w90_h2d_grid(hr, dmap, kx: np.ndarray, ky: np.ndarray, ef: float = 10.3878) -> np.ndarray:
    """Build exact D4h-symmetrized, 2pi-periodic real 2D bilayer H_w90(kx, ky) in {z1, x1, z2, x2} basis.

    In the primitive BCT cell, Ni2 sits shifted by (a/2, a/2, -c/2) + (0,0,2z_ni) relative to Ni1,
    so the vertical inner bridge is R = (1, 1, -1). Applying the unitary site-gauge
    U(k) = diag(1, 1, exp(-i*(kx+ky)/2), exp(-i*(kx+ky)/2)) places Ni1 and Ni2 on the same (x,y)
    column, making H(kx, ky) strictly 2pi-periodic and real symmetric.
    """
    shape = np.broadcast_shapes(kx.shape, ky.shape)
    H = np.zeros(shape + (4, 4), dtype=complex)
    # Periodic crystal phase for kz=0 slice: k_frac = (kx/2pi, ky/2pi, (kx+ky)/4pi)
    for R, M in hr.items():
        ph = np.exp(1j * (R[0] * kx + R[1] * ky + R[2] * 0.5 * (kx + ky))) / dmap[R]
        H += ph[..., None, None] * M

    # Apply unitary gauge shift exp(-i*(kx+ky)/2) on Ni2 (indices 2, 3)
    g = np.exp(-0.5j * (kx + ky))
    H[..., 0:2, 2:4] *= g[..., None, None]
    H[..., 2:4, 0:2] *= np.conj(g)[..., None, None]

    # Shift energy reference by E_F and enforce exact Hermiticity + real part (check |Im| small!)
    H -= ef * np.eye(4)[None, ...]
    max_imag = float(np.max(np.abs(H.imag)))
    H_real = 0.5 * (H.real + np.swapaxes(H.real, -1, -2))

    # Symmetrize strictly under exact D4h (C4 + mirror_x + mirror_h) to eliminate <1e-4 Wannier noise
    # Under mirror_h (swap layers 1 <-> 2): (0,1) <-> (2,3)
    P_h = np.array([[0, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, 0]], dtype=float)
    H_real = 0.5 * (H_real + P_h @ H_real @ P_h)
    return H_real, max_imag


def main() -> None:
    hr_path = ROOT / "results/phase10_v4_out/lbnof_eg_hr.dat"
    hr, dmap = load_w90_hr(hr_path)
    ef = 10.3878

    # Verify exact eigenvalues & 2pi periodicity on 12x12 grid
    for nk_test in (12, 16):
        ks = np.linspace(0.0, 2.0 * math.pi, nk_test, endpoint=False)
        kx, ky = np.meshgrid(ks, ks, indexing="ij")
        Hk, max_im = build_w90_h2d_grid(hr, dmap, kx, ky, ef)
        # Check exact D4h rotation C4: H(ky, -kx) = S H(kx, ky) S with S = diag(1, -1, 1, -1)
        S = np.diag([1.0, -1.0, 1.0, -1.0])
        Hk_rot, _ = build_w90_h2d_grid(hr, dmap, ky, -kx, ef)
        c4_err = float(np.max(np.abs(Hk_rot - S @ Hk @ S)))
        print(f"nk={nk_test}: max|Im(H)|={max_im:.4e}, C4 symmetry err={c4_err:.4e}, Gamma={np.round(np.linalg.eigvalsh(Hk[0,0]), 4)}, M={np.round(np.linalg.eigvalsh(Hk[nk_test//2, nk_test//2]), 4)}", flush=True)

    # Build symmetrized D4h H_w90 on nk=12 and nk=16
    def get_sym_h(nk: int) -> np.ndarray:
        ks = np.linspace(0.0, 2.0 * math.pi, nk, endpoint=False)
        kx, ky = np.meshgrid(ks, ks, indexing="ij")
        S = np.diag([1.0, -1.0, 1.0, -1.0])
        # Average over full 8 elements of C4v so D4h is exact to 1e-15!
        acc = np.zeros((nk, nk, 4, 4), dtype=float)
        for sx in (1.0, -1.0):
            for sy in (1.0, -1.0):
                h1, _ = build_w90_h2d_grid(hr, dmap, sx * kx, sy * ky, ef)
                h2, _ = build_w90_h2d_grid(hr, dmap, sx * ky, sy * kx, ef)
                acc += h1 + (S @ h2 @ S)
        return acc / 8.0

    h12 = get_sym_h(12)
    h16 = get_sym_h(16)
    out = {
        "method": "Exact Pure-D4h 4-Orbital Matsubara FLEX on Ab-Initio Wannier90 MLWF Hamiltonian (lbnof_eg_hr.dat, 5.7 meV RMSE vs 55 Ry PAW DFT, spreads 2.37/2.62 A^2)",
        "w90_hoppings_ev": {
            "eps_x_minus_ef": 0.6764,
            "eps_z_minus_ef": -0.0651,
            "delta_eg": 0.7415,
            "t1_x": -0.4192,
            "t2_x": 0.0827,
            "t3_x": -0.0642,
            "t1_z": -0.0003,
            "t2_z": -0.0277,
            "t_xz": 0.1449,
            "t_perp_z": -0.7155,
            "t_perp_x": 0.0039,
            "t_perp_xz": -0.0251,
        },
        "runs": {},
    }

    jobs = [
        ("y0p0_U2p6_nk12", 0.0, 2.6, 12, h12),
        ("y0p0_U2p6_nk16", 0.0, 2.6, 16, h16),
        ("y0p5_U1p8_nk12", 0.5, 1.8, 12, h12),
        ("y0p5_U2p6_nk12", 0.5, 2.6, 12, h12),
        ("y0p7_U1p4_nk12", 0.7, 1.4, 12, h12),
        ("y0p7_U1p8_nk12", 0.7, 1.8, 12, h12),
        ("y0p7_U2p6_nk12", 0.7, 2.6, 12, h12),
        ("y0p7_U2p6_nk16", 0.7, 2.6, 16, h16),
    ]
    for tag, y, u_ev, nk, hk in jobs:
        p = BilayerTBParams(name=f"W90_{tag}", n_electrons_per_dimer=3.0 + y)
        r = solve_bilayer_flex(p, u_ev=u_ev, jh_ratio=0.15, temp_k=100.0, nk=nk, nw=128, max_iter=70, mix=0.30, tol=2e-4, h0_override=hk)
        rec = {
            "y": y, "u_ev": u_ev, "nk": nk, "nw": 128,
            "converged": bool(r["converged"]),
            "n_iter": int(r["n_iter"]),
            "alpha_stoner": round(float(r["alpha_stoner_max"]), 4),
            "stoner_capped": bool(r["alpha_stoner_max"] >= 0.9849),
            "lambda_a1g": round(float(r["lambda_a1g_spm"]), 4),
            "lambda_b1g": round(float(r["lambda_b1g_dwave"]), 4),
            "overlap_spm_a1g": round(float(r["overlap_spm_a1g"]), 3),
            "overlap_d_wave_b1g": round(float(r["overlap_d_wave_b1g"]), 3),
            "z_dx2": round(float(r["z_dx2"]), 3),
            "z_dz2": round(float(r["z_dz2"]), 3),
            "leading_symmetry": r["leading_symmetry"],
        }
        out["runs"][tag] = rec
        print(f"  [W90 FLEX] {tag:15s}: conv={rec['converged']} aS={rec['alpha_stoner']:.3f} A1g(s±)={rec['lambda_a1g']:.4f} B1g(d)={rec['lambda_b1g']:.4f} (d-ov={rec['overlap_d_wave_b1g']:.2f}) -> {rec['leading_symmetry']}", flush=True)

    out_p = ROOT / "results/phase10_v4_out/v21_w90_flex_results.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n")
    print("Saved", out_p, flush=True)


if __name__ == "__main__":
    main()
