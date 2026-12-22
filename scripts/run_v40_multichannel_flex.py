"""Run the v4.0 five-channel isolated-bilayer FLEX matrix and export gap signs."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import sys

# Each independent FLEX point gets a process and single-threaded linear algebra.
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from scripts.run_phase10_flex_sweep import fit_4obs_tb  # noqa: E402
from scripts.run_v31_w90_flex import HR, OUT, check_grid, hoppings, isolated  # noqa: E402
from sc_discover.flex_bilayer import solve_bilayer_flex  # noqa: E402
from sc_discover.rpa_bilayer import LA3NI2O7_20GPA_TB, BilayerTBParams  # noqa: E402


def run(p, y, h, nk, u):
    high_stoner = y == 0.7 and u == 1.8
    r = solve_bilayer_flex(
        p,
        u_ev=u,
        jh_ratio=0.15,
        temp_k=100,
        nk=nk,
        nw=512,
        h0_override=h,
        max_iter=100,
        tol=5e-5,
        mix=0.20 if high_stoner else 0.35,
        stoner_cap=0.992 if high_stoner else 0.985,
        extra_channels=True,
        fs_nk=384 if y in (0.0, 0.5) and u == 2.6 else None,
    )
    return dict(r, model="W90" if h is not None else p.name, y=y)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    coeff = isolated(hoppings()[0])
    controls = [
        replace(LA3NI2O7_20GPA_TB, name="La3Ni2O7_Luo_29.5GPa"),
        fit_4obs_tb("La3Ni2O7_untilted_0GPa", -0.025, 1.1831, 3.6443, 0.440)[0],
        fit_4obs_tb("LaSr2Ni2O5Cl2_0GPa", -0.432, 1.2907, 3.4393, 0.194)[0],
    ]
    errors = {}
    jobs = []
    for nk in (24, 16):
        h, errors[nk] = check_grid(coeff, nk)
        for y in (0.0, 0.5) if nk == 24 else (0.0, 0.3, 0.5, 0.7):
            p = BilayerTBParams(name="La1+yBa2-yNi2O5F2", n_electrons_per_dimer=3 + y)
            us = (1.4, 1.8) if y == 0.7 else (1.4, 1.8, 2.2, 2.6)
            jobs.extend((p, y, h, nk, u) for u in ((2.6,) if nk == 24 else us))
    jobs.extend((p, None, None, 16, 2.6) for p in controls)

    runs = []
    print("model y nk U converged alpha_final A1g B1g B2g A2g Eu_triplet", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(run, *job) for job in jobs]):
            r = future.result()
            runs.append(r)
            print(
                r["model"],
                r["y"],
                r["nk"],
                r["u_ev"],
                r["converged"],
                f"{r['alpha_stoner_final_raw']:.6f}",
                *(f"{value:.8f}" for value in r["eigenvalues"].values()),
                flush=True,
            )
    runs.sort(key=lambda r: (r["nk"], r["y"] is None, r["model"], r["y"], r["u_ev"]))
    out = dict(
        hr_sha256=hashlib.sha256(HR.read_bytes()).hexdigest(),
        model="Exact 2pi-periodic isolated W90 bilayer, filling 3+y. Controls use the v3.1 tight-binding models.",
        controls=[asdict(p) for p in controls],
        symmetry_errors_ev=errors,
        method=(
            "Wick-corrected particle-hole FLEX. nw counts both signs. A1g and B1g use the D4h wedge, "
            "B2g, A2g and Eu use full-zone spatial FFTs. Singlets retain odd-frequency orbital-antisymmetric "
            "components. Eu_triplet is the even-frequency p_x sector only, symmetric in layer and orbital "
            "indices, with both bonding and antibonding blocks. p_y is degenerate by D4h."
        ),
        fs_points=(
            "kx, ky in radians on [-pi,pi), +x first, +y second. Periodic Fourier interpolation of "
            "H0 + Re Sigma(i*pi*T) - mu and the two real gap matrices to fs_nk before band projection "
            "and linear edge crossing. Sheet = layer parity and ascending band (0,1). Each gap is "
            "divided by its largest-magnitude signed orbital entry at i*pi*T. Only relative signs "
            "within a channel are meaningful. fermi_surface_gaps retains the coarse grid in units of pi."
        ),
        runs=runs,
    )
    path = OUT / "v40_multichannel_flex.json"
    path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
