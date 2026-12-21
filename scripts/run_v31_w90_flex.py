"""Reproduce the v3.1 isolated-bilayer FLEX matrix and cutoff checks."""

# ruff: noqa: E402
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from scripts.run_phase10_flex_sweep import fit_4obs_tb
from scripts.run_v21_w90_flex import load_w90_hr
from sc_discover.flex_bilayer import KB_EV_PER_K, _Time, _Wedge, _bare_tau, _chi, _layers, solve_bilayer_flex
from sc_discover.rpa_bilayer import LA3NI2O7_20GPA_TB, BilayerTBParams, build_h4_grid, compute_chi0_tensor

OUT = ROOT / "results/phase10_v4_out"
HR = OUT / "lbnof_eg_hr.dat"
EF = 10.3878
S = np.diag([1.0, -1.0, 1.0, -1.0])
P = np.roll(np.eye(4), 2, axis=0)


def hoppings():
    """Use doubled planar coordinates. R3 counts BCT half-cell translations.

    Layer 1 is the origin. Move layer 2 to its vertical partner with
    primitive translation (1,1,-1). Keep conventional +x,+y,+z. The
    bilayer centre displacement excludes internal Ni heights. Preserve
    every Wigner-Seitz weight, even for the |dz|=2 periodic images.
    """
    hr, deg = load_w90_hr(HR)
    assert hr[1, 1, -1][0, 2] == -0.715515
    assert hr[-1, 0, 0][0, 1] == 0.144878 and hr[0, -1, 0][0, 1] == -0.144878
    terms = {}
    stats = {}
    for (x, y, z), matrix in hr.items():
        assert not matrix.imag.any()
        for a, b in np.ndindex(4, 4):
            d = b // 2 - a // 2
            dz = z + d
            rx, ry = 2 * x + z - d, 2 * y + z - d
            assert rx % 2 == ry % 2 == dz % 2
            v = matrix[a, b].real
            w = v / deg[x, y, z]
            terms.setdefault((rx, ry, dz), np.zeros((4, 4)))[a, b] += w
            info = stats.setdefault(str(abs(dz)), dict(count=0, raw_meV=0.0, weighted_meV=0.0))
            info["count"] += 1
            info["raw_meV"] = max(info["raw_meV"], 1000 * abs(v))
            info["weighted_meV"] = max(info["weighted_meV"], 1000 * abs(w))
    terms[0, 0, 0] -= EF * np.eye(4)
    for (x, y, z), m in terms.items():
        assert np.array_equal(m, terms[-x, -y, -z].T)
    return terms, stats


def isolated(terms, remove_t3x=False):
    """Project coefficients before Fourier transformation. No imaginary truncation."""
    out = {}
    for (x, y, z), m in terms.items():
        if z:
            continue
        assert x % 2 == y % 2 == 0
        x, y = x // 2, y // 2
        m = (m + P @ m @ P) / 2
        for sx in (-1, 1):
            for sy in (-1, 1):
                for key, v in [((sx * x, sy * y), m), ((sy * y, sx * x), S @ m @ S)]:
                    out.setdefault(key, np.zeros((4, 4)))[:] += v / 8
    for (x, y), m in out.items():
        if remove_t3x and x * x + y * y == 4:
            m[1, 1] = m[3, 3] = 0.0
    for (x, y), m in out.items():
        assert np.max(abs(m - out[-x, -y])) < 1e-14
        assert np.max(abs(m - m.T)) < 1e-14
    return out


def h2d(coeff, kx, ky):
    return sum(np.cos(x * kx + y * ky)[..., None, None] * m for (x, y), m in coeff.items())


def grid_k(nk):
    k = 2 * np.pi * np.arange(nk) / nk
    return np.meshgrid(k, k, indexing="ij")


def check_grid(coeff, nk):
    kx, ky = grid_k(nk)
    h = h2d(coeff, kx, ky)
    neg = -np.arange(nk) % nk
    errors = dict(
        mirror_x=h[neg] - h,
        mirror_y=h[:, neg] - h,
        mirror_h=P @ h @ P - h,
        C4=S @ h @ S - h[:, neg].swapaxes(0, 1),
        TR=h[neg][:, neg] - h.conj(),
        hermitian=h - h.swapaxes(-1, -2).conj(),
        periodic_x=h2d(coeff, kx + 2 * np.pi, ky) - h,
        periodic_y=h2d(coeff, kx, ky + 2 * np.pi) - h,
    )
    errors = {k: float(np.max(abs(v))) for k, v in errors.items()}
    errors["discarded_imaginary"] = float(np.max(abs(h.imag)))
    assert max(errors.values()) < 1e-12 and errors["discarded_imaginary"] == 0
    return h, errors


def compare(terms, coeff, nk, centered):
    x, y = grid_k(nk)
    if centered:
        x, y = x - np.pi, y - np.pi
    full = np.zeros(x.shape + (4, 4), complex)
    raw = np.zeros_like(full)
    for (i, j, z), m in terms.items():
        part = np.exp(0.5j * (i * x + j * y))[..., None, None] * m
        full += part
        if not z:
            raw += part
    assert np.max(abs(full - full.conj().swapaxes(-1, -2))) < 1e-12
    eig = np.linalg.eigvalsh
    delta = abs(eig(full) - eig(h2d(coeff, x, y)))
    return dict(
        max_eigenvalue_difference_meV=float(delta.max() * 1000),
        index_xy_band=list(map(int, np.unravel_index(delta.argmax(), delta.shape))),
        before_D4h_max_eigenvalue_difference_meV=float(abs(eig(full) - eig(raw)).max() * 1000),
        before_D4h_max_imaginary_meV=float(abs(raw.imag).max() * 1000),
    )


def bare_check(h, ne):
    """Compare active blocks with the independent band-sum Lindhard tensor."""
    nk = len(h)
    grid = _Wedge(nk)
    t = KB_EV_PER_K * 100
    e, u = np.linalg.eigh(h)
    mu = brentq(lambda m: 2 * expit((m - e) / t).sum() / nk**2 - ne, e.min() - 1, e.max() + 1)
    ref = compute_chi0_tensor(e - mu, u, 0, 0, temp_ev=t)
    idx = [0, 1, 4, 5, 10, 11, 14, 15]
    ref = ref[np.ix_(idx, idx)]
    blocks = h[grid.i, grid.j, :2].reshape(-1, 2, 2, 2).transpose(0, 2, 1, 3)
    ep, up = np.linalg.eigh(_layers(blocks[:, None])[:, 0])
    out = dict(
        analytic_chi0_0000=float(ref[0, 0]), analytic_max_eigenvalue=float(np.linalg.eigvalsh(ref).max())
    )
    for nw in (64, 128, 256, 512):
        time = _Time(nw, t)
        gt = _bare_tau(ep - mu, up, time)
        gr = grid.space(_layers(gt)) / (2 * nk**2)
        _, chi = _chi(gr, grid, time)
        a, b = _layers(chi)[0, 0].real / 2
        actual = np.block([[a, b], [b, a]])
        old_tau = (np.arange(nw) + 0.5) / (nw * t)
        old = (
            -np.exp(
                -np.maximum(e - mu, 0)[:, :, None] * old_tau[:, None]
                + np.minimum(e - mu, 0)[:, :, None] * (1 / t - old_tau[:, None])
            )
            * expit(abs(e - mu) / t)[:, :, None]
        )
        g00 = (old * u[:, :, None, 0, :] ** 2).sum(-1)
        out[str(nw)] = dict(
            n_tau=time.n,
            chi0_0000=float(actual[0, 0]),
            max_eigenvalue=float(np.linalg.eigvalsh(actual).max()),
            max_abs_tensor_error=float(np.max(abs(actual - ref))),
            old_midpoint_0000=float((g00 * g00[:, :, ::-1]).mean() / t),
        )
    return out


def run(job, cap=0.985, mix=0.35):
    name, y, p, h, nk, nw, u = job
    r = solve_bilayer_flex(
        p,
        u_ev=u,
        jh_ratio=0.15,
        temp_k=100,
        nk=nk,
        nw=nw,
        h0_override=h,
        max_iter=100,
        mix=mix,
        tol=5e-5,
        stoner_cap=cap,
    )
    r["lambda_a1g"] = r.pop("lambda_a1g_spm")
    return dict(r, model=name, y=y)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    terms, stats = hoppings()
    coeff = isolated(terms)
    no3 = isolated(terms, True)
    controls = [
        replace(LA3NI2O7_20GPA_TB, name="La3Ni2O7_Luo_29.5GPa"),
        fit_4obs_tb("La3Ni2O7_untilted_0GPa", -0.025, 1.1831, 3.6443, 0.440)[0],
        fit_4obs_tb("LaSr2Ni2O5Cl2_0GPa", -0.432, 1.2907, 3.4393, 0.194)[0],
    ]
    out = dict(
        hr_sha256=hashlib.sha256(HR.read_bytes()).hexdigest(),
        bilayer_displacement_units="c/2, absolute. |dz|=2 images may alias on the 6x6x2 mesh",
        hopping_by_abs_dz=stats,
        t3x_ev=coeff[2, 0][1, 1],
        max_interbilayer_meV=max(s["weighted_meV"] for k, s in stats.items() if k != "0"),
        controls=[asdict(p) for p in controls],
        symmetry_errors_ev={},
        kz0_comparison={},
        bare_chi0_per_ev={},
        runs=[],
        method="Dynamic PH FLEX, Wick-corrected D5a. nw counts both signs. FS crossings of H0+Re Sigma(iπT)-mu, linear edge interpolation. Layer parity and ascending band (0,1). Each gap normalised by largest signed orbital entry.",
    )
    jobs = []
    for nk in (12, 16, 20, 24):
        h, err = check_grid(coeff, nk)
        h3, err3 = check_grid(no3, nk)
        out["symmetry_errors_ev"][nk] = dict(W90=err, no_t3x=err3)
        out["kz0_comparison"][nk] = {
            "[0,2pi)": compare(terms, coeff, nk, False),
            "[-pi,pi)": compare(terms, coeff, nk, True),
        }
        if nk > 16:
            continue
        models = [
            ("W90", y, BilayerTBParams(name="La1+yBa2-yNi2O5F2", n_electrons_per_dimer=3 + y), h)
            for y in (0.0, 0.3, 0.5, 0.7)
        ]
        models.append(("no_t3x", 0.7, models[-1][2], h3))
        models += [(p.name, None, p, build_h4_grid(p, *grid_k(nk))) for p in controls]
        for name, y, p, hk in models:
            key = f"{name}_y{y}_nk{nk}"
            out["bare_chi0_per_ev"][key] = bare_check(hk, p.n_electrons_per_dimer)
            for u in (2.6,) if y is None else (1.4, 1.8, 2.2, 2.6):
                for nw in (128, 256, 512):
                    jobs.append((name, y, p, hk, nk, nw, u))
    path = OUT / "v31_w90_flex_verified.json"
    runs = out["runs"]
    out["cap_sensitivity"] = []
    sensitivity = [job for job in jobs if job[0] == "W90" and job[1] == 0.7 and job[-1] == 1.8]
    with ProcessPoolExecutor(max_workers=args.workers) as pool, path.with_suffix(".partial").open("w") as log:
        futures = [pool.submit(run, job) for job in sorted(jobs, key=lambda x: -(x[4] ** 2) * x[5])]
        extra = [pool.submit(run, job, 0.992, 0.20) for job in sensitivity]
        for f in as_completed(futures + extra):
            if f.exception():
                print("Error:", f.exception(), flush=True)
                continue
            r = f.result()
            print(json.dumps(r, allow_nan=False), file=log, flush=True)
            (runs if f in futures else out["cap_sensitivity"]).append(r)
            print(
                len(runs),
                r["model"],
                r["y"],
                r["nk"],
                r["nw"],
                r["u_ev"],
                r["converged"],
                r["n_iter"],
                r["lambda_a1g"],
                r["lambda_b1g_dwave"],
                r["a1g_sign"],
                flush=True,
            )
    runs.sort(key=lambda r: (r["model"], r["nk"], r["y"], r["u_ev"], r["nw"]))
    out["cap_sensitivity"].sort(key=lambda r: (r["nk"], r["nw"]))
    assert len(runs) == len(jobs) and len(out["cap_sensitivity"]) == len(sensitivity)
    path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    path.with_suffix(".partial").unlink()


if __name__ == "__main__":
    main()
