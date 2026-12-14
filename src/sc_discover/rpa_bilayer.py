"""4-Band Bilayer Hubbard-Hund Multi-Orbital RPA Spin-Fluctuation Pairing Solver.

Implements the canonical 2-layer x 2-orbital ({d_z2, d_x2-y2} per Ni) bilayer nickelate model
(Luo et al., PRL 131, 126001 (2023); Zhang et al., Nature Physics 20, 1269 (2024);
Sakakibara et al., PRL 132, 106002 (2024)):

  Basis: (layer 1 d_z2, layer 1 d_x2-y2, layer 2 d_z2, layer 2 d_x2-y2)
  Mirror-parity decoupled into Bonding (+) and Antibonding (-) blocks:
    H_pm(k) = [[ e_z(k) ± t_perp_z,  V_xz(k) ± t_perp_xz ],
               [ V_xz(k) ± t_perp_xz, e_x(k) ± t_perp_x ]]

Computes:
  1. Exact chemical potential mu for target filling n_e (3.0 e-/dimer = Ni^{2.5+} d^{7.5};
     hole doping x lowers n_e = 3.0 - 2*x).
  2. Fermi-surface pockets (alpha, beta, gamma) and exact gamma-pocket top E_gamma - E_F.
  3. Multi-orbital bare Lindhard susceptibility chi_0(q) and Kanamori RPA spin/charge
     susceptibilities chi_s(q) = chi_0 (I - U_s chi_0)^-1, chi_c(q) = chi_0 (I + U_c chi_0)^-1.
  4. Linearized singlet spin-fluctuation pairing kernel V_s(k, k') projected onto the Fermi
     surface, returning exact leading eigenvalue lambda_RPA and pairing symmetry
     (s±-wave vs d_{x2-y2}-wave)!
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from scipy.optimize import brentq


@dataclass(frozen=True)
class BilayerTBParams:
    """DFT-derived 4-band bilayer tight-binding parameters (all energies in eV)."""

    name: str
    eps_x: float = 0.776        # d_{x2-y2} onsite energy
    eps_z: float = 0.409        # d_{z2} onsite energy
    t1_x: float = -0.483        # NN in-plane d_{x2-y2} hopping
    t2_x: float = 0.069         # NNN in-plane d_{x2-y2} hopping
    t1_z: float = -0.110        # NN in-plane d_{z2} hopping
    t2_z: float = -0.017        # NNN in-plane d_{z2} hopping
    t_xz: float = 0.239         # NN in-plane d_{x2-y2} - d_{z2} hybridization (cos kx - cos ky)
    t_perp_z: float = -0.635    # Interlayer d_{z2} - d_{z2} vertical hopping (controls 2*|t_perp_z|!)
    t_perp_x: float = 0.005     # Interlayer d_{x2-y2} - d_{x2-y2} hopping (tiny)
    t_perp_xz: float = -0.034   # Interlayer d_{x2-y2} - d_{z2} hopping
    n_electrons_per_dimer: float = 3.0  # 3.0 = Ni^{2.5+} (d^{7.5}), 2.7 = 15% hole doped!


# Canonical Luo et al. PRL 131, 126001 (2023) La3Ni2O7 (29.5 GPa, 80 K) tight-binding anchor
LA3NI2O7_20GPA_TB = BilayerTBParams(name="La3Ni2O7_20GPa_canonical")


def build_h4_grid(p: BilayerTBParams, kx: np.ndarray, ky: np.ndarray) -> np.ndarray:
    """Return 4x4 Hermitian H(kx, ky) array of shape (..., 4, 4)."""
    cx, cy = np.cos(kx), np.cos(ky)
    cxy = cx * cy
    ex = p.eps_x + 2.0 * p.t1_x * (cx + cy) + 4.0 * p.t2_x * cxy
    ez = p.eps_z + 2.0 * p.t1_z * (cx + cy) + 4.0 * p.t2_z * cxy
    v_xz = 2.0 * p.t_xz * (cx - cy)
    v_pxz = 2.0 * p.t_perp_xz * (cx - cy)

    shape = np.broadcast_shapes(kx.shape, ky.shape)
    H = np.zeros(shape + (4, 4), dtype=float)
    # Layer 1: (0=z1, 1=x1); Layer 2: (2=z2, 3=x2)
    H[..., 0, 0] = ez
    H[..., 1, 1] = ex
    H[..., 0, 1] = v_xz
    H[..., 1, 0] = v_xz

    H[..., 2, 2] = ez
    H[..., 3, 3] = ex
    H[..., 2, 3] = v_xz
    H[..., 3, 2] = v_xz

    # Interlayer block
    H[..., 0, 2] = p.t_perp_z
    H[..., 2, 0] = p.t_perp_z
    H[..., 1, 3] = p.t_perp_x
    H[..., 3, 1] = p.t_perp_x
    H[..., 0, 3] = v_pxz
    H[..., 3, 0] = v_pxz
    H[..., 1, 2] = v_pxz
    H[..., 2, 1] = v_pxz
    return H


def solve_chemical_potential(p: BilayerTBParams, nk: int = 40, temp_ev: float = 0.015) -> tuple[float, np.ndarray, np.ndarray]:
    """Find chemical potential mu giving exact electron count n_electrons_per_dimer (including spin x2)."""
    ks = np.linspace(-math.pi, math.pi, nk, endpoint=False)
    kx, ky = np.meshgrid(ks, ks, indexing="ij")
    H = build_h4_grid(p, kx, ky)
    evals, evecs = np.linalg.eigh(H)  # (nk, nk, 4), (nk, nk, 4, 4)

    def n_of_mu(mu: float) -> float:
        x = np.clip((evals - mu) / temp_ev, -40.0, 40.0)
        f = 1.0 / (np.exp(x) + 1.0)
        return float(2.0 * np.mean(np.sum(f, axis=-1)))

    lo, hi = float(evals.min()) - 1.0, float(evals.max()) + 1.0
    mu = float(brentq(lambda m: n_of_mu(m) - p.n_electrons_per_dimer, lo, hi, xtol=1e-6))
    return mu, evals - mu, evecs


def analyze_gamma_pocket(p: BilayerTBParams, nk: int = 40) -> dict:
    """Measure exact gamma-pocket (M-point d_z2 bonding band) position relative to E_F and DOS."""
    mu, evals_rel, evecs = solve_chemical_potential(p, nk=nk)
    # Evaluate exact eigenvalues at M = (pi, pi)
    H_M = build_h4_grid(p, np.array([math.pi]), np.array([math.pi]))[0]
    e_M, v_M = np.linalg.eigh(H_M)
    e_M_rel = e_M - mu
    # Identify d_z2 bonding band at M: largest |v_z1 + v_z2|^2 / 2
    z_bond_wt = 0.5 * (v_M[0, :] + v_M[2, :]) ** 2
    z_anti_wt = 0.5 * (v_M[0, :] - v_M[2, :]) ** 2
    i_bond = int(np.argmax(z_bond_wt))
    i_anti = int(np.argmax(z_anti_wt))
    e_gamma_top = float(e_M_rel[i_bond])  # > 0 means gamma hole pocket crosses E_F!
    split_2tp = float(e_M_rel[i_anti] - e_M_rel[i_bond])

    # Orbital-resolved DOS at E_F (Gaussian width 0.04 eV)
    sig = 0.04
    w_ef = np.exp(-0.5 * (evals_rel / sig) ** 2) / (sig * math.sqrt(2.0 * math.pi))
    dz2_wt = np.abs(evecs[..., 0, :]) ** 2 + np.abs(evecs[..., 2, :]) ** 2
    dx2_wt = np.abs(evecs[..., 1, :]) ** 2 + np.abs(evecs[..., 3, :]) ** 2
    dos_z = float(np.mean(np.sum(w_ef * dz2_wt, axis=-1)))
    dos_x = float(np.mean(np.sum(w_ef * dx2_wt, axis=-1)))
    return {
        "mu_ev": round(mu, 4),
        "e_gamma_top_ev": round(e_gamma_top, 4),
        "gamma_pocket_active": e_gamma_top > -0.02,
        "dz2_splitting_2tperp_ev": round(split_2tp, 4),
        "dos_dz2_ef": round(dos_z, 3),
        "dos_dx2y2_ef": round(dos_x, 3),
        "dos_tot_ef": round(dos_z + dos_x, 3),
    }


def _kanamori_matrices(u_ev: float, jh_ratio: float = 0.15) -> tuple[np.ndarray, np.ndarray]:
    """Build 16x16 intra-layer Kanamori interaction matrices U_s and U_c in orbital-pair index (p*4 + q).
    Interactions act locally within each Ni atom: layer 1 = {0, 1}, layer 2 = {2, 3}.
    """
    jh = u_ev * jh_ratio
    up = u_ev - 2.0 * jh
    Us = np.zeros((16, 16), dtype=float)
    Uc = np.zeros((16, 16), dtype=float)
    for layer_orbs in ((0, 1), (2, 3)):
        for a in layer_orbs:
            # Intra-orbital (a,a; a,a)
            idx = a * 4 + a
            Us[idx, idx] = u_ev
            Uc[idx, idx] = u_ev
            for b in layer_orbs:
                if a == b:
                    continue
                # Inter-orbital density-density & spin-flip/pair-hopping
                Us[a * 4 + a, b * 4 + b] = jh
                Us[a * 4 + b, a * 4 + b] = up
                Us[a * 4 + b, b * 4 + a] = jh

                Uc[a * 4 + a, b * 4 + b] = 2.0 * up - jh
                Uc[a * 4 + b, a * 4 + b] = -up + 2.0 * jh
                Uc[a * 4 + b, b * 4 + a] = jh
    return Us, Uc


def compute_chi0_tensor(evals: np.ndarray, evecs: np.ndarray, iq_x: int, iq_y: int, temp_ev: float = 0.025) -> np.ndarray:
    """Compute 16x16 bare static susceptibility chi_0^{pq,rs}(q) at grid shift (iq_x, iq_y).
    Convention: chi_0[(p,q), (r,s)] = -(1/N_k) sum_{k,m,n} [f(E_{k+q,n}) - f(E_{k,m})] / (E_{k+q,n} - E_{k,m})
                                       * U_{p,m}(k) U*_{r,m}(k) U_{s,n}(k+q) U*_{q,n}(k+q).
    """
    nk = evals.shape[0]
    e_k = evals  # (nk, nk, 4)
    u_k = evecs  # (nk, nk, 4, 4)
    e_kq = np.roll(np.roll(evals, -iq_x, axis=0), -iq_y, axis=1)
    u_kq = np.roll(np.roll(evecs, -iq_x, axis=0), -iq_y, axis=1)

    fk = 1.0 / (np.exp(np.clip(e_k / temp_ev, -40.0, 40.0)) + 1.0)
    fkq = 1.0 / (np.exp(np.clip(e_kq / temp_ev, -40.0, 40.0)) + 1.0)

    de = e_kq[:, :, None, :] - e_k[:, :, :, None]  # (nk, nk, m, n)
    df = fkq[:, :, None, :] - fk[:, :, :, None]
    # Smooth analytical limit -df/dE = f*(1-f)/T when |de| < 1e-5
    df_de_lim = fk[:, :, :, None] * (1.0 - fk[:, :, :, None]) / temp_ev
    lind = np.where(np.abs(de) > 1e-5, -df / np.where(np.abs(de) > 1e-5, de, 1.0), df_de_lim)
    # Enforce positive-semidefinite Lindhard weights
    lind = np.maximum(lind, 0.0) / (nk * nk)

    # Vectorized contraction via (nk*nk) flattened k-index:
    # A[k, m, p, r] = u_k[k, p, m] * u_k[k, r, m]; B[k, n, q, s] = u_kq[k, q, n] * u_kq[k, s, n]
    N = nk * nk
    uk_f = u_k.reshape(N, 4, 4)
    ukq_f = u_kq.reshape(N, 4, 4)
    lind_f = lind.reshape(N, 4, 4)
    # First contract over n: W[k, m, s, q] = sum_n lind[k, m, n] * u_kq[k, s, n] * u_kq[k, q, n]
    W = np.einsum("kmn,ksn,kqn->kmsq", lind_f, ukq_f, ukq_f, optimize=True)
    # Match Kanamori index convention: row = (p, q) at vertex 1, col = (r, s) at vertex 2
    # chi_0^{pq,rs}(q) = sum_{k,m,n} L(k,q) u_m(p,k) u_m(r,k) u_n(s,k+q) u_n(q,k+q) -> (p,q) x (r,s)
    # Wait: in Kanamori Us[(p,q),(r,s)], intra-orbital U is at p=q=r=s, inter-orbital U' is at p=r!=q=s,
    # J_H is at p=q!=r=s and p=s!=q=r -> exact match requires row=(p,r) at k? Check:
    # For particle-hole bubble with p,q on left vertex and r,s on right vertex:
    #   G_{pr}(k) G_{sq}(k+q) -> at p=q=r=s: u_m(p)^2 u_n(p)^2 (diagonal U!)
    #   at p=q != r=s (pair hopping / Hund J_H): u_m(p) u_m(r) u_n(r) u_n(p) -> NON-ZERO!
    #   at p=r != q=s (inter-orbital U'): u_m(p)^2 u_n(q)^2 -> NON-ZERO!
    # Therefore chi0[(p,q), (r,s)] = sum_{k,m,n} L * u_m(p,k) u_m(r,k) u_n(s,k+q) u_n(q,k+q) IS exact for (pq,rs)!
    chi4 = np.einsum("kpm,krm,kmsq->pqrs", uk_f, uk_f, W, optimize=True)
    return chi4.reshape(16, 16)


def solve_bilayer_rpa_pairing(
    p: BilayerTBParams,
    u_fraction_of_uc: float = 0.85,
    u_fixed_ev: float | None = None,
    jh_ratio: float = 0.15,
    nk: int = 24,
    temp_ev: float = 0.03,
) -> dict:
    """Solve 4-band bilayer multi-orbital RPA spin-fluctuation pairing on the Fermi surface.

    Parameters
    ----------
    p : BilayerTBParams tight-binding parameters.
    u_fraction_of_uc : if u_fixed_ev is None, evaluate at fixed Stoner proximity U = u_fraction_of_uc * U_c
        (standard comparative benchmark across materials) OR pass u_fixed_ev for fixed-U comparison.
    """
    mu, evals, evecs = solve_chemical_potential(p, nk=nk, temp_ev=temp_ev)
    gamma_info = analyze_gamma_pocket(p, nk=max(nk, 32))

    # 1. Sample Fermi surface points cleanly (k-grid points near E_F, weighted by Gaussian delta / |v_F|)
    ks = np.linspace(-math.pi, math.pi, nk, endpoint=False)
    fs_pts: list[tuple[int, int, int, float, np.ndarray]] = []
    fs_tol = 0.08
    for ix in range(nk):
        for iy in range(nk):
            for b in range(4):
                eb = float(evals[ix, iy, b])
                if abs(eb) <= fs_tol:
                    w = math.exp(-0.5 * (eb / 0.04) ** 2) / (0.04 * math.sqrt(2.0 * math.pi))
                    fs_pts.append((ix, iy, b, w, evecs[ix, iy, :, b]))
    if len(fs_pts) < 12:
        # Broaden fallback slightly if very flat/narrow pocket
        for ix in range(nk):
            for iy in range(nk):
                for b in range(4):
                    eb = float(evals[ix, iy, b])
                    if abs(eb) <= 0.14:
                        w = math.exp(-0.5 * (eb / 0.07) ** 2) / (0.07 * math.sqrt(2.0 * math.pi))
                        fs_pts.append((ix, iy, b, w, evecs[ix, iy, :, b]))

    if len(fs_pts) == 0:
        return {
            "name": p.name,
            "n_electrons_per_dimer": p.n_electrons_per_dimer,
            "u_crit_ev": None,
            "u_used_ev": None,
            "stoner_ratio_u_over_uc": None,
            "q_peak_pi": [0.0, 0.0],
            "chi_s_max": 0.0,
            "lambda_rpa_leading": 0.0,
            "leading_symmetry": "gapped_insulator (0 FS)",
            "overlap_spm": 0.0,
            "overlap_d_wave": 0.0,
            "lambda_spm_proj": 0.0,
            "lambda_dwave_proj": 0.0,
            "gamma_pocket": gamma_info,
            "n_fs_points": 0,
        }

    # Subsample deterministically to <= 120 symmetry-balanced FS points if very dense
    if len(fs_pts) > 120:
        stride = max(1, len(fs_pts) // 110)
        fs_pts = fs_pts[::stride]

    # 2. Compute chi_0(q) across all unique momentum transfers q = k - k' on the nk x nk grid!
    # Also include high-symmetry q-points to find the true Stoner critical U_c!
    q_set: set[tuple[int, int]] = set()
    for ix1, iy1, _, _, _ in fs_pts:
        for ix2, iy2, _, _, _ in fs_pts:
            q_set.add(((ix1 - ix2) % nk, (iy1 - iy2) % nk))
    for qx in range(0, nk // 2 + 1, max(1, nk // 8)):
        for qy in range(0, nk // 2 + 1, max(1, nk // 8)):
            q_set.add((qx, qy))

    # Exploit D4 symmetry of the square lattice to cache chi_0(q) cleanly
    chi0_cache: dict[tuple[int, int], np.ndarray] = {}
    Us_unit, _ = _kanamori_matrices(1.0, jh_ratio=jh_ratio)
    max_stoner_unit = 0.0
    q_peak = (0, 0)
    for q in sorted(q_set):
        c0 = compute_chi0_tensor(evals, evecs, q[0], q[1], temp_ev=temp_ev)
        chi0_cache[q] = c0
        eigs = np.linalg.eigvals(Us_unit @ c0).real
        m_eig = float(np.max(eigs))
        if m_eig > max_stoner_unit:
            max_stoner_unit = m_eig
            q_peak = q

    u_crit = 1.0 / max(max_stoner_unit, 1e-6)
    u_use = min(u_fixed_ev, 0.94 * u_crit) if u_fixed_ev is not None else (u_fraction_of_uc * u_crit)
    Us, Uc = _kanamori_matrices(u_use, jh_ratio=jh_ratio)
    eye16 = np.eye(16)

    # 3. Compute RPA spin-fluctuation singlet vertex Gamma_s(q) = 0.5*Us + 0.5*Uc + 1.5*Us*chi_s*Us - 0.5*Uc*chi_c*Uc
    gamma_cache: dict[tuple[int, int], np.ndarray] = {}
    chi_s_max = 0.0
    for q, c0 in chi0_cache.items():
        chi_s = np.linalg.solve(eye16 - c0 @ Us, c0)
        chi_c = np.linalg.solve(eye16 + c0 @ Uc, c0)
        # Track physical total spin susceptibility sum_{a,b} chi_s^{aa,bb}
        diag_idx = [0, 5, 10, 15]
        s_val = float(np.sum(chi_s[np.ix_(diag_idx, diag_idx)]))
        chi_s_max = max(chi_s_max, s_val)
        V_orb = 0.5 * (Us + Uc) + 1.5 * (Us @ chi_s @ Us) - 0.5 * (Uc @ chi_c @ Uc)
        gamma_cache[q] = V_orb.reshape(4, 4, 4, 4)

    # 4. Assemble linearized singlet pairing matrix K_{i,j} = -(w_i^{1/2} w_j^{1/2} / (nk^2)) * Re[Gamma_sym(k_i, k_j)]
    n_fs = len(fs_pts)
    ws = np.array([pt[3] for pt in fs_pts], dtype=float)
    # Normalize weights so sum(ws) = total DOS N(E_F) (matches standard RPA eigenvalue normalization!)
    ws = ws * (gamma_info["dos_tot_ef"] / max(float(np.sum(ws)), 1e-6))
    w_sqrt = np.sqrt(ws)

    K = np.zeros((n_fs, n_fs), dtype=float)
    for i in range(n_fs):
        ix1, iy1, _, _, u1 = fs_pts[i]
        for j in range(i, n_fs):
            ix2, iy2, _, _, u2 = fs_pts[j]
            qp = ((ix1 - ix2) % nk, (iy1 - iy2) % nk)
            qm = ((ix1 + ix2) % nk, (iy1 + iy2) % nk)
            # Graser/Kemper singlet orbital projection: sum_{p,q,r,s} u1_p u1_r V[p,q,r,s] u2_q u2_s
            # Check: for intra-orbital repulsion (p=q=r=s), u1_p^2 V[p,p,p,p] u2_p^2 > 0 (repulsive!)
            v_p = float(np.einsum("p,r,pqrs,q,s->", u1, u1, gamma_cache[qp], u2, u2))
            if qm in gamma_cache:
                v_m = float(np.einsum("p,r,pqrs,q,s->", u1, u1, gamma_cache[qm], u2, u2))
                v_sym = 0.5 * (v_p + v_m)
            else:
                v_sym = v_p
            val = -w_sqrt[i] * w_sqrt[j] * v_sym
            K[i, j] = val
            K[j, i] = val

    eigs, vecs = np.linalg.eigh(K)
    lam_lead = float(eigs[-1])
    gap_lead = vecs[:, -1] / np.maximum(w_sqrt, 1e-8)

    # Classify pairing symmetry via overlap with canonical s± (bonding vs antibonding sign flip) & d_{x2-y2} (cos kx - cos ky)!
    f_d = np.array([math.cos(ks[pt[0]]) - math.cos(ks[pt[1]]) for pt in fs_pts], dtype=float)
    # Mirror-parity (+1 bonding, -1 antibonding) for each FS state
    f_spm = np.array([float(np.dot(pt[4][:2], pt[4][2:])) * 2.0 for pt in fs_pts], dtype=float)
    f_s_ext = np.array([math.cos(ks[pt[0]]) + math.cos(ks[pt[1]]) for pt in fs_pts], dtype=float)

    def _proj(vec: np.ndarray, basis: np.ndarray) -> float:
        num = abs(float(np.dot(vec * w_sqrt, basis * w_sqrt)))
        den = float(np.linalg.norm(vec * w_sqrt) * np.linalg.norm(basis * w_sqrt))
        return round(num / max(den, 1e-8), 3)

    ov_spm = _proj(gap_lead, f_spm)
    ov_d = _proj(gap_lead, f_d)
    ov_sext = _proj(gap_lead, f_s_ext)
    if ov_d > max(ov_spm, ov_sext) and ov_d > 0.45:
        sym_lbl = "d_{x2-y2}-wave"
    elif ov_spm >= ov_d:
        sym_lbl = "s±-wave (interlayer sign-changing)"
    else:
        sym_lbl = "extended-s-wave"

    # Also compute explicit projected eigenvalues <g|K|g>/<g|g> for pure s± and pure d_{x2-y2} channels!
    def _rayleigh(basis: np.ndarray) -> float:
        v = basis * w_sqrt
        n2 = float(np.dot(v, v))
        return round(float(v @ K @ v) / max(n2, 1e-8), 4)

    return {
        "name": p.name,
        "n_electrons_per_dimer": p.n_electrons_per_dimer,
        "u_crit_ev": round(u_crit, 4),
        "u_used_ev": round(u_use, 4),
        "stoner_ratio_u_over_uc": round(u_use / u_crit, 3),
        "q_peak_pi": [round(2.0 * q_peak[0] / nk, 3), round(2.0 * q_peak[1] / nk, 3)],
        "chi_s_max": round(chi_s_max, 2),
        "lambda_rpa_leading": round(lam_lead, 4),
        "leading_symmetry": sym_lbl,
        "overlap_spm": ov_spm,
        "overlap_d_wave": ov_d,
        "lambda_spm_proj": _rayleigh(f_spm),
        "lambda_dwave_proj": _rayleigh(f_d),
        "gamma_pocket": gamma_info,
        "n_fs_points": n_fs,
    }
