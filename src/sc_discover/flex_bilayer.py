"""Bilayer particle-hole FLEX, Ikeda et al. PRB 81 054502, Appendix D.

Pair (a,b) is a particle and a hole. D10 is G_ac(t) G_db(beta-t),
D4a contracts V_pr,qs G_rs and D4b contracts -Vs_pr,sq F_rs. We omit
the static normal Hartree-Fock term already represented in H0.

One deliberate correction to D5a: its Uud chi0 Uud subtraction does
not give the antisymmetrized multiorbital sunset. In spin space the
antisymmetrized Coulomb vertex is (C I x I - S sigma.sigma)/2 (Fierz),
where S,C are D6-D7 Uud -/+ Uuu. Closing the spin loop gives 2 and
sum_i sigma_i^2 = 3I. The two identical forward lines give 1/2!,
so the sunset is (3 S chi0 S + C chi0 C)/4. Subtract this once from
the doubled ladder term. E.g. G_forward=G_backward=I and J=0 gives
3 U^2 per orbital, versus 4 U^2 with literal D5a. In the anomalous
diagram the lines are distinct and sigma_i epsilon sigma_i^T=-epsilon,
giving precisely D5b with the crossed second pair.

For a symmetric triplet spin tensor D, the Pauli completeness relation
gives sum_i sigma_i D sigma_i^T = 2 D^T - D = D (singlet: -3 D).
Thus the crossed triplet interaction is -(S chi_s S + C chi_c C)/2.
At first order the antisymmetrized vertex gives (C-S)/4, including
the identical-pair factor 1/2. Its local contraction vanishes for p_x.
"""

from __future__ import annotations

import numpy as np
from scipy import fft
from scipy.optimize import brentq
from scipy.special import expit
from scipy.sparse.linalg import LinearOperator, eigs

from sc_discover.rpa_bilayer import BilayerTBParams, _kanamori_matrices, build_h4_grid

KB_EV_PER_K = 8.617333262e-5


def _bubble(g, backward):
    """D10 in real space, valid for either four orbitals or local 2x2 blocks."""
    n = g.shape[-1] ** 2
    return np.einsum("...ac,...db->...abcd", g, backward).reshape(g.shape[:-2] + (n, n))


def _fluctuations(chi0, spin, charge, second_order):
    s0 = spin @ chi0
    c0 = charge @ chi0
    s2, c2 = s0 @ spin, c0 @ charge
    if second_order:
        return s2, c2, s2, c2
    eye = np.eye(spin.shape[0])
    return np.linalg.solve(eye - s0, s2), np.linalg.solve(eye + c0, c2), s2, c2


def _vertices(chi0, spin, charge, *, second_order=False):
    """D8 ladders and dynamic normal/singlet interactions."""
    s, c, s2, c2 = _fluctuations(chi0, spin, charge, second_order)
    wick = 0.75 * s2 + 0.25 * c2
    s, c = 1.5 * s, 0.5 * c
    if second_order:
        return wick, s - c
    return s + c - wick, s - c


def _triplet_vertex(chi0, spin, charge, *, second_order=False):
    s, c, _, _ = _fluctuations(chi0, spin, charge, second_order)
    return -0.5 * (s + c)


def _normal(v, g):
    return np.einsum("...prqs,...rs->...pq", v.reshape(g.shape + g.shape[-2:]), g)


def _gap(v, f):
    return -np.einsum("...prsq,...rs->...pq", v.reshape(f.shape + f.shape[-2:]), f)


def _layers(a):
    """Involution up to 2: (same, cross) <-> (even, odd) layer channels."""
    return np.stack((a[:, :, 0] + a[:, :, 1], a[:, :, 0] - a[:, :, 1]), axis=2)


class _Wedge:
    """Exact mirror reduction. Axes are wedge point, frequency, layer, orbital, orbital."""

    triplet = False

    def __init__(self, nk):
        self.nk = nk
        n = nk // 2 + 1
        self.i, self.j = np.tril_indices(n)
        x, y = np.indices((n, n))
        a, b = np.maximum(x, y), np.minimum(x, y)
        self.index = a * (a + 1) // 2 + b
        weights = np.full(n, 2)
        weights[[0, -1]] = 1
        self.weight = weights[self.i] * weights[self.j] * np.where(self.i == self.j, 1, 2) / nk**2
        self.swap = x < y
        self.sign = {}
        for d in (2, 4):
            rep = np.array([1, -1] if d == 2 else [1, -1, -1, 1])
            self.sign[d] = np.outer(rep, rep)

    def space(self, a, irrep=1):
        """Unnormalised Fourier sum for mirror-even arrays in either direction."""
        square = a[self.index]
        square[self.swap] *= irrep * self.sign[a.shape[-1]]
        return fft.dctn(square, type=1, axes=(0, 1), overwrite_x=True)[self.i, self.j]

    def project(self, a, irrep):
        mask = self.i == self.j
        a[mask] *= (1 + irrep * self.sign[2]) / 2
        return a

    def full(self, a, irrep=1):
        x = np.arange(self.nk)
        x = np.minimum(x, self.nk - x)
        out = a[self.index[x[:, None], x]]
        out[x[:, None] < x] *= irrep * self.sign[a.shape[-1]]
        return out


class _PairFFT:
    """Full periodic spatial FFT with independent data on the first quadrant.

    Both k and R have origin [0,0], +x on axis 0, +y on axis 1. Odd
    reflections force zeros at 0 and pi. Keep both sides of the diagonal
    since exchange of x and y maps Eu's p_x to its degenerate partner p_y.
    """

    def __init__(self, grid, channel):
        self.nk = grid.nk
        self.n = self.nk // 2 + 1
        self.triplet = channel == "Eu_triplet"
        self.exchange = {"A1g": 1, "B1g": -1, "B2g": 1, "A2g": -1, "Eu_triplet": None}[channel]
        self.orbital = grid.sign[2]
        x = np.arange(self.nk)
        self.fold = np.minimum(x, self.nk - x)
        odd = np.sign(self.nk // 2 - x)
        odd[0] = 0
        self.mirror = np.ones((self.nk, self.nk))
        self.phase = 1
        if channel in ("B2g", "A2g"):
            self.mirror = np.outer(odd, odd)
            self.phase = -1
        elif self.triplet:
            self.mirror = np.broadcast_to(odd[:, None], self.mirror.shape)
            self.phase = 1j

    def quadrant(self, grid, a):
        """Expand the A1g background G or V, including orbital exchange signs."""
        square = a[grid.index]
        square[grid.swap] *= grid.sign[a.shape[-1]]
        return square.reshape((-1,) + a.shape[1:])

    def project(self, a, irrep):
        square = a.reshape((self.n, self.n) + a.shape[1:])
        square[self.mirror[: self.n, : self.n] == 0] = 0
        if irrep is not None:
            square[:] = (square + irrep * self.orbital * square.swapaxes(0, 1)) / 2
        return a

    def full(self, a, irrep):
        square = a.reshape((self.n, self.n) + a.shape[1:])
        return square[self.fold[:, None], self.fold] * self.mirror.reshape(
            (self.nk, self.nk) + (1,) * (a.ndim - 1)
        )

    def space(self, a, irrep):
        # Strip (-i) per odd axis to keep real sine coefficients before
        # the tau transform. With this convention the same unnormalised
        # transform in both directions squares to nk**2, also for p_x.
        out = fft.fft2(self.full(a, irrep), axes=(0, 1), overwrite_x=True)
        return self.phase * out[: self.n, : self.n].reshape(a.shape)


class _Time:
    """Positive frequencies, real tau functions. Zero-pad only the smooth G-G0.

    Analytic G0 already includes its entire frequency tail. The old midpoint
    *quadrature* missed narrow endpoint peaks even at G=G0. Oversample and
    add the leading midpoint Euler-Maclaurin endpoint correction, including
    the derivative of the Fourier phase. Treat V at order U^2 directly in
    tau so its 1/iν tail is never cut off at the bosonic grid boundary.
    """

    def __init__(self, nw, t):
        self.t = t
        self.n = max(1024, 2 * nw)
        self.dt = 1 / (t * self.n)
        self.tau = (np.arange(self.n) + 0.5) * self.dt
        self.w = np.pi * t * np.arange(1, nw, 2)
        self.v = 2 * np.pi * t * np.arange(nw // 2)
        self.phase = np.exp(-1j * np.pi * t * self.tau)[None, :, None, None, None]

    def inverse(self, a, fermion=True):
        w = self.w if fermion else self.v
        coeff = a * np.exp(-0.5j * self.dt * w)[None, :, None, None, None]
        if fermion:
            return (2 * self.t) * (fft.fft(coeff, n=self.n, axis=1) * self.phase).real
        return (self.t * self.n) * fft.irfft(coeff.conj(), n=self.n, axis=1)

    def forward(self, a, fermion=True):
        w = self.w if fermion else self.v
        if fermion:
            out = fft.ifft(a * self.phase.conj(), axis=1, overwrite_x=True)[:, : len(w)] * self.n
        else:
            out = fft.rfft(a, axis=1)[:, : len(w)].conj()
        out *= np.exp(0.5j * self.dt * w)[None, :, None, None, None]

        # Quadratic interpolation at 0+ and beta-. Derivatives in grid units.
        def edge(x):
            return (15 * x[:, 0] - 10 * x[:, 1] + 3 * x[:, 2]) / 8, -2 * x[:, 0] + 3 * x[:, 1] - x[:, 2]

        lo, dl = edge(a)
        hi, dh = edge(a[:, ::-1])
        sign = -1 if fermion else 1
        out += (
            (-sign * dh - dl)[:, None]
            + (1j * self.dt * w)[None, :, None, None, None] * (sign * hi - lo)[:, None]
        ) / 24
        return self.dt * out


def _inv2(a):
    det = a[..., 0, 0] * a[..., 1, 1] - a[..., 0, 1] * a[..., 1, 0]
    b = a[..., ::-1, ::-1].swapaxes(-1, -2).copy()
    b[..., 0, 1] *= -1
    b[..., 1, 0] *= -1
    return b / det[..., None, None]


def _bare_tau(e, u, time):
    energy = e[:, None]
    tau = time.tau[None, :, None, None]
    diag = -np.exp(-np.maximum(energy, 0) * tau + np.minimum(energy, 0) * (1 / time.t - tau))
    diag *= expit(np.abs(energy) / time.t)
    return (u[:, None] * diag[..., None, :]) @ u.swapaxes(-1, -2)[:, None]


def _chi(g, grid, time):
    # Local vertices only couple on-site pairs. Two identical layers reduce
    # the 8 active pairs to two independent 4x4 even/odd ladder problems.
    bare = _bubble(g, g[:, ::-1])
    chi = _layers(grid.space(time.forward(bare, False)))
    return bare, chi


def _interactions(bare, chi, spin, charge, grid, time):
    # Transform only the beyond-second-order part back from positive ν.
    vn, vs = _vertices(chi, spin, charge)
    n2, s2 = _vertices(chi, spin, charge, second_order=True)

    def back(x):
        return time.inverse(grid.space(_layers(x)) / (2 * grid.nk**2), False)

    n, s = _vertices(bare, spin, charge, second_order=True)
    n += back(vn - n2)
    s += back(vs - s2)
    return n, s


def _dyson(h, e, sigma, mu, filling, grid, time):
    base = 1j * time.w[None, :, None, None, None] * np.eye(2) - h[:, None]

    def residual(m):
        z = base + m * np.eye(2) - sigma
        tr = (z[..., 0, 0] + z[..., 1, 1]) / (z[..., 0, 0] * z[..., 1, 1] - z[..., 0, 1] * z[..., 1, 0])
        tr0 = (1 / (1j * time.w[None, :, None, None] - (e[:, None] - m))).sum(-1)
        ne = 2 * expit((m - e) / time.t).sum((1, 2)) + 4 * time.t * (tr - tr0).real.sum((1, 2))
        return grid.weight @ ne - filling

    m = float(brentq(residual, mu - 4, mu + 4, xtol=1e-11))
    b = base + m * np.eye(2)
    return m, _inv2(b - sigma), _inv2(b)


def _pair(g, v, static, grid, time, irrep):
    # Singlets retain the imaginary antisymmetric, odd-frequency component.
    # Eu is explicitly restricted to even frequency. Odd k then requires
    # symmetric Delta in the combined layer/orbital space. Both layer
    # parity blocks participate, with no inter-parity pairing (mirror z even).
    shape = g.shape[:-2] + (3 if grid.triplet else 4,)

    def unpack(x):
        x = x.reshape(shape)
        d = np.empty_like(g)
        d[..., 0, 0], d[..., 1, 1] = x[..., 0], x[..., 1]
        d[..., 0, 1] = x[..., 2] if grid.triplet else x[..., 2] + 1j * x[..., 3]
        d[..., 1, 0] = d[..., 0, 1].conj()
        return grid.project(d, irrep)

    gd = g.conj().swapaxes(-1, -2)

    def apply(x):
        f = g @ unpack(x) @ gd
        fr = grid.space(_layers(f), irrep) / (2 * grid.nk**2)
        dt = _gap(v, time.inverse(fr))
        d = _layers(grid.space(time.forward(dt), irrep))
        if static is not None:
            local = 2 * time.t * fr[0, :, 0].real.sum(0)
            d += _gap(static, local)
        grid.project(d, irrep)
        parts = [d[..., 0, 0].real, d[..., 1, 1].real]
        if grid.triplet:
            parts.append(0.5 * (d[..., 0, 1].real + d[..., 1, 0].real))
        else:
            parts.extend([d[..., 0, 1].real, d[..., 0, 1].imag])
        return np.stack(parts, -1).ravel()

    size = int(np.prod(shape))
    op = LinearOperator((size, size), matvec=apply, dtype=float)
    seed = np.random.default_rng(42).standard_normal(size)
    # The kernel need not be Hermitian. A complex pair cannot cross +1
    # on the real axis. Keep such modes visible if they outrank a real root.
    for count in (1, 5, 12):
        ev, vec = eigs(op, k=count, which="LR", v0=seed, tol=1e-7, maxiter=300)
        real = np.flatnonzero(abs(ev.imag) < 1e-9)
        if real.size:
            break
    else:
        raise ValueError(f"No real pairing root among {ev}")
    idx = real[ev[real].real.argmax()]
    lam = float(ev[idx].real)
    higher = [[float(v.real), float(v.imag)] for v in ev if v.real > lam and abs(v.imag) >= 1e-9]
    x = vec[:, idx].real
    residual = float(np.linalg.norm(apply(x) - lam * x))
    d = unpack(x)[:, 0].real
    d /= d.ravel()[np.argmax(abs(d))]
    return lam, grid.full(d, irrep), residual, higher


def _pair_fft(g, v, static, grid, time, channel):
    domain = _PairFFT(grid, channel)
    return _pair(domain.quadrant(grid, g), domain.quadrant(grid, v), static, domain, time, domain.exchange)


def _triplet_interaction(bare, chi, spin, charge, grid, time):
    # As in _interactions, include the complete second-order tail in tau.
    correction = _triplet_vertex(chi, spin, charge) - _triplet_vertex(chi, spin, charge, second_order=True)
    vt = _triplet_vertex(bare, spin, charge, second_order=True)
    vt += time.inverse(grid.space(_layers(correction)) / (2 * grid.nk**2), False)
    return vt


def _sheets(h, da, db):
    """Linear edge crossings of H0+Re Sigma(iπT)-mu, within fixed layer parity."""
    nk = len(h)
    sheets = {}
    for layer, parity in enumerate(("even", "odd")):
        energy, u = np.linalg.eigh(h[:, :, layer])
        for band in range(2):
            e = energy[:, :, band]
            vec = u[..., band]
            gaps = [np.einsum("...i,...ij,...j->...", vec, d[:, :, layer], vec) for d in (da, db)]
            points = []
            for axis in (0, 1):
                for i, j in np.argwhere((e < 0) != (np.roll(e, -1, axis) < 0)):
                    k = np.array([i, j])
                    end = k.copy()
                    end[axis] = (end[axis] + 1) % nk
                    frac = e[i, j] / (e[i, j] - e[tuple(end)])
                    xy = k.astype(float)
                    xy[axis] += frac
                    points.append(
                        [*(2 * xy / nk), *[(1 - frac) * d[i, j] + frac * d[tuple(end)] for d in gaps]]
                    )
            if points:
                pts = np.asarray(points)
                sheets[f"{parity}_{band}"] = dict(
                    crossings_kx_pi_ky_pi_A1g_B1g=pts.tolist(),
                    A1g_range=[float(min(pts[:, 2])), float(max(pts[:, 2]))],
                    B1g_range=[float(min(pts[:, 3])), float(max(pts[:, 3]))],
                )
    signs = set()
    for sheet in sheets.values():
        lo, hi = sheet["A1g_range"]
        signs.add("+" if lo > 1e-8 else "-" if hi < -1e-8 else "mixed")
    if len(sheets) < 2:
        label = "unresolved"
    elif "mixed" in signs:
        label = "nodal or unresolved"
    else:
        label = "s±" if len(signs) == 2 else "s++"
    return sheets, label


def _dense_points(h, da, db, n):
    """Periodic Fourier interpolation before diagonalisation and edge crossing."""
    from scipy.signal import resample

    def dense(x):
        return resample(resample(x, n, axis=0), n, axis=1)

    sheets, _ = _sheets(dense(h), dense(da), dense(db))
    return [
        dict(
            kx=(x - 2 * (x >= 1)) * np.pi,
            ky=(y - 2 * (y >= 1)) * np.pi,
            sheet=sheet,
            Delta_A1g=a,
            Delta_B1g=b,
        )
        for sheet, data in sheets.items()
        for x, y, a, b in data["crossings_kx_pi_ky_pi_A1g_B1g"]
    ]


def solve_bilayer_flex(
    p: BilayerTBParams,
    u_ev: float = 2.4,
    jh_ratio: float = 0.15,
    temp_k: float = 80.0,
    nk: int = 16,
    nw: int = 256,
    max_iter: int = 60,
    mix: float = 0.45,
    tol: float = 1e-4,
    stoner_cap: float = 0.985,
    h0_override: np.ndarray | None = None,
    extra_channels: bool = False,
    fs_nk: int | None = None,
) -> dict:
    """FLEX for real, D4h-equivariant bilayers. nw counts both frequency signs.

    lambda_a1g_spm denotes the A1g eigenvalue in the existing result schema.
    Only a1g_sign and the sheet projections diagnose its sign structure.
    extra_channels adds B2g, A2g and even-frequency Eu (p_x) to the
    two singlets. fs_nk requests dense crossings in radians on [-pi,pi).
    """
    if nk % 2 or nw % 2 or nk < 4 or nw < 4 or temp_k <= 0 or max_iter < 1 or not 0 < mix <= 1:
        raise ValueError("Require positive T, even nk,nw >= 4 and valid iteration parameters")
    if fs_nk is not None and fs_nk < nk:
        raise ValueError("FS interpolation grid must be at least as fine as the FLEX grid")
    grid = _Wedge(nk)
    time = _Time(nw, temp_k * KB_EV_PER_K)
    ks = np.arange(nk) * 2 * np.pi / nk
    kx, ky = np.meshgrid(ks, ks, indexing="ij")
    hk = build_h4_grid(p, kx, ky) if h0_override is None else np.asarray(h0_override)
    if hk.shape != (nk, nk, 4, 4) or np.iscomplexobj(hk) or not np.isfinite(hk).all():
        raise ValueError("Expected finite real bilayer Hamiltonian")
    blocks = hk[grid.i, grid.j, :2].reshape(-1, 2, 2, 2).transpose(0, 2, 1, 3)
    h = _layers(blocks[:, None])[:, 0]
    b, c = np.moveaxis(grid.full(blocks), 2, 0)
    if (
        max(
            np.max(abs(hk - np.block([[b, c], [c, b]]))),
            np.max(abs(hk - hk.swapaxes(-1, -2))),
            np.max(abs(h - grid.project(h.copy(), 1))),
        )
        > 1e-12
    ):
        raise ValueError("Hamiltonian violates D4h or Hermiticity")
    e, u = np.linalg.eigh(h)
    ne = p.n_electrons_per_dimer
    mu = float(
        brentq(
            lambda m: 2 * grid.weight @ expit((m - e) / time.t).sum((1, 2)) - ne,
            e.min() - 2,
            e.max() + 2,
            xtol=1e-12,
        )
    )
    hist = []
    result = dict(
        name=p.name,
        nk=nk,
        nw=nw,
        n_tau=time.n,
        temp_k=temp_k,
        u_ev=u_ev,
        jh_ratio=jh_ratio,
        filling=ne,
        mu_bare_ev=mu,
        min_gap_ev=float(np.min(abs(e - mu))),
        stoner_cap=stoner_cap,
        stoner_trajectory=hist,
        alpha_stoner_iter1_raw=None,
        alpha_stoner_max_raw=None,
        n_capped_iters=0,
        alpha_stoner_final_raw=None,
        alpha_stoner_max=None,
        final_unscaled_residual=None,
        converged=False,
        n_iter=0,
        fermi_surface_gaps={},
        is_insulator=False,
        tol_ev=tol,
        mix=mix,
    )
    if result["min_gap_ev"] > 0.12 and ne % 2 == 0:
        if extra_channels:
            channels = ("A1g", "B1g", "B2g", "A2g", "Eu_triplet")
            result.update(eigenvalues=dict.fromkeys(channels, 0.0), gap_residuals=dict.fromkeys(channels))
        if fs_nk is not None:
            result.update(fs_nk=fs_nk, fs_points=[])
        return dict(
            result,
            is_insulator=True,
            leading_symmetry="gapped_insulator",
            lambda_flex=0.0,
            lambda_a1g_spm=0.0,
            lambda_b1g_dwave=0.0,
            overlap_spm=0.0,
            overlap_d_wave=0.0,
        )
    pairs = np.ix_([0, 1, 4, 5], [0, 1, 4, 5])
    spin, charge = (x[pairs] for x in _kanamori_matrices(u_ev, jh_ratio))
    sigma = np.zeros((len(e), nw // 2, 2, 2, 2), complex)
    for it in range(1, max_iter + 1):
        mu, g, g0 = _dyson(h, e, sigma, mu, ne, grid, time)
        gt = _bare_tau(e - mu, u, time) + time.inverse(g - g0)
        gr = grid.space(_layers(gt)) / (2 * nk**2)
        bare, chi = _chi(gr, grid, time)
        alpha = np.linalg.eigvals(chi[:, 0].real @ spin).real.max(-1)
        peak = int(alpha.max(1).argmax())
        raw = float(alpha.max())
        scale = stoner_cap / raw if raw > stoner_cap else 1.0
        vn, vs = _interactions(bare, chi, spin * scale, charge * scale, grid, time)
        new = _layers(grid.space(time.forward(_normal(vn, gr))))
        diff = float(np.max(abs(new - sigma)))
        hist.append(dict(raw=raw, scale=scale, residual_ev=diff, mu_ev=mu))
        if (diff < tol and scale == 1) or it == max_iter:
            break
        sigma += mix * (new - sigma)

    # Report the fixed-point defect at the same iterate as G and the pair kernel.
    # A saturated iterate is never declared converged.
    unscaled = diff
    if scale < 1:
        un, _ = _interactions(bare, chi, spin, charge, grid, time)
        unscaled = float(np.max(abs(_layers(grid.space(time.forward(_normal(un, gr)))) - sigma)))
    static = (spin + charge) * scale / 2
    la, da, ra, ca = _pair(g, vs, static, grid, time, 1)
    lb, db, rb, cb = _pair(g, vs, static, grid, time, -1)
    effective = grid.full(h + sigma[:, 0].real - mu * np.eye(2))
    sheets, label = _sheets(effective, da, db)
    if fs_nk is not None:
        result.update(fs_nk=fs_nk, fs_points=_dense_points(effective, da, db, fs_nk))
    modes = dict(A1g=ca, B1g=cb)
    values = dict(A1g=la, B1g=lb)
    if extra_channels:
        residuals = dict(A1g=ra, B1g=rb)
        for channel in ("B2g", "A2g", "Eu_triplet"):
            v = vs
            if channel == "Eu_triplet":
                v = _triplet_interaction(bare, chi, spin * scale, charge * scale, grid, time)
            # All three are odd under sigma_x, so the local sum is zero.
            values[channel], _, residuals[channel], modes[channel] = _pair_fft(
                g, v, None, grid, time, channel
            )
        result.update(eigenvalues=values, gap_residuals=residuals)
    leader = max(values, key=values.get)
    wt = -_layers(g[:, :1])[:, 0, 0].imag.diagonal(axis1=-2, axis2=-1) * grid.weight[:, None]
    slope = -_layers(sigma[:, :1])[:, 0, 0].imag.diagonal(axis1=-2, axis2=-1) / time.w[0]
    z = 1 / (1 + (wt * slope).sum(0) / wt.sum(0))

    def overlap(a, b):
        return float(abs((a * b).sum()) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-15))

    d = db[:, :, :, 1, 1].mean(2)
    ovd = overlap(d, np.cos(kx) - np.cos(ky))
    even, odd = da[:, :, 0, 0, 0], da[:, :, 1, 0, 0]
    ovs = overlap(even, odd) if (even * odd).sum() < 0 else 0.0
    return dict(
        result,
        mu_ev=mu,
        n_iter=it,
        converged=bool(scale == 1 and diff < tol),
        alpha_stoner_iter1_raw=hist[0]["raw"],
        alpha_stoner_max_raw=max(x["raw"] for x in hist),
        n_capped_iters=sum(x["scale"] < 1 for x in hist),
        alpha_stoner_final_raw=raw,
        alpha_stoner_max=scale * raw,
        final_unscaled_residual=unscaled,
        q_peak_pi=[2 * int(grid.i[peak]) / nk, 2 * int(grid.j[peak]) / nk],
        z_dz2=float(z[0]),
        z_dx2=float(z[1]),
        lambda_flex=values[leader],
        lambda_a1g_spm=la,
        lambda_b1g_dwave=lb,
        gap_residual_a1g=ra,
        gap_residual_b1g=rb,
        higher_complex_modes=modes,
        c4_parity={"A1g": 1, "B1g": -1, "B2g": -1, "A2g": 1}.get(leader),
        leading_symmetry={"A1g": f"A1g ({label})", "B1g": "d_{x2-y2}-wave"}.get(leader, leader),
        overlap_spm_a1g=ovs,
        overlap_d_wave_b1g=ovd,
        overlap_spm=ovs if leader == "A1g" else 0.0,
        overlap_d_wave=ovd if leader == "B1g" else 0.0,
        fermi_surface_gaps=sheets,
        a1g_sign=label,
    )
