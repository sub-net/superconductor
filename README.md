# Coupled Distortions Induce a Polar Force in a Bilayer Nickelate Oxyfluoride — Code & Data Repository

Code, Quantum ESPRESSO 7.2 input generators, relaxed crystal structures, Wannier90 downfolding scripts, Wick-verified five-channel multiorbital Matsubara FLEX solvers, regression tests, and raw JSON provenance datasets accompanying the v4.0 preprint:

> **Coupled distortions induce a polar force in a bilayer nickelate oxyfluoride (v4.0)**  
> Florian Andrew George Berthold (Sub-Net e.U., 8224 Hartl, Austria)  
> Concept DOI: `10.5281/zenodo.25251193` · Preprint PDF: [paper/manuscript.pdf](paper/manuscript.pdf) · LaTeX source: [paper/manuscript.tex](paper/manuscript.tex)

---

## Summary of Verified v4.0 Results ($0\text{ GPa}$)

- **Crystal Structure, Site Ordering & Restricted 23-Phase $55\text{ Ry}$ Convex Hull (`ortho-atomic`, $U_{\mathrm{Ni}} = 4.0\text{ eV}$, A-AFM):**
  - $I4/mmm$ $\mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$: $a = 3.9142\text{ \AA}$ ($-0.23\%$ misfit on $\mathrm{SrTiO}_3(001)$), $c = 22.6520\text{ \AA}$, $d_{\mathrm{Ni\text{--}O}_{\mathrm{ap}}} = 1.9191\text{ \AA}$, $d_{\mathrm{Ni\cdots F}} = 2.7273\text{ \AA}$, $d_{\mathrm{Ni\text{--}O}_{\mathrm{eq}}} = 1.9590\text{ \AA}$.
  - Outer-apical $\mathrm{F}^-$ ordering is favored by $+0.811\text{ eV/f.u.}$ ($+0.809\text{ eV/f.u.}$ at $75\text{ Ry}$) over inner-bridge $\mathrm{F}^-$ and $+0.835\text{ eV/f.u.}$ over equatorial $\mathrm{NiO}_2$ swapping.
  - $I4/mmm$ $\mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$ sits at $E_{\mathrm{hull}} = 78.28\text{ meV/atom}$ ($78.51\text{ meV/atom}$ with MACE-relaxed inner-vacancy $\mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_6$ as a 24th reference), and $\mathrm{LaSr}_2\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$ sits at $66.00\text{ meV/atom}$ (vs.\ $129.50\text{ meV/atom}$ for metastable $Cccm$ $\mathrm{La}_2\mathrm{NiO}_3\mathrm{F}_2$).
- **Coupled Soft Modes & Trilinear Polar Force in $Ccce$ (`50/400 Ry`, exact 8/8 symmetry-complete sheared 9-kpt & 18-kpt meshes):**
  - The $Ccce$ parent ($\theta = 4.94^\circ$, $-13.1\text{ meV/f.u.}$ vs.\ $I4/mmm$, $\Delta E_\perp = +166.0\text{ meV/bridge}$) retains two genuine instabilities: dimer-coherent breathing $Q_1$ ($K_{\mathrm{harm}} = -20.35\text{ eV/\AA}^2$ at $0.010\text{ \AA}$; $-20.75\text{ eV/\AA}^2$ at 18 k-pts; $-20.36\text{ eV/\AA}^2$ at $55\text{ Ry}$) and non-rigid apical-bridge bending $Q_2$ ($-3.495\text{ eV/\AA}^2$ at 9 k-pts; $-3.476\text{ eV/\AA}^2$ at 18 k-pts), whereas polar $[110]$ displacement $Q_4$ is independently stable ($+0.407\text{ eV/\AA}^2$).
  - Simultaneous activation of $Q_1$ and $Q_2$ induces a strong odd-in-product polar force along $[110]$: $u_4 \cdot \Delta F = -1.393$ vs.\ $+1.349\text{ meV/\AA}$ under $Q_1 \to -Q_1$ ($\gamma_{124}^{\mathrm{eff}} = 2.285\text{ eV/\AA}^3$); across the full rank-10 optical polar-$[110]$ subspace, $\|P_{\mathrm{pol}}\Delta F\| = 6.039$ and $6.004\text{ meV/\AA}$ with vector overlap $\cos\theta = -0.9991$.
  - Multi-stage subgroup relaxations yield a polar $C2$ configuration ($-133.59\text{ meV/cell}$, $f_{\max} = 0.051\text{ eV/\AA}$, sitting $-62.16\text{ meV/cell}$ below centrosymmetric $C2/c$ at $-71.43\text{ meV/cell}$ and $-67.77\text{ meV/cell}$ below its own exact inversion-averaged $C2/c$ projection at $-65.82\text{ meV/cell}$ under strictly matched `nosym=.true.` evaluation; pure-$Q_1$ $C222$ sits at $-6.02\text{ meV/cell}$, $f_{\max} = 0.016\text{ eV/\AA}$). Polar $C2$ exhibits $Q_4$ growing from $-0.0030$ to $-0.00590\text{ \AA}$, $\Delta d_{\mathrm{eq}} = 0.060\text{ \AA}$, Ni $3d$ moment split $1.178$ vs.\ $1.476\ \mu_B$, $+36.2\%$ unoccupied apical $\mathrm{O}\text{-}2p$ contrast, $90.5\%$ retained interlayer AFM splitting ($+150.2\text{ meV/bridge}$ at $163^\circ$, $+158.1\text{ meV/bridge}$ at $167^\circ$), and broadened $\mathrm{DOS}(E_F) = 0.450\text{ states eV}^{-1}\text{ cell}^{-1}$ (candidate polar metal).
- **Wigner–Seitz-Corrected 8-Orbital $Ccce$ Wannier90 & Isolated-Bilayer Five-Channel FLEX:**
  - The 4-orbital isolated $I4/mmm$ Wannier90 model removes the $\gamma$ pocket through both $(\Delta_{e_g}, |t_\perp^z|)$ and remaining oxyfluoride hoppings. The Wigner–Seitz-corrected 8-orbital $Ccce$ Wannier90 model satisfies glide symmetry to $0.0011\text{ meV}$ (squared-cost frozen-window PAW RMSE $8.42\text{ meV}$ in-plane, $9.11\text{ meV}$ off-plane) and a continuous 3D Brillouin-zone bound $w_{z^2}(E = \mu) \le 44.52\%$ ($128\times 128\times 24$ grid).
  - Wick-verified multiorbital FLEX ($T = 100\text{ K}$, $n_k = 24$, $n_\omega = 512$, converged without final Stoner capping) gives leading $A_{1g}$ at $y = 0, 0.2$, an unresolved near-degeneracy near $y \approx 0.3$ ($24^2$ vs.\ $28^2$ sign reversal at $U = 2.2\text{ eV}$), and a robust $B_{1g}$ ($d_{x^2-y^2}$) lead at $y = 0.4, 0.5$ across $U = 1.8$--$2.6\text{ eV}$, while $B_{2g}$, $A_{2g}$, and $E_u$ remain $> 3\times$ smaller.

---

## Reproducing Local Analyses, Regression Checks, and Figures

```bash
# Run all unit, Wick-expansion, and 5-channel FLEX tests (41 tests)
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src pytest -v -p no:cacheprovider

# Verify Extended Data Table 5, Table 4, key Table 2 numbers, and provenance assertions against JSONs
python3 scripts/verify_v40_manuscript.py

# Recompute archived polar-sector and Wigner-Seitz 3D Wannier90 audit JSONs
python3 scripts/archive_v40_polar_sector.py
python3 scripts/archive_v40_ws_bound.py

# Regenerate all 7 Nature-style vector figures (Figs. 1-4 and Extended Data Figs. 1-3)
PYTHONPATH=src python3 scripts/generate_v4_figures.py
```

---

## Repository Structure

| Path | Description |
|---|---|
| [paper/manuscript.pdf](paper/manuscript.pdf), [paper/manuscript.tex](paper/manuscript.tex) | 13-page A4 v4.0 *Nature*-style preprint PDF (Main Text, References, Methods, Extended Data Figs. 1–3, Extended Data Tables 1–5) and LaTeX source |
| `src/sc_discover/` | Python package (`flex_bilayer.py`, `rpa_bilayer.py`, `hull.py`, `eliashberg.py`, `anisotropic_me.py`, `colab_runner.py`) |
| `scripts/` | v4.0 QE 7.2 / Wannier90 / FLEX runners (`run_v40_*`), audit archivers (`archive_v40_*`), `verify_v40_manuscript.py`, `generate_v4_figures.py`, and v3.x provenance scripts |
| `results/phase10_v4_out/` | All v4.0 raw JSONs (`v40_job4a1..4f`, `v40_polar_sector_audit.json`, `v40_ccce_ws_bound.json`, `v40_sdw_and_ccce_w90.json`, `v40_flex_24_crossover.json`, `v40_multichannel_flex.json`, `v40_gamma_phase_and_ccce_bound.json`, `v40_hull_complete_55ry.json`), Wannier90 `ccce_eg_rot_hr.dat` / `ccce_eg_rot_wsvec.dat`, and v3.1 provenance files |
| `results/phase10_referee_out/` | `hull_lp_audit.json`, cutoff/$U$ convergence, doped supercell, and $\mathrm{La}_3\mathrm{Ni}_2\mathrm{O}_7$ controls |
| `tests/` | `41` unit and regression tests (Wick 2nd-order expansion, Lindhard $\chi_0$, five-channel FLEX symmetry projections, and isolated W90 $D_{4h}$ symmetry) |
| `docs/archive/` | Earlier exploratory screening notes (Phases 1–9) |
