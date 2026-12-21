# Ambient-Pressure Bilayer Nickelate Oxyfluorides $\mathrm{La}_{1+y}A_{2-y}\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$ ($A = \mathrm{Ba}, \mathrm{Sr}$) — Code & Data Repository

Code, Quantum ESPRESSO 7.2 input generators, relaxed crystal structures, Wick-verified multiorbital Matsubara FLEX solvers, Wannier90 downfolding scripts, and raw JSON provenance datasets accompanying the preprint:

> **Straight inner bridges, interlayer magnetism, and doping-driven $d$-wave pairing in bilayer nickelate oxyfluorides (v3.1)**  
> Florian Andrew George Berthold (Sub-Net e.U., 8224 Hartl, Austria)  
> Zenodo Archive: https://zenodo.org/records/25251194 · Preprint PDF: [paper/manuscript.pdf](paper/manuscript.pdf) · LaTeX source: [paper/manuscript.tex](paper/manuscript.tex)

---

## Summary of Verified v3.1 Results ($0\text{ GPa}$)

- **Crystal Structure & Site Preference (`50 Ry 3×3×1` BFGS vc-relax, `55 Ry 6×6×2` verification SCF, `ortho-atomic`, $U_{\mathrm{Ni}} = 4.0\text{ eV}$, A-AFM):**
  - $I4/mmm$ $\mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$: $a = 3.9142\text{ \AA}$ ($-0.23\%$ compressive strain on $\mathrm{SrTiO}_3(001)$), $c = 22.6520\text{ \AA}$ ($55\text{ Ry}$ SCF: $P = +0.32\text{ kbar}$, $F = 0.046\text{ eV/\AA}$; BFGS-converged at $50\text{ Ry}$), $d_{\mathrm{Ni\text{--}O}_{\mathrm{ap}}} = 1.9191\text{ \AA}$, $d_{\mathrm{Ni\cdots F}} = 2.7273\text{ \AA}$, $d_{\mathrm{Ni\text{--}O}_{\mathrm{eq}}} = 1.9590\text{ \AA}$, $\mathrm{GII} = 0.234\text{ v.u.}$ ($\mathrm{La}(2b) = 2.26\text{ v.u.}$).
  - $I4/mmm$ $\mathrm{LaSr}_2\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$ ($55\text{ Ry}$, walltime-stopped vc-relax): $a = 3.8739\text{ \AA}$ ($-0.15\%$ compressive strain on LSAT(001)), $c = 21.2903\text{ \AA}$ ($P = +0.24\text{ kbar}$, $F = 0.034\text{ eV/\AA}$), $d_{\mathrm{Ni\text{--}O}_{\mathrm{ap}}} = 1.9425\text{ \AA}$, $\mathrm{GII} = 0.249\text{ v.u.}$ ($\mathrm{La}(2b) = 2.30\text{ v.u.}$).
  - Outer-apical $\mathrm{F}^-$ ordering is favored by $+0.811\text{ eV/f.u.}$ ($+0.809\text{ eV/f.u.}$ at $75\text{ Ry}$) over inner-bridge $\mathrm{F}^-$ and $+0.835\text{ eV/f.u.}$ over equatorial $\mathrm{NiO}_2$ swapping (MACE-screened coordinates). Swapping $\mathrm{La}(2b) \leftrightarrow \mathrm{Ba}(4e)$ costs $+2.523\text{ eV/f.u.}$ unrelaxed and $+1.633\text{ eV/f.u.}$ after partial relaxation (trial upper bound, $F = 5.58\text{ eV/\AA}$).
- **Matched-Coordinate Distortions (`50 Ry`, `3×3×1`, `spglib`-verified) & Interlayer Magnetism:**
  - Out-of-phase equatorial rotation $Ccce$ (No.~68, $a^0a^0c^-$) is the unique energy-lowering distortion among tested modes: $-0.748\text{ meV/atom}$ frozen at $5^\circ$, and $-1.091\text{ meV/atom}$ ($-13.1\text{ meV/f.u.}$) BFGS-relaxed ($\theta = 4.94^\circ$, $F = 0.026\text{ eV/\AA}$, $\mathrm{GII} = 0.213\text{ v.u.}$, $180^\circ$ bridge preserved).
  - Approximately rigid $Amam$ ($Cmcm$, No.~63, $177^\circ / 174^\circ$) raises energy across identical coordinates in NM PBE ($+0.411 / +1.763$), FM $\mathrm{PBE}+U$ ($+0.108 / +0.565$), and A-AFM $\mathrm{PBE}+U$ ($+0.234 / +1.089\text{ meV/atom}$; $1.9\text{--}2.2\times$ stiffer in A-AFM than FM). In-phase $Acam$ (No.~64, $+1.121$), centrosymmetric $C2/c$ (No.~15, $+1.156$; $+1.904$ vs.\ frozen $Ccce$), and genuine polar $A2_1am$ ($Cmc2_1$, No.~36, $+2.973$; $+3.721\text{ meV/atom}$ vs.\ frozen $Ccce$) all raise energy.
  - Collinear interlayer splitting $\Delta E_\perp = (E_{\mathrm{FM}} - E_{\mathrm{AFM}})/N_{\mathrm{bridge}}$ reaches $+166.0\text{ meV/bridge}$ in BFGS-relaxed $Ccce$ ($+2.8\%$ over matched $50\text{ Ry}$ $I4/mmm$ $+161.4\text{ meV/bridge}$), $+153.5\text{ meV/bridge}$ in $55\text{ Ry}$ $I4/mmm$ $\mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$, and $+143.8\text{ meV/bridge}$ in $55\text{ Ry}$ $\mathrm{LaSr}_2\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$ (vs.\ $+45.5\text{ meV/bridge}$ in our compressed $\mathrm{La}_3\mathrm{Ni}_2\mathrm{O}_7$ proxy and $+199.4\text{ meV/bridge}$ in an unrelaxed $50\text{ Ry}$ $4\times 4\times 2$ ordered $y = 0.50$ supercell).
- **Restricted 23-Phase $55\text{ Ry}$ `ortho-atomic` Convex Hull:**
  - $I4/mmm$ $\mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$ sits at $E_{\mathrm{hull}} = 78.28\text{ meV/atom}$ ($78.51\text{ meV/atom}$ with MACE-relaxed inner-vacancy $\mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_6$ as a 24th ref.), and $\mathrm{LaSr}_2\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$ sits at $66.00\text{ meV/atom}$, while metastable $Cccm$ $\mathrm{La}_2\mathrm{NiO}_3\mathrm{F}_2$ lies at $+129.50\text{ meV/atom}$ above $2\mathrm{LaOF} + \mathrm{NiO}$. Known ground-state competitors $\mathrm{BaNiF}_4$ ($-4.84$), $R\bar{3}c$ $\mathrm{LaNiO}_3$ ($-41.01$), and $2H\text{-}\mathrm{SrNiO}_3$ ($-89.26\text{ meV/atom}$) sit cleanly on the hull.
- **Isolated-Bilayer Wannier90, $Ccce$ Projections, & Wick-Verified FLEX:**
  - Exact $2\pi$-periodic isolated-bilayer MLWF model (`scripts/run_v31_w90_flex.py`, modular $D_{4h}$ error $\le 1.8 \times 10^{-15}\text{ eV}$, $t_\perp^z = -0.716\text{ eV}$, $\Delta_{e_g} = +0.741\text{ eV}$, $E_{z^2}^{\mathrm{b}}(M) = -0.853\text{ eV}$ vs.\ $E_F^{\mathrm{SCF}}$; genuinely held-out 31-kpt PAW RMSE excluding $\Gamma,X,M$: $26.8\text{ meV}$ in $[-0.5, +1.5]\text{ eV}$, $66.3\text{ meV}$ across 108 held-out eigenvalues). Relaxed $Ccce$ $8\times 8\times 2$ PDOS ($0.015\text{ Ry}$) yields $80.5\%$ $d_{x^2-y^2}$ of $\mathrm{Ni}$ $e_g$ ($69.1\%$ of $\mathrm{Ni}$ $3d$), and 19-kpt orbital-projected bands show no $\gamma$ crossing along $\Gamma_{Ccce}$--$X_{Ccce}$--$S_{Ccce}$--$\Gamma_{Ccce}$.
  - Wick-verified four-orbital FLEX (`src/sc_discover/flex_bilayer.py`, $\le 3.6 \times 10^{-15}$ vs.\ direct spin-orbital 2nd-order expansion; bare $\chi_0$ error $\le 1.8 \times 10^{-5}\text{ eV}^{-1}$ vs.\ analytic Lindhard) yields an $A_{1g} \to B_{1g}$ ($d_{x^2-y^2}$) crossover by $y = 0.5$ at $T = 100\text{ K}$, $n_k = 16$, $n_\omega = 512$: $A_{1g}$ leads at $y = 0$ ($0.540 > 0.281$ at $U = 2.6\text{ eV}$, $s_\pm$ for $U \ge 2.2\text{ eV}$), while $B_{1g}$ leads cleanly at $y = 0.5$ across $U = 1.8$--$2.6\text{ eV}$ on both $n_k = 12, 16$ ($0.805 > 0.697$ at $U = 2.6\text{ eV}$, $n_k = 16$, final unscaled $\alpha_S = 0.972$; $< 1.1\%$ drift in $\lambda_{B_{1g}}$ at $n_k = 16$ from $n_\omega = 256$ to $512$; archived also at $n_k = 20, 24$).

---

## Reproducing Local Analyses, Tests, and Figures

```bash
# Run unit and Wick-expansion verification tests (31 tests)
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src pytest -v -p no:cacheprovider

# Recompute restricted 23-phase 55 Ry ortho-atomic LP convex hull
python3 scripts/audit_hull_lp.py

# Regenerate v3.1 Wick-verified isolated-bilayer Wannier90 FLEX sweeps & controls
PYTHONPATH=src python3 scripts/run_v31_w90_flex.py

# Regenerate v3.1 publication figures (Figures 1–4 in paper/)
PYTHONPATH=src python3 scripts/generate_v2_figures.py
```

---

## Repository Structure

| Path | Description |
|---|---|
| [paper/manuscript.pdf](paper/manuscript.pdf), [paper/manuscript.tex](paper/manuscript.tex) | 8-page A4 v3.1 preprint PDF (*Nature*-style main text + References + Methods + Extended Data Tables) and LaTeX source |
| `src/sc_discover/` | Python package (`flex_bilayer.py`, `rpa_bilayer.py`, `hull.py`, `eliashberg.py`, `anisotropic_me.py`, `colab_runner.py`) |
| `scripts/` | QE 7.2 input generators (`run_v31_*`, `run_v30_*`), `audit_hull_lp.py`, `run_v31_w90_flex.py`, and `generate_v2_figures.py` |
| `results/phase10_v4_out/` | v3.1 matched tilts (`v31_matched_tilts.json`), relaxed $Ccce$ coords & projected bands (`v31_ccce_relaxed_bands.json`), $55\text{ Ry}$ hull (`v31_converged_hull_55ry.json`), Wick-verified FLEX (`v31_w90_flex_verified.json`), 72-mode phonons (`v30_phon_i4mmm_gm.json`), and Wannier90 `lbnof_eg_hr.dat` |
| `results/phase10_referee_out/` | `hull_lp_audit.json`, cutoff/$U$ convergence, doped supercell, and $\mathrm{La}_3\mathrm{Ni}_2\mathrm{O}_7$ controls |
| `tests/` | `31` unit and regression tests (including direct spin-orbital 2nd-order Wick checks, Lindhard $\chi_0$, and isolated W90 $D_{4h}$ symmetry) |
| `docs/archive/` | Earlier exploratory screening notes (Phases 1–9) |
