# Bilayer Nickelate Oxyfluorides $\mathrm{La}_{1+y}\mathrm{Ba}_{2-y}\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$ — Code & Data Repository

Code, Quantum ESPRESSO input generators, relaxed crystal structures, pure-$D_{4h}$ four-orbital Matsubara FLEX solvers, and raw datasets accompanying the preprint:

> **First-Principles Design of Ambient-Pressure Bilayer Nickelate Oxyfluorides $\mathrm{La}_{1+y}\mathrm{Ba}_{2-y}\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$: Crystal Chemistry, Interlayer Exchange, and Pairing Competition (v2.1)**  
> Florian Andrew George Berthold (Sub-Net e.U., 8224 Hartl, Austria)  
> Zenodo Archive: https://zenodo.org/records/25251194 · Preprint PDF: [paper/manuscript.pdf](paper/manuscript.pdf) · LaTeX source: [paper/manuscript.tex](paper/manuscript.tex)

---

## Summary of Calculated Properties ($\mathrm{La}_{1+y}\mathrm{Ba}_{2-y}\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$, $0\text{ GPa}$)

- **$\mathrm{PBE}+U$ Variable-Cell Relaxation ($I4/mmm$, `55 Ry`, `6×6×2`, `ortho-atomic`, $U_{\mathrm{Ni}} = 4.0\text{ eV}$):** $a = 3.9142\text{ \AA}$ ($-0.24\%$ vs $\mathrm{SrTiO}_3(001)$), $c = 22.6520\text{ \AA}$ ($P = +0.32\text{ kbar}$, $F = 0.0457\text{ eV/\AA}$), $d_{\mathrm{Ni\text{--}O}_{\mathrm{ap}}} = 1.9191\text{ \AA}$, $d_{\mathrm{Ni\text{--}F}} = 2.7273\text{ \AA}$, $d_{\mathrm{Ni\text{--}O}_{\mathrm{eq}}} = 1.9590\text{ \AA}$, standard `4e` Ba $z/c = 0.32939$ ($d_{\mathrm{Ba\text{--}F}} = 2.815\text{ \AA}$ $1\times$, $2.876\text{ \AA}$ $4\times$; $d_{\mathrm{Ba\text{--}O}_{\mathrm{eq}}} = 2.699\text{ \AA}$ $4\times$).
- **Anion & Cation Site Preferences:** Outer-apical $\mathrm{F}^-$ ordering is lower in energy than inner-bridge $\mathrm{Ni\text{--}F\text{--}Ni}$ swapping by $+0.811\text{ eV/f.u.}$ ($+0.809\text{ eV/f.u.}$ at $75\text{ Ry}$; $+0.883\text{ eV/f.u.}$ at $U = 3\text{ eV}$) and equatorial $\mathrm{NiO}_2$ swapping by $+0.835\text{ eV/f.u.}$ Swapping $\mathrm{La}^{3+}(2b) \leftrightarrow \mathrm{Ba}^{2+}(4e)$ ($I4mm$) costs $+2.523\text{ eV/f.u.}$ unrelaxed (`55 Ry 6×6×2`) and $+1.633\text{ eV/f.u.}$ ($+136.0\text{ meV/atom}$) after partial `50 Ry 3×3×1` BFGS relaxation, locking the $\mathrm{La}(2b)/\mathrm{Ba}(4e)$ layering by Madelung electrostatics.
- **Lattice Distortions ($\Gamma$, $M_{\mathrm{tet}}$, and Coupled $A2_1am$):** $\Gamma$ $B_{1g}$ ($+2.40$), $A_{2u}$ ($+7.00$), and $E_u$ ($+0.47\text{ meV/atom}$) are positive on the $\mathrm{PBE}+U$-relaxed cell (`6×6×2`). Symmetry-preserving `3×3×1` $\mathrm{PBE}+U$ BFGS relaxation lowers energy from $I4/mmm$ into orthorhombic $Ccce$ (No. 68, $a^0a^0c^-$, $-9\text{ to }-13\text{ meV/f.u.}$ near $\theta_{\mathrm{rot}} \approx 5^\circ$). Direct $\mathrm{PBE}+U$-cell $M_{\mathrm{tet}}$ bridge-bending checks (`3×3×1`) give $+8.22\text{ meV/atom}$ for pure *Amam* ($174.0^\circ$ bridge) above $I4/mmm$ and $+8.99\text{ meV/atom}$ for coupled $A2_1am$ ($5^\circ$ $Ccce$ rotation + $174.0^\circ$ bridge tilt) above $Ccce$, confirming that the $180^\circ$ inner bridge survives the $Ccce$ distortion.
- **Interlayer Exchange ($I4/mmm$ and $Ccce$, `ortho-atomic`, $U_{\mathrm{Ni}} = 4.0\text{ eV}$):** $\Delta E_\perp = +153.5\text{ meV/bridge}$ in $I4/mmm$ ($+152.2$ on MACE; $2.5\text{--}3.4\times$ fixed-geometry $20\text{ GPa}$ $\mathrm{La}_3\mathrm{Ni}_2\mathrm{O}_7$ across projector conventions), strengthening further to **$+166.2\text{ meV/bridge}$** ($3.65\times$ `20 GPa` $\mathrm{La}_3\mathrm{Ni}_2\mathrm{O}_7$) in the $5^\circ$ $Ccce$ ground state (fresh converged FM SCF, $|m_{\mathrm{Ni}}| = 1.65\,\mu_B$). In-plane coupling favors A-AFM over G-AFM ($\Delta E_\parallel = -72.9\text{ meV/bond}$), and an unrelaxed ordered 24-atom $y = 0.50$ supercell yields $+199.4\text{ meV/bridge}$.
- **15-Reference Pure `ortho-atomic` Base Hull:** $\mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$ sits at $E_{\mathrm{hull}} = 78.4\text{ meV/atom}$ with $\mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_6$ as a 16th reference ($78.0$ on the 15-reference base pool; lower bound w.r.t. omitted oxides/fluorides/oxyfluorides). Inner-vacancy $\mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_6$ sits at $\Delta E_{\mathrm{dec}} = -1.1\text{ meV/atom}$ and requires anion reorganization upon fluorination, favoring kinetic epitaxial growth (MBE/PLD).
- **Bond-Valence Chemistry Diagnostic ($I4/mmm$):** Per-valence averaged bond-valence sums give $\mathrm{La}^{3+}(2b) = 2.26\text{ v.u.}$ ($-25\%$ underbonded), $\mathrm{Ba}^{2+}(4e) = 2.11$, $\mathrm{Ni}^{2.5+}(4e) = 2.62$, $\mathrm{O}_{\mathrm{ap}}(2a) = 1.92$, $\mathrm{O}_{\mathrm{eq}}(8g) = 2.02$, and $\mathrm{F}^-(4e) = 0.85\text{ v.u.}$ ($\mathrm{Ni\cdots F}$ contributes $0.046\text{ v.u.}$), with global instability index $\mathrm{GII} = 0.234\text{ v.u.}$ ($> 0.20$ bulk instability threshold).
- **Ab-Initio Wannier90 Downfolding & Cap-Free Pure-$D_{4h}$ FLEX:** Four-orbital $e_g$ maximally localized Wannier functions (`mlwf_outer_m1.15_p2.85`, exact mirror spreads $2.3653\,\text{\AA}^2$ for $d_{z^2}$ and $2.6238\,\text{\AA}^2$ for $d_{x^2-y^2}$) reproduce the `55 Ry` PAW DFT $e_g$ manifold to **$5.7\text{ meV}$ RMSE** ($E_{z^2}^{\mathrm{b}}(M) = -0.784\text{ eV}$, $t_\perp^z = -0.7155\text{ eV}$, $t_{3x} = -0.0642\text{ eV}$, $80.5\%$ $d_{x^2-y^2}$ DOS at $y=0$, and no antibonding $d_{z^2}$ Fermi crossing up to $y = 0.70$, where $E_{z^2}^{\mathrm{ab}}(\Gamma) = +0.114\text{ eV}$). Pure-$D_{4h}$ FLEX on the full Wannier90 Hamiltonian resolves the $s_\pm \to d_{x^2-y^2}$ crossover cleanly without Stoner-cap artifacts: $s_\pm$ leads at $y = 0$ ($0.504$ vs $0.119$, $\alpha_S = 0.883$), while $B_{1g}$ ($d_{x^2-y^2}$) leads across $y = 0.50$ ($U=2.6\text{ eV}$: $0.594$ vs $0.521$, $\alpha_S = 0.935$) and $y = 0.70$ ($U=1.4\text{ eV}$: $0.341 > 0.312$; $U=1.8\text{ eV}$: $0.510 > 0.399$; $U=2.6\text{ eV}$: $0.743 > 0.528$, uncapped $\alpha_S = 0.971$; $n_k=16$: $0.728 > 0.545$). Single-site FLEX still does not separate the untilted $0\text{ GPa}$ $\mathrm{La}_3\mathrm{Ni}_2\mathrm{O}_7$ control ($\lambda = 0.615 \to 0.621$) from the literature $29.5\text{ GPa}$ model ($0.52 \to 0.61$). $\mathrm{Sr}_3\mathrm{Ni}_2\mathrm{O}_5\mathrm{Cl}_2$ is excluded as an insulating control because photoemission and full DFT establish intrinsic metallicity (Goban *et al.*, *J. Phys. Soc. Jpn.* **95**, 124711, 2026; `arXiv:2611.30088`).

![Pure-D4h 4-Orbital FLEX Pairing Channels and Controls](results/phase10_flex_converged_pairing.png)

---

## Reproducing Local Analyses and Figures

```bash
# Run unit and regression tests (25 tests)
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src pytest -v -p no:cacheprovider

# Recompute 15-phase pure ortho-atomic LP convex hull and calibration controls
python3 scripts/audit_hull_lp.py

# Regenerate v2.1 publication figures (Figures 1–4 in paper/)
python3 scripts/generate_v2_figures.py

# Regenerate pure-D4h Wannier90 FLEX crossover dataset (Fig. 4 & Extended Data Table 4)
PYTHONPATH=src python3 scripts/run_v21_w90_flex.py

# Regenerate pure-D4h FLEX control tables
PYTHONPATH=src python3 scripts/run_v41_flex_referee_repro.py
```

---

## Repository Structure

| Path | Description |
|---|---|
| [paper/manuscript.pdf](paper/manuscript.pdf), [paper/manuscript.tex](paper/manuscript.tex) | 7-page A4 v2.1 preprint PDF (5-page main text + Methods + Extended Data Tables) and LaTeX source |
| [PHASE10_REPORT.md](PHASE10_REPORT.md) | Provenance index linking every manuscript number to its raw JSON file |
| [PAPER_DRAFT.md](PAPER_DRAFT.md) | Markdown summary synchronized with `paper/manuscript.pdf` |
| `src/sc_discover/` | Python package (`flex_bilayer.py`, `rpa_bilayer.py`, `hull.py`, `eliashberg.py`, `anisotropic_me.py`, etc.) |
| `scripts/` | Quantum ESPRESSO 7.2 input generators, `audit_hull_lp.py`, FLEX sweep drivers, and plotting scripts |
| `results/phase10_v4_out/` | `PBE+U` `vc-relax`, `Ccce` relaxation, `PBE+U` bands/PDOS, `G-AFM`/mode checks, and relaxed hull references |
| `results/phase10_referee_out/` | `hull_lp_audit.json`, `55/75 Ry` cutoff & `U=3–5 eV` convergence, doped supercell, and `La3Ni2O7` controls |
| `results/phase10_stage4_flex_out/` | Deterministic pure-$D_{4h}$ FLEX sweeps (`referee_flex_convergence.json`, `phase10_stage4_flex_converged.json`) |
| `tests/` | `25` unit and regression tests covering FLEX, RPA, Eliashberg, and hull routines |
| `docs/archive/` | Earlier exploratory screening notes (Phases 1–9: hydrides, borocarbides, layered nitrides, initial oxyhalide screens) |
