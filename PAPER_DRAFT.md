# First-Principles Design of Bilayer Nickelate Oxyfluorides $\mathrm{La}_{1+y}\mathrm{Ba}_{2-y}\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$: Anion Ordering, Interlayer Exchange, and a Predicted $s_\pm\text{--}d_{x^2-y^2}$ Pairing Crossover

**Florian Berthold**  
*Sub-Net e.U., 8224 Hartl, Austria*  
*Date: December 15, 2026 (v4.0 — Synchronized with [paper/manuscript.pdf](paper/manuscript.pdf))*

---

## Abstract

Superconductivity near $80\text{ K}$ in bilayer $\mathrm{La}_3\mathrm{Ni}_2\mathrm{O}_7$ requires $14\text{--}20\text{ GPa}$ of pressure to straighten its $\mathrm{Ni\text{--}O}_{\mathrm{ap}}\text{--}\mathrm{Ni}$ bridge and metallize the $\mathrm{Ni}$ $3d_{z^2}$ bonding state. We investigate centrosymmetric $I4/mmm$ bilayer oxyfluorides $\mathrm{La}_{1+y}\mathrm{Ba}_{2-y}\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$ at ambient pressure using $\mathrm{DFT}+U$, MACE-MP-0 molecular dynamics, and self-consistent four-orbital Matsubara FLEX. Full variable-cell $\mathrm{PBE}+U$ relaxation ($U_{\mathrm{Ni}} = 4.0\text{ eV}$, `ortho-atomic`) of $\mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$ yields $a = 3.9142\text{ \AA}$, $c = 22.6520\text{ \AA}$, a compressed inner bridge $d_{\mathrm{Ni\text{--}O}_{\mathrm{ap}}} = 1.9191\text{ \AA}$, and elongated outer apical $d_{\mathrm{Ni\text{--}F}} = 2.7273\text{ \AA}$ ($P = +0.32\text{ kbar}$ at $55\text{ Ry}$, $6\times 6\times 2$). Outer-apical $\mathrm{F}^-$ ordering is favored by $+0.81\text{ eV/f.u.}$ ($55$ and $75\text{ Ry}$) over inner-bridge substitution and yields $\Delta E_\perp = E_{\mathrm{FM}} - E_{\mathrm{A\text{-}AFM}} = +153.5\text{ meV/bridge}$ ($+152.2\text{ meV/bridge}$ on the MACE geometry) — $2.5\text{--}3.4\times$ that of $20\text{ GPa}$ $\mathrm{La}_3\mathrm{Ni}_2\mathrm{O}_7$ depending on the Hubbard projector — while favoring metallic A-AFM over G-AFM ($\Delta E_\parallel = -72.9\text{ meV/bond}$) and rising to $+199.4\text{ meV/bridge}$ in an ordered 24-atom $y = 0.50$ supercell. On the $\mathrm{PBE}+U$-relaxed cell ($6\times 6\times 2$), $\Gamma$-point $B_{1g}$ ($+2.40$), $A_{2u}$ ($+7.00$), and $E_u$ ($+0.47\text{ meV/atom}$) distortions are all positive, as are $M_{\mathrm{tet}}$ *Amam* tilting ($+1.32/+4.04$) and $\mathrm{O}_{\mathrm{in}}/\mathrm{La}$ counter-motion ($+2.88\text{ meV/atom}$), whereas refining the $5^\circ$ $a^0a^0c^-$ rotation to $3\times 3\times 1$ uncovers a gentle $-1.21\text{ meV/atom}$ $I4/mmm \to I4/mcm$ equatorial-rotation softening that preserves a strictly $180^\circ$ inner bridge. On an expanded 16-phase pure `ortho-atomic` $\mathrm{La\text{--}Ba\text{--}Ni\text{--}O\text{--}F}$ hull (including $\mathrm{BaNiO}_2$, $\mathrm{BaNiF}_4$, $2H\text{-}\mathrm{BaNiO}_3$, and AFM-II $\mathrm{NiO}$, with a $\pm 20\text{--}50\text{ meV/atom}$ calibration band), $\mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$ is metastable at $E_{\mathrm{hull}} = 78.0\text{ meV/atom}$, while inner-vacancy $\mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_6$ is borderline ($\Delta E_{\mathrm{dec}} = -1.1\text{ meV/atom}$); its exothermic $\mathrm{CuF}_2$ reaction ($\Delta H = -1.85\text{ eV/f.u.}$) requires anion reorganization rather than strict topotaxy, favoring layer-by-layer epitaxial growth. Outer $\mathrm{F}^-$ depresses the $3d_{z^2}$ edge to $-0.89\text{ eV}$ ($\approx 89\%$ $d_{x^2-y^2}$ projected $e_g$ DOS at $E_F$). Single-site FLEX does not separate the non-superconducting untilted $0\text{ GPa}$ $\mathrm{La}_3\mathrm{Ni}_2\mathrm{O}_7$ negative control ($\lambda = 0.62$) from $20\text{ GPa}$ $\mathrm{La}_3\mathrm{Ni}_2\mathrm{O}_7$ ($0.61$), limiting absolute-$T_c$ inference, but predicts a qualitative rigid-band symmetry crossover from $s_\pm$ ($y = 0$, $\lambda = 0.59$) toward $d_{x^2-y^2}$ at $y = 0.7$ ($\lambda_d = 0.74$ uncapped at $U = 1.8\text{ eV}$; Stoner-capped at $\alpha_S = 0.985$ for $U \ge 2.0\text{ eV}$).

---

## 1. Key Audited Results Summary (v4.0)

### 1.1 Full PBE+U Variable-Cell Geometry (`v4_lbnof_pbeu_vcrelax_zmodes.json`)
- **Space Group:** $I4/mmm$ (No. 139), BFGS-converged at $50\text{ Ry}$, $3\times 3\times 1$ (`ortho-atomic`, $U_{\mathrm{Ni}} = 4.0\text{ eV}$, A-AFM), verified at $55\text{ Ry}$, $6\times 6\times 2$ ($P = +0.32\text{ kbar}$, $F_{\mathrm{tot}} = 0.0457\text{ eV/\AA}$).
- **Lattice & Bonds:** $a = 3.9142\text{ \AA}$ ($-0.24\%$ vs $\mathrm{SrTiO}_3(001)$, $-1.18\%$ vs LSAT), $c = 22.6520\text{ \AA}$, $d_{\mathrm{Ni\text{--}O}_{\mathrm{ap}}} = 1.9191\text{ \AA}$, $d_{\mathrm{Ni\text{--}F}} = 2.7273\text{ \AA}$, $d_{\mathrm{Ni\text{--}O}_{\mathrm{eq}}} = 1.9590\text{ \AA}$.
- **Wyckoff $z/c$:** La($2b$) $0.50000$, Ba($4e$) $0.17061$, Ni($4e$) $0.08472$, $\mathrm{O}_{\mathrm{ap}}$($2a$) $0.00000$, $\mathrm{F}_{\mathrm{out}}$($4e$) $0.20512$, $\mathrm{O}_{\mathrm{eq}}$($8g$) $0.08854$.

### 1.2 Anion Ordering, Lattice Stability & 16-Phase Pure `ortho-atomic` Hull
![Anion Ordering, 16-Phase Hull, and PBE+U Lattice Stability](results/phase10_anion_order_tilt_topotactic.png)

| Quantity | Geometry / Mesh / Reference | Value |
|---|---|---|
| Inner $\mathrm{Ni\text{--}F\text{--}Ni}$ swap | MACE, $6\times 6\times 2$ ($55 / 75\text{ Ry}$) | $+0.811 / +0.809\text{ eV/f.u.}$ |
| Equatorial $\mathrm{NiO}_2$ swap | MACE, $6\times 6\times 2$ ($55\text{ Ry}$) | $+0.835\text{ eV/f.u.}$ |
| $\Gamma$ $B_{1g}$ ($\mathrm{O}_{\mathrm{eq}}$ $z$) / $A_{2u}$ ($\mathrm{O}_{\mathrm{in}}/\mathrm{La}$ $z$) | $\mathrm{PBE}+U$-rel., $6\times 6\times 2$, $0.08\text{ \AA}$ | $+2.40 / +7.00\text{ meV/atom}$ |
| $\Gamma$ $E_u$ ($\mathrm{O}_{\mathrm{in}}/\mathrm{La}$ $xy$, $0.12\text{ \AA}$) | $\mathrm{PBE}+U$ $6\times 6\times 2$ (MACE $3\times 3\times 2$) | $+0.47\text{ meV/atom}$ ($-0.12$) |
| $M_{\mathrm{tet}}$ *Amam* tilt ($176.3^\circ / 172.6^\circ$) | MACE, 24-at, $4\times 4\times 2$, $50\text{ Ry}$ | $+1.32 / +4.04\text{ meV/atom}$ |
| $M_{\mathrm{tet}}$ $\mathrm{O}_{\mathrm{in}}/\mathrm{La}$ counter / $a^0a^0c^-$ ($5^\circ$) | MACE, 24-at, $3\times 3\times 1$, $50\text{ Ry}$ | $+2.88 / -1.21\text{ meV/atom}$ |
| $M_{\mathrm{tet}}$ $a^0a^0c^+$ / F-AFD / $\mathrm{O}_{\mathrm{in}}$-AFD / breath. | MACE, 24-at, $2\times 2\times 1$, $50\text{ Ry}$ | $+1.18 / +3.44 / +1.03 / +2.24\text{ meV/atom}$ |
| $\mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_6$ (inner-vac.) | $\Delta E_{\mathrm{dec}}$ vs $\frac{3}{2}\mathrm{BaNiO}_2+\frac{1}{2}2H\text{-}\mathrm{BaNiO}_3+\frac{1}{2}\mathrm{La}_2\mathrm{O}_3$ | $-1.1\text{ meV/atom}$ (borderline) |
| Anion-exchange $\Delta H$ ($\mathrm{CuF}_2$) | $\mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_6+\mathrm{CuF}_2 \to \mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2 + \mathrm{CuO}$ | $-1.85\text{ eV/f.u.}$ ($-178.7\text{ kJ/mol}$) |
| $\mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$ $E_{\mathrm{hull}}$ (16-phase ortho) | $\mathrm{PBE}+U$-rel. vs $\mathrm{BaF}_2+\frac{1}{2}\mathrm{BaNiO}_2+\frac{1}{2}2H\text{-}\mathrm{BaNiO}_3+\frac{1}{2}\mathrm{La}_2\mathrm{O}_3+\mathrm{NiO}$ | $78.0\text{ meV/atom}$ ($78.4$ w/ $\mathrm{O}_6$) |
| Calibration controls ($\mathrm{La}_3\mathrm{Ni}_2\mathrm{O}_7$ / $\mathrm{La}_2\mathrm{BaNiO}_5$) | Known stable oxides in same 16-phase pool | $+19.8 / +48.7\text{ meV/atom}$ |

### 1.3 Interlayer Exchange, Cutoff/U Convergence & Family Trends
![Oxyfluoride Family Exchange and MD Survival](results/phase10_oxyfluoride_family_design_law.png)

- **Exchange Ratio (Projector-Dependent):** $\Delta E_\perp(\mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2) = +153.5\text{ meV/bridge}$ ($\mathrm{PBE}+U$-relaxed; $+152.2$ on MACE, $55/75\text{ Ry}$ converged to $0.01\text{ meV/bridge}$; $+216.9 / +152.2 / +97.8$ at $U = 3 / 4 / 5\text{ eV}$) vs $+45.5\text{ meV/bridge}$ for $20\text{ GPa}$ $\mathrm{La}_3\mathrm{Ni}_2\mathrm{O}_7$ in `ortho-atomic` ($3.34\text{--}3.37\times$), or $+250.3$ vs $+98.4\text{ meV/bridge}$ in `atomic` ($2.54\times$).
- **In-Plane Order (`ortho-atomic` $3\times 3\times 1$):** A-AFM beats G-AFM by $+24.29\text{ meV/atom}$ ($\Delta E_\parallel = -72.87\text{ meV/bond}$, $|\Delta E_\perp/\Delta E_\parallel| = 2.11$).
- **Ordered $y = 0.50$ Supercell:** $\Delta E_\perp = +199.4\text{ meV/bridge}$ ($4.38\times$), non-integer moment $-0.28\ \mu_B$, `dos.x` $N(E_F) = 0.514\text{ states/eV/f.u.}$ ($0.010\text{ Ry}$ broadening, indicating metallicity).
- **Trilayer $\mathrm{La}_2\mathrm{Ba}_2\mathrm{Ni}_3\mathrm{O}_8\mathrm{F}_2$:** Interlayer FM flip ($\Delta E_\perp = -47.6\text{ meV/bridge}$), $E_{\mathrm{hull}} = 86.3\text{ meV/atom}$, MD RMSD $0.258\text{ \AA}$ ($> 0.25\text{ \AA}$ threshold).

### 1.4 Four-Orbital FLEX & Negative Controls (`referee_flex_convergence.json`)
![Four-Orbital FLEX Pairing and Negative Controls](results/phase10_flex_converged_pairing.png)

- **Negative Controls:** Band-insulating $\mathrm{Sr}_3\mathrm{Ni}_2\mathrm{O}_5\mathrm{Cl}_2$ → N/A (no Fermi surface); non-superconducting untilted $0\text{ GPa}$ $\mathrm{La}_3\mathrm{Ni}_2\mathrm{O}_7$ → $\lambda_{s_\pm} = 0.615 \to 0.621$ ($n_k = 12 \to 24$, above $20\text{ GPa}$ $0.52 \to 0.61$), proving single-site FLEX does not discriminate the pressure-induced transition.
- **Qualitative Symmetry Crossover:** Stoichiometric $\mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$ ($y = 0$) stays $s_\pm$-leading ($\lambda = 0.59$ across $n_k = 12\text{--}24$, extended-$s$ at $n_\omega = 64$; $\mathrm{LaSr}_2\mathrm{Ni}_2\mathrm{O}_5\mathrm{Cl}_2$ stays $s_\pm$ at $0.56$), crossing toward $d_{x^2-y^2}$ at $y = 0.70$ (uncapped $U = 1.4/1.8\text{ eV}$: $\lambda_d = 0.49 / 0.74 > \lambda_{s_\pm} = 0.43 / 0.52$; Stoner-capped at $\alpha_S = 0.985$, $U_{\mathrm{eff}} \approx 1.83\text{ eV}$ for $U \ge 2.0\text{ eV}$, where $\lambda_d = 0.68$ vs $s_\pm = 0.51$ at $n_k = 24$).

---

## 2. Full Compiled Manuscript & References

See the full 7-page A4 typeset preprint at [paper/manuscript.pdf](paper/manuscript.pdf) (source: [paper/manuscript.tex](paper/manuscript.tex)) for complete computational methods, tables, limitations, and all 19 verified references.
