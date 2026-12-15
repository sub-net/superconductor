# First-Principles Design of Bilayer Nickelate Oxyfluorides $\mathrm{La}_{1+y}\mathrm{Ba}_{2-y}\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$: Anion Ordering, Interlayer Exchange, and Competing $s_\pm / d_{x^2-y^2}$ Pairing Channels

**Florian Andrew George Berthold**  
*Sub-Net e.U., 8224 Hartl, Austria*  
*Date: December 15, 2026 (v4.2 — Synchronized with [paper/manuscript.pdf](paper/manuscript.pdf))*

---

## Abstract

Superconductivity near $80\text{ K}$ in bilayer $\mathrm{La}_3\mathrm{Ni}_2\mathrm{O}_7$ requires $14\text{--}20\text{ GPa}$ to straighten its $\mathrm{Ni\text{--}O}_{\mathrm{ap}}\text{--}\mathrm{Ni}$ bridge and metallize the $\mathrm{Ni}$ $3d_{z^2}$ bonding band. We investigate centrosymmetric bilayer oxyfluorides $\mathrm{La}_{1+y}\mathrm{Ba}_{2-y}\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$ ($I4/mmm$ aristotype and rotated $Ccce$ subgroup) at $0\text{ GPa}$ using $\mathrm{PBE}+U$ ($U_{\mathrm{Ni}} = 4.0\text{ eV}$, `ortho-atomic`), MACE-MP-0 MD, and pure-$D_{4h}$ four-orbital Matsubara FLEX. Variable-cell $\mathrm{PBE}+U$ relaxation of $I4/mmm$ $\mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$ yields $a = 3.914\text{ \AA}$, $c = 22.652\text{ \AA}$, $d_{\mathrm{Ni\text{--}O}_{\mathrm{ap}}} = 1.919\text{ \AA}$, and $d_{\mathrm{Ni\text{--}F}} = 2.727\text{ \AA}$. Outer-apical $\mathrm{F}^-$ ordering is favored by $+0.81\text{ eV/f.u.}$ ($55\text{--}75\text{ Ry}$) and yields $I4/mmm$ interlayer AFM splitting $\Delta E_\perp = +153.5\text{ meV/bridge}$ ($2.5\text{--}3.4$ times fixed-geometry $20\text{ GPa}$ $\mathrm{La}_3\mathrm{Ni}_2\mathrm{O}_7$ across projectors), favoring A-AFM over G-AFM and rising to $+199.4\text{ meV/bridge}$ at $y = 0.50$. Tested $\Gamma$ modes and MACE-cell $Amam$ tilts are positive, whereas 24-atom $\mathrm{PBE}+U$ relaxation reveals an $I4/mmm$ instability into orthorhombic $Ccce$ (No.~68, $a^0a^0c^-$, $-9\text{ to }-13\text{ meV/f.u.}$ near $\theta_{\mathrm{rot}} \approx 5^\circ$), where $Ccce$ symmetry enforces a $180^\circ$ bridge and coupled $A2_1am$ tilts remain untested. On a 15-phase pure `ortho-atomic` hull (calibration controls $+20\text{ to }+49\text{ meV/atom}$), $\mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$ is metastable at $E_{\mathrm{hull}} = 78.4\text{ meV/atom}$ (lower bound with respect to omitted phases), favoring epitaxial growth. Outer $\mathrm{F}^-$ depresses $E_{z^2}^{\mathrm{b}}(M)$ to $-0.78\text{ eV}$ ($77\%$ $d_{x^2-y^2}$ projected $e_g$ DOS at $E_F$). Single-site FLEX does not separate untilted $0\text{ GPa}$ $\mathrm{La}_3\mathrm{Ni}_2\mathrm{O}_7$ ($\lambda = 0.62$) from $20\text{ GPa}$ ($0.61$), and shows band-fit sensitivity at $y = 0.7$: $B_{1g}$ overtakes $s_\pm$ on the MACE 4-observable fit ($0.74 > 0.52$ uncapped at $U = 1.8\text{ eV}$) but stays subleading on the imperfect $\mathrm{PBE}+U$ fit ($0.34$ vs $0.44$ at $U = 1.8\text{ eV}$; $0.62$ vs $0.66$ capped at $U = 2.6\text{ eV}$).

---

## 1. Key Audited Results Summary (v4.2)

### 1.1 Full PBE+U Variable-Cell Geometry (`v4_lbnof_pbeu_vcrelax_zmodes.json`) & $Ccce$ Relaxation (`v41_ccce_relax_pbeu.json`)
- **$I4/mmm$ Aristotype (No.~139):** $a = 3.9142\text{ \AA}$ ($-0.24\%$ vs $\mathrm{SrTiO}_3(001)$, $-1.18\%$ vs LSAT), $c = 22.6520\text{ \AA}$, $d_{\mathrm{Ni\text{--}O}_{\mathrm{ap}}} = 1.9191\text{ \AA}$, $d_{\mathrm{Ni\text{--}F}} = 2.7273\text{ \AA}$, $d_{\mathrm{Ni\text{--}O}_{\mathrm{eq}}} = 1.9590\text{ \AA}$, $d_{\mathrm{Ba\text{--}F}} = 2.815\text{ \AA}$ ($1\times$, along $c$) and $2.876\text{ \AA}$ ($4\times$, in-plane), $d_{\mathrm{Ba\text{--}O}_{\mathrm{eq}}} = 2.699\text{ \AA}$ ($4\times$) ($55\text{ Ry}$, $6\times 6\times 2$: $P = +0.32\text{ kbar}$, $F_{\mathrm{tot}} = 0.0457\text{ eV/\AA}$).
- **Standard $I4/mmm$ Wyckoff $z/c$:** La($2b$) $0.50000$, **Ba($4e$) $0.32939$**, Ni($4e$) $0.08472$, $\mathrm{O}_{\mathrm{ap}}$($2a$) $0.00000$, $\mathrm{F}_{\mathrm{out}}$($4e$) $0.20512$, $\mathrm{O}_{\mathrm{eq}}$($8g$) $0.08854$.
- **Orthorhombic $Ccce$ (No.~68) Lowest-Energy Tested Distortion:** $3\times 3\times 1$ `PBE+U` symmetry-preserving BFGS relaxation on the $\mathrm{PBE}+U$ cell converges ($F_{\mathrm{tot}} = 0.029\text{ eV/\AA}$, $|m_{\mathrm{Ni}}| = 1.573\ \mu_B$) to $\theta_{\mathrm{rot}} = 4.97^\circ$, $\Delta E = -8.98\text{ to }-13.09\text{ meV/f.u.}$ ($-4.5\text{ to }-6.5\text{ meV/NiO}_4$, noting the $0.144\text{ eV/\AA}$ reference force), $d_{\mathrm{Ni\text{--}O}_{\mathrm{eq}}} = 1.9661\text{ \AA}$, $d_{\mathrm{Ni\text{--}O}_{\mathrm{ap}}} = 1.9227\text{ \AA}$. The $180^\circ$ inner bridge is enforced by $Ccce$ symmetry; coupled rotation--tilt ($A2_1am$) instabilities and an $E(\theta)$ scan remain untested.

### 1.2 Anion Ordering, Lattice Stability & 15-Phase Pure `ortho-atomic` Hull
![Anion Ordering, 15-Phase Hull, and PBE+U Lattice Stability](results/phase10_anion_order_tilt_topotactic.png)

| Quantity | Geometry / Mesh / Reference | Value |
|---|---|---|
| Inner $\mathrm{Ni\text{--}F\text{--}Ni}$ swap | MACE, $6\times 6\times 2$ ($55 / 75\text{ Ry}$) | $+0.811 / +0.809\text{ eV/f.u.}$ |
| Equatorial $\mathrm{NiO}_2$ swap | MACE, $6\times 6\times 2$ ($55\text{ Ry}$) | $+0.835\text{ eV/f.u.}$ |
| $\Gamma$ $B_{1g}$ ($\mathrm{O}_{\mathrm{eq}}$ $z$) / $A_{2u}$ ($\mathrm{O}_{\mathrm{in}}/\mathrm{La}$ $z$) | $\mathrm{PBE}+U$ rel., $6\times 6\times 2$, $0.08\text{ \AA}$ | $+2.40 / +7.00\text{ meV/atom}$ |
| $\Gamma$ $E_u$ ($\mathrm{O}_{\mathrm{in}}/\mathrm{La}$ $xy$, $0.12\text{ \AA}$) | $\mathrm{PBE}+U$ $6\times 6\times 2$ (MACE $3\times 3\times 2$) | $+0.47\text{ meV/atom}$ ($-0.12$) |
| $Ccce$ (No.~68) $a^0a^0c^-$ (sym.-pres. BFGS) | $\mathrm{PBE}+U$ cell, 24-at, $3\times 3\times 1$, $\theta_{\mathrm{rot}}=4.97^\circ$ | $-9\text{ to }-13\text{ meV/f.u.}$ ($180^\circ$ sym.-enforced) |
| $M_{\mathrm{tet}}$ *Amam* tilt ($176.3^\circ / 172.6^\circ$) | MACE, 24-at, $4\times 4\times 2$, $50\text{ Ry}$ | $+1.32 / +4.04\text{ meV/atom}$ |
| $M_{\mathrm{tet}}$ $\mathrm{O}_{\mathrm{in}}/\mathrm{La}$ counter / $a^0a^0c^-$ ($5^\circ$) | MACE, 24-at, $3\times 3\times 1$, $50\text{ Ry}$ | $+2.88 / -1.21\text{ meV/atom}$ |
| $M_{\mathrm{tet}}$ $a^0a^0c^+$ / F-AFD / $\mathrm{O}_{\mathrm{in}}$-AFD / breath. | MACE, 24-at, $2\times 2\times 1$, $50\text{ Ry}$ | $+1.18 / +3.44 / +1.03 / +2.24$ |
| $\mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_6$ (inner-vac.) | $\Delta E_{\mathrm{dec}}$ vs $\frac{3}{2}\mathrm{BaNiO}_2+\frac{1}{2}2H\text{-}\mathrm{BaNiO}_3+\frac{1}{2}\mathrm{La}_2\mathrm{O}_3$ | $-1.1\text{ meV/atom}$ (borderline) |
| Anion-exchange $\Delta H$ ($\mathrm{CuF}_2$) | $\mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_6+\mathrm{CuF}_2 \to \mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2 + \mathrm{CuO}$ | $-1.85\text{ eV/f.u.}$ ($-178.7\text{ kJ/mol}$) |
| $\mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$ $E_{\mathrm{hull}}$ (15-phase ortho) | $\mathrm{PBE}+U$ w/ $\mathrm{O}_6$ (without $\mathrm{O}_6$; cal.\ $+20\text{ to }+49$) | $+78.4\text{ meV/atom}$ ($+78.0$) |
| Calibration (unt.\ $\mathrm{La}_3\mathrm{Ni}_2\mathrm{O}_7$ / $R\bar{3}c$ $\mathrm{LaNiO}_3$ / $\mathrm{La}_2\mathrm{BaNiO}_5$ / $\mathrm{La}_2\mathrm{NiO}_4$) | Fixed-cell controls in same 15-phase pool | $+19.8 / +44.3 / +48.7 / +49.2$ |

### 1.3 Interlayer Exchange & Pure-$D_{4h}$ FLEX Pairing
![Oxyfluoride Family Exchange and MD Survival](results/phase10_oxyfluoride_family_design_law.png)
![Four-Orbital Pure-D4h FLEX Pairing and Controls](results/phase10_flex_converged_pairing.png)

- **Exchange ($I4/mmm$ aristotype):** $\Delta E_\perp = +153.5\text{ meV/bridge}$ ($\mathrm{PBE}+U$-relaxed; $+152.2$ on MACE; $2.5\text{--}3.4\times$ fixed-geometry $20\text{ GPa}$ $\mathrm{La}_3\mathrm{Ni}_2\mathrm{O}_7$ across projectors), A-AFM beats G-AFM by $+24.29\text{ meV/atom}$ ($\Delta E_\parallel = -72.87\text{ meV/bond}$), rising to $+199.4\text{ meV/bridge}$ at $y = 0.50$.
- **Electronic Structure (`v41_ccce_and_pbeu_bands.json`):** On the $\mathrm{PBE}+U$-relaxed cell, $E_{z^2}^{\mathrm{b}}(M) = -0.784\text{ eV}$, $|t_\perp^z(M)| = 0.612\text{ eV}$, $W_{x^2-y^2} = 3.541\text{ eV}$, and $N_{z^2}/N_{e_g} = 0.229$ ($77.2\%$ $d_{x^2-y^2}$; vs $-0.885\text{ eV}$, $0.586\text{ eV}$, $3.550\text{ eV}$, $0.112$ on MACE).
- **Pure-$D_{4h}$ FLEX (`referee_flex_convergence.json`, `v41_flex_pbeu_geom_check.json`):** Exact $\sigma_x, \sigma_y, \sigma_d, \sigma_h$ projectors with $k = 4$ ARPACK give smooth monotonic sweeps matching Fig.~3A and Table~4 identically: $y = 0$ stays $s_\pm$-leading ($\lambda_{s_\pm} = 0.59$, $\lambda(B_{1g}) = 0.12$; $\mathrm{LaSr}_2\mathrm{Ni}_2\mathrm{O}_5\mathrm{Cl}_2$ $0.56$ vs $0.13$). At $y = 0.70$, $d_{x^2-y^2}$ leads only on the MACE 4-observable fit (uncapped $U = 1.8\text{ eV}$: $0.74 > 0.52$; capped $U = 2.6\text{ eV}$: $0.78 > 0.55$, overlap $0.87$), whereas on the $\mathrm{PBE}+U$-geometry 4-observable fit (which misses $N_{z^2}/N_{e_g}$ by $+37\%$, $0.312$ vs $0.229$) $s_\pm$ remains leading in every run (uncapped $U = 1.8\text{ eV}$: $0.44$ vs $0.34$; capped $U = 2.6\text{ eV}$: $0.66$ vs $0.62$, overlap $0.71$).

---

## 2. Full Compiled Manuscript & References

See the full 8-page A4 typeset preprint at [paper/manuscript.pdf](paper/manuscript.pdf) (source: [paper/manuscript.tex](paper/manuscript.tex)).
