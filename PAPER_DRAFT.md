# First-Principles Design of Bilayer Nickelate Oxyfluorides $\mathrm{La}_{1+y}\mathrm{Ba}_{2-y}\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$: Anion Ordering, Interlayer Exchange, and a Predicted $s_\pm\text{--}d_{x^2-y^2}$ Pairing Crossover

**Florian Berthold**  
*Sub-Net e.U., 8224 Hartl, Austria*  
*Date: December 15, 2026 (v4.1 — Synchronized with [paper/manuscript.pdf](paper/manuscript.pdf))*

---

## Abstract

Superconductivity near $80\text{ K}$ in bilayer $\mathrm{La}_3\mathrm{Ni}_2\mathrm{O}_7$ requires $14\text{--}20\text{ GPa}$ of pressure to straighten its $\mathrm{Ni\text{--}O}_{\mathrm{ap}}\text{--}\mathrm{Ni}$ bridge and metallize the $\mathrm{Ni}$ $3d_{z^2}$ bonding state. We investigate centrosymmetric bilayer oxyfluorides $\mathrm{La}_{1+y}\mathrm{Ba}_{2-y}\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$ ($I4/mmm$ aristotype and its rotated $Ccce$ subgroup) at ambient pressure using $\mathrm{DFT}+U$, MACE-MP-0 molecular dynamics, and self-consistent pure-$D_{4h}$ four-orbital Matsubara FLEX. Full variable-cell $\mathrm{PBE}+U$ relaxation ($U_{\mathrm{Ni}} = 4.0\text{ eV}$, `ortho-atomic`) of $I4/mmm$ $\mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$ yields $a = 3.9142\text{ \AA}$, $c = 22.6520\text{ \AA}$, $d_{\mathrm{Ni\text{--}O}_{\mathrm{ap}}} = 1.9191\text{ \AA}$, and $d_{\mathrm{Ni\text{--}F}} = 2.7273\text{ \AA}$ ($P = +0.32\text{ kbar}$ at $55\text{ Ry}$, $6\times 6\times 2$). Outer-apical $\mathrm{F}^-$ ordering is favored by $+0.81\text{ eV/f.u.}$ ($55$ and $75\text{ Ry}$) and yields $\Delta E_\perp = +153.5\text{ meV/bridge}$ ($+152.2$ on MACE; $2.5\text{--}3.4\times$ $20\text{ GPa}$ $\mathrm{La}_3\mathrm{Ni}_2\mathrm{O}_7$ across projector conventions), favoring A-AFM over G-AFM ($\Delta E_\parallel = -72.9\text{ meV/bond}$) and rising to $+199.4\text{ meV/bridge}$ at $y = 0.50$. On the $\mathrm{PBE}+U$-relaxed cell, $\Gamma$-point $B_{1g}$ ($+2.40$), $A_{2u}$ ($+7.00$), and $E_u$ ($+0.47\text{ meV/atom}$) distortions are positive at the tested amplitudes, as are MACE-cell bridge-bending $M_{\mathrm{tet}}$ modes ($Amam$ $+1.32/+4.04$, $\mathrm{O}_{\mathrm{in}}/\mathrm{La}$ $+2.88\text{ meV/atom}$). However, 24-atom $\mathrm{PBE}+U$ ($3\times 3\times 1$) BFGS relaxation reveals an instability of $I4/mmm$ toward orthorhombic $Ccce$ (No.~68, $a^0a^0c^-$) equatorial rotation ($\theta_{\mathrm{rot}} = 4.97^\circ$, $-13.1\text{ meV/f.u.} = -6.55\text{ meV/NiO}_4$) that preserves a strictly collinear $180.0^\circ$ inner bridge ($d_{\mathrm{Ni\text{--}O}_{\mathrm{ap}}} = 1.9227\text{ \AA}$). On a 15-phase pure `ortho-atomic` hull (including $\mathrm{BaNiO}_2$, $2H\text{-}\mathrm{BaNiO}_3$, and AFM-II $\mathrm{NiO}$; fixed-cell calibration controls sit $+20\text{ to }+49\text{ meV/atom}$), $\mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$ is metastable with $E_{\mathrm{hull}} \ge 78.4\text{ meV/atom}$ ($78.0$ without $\mathrm{O}_6$), while inner-vacancy $\mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_6$ is borderline ($\Delta E_{\mathrm{dec}} = -1.1\text{ meV/atom}$; $\mathrm{CuF}_2$ anion exchange $\Delta H = -1.85\text{ eV/f.u.}$ requires reorganization rather than topotaxy), favoring epitaxial MBE/PLD growth. Outer $\mathrm{F}^-$ depresses $E_{z^2}^{\mathrm{b}}(M)$ to $-0.78\text{ eV}$ ($77\%$ $d_{x^2-y^2}$ projected $e_g$ DOS at $E_F$ on the $\mathrm{PBE}+U$ cell; $-0.89\text{ eV}$, $89\%$ on MACE). Pure-$D_{4h}$ FLEX on $I4/mmm$ does not separate the untilted $0\text{ GPa}$ $\mathrm{La}_3\mathrm{Ni}_2\mathrm{O}_7$ control ($\lambda = 0.62$) from $20\text{ GPa}$ ($0.61$), but predicts a rigid-band crossover from $s_\pm$ ($y = 0$, $\lambda_{s_\pm} = 0.59$, $\lambda_d = 0.12$) toward pure-$B_{1g}$ $d_{x^2-y^2}$ ($y = 0.7$, $\lambda_d = 0.74$ uncapped at $U = 1.8\text{ eV}$; near-degenerate $s_\pm / d$ competition $0.66$ vs $0.62$ on the $\mathrm{PBE}+U$ band fit).

---

## 1. Key Audited Results Summary (v4.1)

### 1.1 Full PBE+U Variable-Cell Geometry (`v4_lbnof_pbeu_vcrelax_zmodes.json`) & $Ccce$ Relaxation (`v41_ccce_relax_pbeu.json`)
- **$I4/mmm$ Aristotype (No.~139):** $a = 3.9142\text{ \AA}$ ($-0.24\%$ vs $\mathrm{SrTiO}_3(001)$, $-1.18\%$ vs LSAT), $c = 22.6520\text{ \AA}$, $d_{\mathrm{Ni\text{--}O}_{\mathrm{ap}}} = 1.9191\text{ \AA}$, $d_{\mathrm{Ni\text{--}F}} = 2.7273\text{ \AA}$, $d_{\mathrm{Ni\text{--}O}_{\mathrm{eq}}} = 1.9590\text{ \AA}$, $d_{\mathrm{Ba\text{--}F}} = 2.876\text{ \AA}$ ($55\text{ Ry}$, $6\times 6\times 2$: $P = +0.32\text{ kbar}$, $F_{\mathrm{tot}} = 0.0457\text{ eV/\AA}$).
- **Standard $I4/mmm$ Wyckoff $z/c$:** La($2b$) $0.50000$, **Ba($4e$) $0.32939$**, Ni($4e$) $0.08472$, $\mathrm{O}_{\mathrm{ap}}$($2a$) $0.00000$, $\mathrm{F}_{\mathrm{out}}$($4e$) $0.20512$, $\mathrm{O}_{\mathrm{eq}}$($8g$) $0.08854$.
- **Orthorhombic $Ccce$ (No.~68) Relaxed Minimum:** $3\times 3\times 1$ `PBE+U` BFGS relaxation on the $\mathrm{PBE}+U$ cell converges ($F_{\mathrm{tot}} = 0.029\text{ eV/\AA}$, $|m_{\mathrm{Ni}}| = 1.573\ \mu_B$) to $\theta_{\mathrm{rot}} = 4.97^\circ$, $\Delta E = -13.09\text{ meV/f.u.}$ ($-6.55\text{ meV/NiO}_4$, $-1.091\text{ meV/atom}$), $d_{\mathrm{Ni\text{--}O}_{\mathrm{eq}}} = 1.9661\text{ \AA}$, $d_{\mathrm{Ni\text{--}O}_{\mathrm{ap}}} = 1.9227\text{ \AA}$, $\angle\mathrm{Ni\text{--}O}_{\mathrm{ap}}\text{--}\mathrm{Ni} = 180.000^\circ$.

### 1.2 Anion Ordering, Lattice Stability & 15-Phase Pure `ortho-atomic` Hull
![Anion Ordering, 15-Phase Hull, and PBE+U Lattice Stability](results/phase10_anion_order_tilt_topotactic.png)

| Quantity | Geometry / Mesh / Reference | Value |
|---|---|---|
| Inner $\mathrm{Ni\text{--}F\text{--}Ni}$ swap | MACE, $6\times 6\times 2$ ($55 / 75\text{ Ry}$) | $+0.811 / +0.809\text{ eV/f.u.}$ |
| Equatorial $\mathrm{NiO}_2$ swap | MACE, $6\times 6\times 2$ ($55\text{ Ry}$) | $+0.835\text{ eV/f.u.}$ |
| $\Gamma$ $B_{1g}$ ($\mathrm{O}_{\mathrm{eq}}$ $z$) / $A_{2u}$ ($\mathrm{O}_{\mathrm{in}}/\mathrm{La}$ $z$) | $\mathrm{PBE}+U$ rel., $6\times 6\times 2$, $0.08\text{ \AA}$ | $+2.40 / +7.00\text{ meV/atom}$ |
| $\Gamma$ $E_u$ ($\mathrm{O}_{\mathrm{in}}/\mathrm{La}$ $xy$, $0.12\text{ \AA}$) | $\mathrm{PBE}+U$ $6\times 6\times 2$ (MACE $3\times 3\times 2$) | $+0.47\text{ meV/atom}$ ($-0.12$) |
| $Ccce$ (No.~68) $a^0a^0c^-$ (BFGS relax) | $\mathrm{PBE}+U$ cell, 24-at, $3\times 3\times 1$, $\theta_{\mathrm{rot}}=4.97^\circ$ | $-13.1\text{ meV/f.u.}$ ($-1.09\text{ meV/at}$, $180^\circ$) |
| $M_{\mathrm{tet}}$ *Amam* tilt ($176.3^\circ / 172.6^\circ$) | MACE, 24-at, $4\times 4\times 2$, $50\text{ Ry}$ | $+1.32 / +4.04\text{ meV/atom}$ |
| $M_{\mathrm{tet}}$ $\mathrm{O}_{\mathrm{in}}/\mathrm{La}$ counter / $a^0a^0c^-$ ($5^\circ$) | MACE, 24-at, $3\times 3\times 1$, $50\text{ Ry}$ | $+2.88 / -1.21\text{ meV/atom}$ |
| $M_{\mathrm{tet}}$ $a^0a^0c^+$ / F-AFD / $\mathrm{O}_{\mathrm{in}}$-AFD / breath. | MACE, 24-at, $2\times 2\times 1$, $50\text{ Ry}$ | $+1.18 / +3.44 / +1.03 / +2.24$ |
| $\mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_6$ (inner-vac.) | $\Delta E_{\mathrm{dec}}$ vs $\frac{3}{2}\mathrm{BaNiO}_2+\frac{1}{2}2H\text{-}\mathrm{BaNiO}_3+\frac{1}{2}\mathrm{La}_2\mathrm{O}_3$ | $-1.1\text{ meV/atom}$ (borderline) |
| Anion-exchange $\Delta H$ ($\mathrm{CuF}_2$) | $\mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_6+\mathrm{CuF}_2 \to \mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2 + \mathrm{CuO}$ | $-1.85\text{ eV/f.u.}$ ($-178.7\text{ kJ/mol}$) |
| $\mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$ $E_{\mathrm{hull}}$ (15-phase ortho) | $\mathrm{PBE}+U$ w/ $\mathrm{O}_6$ (without $\mathrm{O}_6$, lower bound) | $\ge 78.4\text{ meV/atom}$ ($78.0$) |
| Calibration (unt.\ $\mathrm{La}_3\mathrm{Ni}_2\mathrm{O}_7$ / $R\bar{3}c$ $\mathrm{LaNiO}_3$ / $\mathrm{La}_2\mathrm{BaNiO}_5$ / $\mathrm{La}_2\mathrm{NiO}_4$) | Fixed-cell controls in same 15-phase pool | $+19.8 / +44.3 / +48.7 / +49.2$ |

### 1.3 Interlayer Exchange & Pure-$D_{4h}$ FLEX Pairing
![Oxyfluoride Family Exchange and MD Survival](results/phase10_oxyfluoride_family_design_law.png)
![Four-Orbital Pure-D4h FLEX Pairing and Controls](results/phase10_flex_converged_pairing.png)

- **Exchange:** $\Delta E_\perp = +153.5\text{ meV/bridge}$ ($\mathrm{PBE}+U$-relaxed; $+152.2$ on MACE; $2.5\text{--}3.4\times$ $20\text{ GPa}$ $\mathrm{La}_3\mathrm{Ni}_2\mathrm{O}_7$ across projectors), A-AFM beats G-AFM by $+24.29\text{ meV/atom}$ ($\Delta E_\parallel = -72.87\text{ meV/bond}$), rising to $+199.4\text{ meV/bridge}$ at $y = 0.50$.
- **Electronic Structure (`v41_ccce_and_pbeu_bands.json`):** On the $\mathrm{PBE}+U$-relaxed cell, $E_{z^2}^{\mathrm{b}}(M) = -0.784\text{ eV}$, $|t_\perp^z(M)| = 0.612\text{ eV}$, $W_{x^2-y^2} = 3.541\text{ eV}$, and $N_{z^2}/N_{e_g} = 0.229$ ($77.2\%$ $d_{x^2-y^2}$; vs $-0.885\text{ eV}$, $0.586\text{ eV}$, $3.550\text{ eV}$, $0.112$ on MACE).
- **Pure-$D_{4h}$ FLEX (`referee_flex_convergence.json`, `v41_flex_pbeu_geom_check.json`):** Exact $\sigma_x, \sigma_y, \sigma_d, \sigma_h$ projectors with $k = 4$ ARPACK give smooth monotonic sweeps matching Fig.~3A and Table~4 identically: $y = 0$ stays $s_\pm$-leading ($\lambda_{s_\pm} = 0.59$, pure-$B_{1g}$ $\lambda_d = 0.12$; $\mathrm{LaSr}_2\mathrm{Ni}_2\mathrm{O}_5\mathrm{Cl}_2$ $0.56$ vs $0.13$), crossing to $d_{x^2-y^2}$ at $y = 0.70$ on the MACE band fit ($\lambda_d = 0.78$, overlap $0.87$; uncapped $U = 1.8\text{ eV}$: $0.74 > 0.52$) and near-degenerate $s_\pm / d$ competition ($0.66$ vs $0.62$, overlap $0.71$) on the $\mathrm{PBE}+U$ band fit.

---

## 2. Full Compiled Manuscript & References

See the full 7-page A4 typeset preprint at [paper/manuscript.pdf](paper/manuscript.pdf) (source: [paper/manuscript.tex](paper/manuscript.tex)).
