# Experimental Synthesis Brief: Ambient-Pressure Bilayer Nickelate Oxyfluorides La_{1+y}Ba_{2-y}Ni2O5F2

**Target Audience:** Solid-state topotactic chemistry groups (fluorination of Ruddlesden–Popper oxides) & oxide MBE/PLD thin-film groups  
**Preprint PDF & Open-Source Data:** `https://git.exil.es/Sub-Net-Public/superconductor` (`paper/manuscript.pdf`)

---

## 1. Computational Motivation

Superconductivity near 80 K in La3Ni2O7 requires 14–20 GPa to suppress *Amam* octahedral buckling (168° → 180°), while the ambient-pressure oxychloride Sr3Ni2O5Cl2 (Ni³⁺, d⁷) is a band insulator. Our open-source PBE+U, MACE-MP-0 MD, and four-orbital FLEX study predicts a candidate centrosymmetric bilayer oxyfluoride family—**I4/mmm La_{1+y}Ba_{2-y}Ni2O5F2 (y = 0 to 0.7)**—with four testable features at 1 atm:

1. **Strong Outer-Apical F⁻ Site Preference (55 & 75 Ry PBE+U, ortho-atomic):** Swapping F⁻ onto the inner Ni–O–Ni bridge costs **+0.811 eV/f.u.** (+0.809 eV/f.u. at 75 Ry; +0.883 eV/f.u. at U = 3 eV) and into the equatorial NiO2 plane costs **+0.835 eV/f.u.**, favoring an intact inner Ni–O_ap–Ni bridge.
2. **Monotonically Uphill Frozen *Amam* Tilt Curve at 0 GPa (24-atom, 50 Ry PBE+U):** Tilting from 180.0° to 176.3° and 172.6° monotonically raises total energy by **+1.32** and **+4.04 meV/atom** (secant curvature 0.191 → 0.146 meV/atom/deg²; full-BZ phonons remain to be computed).
3. **Strong Interlayer AFM Exchange:** Under consistent ortho-atomic PBE+U (U_Ni = 4.0 eV), ΔE_⊥ = E_FM − E_{A-AFM} = **+152.2 meV/bridge** in LaBa2Ni2O5F2 (converged to 0.01 meV/bridge at 75 Ry; +216.9 to +97.8 meV/bridge for U = 3–5 eV) and **+199.4 meV/bridge** in an ordered 24-atom La_{1.5}Ba_{1.5}Ni2O5F2 supercell.
4. **FLEX Pairing Comparable to Pressurized La3Ni2O7:** Outer F⁻ ligands push the Ni 3d_{z^2} bonding band down to −0.89 eV, leaving ~89% of the projected e_g DOS at E_F with d_{x^2-y^2} character. Four-orbital FLEX predicts s± pairing in stoichiometric LaBa2Ni2O5F2 (λ = 0.59, comparable to 0.61 for 20 GPa La3Ni2O7 at n_k = 24) and a crossover toward d_{x^2-y^2}-wave under electron doping (with possible competition from antiferromagnetic/Mott order near y = 0.7).

---

## 2. Candidate Ambient-Pressure Synthesis Pathways

### Route A — Topotactic Fluorination of Powder Precursor
- **Precursor:** Synthesize oxygen-deficient bilayer **La_{1+y}Ba_{2-y}Ni2O6** (y = 0, 0.3, 0.5, 0.7) from La2O3, BaCO3, and NiO, followed by mild reduction (5% H2/Ar). In our primary 27-phase 55 Ry PBE+U binary/ternary set (`hull_lp_audit.json`), LaBa2Ni2O6 lies on the hull (ΔE_dec = **−86.5 meV/atom** relative to 2 BaO + NiO + LaNiO3).
- **Low-Temperature Fluorination:** React La_{1+y}Ba_{2-y}Ni2O6 with 1.0–1.1 eq. anhydrous **CuF2** (or PVDF / XeF2 to avoid CuO byproduct) at 220–320 °C under inert atmosphere:
  $$\mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_6 + \mathrm{CuF}_2 \longrightarrow \mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2 + \mathrm{CuO} \qquad (\Delta H = -1.83\text{ eV/f.u.} = -177\text{ kJ/mol})$$
  *(Note: LaBa2Ni2O5F2 sits at E_hull = 15.0 meV/atom against the 27-phase binary/ternary pool and 54.6 meV/atom when LaBa2Ni2O6 is included, unchanged in an initial FM La2BaNiO5 sensitivity check; full quaternary/quinary hull verification remains pending, and low-temperature kinetic control against BaF2 segregation is essential.)*

### Route B — Epitaxial Thin Films
- **Substrates:** **SrTiO3(001)** (*a* = 3.905 Å, −0.20% mismatch to *a* = 3.913 Å) and **LSAT(001)** (*a* = 3.868 Å, −1.15% compressive strain).
- **Growth:** Deposit *c*-axis La_{1+y}Ba_{2-y}Ni2O6 via PLD/MBE, followed by *ex-situ* topotactic fluorination (PVDF or XeF2).

---

## 3. Initial Characterization Checklist (LaBa2Ni2O5F2, *I4/mmm*)

- **Predicted Unit Cell (0 GPa):** Tetragonal *I4/mmm*, *a* = 3.913 Å, *c* = 22.93 Å.
- **Primary Cu-Kα Powder XRD Peaks (2θ):** 30.00° (100%), 32.33° (95%), 35.72° (76%); *(00l)* film reflections spaced by *c* ≈ 22.93 Å.
- **Anion Ordering Check:** ¹⁹F solid-state NMR or neutron powder diffraction to test outer-apical 4e F⁻ (d(Ni–F) ≈ 2.75 Å) vs inner 2a O²⁻ (d(Ni–O_ap) ≈ 1.96 Å).
- **Composition Priority:** Test *y* = 0.0 (LaBa2Ni2O5F2), *y* = 0.5 (La_{1.5}Ba_{1.5}Ni2O5F2), and *y* = 0.7 (La_{1.7}Ba_{1.3}Ni2O5F2) via four-probe resistivity and SQUID magnetometry (300 K → 2 K). Avoid trilayer La2Ba2Ni3O8F2 (predicted interlayer FM, −47.6 meV/bridge).

---

## 4. Outreach Email Template

> **Subject:** Computational prediction of ambient-pressure bilayer oxyfluorides La_{1+y}Ba_{2-y}Ni2O5F2
>
> Dear Prof. [Name],
>
> Following your group's work on [topotactic fluorination of Ruddlesden–Popper oxides / epitaxial nickelate films], I am sharing a short computational preprint proposing the centrosymmetric bilayer nickelate oxyfluoride family **I4/mmm La_{1+y}Ba_{2-y}Ni2O5F2 (y = 0 to 0.7)** as a candidate ambient-pressure analog of pressurized La3Ni2O7.
>
> Our open-source PBE+U (55–75 Ry) and four-orbital FLEX study (preprint PDF and datasets at `https://git.exil.es/Sub-Net-Public/superconductor`) predicts:
> - a +0.81 eV/f.u. energetic preference for outer-apical F⁻ ordering (leaving an intact inner Ni–O–Ni bridge with positive frozen *Amam* tilt stiffness at 0 GPa);
> - strong interlayer AFM exchange (+152 meV/bridge at y = 0, rising to +199 meV/bridge in an ordered y = 0.5 supercell) and FLEX pairing strengths comparable to 20 GPa La3Ni2O7, with a predicted s± to d_{x^2-y^2} crossover under electron doping;
> - an exothermic candidate fluorination reaction (ΔH = −1.83 eV/f.u.) from the on-hull bilayer oxide precursor LaBa2Ni2O6 with CuF2, and a −0.20% in-plane lattice match to SrTiO3(001).
>
> The preprint (`paper/manuscript.pdf`), relaxed structures, and code are openly available in the repository. I would welcome any feedback on the synthesis feasibility or competing-phase chemistry.
>
> Best regards,  
> Florian Berthold  
> Sub-Net e.U.
