# Experimental Synthesis Brief: Ambient-Pressure Bilayer Nickelate Oxyfluorides La_{1+y}Ba_{2-y}Ni2O5F2

**Target Audience:** Oxide MBE/PLD thin-film growth groups & solid-state oxyfluoride chemistry groups  
**Preprint PDF & Open-Source Data:** `https://git.exil.es/Sub-Net-Public/superconductor` (`paper/manuscript.pdf`)

---

## 1. Computational Motivation (v4.0 Audited Preprint)

Superconductivity near 80 K in La3Ni2O7 requires 14–20 GPa to suppress *Amam* octahedral buckling (168° → 180°), while the tetragonal oxychloride Sr3Ni2O5Cl2 (synthesized at 10 GPa, Ni³⁺ *d*⁷) shows no superconductivity down to 2 K (Yamane *et al.*, *Acta Crystallogr. C* 81, 259, 2025). Our open-source PBE+U, MACE-MP-0 MD, and four-orbital FLEX study proposes the centrosymmetric bilayer oxyfluoride family—**I4/mmm La_{1+y}Ba_{2-y}Ni2O5F2 (*y* = 0 to 0.7)**—with four testable features at 1 atm:

1. **Full PBE+U Variable-Cell Geometry & Outer-Apical F⁻ Ordering (55–75 Ry, ortho-atomic):** Full PBE+U relaxation (*U* = 4.0 eV, A-AFM) yields *a* = **3.9142 Å**, *c* = **22.6520 Å** (*P* = +0.32 kbar at 55 Ry, 6×6×2), confirming both a compressed inner apical bridge (*d*(Ni–O_ap) = **1.9191 Å**) and elongated outer apical Ni–F (**2.7273 Å**). Swapping F⁻ onto the inner Ni–O–Ni bridge costs **+0.811 eV/f.u.** (+0.809 eV/f.u. at 75 Ry; +0.883 eV/f.u. at *U* = 3 eV) and into the equatorial NiO2 plane costs **+0.835 eV/f.u.**
2. **Ab-Initio PBE+U Lattice Stability at 0 GPa:** On the PBE+U-relaxed cell (6×6×2), all three Γ distortions are strictly positive (*B*₁g O_eq *z*-buckling **+2.40**, *A*₂u O_in/La *z*-shift **+7.00**, and *E*_u O_in/La in-plane **+0.47 meV/atom**). At the zone boundary *M*_tet, bridge-bending modes are stiff (*Amam* tilt **+1.32/+4.04**, O_in/La counter-shift **+2.88 meV/atom**), while refining the 5° *a*⁰*a*⁰*c*⁻ rotation to 3×3×1 reveals a gentle **−1.21 meV/atom** *I4/mmm* → *I4/mcm* equatorial-rotation softening that **preserves a strictly 180° inner bridge**.
3. **Strong Interlayer AFM Exchange & Metallicity:** Under consistent `ortho-atomic` PBE+U (*U* = 4.0 eV), ΔE_⊥ = *E*_FM − *E*_{A-AFM} = **+153.5 meV/bridge** in PBE+U-relaxed LaBa2Ni2O5F2 (**2.5–3.4×** 20 GPa La3Ni2O7 across projector conventions), favoring A-AFM over G-AFM by **+24.3 meV/atom** (ΔE_∥ = −72.9 meV/bond), and rising to **+199.4 meV/bridge** in an ordered 24-atom La_{1.5}Ba_{1.5}Ni2O5F2 supercell (indicating metallicity with *N*(*E*_F) = 0.514 states/eV/f.u. at 0.010 Ry broadening).
4. **Qualitative FLEX Pairing Crossover:** Outer F⁻ ligands push the Ni 3*d*_{z²} bonding band to −0.89 eV (~89% *d*_{x²-y²} projected *e*_g DOS at *E*_F). Single-site FLEX does not discriminate the untilted 0 GPa La3Ni2O7 negative control (λ = 0.62 vs 0.61 at 20 GPa), so absolute *T*_c cannot be inferred, but it predicts a rigid-band crossover from *s*± (*y* = 0, λ = 0.59) toward *d*_{x²-y²} (*y* = 0.7; uncapped λ_*d* = 0.74 at *U* = 1.8 eV; Stoner-capped for *U* ≥ 2.0 eV, highlighting possible Mott/SDW competition near *d*⁸).

---

## 2. Candidate Ambient-Pressure Synthesis Pathways

> **Thermodynamic Honesty Note (16-Phase Pure `ortho-atomic` Hull, `hull_lp_audit.json`):** Including *Cmcm* BaNiO2, *Cmc2*₁ BaNiF4, *2H*-BaNiO3, and AFM-II NiO places PBE+U-relaxed **LaBa2Ni2O5F2 at E_hull = +78.0 meV/atom** (+78.4 meV/atom with LaBa2Ni2O6, within a ±20–50 meV/atom hull calibration uncertainty). High-temperature equilibrium solid-state reaction from oxides/fluorides is expected to phase-separate into `BaF2 + BaNiO2 + 2H-BaNiO3 + NiO + La2O3`. **Kinetically controlled epitaxial thin-film growth (MBE/PLD) is therefore the primary recommended route.**

### Route A (Primary) — Layer-by-Layer Epitaxial Thin Films (MBE / PLD)
- **Substrates:** **SrTiO3(001)** (*a* = 3.905 Å, −0.24% mismatch to PBE+U-relaxed *a* = 3.9142 Å) and **LSAT(001)** (*a* = 3.868 Å, −1.18% compressive strain).
- **Growth:** Atomic-layer MBE or PLD growth of alternating `(LaO)/(NiO2)/(BaF)` blocks directly (avoiding bulk anion reorganization), or low-temperature *ex-situ* fluorination (PVDF or XeF2) of a reduced, intact-inner-bridge bilayer template.

### Route B (Exploratory Solid-State) — Anion-Exchange Fluorination of Bilayer Oxide
- **Precursor Note:** On the 16-phase pure `ortho-atomic` hull, the computed **LaBa2Ni2O6** precursor is borderline (ΔE_dec = **−1.1 meV/atom** vs `1.5 BaNiO2 + 0.5 2H-BaNiO3 + 0.5 La2O3`) and adopts the **inner-vacancy** La3Ni2O6-type structure (−215.7 meV/atom lower than the outer-vacancy isomer).
- **Anion-Exchange Reaction:** While
  $$\mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_6 + \mathrm{CuF}_2 \longrightarrow \mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2 + \mathrm{CuO} \qquad (\Delta H = -1.85\text{ eV/f.u.} = -178.7\text{ kJ/mol})$$
  is thermodynamically exothermic, converting inner-vacancy LaBa2Ni2O6 into inner-bridged LaBa2Ni2O5F2 requires **inter-site anion reorganization** (migrating one outer O²⁻ to the inner bridge while fluorinating outer sites) rather than strict site-preserving topotaxy. Experimental testing must therefore check whether low-temperature reaction (220–320 °C) achieves anion ordering without triggering `BaF2` segregation. (Doped precursors for *y* > 0 have not yet been explicitly evaluated on the hull.)

---

## 3. Initial Characterization Checklist (PBE+U-Relaxed LaBa2Ni2O5F2, *I4/mmm*)

- **PBE+U-Relaxed Unit Cell (0 GPa):** Tetragonal *I4/mmm*, *a* = **3.9142 Å**, *c* = **22.6520 Å** (*d*(Ni–O_ap) = 1.9191 Å, *d*(Ni–F) = 2.7273 Å, *d*(Ni–O_eq) = 1.9590 Å).
- **Calculated Cu-Kα₁ (1.54056 Å) Reflection Positions (2θ):** `(002)` 7.80°, `(004)` 15.64°, `(101)` 23.04°, `(006)` 23.55°, `(103)` 25.61°, **`(105)` 30.15°**, `(008)` 31.57°, **`(110)` 32.32°**, `(112)` 33.30°, **`(107)` 35.98°**, `(114)` 36.09°, `(200)` 46.36°. *(Watch for `BaF2` at 24.9°/41.2°, `BaNiO2`, and `2H-BaNiO3` impurity reflections.)*
- **Anion & Symmetry Check:** ¹⁹F solid-state NMR or neutron/electron diffraction to test outer-apical 4*e* F⁻ vs inner 2*a* O²⁻, and to check for a weak low-*T* *I4/mcm* (*a*⁰*a*⁰*c*⁻) equatorial rotation while verifying a straight 180° Ni–O_ap–Ni bridge.
- **Composition Priority:** Test *y* = 0.0 (LaBa2Ni2O5F2), *y* = 0.5 (La_{1.5}Ba_{1.5}Ni2O5F2), and *y* = 0.7 (La_{1.7}Ba_{1.3}Ni2O5F2) via four-probe resistivity and SQUID magnetometry (300 K → 2 K). Avoid trilayer La2Ba2Ni3O8F2 (predicted interlayer FM, −47.6 meV/bridge, *E*_hull = 86.3 meV/atom, MD RMSD 0.258 Å).

---

## 4. Outreach Email Template

> **Subject:** Computational proposal: ambient-pressure bilayer nickelate oxyfluorides La_{1+y}Ba_{2-y}Ni2O5F2
>
> Dear Prof. [Name],
>
> Following your group's work on [epitaxial nickelate thin films / layered transition-metal oxyfluorides], I am sharing an open-source computational preprint proposing the centrosymmetric bilayer oxyfluoride family **I4/mmm La_{1+y}Ba_{2-y}Ni2O5F2 (*y* = 0 to 0.7)** as a candidate ambient-pressure analog of pressurized La3Ni2O7.
>
> Our audited PBE+U (55–75 Ry, strictly consistent `ortho-atomic` projectors) and four-orbital FLEX study (`paper/manuscript.pdf` and full datasets at `https://git.exil.es/Sub-Net-Public/superconductor`) predicts:
> - full PBE+U variable-cell relaxation (*a* = 3.914 Å, *c* = 22.652 Å; −0.24% mismatch to SrTiO3(001)) confirming a compressed 1.919 Å inner Ni–O_ap–Ni bridge, elongated 2.727 Å outer Ni–F bonds, and a +0.81 eV/f.u. preference for outer-apical F⁻ ordering;
> - strong interlayer AFM exchange (+153.5 meV/bridge, 2.5–3.4× 20 GPa La3Ni2O7 depending on the Hubbard projector, rising to +199.4 meV/bridge in an ordered *y* = 0.5 supercell) and positive PBE+U barriers for Γ and bridge-bending *M*_tet distortions, with only a gentle −1.21 meV/atom *a*⁰*a*⁰*c*⁻ (*I4/mcm*) equatorial rotation that preserves the 180° bridge;
> - metastability on a 16-phase pure `ortho-atomic` hull (*E*_hull = 78.0 meV/atom against BaF2 + BaNiO2 + 2H-BaNiO3 + NiO + La2O3), indicating that layer-by-layer epitaxial MBE/PLD growth on SrTiO3(001) or LSAT(001) is strongly preferred over high-temperature solid-state synthesis.
>
> All structures, DFT/FLEX scripts, and convergence datasets are openly available in the repository. I would welcome any perspective on epitaxial growth feasibility or competing-phase chemistry.
>
> Best regards,  
> Florian Berthold  
> Sub-Net e.U.
