# Experimental Synthesis Brief: Ambient-Pressure Bilayer Nickelate Oxyfluorides La_{1+y}Ba_{2-y}Ni2O5F2

**Target Audience:** Oxide MBE/PLD thin-film growth groups & solid-state oxyfluoride chemistry groups  
**Preprint PDF & Open-Source Data:** `https://git.exil.es/Sub-Net-Public/superconductor` (`paper/manuscript.pdf`)

---

## 1. Computational Motivation (v4.2 Preprint)

Superconductivity near 80 K in La3Ni2O7 requires 14–20 GPa to suppress *Amam* octahedral buckling (168° → 180°), while the tetragonal oxychloride Sr3Ni2O5Cl2 (synthesized at 10 GPa, Ni³⁺ *d*⁷) shows no superconductivity down to 2 K (Yamane *et al.*, *Acta Crystallogr. C* 81, 259, 2025). Our open-source PBE+U, MACE-MP-0 MD, and pure-*D*₄ₕ four-orbital FLEX study proposes the centrosymmetric bilayer oxyfluoride family—**La_{1+y}Ba_{2-y}Ni2O5F2 (*y* = 0 to 0.7)** (*I4/mmm* aristotype and its rotated orthorhombic *Ccce* subgroup)—with four testable features at 1 atm:

1. **Full PBE+U Variable-Cell Geometry & Outer-Apical F⁻ Ordering (55–75 Ry, ortho-atomic):** Full PBE+U relaxation (*U* = 4.0 eV, A-AFM) of the *I4/mmm* aristotype yields *a* = **3.9142 Å**, *c* = **22.6520 Å** (*P* = +0.32 kbar at 55 Ry, 6×6×2; standard 4*e* Ba at *z/c* = **0.32939**, *d*(Ba–F) = 2.815 Å (1×, along *c*) and 2.876 Å (4×, in-plane), *d*(Ba–O_eq) = 2.699 Å (4×)), confirming a compressed inner apical bridge (*d*(Ni–O_ap) = **1.9191 Å**) and elongated outer apical Ni–F (**2.7273 Å**). Swapping F⁻ onto the inner Ni–O–Ni bridge costs **+0.811 eV/f.u.** (+0.809 eV/f.u. at 75 Ry; +0.883 eV/f.u. at *U* = 3 eV) and into the equatorial NiO2 plane costs **+0.835 eV/f.u.**
2. **Ab-Initio PBE+U Lattice Stability — Equatorial Rotation in *Ccce* (No. 68):** On the PBE+U-relaxed cell (6×6×2), Γ-point *B*₁g (+2.40), *A*₂u (+7.00), and *E*_u (+0.47 meV/atom) distortions are positive at the tested amplitudes, as are bridge-bending *M*_tet modes on the MACE cell (*Amam* tilt +1.32/+4.04, O_in/La counter-shift +2.88 meV/atom). However, 24-atom PBE+U (3×3×1) symmetry-preserving BFGS relaxation on the PBE+U cell identifies **orthorhombic *Ccce* (No. 68, *a*⁰*a*⁰*c*⁻) equatorial rotation** (θ_rot = 4.97°, **−9 to −13 meV/f.u.** below *I4/mmm*) as the lowest-energy structure among tested distortions. The 180° inner bridge (*d*(Ni–O_ap) = 1.9227 Å) is enforced by *Ccce* symmetry; coupled rotation–tilt (*A2_1am*) instabilities and an *E*(θ) scan remain to be checked.
3. **Strong Interlayer AFM Exchange & Doped Supercell:** Under consistent `ortho-atomic` PBE+U (*U* = 4.0 eV) in the *I4/mmm* aristotype, ΔE_⊥ = *E*_FM − *E*_{A-AFM} = **+153.5 meV/bridge** in PBE+U-relaxed LaBa2Ni2O5F2 (**2.5–3.4×** fixed-geometry 20 GPa La3Ni2O7 across projector conventions), favoring A-AFM over G-AFM by **+24.3 meV/atom** (ΔE_∥ = −72.9 meV/bond), and rising to **+199.4 meV/bridge** in an unrelaxed ordered 24-atom La_{1.5}Ba_{1.5}Ni2O5F2 supercell (non-integer moment −0.28 μ_B and *N*(*E*_F) = 0.514 states/eV/f.u. at 0.136 eV Gaussian broadening, indicating metallicity though a small pseudogap below ~0.3 eV is not excluded).
4. **Pure-*D*₄ₕ FLEX Pairing Competition:** Outer F⁻ depresses the Ni 3*d*_{z²} bonding edge to −0.78 eV (77% *d*_{x²-y²} projected *e*_g DOS at *E*_F on the PBE+U cell; −0.89 eV, 89% on MACE). Single-site FLEX does not separate the untilted 0 GPa La3Ni2O7 control (λ = 0.62 vs 0.61 at 20 GPa), so absolute *T*_c cannot be inferred. Under rigid-band electron doping, pure-*B*₁g *d*_{x²-y²} overtakes *s*± only on the MACE 4-observable band fit (*y* = 0.7: uncapped λ_*d* = 0.74 > 0.52 at *U* = 1.8 eV; capped 0.78 > 0.55 at *U* = 2.6 eV), whereas on the PBE+U 4-observable fit *s*± remains leading in every run (uncapped *U* = 1.8 eV: 0.44 vs 0.34; capped *U* = 2.6 eV: 0.66 vs 0.62; Stoner-capped for *U* ≥ 2.0 eV, highlighting possible Mott/SDW competition near *d*⁸).

---

## 2. Candidate Ambient-Pressure Synthesis Pathways

> **Thermodynamic Honesty Note (15-Phase Pure `ortho-atomic` Hull, `hull_lp_audit.json`):** Including *Cmcm* BaNiO2, *2H*-BaNiO3, and AFM-II NiO places PBE+U-relaxed **LaBa2Ni2O5F2 at *E*_hull = +78.4 meV/atom** (+78.0 without LaBa2Ni2O6; omitting BaNiF4/oxyfluorides makes this a lower bound within the model, while fixed-cell calibration controls sit +20 to +49 meV/atom). High-temperature equilibrium solid-state reaction from oxides/fluorides is expected to phase-separate into `BaF2 + BaNiO2 + 2H-BaNiO3 + NiO + La2O3`. **Kinetically controlled epitaxial thin-film growth (MBE/PLD) is therefore the primary recommended route.**

### Route A (Primary) — Layer-by-Layer Epitaxial Thin Films (MBE / PLD)
- **Substrates:** **SrTiO3(001)** (*a* = 3.905 Å, −0.24% mismatch to PBE+U-relaxed *a* = 3.9142 Å) and **LSAT(001)** (*a* = 3.868 Å, −1.18% compressive strain).
- **Growth:** Atomic-layer MBE or PLD deposition of alternating `(LaO)/(NiO2)/(BaF)` blocks directly to avoid bulk anion reorganization.

### Route B (Exploratory Solid-State) — Anion-Exchange Fluorination of Bilayer Oxide
- **Precursor Note:** On the 15-phase pure `ortho-atomic` hull, the computed MACE-relaxed inner-vacancy **LaBa2Ni2O6** configuration sits within calibration uncertainty of the hull (ΔE_dec = **−1.1 meV/atom** vs `1.5 BaNiO2 + 0.5 2H-BaNiO3 + 0.5 La2O3`).
- **Anion-Exchange Reaction:** While
  $$\mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_6 + \mathrm{CuF}_2 \longrightarrow \mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2 + \mathrm{CuO} \qquad (\Delta H = -1.85\text{ eV/f.u.} = -178.7\text{ kJ/mol})$$
  is thermodynamically exothermic (at *U*_Cu = 4 eV), converting inner-vacancy LaBa2Ni2O6 into inner-bridged LaBa2Ni2O5F2 requires **inter-site anion reorganization** rather than strict topotaxy. Experimental testing must check whether low-temperature reaction (220–320 °C) orders anions without triggering `BaF2` segregation. (Doped precursors for *y* > 0 have not been computed.)

---

## 3. Initial Characterization Checklist (PBE+U-Relaxed LaBa2Ni2O5F2)

- **PBE+U-Relaxed Aristotype Cell (*I4/mmm*, 0 GPa):** *a* = **3.9142 Å**, *c* = **22.6520 Å** (*d*(Ni–O_ap) = 1.9191 Å, *d*(Ni–F) = 2.7273 Å, *d*(Ni–O_eq) = 1.9590 Å, Ba 4*e* *z/c* = 0.32939).
- **Calculated Cu-Kα₁ (1.54056 Å) Aristotype Reflection Positions (2θ):** `(002)` 7.80°, `(004)` 15.64°, `(101)` 23.04°, `(006)` 23.55°, `(103)` 25.61°, **`(105)` 30.15°**, `(008)` 31.57°, **`(110)` 32.32°**, `(112)` 33.30°, **`(107)` 35.98°**, `(114)` 36.09°, `(200)` 46.36°. *(Watch for `BaF2` at 24.9°/41.2°, `BaNiO2`, and `2H-BaNiO3` impurity lines.)*
- **Superlattice & Anion-Ordering Checks:** Look for weak **√2×√2 superlattice reflections** (e.g., half-integer *(h+½, k+½, l)* in *I4/mmm* indexing) diagnostic of an equatorial-rotation distortion (such as *Ccce*, No. 68, or a coupled *A2_1am* rotation–tilt), together with ¹⁹F NMR or neutron/electron diffraction testing outer-apical F⁻ ordering and the inner Ni–O_ap–Ni bridge angle.
- **Composition Priority:** Test *y* = 0.0, 0.5, and 0.7 via four-probe resistivity and SQUID magnetometry (300 K → 2 K). Avoid trilayer La2Ba2Ni3O8F2 (predicted interlayer FM, −47.6 meV/bridge, *E*_hull = 86.3 meV/atom, MD RMSD 0.258 Å).

---

## 4. Outreach Email Template

> **Subject:** Computational proposal: ambient-pressure bilayer nickelate oxyfluorides La_{1+y}Ba_{2-y}Ni2O5F2
>
> Dear Prof. [Name],
>
> Following your group's work on [epitaxial nickelate thin films / layered transition-metal oxyfluorides], I am sharing an open-source computational preprint proposing the centrosymmetric bilayer oxyfluoride family **La_{1+y}Ba_{2-y}Ni2O5F2 (*y* = 0 to 0.7)** as a candidate ambient-pressure analog of pressurized La3Ni2O7.
>
> Our PBE+U (55–75 Ry, strictly consistent `ortho-atomic` projectors) and pure-*D*₄ₕ four-orbital FLEX study (`paper/manuscript.pdf` and full datasets at `https://git.exil.es/Sub-Net-Public/superconductor`) predicts:
> - full PBE+U variable-cell relaxation (*a* = 3.914 Å, *c* = 22.652 Å; −0.24% mismatch to SrTiO3(001)) confirming a compressed 1.919 Å inner Ni–O_ap–Ni bridge, elongated 2.727 Å outer Ni–F bonds, and a +0.81 eV/f.u. preference for outer-apical F⁻ ordering;
> - strong interlayer AFM exchange in the *I4/mmm* aristotype (+153.5 meV/bridge, 2.5–3.4× fixed-geometry 20 GPa La3Ni2O7 depending on the Hubbard projector, rising to +199.4 meV/bridge in an ordered *y* = 0.5 supercell) and resistance to tested *Amam* bridge-buckling modes, with symmetry-preserving PBE+U relaxation lowering energy into orthorhombic *Ccce* (No. 68, −9 to −13 meV/f.u. near θ_rot ≈ 5°, where 180° bridge linearity is symmetry-enforced and coupled *A2_1am* tilts remain to be tested);
> - metastability on a 15-phase pure `ortho-atomic` hull (*E*_hull = 78.4 meV/atom against BaF2 + BaNiO2 + 2H-BaNiO3 + NiO + La2O3; fixed-cell calibration controls +20 to +49 meV/atom), indicating that layer-by-layer epitaxial MBE/PLD growth on SrTiO3(001) or LSAT(001) is preferred over high-temperature solid-state synthesis.
>
> All structures, DFT/FLEX scripts, and convergence datasets are openly available in the repository. I would welcome any perspective on epitaxial growth feasibility or competing-phase chemistry.
>
> Best regards,  
> Florian Andrew George Berthold  
> Sub-Net e.U.
