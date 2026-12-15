# First-Principles Design of Bilayer Nickelate Oxyfluorides La_{1+y}Ba_{2-y}Ni2O5F2: Anion Ordering, Interlayer Exchange, and a Predicted s±–d_{x^2-y^2} Pairing Crossover

**Author:** Florian Berthold (Sub-Net e.U., 8224 Hartl, Austria)
**Date:** December 15, 2026
**Compiled A4 PDF:** [paper/manuscript.pdf](paper/manuscript.pdf) · **LaTeX Source:** [paper/manuscript.tex](paper/manuscript.tex)

---

## Abstract

Superconductivity near 80 K in bilayer La3Ni2O7 requires 14–20 GPa of pressure to straighten its Ni–O_ap–Ni bridge and metallize the Ni 3d_{z^2} bonding state. We investigate centrosymmetric *I4/mmm* bilayer oxyfluorides La_{1+y}Ba_{2-y}Ni2O5F2 at ambient pressure using DFT+U, MACE-MP-0 molecular dynamics, and self-consistent four-orbital Matsubara FLEX. Within consistent 55 Ry PBE+U (U_Ni = 4.0 eV, ortho-atomic), outer-apical F⁻ substitution is favored by +0.81 eV/f.u. (55 and 75 Ry) over inner-bridge substitution and yields ΔE_⊥ = E_FM − E_{A-AFM} = +152.2 meV/bridge — **3.34×** the +45.5 meV/bridge of 20 GPa La3Ni2O7 under identical settings — rising to +199.4 meV/bridge in metallic ordered 24-atom La_{1.5}Ba_{1.5}Ni2O5F2 (N(E_F) = 0.514 states/eV/f.u.). At 0 GPa, six M_tet distortions raise the PBE+U energy (*Amam* +1.32/+4.04, a⁰a⁰c⁺ +1.18, a⁰a⁰c⁻ +0.08, F-AFD +3.44, breathing +2.24 meV/atom), outer F⁻ phonons are stiff (4.1–4.9 THz), and one shallow Γ E_u inner-O_ap/La mode (1.17*i* THz) has a −0.12 meV/atom (−1.4 meV/f.u.) minimum at 174.0° bounded by a steep wall (+1.40 meV/atom at 168.0°). On a pure ortho-atomic 14-phase La–Ba–Ni–O–F hull (including 2H-BaNiO3, AFM-II NiO, AFM La2BaNiO5, and AFM La3Ni2O7), LaBa2Ni2O6 sits on the hull (ΔE_dec = −27.5 meV/atom), while LaBa2Ni2O5F2 is metastable at E_hull = 69.1 meV/atom (77.4 with O6) with exothermic CuF2 fluorination (ΔH = −1.82 eV/f.u.), pointing to low-temperature topotactic trapping or epitaxy. Outer F⁻ depresses the 3d_{z^2} edge to −0.89 eV (≈ 89% d_{x^2-y^2} projected e_g DOS at E_F). FLEX yields pairing strengths comparable to pressurized La3Ni2O7 within noticeable model/cutoff uncertainty (λ = 0.59 vs 0.61 at n_k = 24, n_ω = 128, 100 K) and a rigid-band crossover toward d_{x^2-y^2} pairing at *y* = 0.7 (λ_d = 0.74 uncapped at U = 1.8 eV; λ_d = 0.68 vs λ_{s±} = 0.51 at n_k = 24, where U ≥ 2.0 eV hits the α_S = 0.985 safeguard).

---

## 1. Introduction

Superconductivity near 80 K in La3Ni2O7 above 14 GPa [1] arises after hydrostatic pressure converts the ambient-pressure *Amam* buckled phase (Ni–O_ap–Ni ≈ 168°) into an untilted *Fmmm/I4/mmm* bilayer with shortened inner apical Ni–O_ap bonds (1.92–1.95 Å) [1–4]. Epitaxial compressive strain on SrLaAlO4 has stabilized ambient-pressure superconductivity in ultrathin La3Ni2O7 films near 40–45 K [5], but bulk ambient-pressure superconductivity remains unrealized due to *Amam* tilting and apical oxygen vacancies [6].

Chemical-pressure alternatives face distinct obstacles: Sr²⁺ substitution in La2SrNi2O7 induces oxygen-vacancy ordering [6]; asymmetric single-fluorination (La2BaNi2O6F) breaks bilayer mirror symmetry and risks inner-bridge Ni–F–Ni occupancy [7]; and the synthesized di-apical oxychloride Sr3Ni2O5Cl2 (Ni³⁺, 2 e_g electrons/dimer) is a band insulator [8], requiring electron doping (e.g., La_{0.3}Sr_{2.7}Ni2O5Cl2) to become metallic [9].

We investigate centrosymmetric di-apical bilayer oxyfluorides La_{1+y}Ba_{2-y}Ni2O5F2 (*I4/mmm*, formal Ni^{2.5+} at *y* = 0), which preserve the horizontal mirror plane, compress the inner Ni–O_ap–Ni bridge via Ba²⁺ spacer cations, and tune e_g orbital character via weak-field outer apical F⁻ ligands.

---

## 2. Computational Methods

- **DFT+U:** Quantum ESPRESSO 7.2 [10] with PBE [11] and PSLibrary PAW datasets (`La`, `Ba`, `Ni`, `O`, `F`, `Cu`, `Sr`, `Y`). Production runs use 55 Ry wavefunction cutoff (440 Ry charge density; verified against 75 Ry / 600 Ry), Marzari–Vanderbilt smearing 0.015 Ry, SCF convergence 10⁻⁷ Ry, and 6×6×2 (4×4×2) Γ-centered k-meshes for 12-atom (24-atom) cells. Dudarev PBE+U [13] uses U_Ni = 4.0 eV strictly with **HUBBARD (ortho-atomic)** projectors across all Ni-bearing targets and references (with sensitivity checks at U_Ni = 3.0, 5.0 eV). Pre-relaxations and 10 ps 300 K NVT MD use MACE-MP-0 [12].
- **Exchange convention:** Direct magnetic energy splitting per Ni–O_ap–Ni bridge, ΔE_⊥ = (E_FM − E_{A-AFM})/N_bridge (equal to 2 J_⊥^H S² in H = ∑ J_{ij}^H S_i·S_j), and ΔE_∥ = (E_{A-AFM} − E_{G-AFM})/8 per in-plane Ni–Ni bond.
- **Phase stability convention:** Linear programming (`scripts/audit_hull_lp.py`, `hull_lp_audit.json`) across a strictly projector-consistent 14-phase La–Ba–Ni–O–F competing set (`BaO`, `La2O3`, `BaF2`, `LaOF`, `LaF3`, `O2`, `F2`, Type-II AFM `NiO`, `NiF2`, `La2NiO4`, `LaNiO3`, hexagonal `2H-BaNiO3`, 1D-AFM `La2BaNiO5`, and 0 GPa A-AFM `La3Ni2O7`). Standard convex-hull distance is strictly nonnegative, E_hull = max(0, ΔE_dec). Eliminating mixed Phase-8 `atomic` FM `NiO` and artificial cubic `BaNiO3` removes a +54 meV/atom projector/polymorph bias.
- **Four-orbital FLEX:** Non-magnetic 55 Ry PAW bands mapped onto the four-orbital bilayer Hamiltonian (reproducing Sr3Ni2O5Cl2 |t_⊥^z| = 0.743 eV vs Ochi et al. 0.744 eV [9]). Self-consistent Matsubara FLEX [14–16] uses local Kanamori interactions, analytic G0(k, τ) tail subtraction, orbital-diagonal static high-frequency double-counting subtraction, rigid-band electron filling for fractional compositions (*y* = 0.5, 0.7), and an explicit α_S ≤ 0.985 Stoner safeguard (flagged whenever active, with uncapped lower-U controls).

---

## 3. Results

### 3.1 Crystal Structure, Anion Ordering, Ab-Initio PBE+U Stability, and Pure Ortho-Atomic Hull

Relaxed *I4/mmm* LaBa2Ni2O5F2 has *a* = 3.9130 Å, *c* = 22.9292 Å, d(Ni–O_ap) = 1.958 Å, and d(Ni–F) = 2.747 Å (Wyckoff positions: La 2b at z/c = 0.5000; Ba 4e at 0.1696; Ni 4e at 0.0854; O_ap 2a at 0.0000; F_out 4e at 0.2052; O_eq 8g at 0.0890), matching SrTiO3(001) to −0.20% and LSAT to −1.15%.

![Anion site ordering, fluorination enthalpy, and ab-initio PBE+U stability of LaBa2Ni2O5F2](results/phase10_anion_order_tilt_topotactic.png)

| Quantity | Reference / Mode | Value |
|---|---|---|
| Inner Ni–F–Ni swap | vs outer F2 (55 / 75 Ry, ortho-atomic) | +0.811 / +0.809 eV/f.u. |
| Equatorial NiO2 swap | vs outer F2 (55 Ry, ortho-atomic) | +0.835 eV/f.u. |
| M_tet *Amam* tilt (176.3° / 172.6°) | 24-atom, 50 Ry PBE+U vs 180.0° | +1.32 / +4.04 meV/atom |
| M_tet a⁰a⁰c⁺ / a⁰a⁰c⁻ (5°) | 24-atom, 50 Ry PBE+U NiO4 rotation | +1.18 / +0.08 meV/atom |
| M_tet F-AFD / O_in-AFD / breathing | 0.15 Å / 0.12 Å / ±0.05 Å (50 Ry PBE+U) | +3.44 / +1.03 / +2.24 meV/atom |
| Γ E_u O_ap/La (1.17*i* THz) | 0.12 / 0.24 / 0.36 Å (174° / 168° / 162°) | −0.12 / +1.40 / +9.60 meV/atom |
| LaBa2Ni2O6 precursor | ΔE_dec vs ½ 2H-BaNiO3 + 3/2 BaO + ½ La2O3 + 3/2 NiO | −27.5 meV/atom (E_hull = 0) |
| Fluorination ΔH (CuF2) | LaBa2Ni2O6 + CuF2 → LaBa2Ni2O5F2 + CuO | −1.82 eV/f.u. (−176 kJ/mol) |
| LaBa2Ni2O5F2 E_hull (14-phase ortho) | vs BaF2 + ½ 2H-BaNiO3 + ½ BaO + ½ La2O3 + 3/2 NiO | 69.1 meV/atom |
| LaBa2Ni2O5F2 E_hull (15-phase w/ O6) | incl. on-hull LaBa2Ni2O6 precursor | 77.4 meV/atom |

Direct 50 Ry PBE+U (A-AFM) checks across six M_tet distortions all give positive energy barriers (with out-of-phase a⁰a⁰c⁻ rotation at +0.08 meV/atom as the softest zone-boundary mode). The exact inversion-reduced 12×12 in-plane (E_u + E_g, 24 modes) Γ dynamical matrix shows stiff outer F⁻ modes (4.11–4.87 THz; polar 0.15 Å F⁻ shift costs +2.27 meV/atom) and one shallow collective E_u O_ap/La mode (1.17*i* THz) with a −0.117 meV/atom (−1.40 meV/f.u., 174.0°) double-well minimum bounded by a steep quartic wall (+1.40 meV/atom at 168.0°), lying well below zero-point energy (~3 meV/f.u.) and thermal energy above 20 K. On the strictly consistent ortho-atomic hull, high-temperature equilibrium synthesis from oxides/fluorides would phase-separate into BaF2 + 2H-BaNiO3 + NiO + La2O3, making low-temperature topotactic trapping from on-hull LaBa2Ni2O6 (or epitaxial stabilization) mandatory.

### 3.2 Cutoff Convergence, Hubbard-U Sensitivity, and Family Trends

| Setting (LaBa2Ni2O5F2, ortho-atomic, 6×6×2) | \|m_Ni\| (μ_B) | ΔE_⊥ (meV/bridge) | ΔE_{in-out} (eV/f.u.) |
|---|---|---|---|
| 55 Ry, U_Ni = 3.0 eV | 1.49 | +216.90 | +0.883 |
| 55 Ry, U_Ni = 4.0 eV | 1.60 | +152.15 | +0.811 |
| 75 Ry, U_Ni = 4.0 eV | 1.60 | +152.16 | +0.809 |
| 55 Ry, U_Ni = 5.0 eV | 1.71 | +97.76 | — |

Under identical 55 Ry ortho-atomic settings (`audit_la3ni2o7_ortho.json`), La3Ni2O7 yields ΔE_⊥ = +19.8 meV/bridge at 0 GPa and +45.5 meV/bridge at 20 GPa (2.30×), placing ambient-pressure LaBa2Ni2O5F2 (+152.2 meV/bridge) at **3.34×** 20 GPa La3Ni2O7 (and ordered metallic La3Ba3Ni4O10F4 at **4.38×**).

![Chemical trends across ambient-pressure bilayer and trilayer nickelate oxyfluorides](results/phase10_oxyfluoride_family_design_law.png)

Under consistent ortho-atomic projectors (U_Ni = 4.0 eV):
1. **Spacer-cation size trend:** Larger Ba²⁺ expands *a* (3.875 → 3.893 → 3.913 Å) and shortens d(Ni–O_ap) (1.981 → 1.971 → 1.958 Å), raising ΔE_⊥ monotonically from +123.2 (LaSr2Ni2O5F2) to +132.9 (LaBaSrNi2O5F2) to +152.2 meV/bridge (LaBa2Ni2O5F2). YBa2Ni2O5F2 softens in 10 ps 300 K MACE-MP-0 MD (RMSD 0.378 Å vs 0.219 Å for LaBa2Ni2O5F2).
2. **Explicit ordered doped supercell (direct `dos.x` metallicity proof):** A 24-atom ordered La3Ba3Ni4O10F4 (*y* = 0.50) supercell at 50 Ry PBE+U converges to ΔE_⊥ = +199.4 meV/bridge with direct `dos.x` integration (`audit_dos_and_lbn5.json`) confirming a metallic ground state: N(E_F) = **0.514 states/eV/f.u.** (minimum 0.343 states/eV/f.u. within ±100 meV of E_F).
3. **Bilayer vs trilayer magnetism:** The trilayer La2Ba2Ni3O8F2 (E_hull = 80.4 meV/atom pure ortho-atomic, d = 1.927 Å) flips to ferromagnetic interlayer exchange (ΔE_⊥ = −47.6 meV/bridge).

### 3.3 Electronic Structure and Self-Consistent Four-Orbital FLEX

Outer F⁻ ligands push the Ni 3d_{z^2} bonding band edge down to −0.89 eV at *M* = (π, π), lowering N_{z^2}(E_F)/N_{e_g}(E_F) to 0.112 (so approximately 89% of the projected e_g DOS at E_F has d_{x^2-y^2} character).

![Self-consistent four-orbital FLEX pairing channels and predicted doping crossover](results/phase10_flex_converged_pairing.png)

| System (T = 100 K) | Parameter Sweep | α_S | λ_{s±} (A_{1g}) | λ_d (B_{1g}) | Leading Sym. |
|---|---|---|---|---|---|
| La3Ni2O7 (20 GPa) | n_k = 12 / 16 / 20 / 24 | 0.89–0.90 | 0.52 / 0.57 / 0.62 / 0.61 | 0.34 / 0.22 / 0.22 / 0.24 | s± |
| | U = 2.2 / 2.6 / 3.0 eV | 0.85 / 0.89 / 0.92 | 0.44 / 0.52 / 0.57 | 0.30 / 0.34 / 0.27 | s± |
| LaBa2Ni2O5F2 (0 GPa) | n_k = 12 / 16 / 20 / 24 | 0.91–0.92 | 0.59 / 0.59 / 0.59 / 0.59 | 0.43 / 0.40 / 0.41 / 0.40 | s± |
| | U = 2.2 / 2.6 / 3.0 eV | 0.89 / 0.91 / 0.92 | 0.55 / 0.59 / 0.63 | 0.44 / 0.43 / 0.15 | s± |
| La_{1.7}Ba_{1.3}Ni2O5F2 | n_k = 12* / 16* / 20* / 24* | 0.985* | 0.55 / 0.55 / 0.50 / 0.51 | 0.78 / 0.74 / 0.65 / 0.68 | d_{x^2-y^2} |
| | U = 1.4 / 1.8 eV (uncapped) | 0.947 / 0.981 | 0.43 / 0.52 | 0.49 / 0.74 | d_{x^2-y^2} |
| | U = 2.0* / 2.2* / 2.6* / 3.0* eV | 0.985* | 0.55 / 0.55 / 0.55 / 0.55 | 0.78 / 0.78 / 0.78 / 0.78 | d_{x^2-y^2} |
| | J_H/U = 0.10* / 0.15* / 0.20* | 0.985* | 0.60 / 0.55 / 0.56 | 0.84 / 0.78 / 0.72 | d_{x^2-y^2} |
| Sr3Ni2O5Cl2 | Band insulator (n_e = 2.0) | — | N/A | N/A | Insulator |

*Asterisks denote runs where the α_S = 0.985 Stoner safeguard was active at U ≥ 2.0 eV. Uncapped runs at U = 1.4 and 1.8 eV confirm genuine d_{x^2-y^2} dominance.*

---

## 4. Discussion, Limitations, and Conclusion

Four main caveats qualify these predictions: (1) 2D single-site FLEX does not yield quantitative experimental T_c values (all λ < 1 at 100 K; La3Ni2O7 drifts with n_ω, and 200 K y = 0.7 did not converge); (2) at y = 0.7 (Ni^{2.15+}, d^{7.85}), Hund's coupling could stabilize a high-spin S = 1 Mott or SDW insulator; (3) on the strictly consistent ortho-atomic hull, LaBa2Ni2O5F2 sits at E_hull = 69.1 meV/atom (77.4 with O6), ruling out high-temperature equilibrium synthesis and requiring kinetic trapping via low-temperature topotactic fluorination or epitaxy; and (4) while six M_tet distortions are positive and the Γ E_u ripple (−0.12 meV/atom) lies below ZPE, full-BZ anharmonic PBE+U phonons (especially around soft a⁰a⁰c⁻ = +0.08 meV/atom) remain desirable.

Within these stated limits, La_{1+y}Ba_{2-y}Ni2O5F2 represents a rigorously audited ambient-pressure bilayer oxyfluoride candidate combining strong outer-apical fluorine ordering (+0.81 eV/f.u.), 3.34–4.38× the interlayer AFM exchange of 20 GPa La3Ni2O7 under identical ortho-atomic projectors, verified metallicity at y = 0.50, exothermic topotactic fluorination from on-hull LaBa2Ni2O6, and FLEX pairing comparable to pressurized La3Ni2O7.

---

## References

1. H. Sun et al., *Nature* **621**, 493 (2023).
2. Z. Luo et al., *Phys. Rev. Lett.* **131**, 126001 (2023).
3. H. Sakakibara et al., *Phys. Rev. Lett.* **132**, 106002 (2024).
4. Y. Zhang et al., *Nat. Commun.* **15**, 2470 (2024).
5. E. K. Ko et al., *Nature* **638**, 935 (2025).
6. G. Wang et al., *Phys. Rev. X* **14**, 011040 (2024); arXiv:2406.04837 (2024).
7. Z. Wu et al., arXiv:2403.11713 (2024).
8. Y. Yamane et al., *Inorg. Chem.* **63**, 12017 (2024).
9. M. Ochi, H. Sakakibara, H. Usui, and K. Kuroki, *Phys. Rev. B* **111**, 064511 (2025).
10. P. Giannozzi et al., *J. Phys.: Condens. Matter* **29**, 465901 (2017).
11. J. P. Perdew, K. Burke, and M. Ernzerhof, *Phys. Rev. Lett.* **77**, 3865 (1996).
12. I. Batatia et al., arXiv:2401.00096 (2024).
13. S. L. Dudarev et al., *Phys. Rev. B* **57**, 1505 (1998).
14. N. E. Bickers, D. J. Scalapino, and S. R. White, *Phys. Rev. Lett.* **62**, 961 (1989).
15. T. Takimoto, T. Hotta, and K. Ueda, *Phys. Rev. B* **69**, 104504 (2004).
16. H. Ikeda, R. Arita, and J. Kuneš, *Phys. Rev. B* **81**, 054502 (2010).
17. Y. Tsujimoto et al., *J. Am. Chem. Soc.* **134**, 4581 (2012).
18. S. Wissmann et al., *Inorg. Chem.* **58**, 10305 (2019).
