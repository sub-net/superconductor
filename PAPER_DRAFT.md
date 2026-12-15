# First-Principles Design of Bilayer Nickelate Oxyfluorides La_{1+y}Ba_{2-y}Ni2O5F2: Anion Ordering, Interlayer Exchange, and a Predicted s±–d_{x^2-y^2} Pairing Crossover

**Author:** Florian Berthold (Sub-Net e.U., 8224 Hartl, Austria)
**Date:** December 14, 2026
**Compiled A4 PDF:** [paper/manuscript.pdf](paper/manuscript.pdf) · **LaTeX Source:** [paper/manuscript.tex](paper/manuscript.tex)

---

## Abstract

High-temperature superconductivity near 80 K in the bilayer nickelate La3Ni2O7 requires 14–20 GPa of hydrostatic pressure to straighten its buckled Ni–O_ap–Ni bridge and metallize the Ni 3d_{z^2} bonding state. Here we investigate a family of centrosymmetric *I4/mmm* bilayer nickelate oxyfluorides, La_{1+y}Ba_{2-y}Ni2O5F2, at ambient pressure using DFT+U, machine-learning interatomic potential molecular dynamics, and self-consistent four-orbital Matsubara fluctuation-exchange (FLEX) calculations. Within PBE+U (U_Ni = 4.0 eV, ortho-atomic projectors), replacing both outer apical oxygens with F⁻ yields an energetic preference of +0.81 eV/f.u. (at both 55 and 75 Ry) over inner-bridge Ni–F–Ni substitution, monotonically rising energy (+1.32 and +4.04 meV/atom at 176.3° and 172.6°) along a frozen *Amam* octahedral tilt mode at 0 GPa, and an interlayer magnetic splitting ΔE_⊥ = E_FM − E_{A-AFM} = +152.2 meV/bridge (+199.4 meV/bridge in an ordered 24-atom La_{1.5}Ba_{1.5}Ni2O5F2 supercell). Within an enumerated 27-phase binary/ternary competing set, LaBa2Ni2O5F2 sits at E_hull = 15.0 meV/atom (unchanged in a sensitivity test adding unrelaxed FM La2BaNiO5), while the oxygen-deficient precursor LaBa2Ni2O6 lies on the hull (ΔE_dec = −86.5 meV/atom relative to 2 BaO + NiO + LaNiO3) with an exothermic reaction enthalpy of −1.82 eV/f.u. (−176 kJ/mol) against CuF2. Because outer F⁻ ligands lower the 3d_{z^2} bonding band to −0.89 eV below E_F, approximately 89% of the projected e_g density of states at E_F acquires d_{x^2-y^2} character. Self-consistent FLEX yields pairing eigenvalues comparable to pressurized La3Ni2O7 within noticeable model and Matsubara-cutoff uncertainty (λ = 0.59 for stoichiometric LaBa2Ni2O5F2 vs 0.61 for 20 GPa La3Ni2O7 at n_k = 24, n_ω = 128, 100 K), and under rigid-band electron doping (*y* = 0.7) predicts a crossover toward d_{x^2-y^2}-wave pairing (λ_d = 0.74 uncapped at U = 1.8 eV; λ_d = 0.68 vs λ_{s±} = 0.51 at n_k = 24, where U ≥ 2.0 eV hits the solver's α_S = 0.985 Stoner safeguard). These computational predictions motivate full-BZ phonon checks, correlated magnetic studies, and experimental synthesis of La_{1+y}Ba_{2-y}Ni2O5F2.

---

## 1. Introduction

Superconductivity near 80 K in La3Ni2O7 above 14 GPa [1] arises after hydrostatic pressure converts the ambient-pressure *Amam* buckled phase (Ni–O_ap–Ni ≈ 168°) into an untilted *Fmmm/I4/mmm* bilayer with shortened inner apical Ni–O_ap bonds (1.92–1.95 Å) [1–4]. Epitaxial compressive strain on SrLaAlO4 has stabilized ambient-pressure superconductivity in ultrathin La3Ni2O7 films near 40–45 K [5], but bulk ambient-pressure superconductivity remains unrealized due to *Amam* tilting and apical oxygen vacancies [6].

Chemical-pressure alternatives face distinct obstacles: Sr²⁺ substitution in La2SrNi2O7 induces oxygen-vacancy ordering [6]; asymmetric single-fluorination (La2BaNi2O6F) breaks bilayer mirror symmetry and risks inner-bridge Ni–F–Ni occupancy [7]; and the synthesized di-apical oxychloride Sr3Ni2O5Cl2 (Ni³⁺, 2 e_g electrons/dimer) is a band insulator [8], requiring electron doping (e.g., La_{0.3}Sr_{2.7}Ni2O5Cl2) to become metallic [9].

We investigate centrosymmetric di-apical bilayer oxyfluorides La_{1+y}Ba_{2-y}Ni2O5F2 (*I4/mmm*, formal Ni^{2.5+} at *y* = 0), which preserve the horizontal mirror plane, compress the inner Ni–O_ap–Ni bridge via Ba²⁺ spacer cations, and tune e_g orbital character via weak-field outer apical F⁻ ligands.

---

## 2. Computational Methods

- **DFT+U:** Quantum ESPRESSO 7.2 [10] with PBE [11] and PSLibrary PAW datasets (`La.pbe-spfn-kjpaw_psl.1.0.0`, `Ba.pbe-spn-kjpaw_psl.1.0.0`, `Ni.pbe-n-kjpaw_psl.0.1`, `O.pbe-n-kjpaw_psl.1.0.0`, `F.pbe-n-kjpaw_psl.1.0.0`, `Cu.pbe-dn-kjpaw_psl.1.0.0`, `Sr.pbe-spn-kjpaw_psl.1.0.0`, `Y.pbe-spn-kjpaw_psl.1.0.0`). Production runs use 55 Ry wavefunction cutoff (440 Ry charge density; verified against 75 Ry / 600 Ry), Marzari–Vanderbilt smearing 0.015 Ry, SCF convergence 10⁻⁷ Ry, and 6×6×2 (4×4×2) Γ-centered k-meshes for 12-atom (24-atom) cells. Dudarev PBE+U [13] uses U_Ni = 4.0 eV with ortho-atomic projectors (with sensitivity checks at U_Ni = 3.0, 5.0 eV and comparison to atomic projectors). Pre-relaxations and 10 ps 300 K NVT MD use MACE-MP-0 [12].
- **Exchange convention:** Direct magnetic energy splitting per Ni–O_ap–Ni bridge, ΔE_⊥ = (E_FM − E_{A-AFM})/N_bridge (equal to 2 J_⊥^H S² in a Heisenberg model H = ∑ J_{ij}^H S_i·S_j), and ΔE_∥ = (E_{A-AFM} − E_{G-AFM})/8 per in-plane Ni–Ni bond.
- **Phase stability convention:** Linear programming (`scripts/audit_hull_lp.py`, `hull_lp_audit.json`) across a primary enumerated 27-phase binary/ternary/molecular competing set. Standard convex-hull distance is strictly nonnegative, E_hull = max(0, ΔE_dec), where ΔE_dec = E(phase) − E_hull^comp is the signed decomposition energy excluding the target phase. An initial sensitivity test adding unrelaxed FM *Immm* La2BaNiO5 (0 and −25 meV/atom parametric AFM/relaxation margin) plus Phase-8 La3Ni2O7 leaves the active Ni^{2.5+} facets unchanged; full relaxed AFM quaternary/quinary hull verification remains pending.
- **Four-orbital FLEX:** Non-magnetic 55 Ry PAW bands mapped onto the four-orbital bilayer Hamiltonian (reproducing Sr3Ni2O5Cl2 |t_⊥^z| = 0.743 eV vs Ochi et al. 0.744 eV [9]). Self-consistent Matsubara FLEX [14–16] uses local Kanamori interactions, analytic G0(k, τ) tail subtraction, orbital-diagonal static high-frequency double-counting subtraction, rigid-band electron filling for fractional compositions (*y* = 0.5, 0.7), and an explicit α_S ≤ 0.985 Stoner safeguard (flagged whenever active, with uncapped lower-U controls).

---

## 3. Results

### 3.1 Crystal Structure, Anion Ordering, and Frozen *Amam* Tilt Stiffness

Relaxed *I4/mmm* LaBa2Ni2O5F2 has *a* = 3.9130 Å, *c* = 22.9292 Å, d(Ni–O_ap) = 1.958 Å, and d(Ni–F) = 2.747 Å (Wyckoff positions: La 2b at z/c = 0.5000; Ba 4e at 0.1696; Ni 4e at 0.0854; O_ap 2a at 0.0000; F_out 4e at 0.2052; O_eq 8g at 0.0890), matching SrTiO3(001) to −0.20% and LSAT to −1.15%.

![Anion site ordering, fluorination enthalpy, and frozen Amam tilt stiffness of LaBa2Ni2O5F2](results/phase10_anion_order_tilt_topotactic.png)

| Quantity | Reference / Mode | Value |
|---|---|---|
| Inner Ni–F–Ni swap | vs outer F2 (55 / 75 Ry, ortho-atomic) | +0.811 / +0.809 eV/f.u. |
| Equatorial NiO2 swap | vs outer F2 (55 Ry, ortho-atomic) | +0.835 eV/f.u. |
| Frozen *Amam* tilt (176.3° / 172.6°) | 24-atom, 50 Ry PBE+U vs 180.0° | +1.32 / +4.04 meV/atom |
| LaBa2Ni2O6 precursor | ΔE_dec vs 2 BaO + NiO + LaNiO3 | −86.5 meV/atom (E_hull = 0) |
| Fluorination ΔH | LaBa2Ni2O6 + CuF2 → LaBa2Ni2O5F2 + CuO | −1.82 eV/f.u. (−176 kJ/mol) |
| LaBa2Ni2O5F2 E_hull (27-phase set) | vs BaF2 + BaO + NiO + LaNiO3 (primary binary/ternary set) | 15.0 meV/atom |
| LaBa2Ni2O5F2 E_hull (28-phase set) | incl. LaBa2Ni2O6 precursor | 54.6 meV/atom |

A dilute-limit Boltzmann estimate assuming ΔG ≈ ΔE gives an equilibrium inner-site fluorine fraction of order 10⁻⁸–10⁻⁷ at 523 K (250 °C). Along the frozen 24-atom *Amam* tilt mode (180.0°, 176.3°, 172.6°), total energy rises monotonically (+1.32 and +4.04 meV/atom) while the effective secant curvature 2ΔE/(Δθ)² decreases from 0.191 to 0.146 meV/atom/deg² (non-parabolic softening at larger amplitude). Full Brillouin-zone phonon dispersion calculations remain required to verify complete dynamical stability.

### 3.2 Cutoff Convergence, Hubbard-U Sensitivity, and Family Trends

| Setting (LaBa2Ni2O5F2, ortho-atomic, 6×6×2) | \|m_Ni\| (μ_B) | ΔE_⊥ (meV/bridge) | ΔE_{in-out} (eV/f.u.) |
|---|---|---|---|
| 55 Ry, U_Ni = 3.0 eV | 1.49 | +216.90 | +0.883 |
| 55 Ry, U_Ni = 4.0 eV | 1.60 | +152.15 | +0.811 |
| 75 Ry, U_Ni = 4.0 eV | 1.60 | +152.16 | +0.809 |
| 55 Ry, U_Ni = 5.0 eV | 1.71 | +97.76 | — |

Raising the cutoff from 55 to 75 Ry changes ΔE_⊥ by 0.01 meV/bridge and ΔE_{in-out} by 0.002 eV/f.u., while U_Ni = 3 → 5 eV follows superexchange scaling (216.9 → 152.2 → 97.8 meV/bridge). Using non-orthogonalized atomic projectors at U = 4.0 eV yields +250.3 meV/bridge for LaBa2Ni2O5F2 vs +52.3 (0 GPa) and +98.4 meV/bridge (20 GPa) for La3Ni2O7, with ΔE_∥ = −63.4 meV/bond (|ΔE_⊥/ΔE_∥| = 3.95 times as large as in-plane coupling).

![Chemical trends across ambient-pressure bilayer and trilayer nickelate oxyfluorides](results/phase10_oxyfluoride_family_design_law.png)

Under consistent ortho-atomic projectors (U_Ni = 4.0 eV):
1. **Spacer-cation size trend:** Larger Ba²⁺ expands *a* (3.875 → 3.893 → 3.913 Å) and shortens d(Ni–O_ap) (1.981 → 1.971 → 1.958 Å), raising ΔE_⊥ monotonically from +123.2 (LaSr2Ni2O5F2) to +132.9 (LaBaSrNi2O5F2) to +152.2 meV/bridge (LaBa2Ni2O5F2). YBa2Ni2O5F2 softens in 10 ps 300 K MACE-MP-0 MD (RMSD 0.378 Å vs 0.219 Å for LaBa2Ni2O5F2).
2. **Explicit ordered doped supercell:** A 24-atom ordered La3Ba3Ni4O10F4 (*y* = 0.50) supercell at 50 Ry PBE+U converges to a non-integer net moment (−0.28 μ_B, |m_Ni| = 1.69 μ_B) with ΔE_⊥ = +199.4 meV/bridge (direct DOS/band verification of metallicity remains to be computed).
3. **Bilayer vs trilayer magnetism:** The trilayer La2Ba2Ni3O8F2 (E_hull = 19.5 meV/atom, d = 1.927 Å) flips to ferromagnetic interlayer exchange (ΔE_⊥ = −47.6 meV/bridge).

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

*Asterisks denote runs where the α_S = 0.985 Stoner safeguard was active at U = 2.6 eV. Uncapped runs at U = 1.4 and 1.8 eV confirm genuine d_{x^2-y^2} dominance.*

---

## 4. Discussion, Limitations, and Conclusion

Two-dimensional single-site FLEX does not yield quantitative experimental T_c values in Kelvin (all λ remain below 1 at 100 K) and omits vertex corrections, Mott/pseudogap correlations, and cation-disorder scattering. Convergence sweeps show significant model uncertainty: at n_k = 24, LaBa2Ni2O5F2 (0.59) sits slightly below 20 GPa La3Ni2O7 (0.61), La_{1.7}Ba_{1.3}Ni2O5F2 (0.68, Stoner-capped) exceeds it by 13%, La3Ni2O7 drifts with n_ω (64 → 256), and the 200 K (n_ω = 64) run at *y* = 0.7 did not converge within 65 iterations. Furthermore, at *y* = 0.7 (Ni^{2.15+}, d^{7.85}), Hund's coupling could stabilize a high-spin S = 1 Mott or SDW insulator if it overcomes the interlayer d_{z^2} dimer singlet. Moreover, the 29-phase pool is an enumerated competing set rather than an exhaustive five-element global convex hull, and full-BZ phonon calculations remain to be performed.

Within these stated limits, our PBE+U, MACE-MP-0 MD, and four-orbital FLEX results identify La_{1+y}Ba_{2-y}Ni2O5F2 as a plausible ambient-pressure bilayer oxyfluoride candidate combining strong outer-apical fluorine ordering (+0.81 eV/f.u.), positive frozen *Amam* tilt stiffness, large interlayer AFM exchange (+152 to +199 meV/bridge), a thermodynamically favorable candidate fluorination reaction from LaBa2Ni2O6, and a FLEX pairing strength comparable to pressurized La3Ni2O7 within model uncertainty.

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
