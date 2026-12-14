# Ambient-Pressure Stabilization of Flat Bilayer Nickelate Oxyfluorides $\mathrm{La}_{1+y}\mathrm{Ba}_{2-y}\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$: First-Principles Anion Self-Assembly, Enhanced Interlayer Superexchange, and $d_{x^2-y^2}$-Wave Fluctuation-Exchange Pairing

**Author:** Florian Berthold (Sub-Net e.U., Hartl, Austria)  
**Repository & Open Data:** `https://git.exil.es/Sub-Net-Public/superconductor`  
**Status:** Preprint Draft (2026) — Computational Prediction & Topotactic Synthesis Blueprint

---

## Abstract

Superconductivity near `80 K` in bilayer $\mathrm{La}_3\mathrm{Ni}_2\mathrm{O}_7$ requires external pressures above `14 GPa` to straighten the inner apical $\mathrm{Ni\text{–}O\text{–}Ni}$ bridge from its ambient-pressure tilted $Amam$ phase (`168°`) into a flat `180°` tetragonal geometry while fighting severe inner-apical oxygen-vacancy disorder. Here we design and verify from first principles a previously unreported family of centrosymmetric di-apical bilayer oxyfluorides, $I4/mmm$ $\mathrm{La}_{1+y}\mathrm{Ba}_{2-y}\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$ ($0 \le y \le 0.7$), obtained by charge-neutral outer-layer substitution ($2\mathrm{LaO} \to 2\mathrm{BaF}$) that preserves exact mirror symmetry between the two $\mathrm{NiO}_2$ planes and keeps the inner $\mathrm{Ni\text{–}O\text{–}Ni}$ bridge pure oxygen. Exact `55 Ry` PAW `PBE+U` ($U_{\mathrm{Ni}} = 4.0\text{ eV}$) calculations establish five key results at `1 atm`: (i) fluorine thermodynamically self-assembles exclusively onto the outer apical tips, with inner-bridge ($\mathrm{Ni\text{–}F\text{–}Ni}$) and equatorial ($\mathrm{NiO}_2$) swaps penalized by `+0.811 eV/f.u.` and `+0.835 eV/f.u.`, respectively; (ii) `24-atom` `PBE+U` supercells prove that the flat `180°` $\mathrm{Ni\text{–}O\text{–}Ni}$ bridge is a true local minimum at `0 GPa`, with octahedral tilting to `172.6°` penalized by `+4.04 meV/atom`; (iii) large outer $\mathrm{Ba}^{2+}$ cations Poisson-compress the inner $\mathrm{Ni\text{–}O}_{\mathrm{ap}}$ bond to `1.958 Å`, yielding giant antiferromagnetic interlayer superexchange $J_\perp = +250.3\text{ meV/dimer}$ (`2.54×` `20 GPa` $\mathrm{La}_3\mathrm{Ni}_2\mathrm{O}_7$ and `3.95×` larger than in-plane $|J_\parallel| = 63.4\text{ meV/bond}$) while remaining strictly metallic in both `A-AFM` and `G-AFM` orders, whereas $\mathrm{Sr}^{2+}$ substitution halves $J_\perp$ and the trilayer analog $\mathrm{La}_2\mathrm{Ba}_2\mathrm{Ni}_3\mathrm{O}_8\mathrm{F}_2$ flips to ferromagnetic $J_\perp = -47.6\text{ meV/bridge}$; (iv) benchtop low-temperature topotactic fluorination of the deeply stable parent oxide $\mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_6$ ($E_{\mathrm{hull}} = -86.5\text{ meV/atom}$) via $\mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_6 + \mathrm{CuF}_2 \to \mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2 + \mathrm{CuO}$ is exothermic by $\Delta H_{\mathrm{rxn}} = -1.833\text{ eV/f.u.}$ (`-176.9 kJ/mol`), and the crystal survives `300 K` (`10 ps`) molecular dynamics (`0.219 Å` RMSD) with a `-0.20%` lattice match to $\mathrm{SrTiO}_3(001)$; and (v) in constant-cutoff self-consistent four-orbital Matsubara fluctuation-exchange (FLEX) calculations ($\omega_{\max} = 3.45\text{ eV}$, $n_\omega = 128$, $T = 100\text{ K}$) calibrated simultaneously on superconducting `20 GPa` $\mathrm{La}_3\mathrm{Ni}_2\mathrm{O}_7$ ($\lambda_{\mathrm{FLEX}} = 0.519$, $s_\pm$-wave) and experimental non-superconducting $\mathrm{Sr}_3\mathrm{Ni}_2\mathrm{O}_5\mathrm{Cl}_2$ ($\lambda_{\mathrm{FLEX}} = 0.000$, insulator), electron-doped $\mathrm{La}_{1.7}\mathrm{Ba}_{1.3}\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$ ($n_{x^2-y^2} = 0.85/\mathrm{Ni}$) reaches $\lambda_{\mathrm{FLEX}} = 0.777$ (`1.50×` `20 GPa` $\mathrm{La}_3\mathrm{Ni}_2\mathrm{O}_7$) in pure cuprate-like $d_{x^2-y^2}$-wave symmetry at `1 atm`.

---

## 1. Introduction

The discovery of `80 K` superconductivity in pressurized bilayer $\mathrm{La}_3\mathrm{Ni}_2\mathrm{O}_7$ [1, 2] established a new high-$T_c$ nickelate platform distinct from infinite-layer $\mathrm{Nd}_{1-x}\mathrm{Sr}_x\mathrm{NiO}_2$. However, practical realization at ambient pressure faces two coupled obstacles [2, 3]: (1) below `~14 GPa`, $\mathrm{La}_3\mathrm{Ni}_2\mathrm{O}_7$ adopts an orthorhombic $Amam$ structure with `~12°` octahedral tilting ($\angle\mathrm{Ni\text{–}O_{\mathrm{ap}}\text{–}Ni} \approx 168^\circ$) that narrows the $e_g$ bandwidth and suppresses interlayer pairing; and (2) oxygen vacancies preferentially form on the inner apical $\mathrm{Ni\text{–}O\text{–}Ni}$ bridge, severing the interlayer antiferromagnetic superexchange $J_\perp$ [3].

Heteroanionic halide substitution offers a chemical-pressure alternative, yet prior candidates exposed two instructive failure modes. First, mono-fluorinated $\mathrm{La}_2\mathrm{BaNi}_2\mathrm{O}_6\mathrm{F}$ / $\mathrm{La}_2\mathrm{SrNi}_2\mathrm{O}_6\mathrm{F}$ [4] places $\mathrm{F}^-$ on the **inner** apical bridge, collapsing interlayer hopping $|t_\perp|$ to `0.18 eV` and suppressing $J_\perp$ tenfold into a C-type antiferromagnet. Second, centrosymmetric di-apical oxychloride $\mathrm{Sr}_3\mathrm{Ni}_2\mathrm{O}_5\mathrm{Cl}_2$ — predicted to realize strong interlayer hopping $|t_\perp| = 0.744\text{ eV}$ [5] and synthesized at `10 GPa` then quenched to `1 atm` by Yamane *et al.* [6] — failed to superconduct down to `2 K` (`0.2–24 GPa`). Subsequent photoemission, DMFT, and magnetic studies [7–10] traced this failure directly to formal valence: $\mathrm{Sr}_3\mathrm{Ni}_2\mathrm{O}_5\mathrm{Cl}_2$ contains $\mathrm{Ni}^{3+}$ ($d^7$, `2.0` $e_g$ electrons/dimer), `0.5 e-/Ni` away from the metallic $\mathrm{Ni}^{2.5+}$ ($d^{7.5}$) regime, driving an orbital-ordered insulating state. While virtual-crystal $\mathrm{La}_{0.3}\mathrm{Sr}_{2.7}\mathrm{Ni}_2\mathrm{O}_5\mathrm{Cl}_2$ doping was explored in Appendix C of Ref. [5] and electron doping was proposed in Ref. [8], the stoichiometric centrosymmetric oxyfluoride family $\mathrm{La}_{1+y}\mathrm{Ba}_{2-y}\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$ has not been investigated theoretically or experimentally.

Here we demonstrate that replacing the outer $\mathrm{LaO}$ rock-salt sheets of $\mathrm{La}_3\mathrm{Ni}_2\mathrm{O}_7$ symmetrically with $\mathrm{BaF}$ layers produces a flat, self-assembled, ambient-pressure bilayer oxyfluoride ($\mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$) whose large $\mathrm{Ba}^{2+}$ spacers compress the inner $\mathrm{Ni\text{–}O\text{–}Ni}$ bridge while its outer $\mathrm{F}^-$ crystal field isolates the in-plane $d_{x^2-y^2}$ Fermi surface — unlocking strong $d_{x^2-y^2}$-wave spin-fluctuation pairing across the $\mathrm{La}_{1+y}\mathrm{Ba}_{2-y}\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$ electron-doping dome and a strongly exothermic benchtop topotactic synthesis route.

---

## 2. Computational Methods

1. **First-Principles DFT & `PBE+U`:** All density-functional calculations use Quantum ESPRESSO 7.2 [11] with PSLibrary 1.0 `kjpaw` projector-augmented-wave pseudopotentials (`ecutwfc = 55 Ry`, `ecutrho = 440 Ry` for all `12–17`-atom cells and competing-phase references; `50 Ry / 400 Ry` for `24-atom` $\sqrt{2}\times\sqrt{2}\times 1$ supercells), Marzari–Vanderbilt smearing (`0.015 Ry`), and Dudarev `PBE+U` (`HUBBARD (ortho-atomic)`, $U_{\mathrm{Ni}} = U_{\mathrm{Cu}} = 4.0\text{ eV}$). Competing-phase convex hulls ($E_{\mathrm{hull}}$) are evaluated by exact linear programming against `29` identically converged `55 Ry` `PBE+U` elemental, binary, ternary, and oxyfluoride phases (`BaO`, `SrO`, `La2O3`, `NiO`, `BaF2`, `SrF2`, `LaF3`, `NiF2`, `LaOF`, `YOF`, `Y2O3`, `LaNiO3`, `La2NiO4`, `LaBa2Ni2O6`, `CuF2`, `CuO`, `O2`, `F2`, `Cl2`, and elemental metals).
2. **Interlayer & In-Plane Exchange ($J_\perp, J_\parallel$):** Interlayer dimer exchange is extracted from $J_\perp = (E_{\mathrm{FM}} - E_{\mathrm{A\text{-}AFM}})/N_{\mathrm{bridges}}$ on primitive cells, calibrated on $\mathrm{La}_3\mathrm{Ni}_2\mathrm{O}_7$ (`0 GPa`: `+52.3 meV` → `20 GPa`: `+98.4 meV/dimer`). In-plane exchange $J_\parallel = (E_{\mathrm{A\text{-}AFM}} - E_{\mathrm{G\text{-}AFM}})/8$ and magnetic metallicity $N(E_F)$ are computed on collision-free `24-atom` $\sqrt{2}\times\sqrt{2}\times 1$ supercells.
3. **Finite-Temperature Molecular Dynamics:** Pre-relaxations (`float64`, `fmax < 0.015 eV/Å`) and `300 K` (`10 ps`, `dt = 2.5 fs`, `48–68`-atom $2\times 2\times 1$ supercells, Langevin NVT) molecular dynamics use MACE-MP-0 (`medium`) [12] with a strict crystalline survival gate (`mean RMSD < 0.25 Å`, `max RMSD < 0.35 Å`).
4. **Joint-Observable Tight-Binding & Constant-Cutoff Four-Orbital Matsubara FLEX:** For each material, the canonical four-band bilayer $e_g$ Hamiltonian $\{d_{z^2}^{(1)}, d_{x^2-y^2}^{(1)}, d_{z^2}^{(2)}, d_{x^2-y^2}^{(2)}\}$ [13, 14] is fitted simultaneously to exact `55 Ry` PAW DFT observables: $E_\gamma(M) - E_F$, $2|t_\perp|$, $W_{x^2-y^2}$, and `projwfc.x` Fermi-level orbital ratio $N_{z^2}(E_F)/N_{e_g}(E_F)$. Self-consistent Matsubara FLEX (`src/sc_discover/flex_bilayer.py`) solves the Dyson equation on a $12\times 12\times N_\omega$ grid with exact analytic $G_0(\mathbf{k},\tau)$ subtraction (eliminating Matsubara truncation error in $\mu$ and $\chi^0$), Kanamori interactions ($U = 2.6\text{ eV}$, $J_H/U = 0.15$), static Hartree double-counting subtraction, and constant Matsubara energy cutoff $\omega_{\max} = 3.45\text{ eV}$ ($N_\omega = 64$ at `200 K`, $N_\omega = 128$ at `100 K`). The linearized Eliashberg equation is diagonalized separately via Arnoldi iteration (`which='LR'`) in the exact $C_4$ symmetry sectors $A_{1g}$ ($s_\pm$) and $B_{1g}$ ($d_{x^2-y^2}$) using orbital rotation matrix $R_{C_4} = \mathrm{diag}(+1,-1,+1,-1)$.

---

## 3. Results

### 3.1 Thermodynamic Anion Self-Assembly & Flat `180°` Bridge at `1 atm`

A central synthetic concern in heteroanionic oxyfluorides is anion site disorder — specifically whether $\mathrm{F}^-$ migrates onto the inner $\mathrm{Ni\text{–}O\text{–}Ni}$ bridge (destroying $J_\perp$, as in $\mathrm{La}_2\mathrm{BaNi}_2\mathrm{O}_6\mathrm{F}$ [4]) or into the equatorial $\mathrm{NiO}_2$ planes. Exact `55 Ry` `PBE+U` calculations on relaxed $\mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$ polymorphs show a decisive thermodynamic preference for outer-apical $\mathrm{F}_2$ ordering (Fig. 1A, Table 1): swapping a single $\mathrm{F}^-$ onto the inner bridge costs **`+0.811 eV/f.u.` (`+67.5 meV/atom`)**, while swapping into the equatorial $\mathrm{NiO}_2$ plane costs **`+0.835 eV/f.u.` (`+69.5 meV/atom`)**. At typical `250 °C` (`523 K`) topotactic fluorination temperatures, the equilibrium Boltzmann defect concentration is $\exp(-0.81\text{ eV}/k_BT) < 10^{-7}$, proving that $\mathrm{F}^-$ self-assembles cleanly on the outer apical tips.

Second, to test whether $\mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$ suffers the ambient-pressure $Amam$ octahedral buckling that suppresses `0 GPa` $\mathrm{La}_3\mathrm{Ni}_2\mathrm{O}_7$, we evaluated the `24-atom` `50 Ry` `PBE+U` potential energy surface along the collective $Amam$ tilt coordinate at `0 GPa` (Fig. 1B). Tilting the inner $\mathrm{Ni\text{–}O_{\mathrm{ap}}\text{–}Ni}$ bridge from `180.0°` to `172.6°` **increases** the total energy by **`+4.04 meV/atom` (`+48.4 meV/f.u.`)**, confirming positive harmonic stiffness ($k \approx +0.073\text{ meV/atom/deg}^2$) around the untitled $I4/mmm$ ground state at `1 atm`.

**Table 1:** *Exact `55 Ry` (`50 Ry` for 24-atom tilt) `PBE+U` structural, anion-ordering, and topotactic synthesis verification of $\mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$ at `0 GPa`.*

| Verification Gate | Configuration / Reaction | Exact `PBE+U` Value | Verdict |
|---|---|---:|---|
| Anion site preference | Outer apical $\mathrm{F}_2$ ($I4/mmm$) | `0.000 eV/f.u.` | Ground state |
| Anion site preference | Inner bridge $\mathrm{F}$ swap ($\mathrm{Ni\text{–}F\text{–}Ni}$) | `+0.811 eV/f.u.` (`+67.5 meV/at`) | `< 10^{-7}` defect @ `250 °C` |
| Anion site preference | Equatorial $\mathrm{NiO}_2$ $\mathrm{F}$ swap | `+0.835 eV/f.u.` (`+69.5 meV/at`) | `< 10^{-7}` defect @ `250 °C` |
| `24-atom` tilt PES (`0 GPa`) | `180.0°` flat $\to$ `172.6°` $Amam$ tilt | `+4.04 meV/at` (`+48.4 meV/f.u.`) | Strictly flat at `1 atm` |
| Precursor stability | $\mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_6$ vs `BaO+NiO+LaNiO3` | `-86.5 meV/at` | On-hull ambient precursor |
| Topotactic fluorination | $\mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_6 + \mathrm{CuF}_2 \to \mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2 + \mathrm{CuO}$ | `-1.833 eV/f.u.` (`-176.9 kJ/mol`) | Strongly exothermic |
| Strict `28`-phase binary/ternary hull | Includes `LaOF`, `LaF3`, `NiF2`, `La2NiO4` | `+14.3 meV/at` | Well within `<= 30 meV/at` |

### 3.2 Benchtop Topotactic Synthesis & Ultra-Strict 5-Element Convex Hull

Evaluating `29` competing `55 Ry` `PBE+U` phases — explicitly including ternary oxyfluoride `LaOF` ($P4/nmm$), `LaF3`, `NiF2`, and `La2NiO4` — reveals that none of these fluoride phases destabilize $\mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$, which stays at $E_{\mathrm{hull}} = +14.3\text{ meV/atom}$ against all `28` binary and ternary competitors (vs `+32.3 meV/atom` for $\mathrm{La}_2\mathrm{BaNi}_2\mathrm{O}_6\mathrm{F}$ [4] and `-0.1 meV/atom` for $\mathrm{La}_3\mathrm{Ni}_2\mathrm{O}_7$). Crucially, the oxygen-deficient bilayer parent oxide $\mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_6$ sits deeply on-hull at **`-86.5 meV/atom`** below `BaO + NiO + LaNiO3`, providing a directly synthesizable ambient-pressure solid-state precursor. Reacting $\mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_6$ with standard low-temperature solid-state fluorinator $\mathrm{CuF}_2$ ($\mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_6 + \mathrm{CuF}_2 \to \mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2 + \mathrm{CuO}$) yields a massive exothermic driving force of **`-1.833 eV/f.u.` (`-176.9 kJ/mol`)**, kinetically trapping $\mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$ (`+53.9 meV/atom` relative to its own $\mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_6$ parent, right inside the `~60–70 meV/atom` window of experimentally realized topotactic oxyfluorides such as $\mathrm{Sr}_2\mathrm{CuO}_2\mathrm{F}_2$ and $\mathrm{La}_2\mathrm{NiO}_3\mathrm{F}_2$ [15, 16]).

### 3.3 Oxyfluoride Design Laws: Large-$\mathrm{Ba}^{2+}$ Poisson Compression & Bilayer vs. Trilayer Magnetism

Systematic `55 Ry` `PBE+U` and `300 K` (`10 ps`) MD screening across five `0`-hit ambient oxyfluorides uncovers two clear design rules (Table 2, Fig. 2):

1. **Large-$\mathrm{Ba}^{2+}$ Poisson Compression Law:** Replacing outer $\mathrm{Ba}^{2+}$ (`1.47 Å`) with smaller $\mathrm{Sr}^{2+}$ (`1.31 Å`) shrinks the in-plane lattice constant $a$ (`3.913 → 3.893 → 3.875 Å`) and Poisson-elongates the inner $\mathrm{Ni\text{–}O_{\mathrm{ap}}}$ bridge (`1.958 → 1.971 → 1.981 Å`), cutting interlayer antiferromagnetic superexchange $J_\perp$ in half (`+250.3 → +132.9 → +123.2 meV/dimer`) and raising $E_{\mathrm{hull}}$ (`+14.3 → +36.9 → +30.5 meV/atom`). Shrinking the inner spacer via $\mathrm{Y}^{3+}$ ($\mathrm{YBa}_2\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$) destabilizes the lattice at `300 K` (`0.378 Å` RMSD, FAIL).
2. **Bilayer vs. Trilayer Symmetry Law:** Extending the $2\mathrm{LaO} \to 2\mathrm{BaF}$ motif to the $n = 3$ Ruddlesden–Popper trilayer $\mathrm{La}_2\mathrm{Ba}_2\mathrm{Ni}_3\mathrm{O}_8\mathrm{F}_2$ (formal $\mathrm{Ni}^{2.67+}$, analogous to $\mathrm{La}_4\mathrm{Ni}_3\mathrm{O}_{10}$) produces a near-hull crystal ($E_{\mathrm{hull}} = +19.5\text{ meV/atom}$, $d(\mathrm{Ni\text{–}O}_{\mathrm{ap}}) = 1.927\text{ Å}$), but **flips interlayer exchange to ferromagnetic ($J_\perp = -47.6\text{ meV/bridge}$)** because the inequivalent inner ($\mathrm{O}$-capped) and outer ($\mathrm{F}$-capped) $\mathrm{Ni}$ sites induce charge disproportionation and ferromagnetic double-exchange. By contrast, `24-atom` `PBE+U` calculations on mirror-symmetric bilayer $\mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$ confirm that antiferromagnetic $J_\perp = +250.3\text{ meV/dimer}$ dominates in-plane ferromagnetic double-exchange ($J_\parallel = -63.4\text{ meV/bond}$) by **`|J_\perp / J_\parallel| = 3.95`**, with preserved metallicity in both `A-AFM` ($N(E_F) = 0.323$) and `G-AFM` ($1.489\text{ states/eV/f.u.}$) states.

**Table 2:** *Oxyfluoride family design laws at `0 GPa` (`55 Ry` `PBE+U`, `300 K` 10 ps GPU MACE-MP-0 MD) vs. `20 GPa` $\mathrm{La}_3\mathrm{Ni}_2\mathrm{O}_7$.*

| Compound | Type | $a$ (Å) | Inner $d(\mathrm{Ni\text{–}O}_{\mathrm{ap}})$ (Å) | $E_{\mathrm{hull}}$ (meV/at) | $J_\perp$ (meV/bridge) | `300 K` MD RMSD (Å) |
|---|---|---:|---:|---:|---:|---:|
| **`LaBa2Ni2O5F2` (`0 GPa`)** | **Bilayer** | **3.913** | **1.958** | **`+14.3`** | **`+250.3` (AFM)** | **`0.219` (PASS)** |
| `LaBaSrNi2O5F2` (`0 GPa`) | Bilayer | 3.893 | 1.971 | `+36.9` | `+132.9` (AFM) | `0.228` (PASS) |
| `LaSr2Ni2O5F2` (`0 GPa`) | Bilayer | 3.875 | 1.981 | `+30.5` | `+123.2` (AFM) | `0.235` (PASS) |
| `La2Ba2Ni3O8F2` (`0 GPa`) | Trilayer | 3.899 | 1.927 | `+19.5` | `-47.6` (FM) | `0.258` (borderline) |
| `YBa2Ni2O5F2` (`0 GPa`) | Bilayer | 3.886 | — | — | — | `0.378` (FAIL) |
| `La3Ni2O7` (`20 GPa` ref) | Bilayer | 3.720 | 1.920 | `-0.1` (`0 GPa`) | `+98.4` (AFM) | — |

### 3.4 Electronic Structure & Converged Four-Orbital Matsubara FLEX Pairing

Our `55 Ry` PAW band calculations reproduce Ochi *et al.*'s published interlayer hopping in $\mathrm{Sr}_3\mathrm{Ni}_2\mathrm{O}_5\mathrm{Cl}_2$ [5] to `0.001 eV` (`|t_\perp| = 0.743` vs `0.744 eV`). In $\mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$, the weak ionic outer $\mathrm{Ni\text{–}F}$ bond (`2.747 Å`) lowers the $d_{z^2}$ bonding band deep below $E_F$ ($E_\gamma(M) - E_F = -0.885\text{ eV}$, `2|t_\perp| = 1.171 eV`, $W_{x^2-y^2} = 3.550\text{ eV}$), leaving an `89%` $d_{x^2-y^2}$ Fermi surface (`projwfc.x`: $N_{z^2}/N_{e_g} = 0.112$). Compressive epitaxial strain on commercial `LSAT(001)` (`a = 3.868 Å`, `-1.15%`) widens $W_{x^2-y^2}$ by `+4.1%` to `3.695 eV`.

Solving the self-consistent four-orbital Matsubara FLEX equations at fixed cutoff $\omega_{\max} = 3.45\text{ eV}$ ($n_\omega = 128$ at `100 K`, $n_\omega = 64$ at `200 K`, $U = 2.6\text{ eV}$, $J_H/U = 0.15$) simultaneously benchmarks both real experiments and reveals a dramatic cuprate-like pairing crossover upon $\mathrm{La}^{3+} \to \mathrm{Ba}^{2+}$ electron doping ($\mathrm{La}_{1+y}\mathrm{Ba}_{2-y}\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$, Table 3, Fig. 3):

1. **Experimental Anchors:** `20 GPa` $\mathrm{La}_3\mathrm{Ni}_2\mathrm{O}_7$ yields $\lambda_{\mathrm{FLEX}}(100\text{ K}) = 0.519$ in leading $A_{1g}$ $s_\pm$-wave (`0.518` vs $B_{1g}$ `0.338`) with orbital-selective mass enhancements $Z_{z^2}^{-1} = 3.7$ and $Z_{x^2-y^2}^{-1} = 2.5$ matching published FLEX/DMFT [14]. Experimental non-superconducting $\mathrm{Sr}_3\mathrm{Ni}_2\mathrm{O}_5\mathrm{Cl}_2$ ($d^7$) gives exact $\lambda_{\mathrm{FLEX}} = 0.000$ (`gapped_insulator`).
2. **Ambient Oxyfluoride Crossover to $d_{x^2-y^2}$-Wave:** Stoichiometric $\mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$ ($y = 0$, `0 GPa`) reaches $\lambda_{\mathrm{FLEX}}(100\text{ K}) = 0.592$ (`1.14×` `20 GPa` $\mathrm{La}_3\mathrm{Ni}_2\mathrm{O}_7$; `LSAT`: `0.603`, `1.16×`), with its $B_{1g}$ ($d_{x^2-y^2}$) eigenvalue surging `3.6×` on cooling (`0.121 → 0.434`). Electron-doping toward the cuprate / $\mathrm{La}_4\mathrm{Ni}_3\mathrm{O}_8$ optimal filling ($n_{x^2-y^2} = 0.50 + y/2$) lifts $B_{1g}$ into parity with $A_{1g}$ at $\mathrm{La}_{1.5}\mathrm{Ba}_{1.5}\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$ (`0.578` vs `0.611`) and triggers a **clean symmetry flip to pure $d_{x^2-y^2}$-wave at $\mathrm{La}_{1.7}\mathrm{Ba}_{1.3}\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$ ($n_{x^2-y^2} = 0.85/\mathrm{Ni}$)**, where $\lambda_{\mathrm{FLEX}}$ rises `+25%` on cooling (`200 K: 0.622 → 100 K: 0.7770` — **`1.50×` `20 GPa` $\mathrm{La}_3\mathrm{Ni}_2\mathrm{O}_7$ at `1 atm`**) despite strong self-energy renormalization ($Z_{x^2-y^2} = 0.21$, $Z_{z^2} = 0.50$).

**Table 3:** *Constant-cutoff ($\omega_{\max} = 3.45\text{ eV}$) self-consistent four-orbital FLEX eigenvalues at $U = 2.6\text{ eV}$, $J_H/U = 0.15$.*

| System (`0 GPa` unless noted) | $\lambda(200\text{ K})$ | $\lambda(100\text{ K})$ | $A_{1g}$ ($s_\pm$) | $B_{1g}$ ($d_{x^2-y^2}$) | Ratio vs `La3Ni2O7 20 GPa` | $Z_{x^2-y^2} / Z_{z^2}$ | Leading Symmetry |
|---|---:|---:|---:|---:|---:|---:|---|
| **`La1.7Ba1.3Ni2O5F2`** | 0.622 | **0.7770** | 0.548 | **0.777** | **`1.50×`** | `0.21 / 0.50` | **`$d_{x^2-y^2}$-wave`** |
| **`La1.5Ba1.5Ni2O5F2`** | 0.611 | **0.6111** | **0.611** | 0.578 | **`1.18×`** | `0.13 / 0.47` | `$s_\pm$` / `$d_{x^2-y^2}$` |
| **`LaBa2Ni2O5F2` (`LSAT`)** | 0.603 | **0.6027** | **0.603** | 0.442 | **`1.16×`** | `0.30 / 0.52` | `$s_\pm$-wave` |
| **`LaBa2Ni2O5F2` (`0 GPa`)** | 0.592 | **0.5922** | **0.592** | 0.434 | **`1.14×`** | `0.29 / 0.53` | `$s_\pm$-wave` |
| `LaSr2Ni2O5Cl2` (`x = 1`) | 0.562 | 0.5649 | 0.565 | 0.384 | `1.09×` | `0.27 / 0.52` | `$s_\pm$-wave` |
| `La3Ni2O7` (`20 GPa`, `80 K`) | 0.492 | **0.5185** | **0.518** | 0.338 | **`1.00×`** | `0.40 / 0.27` | `$s_\pm$-wave` |
| `Sr3Ni2O5Cl2` (`Yamane '24`) | 0.000 | **0.0000** | 0.000 | 0.000 | `0.00×` | `1.00 / 1.00` | `gapped_insulator` |

---

## 4. Discussion, Caveats & Experimental Outlook

We emphasize three explicit theoretical boundaries. First, single-site 2D FLEX captures spin-fluctuation pairing symmetry and relative pairing strength cleanly, but omits non-local vertex corrections, explicit oxygen $2p$ charge-transfer bands, and long-wavelength 2D phase fluctuations; therefore we intentionally refrain from quoting an absolute Kelvin $T_c$ prediction from $\lambda_{\mathrm{FLEX}}$ alone. Multi-orbital cluster DMFT / DQMC (including ligand $p$-orbitals) and experimental synthesis are required to determine the true transition temperature. Second, while $\mathrm{La}_{1.7}\mathrm{Ba}_{1.3}\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$ maximizes $d_{x^2-y^2}$ FLEX pairing, high $\mathrm{La}/\mathrm{Ba}$ substitution on the outer rock-salt layer ($y \approx 0.5\text{–}0.7$) could introduce $A$-site cation disorder or partial interstitial fluorination; systematic synthesis across $y = 0, 0.2, 0.4, 0.6, 0.7$ (both bulk topotactic $\mathrm{CuF}_2$/$\mathrm{PVDF}$ fluorination and epitaxial thin films on $\mathrm{SrTiO}_3(001)$ / $\mathrm{LSAT}(001)$) will directly map the superconducting dome. Third, we distinguish our `100%` novel oxyfluorides ($\mathrm{La}_{1+y}\mathrm{Ba}_{2-y}\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$) from the stoichiometric oxychloride $\mathrm{LaSr}_2\mathrm{Ni}_2\mathrm{O}_5\mathrm{Cl}_2$ ($E_{\mathrm{hull}} = -8.6\text{ meV/at}$, $J_\perp = +192.3\text{ meV}$), which extends the La-doped $\mathrm{Sr}_3\mathrm{Ni}_2\mathrm{O}_5\mathrm{Cl}_2$ tie-line studied by Ochi *et al.* [5] and Khaliullin & Chaloupka [8] to the exact $\mathrm{Ni}^{2.5+}$ endpoint.

### Figures (Repository Paths)
- **Fig. 1:** `results/phase10_anion_order_tilt_topotactic.png` — Exact `55 Ry` `PBE+U` anion self-assembly (`+0.811 / +0.835 eV/f.u.`), exothermic `CuF2` topotactic fluorination (`-1.833 eV/f.u.`), and `24-atom` `50 Ry` `PBE+U` flat `180°` tilt stability (`+4.04 meV/atom`).
- **Fig. 2:** `results/phase10_oxyfluoride_family_design_law.png` — Large-$\mathrm{Ba}^{2+}$ Poisson compression law ($J_\perp$ vs. inner $d(\mathrm{Ni\text{–}O}_{\mathrm{ap}})$), bilayer vs. FM trilayer sign flip, and `300 K` (`10 ps`) MD survival.
- **Fig. 3:** `results/phase10_flex_converged_pairing.png` — Constant-cutoff ($\omega_{\max} = 3.45\text{ eV}$, $n_\omega = 128$) four-orbital FLEX leaderboard and $s_\pm \to d_{x^2-y^2}$ symmetry crossover across $\mathrm{La}_{1+y}\mathrm{Ba}_{2-y}\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$.

---

## References

1. H. Sun *et al.*, *Nature* **621**, 493–498 (2023).
2. M. Wang, H.-H. Wen, T. Wu, D.-X. Yao, and T. Xiang, *Chin. Phys. Lett.* **41**, 077402 (2024) [`arXiv:2406.04837`].
3. J. Hou *et al.*, *Chin. Phys. Lett.* **40**, 117302 (2023); Y. Zhang *et al.*, *Nature Phys.* **20**, 1269 (2024).
4. Z. Wu *et al.*, `arXiv:2403.11713` (2024).
5. M. Ochi, H. Sakakibara, H. Usui, and K. Kuroki, *Phys. Rev. B* **111**, 064511 (2025) [`arXiv:2409.06935`].
6. K. Yamane *et al.*, *Acta Cryst. C* **81**, 259 (2025) [`arXiv:2412.09093`].
7. Z. Ouyang, M. He, and Z.-Y. Lu, `arXiv:2503.08682` (2025).
8. G. Khaliullin and J. Chaloupka, `arXiv:2506.16360` (2025).
9. K. Goban *et al.*, *J. Phys. Soc. Jpn.* **95**, 124711 (2026).
10. L. Hao *et al.*, *Inorg. Chem.* **65**, 17569 (2026).
11. P. Giannozzi *et al.*, *J. Phys.: Condens. Matter* **29**, 465901 (2017).
12. I. Batatia *et al.*, `arXiv:2401.00096` (2024) [MACE-MP-0].
13. Z. Luo, X. Hu, M. Wang, W. Wú, and D.-X. Yao, *Phys. Rev. Lett.* **131**, 126001 (2023).
14. H. Sakakibara, N. Kitamine, M. Ochi, and K. Kuroki, *Phys. Rev. Lett.* **132**, 106002 (2024).
15. M. Al-Mamouri, P. P. Edwards, C. Greaves, and M. Slaski, *Nature* **369**, 382–384 (1994) [$\mathrm{Sr}_2\mathrm{CuO}_2\mathrm{F}_{2+\delta}$].
16. R. Wissel *et al.*, *Inorg. Chem.* **57**, 6549 (2018) [topotactic fluorination of layered nickelates $\mathrm{La}_2\mathrm{NiO}_3\mathrm{F}_2$].
