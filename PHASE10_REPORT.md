# Phase 10 & Referee Audit Report: Bilayer Nickelate Oxyfluorides La_{1+y}Ba_{2-y}Ni2O5F2

## Executive Summary

Phase 10 plus the follow-up DFT+U and FLEX referee convergence audit (`2.25 CU` total across Colab `T4` and `CPU_HIGHMEM`, `4,267.51 CU` remaining, `0` active Colab VMs, `25/25` `pytest` passing) evaluates the ambient-pressure centrosymmetric bilayer oxyfluoride family `La_{1+y}Ba_{2-y}Ni2O5F2` ($I4/mmm$).

**Defensible scientific conclusion:** `La_{1+y}Ba_{2-y}Ni2O5F2` is a plausible ambient-pressure bilayer nickelate candidate combining a strong energetic preference for outer-apical fluorine ordering (`+0.81 eV/f.u.`), positive frozen-$Amam$ tilt stiffness, large interlayer antiferromagnetic exchange (`+152.2` to `+199.4 meV/bridge` under consistent `ortho-atomic` projectors), a thermodynamically favorable candidate topotactic fluorination pathway from `LaBa2Ni2O6`, and a four-orbital FLEX pairing strength comparable to pressurized `La3Ni2O7 (20 GPa)` within substantial model uncertainty.

---

## 1. DFT+U Structural, Anion-Ordering, and Thermodynamic Checks

All Phase-10 and referee comparisons use Quantum ESPRESSO 7.2 PBE+U (`PSLibrary kjpaw`, `U_Ni = 4.0 eV`, `HUBBARD (ortho-atomic)` projectors, `55 Ry / 440 Ry` default, verified at `75 Ry / 600 Ry`, `6×6×2` k-mesh for 12-atom cells and `4×4×2` for 24-atom cells).

| Quantity | Reference / Setting | Value | Notes |
|---|---|---:|---|
| Inner `Ni–F–Ni` swap | vs outer `F2` (`55 / 75 Ry`, `U=4`) | `+0.811 / +0.809 eV/f.u.` | `+0.883 eV/f.u.` at `U=3 eV`; strongest structural result |
| Equatorial `NiO2` swap | vs outer `F2` (`55 Ry`, `U=4`) | `+0.835 eV/f.u.` | Dilute-limit Boltzmann fraction `~10^-8–10^-7` at `250 °C` ($\Delta G \approx \Delta E$) |
| Frozen `Amam` tilt (`176.3° / 172.6°`) | 24-atom, `50 Ry` vs `180.0°` | `+1.32 / +4.04 meV/atom` | Secant curvature `0.191 → 0.146 meV/atom/deg²` (non-parabolic); full-BZ phonons still needed |
| `LaBa2Ni2O6` precursor | $\Delta E_{\rm dec}$ vs `2 BaO + NiO + LaNiO3` | `-86.5 meV/atom` ($E_{\rm hull} = 0$) | Primary 27-phase set (`hull_lp_audit.json`) |
| Fluorination $\Delta H$ | `LaBa2Ni2O6 + CuF2 -> LaBa2Ni2O5F2 + CuO` | `-1.82 eV/f.u.` (`-176 kJ/mol`) | Thermodynamically favorable (`55 Ry` `ortho-atomic`); kinetic selectivity untested |
| `LaBa2Ni2O5F2` $E_{\rm hull}$ (27-phase set) | vs `BaF2 + BaO + NiO + LaNiO3` | `15.0 meV/atom` | Unchanged in FM `La2BaNiO5` (`0 / -25 meV/at`) sensitivity check; relaxed AFM quaternary hull pending |
| `LaBa2Ni2O5F2` $E_{\rm hull}$ (28-phase set) | incl. `LaBa2Ni2O6` precursor | `54.6 meV/atom` | Metastable topotactic window |

![Anion site ordering, fluorination enthalpy, and frozen Amam tilt stiffness](results/phase10_anion_order_tilt_topotactic.png)

---

## 2. Cutoff Convergence, Hubbard-U Sensitivity & Oxyfluoride Family Trends

To eliminate projector-mismatch artifacts between Phase 8 (`atomic` projectors) and Phase 10 (`ortho-atomic` projectors), all family members below are compared under consistent `HUBBARD (ortho-atomic)` projectors (`U_Ni = 4.0 eV`), reporting direct magnetic splitting $\Delta E_\perp = (E_{\rm FM} - E_{\rm A\text{-}AFM}) / N_{\rm bridge}$:

- **Cutoff convergence (`LaBa2Ni2O5F2`, `U = 4.0 eV`):** `55 Ry` gives `+152.15 meV/bridge` vs `75 Ry` `+152.16 meV/bridge` (difference `0.01 meV/bridge`).
- **$U_{\rm Ni}$ sensitivity (`LaBa2Ni2O5F2`, `55 Ry`):** `U = 3.0 eV` → `+216.90`, `U = 4.0 eV` → `+152.15`, `U = 5.0 eV` → `+97.76 meV/bridge`. (Non-orthogonalized `atomic` projectors in Phase 8 gave `+250.3` for `LaBa2Ni2O5F2` vs `+52.3` / `+98.4 meV/bridge` for `La3Ni2O7` at `0` / `20 GPa`.)

| Compound (`0 GPa`, `ortho-atomic`, `U = 4 eV`) | Type | $a$ (Å) | Inner $d(\mathrm{Ni\text{-}O_{ap}})$ (Å) | $E_{\rm hull}$ (meV/atom) | $\Delta E_\perp$ (meV/bridge) | 300 K MD RMSD (10 ps, Å) |
|---|---|---:|---:|---:|---:|---:|
| `La3Ba3Ni4O10F4` (ordered `y=0.50`, 24-at, `50 Ry`) | Bilayer (doped) | 3.913 | 1.958 | — | `+199.4` (AFM; net `-0.28 μ_B`, DOS unverified) | — |
| `LaBa2Ni2O5F2` (`55 / 75 Ry`) | Bilayer | 3.913 | 1.958 | `15.0` | `+152.2` (AFM) | `0.219` |
| `LaBaSrNi2O5F2` (`55 Ry`) | Bilayer | 3.893 | 1.971 | `36.9` | `+132.9` (AFM) | `0.228` |
| `LaSr2Ni2O5F2` (`55 Ry`) | Bilayer | 3.875 | 1.981 | `30.5` | `+123.2` (AFM) | `0.235` |
| `La2Ba2Ni3O8F2` (`55 Ry`) | Trilayer | 3.899 | 1.927 | `19.5` | `-47.6` (FM) | `0.258` |
| `YBa2Ni2O5F2` | Bilayer | 3.886 | — | — | — | `0.378` (soft) |

![Chemical trends across ambient-pressure bilayer and trilayer nickelate oxyfluorides](results/phase10_oxyfluoride_family_design_law.png)

---

## 3. Four-Orbital Matsubara FLEX & Explicit Convergence Audit

In `src/sc_discover/flex_bilayer.py`, fractional compositions (`y = 0.5, 0.7`) are modeled via rigid-band filling of the `LaBa2Ni2O5F2` 4-orbital tight-binding fit (`results/phase10_stage4_flex_out/referee_flex_convergence.json`).

| System (`T = 100 K`) | Sweep | $\alpha_S$ | $\lambda_{s_\pm}$ ($A_{1g}$) | $\lambda_d$ ($B_{1g}$) | Leading Sym. |
|---|---|---:|---:|---:|---|
| `La3Ni2O7 (20 GPa)` | $n_k = 12 / 16 / 20 / 24$ | `0.89–0.90` | `0.52 / 0.57 / 0.62 / 0.61` | `0.34 / 0.22 / 0.22 / 0.24` | $s_\pm$ |
| | $n_\omega = 64 / 128 / 256^\dagger$ | `0.83 / 0.89 / 0.92` | `0.26 / 0.52 / 0.78` | `0.11 / 0.34 / 0.27` | $s_\pm$ |
| | $U = 2.2 / 2.6 / 3.0\text{ eV}$ | `0.85 / 0.89 / 0.92` | `0.44 / 0.52 / 0.57` | `0.30 / 0.34 / 0.27` | $s_\pm$ |
| `LaBa2Ni2O5F2 (0 GPa)` | $n_k = 12 / 16 / 20 / 24$ | `0.91–0.92` | `0.59 / 0.59 / 0.59 / 0.59` | `0.43 / 0.40 / 0.41 / 0.40` | $s_\pm$ |
| | $n_\omega = 64 / 128 / 256$ | `0.88 / 0.91 / 0.92` | `0.67 / 0.59 / 0.62` | `0.34 / 0.43 / 0.47` | $s_\pm$ |
| | $U = 2.2 / 2.6 / 3.0\text{ eV}$ | `0.89 / 0.91 / 0.92` | `0.55 / 0.59 / 0.63` | `0.44 / 0.43 / 0.15` | $s_\pm$ |
| `La1.7Ba1.3Ni2O5F2` | $n_k = 12^* / 16^* / 20^* / 24^*$ | `0.985*` | `0.55 / 0.55 / 0.50 / 0.51` | `0.78 / 0.74 / 0.65 / 0.68` | $d_{x^2-y^2}$ |
| | $U = 1.4 / 1.8\text{ eV}$ (uncapped) | `0.947 / 0.981` | `0.43 / 0.52` | `0.49 / 0.74` | $d_{x^2-y^2}$ |
| | $U = 2.0^* / 2.2^* / 2.6^* / 3.0^*\text{ eV}$ | `0.985*` | `0.55 / 0.55 / 0.55 / 0.55` | `0.78 / 0.78 / 0.78 / 0.78` | $d_{x^2-y^2}$ |
| | $J_H/U = 0.10^* / 0.15^* / 0.20^*$ | `0.985*` | `0.60 / 0.55 / 0.56` | `0.84 / 0.78 / 0.72` | $d_{x^2-y^2}$ |
| `Sr3Ni2O5Cl2` | Band insulator ($n_e = 2.0$) | — | N/A | N/A | Insulator |

**Important FLEX caveats (from referee audit):**
- **No `1.50×` claim:** That ratio occurs only at `n_k = 12`; at `n_k = 24`, `La1.7Ba1.3 / La3Ni2O7` is `1.13×` (`0.68 / 0.61`) and undoped `LaBa2Ni2O5F2` is `0.98×` (`0.59 / 0.61`).
- **Stoner cap & magnetic instability:** `La1.7Ba1.3Ni2O5F2` hits the solver's $\alpha_S = 0.985$ safeguard for $U \ge 2.0\text{ eV}$ (while uncapped $U = 1.4, 1.8\text{ eV}$ still show $d_{x^2-y^2}$ dominance). Moreover, at `y = 0.7` (`Ni^{2.15+}`, near $d^8$), strong Hund's coupling could favor a high-spin $S = 1$ Mott/SDW insulator rather than a cuprate-like metal if it overcomes the $2|t_\perp^z|$ dimer singlet.
- **Matsubara cutoff & temperature:** `La3Ni2O7` drifts with $n_\omega = 64 \to 128 \to 256$ (and did not converge within 70 iterations at `256`), and the `200 K` (`n_ω = 64`) point for `La1.7Ba1.3Ni2O5F2` did not reach tolerance (`converged: False`), so no cooling-rate claim is made. All eigenvalues remain `< 1` at `100 K` and represent comparative pairing tendencies only.

![Self-consistent four-orbital FLEX pairing channels](results/phase10_flex_converged_pairing.png)
