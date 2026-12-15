# Phase 10 & Full Deep-Audit Report: Bilayer Nickelate Oxyfluorides La_{1+y}Ba_{2-y}Ni2O5F2

## Executive Summary

Phase 10 plus the complete DFT+U, pure `ortho-atomic` convex-hull, `dos.x`, ab-initio `PBE+U` $\Gamma + M_{\mathrm{tet}}$ phonon, and FLEX convergence audit (`4.70 CU` total across Phase 10 & all audit runs; `4,265.06 CU` remaining, `0` active Colab VMs) evaluates the ambient-pressure centrosymmetric bilayer oxyfluoride family `La_{1+y}Ba_{2-y}Ni2O5F2` ($I4/mmm$).

**Defensible scientific conclusion:** `La_{1+y}Ba_{2-y}Ni2O5F2` is a rigorously audited ambient-pressure bilayer nickelate candidate combining strong outer-apical fluorine ordering (`+0.81 eV/f.u.`), `3.34×` (`+152.2`) to `4.38×` (`+199.4 meV/bridge`, metallic $N(E_F) = 0.514\text{ states/eV/f.u.}$) the interlayer antiferromagnetic exchange of `20 GPa` `La3Ni2O7` (`+45.5 meV/bridge`) under identical `ortho-atomic` projectors, positive `PBE+U` energy barriers across six $M_{\rm tet}$ distortions plus only a sub-ZPE (`-0.12 meV/atom`, `-1.4 meV/f.u.`) $\Gamma$ $E_u$ inner-$\mathrm{O}_{\rm ap}/\mathrm{La}$ ripple, an exothermic topotactic fluorination pathway (`-1.82 eV/f.u.`) from the on-hull precursor `LaBa2Ni2O6` (`-27.5 meV/atom`), and four-orbital FLEX pairing comparable to pressurized `La3Ni2O7` within substantial model uncertainty. Critically, our pure `ortho-atomic` hull audit (with `2H-BaNiO3` and Type-II AFM `NiO`) reveals `LaBa2Ni2O5F2` is metastable at **`E_hull = +69.1 meV/atom`** (`+77.4 meV/atom` with `LaBa2Ni2O6`), proving that low-temperature topotactic trapping or epitaxial stabilization — not high-temperature solid-state equilibrium — is mandatory.

---

## 1. Pure `ortho-atomic` DFT+U Structural, Phonon & Thermodynamic Audit

All Phase-10 and deep-audit calculations use Quantum ESPRESSO 7.2 PBE+U (`PSLibrary kjpaw`, `U_Ni = 4.0 eV`, strictly `HUBBARD (ortho-atomic)` on every Ni-bearing phase — zero projector mixing!).

| Quantity | Reference / Setting | Value | Provenance / Notes |
|---|---|---:|---|
| Inner `Ni–F–Ni` swap | vs outer `F2` (`55 / 75 Ry`, `U=4`) | `+0.811 / +0.809 eV/f.u.` | `+0.883 eV/f.u.` at `U=3 eV`; strongest structural result |
| Equatorial `NiO2` swap | vs outer `F2` (`55 Ry`, `U=4`) | `+0.835 eV/f.u.` | Dilute-limit Boltzmann fraction `~10^-8–10^-7` at `250 °C` |
| $M_{\rm tet}$ `Amam` tilt (`176.3° / 172.6°`) | 24-at, `50 Ry` `PBE+U` vs `180.0°` | `+1.32 / +4.04 meV/atom` | Secant curvature `0.191 → 0.146 meV/atom/deg²` |
| $M_{\rm tet}$ $a^0a^0c^+ / a^0a^0c^-$ (`5°`) | 24-at, `50 Ry` `PBE+U` `NiO4` rotation | `+1.183 / +0.083 meV/atom` | `audit_phonons_m_modes_pbeu.json`; $a^0a^0c^-$ is softest |
| $M_{\rm tet}$ `F`-AFD / `O_in`-AFD / breathing | `0.15 Å` / `0.12 Å` / `±0.05 Å` (`50 Ry`) | `+3.435 / +1.034 / +2.235 meV/atom` | All 6 tested $M_{\rm tet}$ modes strictly `> 0` |
| $\Gamma$ in-plane $E_u + E_g$ (24 modes) | Exact `12×12` `50 Ry` `PBE+U` A-AFM | `1.17i` THz (`1` mode); `F`: `4.11–4.87` THz | `audit_phonons_gamma_pbeu.json`; `F` polar `0.15 Å` = `+2.27 meV/at` |
| $\Gamma$ $E_u$ $\mathrm{O}_{\rm ap}/\mathrm{La}$ curve | `0.12 / 0.24 / 0.36 Å` (`174° / 168° / 162°`) | `-0.117 / +1.400 / +9.604 meV/atom` | Shallow `-1.40 meV/f.u.` well (`< ~3 meV` ZPE), steep quartic wall |
| `LaBa2Ni2O6` precursor | Pure `ortho-atomic` 14-phase hull | `-27.45 meV/atom` (`E_hull = 0`) | `-66.05 meV/at` vs `2 BaO + NiO(AFM-II) + LaNiO3(ortho)` |
| Fluorination $\Delta H$ (`CuF2`) | `LaBa2Ni2O6 + CuF2 -> LaBa2Ni2O5F2 + CuO` | `-1.8247 eV/f.u.` (`-176.1 kJ/mol`) | `-5.4954 eV/f.u.` (`-530.2 kJ/mol`) with `F2` gas |
| `LaBa2Ni2O5F2` $E_{\rm hull}$ (14-phase ortho) | vs `BaF2 + ½ 2H-BaNiO3 + ½ BaO + ½ La2O3 + 3/2 NiO` | `69.05 meV/atom` | Eliminates `+54 meV/at` mixed-projector bias (`hull_lp_audit.json`) |
| `LaBa2Ni2O5F2` $E_{\rm hull}$ (15-phase w/ `O6`) | incl. on-hull `LaBa2Ni2O6` precursor | `77.44 meV/atom` | Upper metastability boundary of topotactic oxyfluorides |

> **Why MACE-MP-0 phonons differed (`audit_mace_phonons.json`):** `2×2×1` MACE-MP-0 `phonopy` gave `-2.31 THz` ($\Gamma$) and `-3.95 THz` (`M`) for `LaBa2Ni2O5F2`, **and** falsely gave `-2.76 THz` (`M`) for experimentally stable `20 GPa La3Ni2O7`. Adjudicating directly in `50 Ry` `PBE+U` A-AFM shows outer $\mathrm{F}^-$ is rock-solid (`4.1–4.9 THz`), all 6 $M_{\rm tet}$ modes are positive, and the sole $\Gamma$ $E_u$ instability is an ultra-shallow `-1.4 meV/f.u.` inner-$\mathrm{O}_{\rm ap}/\mathrm{La}$ ripple below ZPE.

![Anion site ordering, fluorination enthalpy, and ab-initio PBE+U stability](results/phase10_anion_order_tilt_topotactic.png)

---

## 2. Cutoff Convergence, Hubbard-U Sensitivity & Pure `ortho-atomic` Family Trends

All entries below use consistent `HUBBARD (ortho-atomic)` projectors (`U_Ni = 4.0 eV`), reporting direct magnetic splitting $\Delta E_\perp = (E_{\rm FM} - E_{\rm A\text{-}AFM}) / N_{\rm bridge}$:

- **Cutoff convergence (`LaBa2Ni2O5F2`, `U = 4.0 eV`):** `55 Ry` `+152.15` vs `75 Ry` `+152.16 meV/bridge` (`Δ = 0.01 meV/bridge`).
- **$U_{\rm Ni}$ sensitivity (`LaBa2Ni2O5F2`, `55 Ry`):** `U = 3.0 eV` → `+216.90`, `U = 4.0 eV` → `+152.15`, `U = 5.0 eV` → `+97.76 meV/bridge`.
- **Apples-to-apples `La3Ni2O7` (`audit_la3ni2o7_ortho.json`, `55 Ry` `ortho-atomic`):** `+19.76 meV/bridge` (`0 GPa`, `|m|=1.545`) and `+45.54 meV/bridge` (`20 GPa`, `|m|=1.470`, `2.30×` `0 GPa`).

| Compound (`ortho-atomic`, `U = 4 eV`) | Type | $a$ (Å) | Inner $d(\mathrm{Ni\text{-}O_{ap}})$ (Å) | Pure Ortho $E_{\rm hull}$ (meV/at) | $\Delta E_\perp$ (meV/bridge) | Ratio vs `20 GPa LNO` | 300 K MD RMSD (Å) |
|---|---|---:|---:|---:|---:|---:|---:|
| `La3Ba3Ni4O10F4` (ordered `y=0.50`, 24-at) | Bilayer (doped) | 3.913 | 1.958 | — | `+199.4` (AFM; metallic `0.514 st/eV/fu`) | **`4.38×`** | — |
| `LaBa2Ni2O5F2` (`0 GPa`, `55 / 75 Ry`) | Bilayer | 3.913 | 1.958 | `69.1` (`77.4` w/ `O6`) | `+152.2` (AFM) | **`3.34×`** | `0.219` |
| `LaBaSrNi2O5F2` (`0 GPa`, `55 Ry`) | Bilayer | 3.893 | 1.971 | — | `+132.9` (AFM) | `2.92×` | `0.228` |
| `LaSr2Ni2O5F2` (`0 GPa`, `55 Ry`) | Bilayer | 3.875 | 1.981 | — | `+123.2` (AFM) | `2.71×` | `0.235` |
| `La3Ni2O7` (`20 GPa`, `55 Ry` ref.) | Bilayer (80 K exp.) | 3.715 | 1.952 | — | `+45.5` (AFM) | `1.00×` | — |
| `La3Ni2O7` (`0 GPa`, `55 Ry` ref.) | Bilayer (ambient) | 3.833 | 2.017 | `18.6` (static) | `+19.8` (AFM) | `0.43×` | — |
| `La2Ba2Ni3O8F2` (`0 GPa`, `55 Ry`) | Trilayer | 3.899 | 1.927 | `80.4` | `-47.6` (FM) | — | `0.258` |
| `YBa2Ni2O5F2` (`0 GPa`) | Bilayer | 3.886 | — | — | — | — | `0.378` (soft) |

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

**Important FLEX caveats:**
- **No `1.50×` claim:** That ratio occurs only at `n_k = 12`; at `n_k = 24`, `La1.7Ba1.3 / La3Ni2O7` is `1.13×` (`0.68 / 0.61`) and undoped `LaBa2Ni2O5F2` is `0.98×` (`0.59 / 0.61`).
- **Stoner cap & magnetic instability:** `La1.7Ba1.3Ni2O5F2` hits the solver's $\alpha_S = 0.985$ safeguard for $U \ge 2.0\text{ eV}$ (while uncapped $U = 1.4, 1.8\text{ eV}$ still show $d_{x^2-y^2}$ dominance). Near $d^8$ (`y = 0.7`), Hund's coupling could favor a high-spin $S = 1$ Mott/SDW insulator rather than a cuprate-like metal.
- **Matsubara cutoff & temperature:** `La3Ni2O7` drifts with $n_\omega = 64 \to 128 \to 256$ (unconverged at `256`), and `200 K` `y = 0.7` did not converge. All eigenvalues remain `< 1` at `100 K` and represent comparative pairing tendencies only.

![Self-consistent four-orbital FLEX pairing channels](results/phase10_flex_converged_pairing.png)
