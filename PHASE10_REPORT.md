# Phase 10 v4.0 Final Audit Report — Ambient-Pressure Bilayer Nickelate Oxyfluorides `La_{1+y}Ba_{2-y}Ni2O5F2`

**Cumulative Phase 10 Spend:** `6.90 CU` (`4,269.76 → 4,262.86 CU`, `0` active Colab VMs)  
**Preprint & Code:** [paper/manuscript.pdf](paper/manuscript.pdf) · [PAPER_DRAFT.md](PAPER_DRAFT.md) · [LAB_BRIEF.md](LAB_BRIEF.md) · [results/phase10_ledger.json](results/phase10_ledger.json)

---

## Executive Summary (v4.0 Bullet-Proof Verification)

Following independent adversarial multi-model audits (Claude Opus 5.5 + GPT-6 Luna) of v3.0, Phase 10 v4.0 executed a comprehensive verification batch resolving every `CRITICAL`, `MAJOR`, and `MINOR` finding directly in first-principles `PBE+U` and FLEX:

1. **Full `PBE+U` Variable-Cell Relaxation of `I4/mmm LaBa2Ni2O5F2` (`results/phase10_v4_out/v4_lbnof_pbeu_vcrelax_zmodes.json`):**
   - BFGS-converged at `50 Ry`, `3×3×1` (`U_Ni = 4.0 eV`, `HUBBARD ortho-atomic`, A-AFM) and verified at `55 Ry`, `6×6×2` (`P = +0.32 kbar`, `F_tot = 0.0457 eV/Å`):
     - **`a = 3.9142 Å`** (`-0.24%` vs `SrTiO3(001)`, `-1.18%` vs `LSAT`), **`c = 22.6520 Å`**
     - **`d(Ni–O_ap) = 1.9191 Å`** (compressed by `0.039 Å` vs MACE's `1.958 Å`)
     - **`d(Ni–F) = 2.7273 Å`** (outer-`F⁻` detachment directly confirmed in `PBE+U`, vs `2.747 Å` in MACE!)
     - **`d(Ni–O_eq) = 1.9590 Å`**
     - **`ΔE_⊥ = +153.52 meV/bridge`** (`|m_Ni| = 1.59 μ_B`, `3.37×` `20 GPa La3Ni2O7` in `ortho-atomic`; `2.54–3.37×` across `atomic`/`ortho-atomic` projector conventions; `-2.27 meV/atom` deeper than the MACE cell).
2. **Converged `6×6×2` $\Gamma$-Point Modes (`v4_lbnof_pbeu_vcrelax_zmodes.json`) & `3×3×1` $M_{\rm tet}$ + `ortho-atomic` `G-AFM` (`v4_m_modes_4x4x2_and_dos.json`):**
   - On the true `PBE+U`-relaxed cell at `55 Ry / 6×6×2`, **all three $\Gamma$ modes are strictly positive**:
     - `Gamma_B1g_Oeq_z` (`0.08 Å`): **`+2.403 meV/atom`** (`+28.84 meV/f.u.`)
     - `Gamma_A2u_Oin_La_z` (`0.08 Å`): **`+6.995 meV/atom`** (`+83.94 meV/f.u.`)
     - `Gamma_Eu_Oin_La` (`0.12 Å`): **`+0.474 meV/atom`** (`+5.69 meV/f.u.`) — the `-0.117 meV/atom` dip on the MACE/`3×3×2` cell disappears completely!
   - On the 24-atom `3×3×1` (`50 Ry`, `ortho-atomic`, MACE geometry) supercell:
     - **Direct `ortho-atomic` `G-AFM` vs `A-AFM`:** `G-AFM` lies **`+24.29 meV/atom`** above `A-AFM` (`ΔE_∥ = -72.87 meV/bond`, `|ΔE_⊥/ΔE_∥| = 2.11`), confirming the metallic `A-AFM` ground state directly in `ortho-atomic`.
     - **`M_Oin_La_counter` ($M_{\rm tet}$ analogue of $\Gamma$ $E_u$):** **`+2.880 meV/atom`** (`+34.56 meV/f.u.`), strictly positive & stiff.
     - **`M_rot_c_outphase` ($a^0a^0c^-$, `5°`):** Refining from `2×2×1` (`+0.083 meV/atom`, k-mesh noise) to `3×3×1` reveals a gentle **`-1.207 meV/atom`** (`-14.5 meV/f.u.`) $I4/mmm \to I4/mcm$ equatorial-rotation softening that **leaves the inner `Ni–O_ap–Ni` bridge strictly collinear at $180^\circ$**.
3. **16-Phase Pure `55 Ry` `ortho-atomic` Convex Hull (`results/phase10_referee_out/hull_lp_audit.json`):**
   - Added `vc-relaxed` `Cmcm BaNiO2` (`ΔE_f = -38.85 meV/atom` vs `BaO + NiO`), `Cmc21 BaNiF4 (AFM)`, `vc-relaxed` `2H-BaNiO3` & `NiO_AFM2/FM`, `R-3c LaNiO3 (AFM)`, `I4/mmm La2NiO4 (AFM)`, and `cubic BaNiO3 (ortho)` (eliminating all cross-projector comparisons: pure `ortho-atomic` `2H vs cubic BaNiO3 = -314.97 meV/atom`, `AFM-II vs FM NiO = -61.42 meV/atom`).
   - **`LaBa2Ni2O5F2` (`PBE+U`-relaxed):** **`E_hull = +78.03 meV/atom`** (`+78.35` with `O6`) above `BaF2 + 0.5 BaNiO2 + 0.5 (2H-BaNiO3) + 0.5 La2O3 + NiO(AFM-II)`. Calibration controls in the same pool: `La3Ni2O7` (`+19.75 meV/atom`) and fixed-cell `La2BaNiO5` (`+48.70 meV/atom`), giving an explicit **`±20–50 meV/atom`** calibration band.
   - **`LaBa2Ni2O6` (inner-vacancy `La3Ni2O6`-type):** Borderline at **`ΔE_dec = -1.05 meV/atom`** (`E_hull = 0`, `-215.65 meV/atom` lower than the outer-vacancy isomer). Because its inner apical bridge is empty, its exothermic reaction with `CuF2` (`ΔH = -1.852 eV/f.u. = -178.7 kJ/mol`) requires **inter-site anion reorganization** rather than strict topotaxy, making **layer-by-layer epitaxial MBE/PLD growth** on `SrTiO3(001)` or `LSAT(001)` the primary synthesis route.
4. **Four-Orbital FLEX Negative Controls (`results/phase10_stage4_flex_out/referee_flex_convergence.json`):**
   - Added full `n_k = 12/16/20/24` sweeps for non-superconducting untilted `0 GPa La3Ni2O7` (`λ_s± = 0.6149 → 0.6207`, `α_S = 0.88–0.91`, uncapped) and `LaSr2Ni2O5Cl2` (`0.5649 → 0.5634`). Because untilted `0 GPa La3Ni2O7` slightly exceeds `20 GPa La3Ni2O7` (`0.52 → 0.61`), single-site FLEX does not discriminate the pressure-induced transition and serves strictly as a qualitative $s_\pm$ vs $d_{x^2-y^2}$ symmetry probe.
   - All stale legacy JSON side-blocks (`topotactic_synthesis` in `phase10_stage2a_anion_tilt_results.json`, `lp_audit` in `referee_flex_convergence.json`) have been removed.

---

## Provenance Index

| Dataset | File |
|---|---|
| `PBE+U` `vc-relax` + `6×6×2` $\Gamma$ `B1g`/`A2u`/`Eu` | [v4_lbnof_pbeu_vcrelax_zmodes.json](results/phase10_v4_out/v4_lbnof_pbeu_vcrelax_zmodes.json) |
| `3×3×1` `ortho-atomic` `G-AFM` & $M_{\rm tet}$ modes | [v4_m_modes_4x4x2_and_dos.json](results/phase10_v4_out/v4_m_modes_4x4x2_and_dos.json) |
| `vc-relaxed` `NiO` (AFM-II/FM) & `2H-BaNiO3` | [v4_relaxed_ortho_hull_refs.json](results/phase10_v4_out/v4_relaxed_ortho_hull_refs.json) |
| `vc-relaxed` `Cmcm BaNiO2` & `Cu_fcc` | [v4_topotactic_and_ba_phases.json](results/phase10_v4_out/v4_topotactic_and_ba_phases.json) |
| `cubic BaNiO3`, `BaNiF4`, `R-3c LaNiO3`, `AFM La2NiO4`, `O6` outer-vac | [v4_fast_remaining_refs.json](results/phase10_v4_out/v4_fast_remaining_refs.json) |
| 16-phase pure `ortho-atomic` LP hull & balanced reactions | [hull_lp_audit.json](results/phase10_referee_out/hull_lp_audit.json) |
| `55/75 Ry` & `U=3/4/5 eV` convergence + `La3Ni2O7` ortho | [referee_dft_conv_results.json](results/phase10_referee_out/referee_dft_conv_results.json), [audit_la3ni2o7_ortho.json](results/phase10_referee_out/audit_la3ni2o7_ortho.json) |
| Ordered `y=0.50` supercell & `dos.x` | [referee_doped_supercell.json](results/phase10_referee_out/referee_doped_supercell.json), [audit_dos_and_lbn5.json](results/phase10_referee_out/audit_dos_and_lbn5.json) |
| FLEX convergence, uncapped `U=1.4/1.8` & negative controls | [referee_flex_convergence.json](results/phase10_stage4_flex_out/referee_flex_convergence.json) |
| Cumulative CU ledger (`6.90 CU`, `0` active VMs) | [phase10_ledger.json](results/phase10_ledger.json) |
