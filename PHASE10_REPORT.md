# Phase 10 v4.1 Audit Report — Ambient-Pressure Bilayer Nickelate Oxyfluorides `La_{1+y}Ba_{2-y}Ni2O5F2`

**Cumulative Phase 10 Spend:** `7.50 CU` (`4,269.76 → 4,262.26 CU`, `0` active Colab VMs)  
**Preprint & Code:** [paper/manuscript.pdf](paper/manuscript.pdf) · [PAPER_DRAFT.md](PAPER_DRAFT.md) · [LAB_BRIEF.md](LAB_BRIEF.md) · [results/phase10_ledger.json](results/phase10_ledger.json)

---

## Executive Summary (v4.1 Verification Updates)

Following independent adversarial audits of v3.0 and v4.0 (Claude Opus 5.5 + GPT-6 Luna), v4.1 addresses every structural, symmetry, hull-provenance, and FLEX reproducibility issue directly in `PBE+U` and pure-$D_{4h}$ FLEX:

1. **Full `PBE+U` Variable-Cell Relaxation & Standard Wyckoff Table (`v4_lbnof_pbeu_vcrelax_zmodes.json`):**
   - BFGS-converged $I4/mmm$ aristotype (`55 Ry`, `6×6×2`: `P = +0.32 kbar`, `F_tot = 0.0457 eV/Å`): **`a = 3.9142 Å`** (`-0.24%` vs `SrTiO3(001)`), **`c = 22.6520 Å`**, **`d(Ni–O_ap) = 1.9191 Å`**, **`d(Ni–F) = 2.7273 Å`**, **`d(Ni–O_eq) = 1.9590 Å`**, standard `4e` **Ba at `z/c = 0.32939`** (`d(Ba–F) = 2.876 Å`).
   - Interlayer splitting **`ΔE_⊥ = +153.52 meV/bridge`** (`+152.2` on MACE; `2.5–3.4×` `20 GPa La3Ni2O7` across `atomic`/`ortho-atomic` projectors); direct `ortho-atomic` `3×3×1` `G-AFM` lies `+24.29 meV/atom` above `A-AFM` (`ΔE_∥ = -72.87 meV/bond`).
2. **Orthorhombic `Ccce` (No. 68) Equatorial-Rotation Relaxation on the `PBE+U` Cell (`v41_ccce_relax_pbeu.json`):**
   - On the `PBE+U`-relaxed cell (`6×6×2`), $\Gamma$ `B1g` (`+2.40`), `A2u` (`+7.00`), and `E_u` (`+0.47 meV/atom`) are positive at the tested amplitudes, as are MACE-cell bridge-bending $M_{\rm tet}$ modes (`Amam` `+1.32/+4.04`, `O_in/La` `+2.88 meV/atom`).
   - 24-atom `3×3×1` (`50 Ry`, `ortho-atomic`) BFGS ionic relaxation on the `PBE+U`-relaxed cell confirms an instability of $I4/mmm$ toward **orthorhombic `Ccce` (No. 68, $a^0a^0c^-$)** (`θ_rot = 4.97°`, **`ΔE = -13.09 meV/f.u.`** = `-6.55 meV/NiO4` = `-1.091 meV/atom`, `F_tot = 0.029 eV/Å`, `|m_Ni| = 1.573 μ_B`) that **preserves a strictly collinear $180.000^\circ$ inner bridge** (`d(Ni–O_ap) = 1.9227 Å`).
3. **15-Phase Pure `55 Ry` `ortho-atomic` Convex Hull (`hull_lp_audit.json`):**
   - Excludes the structurally invalid hand-built `BaNiF4` coordinate set (keeping 15 verified `La–Ba–Ni–O–F` competitors, accurately labeling cubic `LaNiO3` and `BaNiO2`'s `PBE U=0` cell + `PBE+U` ionic relaxation).
   - **`LaBa2Ni2O5F2` (`PBE+U`-relaxed):** **`E_hull >= 78.4 meV/atom`** (with on-hull `LaBa2Ni2O6`; `78.0` without) — a lower bound since `BaNiF4` and competing oxyfluorides remain outside the set.
   - All four fixed-cell calibration controls in the same pool are reported: untilted `0 GPa La3Ni2O7` (`+19.8`), fixed `R-3c LaNiO3` (`+44.3`), `La2BaNiO5` (`+48.7`), and `La2NiO4` (`+49.2 meV/atom`).
   - Inner-vacancy `LaBa2Ni2O6` sits at `ΔE_dec = -1.05 meV/atom` (borderline within calibration uncertainty); its exothermic `CuF2` reaction (`ΔH = -1.85 eV/f.u.`, `U_Cu = 4 eV`) requires inter-site anion reorganization rather than strict topotaxy, favoring epitaxial MBE/PLD growth.
4. **Electronic Structure on `PBE+U` Cell (`v41_ccce_and_pbeu_bands.json`) & Deterministic Pure-$D_{4h}$ FLEX (`referee_flex_convergence.json`, `v41_flex_pbeu_geom_check.json`):**
   - Non-magnetic `55 Ry` PAW (`10×10×2` NSCF + `projwfc.x`) on the `PBE+U`-relaxed $I4/mmm$ cell gives **`E_z2^b(M) = -0.784 eV`**, **`|t_perp^z(M)| = 0.612 eV`**, **`W_{x2-y2} = 3.541 eV`**, and **`N_z2/N_eg = 0.229`** (`77.2%` $d_{x^2-y^2}$, vs `-0.885 eV` and `88.8%` on MACE).
   - Upgraded `src/sc_discover/flex_bilayer.py` to exact full-$D_{4h}$ projectors ($\sigma_x, \sigma_y, \sigma_d, \sigma_h$) with `k = 4` ARPACK (`tol = 1e-4`), regenerating both `phase10_stage4_flex_converged.json` and `referee_flex_convergence.json` from one script (`scripts/run_v41_flex_referee_repro.py`) so Table 4 and Fig. 3 match identically.
   - Untilted `0 GPa La3Ni2O7` yields `λ_s± = 0.615 → 0.621` (above `20 GPa` `0.52 → 0.61`), confirming single-site FLEX does not discriminate absolute $T_c$. At `y = 0`, `LaBa2Ni2O5F2` (`s± = 0.59`, `d = 0.12`) and `LaSr2Ni2O5Cl2` (`0.56`, `0.13`) stay cleanly $s_\pm$; at `y = 0.7`, pure-$B_{1g}$ $d_{x^2-y^2}$ dominates on the MACE band fit (`λ_d = 0.78`, overlap `0.87`; uncapped `U = 1.8 eV`: `0.74 > 0.52`) and reaches near-degenerate competition (`0.62` vs `0.66`, overlap `0.71`) on the `PBE+U` band fit.

---

## Provenance Index

| Dataset | File |
|---|---|
| `PBE+U` `vc-relax` + `6×6×2` $\Gamma$ `B1g`/`A2u`/`Eu` | [v4_lbnof_pbeu_vcrelax_zmodes.json](results/phase10_v4_out/v4_lbnof_pbeu_vcrelax_zmodes.json) |
| `PBE+U`-relaxed `Ccce (No. 68)` ionic relax (`θ=4.97°`, `-13.1 meV/f.u.`) | [v41_ccce_relax_pbeu.json](results/phase10_v4_out/v41_ccce_relax_pbeu.json) |
| `PBE+U`-relaxed `I4/mmm` NM bands/PDOS & FLEX sensitivity | [v41_ccce_and_pbeu_bands.json](results/phase10_v4_out/v41_ccce_and_pbeu_bands.json), [v41_flex_pbeu_geom_check.json](results/phase10_v4_out/v41_flex_pbeu_geom_check.json) |
| MACE-cell `3×3×1` `ortho-atomic` `G-AFM` & $M_{\rm tet}$ modes | [v4_m_modes_4x4x2_and_dos.json](results/phase10_v4_out/v4_m_modes_4x4x2_and_dos.json) |
| `vc-relaxed` `NiO` (AFM-II/FM), `2H-BaNiO3`, `Cmcm BaNiO2` | [v4_relaxed_ortho_hull_refs.json](results/phase10_v4_out/v4_relaxed_ortho_hull_refs.json), [v4_topotactic_and_ba_phases.json](results/phase10_v4_out/v4_topotactic_and_ba_phases.json) |
| 15-phase pure `ortho-atomic` LP hull & calibration controls | [hull_lp_audit.json](results/phase10_referee_out/hull_lp_audit.json) |
| Pure-$D_{4h}$ FLEX sweeps & controls (`Table 4 == Fig. 3`) | [referee_flex_convergence.json](results/phase10_stage4_flex_out/referee_flex_convergence.json), [phase10_stage4_flex_converged.json](results/phase10_stage4_flex_out/phase10_stage4_flex_converged.json) |
| Cumulative CU ledger (`7.50 CU`, `0` active VMs) | [phase10_ledger.json](results/phase10_ledger.json) |
