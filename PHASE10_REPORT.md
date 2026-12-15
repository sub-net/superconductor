# Phase 10 v4.2 Audit Report — Ambient-Pressure Bilayer Nickelate Oxyfluorides `La_{1+y}Ba_{2-y}Ni2O5F2`

**Cumulative Phase 10 Spend:** `7.50 CU` (`4,269.76 → 4,262.26 CU`, `0` active Colab VMs)  
**Preprint & Code:** [paper/manuscript.pdf](paper/manuscript.pdf) · [PAPER_DRAFT.md](PAPER_DRAFT.md) · [docs/synthesis_notes.md](docs/synthesis_notes.md) · [results/phase10_ledger.json](results/phase10_ledger.json)

---

## Executive Summary (v4.2 Verification Updates)

Following independent adversarial audits of v3.0, v4.0, and v4.1 (Claude Opus 5.5 + GPT-6 Luna), v4.2 resolves every structural, symmetry, hull-provenance, provenance-JSON, and FLEX framing issue directly in `PBE+U` and pure-$D_{4h}$ FLEX:

1. **Full `PBE+U` Variable-Cell Relaxation & Standard Wyckoff Table (`v4_lbnof_pbeu_vcrelax_zmodes.json`):**
   - BFGS-converged $I4/mmm$ aristotype (`55 Ry`, `6×6×2`: `P = +0.32 kbar`, `F_tot = 0.0457 eV/Å`): **`a = 3.9142 Å`** (`-0.24%` vs `SrTiO3(001)`), **`c = 22.6520 Å`**, **`d(Ni–O_ap) = 1.9191 Å`**, **`d(Ni–F) = 2.7273 Å`**, **`d(Ni–O_eq) = 1.9590 Å`**, standard `4e` **Ba at `z/c = 0.32939`** (`d(Ba–F) = 2.815 Å` (`1×`, along `c`) and `2.876 Å` (`4×`, in-plane); `d(Ba–O_eq) = 2.699 Å` (`4×`)).
   - Interlayer splitting in the $I4/mmm$ aristotype: **`ΔE_⊥ = +153.52 meV/bridge`** (`+152.2` on MACE; `2.5–3.4×` fixed-geometry `20 GPa La3Ni2O7` across `atomic`/`ortho-atomic` projectors); direct `ortho-atomic` `3×3×1` `G-AFM` lies `+24.29 meV/atom` above `A-AFM` (`ΔE_∥ = -72.87 meV/bond`).
2. **Orthorhombic `Ccce` (No. 68) Equatorial-Rotation Relaxation on the `PBE+U` Cell (`v41_ccce_relax_pbeu.json`):**
   - On the `PBE+U`-relaxed cell (`6×6×2`), $\Gamma$ `B1g` (`+2.40`), `A2u` (`+7.00`), and `E_u` (`+0.47 meV/atom`) are positive at the tested amplitudes, as are MACE-cell bridge-bending $M_{\rm tet}$ modes (`Amam` `+1.32/+4.04`, `O_in/La` `+2.88 meV/atom`).
   - 24-atom `3×3×1` (`50 Ry`, `ortho-atomic`) symmetry-preserving BFGS ionic relaxation on the `PBE+U`-relaxed cell identifies **orthorhombic `Ccce` (No. 68, $a^0a^0c^-$)** (`θ_rot = 4.97°`, **`ΔE = -8.98 to -13.09 meV/f.u.`** = `-4.5 to -6.5 meV/NiO4`, `F_tot = 0.029 eV/Å`, `|m_Ni| = 1.573 μ_B`, noting the `0.144 eV/Å` reference force) as the lowest-energy structure among tested distortions. The `180°` inner bridge (`d(Ni–O_ap) = 1.9227 Å`) is enforced by `Ccce` symmetry; coupled rotation–tilt (`A2_1am`) instabilities and an $E(\theta)$ scan remain untested. (The non-magnetic spin-collapsed FM record in `v41_ccce_relax_pbeu.json` is explicitly flagged `invalid: true`.)
3. **15-Phase Pure `55 Ry` `ortho-atomic` Convex Hull (`hull_lp_audit.json`):**
   - Excludes the structurally invalid hand-built `BaNiF4` coordinate set (keeping 15 verified `La–Ba–Ni–O–F` competitors, accurately labeling cubic `LaNiO3` and `BaNiO2`'s `PBE U=0` cell + `PBE+U` ionic relaxation).
   - **`LaBa2Ni2O5F2` (`PBE+U`-relaxed):** **`E_hull = +78.4 meV/atom`** (with on-hull `LaBa2Ni2O6`; `+78.0` without) — a lower bound within this model since `BaNiF4` and competing oxyfluorides remain outside the set, tempered by the `+20 to +49 meV/atom` fixed-cell calibration offset.
   - All four fixed-cell calibration controls in the same pool are reported: untilted `0 GPa La3Ni2O7` (`+19.8`), fixed `R-3c LaNiO3` (`+44.3`), `La2BaNiO5` (`+48.7`), and `La2NiO4` (`+49.2 meV/atom`).
   - Inner-vacancy `LaBa2Ni2O6` sits at `ΔE_dec = -1.05 meV/atom` (borderline within calibration uncertainty); its exothermic `CuF2` reaction (`ΔH = -1.85 eV/f.u.`, `U_Cu = 4 eV`) requires inter-site anion reorganization rather than strict topotaxy, favoring epitaxial MBE/PLD growth.
4. **Electronic Structure on `PBE+U` Cell (`v41_ccce_and_pbeu_bands.json`) & Deterministic Pure-$D_{4h}$ FLEX (`referee_flex_convergence.json`, `v41_flex_pbeu_geom_check.json`):**
   - Non-magnetic `55 Ry` PAW (`10×10×2` NSCF + `projwfc.x`) on the `PBE+U`-relaxed $I4/mmm$ cell gives **`E_z2^b(M) = -0.784 eV`**, **`|t_perp^z(M)| = 0.612 eV`**, **`W_{x2-y2} = 3.541 eV`**, and **`N_z2/N_eg = 0.229`** (`77.2%` $d_{x^2-y^2}$, vs `-0.885 eV` and `88.8%` on MACE).
   - Upgraded `src/sc_discover/flex_bilayer.py` to exact full-$D_{4h}$ projectors ($\sigma_x, \sigma_y, \sigma_d, \sigma_h$) with `k = 4` ARPACK (`tol = 1e-4`), regenerating both `phase10_stage4_flex_converged.json` and `referee_flex_convergence.json` from one script (`scripts/run_v41_flex_referee_repro.py`) so Table 4 and Fig. 3 match identically.
   - Untilted `0 GPa La3Ni2O7` yields `λ_s± = 0.615 → 0.621` (above `20 GPa` `0.52 → 0.61`), confirming single-site FLEX does not discriminate absolute $T_c$. At `y = 0`, `LaBa2Ni2O5F2` (`s± = 0.59`, `B1g = 0.12`) and `LaSr2Ni2O5Cl2` (`0.56`, `0.13`) stay cleanly $s_\pm$. At `y = 0.7`, pure-$B_{1g}$ $d_{x^2-y^2}$ leads only on the MACE 4-observable band fit (uncapped `U = 1.8 eV`: `0.74 > 0.52`; capped `U = 2.6 eV`: `0.78 > 0.55`, overlap `0.87`), whereas on the `PBE+U`-geometry 4-observable fit (which misses `N_z2/N_eg` by `+37%`, `0.312` vs `0.229`) $s_\pm$ remains leading in every tested run (uncapped `U = 1.8 eV`: `0.44` vs `0.34`; capped `U = 2.6 eV`: `0.66` vs `0.62`, overlap `0.71`), leaving the leading symmetry at `y = 0.7` band-model-sensitive pending Wannier-interpolated bands.

---

## Provenance Index

| Dataset | File |
|---|---|
| `PBE+U` `vc-relax` + `6×6×2` $\Gamma$ `B1g`/`A2u`/`Eu` | [v4_lbnof_pbeu_vcrelax_zmodes.json](results/phase10_v4_out/v4_lbnof_pbeu_vcrelax_zmodes.json) |
| `PBE+U`-relaxed `Ccce (No. 68)` sym.-pres. relax (`-9 to -13 meV/f.u.`) | [v41_ccce_relax_pbeu.json](results/phase10_v4_out/v41_ccce_relax_pbeu.json) |
| `PBE+U`-relaxed `I4/mmm` NM bands/PDOS & FLEX sensitivity | [v41_ccce_and_pbeu_bands.json](results/phase10_v4_out/v41_ccce_and_pbeu_bands.json), [v41_flex_pbeu_geom_check.json](results/phase10_v4_out/v41_flex_pbeu_geom_check.json) |
| MACE-cell `3×3×1` `ortho-atomic` `G-AFM` & $M_{\rm tet}$ modes | [v4_m_modes_4x4x2_and_dos.json](results/phase10_v4_out/v4_m_modes_4x4x2_and_dos.json) |
| `vc-relaxed` `NiO` (AFM-II/FM), `2H-BaNiO3`, `Cmcm BaNiO2` | [v4_relaxed_ortho_hull_refs.json](results/phase10_v4_out/v4_relaxed_ortho_hull_refs.json), [v4_topotactic_and_ba_phases.json](results/phase10_v4_out/v4_topotactic_and_ba_phases.json) |
| 15-phase pure `ortho-atomic` LP hull & calibration controls | [hull_lp_audit.json](results/phase10_referee_out/hull_lp_audit.json) |
| Pure-$D_{4h}$ FLEX sweeps & controls (`Table 4 == Fig. 3`) | [referee_flex_convergence.json](results/phase10_stage4_flex_out/referee_flex_convergence.json), [phase10_stage4_flex_converged.json](results/phase10_stage4_flex_out/phase10_stage4_flex_converged.json) |
| Cumulative CU ledger (`7.50 CU`, `0` active VMs) | [phase10_ledger.json](results/phase10_ledger.json) |
