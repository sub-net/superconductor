# Ambient-Pressure Superconductor Discovery & Verification Pipeline (`sc-discover`)

Open-source computational discovery, auditing, and verification pipeline for ambient-pressure and low-pressure superconductors — spanning **~500 screened crystals across 10 research phases** with `55–75 Ry` Quantum ESPRESSO 7.2 PAW hulls, full `PBE+U` variable-cell relaxations, `24-atom` `PBE+U` superexchange ($J_\perp, J_\parallel$) & octahedral distortion checks, self-consistent pure-$D_{4h}$ 4-orbital Matsubara FLEX (`flex_bilayer.py`) & RPA (`rpa_bilayer.py`) spin-fluctuation pairing solvers, commensurate full-BZ DFPT+EPC, coupled two-gap Matsubara Eliashberg (`anisotropic_me.py`), and `300 K / 600 K` GPU MACE-MP-0 molecular dynamics.

> **Peer-Review Rigor Standard (Phases 6–10 v4.2):** Every major phase has been subjected to adversarial multi-model audits (Phase 6 calibrated the conventional DFPT pipeline to `75 Ry`: `MgB2` two-gap `39.7–43.5 K` vs `39.0 K` lab, `Li2BH6` `L`-mode stabilization at `16 GPa`, `122.4 K`; Phase 10 v4.2 integrates full `PBE+U` variable-cell relaxation of `I4/mmm LaBa2Ni2O5F2` + symmetry-preserving orthorhombic `Ccce (No. 68)` ionic relaxation, a 15-phase pure `ortho-atomic` hull with transparent calibration controls, `PBE+U`-relaxed bands/PDOS, and deterministic pure-$D_{4h}$ `k=4` ARPACK FLEX with explicit negative controls and band-model sensitivity).

![Phase 7 Ambient-Pressure Discovery Funnel: True Multi-Phase Convex Hull and Electronic DOS](results/phase7_124_candidate_hull_landscape.png)

## Headline Audited Findings (Phases 6–10)

1. **Phase 10 v4.2 — Bilayer Nickelate Oxyfluorides `La_{1+y}Ba_{2-y}Ni2O5F2` ([PHASE10_REPORT.md](PHASE10_REPORT.md), [paper/manuscript.pdf](paper/manuscript.pdf), `7.50 CU` total):**
   - **Full `PBE+U` Variable-Cell Relaxation (`v4_lbnof_pbeu_vcrelax_zmodes.json`):** Converged $I4/mmm$ aristotype (`55 Ry / 6×6×2` residual `P = +0.32 kbar`, `F = 0.0457 eV/Å`) gives **`a = 3.9142 Å`** (`-0.24%` vs `SrTiO3(001)`), **`c = 22.6520 Å`**, compressed inner bridge **`d(Ni–O_ap) = 1.9191 Å`**, elongated outer **`d(Ni–F) = 2.7273 Å`**, and standard `4e` Ba at `z/c = 0.32939` (`d(Ba–F) = 2.815 Å` (`1×`, along `c`) and `2.876 Å` (`4×`, in-plane); `d(Ba–O_eq) = 2.699 Å` (`4×`)).
   - **Anion Ordering (`55 / 75 Ry` `PBE+U`, `ortho-atomic`):** Outer-apical `F2` beats inner-bridge `Ni–F–Ni` swap by **`+0.811 eV/f.u.`** (`+0.809 eV/f.u.` at `75 Ry`; `+0.883 eV/f.u.` at `U = 3 eV`) and equatorial `NiO2` swap by **`+0.835 eV/f.u.`**
   - **Ab-Initio `PBE+U` Stability — Equatorial Rotation in `Ccce (No. 68)` (`v41_ccce_relax_pbeu.json`):** On the `PBE+U`-relaxed cell (`6×6×2`), $\Gamma$ `B1g` (`+2.40`), `A2u` (`+7.00`), and `E_u` (`+0.47 meV/atom`) are positive at the tested amplitudes, as are MACE-cell bridge-bending $M_{\rm tet}$ modes (`Amam` `+1.32/+4.04`, `O_in/La` `+2.88 meV/atom`). 24-atom `3×3×1` `PBE+U` symmetry-preserving BFGS relaxation on the `PBE+U` cell identifies **orthorhombic `Ccce` (No. 68, $a^0a^0c^-$)** (`θ_rot = 4.97°`, **`ΔE = -9 to -13 meV/f.u.`** below `I4/mmm`) as the lowest-energy structure among tested distortions; the `180°` inner bridge (`d(Ni–O_ap) = 1.9227 Å`) is symmetry-enforced in `Ccce`, and coupled rotation–tilt (`A2_1am`) instabilities remain untested.
   - **Consistent `PBE+U` Exchange (`ortho-atomic`, `U_Ni = 4.0 eV`, $I4/mmm$ aristotype):** `PBE+U`-relaxed `LaBa2Ni2O5F2` gives **`ΔE_⊥ = +153.5 meV/bridge`** (`+152.2` on MACE; `2.5–3.4×` fixed-geometry `20 GPa La3Ni2O7` across `atomic`/`ortho-atomic` projectors), favors `A-AFM` over `G-AFM` directly in `ortho-atomic` (`+24.29 meV/atom`, `ΔE_∥ = -72.87 meV/bond`), and rises to **`+199.4 meV/bridge`** in an unrelaxed ordered 24-atom `y = 0.50` supercell (`N(E_F) = 0.514 st/eV/fu` at `0.136 eV` Gaussian broadening, indicating metallicity though a small pseudogap `< ~0.3 eV` is not excluded), vs `-47.6 meV/bridge` (FM) in trilayer `La2Ba2Ni3O8F2`.
   - **15-Phase Pure `ortho-atomic` Convex Hull (`hull_lp_audit.json`):** Including `Cmcm BaNiO2`, `2H-BaNiO3`, `AFM-II NiO`, cubic `LaNiO3`, `AFM La2NiO4`, `La2BaNiO5`, and untilted `La3Ni2O7` places `PBE+U`-relaxed `LaBa2Ni2O5F2` at **`E_hull = +78.4 meV/atom`** (with on-hull `LaBa2Ni2O6`; `+78.0` without; omitting `BaNiF4`/oxyfluorides makes this a lower bound within this model, tempered by the `+20 to +49 meV/atom` fixed-cell calibration offset). Inner-vacancy `LaBa2Ni2O6` sits at `ΔE_dec = -1.1 meV/atom` (borderline within reference error; exothermic `CuF2` anion-exchange `ΔH = -1.85 eV/f.u.` requires reorganization rather than topotaxy), favoring epitaxial MBE/PLD growth.
   - **Electronic Structure (`v41_ccce_and_pbeu_bands.json`) & Pure-$D_{4h}$ FLEX (`referee_flex_convergence.json`, `v41_flex_pbeu_geom_check.json`):** On the `PBE+U` cell, $E_{z^2}^{\mathrm{b}}(M) = -0.78\text{ eV}$ (`77%` $d_{x^2-y^2}$; `-0.89 eV`, `89%` on MACE). Untilted `0 GPa La3Ni2O7` yields `λ_s± = 0.615 → 0.621` (above `20 GPa` `0.52 → 0.61`), confirming single-site FLEX does not discriminate absolute $T_c$. Using exact full-$D_{4h}$ projectors (`k=4` ARPACK), $y = 0$ stays cleanly $s_\pm$ (`0.59` vs `0.12`; `LaSr2Ni2O5Cl2` `0.56` vs `0.13`). At `y = 0.7`, pure-$B_{1g}$ $d_{x^2-y^2}$ leads only on the MACE 4-observable fit (uncapped `U = 1.8 eV`: `0.74 > 0.52`; capped `U = 2.6 eV`: `0.78 > 0.55`, overlap `0.87`), whereas on the `PBE+U`-geometry 4-observable fit $s_\pm$ remains leading in every run (uncapped `U = 1.8 eV`: `0.44` vs `0.34`; capped `U = 2.6 eV`: `0.66` vs `0.62`, overlap `0.71`), leaving the leading symmetry at `y = 0.7` band-model-sensitive pending Wannier bands.

![Phase 10 Converged Pure-D4h 4-Orbital FLEX Pairing and Controls](results/phase10_flex_converged_pairing.png)

2. **Phase 9 — Band Calibration, Exploratory RPA & Literature Audit ([PHASE9_REPORT.md](PHASE9_REPORT.md), `0.36 CU`; superseded by Phase 10 v4.2):**
   - `55 Ry` PAW DFT reproduces Ochi et al.'s (*PRB* 111, 064511, 2025) `Sr3Ni2O5Cl2` hopping (`|t_perp| = 0.743` vs `0.744 eV`). Historical static RPA and Phase-9 `atomic`-projector magnetic checks are superseded by Phase 10 v4.2 pure-$D_{4h}$ FLEX and `ortho-atomic` `PBE+U` above. `LaBa2Ni2O5F2` had no prior literature hits in our `1991–2026` audit.

3. **Phase 8 — Initial `atomic`-Projector Screen of Bilayer Oxyhalides ([PHASE8_REPORT.md](PHASE8_REPORT.md), `1.61 CU`; superseded by Phase 10 v4.2):**
   - Initial 87-candidate screen identifying the centrosymmetric `Ln Ae2 Ni2 O5 X2` motif (`LaBa2Ni2O5F2`, `LaSr2Ni2O5Cl2`, `LaBa2Ni2O5Cl2`). Phase-8 `atomic`-projector exchange values and mixed-projector hulls are superseded by the Phase 10 v4.2 pure `ortho-atomic` audit (`hull_lp_audit.json`).

4. **Phase 7 — Steric Anti-Site Protection & Delmas `2H-P63/mmc` Layered Nitrides ([PHASE7_REPORT.md](PHASE7_REPORT.md)):**
   - `75 Ry kjpaw` defect calculations show a steep steric anti-site barrier progression (`Li+` `+2.10 eV` → `Na+` `+4.23 eV` → `K+` `+6.88 eV`), with **`2H-NaMoN2`** (`E_hull = -214.9 meV/at`) and **`2H-KMoN2`** (`E_hull = -61.6 meV/at`) non-magnetic (`0.00 μ_B`) and passing `300 K / 600 K` MD.

5. **Phase 7 — Ambient-Pressure Epitaxial Thin-Film `MgB2` (`49.5–53.7 K`, [PHASE7_REPORT.md](PHASE7_REPORT.md)):**
   - Commensurate `75 Ry / 600 Ry` `4×4×2` q-mesh DFPT+EPC reproduces bulk `MgB2` (`39.7–43.5 K` coupled two-gap vs `39.0 K` lab) and predicts `+2.0%` tensile epitaxial `MgB2` (matched `0.03%` to `Al_{0.68}Ga_{0.32}N(0001)`) reaches `49.5–53.7 K` (`bz_min = +0.236 THz`, `λ = 0.739`).

6. **Phase 6 — Calibrated `75 Ry` Audit Benchmarks ([PHASE6_REPORT.md](PHASE6_REPORT.md)):**
   - Exposed metastable Phase-5 honeycombs (`LiB2C2 +244.1`, `LiB2 +111.8`, `MgLiB4 +65.3 meV/at`) and caught `Li2BH6`'s zone-boundary `L`-mode stabilization at `16 GPa` (`T_c ≈ 122.4 K`, `112.2 K` at `μ* = 0.13`).

![Phase 7 Ambient-Pressure Epitaxial Thin-Film Strain Engineering](results/phase7_epitaxial_strain_dome.png)

## Repository Layout

- **`paper/manuscript.pdf`** & **`paper/manuscript.tex`** — Compiled 8-page A4 two-column preprint PDF (v4.2: `PBE+U` `vc-relax` + `Ccce` symmetry-preserving relaxation, 15-phase pure `ortho-atomic` hull, `PBE+U` bands/PDOS, pure-$D_{4h}$ FLEX with negative controls & band-model sensitivity; zero overfulls)
- **`PAPER_DRAFT.md`** — Markdown preprint draft synchronized with `paper/manuscript.pdf` (v4.2)
- **`LAB_BRIEF.md`** — 1-page experimental synthesis brief & outreach email template (v4.2: `PBE+U`-relaxed `a/c` & XRD peaks + `Ccce`/`A2_1am` superlattice note, MBE/PLD primary route)
- **`PHASE10_REPORT.md`** — Phase 10 v4.2 Audit Report (`7.50 CU` total) with full JSON provenance
- **`PHASE9_REPORT.md`** — Phase 9 Band Calibration, Exploratory RPA (superseded by Phase 10 FLEX), & Literature Novelty Audit (`0.36 CU`)
- **`PHASE8_REPORT.md`** — Phase 8 Initial `atomic`-Projector Screen of Bilayer Oxyhalides (`1.61 CU`; exchange & hull superseded by Phase 10 v4.2 `ortho-atomic`)
- **`PHASE7_REPORT.md`** — Phase 7 Layered Nitrides (`2H-NaMoN2`/`2H-KMoN2`) & Epitaxial `+2% MgB2`
- **`PHASE6_REPORT.md`** — Phase 6 `75 Ry` DFPT/Hull Calibration (`MgB2`, `Li2BH6`)
- `PHASE5_REPORT.md` .. `DISCOVERY_REPORT.md` — Earlier Phases 1–5 reports (with Phase-5 Errata)
- `src/sc_discover/` — Core package (`flex_bilayer.py`, `rpa_bilayer.py`, `eliashberg.py`, `anisotropic_me.py`, `hull.py`, `colab_runner.py`, etc.)
- `scripts/` — Reproducible Colab (`CPU_HIGHMEM`, `T4`, `L4`) MACE-MP-0, QE 7.2 `55–75 Ry` PAW/DFPT, pure-$D_{4h}$ FLEX, and plotting pipelines with OS `systemd` failsafe guards
- `results/` — Committed `55–75 Ry` JSONs (`results/phase10_v4_out/`, `results/phase10_referee_out/`, `results/phase10_stage4_flex_out/`, etc.), CU ledgers (`phase6_ledger.json` .. `phase10_ledger.json`), and figures
- `tests/` — `25` focused unit & regression tests (`tests/test_physics.py`, `tests/test_anisotropic_me.py`, `tests/test_rpa_bilayer.py`, `tests/test_flex_bilayer.py`)

## Quick Start

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src pytest -v -p no:cacheprovider
python3 scripts/audit_hull_lp.py
python3 scripts/generate_phase10_plots.py
```
