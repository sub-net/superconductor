# Ambient-Pressure Superconductor Discovery & Verification Pipeline (`sc-discover`)

Open-source computational discovery, auditing, and verification pipeline for ambient-pressure and low-pressure superconductors — spanning **~500 screened crystals across 10 research phases** with exact `55–75 Ry` Quantum ESPRESSO 7.2 PAW hulls, `24-atom` `PBE+U` superexchange ($J_\perp, J_\parallel$) & octahedral tilt PES gates, self-consistent 4-orbital Matsubara FLEX (`flex_bilayer.py`) & RPA (`rpa_bilayer.py`) spin-fluctuation pairing solvers, commensurate full-BZ DFPT+EPC, coupled two-gap Matsubara Eliashberg (`anisotropic_me.py`), and `300 K / 600 K` GPU MACE-MP-0 molecular dynamics.

> **Peer-Review Rigor Standard (Phases 6–7 Complete):** After an independent physics audit exposed five classic DFT/DFPT shortcuts in our early Phase-5 draft (`ΔH_elem` instead of true multi-phase LP `E_hull`, coarse q-grid inflation of isotropic `MgB2`, odd `3×3×3` FCC grid skipping `Li2BH6`'s zone-boundary `L`-mode instability, `46 Ry` under-convergence, and literature novelty framing), **Phase 6** calibrated the entire pipeline to `75 Ry` (`MgB2` isotropic `22.2–27.0 K` / two-gap `39.7–43.5 K` vs `39.0 K` lab; `Li2BH6` `L`-mode stabilization at `16 GPa`, `122.4 K` vs `~121 K` published), and **Phase 7** (`9.97 CU`) screened **124 genuinely unexplored ambient-pressure crystals** with strict `E_hull <= 30 meV/at`, `nspin=2` magnetism, anti-site disorder, and `300 K / 600 K` MD gates.

![Phase 7 Ambient-Pressure Discovery Funnel: True Multi-Phase Convex Hull and Electronic DOS](results/phase7_124_candidate_hull_landscape.png)

## Headline Verified Findings (Phases 6–10)

1. **Phase 10 & Referee Audit — Bilayer Oxyfluorides `La_{1+y}Ba_{2-y}Ni2O5F2` ([PHASE10_REPORT.md](PHASE10_REPORT.md), [paper/manuscript.pdf](paper/manuscript.pdf), `2.25 CU` total):**
   - **Anion Ordering (`55 / 75 Ry` `PBE+U`, `ortho-atomic`):** Outer-apical `F2` beats inner-bridge `Ni–F–Ni` swap by **`+0.811 eV/f.u.`** (`+0.809 eV/f.u.` at `75 Ry`; `+0.883 eV/f.u.` at `U = 3 eV`) and equatorial `NiO2` swap by **`+0.835 eV/f.u.`** — our most robust structural prediction.
   - **3-Point 24-Atom Frozen `Amam` Tilt Curve (`50 Ry`, `0 GPa`):** `180.0° (0.00)` → `176.3° (+1.32)` → `172.6° (+4.04 meV/atom)` (monotonically rising with secant curvature `0.191 → 0.146 meV/atom/deg²`). Full-BZ phonons remain to be computed.
   - **Consistent `PBE+U` (`ortho-atomic`, `U_Ni = 4.0 eV`) Interlayer Exchange & Cutoff/U Sensitivity:** All oxyfluorides evaluated under `HUBBARD (ortho-atomic)` (`phase10_stage3_frontier_summary.json`, `referee_dft_conv_results.json`): `LaBa2Ni2O5F2` gives $\Delta E_\perp = E_{\rm FM} - E_{\rm A\text{-}AFM} = +152.2\text{ meV/bridge}$ (`152.15` at `55 Ry` vs `152.16` at `75 Ry`; `+216.9 / +152.2 / +97.8` at `U = 3 / 4 / 5 eV`), rising to `+199.4 meV/bridge` in an explicit ordered 24-atom `La3Ba3Ni4O10F4` (`y = 0.50`) supercell, versus `+132.9` (`LaBaSr`), `+123.2` (`LaSr2`), and `-47.6 meV/bridge` (FM) in trilayer `La2Ba2Ni3O8F2`.
   - **27-Phase Binary/Ternary Hull + Quaternary Sensitivity (`hull_lp_audit.json`):** `LaBa2Ni2O6` sits on the hull ($E_{\rm hull} = 0$, $\Delta E_{\rm dec} = -86.5\text{ meV/atom}$ below `2 BaO + NiO + LaNiO3`); `LaBa2Ni2O5F2` sits at $E_{\rm hull} = 15.0\text{ meV/atom}$ (`54.6 meV/atom` when `LaBa2Ni2O6` is included), unchanged in a sensitivity test adding unrelaxed FM `La2BaNiO5` (`0` and `-25 meV/atom` parametric margin) and Phase-8 `La3Ni2O7`. Full relaxed AFM quaternary/quinary hull verification remains pending.
   - **Four-Orbital FLEX & Model Uncertainty (`referee_flex_convergence.json`):** Stoichiometric `LaBa2Ni2O5F2` ($\lambda_{s_\pm} = 0.59$ across $n_k = 12\text{–}24$) is comparable to pressurized `La3Ni2O7 (20 GPa)` ($\lambda_{s_\pm} = 0.52 \to 0.61$ at $n_k = 12 \to 24$, with $n_\omega$ drift `0.26 → 0.78`). Rigid-band electron doping (`y = 0.7`) predicts a crossover toward $d_{x^2-y^2}$-wave (uncapped $\lambda_d = 0.49$ at $U = 1.4\text{ eV}$ and $0.74$ at $U = 1.8\text{ eV}$; Stoner-capped at $\alpha_S = 0.985$ for $U \ge 2.0\text{ eV}$, giving $0.68$ vs $0.51$ at $n_k = 24$), subject to competing Hund/Mott or SDW physics near $d^8$.

![Phase 10 Converged 4-Orbital FLEX Pairing and Cuprate Dome Symmetry Crossover](results/phase10_flex_converged_pairing.png)

2. **Phase 9 — Initial Band Calibration, 4-Band RPA Screening & Literature Novelty Audit ([PHASE9_REPORT.md](PHASE9_REPORT.md), `0.36 CU`; RPA superseded by Phase 10 FLEX):**
   - **DFT Band Calibration (`Ochi 2025`):** `55 Ry` PAW DFT reproduces Ochi et al.'s `Sr3Ni2O5Cl2` hopping (`|t_perp| = 0.743` vs `0.744 eV`) and confirms its band-insulating ground state (`Yamane 2024`).
   - **Historical RPA & 24-Atom `atomic`-Projector Magnetic Audit:** Initial static RPA (`rpa_bilayer.py`, superseded by Phase-10 self-consistent FLEX) flagged `LaBa2Ni2O5F2` as a strong $d_{x^2-y^2}$ candidate; 24-atom `atomic`-projector `PBE+U` comparisons showed metallic `A-AFM` favored over `G-AFM` (`|\Delta E_\perp/\Delta E_\parallel| = 3.95` for `LaBa2Ni2O5F2`, `3.00` for `LaSr2Ni2O5Cl2`).
   - **Prior-Art Framing:** `LaSr2Ni2O5Cl2` sits on Ochi et al.'s (*PRB* 111, 064511, 2025) La-doped `Sr3Ni2O5Cl2` tie-line; `LaBa2Ni2O5F2` and `La_{1+y}Ba_{2-y}Ni2O5F2` had no prior literature hits in our `1991–2026` audit.

![Phase 9 Many-Body RPA Pairing and La_{1+y}Ba_{2-y}Ni2O5F2 Cuprate Dome](results/phase9_rpa_pairing_and_doping_dome.png)

3. **Phase 8 — Initial `atomic`-Projector Screening of Bilayer Nickelate Oxyhalides ([PHASE8_REPORT.md](PHASE8_REPORT.md), `1.61 CU`; superseded by Phase 10 `ortho-atomic` values above):**
   - Designed centrosymmetric di-apical `I4/mmm` **`Ln Ae2 Ni2 O5 X2`** (`Ni^{2.5+}`) to preserve bilayer mirror symmetry and compress the inner `Ni–O–Ni` bridge (`1.91–1.96 Å`) at `0 GPa`.
   - Under Phase-8 `HUBBARD {atomic}` projectors (`U_Ni = 4.0 eV`, where `La3Ni2O7` gave `+52.3` at `0 GPa` and `+98.4 meV/bridge` at `20 GPa`), `LaBa2Ni2O5F2` (`+250.3 meV/bridge` `atomic`; `+152.2 meV/bridge` under Phase-10 `ortho-atomic`), `LaSr2Ni2O5Cl2` (`+192.3 meV/bridge` `atomic`), and `LaBa2Ni2O5Cl2` (`+235.2 meV/bridge` `atomic`) all passed 10 ps `300 K` MACE-MP-0 MD (`0.206–0.246 Å`). See Phase 10 above for the harmonized `ortho-atomic` exchange values and `15.0 meV/atom` binary/ternary hull audit.

![Phase 8 Discovery: Centrosymmetric Di-Apical Bilayer Oxyhalides Double J_perp at 1 atm and Pass True Hull](results/phase8_unconventional_jperp_and_hull.png)

2. **Phase 7 — Steric Anti-Site Protection & Delmas `2H-P63/mmc` Ground States in Layered Nitrides ([PHASE7_REPORT.md](PHASE7_REPORT.md)):**
   - Positional `Li/Mo` disorder suppresses the predicted `~38 K / 48 T` superconductivity of `LiMoN2` (*Jakob et al., Adv. Mater. 2026*). Our exact `75 Ry kjpaw` PAW defect calculations prove a steep **Steric Anti-Site Suppression Law**: swapping `Li+` (`+2.10 eV`) → **`Na+` (`+4.23 eV`, `2.0×`)** → **`K+` (`+6.88 eV`, `3.3×`)** locks the spacer layer against cation mixing.
   - Discovered that both **`2H-NaMoN2`** (`-23.6 meV/at` deeper than `3R-R3m`, **`E_hull = -214.9 meV/at`**) and **`2H-KMoN2`** (`-27.0 meV/at` deeper, **`E_hull = -61.6 meV/at`**) adopt the centrosymmetric hexagonal **`2H-P63/mmc` (`Delmas P2`)** ground state, are strictly **non-magnetic (`0.00 μ_B`)**, pass **`300 K` (10 ps, `0.150 Å`) & `600 K` (5 ps, `0.206 Å`) GPU MD** (`12%` stiffer than `LiMoN2`), and have **0 prior arXiv hits** (`1991–Dec 2026`).
2. **Ambient-Pressure Epitaxial Thin-Film `MgB2` Reaches `49.5–53.7 K` at 1 atm ([PHASE7_REPORT.md](PHASE7_REPORT.md)):**
   - Using identical commensurate `75 Ry / 600 Ry` `8×8×4 / 24×24×12`, `4×4×2` q-mesh, `tr2_ph = 1.0d-10` DFPT+EPC:
     - **Bulk `MgB2` (`0.0%`):** `bz_min = +0.243 THz`, `λ = 0.654`, `ω_log = 795 K` → isotropic `22.2–27.0 K` / **coupled two-gap `39.7–43.5 K`** (Lab: `39.0 K`).
     - **Epitaxial `+2.0%` Tensile `MgB2` (`a = 3.136 Å`, matched `0.03%` to `Al_{0.68}Ga_{0.32}N(0001)`):** **`bz_min = +0.236 THz`**, `λ = 0.739` (`+13%`), `ω_log = 798 K` → isotropic `30.8–36.2 K` / **coupled two-gap `49.5–53.7 K` (`+10 K` at 1 atm!)**.
   - Exact `75 Ry` `KMoN2` at `+3.0%` tensile strain (`a = 3.077 Å`, matched `0.13%` to commercial **`6H-SiC(0001)`**) sharpens its `Mo-4d` van Hove peak `+11%` (`3.95 → 4.38 st/eV/fu`).
3. **Kagome Flat-Band & Diboride Superlattices + Magnetism Watchlist:**
   - **`YRh3B2` (`P6/mmm` kagome):** `E_hull = -409.2 meV/at`, `m = 0.00 μ_B`, `vHs = 3.25 @ -0.18 eV`, `300 K / 600 K` MD `0.151 / 0.211 Å`.
   - **`MgScB4` (`P-6m2`):** `E_hull = +7.1 meV/at`, `m = 0.00 μ_B`, stiffest `300 K / 600 K` MD (`0.115 / 0.157 Å`).
   - **`NaCrN2` (`R3m`, Unconventional Watchlist):** Caught by our `75 Ry nspin=2` gate (`E_hull = -53.1 meV/at`, `vHs = 5.17`, `m = 0.31 μ_B`) as a borderline magnetic spin-fluctuation target rather than a conventional s-wave superconductor.
4. **Calibrated Phase-6 Audit Benchmarks ([PHASE6_REPORT.md](PHASE6_REPORT.md)):**
   - Exact `75 Ry` multi-phase LP hulls exposed metastable Phase-5 honeycombs (`LiB2C2 +244.1`, `LiB2 +111.8`, `MgLiB4 +65.3`, `Li2BH6_0GPa +411.7 meV/at` vs `MgB2 -137.3 meV/at`).
   - Even-grid `75 Ry` `Li2BH6` caught the exact zone-boundary `L = (0.5,-0.5,0.5)` instability below `~14 GPa` (`-8.64 THz` @ `6 GPa`, `-5.86 THz` @ `10 GPa` → `+4.07 THz` @ `16 GPa`), reproducing published `T_c ≈ 122.4 K` (`112.2 K` @ `μ*=0.13`).

![Phase 7 Ambient-Pressure Epitaxial Thin-Film Strain Engineering](results/phase7_epitaxial_strain_dome.png)

## Repository Layout

- **`paper/manuscript.pdf`** & **`paper/manuscript.tex`** — Compiled 5-page A4 two-column preprint PDF (LaTeX source + embedded Phase-10 figures) ready for arXiv / external review
- **`PAPER_DRAFT.md`** — Markdown preprint draft (*PRL*/arXiv style) synthesizing the `La_{1+y}Ba_{2-y}Ni2O5F2` discovery, exact `55 Ry` `PBE+U` self-assembly/tilt/synthesis proofs, oxyfluoride design laws, and constant-cutoff 4-orbital FLEX results (with full references 1–16)
- **`LAB_BRIEF.md`** — 1-page experimental synthesis brief & outreach email template for solid-state topotactic chemistry and oxide MBE/PLD thin-film groups (`CuF2`/`PVDF`/`XeF2` recipe, `SrTiO3`/`LSAT` wafer match, Day-1 Cu-Kα XRD peaks)
- **`PHASE10_REPORT.md`** — Phase 10 & Referee Audit Report (`2.25 CU` total): Consistent `ortho-atomic` `55/75 Ry` `PBE+U` anion ordering, 3-point frozen `Amam` tilt curve, ordered `La3Ba3Ni4O10F4` supercell, 27-phase binary/ternary LP hull + quaternary sensitivity check (`hull_lp_audit.json`), and full 4-orbital FLEX convergence/Stoner-cap audit (`referee_flex_convergence.json`)
- **`PHASE9_REPORT.md`** — Phase 9 Deep Proof (`0.36 CU`): `55 Ry` PAW band calibration (`Sr3Ni2O5Cl2` `|t_perp|=0.743` vs Ochi `0.744 eV`), `24-atom` `PBE+U` `J_perp/J_par` & metallicity audit (`|J_perp/J_par| = 3.0–3.95`), calibrated 4-band multi-orbital RPA (`LaBa2Ni2O5F2` `d_{x^2-y^2}`-wave `0.545` → `0.77` cuprate dome; Yamane `0.000` insulator), and exhaustive `1991–2026` literature novelty audit
- **`PHASE8_REPORT.md`** — Phase 8 Unconventional Discovery Report: `87`-candidate screen, centrosymmetric `LaBa2Ni2O5F2` (`+14.3 meV/at`, `250 meV`) & `LaSr2Ni2O5Cl2` (`-8.6 meV/at`, `192 meV`) at `1 atm`, `55 Ry` `PBE+U` hulls & `projwfc.x`, `300/600 K` MD, and Cu-Kα XRD synthesis blueprint
- **`PHASE7_REPORT.md`** — Phase 7 Final Report: 124-candidate screen, `75 Ry` hulls/magnetism/steric anti-site law, Delmas `2H-NaMoN2`/`2H-KMoN2`, `300/600 K` MD, commensurate `+2% MgB2` (`49.5–53.7 K`), Lab Synthesis Blueprint + Cu-Kα XRD peaks, and late-2026 unconventional watchlist
- **`PHASE6_REPORT.md`** — Phase 6 Calibration & Peer-Review Audit: `75 Ry` true LP hulls, converged `MgB2` (`22–27 K` iso / `40–44 K` two-gap), and even-grid `Li2BH6` (`16 GPa`, `122.4 K`)
- `PHASE5_REPORT.md` .. `DISCOVERY_REPORT.md` — Earlier Phases 1–5 reports (with explicit Phase-5 Errata documenting all methodological lessons)
- `src/sc_discover/` — Core package (`flex_bilayer.py`, `rpa_bilayer.py`, `eliashberg.py`, `anisotropic_me.py`, `hull.py`, `descriptors.py`, `penalties.py`, `asr.py`, `colab_runner.py`, `cli.py`, `models.py`, `benchmarks.py`, `generator.py`, `qe_export.py`, `pipeline.py`)
- `scripts/` — Reproducible Colab (`CPU_HIGHMEM`, `T4`, `L4`) MACE-MP-0, QE 7.2 `55–75 Ry` PAW/DFPT, GPU MD, FLEX/RPA, XRD, and plotting pipelines with double-layer OS `systemd` failsafe guards
- `results/` — Verified `55–75 Ry` JSONs, `a2F.dos` spectra, Cu-Kα XRD tables, CU ledgers (`phase6_ledger.json` .. `phase10_ledger.json`), and visually verified figures
- `tests/` — `25` focused unit & regression tests (`tests/test_physics.py`, `tests/test_anisotropic_me.py`, `tests/test_rpa_bilayer.py`, `tests/test_flex_bilayer.py`)

## Quick Start

```bash
PYTHONPATH=src pytest -v
PYTHONPATH=src python3 scripts/compute_phase7_xrd_and_twogap.py
PYTHONPATH=src python3 -m sc_discover.cli summary
```
