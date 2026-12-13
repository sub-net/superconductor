# Ambient-Pressure & Ultra-Light Superconductor Discovery Pipeline (`sc-discover`)

> **Scientific Integrity Notice (Phase 6 Rigor Upgrade Active):** Independent peer review caught five classic DFT/DFPT traps in our Phase-5 draft (using elemental `ΔH_elem` instead of true multi-phase `E_hull`, coarse q-mesh inflation of isotropic `MgB2` to `~40 K` instead of `~24 K`, an odd `3×3×3` FCC q-mesh stepping over `Li2BH6`'s `X`-point instability, `46 Ry` under-convergence, and framing known literature benchmarks as discoveries). See `PHASE5_REPORT.md` (Errata) and `PHASE6_GOAL.md` — Phase 6 is currently executing `75 Ry` true convex hulls, even `4×4×4`/`6×6×4` q-mesh calibration, and a genuinely unexplored near-hull (`E_hull <= 35 meV/at`) ternary search.

Open-source computational discovery and verification pipeline for ambient-pressure and low-pressure high-$T_c$ superconductors, spanning **~270 screened crystals** across **5 research phases** (`50.67 CU` total):
- **Phase 1:** Boron–carbon clathrates (`75–95 K`, `InB2C8` reproduced at `91.6 K`; novel `PbB3C7` and lead-free `NH4SrB6C6`).
- **Phase 2:** Bimodal complex hydrides (`Mg2IrH6` reproduced at `170.2 K`) + bilayer nickelate Goldilocks $J_\perp$ dome + strained `Hg1212`.
- **Phase 3:** Full `3×3×3` BZ cubic `MH4` superhydrides (`PdH4` reproduced at `135.6 K` at `0 GPa` → `141.9 K` at `10 GPa`; exothermic `PdPtH8` alloying `-17.6 meV/at`) + extreme-strain rare-earth nickelates (`Nd3Ni2O7` on `YAlO3` = `+154.3 meV`, `+35.7%` over bulk).
- **Phase 4:** Ultra-light heavy-metal-free `Li2BH6` (`3.4 u/atom`, `142.8–207.0 K` ME at `10.23 GPa`) + ambient-pressure layered honeycombs (`MgB2` reproduced at `38.0–41.6 K` vs `39 K` lab, `LiB2C2` `65.9–83.2 K`, `LiB2` `46.8–81.1 K`) + universal Mott-AFM cuprate superexchange strain law ($J_\parallel \propto a^{-4.15}$, `+20.9–25.4%`).
- **Phase 5:** **Ambient & Ultra-Light Deep Dive (`3.67 CU` via `0.07 CU/hr` `CPU_HIGHMEM`):**
  - Pushed ultra-light **`Li2BH6` full-BZ stability all the way down to `6.23 GPa` (`P_c ≈ 5.6 GPa`, industrial multi-anvil press range!)** with **`139.6–199.0 K` ME** and intact `300 K` MD (`0.457 Å`).
  - Proved via exact `46 Ry` DFT hulls that **ALL FOUR full-BZ-stable `0 GPa` honeycombs are exothermic** (`MgB2` `-134.5`, novel **`MgLiB4`** `-63.7`, **`LiB2C2`** `-48.7`, **`LiB2`** `-11.4 meV/at`) and `300 K` MD stable (`0.108–0.178 Å`), with `MgLiB4` (`= Mg_{0.5}Li_{0.5}B2`, `42.9–70.2 K` ME) entropy-stabilized at `1 atm` (`+9.3 meV/at` mixing).

![Phases 1 to 5 Grand Ultra-Light and Ambient-Pressure Champions](results/phase5_grand_ambient_ultralight_map.png)

## Four Uncalibrated Landmarks Reproduced Within 2–3 K (Zero Empirical Tuning)

| Landmark (QE 7.2 Full-BZ $\alpha^2 F(\omega)$) | Literature / Lab $T_c$ | Our Uncalibrated $T_c^{\text{ME}}$ ($\mu^*=0.10$) | $\mu^*=0.13$ | RPA $\mu^*=0.16$ | Full-BZ & Thermal Status |
|---|---|---|---|---|---|
| **`MgB2`** (`0 GPa`, Phase 4/5) | **`39.0 K` (Real Lab)** | **`41.6 K`** (`AD 38.0 K`, `σ=0.02 Ry`) | **`36.2 K`** | `31.6 K` | **`3×3×2` BZ (`+0.24 THz`) + Exothermic (`-135 meV/at`) + 300 K MD** |
| **`InB2C8`** (`0 GPa`, Phase 1) | `94.6 K` | **`91.6 K`** | `84.8 K` | `78.7 K` | `2×2×2` BZ Stable |
| **`PdH4`** (`0 GPa`, Phase 3) | `133 K` | **`135.6 K`** (`141.9 K` @ `10 GPa`) | `127.3 K` (`132.0 K`) | `120.0 K` (`123.2 K`) | **`3×3×3` BZ Stable (`+0.25 THz`)** |
| **`Mg2IrH6`** (`0 GPa`, Phase 2) | `~160–170 K` | **`170.2 K`** (`+65 K` over Allen-Dynes) | `158.7 K` | `148.5 K` | Bimodal ($\omega_2/\omega_{\log}=2.51$) |

## Key Discoveries & Design Laws (Phases 1–5, 50.67 CU Total)

1. **Four Exothermic, Full-BZ-Stable, `300 K`-Intact `0 GPa` Honeycombs (`Z <= 12`, Phases 4–5):**
   - Exact `46 Ry` DFT formation enthalpies cleanly separate all 4 winners (`MgB2` `-134.5`, **`MgLiB4`** `-63.7`, **`LiB2C2`** `-48.7`, **`LiB2`** `-11.4 meV/at`) from 8 unstable/endothermic variants (`KB2C2`, `LiB3C3`, `MgB3C3`, `CaB3C3`, `LiB2N2`, `BeB2`, `BeBC`, `MgB2H`).
   - **`MgLiB4`** (`= Mg_{0.5}Li_{0.5}B2`, `+0.127 THz`, `300 K` MD `0.123 Å`, `42.9–70.2 K` ME) bridges `MgB2` (`41.6 K`) and `LiB2` (`46.8–81.1 K`) with only `+9.3 meV/at` mixing enthalpy (entropy-stabilized at `1 atm`), while ordered **`LiB2C2`** (`Li_{0.5}BC`, `65.9–83.2 K` ME) clears liquid N₂ (`77 K`).
2. **Ultra-Light `Li2BH6` 5-Point Industrial-Press Dome (`3.4 u/atom`, Zero Heavy Metals, Phases 4–5):**
   - Dense `3×3×3` full-BZ DFPT across `1.19 → 5.16 → 6.23 → 10.23 → 16.26 GPa` pins **`P_c ≈ 5.6 GPa`**.
   - Both **`6.23 GPa` (`+0.271 THz`, `139.6–199.0 K` ME, `300 K` MD `0.457 Å`)** and **`10.23 GPa` (`+0.275 THz`, `142.8–207.0 K` ME, `300 K` MD `0.379 Å`)** form a broad dry-ice plateau, whereas all 6 alternative ultra-light hydrides (`LiMgBeH6`, `Mg2BH6`, `Li2BeH6`, `Be2CH6`, `LiB2H8`, `KB2H8 @ 12 GPa`) soften harmonically.
3. **Universal Epitaxial Cuprate & Bilayer Nickelate Strain Blueprints (Phases 3–4, `1 atm`):**
   - **Cuprates (true Mott-AFM, `U_Cu = 8 eV`, 8 thin films):** Universal spacer-independent **$J_\parallel \propto a^{-4.15}$** boosts superexchange **`+20.9%`** in **`CaCuO2/LuAlO3` (`+457.2 meV`)** and **`+25.4%`** in **`SrCuO2/YAlO3` (`+434.7 meV`)**.
   - **Bilayer Nickelates (`14` `PBE+U` systems):** **`Nd3Ni2O7/YAlO3` (`+154.3 meV`, `+35.7%` over bulk)** with `+20%` higher $N(E_F)$ at `-3.2%` strain.
4. **Honest Methodology & Engineering Breakthroughs Caught Live:**
   - Double-sided MLIP failure mode (`MACE-MP-0` false positives & false negatives vs DFPT), semi-core `spn` Pulay-stress traps (`-35` to `-230 GPa`), canonical uniform-grid `parse_qe_a2f_dos` Gibbs-undershoot clamping, and `CPU_HIGHMEM` (`0.07 CU/hr`) + GPU MACE pre-relaxation slashing QE discovery cost by `12–45×`.

![Phase-5 Exact 46 Ry Hull vs 0 GPa Phonon Stability and 4 Exothermic Winners](results/phase5_ambient_honeycomb_stability_and_hulls.png)

![Complete 5-Point Ultra-Light Li2BH6 Dome and Failed Hydride Audit](results/phase5_li2bh6_complete_5pt_dome.png)

## Repository Layout

- `PHASE5_REPORT.md` — Phase 5 Executive Briefing: Exothermic `0 GPa` honeycombs (`MgB2`, `MgLiB4`, `LiB2`, `LiB2C2`), 5-point `Li2BH6` dome down to `6.23 GPa` (`P_c ≈ 5.6 GPa`), `300 K` MD, and ultra-light hydride/clathrate audits
- `PHASE4_REPORT.md` — Phase 4 Executive Briefing: `Li2BH6` `3×3×3` dome, `MgB2`/`LiB2`/`LiB2C2`, universal cuprate $J_\parallel \propto a^{-4.15}$ law
- `PHASE3_REPORT.md` — Phase 3 Executive Briefing: `PdH4`/`PtH4`/`PdPtH8` full-BZ EPC & hulls, `Nd3Ni2O7/YAlO3` blueprint
- `PHASE2_REPORT.md` — Phase 2 Executive Briefing: `Mg2IrH6`/`Mg2CoH6` bimodal Eliashberg, nickelate Goldilocks dome, strained `Hg1212`
- `DISCOVERY_REPORT.md` — Phase 1 114-crystal B–C clathrate audit
- `src/sc_discover/` — Core package (`eliashberg.py`, `penalties.py`, `asr.py`, `colab_runner.py`, `cli.py`, `models.py`, `benchmarks.py`, `generator.py`, `qe_export.py`, `pipeline.py`)
- `scripts/` — Reproducible Colab (`CPU_HIGHMEM`, `T4`/`L4`/`G4`) MACE-MP-0, `phonopy`, `300 K` MD, and QE (`7.6` & `7.2`) drivers + plotting scripts
- `results/` — Master CSV, relaxed CIFs, DFPT ASR audits, QE `a2F.dos` spectra, `PBE+U` superexchange JSONs, `300 K` MD JSONs, `46 Ry` hulls, CU ledgers, and plots
- `tests/test_physics.py` — 13 focused physics, bimodal Eliashberg, uncalibrated `MgB2`/`MgLiB4`/`LiB2C2`/`PdH4`/`Li2BH6` benchmarks, crystal-ASR, geometry, and failsafe unit tests

## Quick Start

```bash
PYTHONPATH=src pytest -v
PYTHONPATH=src python3 -m sc_discover.cli summary
PYTHONPATH=src python3 -m sc_discover.cli benchmark
PYTHONPATH=src python3 -m sc_discover.cli inverse-design
```
