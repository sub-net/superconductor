# Ambient-Pressure Superconductor Discovery Pipeline (`sc-discover`)

Open-source computational discovery and verification pipeline for ambient-pressure and low-pressure high-$T_c$ superconductors, spanning **~245 screened crystals** across **4 research phases**:
- **Phase 1:** Boron–carbon clathrates (`75–95 K`, `InB2C8` reproduced at `91.6 K`; novel `PbB3C7` and lead-free `NH4SrB6C6`).
- **Phase 2:** Bimodal complex hydrides (`Mg2IrH6` reproduced at `170.2 K`) + bilayer nickelate Goldilocks $J_\perp$ dome + strained `Hg1212`.
- **Phase 3:** Full `3×3×3` BZ cubic `MH4` superhydrides (`PdH4` reproduced at `135.6 K` at `0 GPa` → `141.9 K` at `10 GPa`; exothermic `PdPtH8` alloying `-17.6 meV/at`) + extreme-strain rare-earth nickelates (`Nd3Ni2O7` on `YAlO3` = `+154.3 meV`, `+35.7%` over bulk).
- **Phase 4:** Ultra-light heavy-metal-free **`Li2BH6` (`3.4 u/atom`, `142.8–207.0 K` ME at `10.23 GPa`, full `3×3×3` BZ stable `+0.275 THz`, 300 K MD intact)** + ambient-pressure layered honeycombs (**`MgB2` reproduced at `38.0–41.6 K` vs `39 K` lab**, **`LiB2C2` = `65.9–83.2 K`**, novel **`LiB2` = `46.8–81.1 K`**, all full-BZ + 300 K MD stable) + universal Mott-AFM cuprate superexchange strain law (**$J_\parallel \propto a^{-4.15}$**, `+20.9–25.4%`).

![Mott-AFM Cuprate Strain Law and Grand 4-Phase Map](results/phase4_mott_cuprate_jpar_and_grand_summary.png)

## Four Uncalibrated Landmarks Reproduced Within 2–3 K (Zero Empirical Tuning)

| Landmark (QE 7.2 Full-BZ $\alpha^2 F(\omega)$) | Literature / Lab $T_c$ | Our Uncalibrated $T_c^{\text{ME}}$ ($\mu^*=0.10$) | $\mu^*=0.13$ | RPA $\mu^*=0.16$ | Full-BZ Status |
|---|---|---|---|---|---|
| **`MgB2`** (`0 GPa`, Phase 4) | **`39.0 K` (Real Lab)** | **`41.6 K`** (`AD 38.0 K`, `σ=0.02 Ry`) | **`36.2 K`** | `31.6 K` | **`3×3×2` BZ Stable (`+0.244 THz`) + 300 K MD** |
| **`InB2C8`** (`0 GPa`, Phase 1) | `94.6 K` | **`91.6 K`** | `84.8 K` | `78.7 K` | `2×2×2` BZ Stable |
| **`PdH4`** (`0 GPa`, Phase 3) | `133 K` | **`135.6 K`** (`141.9 K` @ `10 GPa`) | `127.3 K` (`132.0 K`) | `120.0 K` (`123.2 K`) | **`3×3×3` BZ Stable (`+0.25 THz`)** |
| **`Mg2IrH6`** (`0 GPa`, Phase 2) | `~160–170 K` | **`170.2 K`** (`+65 K` over Allen-Dynes) | `158.7 K` | `148.5 K` | Bimodal ($\omega_2/\omega_{\log}=2.51$) |

## Key Discoveries & Design Laws (Phases 1–4, 47.00 CU Total)

1. **Ultra-Light `Li2BH6` Multi-Anvil Press Dome (`3.4 u/atom`, Zero Heavy Metals, Phase 4):**
   - Across `1.19 → 5.16 → 10.23 → 16.26 GPa`, full-BZ DFPT pins the harmonic stability onset at **`P_c ≈ 7.6 GPa`**.
   - At **`10.23 GPa`** (`a = 5.473 Å`), dense `3×3×3` full-BZ DFPT proves `+0.275 THz` stability and exact Matsubara **`T_c^ME = 142.8 K` (`0.02 Ry`) to `207.0 K` (`0.01 Ry`, `197.2 K` at `μ*=0.13`)**, with 300 K MACE-MP-0 MD confirming `BH6` octahedra stay intact (`RMSD = 0.379 Å` vs `0.677 Å` at `0 GPa`).
   - Exact `42 Ry` thermodynamics at `0 GPa`: `ΔH_elem = +108.9 meV/at` (`+296.8 meV/at` vs `2 LiH + α-B + 2 H2`), confirming a high-$P$ synthesis + release route.
2. **Ambient-Pressure (`0 GPa`) Layered `MgB2`-Class Honeycombs (Phase 4):**
   - **`LiB2C2`** (`= ordered Li_{0.5}BC`, `P = -0.55 GPa`, `bz_min = +0.177 THz`, `300 K` MD `0.178 Å`): ultra-stiff `B–C` $E_{2g}$ stretch (`ω_2 = 1,277 K`) yields **`65.9–83.2 K`** ME at `1 atm` (clearing liquid N₂ `77 K`, contingent on ordered deintercalation).
   - **`LiB2`** (novel, `P = +0.13 GPa`, `bz_min = +0.260 THz`, `300 K` MD `0.141 Å`): beats `MgB2` at every broadening (`46.8–81.1 K` ME).
   - `BeB2` (`-2.09 THz`), `BeBC` (`-11.21 THz`), and `MgB2H` (`-39.08 THz`) fail full-BZ DFPT.
3. **Universal Epitaxial Cuprate & Bilayer Nickelate Strain Blueprints (Phases 3–4, `1 atm`):**
   - **Cuprates (true Mott-AFM, `U_Cu = 8 eV`, 8 thin films):** Universal spacer-independent **$J_\parallel \propto a^{-4.15}$** law boosts superexchange **`+20.9%`** in **`CaCuO2/LuAlO3` (`+457.2 meV`)** and **`+25.4%`** in **`SrCuO2/YAlO3` (`+434.7 meV`)**.
   - **Bilayer Nickelates (`14` `PBE+U` systems):** Compressing `La3Ni2O7` bulk (`+113.7`) → `LuAlO3` (`+154.8 meV`) raises $J_\perp$ by `+36.2%`; **`Nd3Ni2O7/YAlO3` (`+154.3 meV`)** adds `+20%` higher $N(E_F)$ at milder `-3.2%` strain.
4. **Cubic `MH4`, Perovskite `LiMH3`, Noble-Metal `Li2MH6` & B–C Clathrate Audits (Phases 1–4):**
   - Exothermic `PdPtH8` alloying (`-17.6 meV/at` vs `PdH4 + PtH4`) points to disordered `Pd_{1-x}Pt_xH4`; all 4 cubic `Li(Pd/Pt/Ni/Cu)H3` perovskites fail at the zone boundary (`-10` to `-13 THz`) despite passing $\Gamma$; `Li2(Cu/Ag/Au)H6` reveals the exact relativistic `3d → 4d → 5d` stabilization trend (`-29.2 → -14.9 → -1.46 THz`); novel `PbB3C7` and `NH4SrB6C6` pass `Γ`-ASR + 300 K MD.
5. **Honest Methodology Audits Caught Live:**
   - Double-sided MLIP failure mode (`MACE-MP-0` false positives & false negatives vs DFPT), semi-core `spn` Pulay-stress traps (`-35` to `-230 GPa`), and Fourier-interpolation Gibbs-undershoot clamping enforced by unit tests.

![Dense 3x3x3 Li2BH6 Pressure Dome](results/phase4_li2bh6_pressure_dome.png)

![Ambient-Pressure Layered MgB2 Analogs](results/phase4_layered_mgb2_analogs.png)

## Repository Layout

- `PHASE4_REPORT.md` — Phase 4 Executive Briefing: `Li2BH6` `3×3×3` dome (`143–207 K` @ `10.2 GPa`), `MgB2`/`LiB2`/`LiB2C2` `0 GPa` honeycombs + 300 K MD, universal cuprate $J_\parallel \propto a^{-4.15}$ law
- `PHASE3_REPORT.md` — Phase 3 Executive Briefing: `PdH4`/`PtH4`/`PdPtH8` full-BZ EPC & hulls, `Nd3Ni2O7/YAlO3` blueprint
- `PHASE2_REPORT.md` — Phase 2 Executive Briefing: `Mg2IrH6`/`Mg2CoH6` bimodal Eliashberg, nickelate Goldilocks dome, strained `Hg1212`
- `DISCOVERY_REPORT.md` — Phase 1 114-crystal B–C clathrate audit
- `src/sc_discover/` — Core package (`eliashberg.py`, `penalties.py`, `asr.py`, `colab_runner.py`, `cli.py`, `models.py`, `benchmarks.py`, `generator.py`, `qe_export.py`, `pipeline.py`)
- `scripts/` — Reproducible Colab GPU (`MACE-MP-0`, `phonopy`, 300 K MD, $H(P)$ hull) and Quantum ESPRESSO (`7.6` & `7.2`) drivers + plotting scripts
- `results/` — Master CSV, relaxed CIFs, DFPT ASR audits, QE `a2F.dos` spectra, `PBE+U` superexchange JSONs, 300 K MD JSONs, CU ledgers, and plots
- `tests/test_physics.py` — 12 focused physics, bimodal Eliashberg, uncalibrated `MgB2`/`PdH4`/`Li2BH6`/`LiB2C2` benchmarks, crystal-ASR, geometry, and failsafe unit tests

## Quick Start

```bash
PYTHONPATH=src pytest -v
PYTHONPATH=src python3 -m sc_discover.cli summary
PYTHONPATH=src python3 -m sc_discover.cli benchmark
PYTHONPATH=src python3 -m sc_discover.cli inverse-design
```
