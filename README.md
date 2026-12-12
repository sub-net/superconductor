# Ambient-Pressure Superconductor Discovery Pipeline (`sc-discover`)

Open-source computational discovery and verification pipeline for ambient-pressure high-$T_c$ superconductors, combining 2025–2026 arXiv failure-mode audits, exact Matsubara Migdal-Eliashberg numerics, GPU atomistic screening + 300 K MD + competing-phase $H(P)$ hulls (`MACE-MP-0` + `phonopy`), and first-principles **Quantum ESPRESSO** (`pw.x`, `dos.x`, `projwfc.x`, `ph.x` DFPT, crystal ASR, and `q2r.x`/`matdyn.x` ab-initio $\alpha^2 F(\omega)$).

![114-Crystal Ambient-Pressure Discovery Landscape](results/master_landscape_114.png)

## Overnight Verification Highlights (114 Crystals Screened, 11.66 CU Spent)

1. **Uncalibrated Ab-Initio EPC Benchmark Reproduced Within 1.2–3.0 K:**
   - Full `2×2×2` BZ Quantum ESPRESSO 7.2 DFPT + `q2r.x`/`matdyn.x` $\alpha^2 F(\omega)$ on cubic $Fm\bar{3}m$ **`InB2C8`** gave $\lambda = 1.960$, $\omega_{\log} = 463.7\text{ K}$, $\omega_2 = 743.3\text{ K}$ ($\sigma = 0.020\text{ Ry}$).
   - Feeding $\alpha^2 F(\omega)$ into our exact Matsubara Migdal-Eliashberg solver yields **$T_c^{\text{ME}} = 91.6\text{ K}$** ($\mu^* = 0.10$) and **$84.8\text{ K}$** ($\mu^* = 0.13$) — matching Li et al., *PRB* 109, 144509 (2024) (`94.6 K` / `86.0 K`) with zero free parameters (`78.7 K` even under RPA $\mu^* = 0.16$).
2. **DFPT-$\Gamma$-ASR + 300 K MD Verified Novel Candidates (`0` arXiv hits):**
   - **`PbB3C7`**: All 30 optical modes strictly real at $\Gamma$ after exact crystal ASR (`+4.69` to `+34.50 THz`), intact at 300 K NVT MD (`0.255 Å` B–C RMSD), `+38%` higher $N(E_F)$ than `96 K` `TlB2C8` (`0.1244 st/eV/at/sp`), and uncalibrated $\Gamma$-point QE 7.2 EPC $\lambda_\Gamma = 1.11\text{–}1.84$, $\omega_{\log} = 814\text{ K}$ (full 4-$q$ BZ pending).
   - **`SnB3C7`**: All 30 optical modes real at $\Gamma$ (`+4.71 THz`), `+51%` higher $N(E_F)$ than `TlB2C8`, but borderline soft at 300 K (`0.504 Å` RMSD).
   - **`NH4SrB6C6`**: All 48 B–C–Sr–N cage modes strictly real at $\Gamma$ (`+2.24 THz`; `-3.60 THz` modes are `98.6%` pure H libration of the $T_d$ $\text{NH}_4^+$ rotor), rock-solid at 300 K MD (`0.101 Å` RMSD, lead-free).
   - **`KInB4C16`**: Zero B–B bonds, non-toxic, 300 K MD `0.235 Å`, `N(E_F) = 0.0871` matching `TlB2C8` — DFT-electronic verified, DFPT pending.
   - **`InB12` ($Pm\bar{3}$ icosahedral vs $Fm\bar{3}m$ $UB_{12}$ audit):** Both polymorphs are endothermic (`+248.6` / `+245.7 meV/at`) against real $\alpha$-$\text{B}_{12}$ + bct-In; $Pm\bar{3}$ passes $\Gamma$-DFPT (`39/39` modes real, `+8.19 THz` min optical) with `44%` In $5p$ hybridization (`~20–35 K` ceiling — crossed off for `>77 K`).
3. **Failure Mode 4 Proven Live (MLIP Kohn-Anomaly Blind Spot):**
   - `MACE-MP-0` predicted `KB3C3` dynamically stable (`-0.01 THz`), whereas real QE 7.6 DFPT + crystal ASR exposed **6 genuine optical instabilities down to `-12.49 THz`** (`DFPT-FAILED`).
   - Exact crystal ASR also rescued `NaCaB6C6` (`+3.75 THz` min optical; raw `-4.62 THz` was pure grid-translation acoustic offset).
4. **Competing-Phase Convex Hull $H(P)$ (0–50 GPa):**
   - Exact LP against 29 competing phases (`MB6`, `MC2`, `cBN`, `C_diamond`, elements) reproduced experimental DAC stabilization for `SrB3C3`, `KCaB6C6`, and `NaSrB6C6` (`< 0 meV/at` by `12–16 GPa`), while showing 10-atom cages require `> 50 GPa` or non-equilibrium synthesis.

![300 K MD Stability and Uncalibrated QE 7.2 Ab-Initio a2F(omega)](results/md_300k_and_epc.png)

## Repository Layout

- `DISCOVERY_REPORT.md` — 30-second Morning Executive Briefing + full 5-round scientific audit
- `RESEARCH_2026.md` — Literature synthesis through December 2026
- `src/sc_discover/` — Core package:
  - `eliashberg.py` — Exact imaginary-axis linearized isotropic Migdal-Eliashberg solver, Allen-Dynes, and BKT/phase-stiffness ceiling
  - `penalties.py` — Four failure modes: RPA $\mu^*$ (`arXiv:2610.12563`), anharmonic/vertex (`arXiv:2608.14949`), hull reference-set risk (`arXiv:2611.39233`), and Failure Mode 4 MLIP Kohn-anomaly audit
  - `asr.py` — Exact iterative crystal Acoustic Sum Rule dynamical matrix verifier and species eigenvector analyzer for QE `.dyn` files
  - `colab_runner.py` — Failsafe Google Colab GPU runner with OS-level `systemd` hard-TTL killswitch, cold-kernel retry, and `try/finally` shutdown guard
  - `cli.py`, `models.py`, `benchmarks.py`, `generator.py`, `qe_export.py`, `literature.py`, `pipeline.py`
- `scripts/` — Reproducible Colab GPU (`MACE-MP-0`, `phonopy`, 300 K MD, $H(P)$ hull) and Quantum ESPRESSO (`7.6` & `7.2`) drivers + plotting script
- `results/` — Master 114-crystal CSV, relaxed CIFs, DFPT ASR audits, hull/$H(P)$/MD JSONs, ab-initio EPC outputs, overnight CU ledger, and plots
- `tests/test_physics.py` — 8 focused physics, crystal-ASR, geometry, and failsafe unit tests

## Quick Start

```bash
PYTHONPATH=src pytest -v
PYTHONPATH=src python3 -m sc_discover.cli summary
PYTHONPATH=src python3 -m sc_discover.cli benchmark
PYTHONPATH=src python3 -m sc_discover.cli inverse-design
```
