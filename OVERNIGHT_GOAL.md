# Overnight Research & Implementation Goal (`superconductor`)

Target repo: `https://git.exil.es/Sub-Net-Public/superconductor` (branch `main`)
Hardware: Local CPU + Google Colab GPU (`G4` -> `A100` -> `L4`) via failsafe `ColabSessionGuard`

## Hard Safety & Budget Guardrails (Non-Negotiable)

1. **Compute-unit ceiling:** Spend at most **40 compute units** across the entire overnight run (starting balance: `4,339.38` CU; stop allocating VMs if balance drops below `4,299.4` CU).
2. **Double-layer VM failsafe:** Every Colab allocation MUST use `ColabSessionGuard` (OS-level `systemd-run --user` hard-TTL killswitch `<= 25 min` armed BEFORE `colab new` + Python `try/finally` + signal cleanup).
3. **Single VM at a time:** Never run concurrent Colab sessions. Verify `colab sessions` shows `0 active` after every stage.
4. **Incremental checkpointing:** Record every stage (objective, status, CU spent, key metrics) in `results/overnight_ledger.json` and commit locally after each completed objective so zero work is lost on interruption.
5. **Scientific honesty rule:** Never claim dynamical stability from `MACE-MP-0` alone. Classify every candidate explicitly as `MACE-only`, `DFT-electronic-only`, `DFPT-Gamma-verified`, `DFPT-full-BZ-verified`, or `DFPT-FAILED`.
6. **Public repo hygiene:** Never commit local `/home/sub` paths, internal hostnames, credentials, or `.tar.gz`/`.pdos*` blobs to `Sub-Net-Public/superconductor`.

## Ordered Overnight Objectives

### Objective 1 — Definitive DFPT Phonon Verdict on `SnB3C7` and `PbB3C7`
- Run `scripts/run_snb3c7_dfpt.py` (`QE 7.6` PBE `vc-relax` to 0 GPa + full 33/33 $\Gamma$-point DFPT `ph.x`).
- Answer definitively whether the forced B–B bond in our `+51%` (`SnB3C7`) and `+38%` (`PbB3C7`) DOS leaders survives true DFT phonons at 0 GPa.
- If either passes $\Gamma$-point DFPT (`min >= -0.3 THz`), escalate to a `2×2×2` q-grid DFPT check (`Gamma, X, M, R`).

### Objective 2 — Zero-B–B-Bond Mixed-Guest `XYB4C16` Clathrates + `InB2C8`/`GaB2C8` Controls
- Round 4a already finished (`4/16` MACE-stable in `results/round4_gpu_out/`: **`KSnB4C16`**, **`KSrB4C16`**, **`KInB4C16`**, **`RbPbB4C16`**).
- Run `QE 7.6` PBE DFT (`pw.x` + `dos.x` + `projwfc.x`) on those 4 survivors plus **`InB2C8`** (`94.6 K`) and **`GaB2C8`** (`88.1 K`) controls (initialized at `a = 7.05 Å`).
- Run real `QE 7.6` $\Gamma$-point DFPT (`ph.x`) on the top 2 highest-$N(E_F)$ zero-B–B-bond `XYB4C16` survivors.

### Objective 3 — Real DFPT Phonon Verification of Ammonium Clathrates (`NH4SrB6C6`, `NH4CaB6C6`, `NH4PbB6C6`)
- Run `QE 7.6` `vc-relax` + $\Gamma$-point DFPT (`ph.x`) on `NH4SrB6C6` and `NH4PbB6C6` to prove whether $\text{NH}_4^+$ (`r = 1.48 Å`) stabilizes the +1.5 sodalite cage in true DFT (unlike small `NaCaB6C6`).

### Objective 4 — True Competing-Phase Convex Hull ($E_{\text{hull}}$), Synthesis Pressure Window ($H(P)$), and 300 K Thermal MD
- **Competing-phase hull (`MACE-MP-0` + `QE 7.6` PBE):** Relax competing binary/ternary ground states (`B4C`, `SrB6`, `CaB6`, `BaB6`, `KB6`, `RbB6`, `BN`, `SrC2`, `CaC2`, `diamond-C`, `graphite`, `NH3`, elemental `Sn/Pb/In/Ga/K/Rb/Sr/Ca`) with the exact same calculator and compute **real $E_{\text{hull}}$ (meV/atom)** for every top winner (addressing `arXiv:2611.39233`).
- **Synthesis pressure window ($H(P) = E + PV$ at 0, 15, 30, 50 GPa):** Compute the pressure at which each top metastable winner becomes thermodynamically competitive for diamond-anvil-cell synthesis and pressure-quenching to 1 atm.
- **Room-temperature thermal stability (300 K NVT MD):** Run 10 ps Langevin/Nosé-Hoover MD at `300 K` (`MACE-MP-0` on GPU, ~15 s/crystal) on all top DFPT-verified winners to verify the cage and guest stay intact at room temperature (RMSD + bond-preservation check).

### Objective 5 — End-to-End Uncalibrated Ab-Initio Electron-Phonon Coupling (`lambda`, `omega_log`, `Tc`)
- Fix and validate QE 7.6 `electron_phonon = 'simple'` (or `lambda_tetra`, avoiding the `a2Fsave` clash) on high-symmetry cubic **`InB2C8`** (`94.6 K` PRB 2024 benchmark) AND our #1 DFPT-verified novel winner.
- Extract real ab-initio $\lambda$, $\omega_{\log}$, and exact Matsubara Eliashberg $T_c$ (both standard $\mu^* = 0.10$ and 2026 RPA $\mu^*$) with zero Hopfield approximation.

### Objective 6 — Round 5 Frontier Exploration (If Budget <= 28 CU Spent)
- Search `scribe-archive` and web for latest 2025–2026 ambient-pressure `B–C–N` clathrates (e.g., zero-B–B-bond `Fm-3m` `XB2C7N` / `XB3C6N`) and `XB12` icosahedral superatoms (`CsB12`, `KB12`, `TlB12`, `InB12`, `BaB12`).
- Screen ~16 Round-5 crystals with MACE+`phonopy`, then verify top survivors with `QE 7.6` DFT + $\Gamma$-point DFPT.

### Objective 7 — Codebase Polish, Morning Executive Briefing & Public Push
- Add **Failure Mode 4 (MLIP Kohn-anomaly audit flag)**, real competing-phase hull support, and `sc-discover summary` CLI command to `src/sc_discover/`.
- Add targeted unit tests for Failure Mode 4, competing-phase hull calculation, and multi-round summary loading; confirm `PYTHONPATH=src pytest -v` passes 100%.
- Generate publication-grade morning plots (`master_landscape.png`, `dfpt_verdicts.png`, `synthesis_pressure_hull.png`, `md_300k_stability.png`).
- Put a 30-second **Morning Executive Briefing** at the top of `DISCOVERY_REPORT.md` clearly separating **DFPT + 300 K MD Verified Winners** vs **Rejected False Positives**, update `README.md` and `TWEET.md`.
- Verify `colab sessions` shows **0 active sessions** and `systemctl --user list-timers sc-colab-kill-*` shows **0 timers**.
- Push all verified results cleanly to `https://git.exil.es/Sub-Net-Public/superconductor` (`main`).

## Definition of Done
- Objectives 1–7 completed (or 40 CU budget cap reached cleanly with zero leaked VMs).
- `results/overnight_ledger.json` logs exact spend and verdicts for every stage.
- All tests green, `DISCOVERY_REPORT.md` has the Morning Executive Briefing, and `Sub-Net-Public/superconductor` (`main`) is up to date.
