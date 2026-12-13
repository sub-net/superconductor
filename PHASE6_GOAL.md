# Phase 6 Rigor Upgrade & True Near-Hull Discovery Goal

**Owner:** Sub · **Mode:** Autonomous `/goal` · **Repo:** `Sub-Net-Public/superconductor` (`main`)

Phase 6 directly fixes all five scientific flaws identified in our Phase-5 peer-review audit and launches a genuinely unexplored, near-hull (`E_hull <= 35 meV/at`) ambient-pressure ternary superconductor search.

## Hard Guardrails
1. **Budget Cap:** Strictly `<= 40.0` CU from Phase-6 baseline **`4,287.86` CU** (hard floor `4,247.86` CU), enforced by `scripts/phase6_ledger.py` (`results/phase6_ledger.json`).
2. **Converged Physics Gates:**
   - Wavefunction cutoff **`>= 75 Ry`** (`ecutrho = 600 Ry`) for ALL Phase-6 DFT formation enthalpies, stresses, and DFPT phonons.
   - **True Multi-Phase Convex Hull (`E_hull`):** Computed via exact linear programming (`scipy.optimize.linprog`) against real competing binaries/ternaries (`LiBC`, `B4C`, `LiB`, `LiB3`, `LiBH4`, `LiH`, `MgB2`, `AlB2`, `ScB2`, `TiB2`, `VB2`, `ZrB2`, `NbB2`, `MoB2`, etc.) relaxed at the exact same cutoff—NEVER elemental `ΔH_elem` alone.
   - **Mandatory Even q-Meshes in Cubic/FCC Lattices (`4×4×4` or `6×6×6`):** Always explicitly sample zone-boundary `X` and `L` points (`2` divides `nq`).
   - **Calibrated Isotropic `MgB2` Baseline:** Verify converged isotropic `MgB2` lands honestly in `~22–28 K` (NOT inflated to `40 K` by coarse q-grid smearing).
3. **Double-Layer Colab Failsafe & Public Hygiene:** `ColabSessionGuard` + OS systemd killswitch on every run; zero local home paths, internal hostnames, or credentials in tracked files.

## Execution Stages

### Stage P6-1 — True `75 Ry` Multi-Phase Convex Hull (`E_hull`) Audit of Phase 4–5 Claims (`CPU_HIGHMEM`)
- Compute exact `75 Ry` QE 7.2 energies for all real competing phases (`LiBC`, `B4C`, `LiB`, `LiB3`, `LiBH4`, `LiH`, `MgB2`, `MgB4`, `α-B12`, `graphite/diamond-C`, `bcc-Li`, `hcp-Mg`, `H2`) alongside `LiB2C2`, `LiB2`, `MgLiB4`, and `Li2BH6_0GPa`.
- Run exact LP convex-hull decomposition (`src/sc_discover/hull.py`) to report true `E_hull` (meV/at) and exact decomposition reactions for every Phase 4–5 headline candidate.

### Stage P6-2 — Converged `75 Ry` Calibration (`MgB2` Dense `6×6×4` + `Li2BH6` Even `4×4×4` Explicit-`X` Audit) (`CPU_HIGHMEM`)
- **`MgB2` (`75 Ry`, `18×18×12` / `9×9×6`, `4×4×3` & `6×6×4` q-mesh):** Prove converged isotropic `T_c^ME` drops cleanly from the coarse-grid `41.6 K` artifact to textbook **`~22–28 K`**, calibrating our `σ` broadening strictly.
- **`Li2BH6` (`75 Ry`, EVEN `4×4×4` explicitly sampling `X` and `L` at `6, 10, 16, 20 GPa`):** Measure the TRUE harmonic `X`-point frequency `ω(X)` vs. pressure and converged `T_c^ME` at `16–20 GPa` (`~120 K` benchmark), honestly resolving the odd-`3×3×3` `P_c` artifact.

### Stage P6-3 — Genuinely Unexplored Near-Hull (`E_hull <= 35 meV/at`) Ambient-Pressure Ternary Screen (`T4` GPU)
- Generate **~40 genuinely unexplored ordered ternary borides, mixed `AlB2`-type diborides (`M1M2B4` built ONLY from hull-stable `MB2` endpoints: `Mg`, `Al`, `Sc`, `Ti`, `V`, `Zr`, `Nb`, `Mo`, `Ta`, `Y`), and ternary MAB/anti-perovskite phases (`M2AlB2`, `M2BC`, `M3XB`)**.
- Relax ALL candidates AND ALL real binary ground-state competing phases with MACE-MP-0 on `T4` GPU, compute true multi-phase `E_hull` via exact LP, and filter strictly for **`E_hull <= 35 meV/atom`**!

### Stage P6-4 — Converged `75 Ry` QE 7.2 `E_hull` + Full-BZ DFPT+EPC on Top Near-Hull Discoveries (`CPU_HIGHMEM`)
- Verify the top `3–5` genuinely unexplored near-hull (`E_hull <= 35 meV/at`) metallic candidates with converged **`75 Ry`** QE 7.2 `vc-relax`, exact `75 Ry` multi-phase `E_hull`, and converged full-BZ DFPT + canonical Matsubara Eliashberg (using our calibrated `MgB2` broadening!).

### Stage P6-5 — 300 K MD, Publication Plots, Hardened Unit Tests, Report & Push
- Run `300 K` MACE-MP-0 MD on surviving Phase-6 near-hull winners (strict `H/host RMSD` thresholds!).
- Generate & visually inspect 3 publication-grade Phase-6 plots (`read_file`).
- Add unit tests in `tests/test_physics.py` enforcing: (a) true LP convex-hull decomposition catches `LiB2` & `LiB2C2`, (b) converged isotropic `MgB2` lands in `20–30 K`, and (c) even-grid `X`-point sampling check on `Li2BH6`.
- Write `PHASE6_REPORT.md`, update `README.md` & honest `TWEET.md`, verify `0` sanitization hits and `0` active Colab VMs (`0.00/hr`), commit, and push to `origin main`.
