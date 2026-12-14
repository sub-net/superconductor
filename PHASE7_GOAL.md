# Phase 7 Extensive Autonomous Goal: Anti-Site-Proof Layered Nitrides, Flat-Band Kagome/Boride Frameworks, Epitaxial Thin-Film Strain & Two-Gap Anisotropic Superconductivity

**Owner:** Sub · **Mode:** Autonomous Overnight `/goal` · **Repo:** `Sub-Net-Public/superconductor` (`main`)

---

## Context & Why Phase 7 Exists

Phase 6 fixed every methodological flaw identified in peer review and calibrated our `75 Ry` Quantum ESPRESSO 7.2 pipeline to within `~1 K` of textbook condensed-matter benchmarks:
- **True `75 Ry` Multi-Phase LP Convex Hulls (`src/sc_discover/hull.py`):** Exposed `LiB2C2 (+244.1 meV/at)`, `LiB2 (+111.8 meV/at)`, `MgLiB4 (+65.3 meV/at)`, and `Li2BH6_0GPa (+411.7 meV/at)` while confirming `MgB2` (`-137.3 meV/at`), `NaMoN2` (`-188.9 meV/at` below `Na + MoN + N2`), `ScMoB4` (`-142.6 meV/at` below `ScB2 + MoB2`), and `AlScB4` (`-1.7 meV/at` below `AlB2 + ScB2`) as genuine `E_hull <= 0` ground states.
- **Calibrated `75 Ry` Isotropic `MgB2` (`4×4×2`, `24×24×12`):** `λ = 0.6539`, `ω_log = 795.2 K`, exact Matsubara ME **`T_c = 22.24–27.01 K`** (`σ = 0.010 Ry`, matching textbook isotropic `22–26 K`).
- **Even-Grid `75 Ry` `Li2BH6` Audit:** Exposed the exact zone-boundary `L = (0.5,-0.5,0.5)` imaginary instability below `~14 GPa` (`-8.64 THz` at `6 GPa`, `-5.86 THz` at `10 GPa` → `+4.07 THz` at `16 GPa`), reproducing published `T_c ≈ 122.4 K` (`112.2 K` at `μ* = 0.13`) at `16 GPa`.

**The Scientific Bottleneck Phase 7 Attacks:**
On-hull (`E_hull <= 30 meV/at`) single-phase bulk conventional non-hydrides hit a hard ~38–45 K ceiling unless we combine **four specific physical levers** that standard high-throughput screens miss:
1. **Steric Anti-Site Protection** in layered nitrides (`NaMoN2`, `KMoN2`, `RbMoN2`, `CaMo2N4`, intercalated `A_x M N X`) to unlock ordered `>38–55 K` superconductivity suppressed by disorder in `LiMoN2`.
2. **Flat-Band / van Hove Proximity** in synthesized & unexplored `P6/mmm` kagome borides/silicides (`A M3 B2`, `A M3 X2`) and `Pm-3` icosahedral `M B12` / covalent borocarbides (`E_hull <= 30 meV/at`).
3. **Epitaxial Thin-Film Strain (`-4%` to `+6%` at 1 atm!)** on our best on-hull layered winners to tune van Hove singularities directly onto `E_F` in realistic MBE/PLD films on `Al2O3`, `SiC`, `MgO`, or `SrTiO3` — zero diamond-anvil cell required.
4. **Two-Gap Anisotropic Eliashberg + Spin-Polarized (`nspin=2`) Magnetism Gate:** Quantifying the real `σ/π` or `d/p` multi-gap $T_c$ boost (calibrated on `MgB2`: `25 K → 39 K`) while rejecting ferromagnetic killers and explicitly flagging antiferromagnetic/spin-fluctuation unconventional-pairing regimes.

---

## Non-Negotiable Hard Guardrails

1. **Budget Cap:** Strictly `<= 60.0` CU total for Phase 7 (measured from the live balance at Phase-7 start, tracked atomically in `results/phase7_ledger.json` via `scripts/phase7_ledger.py`). Stop cleanly if `< 5.0` CU remains in the Phase-7 cap.
2. **Double-Layer Colab Failsafe & Zero Idle VMs:**
   - Every Colab session MUST use `ColabSessionGuard` (`src/sc_discover/colab_runner.py`, OS-level `systemd-run --user` killswitch + `try/finally` stop).
   - Use `T4` for GPU MACE-MP-0 screening & `300 K` MD (`~0.03–0.15 CU`), `CPU_HIGHMEM` (`0.07 CU/hr`) for `75 Ry` SCF hulls & spin-polarized checks, and `L4` (`n_cpu = 8, npool = 4`, never `n_cpu = 12`!) for `75 Ry` DFPT+EPC.
   - Verify `0` active Colab sessions, `0.00/hr` burn rate, and `0` stray `sc-colab-kill-*` systemd timers at completion.
3. **Converged Physics Gates (Zero Shortcuts):**
   - **Cutoff:** `ecutwfc >= 75 Ry`, `ecutrho >= 600 Ry` for ALL DFT hulls, magnetic checks, and DFPT phonons (fast `45 Ry` `vc-relax` permitted ONLY to generate starting geometries for `75 Ry` SCF + DFPT).
   - **DFPT Convergence Recipe (Phase-6 verified):** `n_cpu = 8, npool = 4, alpha_mix(1) = 0.3, conv_thr = 1.0d-11, tr2_ph = 1.0d-10`, hard assert zero `"convergence not achieved"` warnings and acoustic `Gamma` sanity check.
   - **True Multi-Phase LP Convex Hull (`E_hull`):** Every candidate MUST pass `E_hull <= 30 meV/atom` computed via `sc_discover.hull.compute_true_e_hull` against ALL competing elements, binaries, and known ternaries at `75 Ry`.
   - **Even q-Meshes:** Always sample zone boundaries (`X, L` in cubic; `A, M, L` in hex/trigonal).
   - **Magnetic Gate (`nspin = 2`):** Every transition-metal candidate MUST be tested with spin-polarized `75 Ry` DFT (`starting_magnetization = 0.5` FM and AFM) before claiming conventional s-wave superconductivity.
   - **Disorder Gate (`ΔE_antisite`):** Ordered layered ternaries MUST pass an explicit `2×2×1` supercell cation-swap anti-site defect check (`ΔE_antisite >= +0.50 eV` preferred for clean synthesis).
   - **Calibrated Eliashberg Broadening:** Always report exact canonical Matsubara ME at our `MgB2`-calibrated `σ = 0.010 Ry` (both `μ* = 0.10` and `0.13`) alongside two-gap anisotropic estimates when applicable.
4. **Public Repo Hygiene:** Zero local `/home/<user>` paths, internal hostnames, credentials, `.tar.gz`, or scratch artifacts in git. Visually inspect EVERY generated plot via `read_file` before committing.

---

## Execution Roadmap (7 Bounded, Verifiable Stages)

### Stage P7-0 — Finish & Publish Phase 6 Cleanly (If Pending)
- Verify Phase 6 Stage P6-4a (`LiMoN2`, `NaMoN2`, `KMoN2`, `CaRh3B2`), Stage P6-5 (`300 K` MD + 3 visually-inspected Phase-6 plots + hardened `tests/test_physics.py`), `PHASE6_REPORT.md`, `README.md`, and honest `TWEET.md` are committed, passing `pytest` 100%, and pushed to `origin main`.
- Snapshot starting CU balance into `results/phase7_ledger.json`.

### Stage P7-1 — Two-Gap Anisotropic Eliashberg Solver & Magnetism/vHs Analysis Toolkit (Local CPU, `0.00 CU`)
- Implement `src/sc_discover/anisotropic_me.py`: exact coupled two-band Matsubara Migdal–Eliashberg solver (`λ_σσ, λ_ππ, λ_σπ, λ_πσ`, `μ*_ij`) with `brentq` $T_c$ root-finding.
- Calibrate & unit-test directly on `MgB2` (`λ_σσ ≈ 1.01, λ_ππ ≈ 0.45, λ_σπ ≈ 0.21, λ_πσ ≈ 0.15` → isotropic average `λ = 0.654` gives `~24 K`, coupled two-gap gives **`~39–41 K`** with zero fudge factors!).
- Add `src/sc_discover/descriptors.py` for extracting `N(E_F)`, band-resolved `E_vHs - E_F` proximity, Stoner parameter proxy, and `ΔE_antisite` defect thermodynamics.
- Add unit tests in `tests/test_anisotropic_me.py` and verify `pytest` passes 100%.

### Stage P7-2 — Massive MACE-MP-0 GPU Screen of 120 Unexplored On-Hull Ambient Candidates (`T4` GPU, `~0.15 CU`)
Screen **three high-upside, genuinely under-explored ambient-pressure families** against ~80 real elemental/binary/ternary competing ground states via MACE-MP-0 + exact LP `E_hull`:
- **Family 1 — Anti-Site-Proof Layered Nitrides & Halide-Nitrides (~45 phases):**
  - `A M N2` (`R3m` / `P63/mmc`, `A = Li, Na, K, Rb, Cs, Cu, Ag`, `M = Ti, Zr, Hf, V, Nb, Ta, Cr, Mo, W`).
  - Electron-doped `A_0.5 M N Cl` / `A_0.5 M N Br` (`A = Li, Na, K, Ca, Sr`, `M = Zr, Hf, Ti, Nb, Ta` — building on `β-ZrNCl` `15 K` / `HfNCl` `25.5 K`!).
- **Family 2 — Kagome Flat-Band & Icosahedral Framework Ternaries (~45 phases):**
  - `P6/mmm` kagome `A M3 B2` and `A M3 Si2` / `A M3 Ge2` (`A = Ca, Sr, Ba, La, Y, Sc, Mg`, `M = Rh, Ir, Pd, Pt, Ru, Os, Nb, Mo`).
  - `Pm-3` superatomic icosahedral `M B12` (`M = K, Rb, Cs, Ca, Sr, Ba, Y, La, In, Tl`) and doped `M1_0.5 M2_0.5 B12`.
- **Family 3 — Covalent Borocarbides & Non-Buckling Diboride Superlattices (~30 phases):**
  - `M B C`, `M2 B C`, `M2 B2 C`, `M B2 C2` (`M = Mg, Ca, Sr, Ba, Sc, Y, La, Ti, Zr, Hf, V, Nb, Ta, Mo, W`), plus `M1 M2 B4` built strictly from flat-sheet `MB2` endpoints (`Mg, Al, Sc, Ti, Zr, Hf, V, Nb, Ta`).
- **Gate:** Rank all 120 candidates by `MACE E_hull`, keep ONLY **`E_hull <= 30 meV/atom`** and non-trivial metallicity, and select the **top 12 genuinely novel/under-tested candidates** for `75 Ry` DFT verification.

### Stage P7-3 — Exact `75 Ry` Multi-Phase `E_hull` + Spin-Polarized (`nspin=2`) Magnetism Gate + Anti-Site Disorder Gate (`CPU_HIGHMEM`, `~0.4 CU`)
- Run exact `75 Ry / 600 Ry` QE 7.2 SCF + competing-phase LP `E_hull` on the top 12 candidates from Stage P7-2 (reusing all 30+ Phase-6 `75 Ry` reference energies already cached!).
- Run **spin-polarized (`nspin = 2`, FM & AFM)** `75 Ry` DFT on every transition-metal candidate that passes `E_hull <= 30 meV/at`:
  - Reject strong ferromagnets (`|m| > 0.3 μ_B/atom` & `E_FM < E_NM - 5 meV/at`) as conventional s-wave killers.
  - Explicitly catalog near-magnetic / AFM spin-fluctuation candidates (`E_AFM < E_NM` or Stoner-enhanced `N(E_F)`) in a dedicated **Unconventional Pairing Watchlist**.
- Compute explicit **`ΔE_antisite`** (cation-swap defect formation energy in `2×2×1` supercells) on our top layered `A M N2` & `M1 M2 B4` winners to prove which spacers truly suppress the disorder that ruined `LiMoN2`!

### Stage P7-4 — Converged `75 Ry` Full-BZ DFPT + Calibrated Isotropic & Two-Gap Eliashberg on Top 4–6 Survivors (`L4` 8-core, `~4–6 CU`)
- Run our Phase-6-verified `75 Ry / 600 Ry` DFPT+EPC recipe (`n_cpu = 8, npool = 4, alpha_mix(1) = 0.3`, even q-mesh, `σ = 0.010 Ry` calibrated broadening, **1–2 crystals per bounded session** so zero timeouts occur!) on the top **4–6** non-magnetic, on/near-hull (`E_hull <= 30 meV/at`), disorder-resistant ambient-pressure survivors.
- Compute:
  - Full-BZ phonon stability (`bz_min >= -0.05 THz` across ALL high-symmetry zone boundaries!).
  - Exact isotropic Matsubara ME `T_c(μ* = 0.10, 0.13)` AND orbital-projected DOS (`projwfc.x`) to feed our `anisotropic_me.py` two-gap solver for layered `σ/π` or `d/p` winners!

### Stage P7-5 — Epitaxial Thin-Film Strain Engineering (`-4%` to `+6%` at 1 atm!) (`L4` 8-core, `~3–4 CU`)
- Take our **top 2 dynamically stable, on-hull layered ambient winners** (e.g., best `A M N2` nitride and best `MgB2`-family/kagome compound) and map biaxial in-plane epitaxial strain `ε_xx = ε_yy ∈ {-3%, 0%, +3%, +5%}` (relaxing `c` freely at `P_zz = 0` — exact physical condition of a thin film grown on a substrate at **1 atm**!):
  - Track `N(E_F, ε)`, van Hove peak crossing, full-BZ phonon stability (`bz_min(ε)`), and `75 Ry` `T_c^{ME}(ε)`!
  - Match the optimal stable strain `ε*` to real commercial single-crystal substrates (`Al2O3`, `SiC`, `MgO`, `SrTiO3`, `LaAlO3`, `YSZ`) with exact lattice-mismatch percentages (`< 1%`)!

### Stage P7-6 — Finite-Temperature (`300 K` & `600 K`) Thermal Stability + ZPE / Anharmonic Sanity Check (`T4` GPU, `~0.2 CU`)
- Run **10 ps `300 K` NVT MD** (and **5 ps `600 K` thermal-stress MD**) with GPU MACE-MP-0 on `2×2×2` supercells of every surviving Phase-7 winner:
  - Strict pass criterion: `host RMSD < 0.25 Å`, zero bond-breaking, zero phase drift, full crystal recovery on quench.
- Compute harmonic **Zero-Point Energy (`E_ZPE = ½ Σ ħω`)** from our `75 Ry` `.phdos` files to verify `E_hull(T=0, ZPE)` stays `<= 30 meV/at`!

### Stage P7-7 — Publication Synthesis, 4 Visually-Inspected Figures, Hardened Tests & Experimental Synthesis Blueprint (`0.00 CU`)
- Write `scripts/generate_phase7_plots.py` and **visually inspect ALL 4 plots via `read_file`**:
  1. `results/phase7_120_candidate_hull_landscape.png` — True LP `E_hull` landscape across all 120 candidates (Nitrides vs Kagome/Icosahedral vs Borocarbides) with the `30 meV/at` synthesis line.
  2. `results/phase7_antisite_and_magnetism_filter.png` — `ΔE_antisite` steric disorder-suppression curve (`Li → Na → K → Rb` in `A M N2`) + `nspin=2` magnetic stability map.
  3. `results/phase7_converged_75ry_epc_and_twogap.png` — Converged `75 Ry` `α²F(ω)`, isotropic vs two-gap anisotropic `T_c` (benchmarked against `MgB2` `25 K → 39 K`) for all Phase-7 DFPT winners.
  4. `results/phase7_epitaxial_strain_dome.png` — Ambient-pressure `T_c(ε)` & `bz_min(ε)` thin-film strain dome with matched commercial substrates (`SiC`, `MgO`, `SrTiO3`, `Al2O3`).
- Harden `tests/test_physics.py` & `tests/test_anisotropic_me.py` (100% pass).
- Write `PHASE7_REPORT.md` featuring:
  - A **30-second Plain-English Executive Briefing** at the top.
  - Full peer-review-proof tables (`75 Ry E_hull`, `ΔE_antisite`, `nspin=2` moment, `bz_min`, `λ`, `ω_log`, isotropic & two-gap `T_c`, `300 K` MD RMSD).
  - An **Actionable Lab Synthesis Blueprint** for the #1 ambient-pressure bulk and #1 epitaxial thin-film candidate (precursors, target temperature/atmosphere, substrate match, and exact X-ray diffraction `2θ` signature peaks!).
  - An honest **Unconventional / Non-BCS Watchlist** (magnetic/flat-band hits where DFT-Eliashberg isn't the right pairing mechanism and what experiment/DMFT/QMC test is needed next).
- Update `README.md` and `TWEET.md` (100% honest, plain-English, zero hype), run sanitization grep (`0` hits), verify `0` active Colab sessions (`0.00/hr`) & `0` systemd killswitch timers, commit atomically, and `git push origin main`.

---

## Success Criteria (What "Done" Means)
- Zero scientific hand-waving: every claim backed by `75 Ry` QE 7.2 outputs, true multi-phase LP `E_hull`, explicit even-grid zone-boundary phonons, `nspin=2` magnetism check, `ΔE_antisite` disorder check, and `300 K` MD.
- Total Phase-7 spend strictly `<= 60.0` CU with exact stage-by-stage ledger in `results/phase7_ledger.json`.
- `0` active Colab sessions, `0` stray timers, `100%` passing `pytest`, `0` sanitization leaks, and all code, plots, and reports pushed to `Sub-Net-Public/superconductor`.
