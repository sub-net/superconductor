# Ambient-Pressure Superconductor Discovery Pipeline (`sc-discover`)

Open-source computational discovery and verification pipeline for ambient-pressure high-$T_c$ superconductors, spanning **~200 screened crystals** across **3 research phases**:
- **Phase 1:** Boron–carbon clathrates (`75–95 K`, `InB2C8` reproduced at `91.6 K`; novel `PbB3C7` and lead-free `NH4SrB6C6`).
- **Phase 2:** Bimodal complex hydrides (`Mg2IrH6` reproduced at `170.2 K`) + bilayer nickelate Goldilocks $J_\perp$ dome + strained `Hg1212`.
- **Phase 3:** Full `3×3×3` BZ cubic `MH4` superhydrides (`PdH4` reproduced at `135.6 K` at `0 GPa` → **`141.9 K` at `10 GPa`**; exothermic `PdPtH8` alloying `-17.6 meV/at`) + extreme-strain rare-earth nickelates (**`Nd3Ni2O7` on `YAlO3` = `+154.3 meV`**, `+35.7%` over bulk).

![Phases 1 to 3 Unified Superconductor Roadmap](results/phase3_all_frontiers_summary.png)

## Three Uncalibrated Ambient-Pressure Landmarks Reproduced Within 2–3 K

| Landmark (`0 GPa`, QE 7.2 Full-BZ $\alpha^2 F(\omega)$) | Literature $T_c$ | Our Uncalibrated $T_c^{\text{ME}}$ ($\mu^*=0.10$) | $\mu^*=0.13$ | RPA $\mu^*=0.16$ | Full-BZ Status |
|---|---|---|---|---|---|
| **`InB2C8`** ($Fm\bar{3}m$, Phase 1) | `94.6 K` | **`91.6 K`** | `84.8 K` | `78.7 K` | `2×2×2` BZ Stable |
| **`PdH4`** ($Im\bar{3}m$, Phase 3) | `133 K` | **`135.6 K`** (`141.9 K` @ `10 GPa`) | `127.3 K` (`132.0 K`) | `120.0 K` (`123.2 K`) | **`3×3×3` BZ Stable (`+0.25 THz`)** |
| **`Mg2IrH6`** ($Fm\bar{3}m$, Phase 2) | `~160–170 K` | **`170.2 K`** (`+65 K` over Allen-Dynes) | `158.7 K` | `148.5 K` | Bimodal ($\omega_2/\omega_{\log}=2.51$) |

## Key Discoveries & Design Laws (Phases 1–3, 31.04 CU Total)

1. **Bilayer Nickelate Strain + Chemical-Pressure + Goldilocks Doping Blueprint (`14` `PBE+U` Systems at `1 atm`):**
   - Compressing `La3Ni2O7` from bulk (`+113.7 meV`) → `LAO` (`+128.3`) → `SLAO` (`+137.2`, lab `40–60 K`) → `YAlO3` (`+148.7`) → `LuAlO3` (`+154.8 meV`) raises interlayer AFM superexchange monotonically by **`+36.2%`**.
   - Chemical pressure (`La → Pr → Nd`) lifts both $J_\perp$ and $N(E_F)$: `Pr3Ni2O7/SLAO` (`+139.9 meV`, `N(EF)=0.70`) matches the `63 K` 2025–2026 MBE record, and **`Nd3Ni2O7` on `YAlO3` (`a = 3.710 Å`, `-3.2%`)** hits **`+154.3 meV`** with `+20%` higher carrier density than `-4.0%` `La3Ni2O7/LuAlO3`.
   - Electron-doping (`O→H/F`) destroys $J_\perp$ (`+16` / `+29 meV`), while 33% hole-doping (`La2(Sr/Ca/Ba)Ni2O7`) flips the bilayer **ferromagnetic (`-84` to `-89 meV`)**.
2. **Cubic `MH4` / `M1M2H8` Group-10 Law & Exothermic `Pd–Pt` Alloying:**
   - Across 11 soft-UPF crystals (`|P| < 0.6 GPa`), only `PdH4` (`+0.25 THz`, `135.6 K`) and `PtH4` (`+0.07 THz`, `22–36 K`) survive full-BZ DFPT at `0 GPa`.
   - Novel `PdPtH8` mixes **exothermically (`-17.6 meV/at` vs `PdH4 + PtH4`, `-87.7 meV/at` closer to the hull than `PdH4`)**, but B2 ordering triggers an $R$-point H-dimerization instability (`-8.6 → -16.4 THz`), pointing directly to **disordered solid-solution $\text{Pd}_{1-x}\text{Pt}_x\text{H}_4$** instead.
3. **Novel DFPT-$\Gamma$-ASR + 300 K MD Verified Clathrates (`0` arXiv hits):**
   - **`PbB3C7`** (exact 6-op $R3m$, `+4.69 THz` $\Gamma$-ASR, `0.255 Å` 300 K MD) and lead-free **`NH4SrB6C6`** (`+2.24 THz` cage, `0.101 Å` 300 K MD).
4. **Honest Failure-Mode Audits Caught Live:**
   - **Double-sided MLIP failure mode:** `MACE-MP-0` gives both false positives (`KB3C3`, `MgScOsH6`) and false negatives (`Mg2IrH6`, `Mg2CoH6`, bottle-stable `Mg2FeH6`/`Mg2RuH6`/`Mg2OsH6`).
   - **Semi-core Pulay-stress audit:** Hard `spn` UPFs (`Fe`, `Co`, `Ru`, `Os`) at `34–38 Ry` generate `-35` to `-230 GPa` Pulay stress — enforcing soft `-n-` UPFs + mandatory `|P| < 1 GPa` gates prevents fake stress-stabilized phases.

![Bilayer Nickelate Monotonic Strain Law and Pareto Map](results/phase3_nickelate_strain_blueprint.png)

![PdH4 vs PtH4 Full-BZ a2F and Exact DFT Formation Hull](results/phase3_mh4_epc_and_hulls.png)

## Repository Layout

- `PHASE3_REPORT.md` — Phase 3 Executive Briefing: `PdH4`/`PtH4`/`PdPtH8` full-BZ EPC & hulls, `Nd3Ni2O7/YAlO3` blueprint
- `PHASE2_REPORT.md` — Phase 2 Executive Briefing: `Mg2IrH6`/`Mg2CoH6` bimodal Eliashberg, nickelate Goldilocks dome, strained `Hg1212`
- `DISCOVERY_REPORT.md` — Phase 1 114-crystal B–C clathrate audit
- `src/sc_discover/` — Core package (`eliashberg.py`, `penalties.py`, `asr.py`, `colab_runner.py`, `cli.py`, `models.py`, `benchmarks.py`, `generator.py`, `qe_export.py`, `pipeline.py`)
- `scripts/` — Reproducible Colab GPU (`MACE-MP-0`, `phonopy`, 300 K MD, $H(P)$ hull) and Quantum ESPRESSO (`7.6` & `7.2`) drivers + plotting scripts
- `results/` — Master CSV, relaxed CIFs, DFPT ASR audits, QE `a2F.dos` spectra, `PBE+U` superexchange JSONs, CU ledgers, and plots
- `tests/test_physics.py` — 10 focused physics, bimodal Eliashberg, uncalibrated `PdH4` `3×3×3` benchmark, crystal-ASR, geometry, and failsafe unit tests

## Quick Start

```bash
PYTHONPATH=src pytest -v
PYTHONPATH=src python3 -m sc_discover.cli summary
PYTHONPATH=src python3 -m sc_discover.cli benchmark
PYTHONPATH=src python3 -m sc_discover.cli inverse-design
```
