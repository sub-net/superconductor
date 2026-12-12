# Ambient-Pressure Superconductor Discovery Pipeline (`sc-discover`)

Open-source computational discovery and verification pipeline for ambient-pressure high-$T_c$ superconductors, spanning **~165 screened crystals** across **Phase 1 (B–C clathrates, `75–95 K`)** and **Phase 2 (complex hydrides + strained thin-film nickelates & Hg-cuprates, `133–170 K`)**. Combines 2025–2026 arXiv failure-mode audits, exact Matsubara Migdal-Eliashberg numerics, GPU atomistic screening + 300 K MD + $H(P)$ hulls (`MACE-MP-0` + `phonopy`), and first-principles **Quantum ESPRESSO** (`pw.x`, `PBE+U`, `dos.x`, `projwfc.x`, `ph.x` DFPT, crystal ASR, and `q2r.x`/`matdyn.x` ab-initio $\alpha^2 F(\omega)$).

![Phases 1 and 2 Verification Landscape](results/phase2_master_landscape.png)

## Phase 2 Highlights — Hunting Past 120 K (12.19 / 40.0 CU Spent)

1. **Frontier A — Bimodal Complex Hydrides (`Mg2IrH6` & `Mg2CoH6`, QE 7.2 Full-BZ $\alpha^2 F(\omega)$):**
   - **Uncalibrated `170 K` benchmark reproduced:** Full `2×2×2` BZ QE 7.2 DFPT + `q2r.x`/`matdyn.x` $\alpha^2 F(\omega)$ on $Fm\bar{3}m$ **`Mg2IrH6`** (`0 GPa`) gives $\lambda = 2.41$, $\omega_{\log} = 485\text{ K}$, $\omega_2 = 1218\text{ K}$ ($\omega_2/\omega_{\log} = 2.51$), yielding exact Matsubara **$T_c^{\text{ME}} = 170.2\text{ K}$** ($\mu^* = 0.10$) / **$158.7\text{ K}$** ($\mu^* = 0.13$) / **$148.5\text{ K}$** (RPA $\mu^* = 0.16$) — `+65 K` above Allen-Dynes (`104.7 K`) due to `50–61 THz` hydrogen modes.
   - **Symmetry law proven by QE 7.2 DFPT:** Asymmetric $F\bar{4}3m$ (`MgAlRuH6`, `MgAlOsH6`, `BeAlOsH6`, `MgScOsH6`, `MgLiOsH6`) and non-Mg cations (`Be2IrH6`, `Zn2IrH6`) all collapse (`-6.7` to `-25.4 THz`). Only centrosymmetric $Fm\bar{3}m$ with `Mg2+` keeps $\Gamma$ optical modes real (`Mg2IrH6` `+6.11 THz`, non-magnetic earth-abundant `Mg2CoH6` `+6.04 THz`, though `Mg2CoH6` softens at zone-boundary $L/X$ at `0 GPa`).
   - **Double-sided MLIP failure mode proven:** `MACE-MP-0` produces **both** false positives (`KB3C3`, `MgScOsH6`) **and** false negatives on complex hydrides (`Mg2IrH6` `-8.0 THz` vs DFPT `+6.1 THz`; bottle-stable `Mg2FeH6`/`Mg2RuH6`/`Mg2OsH6`).
2. **Frontier B — Bilayer Nickelate Goldilocks $J_\perp$ Dome & Strained `Hg1212` (`PBE+U`):**
   - **Direct strain A/B on `La3Ni2O7` (`I4/mmm`):** `-2.0%` compressive strain on `SrLaAlO4` (`a = 3.756 Å` vs bulk `3.833 Å`) boosts interlayer AFM superexchange $J_\perp$ by **`+20.7%`** (`+113.7` → **`+137.2 meV`**), matching published `120–160 meV` pairing glue.
   - **Goldilocks `Ni^{2.5+}` peak:** Electron-doping (`La3Ni2O6H`, `La3Ni2O6F`) collapses $J_\perp$ by `79–88%` (`+16.0` / `+29.1 meV`), while 33% hole-doping (`La2SrNi2O7`, `La2CaNi2O7`, `La2BaNi2O7` on `SLAO`) flips $J_\perp$ to **strong double-exchange ferromagnetism (`-83.7` to `-89.3 meV`)**.
   - **`Hg1212` (`HgBa2CaCu2O6`):** `-2.6%` compressive strain preserves AFM order (`|m| = 1.08 μB`) and raises metallic $N(E_F)$ by **`+41%`** (`0.88` → `1.24`).

![Frontier B Bilayer Nickelate Goldilocks Dome and Hg1212 Strain](results/phase2_frontier_b_superexchange.png)

## Phase 1 Highlights — Boron-Carbon Clathrates (114 Crystals, 11.66 CU Spent)

- **Uncalibrated `InB2C8` benchmark:** Full-BZ QE 7.2 $\alpha^2 F(\omega)$ + exact Matsubara ME reproduces `InB2C8` (`94.6 K` lit.) at **`91.6 K`** ($\mu^* = 0.10$) / **`84.8 K`** ($\mu^* = 0.13$) / **`78.7 K`** (RPA $\mu^* = 0.16$).
- **DFPT-$\Gamma$-ASR + 300 K MD verified novel candidates (`0` arXiv hits):**
  - **`PbB3C7`** (exact 6-op $R3m$): `+4.69 THz` $\Gamma$-ASR, `0.255 Å` 300 K MD RMSD, `+38%` higher $N(E_F)$ than `96 K` `TlB2C8`, $\Gamma$-EPC $\lambda_\Gamma = 1.11\text{–}1.84$, $\omega_{\log} = 814\text{ K}$.
  - **`NH4SrB6C6`** (lead-free): `+2.24 THz` cage modes (`98.6%` H-rotor saddle), `0.101 Å` 300 K MD RMSD.
  - **`InB12` ($Pm\bar{3}$ audit):** `+8.19 THz` $\Gamma$-ASR, `+248.6 meV/at` vs $\alpha$-$\text{B}_{12}$ + bct-In (`~20–35 K` ceiling).
- **Competing-phase $H(P)$ hull (0–50 GPa):** Reproduces DAC stabilization of `SrB3C3`, `KCaB6C6`, and `NaSrB6C6` by `12–16 GPa`.

![Bimodal Hydride a2F and Exact Matsubara Eliashberg Tc](results/phase2_x2mh6_epc.png)

## Repository Layout

- `PHASE2_REPORT.md` — Phase 2 Executive Briefing, hydride bimodal Eliashberg, nickelate Goldilocks dome, and strained `Hg1212`
- `DISCOVERY_REPORT.md` — Phase 1 114-crystal B–C clathrate audit
- `PHASE2_RESEARCH.md` & `RESEARCH_2026.md` — 2025–2026 literature syntheses
- `src/sc_discover/` — Core package (`eliashberg.py`, `penalties.py`, `asr.py`, `colab_runner.py`, `cli.py`, `models.py`, `benchmarks.py`, `generator.py`, `qe_export.py`, `pipeline.py`)
- `scripts/` — Reproducible Colab GPU (`MACE-MP-0`, `phonopy`, 300 K MD, $H(P)$ hull) and Quantum ESPRESSO (`7.6` & `7.2`) drivers + plotting scripts
- `results/` — Master CSV, relaxed CIFs, DFPT ASR audits, QE `a2F.dos` spectra, `PBE+U` superexchange JSONs, CU ledgers, and plots
- `tests/test_physics.py` — 9 focused physics, bimodal Eliashberg, crystal-ASR, geometry, and failsafe unit tests

## Quick Start

```bash
PYTHONPATH=src pytest -v
PYTHONPATH=src python3 -m sc_discover.cli summary
PYTHONPATH=src python3 -m sc_discover.cli benchmark
PYTHONPATH=src python3 -m sc_discover.cli inverse-design
```
