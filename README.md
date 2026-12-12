# Ambient-Pressure Superconductor Discovery Pipeline (`sc-discover`)

Computational discovery and verification pipeline for ambient-pressure high-$T_c$ superconductors, grounded in 2025–2026 arXiv literature, exact Matsubara Migdal-Eliashberg numerics, GPU atomistic relaxation and phonon stability (`MACE-MP-0` + `phonopy`), and `Quantum ESPRESSO 7.6` PBE Kohn-Sham DFT.

![80-Crystal Ambient-Pressure Discovery Landscape (Rounds 1–3)](results/master_landscape_80.png)

## Key Findings (Rounds 1–3, 80 Crystals Screened)

1. **Standout novel candidates (`0` arXiv hits, MACE-stable, QE 7.6 DFT metallic — DFPT phonon check pending):**
   - **`SnB3C7`** (`N(E_F) = 0.1362 st/eV/at/sp`, `3.00 st/eV/cell`, `15%` Sn $5p$ at $E_F$) and **`PbB3C7`** (`0.1244 st/eV/at/sp`, `2.74 st/eV/cell`, `12%` Pb $6p$ at $E_F$) deliver **+51% and +38% higher Fermi-level DOS than `96 K` `TlB2C8`** (`0.0901`, `1.98`).
   - Molecular ammonium sodalite clathrates **`NH4PbB6C6`** (`3.14 st/eV/cell`), **`NH4SrB6C6`** (`2.95 st/eV/cell`, `Ef = -0.319 eV/at`, `w_log = 834 K`), and **`NH4CaB6C6`** (`2.91 st/eV/cell`, `Ef = -0.332 eV/at`, `w_log = 816 K`) match or exceed `RbPbB6C6` / `NaSrB6C6` with exothermic formation energy.
2. **Verified +1.5-valence B–C clathrates (matched published DFPT within ~3 K):**
   - Our blind pipeline hit `arXiv:2210.05042` full DFPT Eliashberg $T_c$ for `NaSrB6C6` (`72–82 K`) and `KCaB6C6` (`75 K`) within ~3 K, and reproduced `RbPbB6C6` (`arXiv:2512.05497`, `P_DFT = 0.00 GPa`).
3. **Proven MLIP Kohn-anomaly failure mode (live QE 7.6 DFPT proof):**
   - `MACE-MP-0` + `phonopy` predicted `KB3C3` (`-0.01 THz`) and `NaCaB6C6` (`-0.002 THz`) as stable, but real **Quantum ESPRESSO 7.6 DFPT (`ph.x`) caught 3 imaginary $\Gamma$ modes in both** (`-10.75 THz` in `KB3C3`, `-4.62 THz` in `NaCaB6C6`) — proving MLIP phonons cannot be trusted alone for heavily hole-doped covalent metals.
4. **Honest 293 K envelope:**
   - Exact Matsubara inverse design with 2026 RPA $\mu^*$ (`arXiv:2610.12563`) and anharmonic/nonadiabatic corrections (`arXiv:2608.14949`) shows that realistic $T_c \ge 293\text{ K}$ at 1 atm requires $\omega_{\log} \ge 1400\text{ K}$ and $\lambda \ge 2.36$ at low $N(E_F) \le 0.55\text{ states/(eV·atom·spin)}$.

![Quantum ESPRESSO 7.6 Electronic DOS](results/dos_comparison.png)

## Repository Layout

- `RESEARCH_2026.md` — Literature synthesis through December 2026 (web + `scribe-archive`)
- `DISCOVERY_REPORT.md` — Detailed Round-1/2 physics findings and DFT calibration
- `src/sc_discover/` — Core package:
  - `eliashberg.py` — Exact imaginary-axis linearized isotropic Migdal-Eliashberg solver, Allen-Dynes, and BKT/phase-stiffness ceiling
  - `penalties.py` — 2026 failure-mode models: RPA $\mu^*$ (`arXiv:2610.12563`), anharmonic/vertex corrections (`arXiv:2608.14949`), convex-hull reference-set risk (`arXiv:2611.39233`)
  - `benchmarks.py`, `generator.py`, `qe_export.py`, `literature.py`, `pipeline.py`
  - `colab_runner.py` — Failsafe Google Colab GPU runner with OS-level `systemd` hard-TTL killswitch + `try/finally` shutdown guard
- `scripts/` — Reproducible Colab GPU (`MACE-MP-0` + `phonopy`) and `Quantum ESPRESSO 7.6` PBE DFT drivers
- `results/` — Relaxed CIFs, phonon stability JSONs, QE 7.6 DFT outputs, CSV tables, and plots
- `tests/test_physics.py` — Physics, geometry, and failsafe unit tests

## Quick Start

```bash
PYTHONPATH=src pytest -v
PYTHONPATH=src python3 -m sc_discover.cli benchmark
PYTHONPATH=src python3 -m sc_discover.cli run --out results --top 20
PYTHONPATH=src python3 -m sc_discover.cli inverse-design
```
