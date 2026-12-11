# Ambient-Pressure Superconductor Discovery Pipeline (`sc-discover`)

Computational discovery and verification pipeline for ambient-pressure high-$T_c$ superconductors, grounded in 2025–2026 arXiv literature, exact Matsubara Migdal-Eliashberg numerics, GPU atomistic relaxation and phonon stability (`MACE-MP-0` + `phonopy`), and `Quantum ESPRESSO 7.6` PBE Kohn-Sham DFT.

![26-Crystal Ambient-Pressure Discovery Landscape](results/discovery_landscape.png)

## Key Findings (Round 1 + Round 2)

1. **Verified non-toxic liquid-nitrogen B–C clathrates (0 GPa):**
   - `NaSrB6C6` (~68–83 K), `KCaB6C6` (~68–79 K), and novel `NaCaB6C6` (~56–72 K) pass 0 GPa `MACE-MP-0` relaxation, 2×2×2 `phonopy` dynamical stability (`0` imaginary modes), and `Quantum ESPRESSO 7.6` PBE DFT (`N(E_F) = 2.73–2.80 st/eV/cell`, C/B PDOS ratio `2.83–2.89` vs `1.53` in `SrB3C3`).
   - Our blind pipeline matched `arXiv:2210.05042` full DFPT Eliashberg $T_c$ for `NaSrB6C6` (`72–82 K`) and `KCaB6C6` (`75 K`) within ~3 K.
2. **Real phonons kill naive hype:**
   - Across 54 crystals screened in Round 1 and Round 2, `MACE-MP-0` + `phonopy` immediately rejected all interstitial-H clathrates (`-37` to `-42 THz`), ambient-pressure metastable hydrides (`-8` to `-31 THz`), 0 GPa tetrahedral `MB2H8`/`MBCH8` (`+81%` to `+147%` expansion), and under-sized `Li`/`Mg` clathrates (`-1.7` to `-4.5 THz`).
3. **Round 2 Van Hove & layered frontiers (15/28 dynamically stable at 0 GPa):**
   - Deep hole-doped B–C/B–C–N clathrates (`NaB3C3`, `KB3C3`, `NaCaB7C5`, `NaSrB7C5`, `NaSrB8C4`, `CaB4C2`, `NaSrB7C4N`) and Mg-stabilized layered honeycomb borocarbides (`LiMgB2C2`, `NaMgB2C2`) passed 0 GPa `phonopy` with zero imaginary modes.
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
