# Ambient-Pressure Superconductor Discovery & Verification Report (Rounds 1–3)

Date: 2026-12-12
Repository: `Sub-Net-Public/superconductor`

## 1. Executive Summary

Across **80 ambient-pressure crystals** screened in Rounds 1–3 (`MACE-MP-0-medium float64` + 2×2×2 `phonopy` on Google Colab RTX PRO 6000 / A100 / L4, followed by **Quantum ESPRESSO 7.6** PBE Kohn-Sham DFT `pw.x` + `dos.x` + `projwfc.x` on 21 crystals and ab-initio DFPT `ph.x` checks), all protected by an OS-level `systemd` failsafe (`4,347.65 -> 4,339.53` compute units, **8.12 CU total**, `0` active sessions):

### A. Standout Novel Candidates (`0` arXiv hits, MACE-stable, QE 7.6 DFT metallic)

| Formula | Family | MACE $E_f$ (eV/at) | MACE $\omega_{\log}^{\text{DOS}}$ (K) | QE 7.6 $N(E_F)$ (st/eV/at/sp) | QE 7.6 $N(E_F)$ (cell) | C/B PDOS | Guest $p$ at $E_F$ | Notes & Next Verification Gate |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`SnB3C7`** | $Fm\bar{3}m$-derived (11 at) | +0.353 | 655 | **0.1362** | **3.00** | 2.66 | **15% Sn $5p$** | **+51% higher $N(E_F)$ than `96 K` `TlB2C8`**, lead-free; needs QE DFPT phonon check on forced B–B bond |
| **`PbB3C7`** | $Fm\bar{3}m$-derived (11 at) | +0.314 | 686 | **0.1244** | **2.74** | 2.52 | **12% Pb $6p$** | **+38% higher $N(E_F)$ than `96 K` `TlB2C8`**; needs QE DFPT phonon check on forced B–B bond |
| **`NH4PbB6C6`** | $\text{NH}_4^+$ sodalite (18 at) | -0.029 | 763 | 0.0873 | **3.14** | 2.78 | 1.5% | Beats `88 K` `RbPbB6C6` (`3.08`) in $N(E_F)$ with `+29%` stiffer phonon DOS; needs QE DFPT phonon check |
| **`NH4SrB6C6`** | $\text{NH}_4^+$ sodalite (18 at) | **-0.319** | **834** | 0.0820 | **2.95** | 2.75 | 0.7% | Strong exothermic stability, lead-free, $P_{\text{DFT}} = -1.67\text{ GPa}$, $N(E_F)$ above `NaSrB6C6` (`2.79`) |
| **`NH4CaB6C6`** | $\text{NH}_4^+$ sodalite (18 at) | **-0.332** | **816** | 0.0807 | **2.91** | 2.78 | 0.7% | Lead-free, exothermic, near-zero DFT stress (`-2.48 GPa`) |
| `TlB2C8` *(ctrl)* | $Fm\bar{3}m$ PRB 2024 | +0.634 | 624 | 0.0901 | 1.98 | 4.77 | 2% Tl $6p$ | Published `96 K` ambient-pressure benchmark (Li et al., PRB 109, 144509, 2024) |
| `NaSrB6C6` *(ctrl)* | $Pm\bar{3}$ sodalite (14 at) | -0.566 | 701 | 0.0997 | 2.79 | 2.85 | 0.5% | Blind pipeline matched `arXiv:2210.05042` (`72–82 K`) within ~3 K |
| `KCaB6C6` *(ctrl)* | $Pm\bar{3}$ sodalite (14 at) | -0.516 | 720 | 0.1000 | 2.80 | 2.83 | 0.6% | Blind pipeline matched `arXiv:2210.05042` (`75 K`) within ~3 K |
| `RbPbB6C6` *(ctrl)* | $Pm\bar{3}$ sodalite (14 at) | -0.028 | 591 | 0.1102 | 3.08 | 2.75 | 1.6% | Matched `arXiv:2512.05497` (`88 K`, exact `P_DFT = 0.00 GPa`) |
| `SrB3C3` *(ctrl)* | $Pm\bar{3}n$ synthesized | -0.643 | 635 | 0.0767 | 2.15 | 1.53 | 0.3% | Experimentally synthesized and quenchable to 1 atm (`43 K` DFT) |

*(Note on `NH4` clathrates: real `projwfc.x` shows H-orbital DOS at $E_F$ is `<0.15%`, proving $\text{NH}_4^+$ acts mainly as a steric +1 molecular spacer rather than providing direct H-orbital pairing.)*

## 2. Four Failure Modes Proven Live (Including Our Own MLIP False Positives!)

Alongside the three 2026 arXiv failure modes modeled in `src/sc_discover/penalties.py` (RPA $\mu^*$ suppression `arXiv:2610.12563`, anharmonic/nonadiabatic shifts `arXiv:2608.14949`, and convex-hull reference-set bias `arXiv:2611.39233`), our own DFPT calculations directly proved a **4th failure mode**:

- **Failure Mode 4 — MLIP blind spot to electronic Kohn anomalies:** `MACE-MP-0` (`phonopy`) predicted both **`KB3C3`** (`-0.010 THz`) and **`NaCaB6C6`** (`-0.002 THz`) as dynamically stable at 0 GPa. **Real Quantum ESPRESSO 7.6 DFPT (`ph.x`) caught 3 imaginary modes at $\Gamma$ in both:**
  - `KB3C3` (at exact `P = -0.08 GPa` PBE equilibrium): **`-10.75 THz` (`-358 cm⁻¹`)** — confirming `Di Cataldo et al. (PRB 2022)` and `Geng et al. (JACS 2023 / arXiv:2210.05042)` that 2 holes/`B3C3` triggers an electronic lattice instability invisible to short-range local MLIPs.
  - `NaCaB6C6`: **`-4.62 THz` (`-154 cm⁻¹`)** — confirming `Na+Ca` is too small for the sodalite cage in true DFT.
- **Consequence:** Every MACE-stable candidate (`SnB3C7`, `PbB3C7`, `NH4SrB6C6`, `NH4PbB6C6`, `NaSrB7C5`, `NaSrB8C4`) is strictly classified as **electronic-DFT-verified / DFPT-pending** until full ab-initio DFPT phonons pass with zero imaginary modes.

## 3. What MACE-MP-0 + Phonopy Already Rejected Across 80 Crystals

- **41/80 crystals** failed even classical harmonic stability at 0 GPa:
  - Interstitial-H clathrates (`SrB3C3H`..`KCaB6C6H2`): `-37` to `-42 THz`
  - Metastable ambient-pressure hydrides (`PdH4`, `PtH4`, `Al4H`, `Mg2IrH6`, `Mg2RhH6`): `-8.0` to `-31.5 THz`
  - 0 GPa tetrahedral borohydrides/carbohydrides (`KB2H8`..`BaBCH8`): `+81%` to `+147%` expansion, `-4.4` to `-11.6 THz`
  - Phosphonium clathrate (`PH4B2C8`): `-16.2 THz`
  - Small-guest clathrates (`LiCaB6C6`..`KMgB6C6`): `-1.7` to `-4.5 THz`
  - Vacancy honeycomb borocarbides (`LiB2C2`, `NaB2C2`, `KB2C2`): `-0.45` to `-1.80 THz` (whereas Mg-filled **`LiMgB2C2`** passed MACE at `0.00 THz` and QE 7.6 DFT as metallic, `N(E_F) = 0.615 st/eV/cell`).

## 4. Honest Room-Temperature (293 K) Ceiling and Next Frontier

Exact Matsubara inverse design (`sc-discover inverse-design`) shows that realistic $T_c \ge 293\text{ K}$ at 1 atm requires $\omega_{\log} \ge 1400\text{ K}$ and $\lambda \ge 2.36$ at low $N(E_F) \le 0.55\text{ st/(eV·at·sp)}$. High-throughput 2025–2026 DFT literature (*Nature Communications* 2025) likewise places the dynamically stable conventional ambient-pressure ceiling near **100–120 K**.

Immediate next computational targets in this repo:
1. Full ab-initio DFPT phonon verification of **`SnB3C7`**, **`PbB3C7`**, and **`NH4SrB6C6`**.
2. Zero-B–B-bond mixed-guest $Fm\bar{3}m$ clathrates (**`KPbB4C16`**, **`TlPbB4C16`**, **`RbPbB4C16`**) keeping the clean `8c/32f` $\text{B}_2\text{C}_8$ cage intact while hole-doping `PbB2C8`.

## 5. Artifacts & Reproducibility

- Unified 80-crystal table: `results/master_80_crystals.csv`
- Plots: `results/master_landscape_80.png`, `results/discovery_landscape.png`, `results/dos_comparison.png`
- Round 1–3 QE 7.6 DFT & DFPT outputs: `results/qe76_out/`, `results/round2_qe76_out/`, `results/round3_qe76_part1.json`, `results/round3_qe76_out/`, `results/kb3c3_dfpt_out/`
- Unit tests: `PYTHONPATH=src pytest -v` (6/6 passing)
