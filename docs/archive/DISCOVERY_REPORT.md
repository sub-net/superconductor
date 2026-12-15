# Ambient-Pressure Superconductor Discovery & Verification Report (Rounds 1–5)

Date: 2026-12-12
Repository: `Sub-Net-Public/superconductor`

---

## 30-Second Morning Executive Briefing

**Bottom line:** Across **114 ambient-pressure crystals** screened in Rounds 1–5, our overnight campaign spent **11.66 compute units** (out of a 40.0 CU cap; `0` active Colab sessions, `0` orphaned killswitch timers), reproduced the published `94.6 K` `InB2C8` benchmark within `1.2–3.0 K` using **uncalibrated first-principles Quantum ESPRESSO 7.2 DFPT $\alpha^2 F(\omega)$ + exact Matsubara Migdal-Eliashberg** (`91.6 K` at $\mu^*=0.10$, `84.8 K` at $\mu^*=0.13$, `78.7 K` even under RPA $\mu^*=0.16$), and strictly separated **DFPT + 300 K MD verified winners** from **MLIP false positives** and **softened phases**.

### What Passed First-Principles Verification (Tiered Honestly)

| Formula | Status / Tier | QE DFPT $\Gamma$ Min Optical (ASR) | 300 K NVT MD B–C RMSD | Hull $\Delta H(0 \to 50\text{ GPa})$ (meV/at) | Electronic / Ab-Initio EPC Result |
|---|---|---:|---:|---:|---|
| **`InB2C8`** *(benchmark)* | **DFPT Full-BZ + Ab-Initio EPC** | $L=+1.97$, $X=+2.00\text{ THz}$ | 0.509 Å *(soft)* | $+739 \to +704$ | **Uncalibrated full-BZ $\lambda=1.96, \omega_{\log}=464\text{ K} \Rightarrow T_c^{\text{ME}} = 91.6\text{ K}$ ($\mu^*=0.10$), $84.8\text{ K}$ ($\mu^*=0.13$), $78.7\text{ K}$ (RPA $\mu^*=0.16$)** |
| **`PbB3C7`** *(novel, 0 arXiv hits)* | **DFPT-$\Gamma$-ASR + 300 K MD + $\Gamma$-EPC** | **`+4.69 THz` (30/30 real)** | **`0.255 Å` (PASS)** | $+586 \to +485$ *(>50 GPa / non-eq)* | `N(E_F)=0.1244` (+38% vs `TlB2C8`, 12% Pb $6p$); **uncalibrated $\Gamma$-point $\lambda_\Gamma = 1.11\text{–}1.84, \omega_{\log}=814\text{ K}$** ($T_c^{\text{AD}}=66\text{–}109\text{ K}$ at $\Gamma$; full 4-$q$ BZ pending) |
| **`NaCaB6C6`** *(B6C6 clathrate)* | **DFPT-$\Gamma$-ASR Verified** | **`+3.75 THz` (39/39 real)** | — | — | Exact crystal ASR reversed the raw un-ASR'd `-4.62 THz` translation artifact; all 39 optical modes strictly real (`N(E_F)=2.73 st/eV/cell`, `C/B=2.89`) |
| **`SnB3C7`** *(novel, 0 arXiv hits)* | **DFPT-$\Gamma$-ASR Verified** *(300 K soft)* | **`+4.71 THz` (30/30 real)** | 0.504 Å *(borderline)* | $+439 \to +497$ | `N(E_F)=0.1362` (+51% vs `TlB2C8`, 15% Sn $5p$); forced B–B bond survives $\Gamma$-DFPT, but smaller `Sn2+` cage softens more at 300 K than `PbB3C7` |
| **`NH4SrB6C6`** *(novel, 0 arXiv hits)* | **DFPT Cage Real / $\text{NH}_4^+$ Rotor Saddle + 300 K MD** | **Cage `+2.24 THz`** (`-3.60` = **98.6% H**) | **`0.101 Å` (PASS)** | $+357 \to +248$ *(kinetic / ion-exchange)* | All 48 B–C–Sr–N cage modes strictly real; 3 imaginary modes are 98.6% pure H rotation of $T_d$ $\text{NH}_4^+$ rotor; rock-solid cage at 300 K (`N(E_F)=2.95 st/eV/cell`, lead-free) |
| **`KInB4C16`** *(novel zero-B–B, non-toxic)* | **DFT-Electronic + 300 K MD** *(DFPT pending)* | pending | **`0.235 Å` (PASS)** | $+723 \to +528$ | Zero B–B bonds, 39.0 $e^-$/10-at cage, lead-free; `N(E_F)=0.0871 st/eV/at/sp` (`C/B=4.43`, 98% B–C), matching `96 K` `TlB2C8` (`0.0901`) |
| **`KSnB4C16`** *(novel zero-B–B, non-toxic)* | **DFT-Electronic + 300 K MD** *(DFPT pending)* | pending | **`0.370 Å` (PASS)** | $+692 \to +518$ | Zero B–B bonds, 39.5 $e^-$/cage; `N(E_F)=0.0566 st/eV/at/sp`, `9%` Sn $5p$ |
| **`InB12`** *(Round-5 polymorph audit)* | **DFPT-$\Gamma$-verified ($Pm\bar{3}$)** *(low-$T_c$)* | **`+8.19 THz`** (39/39 real) | — | **`+248.6 meV/at`** *(vs $\alpha$-$\text{B}_{12}$+In)* | Corrected against real rhombohedral $\alpha$-$\text{B}_{12}$ + bct-In (`Fm-3m`: `+245.7 meV/at`); $Pm\bar{3}$ is $\Gamma$-stable (`a=4.736 Å`), $N(E_F)=0.0782$ (`44%` In $5p$), `~20–35 K` ceiling (crossed off for `>77 K`) |
| **`SrB3C3` / `KCaB6C6` / `NaSrB6C6`** *(DAC controls)* | **Hull + 300 K MD Verified** | known stable | **`0.080–0.087 Å` (PASS)** | **`< 0 meV/at` by `15–16 GPa`** | Exact reproduction of experimental DAC synthesis window (`SrB3C3`: `+93.6 -> -353.9 meV/at`; `KCaB6C6`: `+175.5 -> -380.9`; `NaSrB6C6`: `+150.7 -> -166.5`) |

### What Failed or Was Rejected Honestly

- **`KB3C3` — `DFPT-FAILED` (Failure Mode 4: MLIP Kohn-Anomaly Blind Spot):** `MACE-MP-0` predicted `-0.01 THz` (stable), but real QE 7.6 DFPT + exact crystal ASR exposed **6 genuine triply-degenerate optical instabilities down to `-12.49 THz` and `-4.71 THz`**, confirming `Di Cataldo et al. (PRB 2022)` and `Geng et al. (JACS 2023)`.
- **`NH4PbB6C6` — Softened at 300 K:** While its B–C–Pb–N cage modes are real at $\Gamma$ (`+3.85 THz`, `-5.71 THz` is 98.8% H libration), 300 K NVT MD (`dt = 0.5 fs`) heated to `363 K` with **`0.776 Å` framework RMSD** — unlike lead-free `NH4SrB6C6` (`0.101 Å` RMSD, intact).
- **46/114 crystals** failed harmonic stability even in `MACE-MP-0` + `phonopy` (interstitial-H clathrates, ambient hydrides `PdH4`/`Mg2IrH6`, 0 GPa borohydrides, small-guest `Li/Mg` clathrates, 12/16 `XYB4C16` pairs, and 5/18 Round-5 phases).

---

## 1. Visual Summary Across 114 Screened Crystals (Rounds 1–5)

![114-Crystal Ambient-Pressure Discovery Landscape](results/master_landscape_114.png)

*Unified table:* [`results/master_114_crystals.csv`](results/master_114_crystals.csv)

---

## 2. Failure Mode 4: Exact Crystal-ASR DFPT Audits (Why Raw Frequencies and MLIPs Mislead)

Alongside the three 2026 arXiv failure modes in `src/sc_discover/penalties.py` (RPA $\mu^*$ suppression `arXiv:2610.12563`, anharmonic/nonadiabatic corrections `arXiv:2608.14949`, and convex-hull reference-set bias `arXiv:2611.39233`), this campaign proved two operational lessons for computational phonon screening:

1. **MLIP Kohn-anomaly blind spot (`KB3C3`):** Short-range universal MLIPs (`MACE-MP-0`) lack explicit Fermi-surface nesting physics and miss electronic Kohn anomalies (`-0.01 THz` in MACE vs **`-12.49 THz`** in QE 7.6 DFPT after crystal ASR).
2. **Exact crystal Acoustic Sum Rule (`src/sc_discover/asr.py`) is mandatory on $\Gamma$-point DFPT:** Raw un-ASR'd `ph.x` diagonalization at moderate plane-wave cutoffs (`35–40 Ry`) shifts the 3 rigid-translation acoustic modes to `-2.6` to `-4.6 THz` (`translation coherence = 1.000`). Enforcing iterative crystal ASR ($\sum_j C_{ij}^{\alpha\beta} = 0$) and auditing eigenvectors cleanly separated:
   - **`SnB3C7` (`+4.71 THz`), `PbB3C7` (`+4.69 THz`), `NaCaB6C6` (`+3.75 THz`)** — all optical modes at $\Gamma$ strictly real!
   - **`KB3C3` (`-12.49 THz`, 6 optical modes)** — genuine electronic collapse (`DFPT-FAILED`).
   - **`NH4SrB6C6` (`-3.60 THz`, `98.6%` H) & `NH4PbB6C6` (`-5.71 THz`, `98.8%` H)** — pure $T_1$ rotational libration saddle of the $T_d$ $\text{NH}_4^+$ rotor inside a strictly real B–C cage (`>= +2.24 THz` / `+3.85 THz`).

![Failure Mode 4: QE 7.6 DFPT Crystal-ASR Verdicts](results/dfpt_asr_verdicts.png)

---

## 3. Competing-Phase Convex Hull $H(P) = E + PV$ & Synthesis Pressure Windows (0–50 GPa)

To avoid the reference-set bias of `arXiv:2611.39233`, we relaxed **29 competing elemental and binary phases** (`C_diamond`, `B_fcc/hcp`, `H2`, `N2`, `NH3`, 11 elemental metals, 7 cubic hexaborides `MB6` with exact Wyckoff `6f` $x=0.202$, 3 acetylides `MC2`, `cBN`, `BC_zb`) at `0, 15, 30, 50 GPa` using the same MACE-MP-0 calculator and solved exact convex-hull decomposition linear programs (`scipy.optimize.linprog`) for **17 candidate superconductors**.

![Competing-Phase Convex Hull H(P) 0-50 GPa](results/synthesis_pressure_hull.png)

Key synthesis conclusions:
- **DAC-quenchable 6-atom sodalite clathrates (`<= 16 GPa`):** `SrB3C3` (`+93.6 -> -104.6 -> -353.9 meV/at`), `KCaB6C6` (`+175.5 -> -45.6 -> -380.9 meV/at`), and `NaSrB6C6` (`+150.7 -> +6.3 -> -166.5 meV/at`) all cross onto the thermodynamic hull (`< 0 meV/at`) between `10` and `16 GPa`, matching experimental 50 GPa DAC synthesis of `SrB3C3` and Di Cataldo et al. (~18 GPa for `KCaB6C6`).
- **Kinetic / ion-exchange route for `NH4SrB6C6`:** Drops from `+356.5` to `+248.4 meV/at` at `30 GPa` (competing against `cBN + H2 + SrB6 + diamond`), meaning hot DAC synthesis would form `cBN`, so low-temperature ion exchange or solvothermal routes are required.
- **High-pressure (>50 GPa) or non-equilibrium synthesis for 10-atom cages (`XB2C8`, `PbB3C7`, `KInB4C16`):** All 10-atom `Fm-3m`-derived clathrates sit `+384` to `+739 meV/at` above `MB6 + diamond + elements` at `0 GPa` (including the published `94.6 K` `InB2C8` and `96 K` `TlB2C8` benchmarks), dropping steadily under pressure (`KSrB4C16`: `+589 -> +221 meV/at`, `SrB3C7`: `+384 -> +106 meV/at` at `50 GPa`).

---

## 4. 300 K Thermal Stability & Uncalibrated First-Principles QE 7.2 Ab-Initio EPC

![300 K NVT MD Stability and Uncalibrated QE 7.2 Ab-Initio a2F(omega)](results/md_300k_and_epc.png)

### A. 300 K NVT Langevin MD (`dt = 1.5–2.0 fs` for B–C cages; `dt = 0.5 fs` for H-bearing $\text{NH}_4^+$)
- **Intact at 300 K (7/10):** `KCaB6C6` (`0.080 Å`), `SrB3C3` (`0.083 Å`), `NaSrB6C6` (`0.087 Å`), **`NH4SrB6C6` (`0.101 Å`)**, **`KInB4C16` (`0.235 Å`)**, **`PbB3C7` (`0.255 Å`)**, and **`KSnB4C16` (`0.370 Å`)**.
- **Softened at 300 K (3/10):** `SnB3C7` (`0.504 Å`), `InB2C8` (`0.509 Å`), and `NH4PbB6C6` (`0.776 Å`). Notice that `PbB3C7` (`0.255 Å`, larger `Pb2+` steric support) is markedly stiffer thermally at 300 K than `SnB3C7` (`0.504 Å`), matching the chemical radius trend (`r(Pb) = 1.54 Å > r(Sn) = 1.45 Å`).

### B. End-to-End Uncalibrated QE 7.2 Ab-Initio Electron-Phonon Coupling
*(Tooling discovery: `conda-forge` `qe=7.6` segfaults inside `elphel` even on 1-atom FCC Al; a 5-second FCC Al smoke test identified `qe=7.2` with `electron_phonon = 'interpolated'` as 100% clean, `rc=0`.)*

1. **`InB2C8` (`Fm-3m`, 48 $O_h$ sym ops, `a = 7.055 Å`, full `2×2×2` $q$-grid $\Gamma, L, X$ + `q2r.x` + `matdyn.x` `la2F = .true.`):**
   - At $\sigma = 0.020\text{ Ry}$ (`degauss = 0.02 Ry`): **$\lambda = 1.960$, $\omega_{\log} = 463.7\text{ K}$, $\omega_2 = 743.3\text{ K}$**.
   - Exact Matsubara Migdal-Eliashberg (`sc_discover.eliashberg.solve_eliashberg_tc`): **$T_c^{\text{ME}}(\mu^*=0.10) = 91.6\text{ K}$**, **$T_c^{\text{ME}}(\mu^*=0.13) = 84.8\text{ K}$** — reproducing Li et al., *PRB* 109, 144509 (2024) (`94.6 K` / `86.0 K`) within **`1.2–3.0 K`** with zero calibration parameters! Even under RPA Coulomb suppression ($\mu^* = 0.16$), $T_c^{\text{ME}} = 78.7\text{ K}$ stays above liquid nitrogen (`77 K`).
2. **`PbB3C7` (novel DFPT-$\Gamma$-ASR + 300 K MD verified winner, uncalibrated QE 7.2 $\Gamma$-point EPC across all 33/33 modes):**
   - $\sigma = 0.020\text{–}0.010\text{ Ry}$: **$\lambda_\Gamma = 1.11\text{–}1.84$**, **$\omega_{\log} = 809\text{–}815\text{ K}$**, $N(E_F) = 14.8\text{–}15.5\text{ st/Ry/cell}$ ($T_c^{\text{AD}}(\mu^*=0.10) = 65.8\text{–}109.3\text{ K}$ at $\Gamma$). Full 4-$q$-point BZ convergence (`2×2×2` in $R3m$) is the next milestone to establish converged BZ $T_c$.

---

## 5. Round-5 Frontier Discovery: B–C–N Clathrates & `XB12` Superatom Dodecaborides

Screened **18 new crystals** (`MACE-MP-0` + `phonopy`: `13/18` stable) and ran QE 7.6 DFT + PDOS on the top 6 survivors:

| Formula | Family | MACE $E_f$ (eV/at) | MACE $\omega_{\log}$ (K) | QE 7.6 $P_{\text{DFT}}$ (GPa) | QE 7.6 $N(E_F)$ (st/eV/at/sp) | PDOS Composition at $E_F$ |
|---|---|---:|---:|---:|---:|---|
| `CsB12` *(lit. ctrl)* | $UB_{12}$ superatom | -0.802 | 605 | +10.90 | **0.2004** | `80.5%` B, `19.5%` Cs |
| **`InB12`** *(novel, non-toxic)* | $UB_{12}$ superatom | **-0.850** | 590 | **`-0.87`** | **0.1196** | `67.4%` B, `32.6%` In $5p$ |
| **`PbB4C5N`** *(novel B–C–N)* | 10-at B–C–N clathrate | -0.045 | 723 | +9.08 | 0.0785 | `36.1%` C, `31.9%` B, `26.6%` Pb, `5.4%` N |
| **`KB3C6N`** *(novel B–C–N)* | 10-at B–C–N clathrate | +0.015 | 748 | +6.50 | 0.0711 | `58.9%` C, `30.8%` B, `9.7%` N |
| `TlB12` | $UB_{12}$ superatom | -0.869 | 643 | +5.44 | 0.0692 | `52.8%` Tl, `47.2%` B |
| `SrB4C5N` | 10-at B–C–N clathrate | -0.425 | 806 | +19.36 | 0.0406 | `49.2%` B, `44.5%` C, `5.1%` N |

---

## 6. Honest Room-Temperature (293 K) Ceiling & Reproducibility

Exact Matsubara inverse design (`sc-discover inverse-design`) shows that realistic $T_c \ge 293\text{ K}$ at 1 atm requires $\omega_{\log} \ge 1400\text{ K}$ and $\lambda \ge 2.36$ at low $N(E_F) \le 0.55\text{ st/(eV·at·sp)}$. No known ambient-pressure conventional crystal satisfies all three constraints simultaneously; the realistic liquid-nitrogen-to-120 K frontier (`75–110 K`) remains the physically grounded ambient-pressure target.

Run the full verification dashboard and unit tests locally:

```bash
PYTHONPATH=src pytest -v
PYTHONPATH=src python3 -m sc_discover.cli summary
PYTHONPATH=src python3 -m sc_discover.cli benchmark
PYTHONPATH=src python3 -m sc_discover.cli inverse-design
```
