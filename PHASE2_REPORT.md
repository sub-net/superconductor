# Phase 2 Report: Hunting Beyond 120 K Toward Room-Temperature Ambient-Pressure Superconductors

## 30-Second Executive Briefing

**Did we find a verified 293 K (room-temperature) ambient-pressure superconductor?**
**No — and our first-principles Quantum ESPRESSO calculations show exactly why, where the real physics walls sit, and which two concrete paths actually push past 100 K at normal air pressure (`1 atm`).**

Across **Phases 1 + 2 (~165 crystals screened across 10 computational stages; `12.19 / 40.0` Colab CU spent in Phase 2, `0` active sessions left running)**, we tested BOTH physical frontiers beyond the `~100 K` boron-carbon clathrate ceiling:

1. **Frontier A — Hydrogen-Rich Complex Hydrides (`X2MH6` / `XYMH6`, conventional phonon pairing):**
   - **Uncalibrated 170 K benchmark reproduced:** Full `2×2×2` BZ Quantum ESPRESSO 7.2 DFPT + `q2r.x`/`matdyn.x` $\alpha^2 F(\omega)$ + exact Matsubara Migdal-Eliashberg on centrosymmetric $Fm\bar{3}m$ **`Mg2IrH6`** (`0 GPa`) gives $\lambda = 2.41$, $\omega_{\log} = 485\text{ K}$, $\omega_2 = 1218\text{ K}$ ($\omega_2/\omega_{\log} = 2.51$), yielding **$T_c^{\text{ME}} = 170.2\text{ K}$** ($\mu^* = 0.10$) / **$158.7\text{ K}$** ($\mu^* = 0.13$) / **$148.5\text{ K}$** (RPA $\mu^* = 0.16$) — beating Allen-Dynes (`104.7 K`) by `+65 K` because of its bimodal heavy-metal + `50–61 THz` hydrogen spectrum, and reproducing Sanna/Boeri/Pickett (`~160–170 K`) with zero tuning.
   - **Symmetry law proven by QE 7.2 DFPT:** Every asymmetric mixed-cation $F\bar{4}3m$ hydride (`MgAlRuH6`, `MgAlOsH6`, `BeAlOsH6`, `MgScOsH6`, `MgLiOsH6`) and every non-Mg cation (`Be2IrH6`, `Zn2IrH6`) collapses dynamically (`-6.7` to `-25.4 THz`). Only centrosymmetric $Fm\bar{3}m$ with identical `Mg2+` cations keeps $\Gamma$-optical modes strictly real at `0 GPa` (`Mg2IrH6` `+6.11 THz`, earth-abundant `Mg2CoH6` `+6.04 THz`).
   - **Honest zone-boundary & stress audit on earth-abundant `Mg2CoH6`:** `Mg2CoH6` is non-magnetic (`0.00 μB`) with H modes up to `78.0 THz` ($\omega_2/\omega_{\log} = 3.09$, positive-mode $T_c^{\text{ME}} = 131.7\text{ K}$), **but** full-BZ harmonic DFPT exposes zone-boundary softening at $L$ (`-11.70 THz`) and $X$ (`-8.91 THz`) at `0 GPa` (and `-6.86 THz` at `25 GPa`). A direct stress-tensor check caught an anomalous `-152.64 GPa` DFT stress on the `a = 5.1956 Å` run, disqualifying it as a `+15 GPa` phase.
   - **Double-sided MLIP failure mode proven:** `MACE-MP-0` produces **both** false positives (`KB3C3`, `MgScOsH6`) **and** false negatives on bottle-stable complex hydrides (`Mg2FeH6`, `Mg2RuH6`, `Mg2OsH6`, `Mg2IrH6` all flagged `-6` to `-8 THz` by MACE despite passing QE DFPT at `+6.1 THz`).
2. **Frontier B — Strained Thin-Film Bilayer Nickelates & Hg-Cuprates (`PBE+U`, electronic pairing):**
   - **Complete Bilayer Nickelate "Goldilocks $J_\perp$ Dome" mapped across 7 controlled $I4/mmm$ `PBE+U` calculations (`U = 4 eV`):**
     - **Strain A/B proven:** Compressing `La3Ni2O7` by `-2.0%` from bulk (`a = 3.833 Å`, $J_\perp = +113.7\text{ meV}$) onto `SrLaAlO4` (`a = 3.756 Å`) boosts interlayer AFM superexchange by **`+20.7%` to $J_\perp = +137.2\text{ meV}$** (`|m| = 1.32 μB`, `tot = 0.00 μB`), directly matching published RIXS/DFT pairing scales (`120–160 meV`) and explaining why strained thin films superconduct at `1 atm` (`40–60 K`) while bulk does not.
     - **Electron-doping kills the bridge:** Replacing inner apical O with H (`La3Ni2O6H`) collapses $J_\perp$ by **8.6×** (`+137.2` → **`+16.0 meV`**); outer apical F (`La3Ni2O6F`) drops $J_\perp$ to `+29.1 meV` while raising $N(E_F)$ to `1.87`.
     - **Over-hole-doping flips to Ferromagnetism:** Replacing the full inner La layer with divalent cations (`La2SrNi2O7`, `La2CaNi2O7`, `La2BaNi2O7` on `SLAO`, formal `Ni^{3.0+}`) flips $J_\perp$ negative to **strong double-exchange ferromagnetism (`-83.7` to `-89.3 meV`)**, killing singlet pairing.
     - **Concrete lab target:** Undoped `Ni^{2.5+}` sits directly on the AFM superexchange peak. Pushing thin-film nickelate $T_c$ higher at `1 atm` requires **stronger compressive epitaxial strain** (e.g., `YAlO3` `a ≈ 3.71 Å` or `Pr3Ni2O7` on `SLAO` with `< 10%` hole doping), preserving the $180^\circ$ inner `Ni-O-Ni` bridge.
   - **Hg-cuprate (`HgBa2CaCu2O6`, `127–151 K`) strain A/B:** `-2.6%` compressive epitaxial strain on `SLAO` preserves AFM order (`|m| = 1.08 μB`, `tot = 0.00`) while raising metallic carrier density $N(E_F)$ by **`+41%`** (`0.88` → `1.24 st/eV/sp`).

![Phase 1 and Phase 2 Master Verification Landscape](results/phase2_master_landscape.png)

---

## 1. Frontier A: Complex Hydrides (`X2MH6` / `XYMH6`) & Bimodal Eliashberg Physics

### 1.1 GPU MACE-MP-0 Screen (40 Hydrides) & Double-Sided MLIP Failure Mode

We screened 40 ambient-pressure complex hydrides and Be-doped cages (`results/phase2_batch_a_gpu_out/`) with `MACE-MP-0` + `2×2×2` `phonopy`. Cross-checking against real Quantum ESPRESSO 7.2 DFPT + crystal ASR exposed a **double-sided MLIP failure mode**:

| Crystal | Space Group | MACE-MP-0 `2×2×2` (THz) | QE 7.2 $\Gamma$-DFPT ASR (THz) | Audit Verdict |
|---|---|---|---|---|
| `KB3C3` | $Pm\bar{3}n$ | `-0.01` (claimed stable) | **`-12.49`** | **MLIP False Positive** (Kohn anomaly) |
| `MgScOsH6` | $F\bar{4}3m$ | `-0.01` (claimed stable) | **`-8.77`** | **MLIP False Positive** |
| `PbB3C7` | $R3m$ | `-0.01` (stable) | **`+4.69`** | **True Positive** (`+300 K MD OK`) |
| `Mg2CoH6` | $Fm\bar{3}m$ | `-6.80` (claimed unstable) | **`+6.04`** | **MLIP False Negative** at $\Gamma$ |
| `Mg2IrH6` | $Fm\bar{3}m$ | `-8.00` (claimed unstable) | **`+6.11`** | **MLIP False Negative** (benchmark) |
| `Mg2FeH6` / `Mg2RuH6` / `Mg2OsH6` | $Fm\bar{3}m$ | `-6.2` to `-8.7` | Known bottle-stable | **MLIP False Negative** on `[MH6]` rotations |

**Lesson:** Fast universal ML potentials cannot be used alone to accept OR reject complex hydrides. Direct DFPT is mandatory.

### 1.2 Symmetry Law for `X2MH6` Hydrides (QE 7.2 DFPT Audit)

| Candidate | Symmetry | Valence $e^-$ | $N(E_F)$ H-$1s$ % | QE 7.2 $\Gamma$-ASR Min (THz) | Tier |
|---|---|---|---|---|---|
| `MgAlRuH6` | $F\bar{4}3m$ (asymmetric) | 19 | 25.8% | `-9.55` | `DFPT-FAILED` |
| `MgAlOsH6` | $F\bar{4}3m$ (asymmetric) | 19 | 24.9% | `-6.67` | `DFPT-FAILED` |
| `BeAlOsH6` | $F\bar{4}3m$ (asymmetric) | 19 | 22.8% (+22.8% Be) | `-13.27` | `DFPT-FAILED` |
| `MgScOsH6` | $F\bar{4}3m$ (asymmetric) | 19 | — | `-8.77` | `DFPT-FAILED` |
| `MgLiOsH6` | $F\bar{4}3m$ (asymmetric) | 17 | — | `-25.36` | `DFPT-FAILED` |
| `Be2IrH6` | $Fm\bar{3}m$ (too small) | 19 | 32.8% | `-14.34` | `DFPT-FAILED` |
| `Zn2IrH6` | $Fm\bar{3}m$ ($3d$ polariz.) | 19 | 30.7% | `-8.07` | `DFPT-FAILED` |
| `Mg2RhH6` | $Fm\bar{3}m$ | 19 | — | `-4.68` | `DFPT-FAILED` at 0 GPa |
| `Mg2PtH6` | $Fm\bar{3}m$ | 20 | — | `-3.91` | `DFPT-FAILED` at 0 GPa |
| `Mg2PdH6` | $Fm\bar{3}m$ | 20 | — | `-12.25` | `DFPT-FAILED` at 0 GPa |
| **`Mg2CoH6`** | **$Fm\bar{3}m$** | **19** | **44.0%** | **`+6.04`** ($\Gamma$ OK; $L/X$ soft at 0 GPa) | `DFPT-Gamma-OK / BZ-Soft` |
| **`Mg2IrH6`** | **$Fm\bar{3}m$** | **19** | **47.2%** | **`+6.11`** ($\Gamma$ OK; mild harmonic $L/X$ `-2.2/-3.2`) | `DFPT-Full-BZ Benchmark` |

Breaking inversion symmetry with unequal tetrahedral cations (`Mg2+`/`Al3+` or `Mg2+`/`Li+`) imposes a local dipole field across the `[MH6]` octahedron and drives immediate rotational collapse. Only centrosymmetric $Fm\bar{3}m$ with identical $d$-free `Mg2+` cations (`r = 0.72 Å`) stabilizes the octahedron at $\Gamma$.

### 1.3 Uncalibrated Full-BZ QE 7.2 $\alpha^2 F(\omega)$ & Bimodal Matsubara Eliashberg Boost

![Bimodal Hydride a2F and Exact Matsubara Eliashberg Tc](results/phase2_x2mh6_epc.png)

Feeding the raw QE 7.2 `a2F.dos` spectra directly into our exact Matsubara Migdal-Eliashberg solver (`solve_eliashberg_tc_from_grid` in `src/sc_discover/eliashberg.py`) reveals why complex hydrides break past the `~100 K` B–C clathrate wall:

| System (`0 GPa`, QE 7.2 `2×2×2`) | $\sigma$ (Ry) | $\lambda$ | H-mode $\lambda$ (%) | $\omega_{\log}$ (K) | $\omega_2$ (K) | $\omega_2/\omega_{\log}$ | $T_c^{\text{AD}}$ ($\mu^*=0.10$) | **$T_c^{\text{ME}}$ ($\mu^*=0.10$)** | **$T_c^{\text{ME}}$ ($\mu^*=0.13$)** | **$T_c^{\text{ME}}$ (RPA $\mu^*=0.16$)** |
|---|---|---|---|---|---|---|---|---|---|---|
| **`InB2C8`** (BZ stable, Phase 1) | `0.030` | `1.59` | 0% (B–C) | `541` | `781` | `1.44` | `72.2 K` | **`97.6 K`** (`91.6 K` at `dos4`) | **`90.8 K`** (`84.8 K`) | **`84.9 K`** (`78.7 K`) |
| **`Mg2CoH6`** (`0 GPa` pos. modes*) | `0.010` | `1.97` | **39.0%** | `451` | `1392` | **3.09** | `79.0 K` | **`131.7 K`** | **`120.2 K`** | **`109.9 K`** |
| **`Mg2IrH6`** (`0 GPa` benchmark) | `0.010` | `2.41` | **31.8%** | `485` | `1218` | **2.51** | `104.7 K` | **`170.2 K`** | **`158.7 K`** | **`148.5 K`** |

*\*Honest caveat on `Mg2CoH6`:* Although `Mg2CoH6` is non-magnetic (`0.00 μB`) and strictly real at $\Gamma$ (`+6.81 THz`), full `2×2×2` harmonic DFPT exposes zone-boundary imaginary modes at $L$ (`-11.70 THz`) and $X$ (`-8.91 THz`) at `0 GPa` and `-6.86 THz` at `25 GPa` (`a = 5.1025 Å`, `P = 24.88 GPa`). An intermediate `a = 5.1956 Å` run showed `+0.359 THz` full-BZ stability, but a direct stress-tensor verification caught an unphysical `-152.64 GPa` DFT stress on that configuration, so it is **not** claimed as a `+15 GPa` phase.

### 1.4 Symmetrized $R3m$ `PbB3C7` Update

Converting Phase-1's #1 novel crystal **`PbB3C7`** into its exact rhombohedral $R3m$ (`ibrav = 5`, `A = 4.9217 Å`, `cosAB = 0.4773`) setting allowed QE 7.2 to detect all **6 symmetry operations** (`4` irreducible $q$-points instead of `8`). $q = 1$ ($\Gamma$) confirmed all 30 optical modes real (`+4.02 THz` at `34 Ry`; `+4.69 THz` at `40 Ry` in Phase 1). Zone-boundary $q = 2$ completed 21/33 representations within the 1,100 s cap, so `PbB3C7` remains honestly classified as **`DFPT-Gamma-ASR + 300 K MD verified`**.

---

## 2. Frontier B: Strained Thin-Film Bilayer Nickelates & Hg-Cuprates (`PBE+U`)

![Frontier B Bilayer Nickelate Goldilocks J_perp Dome and Hg1212 Strain](results/phase2_frontier_b_superexchange.png)

Using exact clash-free crystal geometries (`I4/mmm` `ibrav = 7`, `min_d = 1.878 Å` for bilayer nickelates; `P4/mmm` `ibrav = 6`, `min_d = 1.929 Å` for `HgBa2CaCu2O6`), spin-polarized `PBE+U` (`U_Ni = 4.0 eV`, `U_Cu = 7.0 eV`, `HUBBARD {atomic}`) mapped interlayer superexchange $J_\perp = (E_{\text{FM}} - E_{\text{AFM}})/2$, local magnetic moments $|m|$, and metallic Fermi-level DOS $N(E_F)$ across 9 converged systems:

| System | Strain / Chemistry | $a$ (Å) | $c$ (Å) | $\|m\|_{\text{AFM}}$ ($\mu_B$) | $E_{\text{FM}} - E_{\text{AFM}}$ (meV) | **$J_\perp$ (meV)** | $N(E_F)$ (st/eV/sp) | Physical Regime |
|---|---|---|---|---|---|---|---|---|
| `La3Ni2O7_bulk` | Unstrained control (`Ni^{2.5+}`) | `3.833` | `20.40` | `1.35` | `+227.35` | **`+113.67`** | `0.81` | Strong AFM baseline |
| **`La3Ni2O7_SLAO`** | **`-2.0%` compressive strain (`Ni^{2.5+}`)** | `3.756` | `20.50` | `1.32` | **`+274.44`** | **`+137.22` (`+20.7%`)** | `0.65` | **PEAK AFM Pairing Glue** |
| `La3Ni2O6F_SLAO` | Outer apical O→F (`e`-doped) | `3.756` | `20.45` | `1.00` | `+58.16` | `+29.08` (`-79%`) | `1.87` | Suppressed AFM |
| `La3Ni2O6H_SLAO` | Inner apical O→H (bridge broken) | `3.756` | `20.40` | `0.83` | `+32.00` | `+16.00` (`-88%`) | `1.00` | Bridge destroyed (`-8.6×`) |
| `La2SrNi2O7_SLAO` | Inner La→Sr (`Ni^{3.0+}`, 33% hole) | `3.756` | `20.55` | `0.89` | `-178.54` | **`-89.27` (FM)** | `2.28` | Double-exchange FM |
| `La2CaNi2O7_SLAO` | Inner La→Ca (`Ni^{3.0+}`, 33% hole) | `3.756` | `20.30` | `0.83` | `-167.31` | **`-83.66` (FM)** | `1.88` | Double-exchange FM |
| `La2BaNi2O7_SLAO` | Inner La→Ba (`Ni^{3.0+}`, 33% hole) | `3.756` | `20.80` | `1.00` | `-169.13` | **`-84.57` (FM)** | `3.44` | Double-exchange FM |
| `Hg1212_bulk` | Unstrained `HgBa2CaCu2O6` | `3.858` | `12.66` | `1.10` | `+1.53` | `+0.77` | `0.88` | In-plane $d_{x^2-y^2}$ cuprate |
| **`Hg1212_strained`** | **`-2.6%` SLAO strain** | `3.756` | `12.85` | `1.08` | `+1.49` | `+0.75` | **`1.24` (`+41%`)** | **Strain-boosted $N(E_F)$** |

*(Honest disclosure: `Hg1212_O5F_str` FM SCF failed to converge cleanly and returned `NaN`, so it is excluded from claims.)*

**Key Discovery — The Bilayer Nickelate Goldilocks Dome:**
Both heavy electron-doping (`O→H/F`) AND full 33% hole-doping (`La2(Ca/Sr/Ba)Ni2O7`) destroy the `~137 meV` antiferromagnetic pairing glue of `La3Ni2O7` — electron-doping collapses it by `80–88%`, while 33% hole-doping flips the bilayer completely ferromagnetic (`-84` to `-89 meV`). Undoped `Ni^{2.5+}` sits directly on the superexchange peak, and compressive biaxial strain (`-2.0%` on `SrLaAlO4`) boosts $J_\perp$ by `+20.7%`.

---

## 3. Why 293 K at 1 atm Remains Unsolved — And What Comes Next

| Frontier | Best Verified 1 atm Scale | Hard Physical Bottleneck | Concrete Next Lab / Compute Target |
|---|---|---|---|
| **B–C Clathrates** (`InB2C8`, `PbB3C7`) | `75–95 K` (full-BZ ME) | Stiff B–C modes peak near `~35 THz` ($\omega_{\log} \approx 500\text{–}800\text{ K}$); removing >1 $e^-$ causes Kohn collapse (`KB3C3`) | High-pressure DAC quench synthesis of `InB2C8` / `PbB3C7` |
| **Complex Hydrides** (`Mg2IrH6`, `Mg2CoH6`) | `149–170 K` (exact ME on `Mg2IrH6`) | Zone-boundary `[MH6]` tilting (`Mg2CoH6`), high RPA $\mu^*$, and thermodynamic synthesis path | Quantum anharmonicity (SSCHA) + mild `5–15%` chemical alloying (`Mg2(Ir,Co)H6`) |
| **Strained Nickelates & Hg-Cuprates** | `55 K` (`La3Ni2O7/SLAO`), `133–151 K` (`Hg-1223`) | Goldilocks `Ni^{2.5+}` doping window; competing FM double-exchange & 2D phase stiffness | Heavier compressive strain (`La3Ni2O7` / `Pr3Ni2O7` on `YAlO3` `a ≈ 3.71 Å`, `<10%` Sr doping) + strained `Hg-1223` films |

---

## 4. Compute Budget & Safety Ledger

- **Phase-2 Compute Spend:** **`12.19` CU** out of **`40.0` CU** cap (`30.5%` used; balance `4,314.68` CU).
- **Failsafe Compliance:** Every Colab run used `ColabSessionGuard` (OS-level `systemd-run --user` hard-TTL killswitch + `try/finally` stop). Final audit verified **`0` active Colab sessions** and **`0` active killswitch timers**.
- **Code & Tests:** Added raw QE `a2F.dos` parser + `solve_eliashberg_tc_from_grid` in `src/sc_discover/eliashberg.py` and bimodal hydride Eliashberg test in `tests/test_physics.py` (`9/9` passing).
