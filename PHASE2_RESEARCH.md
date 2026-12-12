# Phase 2 Research Plan: Breaking Past the ~120 K Ambient-Pressure Ceiling

Date: 2026-12-12
Baseline Balance: `4,327.09` CU (Hard Phase-2 Spend Cap: `40.0` CU)
Element Policy: All elements allowed (including `Hg`, `Tl`, `Pb`, `Be`, `Os`, `Ir`, `Cd`, `As`, `Bi`) provided the crystal is genuinely dynamically and thermally stable at 1 atm.

## 1. Why Phase 1 Capped Out Around 90–100 K
In Phase 1 (114 screened crystals), we proved end-to-end with uncalibrated QE 7.2 full-BZ $\alpha^2 F(\omega)$ + Matsubara Migdal-Eliashberg that the best boron–carbon clathrates (`InB2C8`, `PbB3C7`, `NaSrB6C6`, `KCaB6C6`) sit in the **`75–96 K`** regime because B–C cage vibrations cap $\omega_{\log}$ at `460–815 K`. Exact Matsubara inverse design proves that pushing conventional superconductivity toward **`150–250+ K`** at 1 atm requires **hydrogen-driven phonons ($\omega_{\log} \ge 1000\text{–}1500\text{ K}$)** OR bypassing the phonon limit entirely via **unconventional electronic pairing**.

## 2. Two Parallel Phase-2 Frontiers (Grounded in 2025–2026 Literature)

### Frontier A — Ambient-Pressure Complex Hydrides & Pre-Compressed Light Cages (Conventional, Target 120–220 K)
1. **Carrier-Doped `XYMH6` ($F\bar{4}3m$ / $Fm\bar{3}m$ $K_2PtCl_6$ family):**
   - **Experimental anchor:** `Mg2FeH6`, `Mg2RuH6`, and `Mg2OsH6` are already **synthesized, air-stable 1 atm crystals** on the thermodynamic convex hull (`E_hull = 0 meV/atom`, 18 $e^-$/f.u. closed-shell `[MH6]^{4-}` octahedra). And in mid-2026, **`Mg2RhH6` was experimentally synthesized** (~30 GPa, `24–42 K`).
   - **2025 breakthrough (`arXiv:2507.19768`):** Replacing one `Mg2+` with `Al3+` in `Mg2FeH6` -> **`MgAlFeH6`** (19 $e^-$/f.u., isoelectronic to `160 K` `Mg2IrH6`) yields a dynamically stable ambient-pressure superconductor predicted near **`~130 K`**!
   - **Our Phase-2 hypothesis (untested `0`-arXiv-hit space):** Why did `Mg2IrH6` suffer `-40 K` RPA $\mu^*$ suppression (`arXiv:2610.12563`)? Because `Ir` 5d + H 1s creates a narrow high-DOS peak (`N(E_F) ~ 1.45`). By systematically screening **36 `XYMH6` & `X2MH6` compositions** across **4d/5d transition metals (`Fe, Ru, Os, Rh, Ir, Pt, Pd, Co`)** and **divalent + trivalent / heavy cations (`Mg, Be, Ca, Sr, Zn, Cd, Hg` + `Al, Ga, In, Tl, Sc, Y, La, Bi`)**, we hunt the exact sweet spot that combines:
     - **Low-to-zero $E_{\text{hull}}$ at 0 GPa** (inherited from `Mg2FeH6`/`Mg2RuH6`/`Mg2OsH6`),
     - **High H $1s$ PDOS fraction & $\omega_{\log} > 900\text{ K}$**,
     - **Moderate $N(E_F)$** to avoid severe RPA $\mu^*$ suppression (`arXiv:2610.12563`),
     - **Verified QE 7.2 DFPT stability (crystal ASR) + uncalibrated full-BZ $\alpha^2 F(\omega)$ + `dt=0.5 fs` 300 K MD**!
2. **Pre-Compressed Beryllium/Boron Hydride Cages (`XBeH8` & `Be-B-C` stiff cages):**
   - `LaBeH8` already hit `110 K` experimentally at `80 GPa`. We test heavy/large +1/+2/+3 guests (`BaBeH8`, `PbBeH8`, `TlBeH8`, `HgBeH8`, `SrBeH8`, `CsBeH8`) and stiff `Be`-substituted clathrates (`SrBeB2C3`, `PbBeB2C7`, `KBeB2C7`, `BeB2C2`) for 0 GPa stability.

### Frontier B — Unconventional Ambient-Pressure Superconductors (Electronic Pairing, Target 150–250+ K)
1. **Experimental 2025–2026 landmarks proving > 130 K at 1 atm is real:**
   - Pressure-quenched **`HgBa2Ca2Cu3O8+δ`** reached **`151 K` at 1 atm** (2025–2026 PQP breakthrough!).
   - Compressive epitaxial strain (`-2%` to `-3.5%` on `SrLaAlO4(001)`) stabilized **`La3Ni2O7` thin films** as **`40–60+ K` ambient-pressure superconductors** with zero external press, by straightening the apical Ni–O–Ni angle to `180°` and pushing the $d_{z^2}$ bonding band to $E_F$.
2. **Our Phase-2 unconventional computational testbed (QE `PBE+U` spin-polarized AFM vs FM):**
   - We build and relax **epitaxially strained (`a = b` locked to real substrates `SrLaAlO4` 3.756 Å / `LaAlO3` 3.79 Å / `YAlO3` 3.71 Å; `c` free!)** bilayer nickelates, **novel apical oxyhydrides & oxyfluorides** (`La3Ni2O6H`, `La3Ni2O6F`, `Pr3Ni2O7`, `La2SrNi2O6H`), and **Hg/Tl-cuprate oxyhydrides & oxyfluorides** (`HgBa2CaCu2O6` control, `HgBa2CaCu2O5H`, `HgBa2CaCu2O5F`, `TlBa2CaCu2O6H`, `HgBa2Sr2Ni2O7`)!
   - Measure **real first-principles unconventional $T_c$ drivers** directly from `PBE+U`:
     - Apical bond angle $\theta_{\text{M-O-M}}$ (`180°` check),
     - In-plane & interlayer **antiferromagnetic superexchange $J_\parallel, J_\perp$ (meV)** from `E(FM) - E(AFM)`,
     - Charge-transfer splitting and $d_{x^2-y^2} / d_{z^2}$ Fermi-level spectral weight!

## 3. Verification Gates (Zero Compromise)
Every Phase-2 candidate is graded strictly on:
1. `MACE-MP-0` + `2×2×2` `phonopy` (0 GPa harmonic pre-filter),
2. Real competing-phase convex hull $E_{\text{hull}}(0, 15, 30\text{ GPa})$ including real binary hydrides (`MgH2`, `BeH2`, `AlH3`, `CaH2`, `H2`, `Mg2FeH6`, `Mg2RuH6`, `Mg2OsH6`, metals),
3. Real **Quantum ESPRESSO 7.6** electronic DOS + H-1s PDOS + RPA $\mu^*$ (`arXiv:2610.12563`),
4. Real **Quantum ESPRESSO 7.2** DFPT phonons + exact crystal ASR (`src/sc_discover/asr.py`) + **uncalibrated full-BZ $\alpha^2 F(\omega)$ + Matsubara Migdal-Eliashberg $T_c$** (for Frontier A) AND **`PBE+U` AFM/FM superexchange $J$** (for Frontier B),
5. **300 K NVT MD** (`dt = 0.5 fs` for all H-bearing phases!),
6. Plus finishing the remaining 3 q-points on Phase-1 winner **`PbB3C7`** for exact full-BZ $T_c$.
