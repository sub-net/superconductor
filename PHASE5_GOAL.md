# Phase 5 Extensive Sleep-Shift Goal: Ambient-Pressure & Ultra-Light Superconductors

**Owner:** Sub · **Mode:** Autonomous `/goal` (Sleep Shift) · **Repo:** `Sub-Net-Public/superconductor` (`main`)

## Hard Guardrails
1. **Budget Cap:** Strictly `<= 40.0` Colab compute units from Phase-5 baseline **`4,291.53` CU** (hard floor `4,251.53` CU), enforced programmatically by `scripts/phase5_ledger.py` (`results/phase5_ledger.json`).
2. **Double-Layer Failsafe:** Every Colab session MUST use `ColabSessionGuard` (OS-level `systemd-run --user` killswitch + `try/finally` stop). Prefer `G4` (48 vCPUs, ~4× faster QE per CU) -> `L4` -> `A100` for QE DFPT, and `T4` -> `L4` for GPU MACE-MP-0 MD. Respect 120 s cooldown between consecutive Colab allocations.
3. **Zero Pulay-Stress & Canonical Parsing Gate:** Soft `-n-`/`-s-`/`-dn-` UPFs only, verify `|P - P_target| < 2 GPa` on every crystal, and compute EVERY Eliashberg $T_c^{\text{ME}}$ exclusively via canonical `sc_discover.eliashberg.parse_qe_a2f_dos` (uniform frequency grid, zero-clamped Gibbs lobes).
4. **Honest Science & Escalation:** Only flag a room-temperature breakthrough if full-BZ DFPT (`ω_min > 0`), 300 K MD (`intact`), and RPA $\mu^* = 0.16$ Matsubara Eliashberg all agree. Zero fake hype.
5. **Public Repo Hygiene:** Zero local home-directory paths, internal hostnames, credentials, `.tar.gz`, or `tmp/` in tracked files.

## Research Objectives

### Stage P5-1 — Ultra-Light `A2MH6` / `A1A2MH6` Ambient-Pressure (`0 GPa`) Chemical-Precompression Screen
Test whether chemical precompression / steric tuning locks `Li2BH6`-class ultra-light `BH6`/`BeH6`/`CH6` octahedra (`Z <= 20`, `2.9–7.1 u/atom`, zero heavy metals) dynamically stable at **`0.00 GPa` (`1 atm`)**:
- `LiKBH6` (`11e`, `F-43m`), `K2BH6` (`11e`, `Fm-3m`), `LiMgBeH6` (`11e`, `F-43m`), `Mg2BH6` (`13e`, `Fm-3m`), `Li2BeH6` (`10e`, `Fm-3m`), `Be2CH6` (`14e`, `Fm-3m`).
- Full `2×2×2` BZ QE 7.2 DFPT + interpolated EPC (`44 Ry`, soft UPFs).

### Stage P5-2 — Ultra-Light `XB2H8` (`Fm-3m` `LaH10`-like Borohydrides, `3.3–6.3 u/atom`)
Explore the `15e` (`1 hole/f.u.`) borohydride clathrate family (`KB2H8` `134–146 K` @ `12 GPa` lit benchmark + ultra-light `LiB2H8` `3.3 u/atom`) at **`0 GPa`** and **`10–12 GPa`**:
- `KB2H8` (`12 GPa` landmark + `0 GPa` quench), `LiB2H8` (`10 GPa` + `0 GPa`), `2×2×2` full-BZ QE 7.2 DFPT + EPC + exact Matsubara ME.

### Stage P5-3 — Ambient-Pressure (`0 GPa`) Heavy-Metal-Free Layered Honeycombs (`MgB2` / `LiB2C2` Super-Family)
Push beyond Phase-4's `MgB2` (`38–42 K`), `LiB2` (`47–81 K`), and `LiB2C2` (`66–83 K`, `+0.177 THz`, 300 K MD `0.178 Å`) at **`0.00 GPa` (`1 atm`)**:
- `KB2C2` (`K_{0.5}BC`, `0.50 hole/BC`), `MgB3C3` (`Mg_{0.33}BC`, `0.33 hole/BC`), `CaB3C3` (`Ca_{0.33}BC`, `0.33 hole/BC`), `LiB3C3` (`Li_{0.33}BC`, `0.67 hole/BC`), `LiB2N2` (`Li_{0.5}BN`, `0.50 e/BN` electron-doped `h-BN`).
- Full-BZ QE 7.2 DFPT + interpolated EPC + canonical Matsubara ME.

### Stage P5-4 — Dense `3×3×3` / `4×4×2` Verification, Exact `Li2BH6` Peak (`7.5 GPa`), & Light Non-Toxic `B–C` Clathrates (`0 GPa`)
- Pin the exact peak of the `Li2BH6` dome at **`7.5 GPa`** (`3×3×3` dense BZ right above `P_c ≈ 7.6 GPa`).
- Dense full-BZ upgrade + exact formation enthalpy on our #1 `0 GPa` winner from Stages P5-1/P5-2/P5-3.
- Test ultra-light lead-free `39e` `B–C` clathrates **`MgB3C7`** and **`CaB3C7`** (`R3m`, `0 GPa`, `10–12 u/atom`) alongside **`KB2C8`** (`Fm-3m`, `0 GPa`, `85 K` lit control).

### Stage P5-5 — 300 K GPU MACE-MP-0 NVT MD Thermal Stability & Exact DFT Hulls
- Run `300 K` NVT MD on `T4` GPU for EVERY full-BZ-stable Phase-5 winner (plus exact `42–46 Ry` elemental & competing-phase formation enthalpies).

### Stage P5-6 — Visual Plots, Report, Unit Tests, Sanitization, Zero-VM Audit & Push
- Generate and visually inspect 3 publication-grade Phase-5 PNG plots (`read_file`).
- Write `PHASE5_REPORT.md` (with 30-second plain-English Morning Executive Briefing), update `README.md` & `TWEET.md`.
- Add Phase-5 regression tests to `tests/test_physics.py` and verify `100%` `pytest -v` pass.
- Verify `0` sanitization hits, `0` active Colab sessions (`0.00/hr`), `0` systemd killswitch timers, commit & `git push origin main`, and emit `<!-- GOAL_COMPLETE -->`.
