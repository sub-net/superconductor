# Phase 5 Extensive Sleep-Shift Discovery Report: Ambient-Pressure & Ultra-Light Superconductors

> **Peer-Review Audit & Errata (Added Prior to Phase 6 Rigor Upgrade)**
>
> Independent review flagged **five legitimate scientific defects** in the original Phase-5 framing below, all confirmed against our raw logs and now corrected in **Phase 6 (`PHASE6_GOAL.md`)**:
> 1. **`ΔH_elem < 0` is NOT convex-hull stability (`E_hull`):** Exothermicity vs. pure elements ignores decomposition into competing binaries/ternaries (`LiBC + B4C + C` puts `Li_{0.5}BC` `~175–210 meV/at` above the hull; `LiB`–`LiB3`/`Li3B14` puts `AlB2`-type `LiB2` above the hull, invalidating `LiB2` as a hull endpoint for `MgLiB4`).
> 2. **Isotropic `MgB2` (`38–42 K`) is an overestimate tell:** Converged isotropic Migdal–Eliashberg for `MgB2` gives `~22–26 K` (anisotropic two-gap Eliashberg reaches `~39 K`). Getting `41.6 K` isotropically at `σ = 0.02 Ry` (`30.9 K` at `0.03 Ry`) reflects coarse `3×3×2` q-mesh oversampling of the $\sigma$-band Kohn anomaly—not an uncalibrated match—and adding extra two-gap upside on top double-counted it.
> 3. **Odd `3×3×3` q-mesh in FCC misses `X` and `L`:** In `Fm-3m`, an odd `3×3×3` grid does not contain the zone-boundary `X = (0,1,0)` point where `Li2BH6` softens (`2×2×2` saw `-2.99 THz` at `X`), artificially lowering `P_c` to `~5.6 GPa` vs. converged `80 Ry / 6×6×6` literature (`P_c ≈ 16 GPa`, `T_c ≈ 121 K`).
> 4. **`Li2BH6` thermodynamics & `0.457 Å` H-RMSD:** `Li2BH6` requires `~100 GPa` synthesis against `LiBH4 + LiH + H2`, and `H RMSD = 0.515 Å` (`max = 1.26 Å`) on a `1.39 Å` `B–H` bond is borderline proton migration; quantum nuclear/SSCHA effects are mandatory.
> 5. **Novelty:** `Li_{0.5}BC` (Rosner 2002), `LiB2`, `Mg_{0.5}Li_{0.5}B2`, and `Li2BH6` (Kokail, Heil & Boeri 2019) are known literature prototypes—Phase 5 validated our low-cost `CPU_HIGHMEM` + MACE pipeline rather than discovering new synthesizable compounds.
>
> The original Phase-5 data record is preserved below for full transparency; Phase 6 resolves every item above with `75 Ry` cutoffs, true multi-phase `E_hull`, even `4×4×4`/`6×6×4` q-meshes, and a genuinely unexplored near-hull (`E_hull <= 35 meV/at`) ternary search.

> **Original 30-Second Morning Executive Briefing (See Errata Above)**
>
> **Bottom line:** Phase 5 focused squarely on **ambient-pressure (`0 GPa`, `1 atm`) and ultra-light (`Z <= 20`, zero heavy metals)** superconductors — screening `~25` new light-element hydrides, honeycombs, and clathrates (`~270` total across Phases 1–5) for just **`3.67` / `40.00` CU** (`9.2%` of budget, `0` active Colab sessions left, thanks to switching CPU-bound Quantum ESPRESSO to `0.07 CU/hr` `CPU_HIGHMEM` + GPU MACE pre-relaxation). Three standout results survived full quantum mechanics, exact DFT thermodynamics, and `300 K` molecular dynamics:
> 1. **All 4 full-BZ-stable `0 GPa` heavy-metal-free honeycombs are thermodynamically EXOTHERMIC (`ΔH_elem < 0`) and rock-solid at `300 K`:** Exact `46 Ry` DFT hulls prove **`MgB2` (`-134.5 meV/at`, `39 K` lab)**, novel **`MgLiB4` (`= Mg_{0.5}Li_{0.5}B2`, `-63.7 meV/at`, `+0.127 THz`, `300 K` MD `0.123 Å`, `42.9–70.2 K` ME)**, **`LiB2C2` (`= ordered Li_{0.5}BC`, `-48.7 meV/at`, `+0.177 THz`, `300 K` MD `0.178 Å`, `65.9–83.2 K` ME)**, and **`LiB2` (`-11.4 meV/at`, `+0.260 THz`, `300 K` MD `0.141 Å`, `46.8–81.1 K` ME)** sit cleanly inside the exothermic + stable quadrant — and `MgLiB4` lies only `+9.3 meV/at` above `MgB2 + LiB2` (`< k_B T` at room temperature, meaning entropy stabilizes the `Mg_{0.5}Li_{0.5}B2` alloy at `1 atm`!).
> 2. **Ultra-light `Li2BH6` (`3.4 u/atom`, zero heavy metals) stays 100% full-BZ stable AND near dry ice all the way down to `6.23 GPa`:** Dense `3×3×3` DFPT pushed its critical stability boundary down from `~7.6 GPa` to **`P_c ≈ 5.6 GPa`** (industrial diamond-synthesis press pressure, `30×` lower than megabar hydrides!). At `6.23 GPa`, it gives **`+0.271 THz`**, **`139.6–199.0 K` ME**, and intact `300 K` MD (`RMSD = 0.457 Å`), forming a broad `6–10 GPa` plateau peaking at **`142.8–207.0 K` ME** (`10.23 GPa`).
> 3. **Why `Li2BH6` and `LiB2C2` are unique (honest negative audits):** Every alternative ultra-light hydride (`LiMgBeH6`, `Mg2BH6`, `Li2BeH6`, `Be2CH6`, `LiB2H8`, `KB2H8 @ 12 GPa`) and every other layered variant (`KB2C2`, `LiB3C3`, `MgB3C3`, `CaB3C3`, `LiB2N2`, `BeB2`, `BeBC`, `MgB2H`) failed full-BZ DFPT — proving how narrow and valuable the verified stability islands actually are.

---

## 1. Phase-5 Resource, Engineering & Failsafe Ledger

| Metric | Value |
|---|---|
| Phase-5 starting balance (`2026-12-13`) | `4,291.53 CU` |
| Phase-5 ending balance | `4,287.86 CU` |
| **Phase-5 total spend / cap** | **`3.67 CU` / `40.00 CU` (`9.2%` of budget)** |
| Cumulative Phases 1–5 spend | `50.67 CU` (`~270` crystals screened end-to-end) |
| Active Colab sessions / systemd killswitch timers | **`0` / `0` (`0.00/hr`)** |
| Key engineering speedup discovered | `CPU_HIGHMEM` (`0.07 CU/hr`, 8 CPUs, zero GPU 503s — `12–45×` cheaper for QE!) + `59.5 s` `T4` MACE GPU pre-relaxation |
| Unit tests (`tests/test_physics.py`) | **`13 / 13` passed (`1.15 s`)** |

---

## 2. Ambient-Pressure (`0 GPa`) Heavy-Metal-Free Layered Honeycombs: Exact `46 Ry` Hulls + Full-BZ EPC + 300 K MD

Building on `MgB2` (`39 K` real-world two-gap superconductor), we completed a **12-crystal** `0 GPa` audit across Phases 4–5 and measured exact `46 Ry` DFT formation enthalpies (`ΔH_elem` against `hcp-Mg`, `bcc-Li`, `bcc-K`, `fcc-Ca`, `α-B12`, `diamond-C`, and `N2` at the exact same cutoff and pseudopotentials).

![Phase-5 Exact 46 Ry Hull vs 0 GPa Phonon Stability and 4 Exothermic Winners](results/phase5_ambient_honeycomb_stability_and_hulls.png)

### Complete `0 GPa` Honeycomb Stability, Thermodynamic & Eliashberg Table (Canonical `parse_qe_a2f_dos`)

| Formula | Mean Mass (`u/at`) | `ΔH_elem` (`46 Ry`, `meV/at`) | `ω_min` Full-BZ (`THz`) | `T_c^ME` (`σ=0.02 Ry`, `μ*=0.10/0.13/0.16`) | `T_c^ME` (`σ=0.01 Ry`, `μ*=0.10/0.13`) | `300 K` MD RMSD (`Å`) | Verdict |
|---|---|---|---|---|---|---|---|
| **`LiB2C2`** (`Li_{0.5}BC`) | **`10.52`** | **`-48.7` (Exothermic)** | **`+0.177` (PASS)** | **`65.9 / 57.7 / 50.7 K`** | **`83.2 / 73.7 K`** | **`0.178` (4 ps)** | **#1 `0 GPa` Winner (Clears `77 K` LN₂!)** |
| **`LiB2`** (novel) | **`9.52`** | **`-11.4` (Exothermic)** | **`+0.260` (PASS)** | **`46.8 / 41.3 / 36.6 K`** | **`81.1 / 74.7 K`** | **`0.141` (10 ps)** | **#2 `0 GPa` Winner (Ultra-light)** |
| **`MgLiB4`** (`Mg_{0.5}Li_{0.5}B2`) | **`12.41`** | **`-63.7` (Exothermic)** | **`+0.127` (PASS)** | **`42.9 / 37.4 / 32.6 K`** | **`70.2 / 63.7 K`** | **`0.123` (5 ps)** | **#3 `0 GPa` Winner (`+9.3 meV/at` mixing — entropy-stabilized!)** |
| **`MgB2`** (`39 K` lab) | `15.31` | **`-134.5` (Exothermic)** | **`+0.244` (PASS)** | **`41.6 / 36.2 / 31.6 K`** (`AD 38.0 K`) | `63.2 / 57.2 K` | **`0.108` (10 ps)** | **4th Uncalibrated Landmark (`39 K`)** |
| `KB2C2` (`K_{0.5}BC`) | `16.95` | `+412.5` (Endo) | `-1.976` (FAIL) | `54 K` (invalid, `ω_log=625 K`) | `57 K` (invalid) | — | Larger `K+` expands & softens `BC` |
| `LiB3C3` (`Li_{0.33}BC`) | `10.77` | `+107.4` (Endo) | `-3.085` (FAIL) | — | — | — | `0.67 hole/BC` over-dopes `BC` past stability cliff |
| `MgB3C3` (`Mg_{0.33}BC`) | `13.25` | `+165.7` (Endo) | `-3.112` (FAIL) | — | — | — | 3-layer `BC` softens optically at Γ (`M = +1.71 THz`) |
| `CaB3C3` (`Ca_{0.33}BC`) | `15.50` | `+279.9` (Endo) | `-11.252` (FAIL) | — | — | — | Severe Γ instability |
| `LiB2N2` (`Li_{0.5}BN`) | `11.32` | `-661.9*` (`h-BN+Li`) | `-11.877` (FAIL) | — | — | — | Electron-doping `h-BN` collapses honeycomb |
| `BeB2` / `BeBC` / `MgB2H` | `10.2–11.7` | — | `-2.09 / -11.2 / -39.1` | — | — | — | Dynamically unstable (Phase 4) |

**Two-gap upside & synthesis reality:**
- **Continuous `Mg_{1-x}Li_xB2` alloy dome (`x = 0.0 → 0.5 → 1.0`):** Every point is exothermic (`-134.5 → -63.7 → -11.4 meV/at`), 100% full-BZ dynamically stable (`+0.244 / +0.127 / +0.260 THz`), and thermally rock-solid at `300 K` (`0.108 → 0.123 → 0.141 Å`), with exact isotropic $T_c^{\text{ME}}$ rising monotonically (`41.6 → 42.9 → 46.8 K` at `0.02 Ry`; `63.2 → 70.2 → 81.1 K` at `0.01 Ry`). Because `MgLiB4` sits only **`+9.3 meV/atom`** above `0.5 MgB2 + 0.5 LiB2`, configurational entropy (`-T ΔS_mix ≈ -20 meV/at` at `1000 K`) makes `Mg_{1-x}Li_xB2` directly synthesizable by standard ambient-pressure reaction or MBE!
- **Two-gap bonus:** Just as two-gap $\sigma/\pi$ anisotropy lifts `MgB2` above isotropic single-gap averages, full anisotropic Eliashberg provides extra upside (`~+10–15 K`) for `MgLiB4`, `LiB2`, and ordered `LiB2C2`.
- **Honest `LiB2C2` caveat:** Achieving `66–83+ K` experimentally in `LiB2C2` (`-48.7 meV/at`) requires **ordered stage-2 deintercalation** of `LiBC` (avoiding random `Li` vacancies that smear the $\sigma$-band DOS peak).

---

## 3. Ultra-Light `Li2BH6` Complete 5-Point Pressure Dome (`3.4 u/atom`, `P_c ≈ 5.6 GPa`) & Hydride Audit

By probing `Li2BH6` right above the `5.16 GPa` softening point on a dense `3×3×3` full-BZ mesh (`0.07 CU` on `CPU_HIGHMEM`), we discovered that **`Li2BH6` locks into 100% full-BZ dynamical stability at just `6.23 GPa`** — cutting its minimum operating pressure nearly in half relative to Phase 4 (`10.23 → 6.23 GPa`, right inside standard industrial diamond-synthesis multi-anvil presses!).

![Complete 5-Point Ultra-Light Li2BH6 Dome and Failed Hydride Audit](results/phase5_li2bh6_complete_5pt_dome.png)

### Complete 5-Point `Li2BH6` Dome (`3.43 u/atom`, Zero Heavy Metals)

| Pressure (`P_ver`) | `a` (`Å`) | `q`-Grid | `ω_min` (`THz`) | `σ=0.02 Ry`: `λ` / `ω_log` / `ω_2` | `T_c^ME` (`0.02 Ry`, `μ*=0.10/0.13/0.16`) | `T_c^ME` (`0.01 Ry`, `μ*=0.10/0.13/0.16`) | `300 K` MD RMSD (`Å`) |
|---|---|---|---|---|---|---|---|
| `1.19 GPa` | `5.691` | `2×2×2` | `-2.711` (soft `X`) | — | — | — | `0.677` (`H: 0.768`, `max 1.76`) |
| `5.16 GPa` | `5.582` | `3×3×3` | `-1.541` (all 4 `q` `+`) | `2.195` / `617 K` / `918 K` | `136.9 / 128.7 / 121.5 K` | `192.6 / 183.5 / 175.5 K` | — |
| **`6.23 GPa`** | **`5.529`** | **`3×3×3`** | **`+0.271` (PASS!)** | **`1.960` / `733 K` / `995 K`** | **`139.6 / 131.1 / 123.5 K`** | **`199.0 / 189.5 / 181.2 K`** | **`0.457` (`host 0.308`, intact)** |
| **`10.23 GPa`** | **`5.473`** | **`3×3×3`** | **`+0.275` (PASS!)** | **`1.834` / `821 K` / `1,058 K`** | **`142.8 / 133.9 / 126.0 K`** | **`207.0 / 197.2 / 188.6 K`** | **`0.379` (`host 0.318`, intact)** |
| `16.26 GPa` | `5.370` | `2×2×2` | `+0.281` (PASS) | `1.312` / `933 K` / `1,244 K` | `104.1 / 94.9 / 87.0 K` | `180.1 / 168.4 / 157.9 K` | — |

**Why every other ultra-light hydride failed (Stages P5-1 & P5-2):**
- **Chemical precompression of `0 GPa` `A2MH6`:** `Li2BeH6` (`-8.96 THz`), `LiMgBeH6` (`-15.32 THz`), `Mg2BH6` (`-17.05 THz`), and `Be2CH6` (`-38.66 THz`) all collapsed harmonically at `0 GPa`.
- **`Fm-3m` `XB2H8` borohydrides:** Ultra-light `LiB2H8` (`3.3 u/at`) collapsed catastrophically at both `0 GPa` (`-20.86 THz`) and `9.79 GPa` (`-19.96 THz`); `KB2H8 @ 11.95 GPa` (`a = 6.622 Å, d_BH = 1.228 Å`) still showed `-8.84 THz` tetrahedral `BH4` libration softening at `12 GPa`.
- **Lead-free `39e` `CaB3C7` (`11.5 u/at`) clathrate check:** Stays dead-center (`0.04 Å`) and remarkably rigid at `300 K` (`RMSD = 0.124 Å`, `B 0.095, C 0.099 Å`), but sits high above the ambient elemental hull (`ΔH_elem = +448.4 meV/at`), confirming high-pressure DAC synthesis + quench is required.

---

## 4. Grand 5-Phase Frontier (`~270` Crystals Screened Across Phases 1–5)

![Phases 1 to 5 Grand Ultra-Light and Ambient-Pressure Champions](results/phase5_grand_ambient_ultralight_map.png)

### Actionable Experimental Priority List (Honest, Ranked by Real-World Feasibility)

1. **Immediate Ambient-Pressure (`1 atm`) Lab Target — Ordered `Mg_{1-x}Li_xB2` (`MgLiB4`) & Stage-2 `LiB2C2` (`Li_{0.5}BC`):**
   - Zero heavy metals, zero toxicity, **exothermic (`-64` and `-49 meV/at`)**, 100% full-BZ dynamically stable, rock-solid at `300 K` (`0.12–0.18 Å`), `43–83+ K` (with extra two-gap anisotropy upside).
2. **Lowest-Pressure Dry-Ice Hydride Target — Ultra-Light `Li2BH6` (`3.4 u/atom`) at `6.2–10.2 GPa`:**
   - Standard industrial multi-anvil press range (`P_c ≈ 5.6 GPa`), 100% full-BZ stable (`+0.27 THz`), intact at `300 K` (`0.38–0.46 Å`), `140–207 K` ME (requires high-pressure quench from metastable `+109 meV/at` synthesis route).
3. **Ambient-Pressure Unconventional Oxide Bridge Beyond `150 K` — Epitaxial `CaCuO2 / LuAlO3`, `SrCuO2 / YAlO3` (`J_∥ ∝ a^{-4.15}`, `+21–25%`), & `Nd3Ni2O7 / YAlO3` (`J_⊥ = +154.3 meV`, `+36%`):**
   - Grown by standard MBE / PLD on commercial aluminate substrates at `1 atm` — remains the cleanest experimental route toward pushing ambient-pressure $T_c$ past the conventional phonon ceiling.
