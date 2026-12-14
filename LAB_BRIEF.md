# Experimental Collaboration Brief: Benchtop Synthesis of Ambient-Pressure Bilayer Nickelate Oxyfluorides $\mathrm{La}_{1+y}\mathrm{Ba}_{2-y}\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$

**Target Audience:** Solid-state topotactic chemistry groups (fluorination of Ruddlesden–Popper oxides) & oxide MBE/PLD thin-film superconductivity groups  
**Full Open-Source DFT/FLEX Data & Code:** `https://git.exil.es/Sub-Net-Public/superconductor`

---

## 1. Why This Target Is Worth One Week in the Lab

High-pressure `80 K` superconductivity in $\mathrm{La}_3\mathrm{Ni}_2\mathrm{O}_7$ fails at `1 atm` because of `12°` $Amam$ octahedral tilting and inner-apical oxygen vacancies, while the recently synthesized ambient oxychloride $\mathrm{Sr}_3\mathrm{Ni}_2\mathrm{O}_5\mathrm{Cl}_2$ (*Yamane et al., Acta Cryst. C 2025*) failed down to `2 K` because $\mathrm{Ni}^{3+}$ ($d^7$) is an orbital-ordered insulator (`0.5 e-/Ni` away from metallic $\mathrm{Ni}^{2.5+}$).

We have identified a **100% unexplored centrosymmetric bilayer oxyfluoride family** — **$I4/mmm$ $\mathrm{La}_{1+y}\mathrm{Ba}_{2-y}\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$ ($y = 0 \to 0.7$)** — that solves all three bottlenecks simultaneously at **`1 atm`**:

1. **Self-Assembling Outer-Apical $\mathrm{F}_2$ Architecture (`55 Ry` `PBE+U`):** Swapping $\mathrm{F}^-$ onto the inner $\mathrm{Ni\text{–}O\text{–}Ni}$ bridge costs **`+0.811 eV/f.u.`** and into the equatorial $\mathrm{NiO}_2$ plane costs **`+0.835 eV/f.u.`** — guaranteeing `< 10^{-7}` anion disorder at `250 °C`.
2. **Strictly Flat `180°` $\mathrm{Ni\text{–}O\text{–}Ni}$ Bridge at `0 GPa` (`24-atom` `PBE+U`):** Tilting to `172.6°` is penalized by **`+4.04 meV/atom`** (`+48.4 meV/f.u.`), eliminating $Amam$ buckling without a diamond-anvil cell.
3. **Giant Pairing Glue & Converged FLEX Pairing:** Large outer $\mathrm{Ba}^{2+}$ ions Poisson-compress the inner $\mathrm{Ni\text{–}O}_{\mathrm{ap}}$ bond to `1.958 Å`, producing $J_\perp = +250.3\text{ meV/dimer}$ (`2.54×` `20 GPa` $\mathrm{La}_3\mathrm{Ni}_2\mathrm{O}_7$, `3.95×` in-plane $|J_\parallel|$, strictly metallic). In constant-cutoff self-consistent 4-orbital FLEX ($n_\omega = 128$, `100 K`, reproducing both `20 GPa` $\mathrm{La}_3\mathrm{Ni}_2\mathrm{O}_7$ and Yamane's `0.000` insulator $\mathrm{Sr}_3\mathrm{Ni}_2\mathrm{O}_5\mathrm{Cl}_2$), electron-doped **$\mathrm{La}_{1.7}\mathrm{Ba}_{1.3}\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$** hits **`1.50×` `20 GPa` $\mathrm{La}_3\mathrm{Ni}_2\mathrm{O}_7$ in pure cuprate-like $d_{x^2-y^2}$-wave symmetry at `1 atm`**.

---

## 2. Two Concrete Ambient-Pressure Synthesis Routes

### Route A — Benchtop Topotactic Fluorination of Powder (Zero High-Pressure Press Needed)
- **Step 1 (Precursor):** Prepare oxygen-deficient bilayer oxide **$\mathrm{La}_{1+y}\mathrm{Ba}_{2-y}\mathrm{Ni}_2\mathrm{O}_6$** ($y = 0, 0.3, 0.5, 0.7$) via standard solid-state firing of pre-dried $\mathrm{La}_2\mathrm{O}_3$, $\mathrm{BaCO}_3$, and $\mathrm{NiO}$ (`950–1100 °C`), followed by mild reduction under `5% H2/Ar` (`350–400 °C`). Our `55 Ry` `PBE+U` hull shows $\mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_6$ is **deeply stable (`-86.5 meV/atom` below `BaO + NiO + LaNiO3`)**.
- **Step 2 (Low-T Fluorination):** Mix $\mathrm{La}_{1+y}\mathrm{Ba}_{2-y}\mathrm{Ni}_2\mathrm{O}_6$ with `1.0–1.1 eq.` anhydrous **$\mathrm{CuF}_2$** (or `PVDF` / `XeF2` for byproduct-free fluorination) in an Ar glovebox; seal and anneal at **`220–320 °C` for `12–24 h`**.
  $$\mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_6 + \mathrm{CuF}_2 \;\longrightarrow\; \mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2 + \mathrm{CuO} \qquad (\Delta H_{\mathrm{rxn}} = \mathbf{-1.833\text{ eV/f.u.}} = \mathbf{-176.9\text{ kJ/mol}})$$

### Route B — Epitaxial Thin Films on Commercial Oxide Wafers (`0.2%` Match)
- **Substrates:**
  - **`SrTiO3(001)` (`a = 3.905 Å`):** `-0.20%` near-exact lattice match to unstrained $\mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$ (`a = 3.913 Å`).
  - **`LSAT(001)` (`a = 3.868 Å`):** `-1.15%` compressive strain, widening $W_{x^2-y^2}$ by `+4.1%` and nudging FLEX pairing up (`0.592 → 0.603`).
- **Growth:** Deposit $c$-axis $\mathrm{La}_{1+y}\mathrm{Ba}_{2-y}\mathrm{Ni}_2\mathrm{O}_6$ films via PLD/MBE (`650–700 °C`), followed by *ex-situ* topotactic fluorination with `PVDF` or `XeF2` at `220–260 °C`.

---

## 3. Day-1 Characterization Checklist (`LaBa2Ni2O5F2`, $I4/mmm$)

- **Unit Cell (`0 GPa`):** Tetragonal $I4/mmm$, **$a = 3.913\text{ Å}$**, **$c = 22.93\text{ Å}$** ($c$-axis expansion diagnostic of outer $\mathrm{F}_2$ insertion vs. precursor).
- **Primary Cu-Kα Powder XRD Peaks (`2θ`):** **`30.00°` (`100%`)**, **`32.33°` (`95%`)**, **`35.72°` (`76%`)**; thin-film `(00l)` superlattice reflections spaced by $c \approx 22.93\text{ Å}$.
- **Anion Order Verification:** $^{19}\mathrm{F}$ solid-state NMR (single sharp outer-apical resonance) or neutron powder diffraction confirming `O` on `2a` (`1.958 Å` inner bridge) and `F` on `4e` (`2.747 Å` outer apical).
- **Priority Compositions for Transport / SQUID (`300 K → 2 K`):** Sweep $y = 0.0$ ($\mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$, $\mathrm{Ni}^{2.5+}$), $y = 0.5$ ($\mathrm{La}_{1.5}\mathrm{Ba}_{1.5}\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$), and **$y = 0.7$ ($\mathrm{La}_{1.7}\mathrm{Ba}_{1.3}\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$, peak $d_{x^2-y^2}$ FLEX pairing)**.
- *(Note: avoid $\mathrm{Sr}$-rich $\mathrm{LaSr}_2\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$, which halves $J_\perp$, and trilayer $\mathrm{La}_2\mathrm{Ba}_2\mathrm{Ni}_3\mathrm{O}_8\mathrm{F}_2$, which turns interlayer ferromagnetic.)*

---

## 4. Short Outreach Email Template (Ready to Send)

> **Subject:** Ambient-pressure flat bilayer nickelate oxyfluoride $\mathrm{La}_{1+y}\mathrm{Ba}_{2-y}\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$ — exothermic $\mathrm{CuF}_2$ topotactic route & `1.5×` FLEX pairing
>
> Dear Prof. [Name],
>
> Following your group's work on [topotactic fluorination of Ruddlesden–Popper nickelates / epitaxial nickelate superconductors], I wanted to share a compact first-principles prediction and synthesis blueprint for a previously unreported centrosymmetric bilayer oxyfluoride family: **$I4/mmm$ $\mathrm{La}_{1+y}\mathrm{Ba}_{2-y}\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$ ($y = 0 \to 0.7$)**.
>
> Our open-source `55 Ry` `PBE+U` + self-consistent 4-orbital FLEX study (`https://git.exil.es/Sub-Net-Public/superconductor`, calibrated on both `20 GPa` $\mathrm{La}_3\mathrm{Ni}_2\mathrm{O}_7$ and Yamane's non-superconducting $\mathrm{Sr}_3\mathrm{Ni}_2\mathrm{O}_5\mathrm{Cl}_2$) shows that:
> - $\mathrm{F}^-$ thermodynamically self-assembles onto the outer apical tips by `+0.81–0.83 eV/f.u.`, keeping the inner $\mathrm{Ni\text{–}O\text{–}Ni}$ bridge pure oxygen and strictly flat (`180°` beats `172.6°` tilt by `+4.04 meV/atom` at `1 atm`);
> - Large outer $\mathrm{Ba}^{2+}$ ions compress the inner bridge to `1.958 Å`, boosting $J_\perp$ to `+250 meV/dimer` (`2.5×` `20 GPa` $\mathrm{La}_3\mathrm{Ni}_2\mathrm{O}_7$) and pushing electron-doped $\mathrm{La}_{1.7}\mathrm{Ba}_{1.3}\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$ to `1.50×` `20 GPa` $\mathrm{La}_3\mathrm{Ni}_2\mathrm{O}_7$ FLEX pairing in pure $d_{x^2-y^2}$-wave symmetry;
> - Benchtop topotactic fluorination of the on-hull precursor $\mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_6$ (`-86.5 meV/atom`) with $\mathrm{CuF}_2$ (`220–320 °C`) is exothermic by `-1.83 eV/f.u.`, and unstrained $\mathrm{LaBa}_2\mathrm{Ni}_2\mathrm{O}_5\mathrm{F}_2$ matches $\mathrm{SrTiO}_3(001)$ to `-0.20%`.
>
> All QE inputs, relaxed CIFs, Cu-Kα XRD patterns, and FLEX code are public in the repository above (preprint draft attached / in `PAPER_DRAFT.md`). If this fits your current fluorination or thin-film queue, I would be delighted to share any additional structural or spectroscopic predictions needed to test it.
>
> Best regards,  
> Florian Berthold  
> Sub-Net e.U.
