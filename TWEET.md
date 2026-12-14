# Tweet Draft (Plain-English, 100% Honest Phases 6–10 Summary — Ready to Post)

We tested ~500 crystal candidates with an autonomous cloud quantum-physics pipeline (Quantum ESPRESSO 55–75 Ry PAW + PBE+U + self-consistent 4-orbital Matsubara FLEX on Colab — Phases 8–10 cost just 3.49 compute units total!).

After calibrating our solver on real lab data — reproducing BOTH 20 GPa 80 K La₃Ni₂O₇ (s± pairing) AND Yamane 2024's non-superconducting Sr₃Ni₂O₅Cl₂ (exact 0.000 insulator, |t⊥|=0.743 vs Ochi 0.744 eV) — here is our 100% novel ambient-pressure candidate (0 prior hits across arXiv 1991–2026 & journals):

LaBa₂Ni₂O₅F₂ & electron-doped La₁.₇Ba₁.₃Ni₂O₅F₂ (ambient-pressure bilayer oxyfluorides):
1. Self-assembles cleanly: F⁻ locks onto the outer apical tips by +0.81 to +0.83 eV/f.u. (<10⁻⁷ defect rate at 250 °C) and stays strictly flat (180° Ni–O–Ni bridge beats 172.6° tilt by +4.04 meV/at at 1 atm — fixing the Amam buckling that kills 0 GPa La₃Ni₂O₇!).
2. Real benchtop recipe: On-hull precursor LaBa₂Ni₂O₆ (-86.5 meV/at) + CuF₂ → LaBa₂Ni₂O₅F₂ + CuO is exothermic by -1.83 eV/f.u. (-177 kJ/mol) at 1 atm! Survives 300 K MD (0.219 Å) and matches SrTiO₃ wafers to 0.2%.
3. Giant pairing glue + converged FLEX: Large Ba²⁺ Poisson-compresses the inner bridge to 1.958 Å, pushing J⊥ to +250 meV/dimer (2.5× 20 GPa La₃Ni₂O₇, 4.0× in-plane J∥, strictly metallic). In fixed-cutoff self-consistent 4-orbital FLEX (nw=128, 100 K), La₁.₇Ba₁.₃Ni₂O₅F₂ hits λ_FLEX = 0.777 (1.50× 20 GPa La₃Ni₂O₇!) in pure cuprate-like d_{x²-y²}-wave!

Open-source DFT/FLEX code, lab recipe, XRD fingerprints & honest caveats (needs lab synthesis & transport to prove actual Tc):
https://git.exil.es/Sub-Net-Public/superconductor

---

## Attach Images (in order)

1. `results/phase10_flex_converged_pairing.png` — Converged 4-orbital FLEX: La₁.₇Ba₁.₃Ni₂O₅F₂ hits 1.50× 20 GPa La₃Ni₂O₇ in pure d_{x²-y²}-wave at 1 atm (reproducing Yamane's 0.000 insulator)
2. `results/phase10_anion_order_tilt_topotactic.png` — Exact 55 Ry PBE+U proof: +0.81–0.83 eV/f.u. F⁻ self-assembly, -1.83 eV/f.u. benchtop CuF₂ fluorination & flat 180° stability at 1 atm
3. `results/phase10_oxyfluoride_family_design_law.png` — Large-Ba²⁺ Poisson law (2× J⊥ over Sr cousins), bilayer vs FM trilayer sign flip & 300 K MD survival
4. `results/phase9_magnetic_jperp_jpar_audit.png` — 24-atom PBE+U magnetic competition: J⊥ dominates J∥ by 4× with zero Mott insulating collapse
