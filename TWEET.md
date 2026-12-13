# Tweet Draft (Plain-English Version — Phases 1–3 Complete)

We ran a 3-phase AI + quantum-physics hunt for ambient-pressure superconductors (~200 crystals tested with MACE + Quantum ESPRESSO on Colab GPUs).

No room-temperature (20 °C) miracle — here is what actually survived real quantum mechanics:

• 3 landmark superconductors reproduced from scratch (zero tuning): InB₂C₈ at 92 K, PdH₄ at 136 K (142 K at mild 10 GPa press, 100% stable across the full crystal), and Mg₂IrH₆ at 170 K.
• Best new thin-film lab recipe: Nd₃Ni₂O₇ grown on a YAlO₃ chip boosts the magnetic pairing glue +36% (+154 meV) at normal air pressure while keeping +20% more charge carriers than extreme-strain films.
• New alloy insight: mixing Pt into PdH₄ is energetically favorable (−18 meV/atom, much closer to stable) — but ordered layers buckle, so disordered Pd₁₋ₓPtₓH₄ is the real target.
• Biggest AI lesson: fast ML models failed BOTH ways — passing collapsing crystals (KB₃C₃) AND rejecting real stable hydrides (Mg₂IrH₆, Mg₂FeH₆).

All code, quantum spectra, and failed runs are open source:
https://git.exil.es/Sub-Net-Public/superconductor

---

## Attach Images (in order)

1. `results/phase3_all_frontiers_summary.png` — Complete ~200-crystal roadmap vs liquid N₂ (77 K), dry ice (195 K), and room temp (293 K)
2. `results/phase3_nickelate_strain_blueprint.png` — How squeezing thin-film nickelates on YAlO₃ + swapping La → Pr → Nd boosts pairing glue to +154 meV at 1 atm
3. `results/phase3_mh4_epc_and_hulls.png` — Full-BZ quantum spectrum of PdH₄ (136 → 142 K) + exothermic Pd–Pt mixing hull
4. `results/phase2_master_landscape.png` — Right panel: proof that fast AI models fail in BOTH directions against real quantum mechanics
