# Tweet Draft (Plain-English Version — Phase 1 + Phase 2 Combined)

We ran an automated AI + quantum-physics hunt for ambient-pressure superconductors (~165 crystals tested with MACE + Quantum ESPRESSO on Colab GPUs).

No room-temperature (20 °C) miracle — here is what actually survived real quantum mechanics:

• Hydride ceiling breaker: reproduced Mg₂IrH₆ from scratch at 159–170 K (normal air pressure) — hydrogen vibrations at 50–61 THz add +65 K over simple textbook formulas.
• Strained nickelate "Goldilocks" dome (La₃Ni₂O₇ on SrLaAlO₄): squeezing the film by 2% boosts its magnetic pairing glue +21% (+137 meV). Electron-doping (H/F) breaks the bridge (-88%); heavy hole-doping (Sr/Ca/Ba) flips it ferromagnetic.
• Novel B–C cages: PbB₃C₇ and lead-free NH₄SrB₆C₆ survive quantum stability checks and 300 K heat.
• Biggest AI lesson: fast ML models failed BOTH ways — passing collapsing crystals (KB₃C₃, MgScOsH₆) AND rejecting real stable hydrides (Mg₂IrH₆, Mg₂FeH₆).

All code, spectra, and failures are open source:
https://git.exil.es/Sub-Net-Public/superconductor

---

## Attach Images (in order)

1. `results/phase2_master_landscape.png` — Left: ~165 screened crystals vs the 293 K room-temp gap; Right: AI failing in BOTH directions vs real quantum physics
2. `results/phase2_x2mh6_epc.png` — Why hydrogen vibrations at 30–78 THz push Mg₂IrH₆ to 159–170 K past the ~95 K carbon-boron ceiling
3. `results/phase2_frontier_b_superexchange.png` — The bilayer nickelate "Goldilocks dome" (too many electrons breaks the bridge; too many holes flips it into a regular magnet) + Hg-cuprate strain boost

---

## Plain-English Cheat Sheet (If People Ask in Replies)

- **Why is 159–170 K a big deal if room temperature is 293 K?**
  Liquid nitrogen is 77 K (-196 °C) and dry ice is 195 K (-78 °C). Getting above 150 K at normal air pressure brings you close to simple industrial freezer / dry-ice cooling — no giant diamond anvil presses needed.
- **Why did the nickelate flip into a magnet when we added Sr, Ca, or Ba?**
  Superconductors in this family pair electrons using *antiferromagnetic* spin waves (neighboring atoms pointing opposite ways). Removing too many electrons makes all the spins line up the *same* way (ferromagnetism), which rips Cooper pairs apart.
- **What did you actually prove about AI for materials discovery?**
  Machine-learning force fields (like MACE) are awesome for fast rough screening, but they miss subtle quantum electron effects in BOTH directions — so you still need full quantum calculations (DFPT / PBE+U) before believing any result.
