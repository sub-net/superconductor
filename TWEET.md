# Tweet Draft (Plain-English Version — Copy-Paste Ready)

While I slept, my AI agent ran an automated superconductor hunt on Google Colab GPUs — testing 114 crystal recipes from scratch using both ML and real quantum physics (Quantum ESPRESSO).

What actually came out of it:

• First, we proved our physics works with zero tuning: we reproduced a known liquid-nitrogen superconductor (InB₂C₈, ~95 K) from scratch and landed at 91.6 K.
• We found new, unpublished crystal candidates (PbB₃C₇ and lead-free NH₄SrB₆C₆) that survive real quantum stability checks and hold their cage shape at room temperature (300 K).
• Best sanity check: our fast ML model thought one crystal (KB₃C₃) was stable, and real quantum physics caught it collapsing — so we filtered out our own false positives instead of hyping them.

No room-temperature miracle yet — just honest, reproducible science in the ~75–100 K liquid-nitrogen range.

All code, crystal files, and failure logs are open source:
https://git.exil.es/Sub-Net-Public/superconductor

---

## Attach Images (in order)

1. `results/master_landscape_114.png` — Map of all 114 tested crystals (green = passed real quantum checks, red X = AI false positive we caught)
2. `results/md_300k_and_epc.png` — Left: which crystal cages survive room-temp heat; Right: our from-scratch 91.6 K physics match
3. `results/dfpt_asr_verdicts.png` — Quantum stability check showing real winners vs. the collapsing false positive (KB₃C₃)
4. `results/synthesis_pressure_hull.png` — How much pressure you need to actually cook these crystals in a lab

---

## Quick Plain-English Cheat Sheet (If Someone Asks in Replies)

- **Why does ~90 K matter if it is not room temperature?**
  Liquid nitrogen boils at 77 K (-196 °C) and is cheap (like milk). Above 77 K at normal air pressure means you do not need ultra-expensive liquid helium or giant diamond presses to run it.
- **What is a "clathrate" / "cage" crystal?**
  Boron and carbon atoms lock into a rigid 3D honeycomb cage (like diamond), with metal atoms (like lead, tin, or ammonium) sitting inside the holes to tune the electrons.
- **Why did the AI get fooled on KB₃C₃?**
  Fast AI physics models (MACE) only look at nearby atoms. They miss subtle electron-wave instabilities ("Kohn anomalies") that only full quantum mechanics (Quantum ESPRESSO) catches.
- **Did you make these in a lab?**
  No — this is computational screening. Our pressure math shows which ones can be made in a standard lab press (~12–16 GPa) and quenched back to normal air pressure, and which ones still need extreme pressure or clever chemistry.
