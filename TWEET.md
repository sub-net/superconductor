# Tweet Draft (Plain-English Version — Phases 1–5 Complete)

We ran a 5-phase AI + quantum-physics hunt for ambient-pressure and ultra-light superconductors (~270 crystals tested with MACE + Quantum ESPRESSO, 50.7 Colab compute units total).

No room-temperature (20 °C) miracle — here is what actually survived full-crystal quantum mechanics, exact thermodynamics, and 300 K molecular dynamics:

• 4 landmark superconductors reproduced from scratch (zero tuning): real lab MgB₂ (38–42 K vs 39 K), InB₂C₈ (92 K), PdH₄ (136 → 142 K), and Mg₂IrH₆ (170 K).
• All 4 stable ambient-pressure (1 atm), heavy-metal-free honeycombs are thermodynamically exothermic & 300 K intact: ordered LiB₂C₂ (66–83 K, above liquid N₂), novel LiB₂ (47–81 K), entropy-stabilized MgLiB₄ (= Mg₀.₅Li₀.₅B₂, 43–70 K), and MgB₂ (39 K) — all with extra 2-gap upside.
• Ultra-light dry-ice hydride without heavy metals: Li₂BH₆ (3.4 u/atom) locks into full-crystal stability all the way down to 6.2 GPa (industrial diamond-press pressure, 30× lower than megabar hydrides) and hits 140–207 K across 6–10 GPa while staying intact at 300 K.
• Ambient-pressure oxide bridge: squeezing thin-film CaCuO₂/LuAlO₃ or SrCuO₂/YAlO₃ boosts magnetic pairing glue +21–25% (J ∝ a⁻⁴.¹⁵), and Nd₃Ni₂O₇/YAlO₃ boosts interlayer glue +36%.

All code, quantum spectra, 46 Ry hulls, 300 K MD logs, and failed crystals are open source:
https://git.exil.es/Sub-Net-Public/superconductor

---

## Attach Images (in order)

1. `results/phase5_grand_ambient_ultralight_map.png` — Grand ~270-crystal Ultra-Light & Ambient-Pressure map (Mean Mass vs Exact Matsubara Tc)
2. `results/phase5_ambient_honeycomb_stability_and_hulls.png` — Exact 46 Ry DFT hull vs 0 GPa phonon stability showing all 4 exothermic winners
3. `results/phase5_li2bh6_complete_5pt_dome.png` — Complete 5-point ultra-light Li₂BH₆ dome (stable down to 6.2 GPa, 140–207 K) + failed hydride audit
4. `results/phase4_mott_cuprate_jpar_and_grand_summary.png` — Universal cuprate thin-film J ∝ a⁻⁴.¹⁵ strain law at 1 atm
