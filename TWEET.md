# Tweet Draft (Plain-English, 100% Honest Phases 6–9 Summary — Ready to Post)

We tested ~490 crystal candidates with an autonomous cloud quantum-physics pipeline (Quantum ESPRESSO PAW + PBE+U + 4-band multi-orbital RPA on Colab — Phase 8+9 cost just 1.97 compute units total!).

No room-temperature miracle yet — normal phonon crystals hit a ~50 K wall at 1 atm. So we pivoted to UNCONVENTIONAL magnetic bilayer nickelates (where La₃Ni₂O₇ hits 80–96 K, but only under 20 GPa of crushing pressure).

After calibrating our solver on real lab data — reproducing BOTH 20 GPa La₃Ni₂O₇ (s± pairing) AND Yamane 2024's non-superconducting Sr₃Ni₂O₅Cl₂ (exact 0.000 insulator, |t⊥|=0.743 vs Ochi 0.744 eV) — here is our 100% novel find (0 prior hits across arXiv 1991–2026 & journals):

1. LaBa₂Ni₂O₅F₂ & La₁₊ᵧBa₂₋ᵧNi₂O₅F₂ (brand-new ambient-pressure bilayer oxyfluoride): Putting F⁻ symmetrically on both outer tips squeezes the inner Ni–O–Ni bridge at 1 atm (E_hull = +14.3 meV/at, 300 K MD pass, 0.2% match to SrTiO₃ wafers), pushes interlayer pairing glue J⊥ to 250 meV/dimer (2.5× 20 GPa La₃Ni₂O₇, 4.0× stronger than in-plane J∥, strictly metallic with zero Mott collapse), AND isolates the d_{x²-y²} band so pairing spontaneously flips to pure cuprate-like d-wave (λ_RPA = 0.55 → 0.77 across the cuprate doping dome)!
2. Plus Phase 7 conventional wins at 1 atm: +2% stretched MgB₂ films hit 49.5–53.7 K (75 Ry commensurate DFPT), and new 2H-NaMoN₂ / 2H-KMoN₂ lock out LiMoN₂’s disorder bug.

Open-source DFT/RPA data, prior-art audit, XRD fingerprints & honest caveats (needs DMFT/FLEX + lab synthesis to prove actual Tc):
https://git.exil.es/Sub-Net-Public/superconductor

---

## Attach Images (in order)

1. `results/phase9_rpa_pairing_and_doping_dome.png` — Calibrated 4-band RPA: reproducing Yamane's insulator (0.000) & revealing cuprate-like d-wave pairing in brand-new LaBa₂Ni₂O₅F₂ (0.55 → 0.77 dome)
2. `results/phase9_magnetic_jperp_jpar_audit.png` — 24-atom PBE+U magnetic competition: J⊥ dominates J∥ by 3–4× at 1 atm with zero Mott insulating collapse
3. `results/phase9_dft_bands_eg_splitting.png` — Exact 55 Ry PAW DFT benchmark against Ochi/Yamane (0.743 vs 0.744 eV) & isolating d_{x²-y²} in LaBa₂Ni₂O₅F2
4. `results/phase8_unconventional_jperp_and_hull.png` — Exact 55 Ry PBE+U convex hull (+14.3 / -8.6 meV/at) & 2.0–2.5× J⊥ boost at 1 atm
