# Tweet Draft (Plain-English, 100% Honest Phases 6–8 Summary — Ready to Post)

We tested ~490 crystal candidates with an autonomous cloud quantum-physics pipeline (GPU AI pre-screening + full Quantum ESPRESSO PAW & PBE+U on Colab — Phase 8 cost just 1.6 compute units!).

No room-temperature miracle yet — conventional phonon crystals hit a ~50 K wall at normal air pressure. So in Phase 8 we pivoted to UNCONVENTIONAL magnetic bilayer nickelates (where La₃Ni₂O₇ hits 80–96 K, but only under 20 GPa of crushing pressure).

Here is what we just found with 0 prior papers on arXiv:

1. LaSr₂Ni₂O₅Cl₂ & LaBa₂Ni₂O₅F₂ (brand-new symmetric bilayer oxyhalides at 1 atm): Putting F⁻ or Cl⁻ symmetrically on both outer tips squeezes the inner Ni–O–Ni bridge to 1.95 Å WITHOUT a diamond-anvil press, keeps the exact Ni²·⁵⁺ sweet spot with zero oxygen vacancies, sits ON/near the true 55 Ry PBE+U convex hull (-8.6 and +14.3 meV/at vs real La₃Ni₂O₇ at -0.1), passes 300 K MD, and boosts the magnetic interlayer pairing glue J⊥ to 192–250 meV/dimer — 2.0× to 2.5× STRONGER than 20 GPa 80 K La₃Ni₂O₇! (Matches commercial SrTiO₃ wafers to 0.2%.)
2. Plus Phase 7 conventional wins at 1 atm: +2% stretched MgB₂ films hit 49.5–53.7 K (75 Ry commensurate DFPT, zero imaginary modes), and new 2H-NaMoN₂ / 2H-KMoN₂ fix LiMoN₂’s disorder bug.

Open-source DFT outputs, lab recipes, XRD fingerprints & honest caveats (needs DMFT/FLEX + lab synthesis to prove actual Tc):
https://git.exil.es/Sub-Net-Public/superconductor

---

## Attach Images (in order)

1. `results/phase8_unconventional_jperp_and_hull.png` — Brand-new LaSr2Ni2O5Cl2 & LaBa2Ni2O5F2 doubling J_perp at 0 GPa + exact 55 Ry PBE+U convex hull
2. `results/phase8_orbital_pdos_and_tilt_control.png` — Orbital d_z2 / d_x2-y2 balance + 2.4–3.3x octahedral tilt suppression at 1 atm
3. `results/phase8_thermal_md_and_xrd.png` — 300 K / 600 K GPU MD survival (honestly catching 2H-NaCrN2 failure) + Cu-Kalpha XRD lab fingerprints
4. `results/phase7_epitaxial_strain_dome.png` — Converged 75 Ry MgB2 +2% tensile thin-film boost (49.5–53.7 K at 1 atm)
