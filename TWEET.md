# Tweet Draft (Honest Peer-Reviewed Engineering & Science Summary — Phases 1–5, Phase 6 In Progress)

> **Status:** Hold before posting until Phase 6 (`75 Ry`, true `E_hull`, calibrated even-grid `MgB2` & `Li2BH6`) finishes so every number is converged.

We built an autonomous cloud quantum-physics pipeline (~270 crystals tested across 5 phases for ~51 Colab compute units using GPU MACE-MP-0 pre-relaxation + 0.07 CU/hr CPU-only Quantum ESPRESSO).

No room-temperature miracle—and an independent physics audit just caught 5 classic computational-superconductivity traps in our own Phase-5 runs (which we are fixing right now in Phase 6):

• What held up: 12–45× cheaper QE orchestration on Colab CPU_HIGHMEM, catching double-sided MLIP errors (MACE passes collapsing KB₃C₃ and rejects bottle-stable Mg₂FeH₆), and epitaxial Mott-AFM strain laws (CaCuO₂/SrCuO₂ J∥ ∝ a⁻⁴.¹⁵, Nd₃Ni₂O₇/YAlO₃ +36%).
• What peer review caught: ΔH_elem < 0 is NOT true convex-hull stability (E_hull vs competing phases like LiBC/B₄C/LiB); coarse q-grids inflated isotropic MgB₂ to ~40 K (should be ~24 K); and an odd 3×3×3 FCC grid skipped the X-point instability in Li₂BH₆!
• Phase 6 is running right now: 75 Ry cutoffs, true LP multi-phase convex hulls, even 4×4×4/6×6×4 q-grids, and a search for genuinely unexplored near-hull (E_hull ≤ 35 meV/at) ternaries.

Every spectrum, bug, erratum, and fix is open source:
https://git.exil.es/Sub-Net-Public/superconductor

---

## Attach Images (in order)

1. `results/phase5_grand_ambient_ultralight_map.png` — Grand ~270-crystal Ultra-Light & Ambient-Pressure map (Mean Mass vs Exact Matsubara Tc)
2. `results/phase5_ambient_honeycomb_stability_and_hulls.png` — Exact 46 Ry DFT hull vs 0 GPa phonon stability showing all 4 exothermic winners
3. `results/phase5_li2bh6_complete_5pt_dome.png` — Complete 5-point ultra-light Li₂BH₆ dome (stable down to 6.2 GPa, 140–207 K) + failed hydride audit
4. `results/phase4_mott_cuprate_jpar_and_grand_summary.png` — Universal cuprate thin-film J ∝ a⁻⁴.¹⁵ strain law at 1 atm
