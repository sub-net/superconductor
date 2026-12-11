# Room-Temperature Superconductor Research Brief (December 2026)

Sources: web search (2025–2026 publications) and local `scribe-archive` (`arxiv-complete` and `arxiv-updates` through December 2026).

## 1. Current State of the Art

No verified ambient-pressure room-temperature (~293 K) superconductor exists yet.

- **Ambient-pressure experimental record (March 2026):** **151 K** in mercury cuprate (**Hg-1223**) via pressure quenching (Chu and Deng, University of Houston / Argonne). Compression to ~300,000 atm, cryogenic cooling, and rapid decompression trapped the high-pressure electronic phase at 1 atm (+18 K above the 1993 record of 133 K).
- **High-pressure experimental record:** Superhydrides reach near-room temperature only at megabar pressures, such as $\text{LaH}_{10}$ (~250 K at 150–170 GPa) and $(\text{La,Th})\text{H}_{10}$ (232 K near 100 GPa, `arXiv:2611.20170`).
- **Ambient-pressure nickelate thin films (2025–2026):** Compressive epitaxial strain (~2% on $\text{SrLaAlO}_4$) stabilizes superconductivity in $\text{La}_3\text{Ni}_2\text{O}_7$ ultra-thin films at 1 atm with $T_c$ onsets of 26–45 K (`arXiv:2604.18385`).
- **Pairing vs. phase coherence (November 2026, *Science*):** LMU Munich, Utrecht, and Leiden showed that Cooper pairs can form at room temperature in high-$T_c$ systems, but fail to synchronize into a zero-resistance state. Superfluid stiffness (phase coherence), not pair formation alone, sets the practical ceiling. This matches the empirical scaling in AutoSuperCon (`arXiv:2611.15627`, 20,354 entries across 6,793 superconductors).

## 2. Leading Ambient-Pressure Candidate Families

| Family | Key Examples | Predicted / Observed $T_c$ (1 atm) | Status and Bottleneck | Reference |
|---|---|---|---|---|
| Pressure-quenched cuprates | Hg-1223 | **151 K** (measured) | Kinetically trapped; needs ~30 GPa quench step | Chu & Deng (Mar 2026) |
| Cubic $\text{MH}_4$ ($\text{PtHg}_4$-type) | $\text{PdH}_4$, $\text{AuH}_4$, $\text{PtH}_4$ | 133 K / 89 K / 84 K (predicted) | Metastable; phonon softening drives coupling | `arXiv:2511.04222` |
| $\text{X}_2\text{MH}_6$ hydrides | $\text{Mg}_2\text{IrH}_6$, $\text{Mg}_2\text{RhH}_6$, $\text{Mg}_2\text{CoH}_6$ | 65–175 K (predicted; ~40 K lower with RPA $\mu^*$) | Only insulating $\text{Mg}_2\text{IrH}_5$ synthesized so far | `arXiv:2411.15683`, `arXiv:2611.39233`, `arXiv:2610.12563` |
| Covalent B–C / B–C–N clathrates | $\text{SrB}_3\text{C}_3$, $\text{CaB}_3\text{C}_3$, hybrid cages | ~40–100+ K (predicted) | Rigid covalent cage replaces external pressure; synthesis and doping are hard | APS / Carnegie (2024–2026) |
| Strained Ruddlesden–Popper nickelates | $\text{La}_3\text{Ni}_2\text{O}_7$ thin films | 26–45 K onset (measured) | Stacking defects and oxygen stoichiometry limit zero-resistance $T_c$ | `arXiv:2604.18385` |
| 2D carbon superlattices | "Grokene" (AI-designed) | 310–325 K mean-field; ~120 K BKT (predicted) | Unverified computationally and experimentally; 2D phase fluctuations suppress $T_c$ | `arXiv:2601.00931` |

## 3. Three Failure Modes That Break Naive Predictions

Recent 2026 `scribe-archive` papers expose three systematic errors in naive high-throughput screens:

1. **Convex-hull reference-set bias (`arXiv:2611.39233`):** Stability verdicts depend on the competing-phase database. In Mg–Ir–H (1,342 entries), adding a single missing phase flips $\text{Mg}_2\text{IrH}_6$ from "stable" to "unstable". Synthesized hydrides lie within 9.1 meV/atom of the complete hull.
2. **Underestimated Coulomb pseudopotential $\mu^*$ (`arXiv:2610.12563`):** Standard screens fix $\mu^* = 0.10\text{–}0.16$. First-principles RPA calculations yield $\mu^* \approx 0.39$ for $\text{Mg}_2\text{IrH}_6$ due to its high Fermi-level density of states $N_F$, cutting predicted $T_c$ by ~40 K.
3. **Anharmonicity, nonadiabaticity, and phase fluctuations (`arXiv:2608.14949`, `arXiv:2601.00931`):** Harmonic adiabatic Eliashberg theory overestimates $T_c$ when hydrogen anharmonicity ($A_\lambda$) or vertex corrections ($R_V$) are large. In 2D lattices, Berezinskii–Kosterlitz–Thouless (BKT) phase fluctuations slash the observable transition far below mean-field $T_c$.

## 4. Open-Source Computational Stack (2025–2026)

- **Structure generation:** `GuidedMatDiffusion` (diffusion-based crystal generation) and element-substitution search over Alexandria / Materials Project prototypes.
- **Fast screening:** SE(3)-equivariant GNNs (MatGL / FairChem / BEE-NET style surrogates) for hull distance, phonon stability, and $\alpha^2 F(\omega)$ spectral function prediction.
- **Physics verification:** Quantum ESPRESSO (`pw.x`, `ph.x`, `epw.x`), `a2f` post-processing, and SCDFT / anisotropic full-bandwidth Eliashberg solvers.
- **Experimental benchmarks:** AutoSuperCon (`arXiv:2611.15627`) and NIMS SuperCon.
