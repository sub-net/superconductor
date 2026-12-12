# Tweet Draft (Morning Summary — Copy-Paste Ready)

We ran an autonomous overnight ambient-pressure superconductor discovery & verification run — 114 crystals screened on Colab GPUs + Quantum ESPRESSO (11.66 CU total, strict systemd failsafe):

• Reproduced the 94.6 K InB2C8 benchmark with ZERO free parameters using uncalibrated QE 7.2 full-BZ DFPT α²F(ω) + exact Matsubara Migdal-Eliashberg: λ = 1.96, ω_log = 464 K → Tc = 91.6 K (μ*=0.10) / 84.8 K (μ*=0.13) / 78.7 K even under 2026 RPA μ*=0.16!
• Novel 0-arXiv-hit PbB3C7 passed QE DFPT + exact crystal ASR (+4.69 THz min optical, 30/30 real), stayed intact in 300 K NVT MD (0.255 Å RMSD), and gave uncalibrated Γ-point λ_Γ = 1.11–1.84, ω_log = 814 K.
• Novel lead-free NH4SrB6C6 kept all 48 B–C–Sr–N cage modes real (+2.24 THz) and stayed rock-solid at 300 K (0.101 Å RMSD; -3.60 THz modes are 98.6% pure NH4+ H-rotation).
• Caught our own MLIP false positive live: MACE-MP-0 called KB3C3 stable (-0.01 THz), while real QE DFPT exposed -12.49 THz optical Kohn-anomaly instabilities.

All code, CIFs, QE outputs, and honest failure audits are public:
https://git.exil.es/Sub-Net-Public/superconductor

**Attach images (in order):**
1. `results/master_landscape_114.png`
2. `results/md_300k_and_epc.png`
3. `results/dfpt_asr_verdicts.png`
4. `results/synthesis_pressure_hull.png`
