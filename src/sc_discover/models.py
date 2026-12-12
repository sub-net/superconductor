"""Core data models for ambient-pressure superconductor discovery and auditing."""

from __future__ import annotations

from enum import StrEnum
from pydantic import BaseModel, Field


class VerificationTier(StrEnum):
    """Strict scientific verification tier (never claim DFPT stability from MLIP alone)."""

    MACE_ONLY = "MACE-only"
    DFT_ELECTRONIC_ONLY = "DFT-electronic-only"
    DFPT_GAMMA_ASR_VERIFIED = "DFPT-Gamma-ASR-verified"
    DFPT_GAMMA_CAGE_REAL_ROTOR_SADDLE = "DFPT-Gamma-cage-real-rotor-saddle"
    DFPT_FULL_BZ_VERIFIED = "DFPT-full-BZ-verified"
    DFPT_FAILED = "DFPT-FAILED"


class PrototypeFamily(StrEnum):
    X2MH6 = "X2MH6_Fm3m"
    MH4 = "MH4_Im3m"
    XYB6C6 = "XYB6C6_clathrate"
    XB2C8_10ATOM = "XB2C8_10atom_clathrate"
    BCN_CLATHRATE = "BCN_clathrate"
    XB12_SUPERATOM = "XB12_dodecaboride"
    M4H = "M4H_antiperovskite"
    HYBRID_CAGE = "X_BH_3C3_hybrid_clathrate"
    BENCHMARK = "benchmark"


class SpectralModel(BaseModel):
    """Parameterized Eliashberg spectral function alpha^2 F(omega) built from Lorentzian modes."""

    # List of (center_meV, width_meV, partial_lambda) tuples
    modes: list[tuple[float, float, float]] = Field(
        description="Phonon coupling modes as (center_meV, fwhm_meV, partial_lambda)"
    )

    @property
    def total_lambda(self) -> float:
        return sum(m[2] for m in self.modes)


class MaterialCandidate(BaseModel):
    """Candidate ambient-pressure superconductor with structural and electronic descriptors."""

    formula: str
    family: PrototypeFamily
    space_group: str
    pressure_gpa: float = 0.0
    dimensionality: int = Field(default=3, ge=1, le=3)
    lattice_a_angstrom: float = Field(gt=0.0)
    volume_per_atom_a3: float = Field(gt=0.0)

    # Core electron-phonon and electronic descriptors
    lambda_epc: float = Field(gt=0.0, description="Harmonic adiabatic electron-phonon coupling lambda")
    omega_log_k: float = Field(gt=0.0, description="Logarithmic average phonon frequency in Kelvin")
    omega_2_k: float = Field(gt=0.0, description="RMS phonon frequency omega_2 in Kelvin")
    dos_ef_states_ev_atom: float = Field(
        gt=0.0, description="Electronic DOS at Fermi level N(E_F) in states/(eV * atom * spin)"
    )
    fermi_energy_ev: float = Field(default=6.0, gt=0.1, description="Effective electronic bandwidth/E_F in eV")
    superfluid_stiffness_k: float = Field(
        default=1500.0,
        gt=0.0,
        description="Effective phase-stiffness scale T_theta (K) limiting phase coherence",
    )

    # Thermodynamic & dynamic stability descriptors
    e_hull_mev_atom: float = Field(
        ge=0.0, description="Reported energy above convex hull in meV/atom"
    )
    hull_reference_size: int = Field(
        default=300,
        ge=1,
        description="Number of competing phases in the convex-hull reference set",
    )
    has_light_hydrogen_modes: bool = True
    anharmonicity_index: float = Field(
        default=0.15,
        ge=0.0,
        le=1.0,
        description="Normalized anharmonicity indicator (0=harmonic, 1=strongly quantum anharmonic)",
    )
    anharmonic_stabilizes_lattice: bool = Field(
        default=False,
        description="True if quantum zero-point motion stabilizes a classically soft mode (e.g. RbPbB6C6)",
    )
    steric_tolerance: float = Field(
        default=1.0,
        gt=0.0,
        description="Geometric packing tolerance (~1.0 ideal; <0.85 or >1.15 strained)",
    )

    # Optional explicit spectral modes and provenance
    spectral: SpectralModel | None = None
    source_ref: str = "generated"
    experimental_tc_k: float | None = None
    published_dft_tc_k: float | None = None
    notes: str = ""


class FailureAudit(BaseModel):
    """Explicit 2026 failure-mode breakdown grounded in recent arXiv literature."""

    # Trap 1: RPA-informed Coulomb repulsion (arXiv:2610.12563)
    mu_rpa: float
    mu_star_rpa: float
    delta_tc_mu_star_k: float

    # Trap 2: Anharmonicity & nonadiabatic vertex corrections (arXiv:2608.14949)
    a_lambda: float = Field(description="Anharmonic lambda renormalization factor (1 = unchanged)")
    r_vertex: float = Field(description="Nonadiabatic Migdal ratio omega_ph / E_F")
    lambda_effective: float
    omega_log_effective_k: float
    delta_tc_anharm_vertex_k: float

    # Trap 3a: Phase coherence / BKT ceiling (Nov 2026 Science + arXiv:2611.15627 + arXiv:2601.00931)
    tc_phase_ceiling_k: float
    phase_limited: bool

    # Trap 3b: Convex-hull reference-set risk (arXiv:2611.39233)
    effective_hull_mev_atom: float
    hull_flip_risk: float = Field(ge=0.0, le=1.0)
    synthesis_tier: str

    # Trap 4: MLIP Kohn-anomaly blind spot (discovered in this campaign on KB3C3: MACE -0.01 THz vs DFPT -12.49 THz)
    verification_tier: VerificationTier = VerificationTier.MACE_ONLY
    mlip_kohn_anomaly_risk: str = "unverified_by_dfpt"


class ScreeningResult(BaseModel):
    """Full physics + audit output for one candidate material."""

    candidate: MaterialCandidate
    tc_allen_dynes_naive_k: float
    tc_eliashberg_naive_k: float
    tc_eliashberg_corrected_k: float
    tc_realistic_k: float
    audit: FailureAudit
    composite_score: float
    arxiv_hits: int | None = None
    arxiv_top_ids: list[str] = Field(default_factory=list)
    novelty_status: str = "unchecked"
