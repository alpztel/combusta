"""High-altitude Aero-Diesel spray breakup and penetration scaling correlations."""

from __future__ import annotations

from combusta.spray.correlations import (
    AltitudeSprayRiskResult,
    HiroyasuAraiResult,
    NaberSiebersResult,
    SprayValidationMetrics,
    compute_spray_validation_metrics,
    evaluate_altitude_spray_risk,
    hiroyasu_arai_penetration,
    naber_siebers_penetration,
)
from combusta.spray.variable_profile import (
    FULLY_DEVELOPED_ALPHA,
    SteadyJetMixing,
    VariableProfilePenetration,
    profile_momentum_factor,
    steady_jet_mixing,
    variable_profile_penetration,
    variable_profile_time,
)

__all__ = [
    "FULLY_DEVELOPED_ALPHA",
    "AltitudeSprayRiskResult",
    "HiroyasuAraiResult",
    "NaberSiebersResult",
    "SprayValidationMetrics",
    "SteadyJetMixing",
    "VariableProfilePenetration",
    "compute_spray_validation_metrics",
    "evaluate_altitude_spray_risk",
    "hiroyasu_arai_penetration",
    "naber_siebers_penetration",
    "profile_momentum_factor",
    "steady_jet_mixing",
    "variable_profile_penetration",
    "variable_profile_time",
]
