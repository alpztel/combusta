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
from combusta.spray.liquid_length import (
    SIEBERS_A,
    SIEBERS_ANGLE_C,
    SIEBERS_B,
    SIEBERS_B_THEORETICAL,
    FuelVaporizationProperties,
    LiquidLengthResult,
    SaturationState,
    dimensionless_liquid_length,
    fuel_ambient_flow_ratio,
    liquid_length_from_b,
    siebers_liquid_length,
    siebers_saturation_state,
    siebers_spreading_angle_deg,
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
    "SIEBERS_A",
    "SIEBERS_ANGLE_C",
    "SIEBERS_B",
    "SIEBERS_B_THEORETICAL",
    "FuelVaporizationProperties",
    "LiquidLengthResult",
    "SaturationState",
    "AltitudeSprayRiskResult",
    "HiroyasuAraiResult",
    "NaberSiebersResult",
    "SprayValidationMetrics",
    "SteadyJetMixing",
    "VariableProfilePenetration",
    "compute_spray_validation_metrics",
    "dimensionless_liquid_length",
    "fuel_ambient_flow_ratio",
    "liquid_length_from_b",
    "siebers_liquid_length",
    "siebers_saturation_state",
    "siebers_spreading_angle_deg",
    "evaluate_altitude_spray_risk",
    "hiroyasu_arai_penetration",
    "naber_siebers_penetration",
    "profile_momentum_factor",
    "steady_jet_mixing",
    "variable_profile_penetration",
    "variable_profile_time",
]
