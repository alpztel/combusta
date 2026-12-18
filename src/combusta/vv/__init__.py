"""Verification (GCI, Richardson extrapolation) and validation (ASME V&V 20-2009)."""

from __future__ import annotations

from combusta.vv.gci import (
    ASME_MIN_REFINEMENT_RATIO,
    DEFAULT_THREE_GRID_FS,
    ConvergenceRegime,
    GCIResult,
    GridSizeResult,
    compute_gci,
    compute_grid_size,
)
from combusta.vv.least_squares import (
    LeastSquaresUncertaintyResult,
    PowerSeriesFit,
    grid_weights,
    least_squares_uncertainty,
)
from combusta.vv.iterative import IterativeErrorFit, iterative_error_estimate
from combusta.vv.space_time import (
    SpaceTimeFit,
    TWO_GRID_SAFETY_FACTOR,
    space_time_least_squares,
    NumericalUncertaintyBudget,
    SpaceTimeErrorTerms,
    combine_numerical_uncertainties,
    matched_time_refinement_ratio,
    space_time_error_terms,
)
from combusta.vv.validation import (
    DEFAULT_GCI_COVERAGE_FACTOR,
    DEFAULT_VALIDATION_COVERAGE_FACTOR,
    ValidationResult,
    experimental_uncertainty,
    input_uncertainty,
    numerical_uncertainty_from_gci,
    numerical_uncertainty_from_least_squares,
    sensitivity_coefficient,
    validate,
)

__all__ = [
    "SpaceTimeFit",
    "TWO_GRID_SAFETY_FACTOR",
    "space_time_least_squares",
    "IterativeErrorFit",
    "iterative_error_estimate",
    "NumericalUncertaintyBudget",
    "SpaceTimeErrorTerms",
    "combine_numerical_uncertainties",
    "matched_time_refinement_ratio",
    "space_time_error_terms",
    "DEFAULT_GCI_COVERAGE_FACTOR",
    "DEFAULT_VALIDATION_COVERAGE_FACTOR",
    "ValidationResult",
    "experimental_uncertainty",
    "input_uncertainty",
    "numerical_uncertainty_from_gci",
    "numerical_uncertainty_from_least_squares",
    "LeastSquaresUncertaintyResult",
    "PowerSeriesFit",
    "grid_weights",
    "least_squares_uncertainty",
    "sensitivity_coefficient",
    "validate",
    "ASME_MIN_REFINEMENT_RATIO",
    "DEFAULT_THREE_GRID_FS",
    "ConvergenceRegime",
    "GCIResult",
    "GridSizeResult",
    "compute_gci",
    "compute_grid_size",
]
