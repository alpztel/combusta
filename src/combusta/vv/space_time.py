"""Spatial and temporal discretization uncertainty and their combination.

For a transient computation the discretization error of a solution on cell size $h$
and time step $\\Delta t$ is written with separate spatial and temporal terms
(Oberkampf & Roy, 2010, Eqs. 5.27 and 8.87; Roy, 2005, Eq. 26),

$$f(h, \\Delta t) = \\tilde f + g_x h^p + g_t \\Delta t^q + \\ldots,$$

where $p$ and $q$ are the orders in space and time; a mixed term $g_{xt} h^r \\Delta t^s$
appears only for some schemes (e.g. Lax-Wendroff). Consequences used here:

- **Separate studies.** A grid study at a fixed time step carries the constant term
  $g_t \\Delta t^q$, which cancels from the observed order; its extrapolated value is
  $\\tilde f + g_t \\Delta t^q$ (Oberkampf & Roy, Eqs. 5.32-5.33 and 8.88). A time-step
  study on a fixed grid is the same analysis with $\\Delta t$ in place of $h$: for
  unsteady RANS "$\\Delta t$ is treated just as another mesh parameter" (Celik et al.,
  2006). Both studies therefore use :func:`combusta.compute_gci` or
  :func:`combusta.least_squares_uncertainty` unchanged, and each gives the uncertainty
  of one term. Adaptive time stepping must be disabled so that the time step is
  controlled explicitly (Oberkampf & Roy, Sec. 5.5.3).
- **Error terms from three solutions** (:func:`space_time_error_terms`): with the
  formal orders assumed, a base solution, one coarsened in space by $r_x$, and one
  coarsened in time by $r_t$ give
  $g_x h^p = (f_2 - f_1)/(r_x^p - 1)$ and $g_t \\Delta t^q = (f_3 - f_1)/(r_t^q - 1)$
  (Oberkampf & Roy, Eqs. 8.91-8.92; Roy, 2005, Eqs. 27-28), which shows where
  refinement pays off.
- **Combined refinement** (:func:`matched_time_refinement_ratio`): refining the time
  step by $r_t = r_x^{p/q}$ reduces both terms by the same factor (Richards, 1997, as
  given by Oberkampf & Roy, Eqs. 5.35 and 8.63).
- **Combination** (:func:`combine_numerical_uncertainties`): Oberkampf & Roy (2010,
  Eq. 13.24) and NIST IR 8298 (2020, Eq. 14) add the contributions,
  $U_N = |U_I| + |U_S| + |U_T|$, because they cannot be assumed independent; the
  root-sum-square of Coleman and Stern (Stern et al., 2001, as given by Oberkampf &
  Roy, Eq. 13.23) is available for comparison and is never larger (their Eq. 13.25).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Final, Literal, TypeAlias

from combusta.exceptions import PhysicalBoundsError

CombinationMethod: TypeAlias = Literal["sum", "rss"]

DEFAULT_COMBINATION: Final[CombinationMethod] = "sum"
"""Linear sum (Oberkampf & Roy, 2010, Eq. 13.24; NIST IR 8298, Eq. 14)."""


def _positive(value: float, name: str) -> None:
    if not (math.isfinite(value) and value > 0.0):
        raise PhysicalBoundsError(f"{name} must be finite and > 0, got {value}.")


@dataclass(frozen=True, slots=True)
class SpaceTimeErrorTerms:
    """Leading spatial and temporal error terms of the base solution.

    Attributes
    ----------
    spatial_error : float
        $g_x h^p$, signed (base solution minus its spatially converged value).
    temporal_error : float
        $g_t \\Delta t^q$, signed.
    phi_estimate : float
        Estimate of the exact solution $\\tilde f = f_1 - g_x h^p - g_t \\Delta t^q$.
    spatial_order, temporal_order : float
        Assumed orders $p$, $q$.
    space_ratio, time_ratio : float
        Coarsening factors $r_x$, $r_t$.
    """

    spatial_error: float
    temporal_error: float
    phi_estimate: float
    spatial_order: float
    temporal_order: float
    space_ratio: float
    time_ratio: float

    @property
    def dominant(self) -> Literal["spatial", "temporal"]:
        """Term with the larger magnitude, i.e. where refinement pays off."""
        return "spatial" if abs(self.spatial_error) >= abs(self.temporal_error) else "temporal"


def space_time_error_terms(
    phi_base: float,
    phi_space_coarse: float,
    phi_time_coarse: float,
    *,
    space_ratio: float,
    time_ratio: float,
    spatial_order: float,
    temporal_order: float,
) -> SpaceTimeErrorTerms:
    """Spatial and temporal error terms from three solutions (Oberkampf & Roy, Eqs. 8.87-8.92).

    Parameters
    ----------
    phi_base : float
        Solution $f_1$ on cell size $h$ and time step $\\Delta t$.
    phi_space_coarse : float
        Solution $f_2$ on $r_x h$ and $\\Delta t$.
    phi_time_coarse : float
        Solution $f_3$ on $h$ and $r_t \\Delta t$.
    space_ratio, time_ratio : float
        $r_x > 1$, $r_t > 1$.
    spatial_order, temporal_order : float
        Orders $p$, $q$, assumed equal to the formal orders; the estimate holds only
        in the asymptotic range.
    """
    for value, name in ((phi_base, "phi_base"), (phi_space_coarse, "phi_space_coarse"),
                        (phi_time_coarse, "phi_time_coarse")):
        if not math.isfinite(value):
            raise PhysicalBoundsError(f"{name} must be finite.")
    for value, name in ((spatial_order, "spatial_order"), (temporal_order, "temporal_order")):
        _positive(value, name)
    if not (math.isfinite(space_ratio) and space_ratio > 1.0 and math.isfinite(time_ratio) and time_ratio > 1.0):
        raise PhysicalBoundsError("space_ratio and time_ratio must be finite and > 1.")
    e_x = (phi_space_coarse - phi_base) / (space_ratio**spatial_order - 1.0)
    e_t = (phi_time_coarse - phi_base) / (time_ratio**temporal_order - 1.0)
    return SpaceTimeErrorTerms(
        spatial_error=e_x, temporal_error=e_t, phi_estimate=phi_base - e_x - e_t,
        spatial_order=spatial_order, temporal_order=temporal_order,
        space_ratio=space_ratio, time_ratio=time_ratio,
    )


def matched_time_refinement_ratio(space_ratio: float, spatial_order: float, temporal_order: float) -> float:
    """Time-step refinement factor $r_t = r_x^{p/q}$ (Oberkampf & Roy, Eq. 5.35; Richards, 1997).

    With this factor the spatial and temporal error terms fall by the same factor
    $r_x^p$ when space and time are refined together.
    """
    _positive(spatial_order, "spatial_order")
    _positive(temporal_order, "temporal_order")
    if not (math.isfinite(space_ratio) and space_ratio > 1.0):
        raise PhysicalBoundsError("space_ratio must be finite and > 1.")
    return float(space_ratio ** (spatial_order / temporal_order))


@dataclass(frozen=True, slots=True)
class NumericalUncertaintyBudget:
    """Numerical uncertainty from its contributions (same units and coverage).

    Attributes
    ----------
    spatial, temporal, iterative : float
        Contributions $U_S$, $U_T$, $U_I$ (absolute values).
    method : {"sum", "rss"}
        Combination rule.
    total : float
        $U_N$.
    """

    spatial: float
    temporal: float
    iterative: float
    method: CombinationMethod
    total: float

    @property
    def dominant(self) -> Literal["spatial", "temporal", "iterative"]:
        """Largest contribution."""
        parts = {"spatial": self.spatial, "temporal": self.temporal, "iterative": self.iterative}
        return max(parts, key=lambda k: parts[k])  # type: ignore[return-value]


def combine_numerical_uncertainties(
    *,
    spatial: float,
    temporal: float = 0.0,
    iterative: float = 0.0,
    method: CombinationMethod = DEFAULT_COMBINATION,
) -> NumericalUncertaintyBudget:
    """Combine spatial, temporal, and iterative uncertainties into $U_N$.

    ``"sum"``: $U_N = |U_I| + |U_S| + |U_T|$ (Oberkampf & Roy, 2010, Eq. 13.24; NIST IR
    8298, Eq. 14), which assumes nothing about their dependence. ``"rss"``:
    $U_N = \\sqrt{U_I^2 + U_S^2 + U_T^2}$ (Stern et al., 2001, as given by Oberkampf &
    Roy, Eq. 13.23), which treats them as independent. All contributions must have the
    same units and the same coverage (all expanded or all standard uncertainties).
    """
    values = {"spatial": spatial, "temporal": temporal, "iterative": iterative}
    for name, value in values.items():
        if not math.isfinite(value):
            raise PhysicalBoundsError(f"{name} must be finite.")
    s, t, i = abs(float(spatial)), abs(float(temporal)), abs(float(iterative))
    if method == "sum":
        total = s + t + i
    elif method == "rss":
        total = math.sqrt(s * s + t * t + i * i)
    else:
        raise ValueError(f"method must be 'sum' or 'rss', got {method!r}.")
    return NumericalUncertaintyBudget(spatial=s, temporal=t, iterative=i, method=method, total=total)
