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
  of one term; their errors for the shared run add (Eça et al., 2019, Eq. 10). The
  time step must be controlled explicitly: either disable adaptive time stepping
  (Oberkampf & Roy, Sec. 5.5.3) or store the time-step sequence the adaptive algorithm
  produced and repeat the run with the whole sequence scaled by a factor, analogous to
  grid refinement (Roache, 2009, Sec. 8.11).
- **Error terms from three solutions** (:func:`space_time_error_terms`): with the
  formal orders assumed, a base solution, one coarsened in space by $r_x$, and one
  coarsened in time by $r_t$ give
  $g_x h^p = (f_2 - f_1)/(r_x^p - 1)$ and $g_t \\Delta t^q = (f_3 - f_1)/(r_t^q - 1)$
  (Oberkampf & Roy, Eqs. 8.91-8.92; Roy, 2005, Eqs. 27-28), which shows where
  refinement pays off. Each term rests on two solutions and an assumed order, so its
  uncertainty uses the two-grid factor of safety $F_s = 3$ (Roache, 2009, Sec. 5.9).
- **Arbitrary grids and time steps** (:func:`space_time_least_squares`): five or more
  runs with at least two cell sizes and two time steps are fitted in the
  least-squares sense to
  $\\phi_i = \\phi_0 + \\alpha_x (h_i/h_1)^{p_x} + \\alpha_t (\\tau_i/\\tau_1)^{p_t}$
  (Eça et al., 2019, Eq. 4 and Sec. 2.3.3); with fixed formal orders three runs suffice.
- **Combined refinement** (:func:`matched_time_refinement_ratio`): refining the time
  step by $r_t = r_x^{p/q}$ reduces both terms by the same factor (Richards, 1997, as
  given by Oberkampf & Roy, Eqs. 5.35 and 8.63).
- **Combination** (:func:`combine_numerical_uncertainties`): Oberkampf & Roy (2010,
  Eq. 13.24) and NIST IR 8298 (2020, Eq. 14) add the contributions,
  $U_N = |U_I| + |U_S| + |U_T|$, because they cannot be assumed independent; the
  root-sum-square of Coleman and Stern (Stern et al., 2001, as given by Oberkampf &
  Roy, Eq. 13.23) is available for comparison and is never larger (their Eq. 13.25).
  Roache (2009, Sec. 5.10.2) likewise adds directional GCI contributions. Eça et al.
  (2019, Sec. 4.4) show with manufactured solutions that iterative and discretization
  errors are not independent and that the root-sum-square is not conservative, while
  the sum always bounds the numerical error.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Final, Literal, TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import minimize

from combusta.exceptions import PhysicalBoundsError

CombinationMethod: TypeAlias = Literal["sum", "rss"]

TWO_GRID_SAFETY_FACTOR: Final[float] = 3.0
"""Factor of safety for an error estimate from two solutions with an assumed order (Roache, 2009, Sec. 5.9)."""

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
    safety_factor : float
        $F_s$ applied by :attr:`spatial_uncertainty` and :attr:`temporal_uncertainty`.
    """

    spatial_error: float
    temporal_error: float
    phi_estimate: float
    spatial_order: float
    temporal_order: float
    space_ratio: float
    time_ratio: float
    safety_factor: float = TWO_GRID_SAFETY_FACTOR

    @property
    def spatial_uncertainty(self) -> float:
        """$U_S = F_s |g_x h^p|$ (two-grid GCI, Roache, 2009, Sec. 5.9)."""
        return self.safety_factor * abs(self.spatial_error)

    @property
    def temporal_uncertainty(self) -> float:
        """$U_T = F_s |g_t \\Delta t^q|$ (two-grid GCI, Roache, 2009, Sec. 5.9)."""
        return self.safety_factor * abs(self.temporal_error)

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
    safety_factor: float = TWO_GRID_SAFETY_FACTOR,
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
    safety_factor : float, default=3
        $F_s$ for the uncertainties; 3 for an error estimate from two solutions with an
        assumed order (Roache, 2009, Sec. 5.9).
    """
    for value, name in ((phi_base, "phi_base"), (phi_space_coarse, "phi_space_coarse"),
                        (phi_time_coarse, "phi_time_coarse")):
        if not math.isfinite(value):
            raise PhysicalBoundsError(f"{name} must be finite.")
    for value, name in ((spatial_order, "spatial_order"), (temporal_order, "temporal_order")):
        _positive(value, name)
    if not (math.isfinite(space_ratio) and space_ratio > 1.0 and math.isfinite(time_ratio) and time_ratio > 1.0):
        raise PhysicalBoundsError("space_ratio and time_ratio must be finite and > 1.")
    _positive(safety_factor, "safety_factor")
    e_x = (phi_space_coarse - phi_base) / (space_ratio**spatial_order - 1.0)
    e_t = (phi_time_coarse - phi_base) / (time_ratio**temporal_order - 1.0)
    return SpaceTimeErrorTerms(
        spatial_error=e_x, temporal_error=e_t, phi_estimate=phi_base - e_x - e_t,
        spatial_order=spatial_order, temporal_order=temporal_order,
        space_ratio=space_ratio, time_ratio=time_ratio, safety_factor=safety_factor,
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
        if self.spatial >= self.temporal and self.spatial >= self.iterative:
            return "spatial"
        return "temporal" if self.temporal >= self.iterative else "iterative"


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


_ORDER_BOUNDS: Final[tuple[float, float]] = (0.05, 8.0)
_ORDER_SCAN: Final[NDArray[np.float64]] = np.arange(0.1, 6.0001, 0.1)


@dataclass(frozen=True, slots=True)
class SpaceTimeFit:
    """Least-squares fit $\\phi_i = \\phi_0 + \\alpha_x (h_i/h_1)^{p_x} + \\alpha_t (\\tau_i/\\tau_1)^{p_t}$.

    Eça et al. (2019), Eq. 4; $h_1$ and $\\tau_1$ are the smallest cell size and time
    step of the data, so $\\alpha_x$ and $\\alpha_t$ are the spatial and temporal error
    terms of a run on the finest grid with the smallest time step.

    Attributes
    ----------
    phi0 : float
        Estimate of the exact solution $\\phi_0$.
    alpha_x, alpha_t : float
        Error constants (units of $\\phi$).
    spatial_order, temporal_order : float
        $p_x$, $p_t$ (fixed or fitted).
    fitted_orders : tuple[bool, bool]
        Whether $p_x$ and $p_t$ were fitted.
    sigma : float
        Standard deviation of the fit, $\\sqrt{\\sum (\\phi_i - \\phi_\\mathrm{fit})^2 / (n - n_u)}$
        with $n_u$ unknowns; ``nan`` for an exactly determined system.
    h_ref, dt_ref : float
        $h_1$, $\\tau_1$.
    order_at_bound : bool
        A fitted order lies at the search bound (0.05 or 8); the fit is not reliable.
    """

    phi0: float
    alpha_x: float
    alpha_t: float
    spatial_order: float
    temporal_order: float
    fitted_orders: tuple[bool, bool]
    sigma: float
    h_ref: float
    dt_ref: float
    order_at_bound: bool

    def spatial_error(self, h: ArrayLike) -> NDArray[np.float64]:
        """$\\alpha_x (h/h_1)^{p_x}$."""
        return np.asarray(self.alpha_x * (np.asarray(h, dtype=np.float64) / self.h_ref) ** self.spatial_order,
                          dtype=np.float64)

    def temporal_error(self, dt: ArrayLike) -> NDArray[np.float64]:
        """$\\alpha_t (\\tau/\\tau_1)^{p_t}$."""
        return np.asarray(self.alpha_t * (np.asarray(dt, dtype=np.float64) / self.dt_ref) ** self.temporal_order,
                          dtype=np.float64)

    def value(self, h: ArrayLike, dt: ArrayLike) -> NDArray[np.float64]:
        """Fitted solution $\\phi_0 + \\alpha_x (h/h_1)^{p_x} + \\alpha_t (\\tau/\\tau_1)^{p_t}$."""
        return np.asarray(self.phi0 + self.spatial_error(h) + self.temporal_error(dt), dtype=np.float64)


def _space_time_linear(phi: NDArray[np.float64], x: NDArray[np.float64], t: NDArray[np.float64],
                       px: float, pt: float) -> tuple[NDArray[np.float64], float, int]:
    cols = np.column_stack([np.ones_like(x), x**px, t**pt])
    coef, _, rank, _ = np.linalg.lstsq(cols, phi, rcond=None)
    res = phi - cols @ coef
    return np.asarray(coef, dtype=np.float64), float(res @ res), int(rank)


def space_time_least_squares(
    phi: ArrayLike,
    h: ArrayLike,
    dt: ArrayLike,
    *,
    spatial_order: float | None = None,
    temporal_order: float | None = None,
) -> SpaceTimeFit:
    """Fit spatial and temporal error terms to runs on arbitrary grids and time steps.

    Eça et al. (2019, Sec. 2.3.3): the runs must involve at least two cell sizes and
    two time steps. With both orders fixed (e.g. the formal orders) the fit is linear
    and needs three runs; each fitted order adds one unknown, so five runs are needed
    to fit both. For fixed orders the fit is linear; fitted orders are found by
    scanning $0.1 \\le p \\le 6$ and refining within $0.05 \\le p \\le 8$ (a numerical
    choice; the paper gives no algorithm). As the authors note, some combinations of
    runs give an ill-conditioned or unsolvable system; those raise an error.

    Returns an error estimate, not an uncertainty: the paper gives no factor of safety
    for this fit.
    """
    phi_arr = np.asarray(phi, dtype=np.float64).ravel()
    h_arr = np.asarray(h, dtype=np.float64).ravel()
    dt_arr = np.asarray(dt, dtype=np.float64).ravel()
    if not (phi_arr.size == h_arr.size == dt_arr.size):
        raise PhysicalBoundsError("phi, h, and dt must have the same length.")
    if not (np.all(np.isfinite(phi_arr)) and np.all(np.isfinite(h_arr)) and np.all(np.isfinite(dt_arr))
            and np.all(h_arr > 0.0) and np.all(dt_arr > 0.0)):
        raise PhysicalBoundsError("phi must be finite; h and dt finite and > 0.")
    if np.unique(h_arr).size < 2 or np.unique(dt_arr).size < 2:
        raise PhysicalBoundsError("At least two cell sizes and two time steps are required (Eça et al., 2019).")
    for value, name in ((spatial_order, "spatial_order"), (temporal_order, "temporal_order")):
        if value is not None:
            _positive(value, name)
    fit_x, fit_t = spatial_order is None, temporal_order is None
    n_unknowns = 3 + int(fit_x) + int(fit_t)
    if phi_arr.size < n_unknowns:
        raise PhysicalBoundsError(f"{n_unknowns} unknowns need at least {n_unknowns} runs, got {phi_arr.size}.")
    h_ref, dt_ref = float(h_arr.min()), float(dt_arr.min())
    x, t = h_arr / h_ref, dt_arr / dt_ref
    fixed_x = 0.0 if spatial_order is None else float(spatial_order)
    fixed_t = 0.0 if temporal_order is None else float(temporal_order)

    def residual(orders: NDArray[np.float64]) -> float:
        px = float(orders[0]) if fit_x else fixed_x
        pt = float(orders[-1]) if fit_t else fixed_t
        return _space_time_linear(phi_arr, x, t, px, pt)[1]

    at_bound = False
    if fit_x or fit_t:
        grids = [_ORDER_SCAN] * (int(fit_x) + int(fit_t))
        candidates = np.array(np.meshgrid(*grids, indexing="ij")).reshape(len(grids), -1).T
        values = np.array([residual(c) for c in candidates])
        start = candidates[int(np.argmin(values))]
        res = minimize(residual, start, method="L-BFGS-B", bounds=[_ORDER_BOUNDS] * len(grids),
                       options={"ftol": 1e-30, "gtol": 1e-14, "maxiter": 2000})
        best = np.asarray(res.x if float(res.fun) <= float(values.min()) else start, dtype=np.float64)
        at_bound = bool(np.any(np.isclose(best, _ORDER_BOUNDS[0]) | np.isclose(best, _ORDER_BOUNDS[1])))
        px = float(best[0]) if fit_x else fixed_x
        pt = float(best[-1]) if fit_t else fixed_t
    else:
        px, pt = fixed_x, fixed_t

    coef, sse, rank = _space_time_linear(phi_arr, x, t, px, pt)
    if rank < 3:
        raise PhysicalBoundsError("The runs do not separate the spatial and temporal terms (rank-deficient fit).")
    dof = phi_arr.size - n_unknowns
    data_range = float(phi_arr.max() - phi_arr.min())
    if dof == 0 and math.sqrt(sse) > 1.0e-6 * max(data_range, abs(float(phi_arr.mean())) * 1e-12):
        raise PhysicalBoundsError("No exact solution for this combination of runs (Eça et al., 2019, Sec. 4.3).")
    sigma = math.sqrt(sse / dof) if dof > 0 else math.nan
    return SpaceTimeFit(
        phi0=float(coef[0]), alpha_x=float(coef[1]), alpha_t=float(coef[2]), spatial_order=px,
        temporal_order=pt, fitted_orders=(fit_x, fit_t), sigma=sigma, h_ref=h_ref, dt_ref=dt_ref,
        order_at_bound=at_bound,
    )
