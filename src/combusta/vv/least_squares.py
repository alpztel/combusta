"""Least-squares numerical uncertainty from four or more grids (Eça & Hoekstra, 2014).

The three-grid GCI needs data in the asymptotic range without scatter; adaptive or
unstructured meshes, flux limiters, and turbulence-model switches rarely deliver that.
Eça & Hoekstra (2014) fit truncated power series of the typical cell size $h_i$ to
$n_g \\ge 4$ solutions in the least-squares sense,

$$\\delta_{RE} = \\phi_i - \\phi_0 = \\alpha h_i^p, \\quad
  \\delta_1 = \\alpha h_i, \\quad \\delta_2 = \\alpha h_i^2, \\quad
  \\delta_{12} = \\alpha_1 h_i + \\alpha_2 h_i^2 \\qquad \\text{(Eqs. 1, 5–7)},$$

each without weights and with weights $w_i = h_i^{-1} / \\sum_j h_j^{-1}$ (Eq. 16).
The standard deviation of a fit is

$$\\sigma = \\sqrt{\\frac{\\sum_i n w_i\\,(\\phi_i - \\phi_\\mathrm{fit}(h_i))^2}{n_g - n_p}},$$

with $n w_i = n_g w_i$ ($n w_i = 1$ without weights) and $n_p$ fitted parameters
(Appendix B). The procedure of their Appendix A:

1. Fit $\\delta_{RE}$ with and without weights. If a fit has $0.5 \\le p \\le 2$, the error
   is $\\delta_{RE}$ (the in-range fit with the smaller $\\sigma$). Otherwise, with the
   observed order $p$ of the better fit with $p > 0$: for $p > 2$ the error is the better
   (smaller $\\sigma$) of the four fits of $\\delta_1$ and $\\delta_2$; for $p < 0.5$, or no
   fit with $p > 0$ (anomalous behaviour), the best of the six fits of $\\delta_1$,
   $\\delta_2$, $\\delta_{12}$.
2. Data range $\\Delta_\\phi = (\\phi_\\max - \\phi_\\min) / (n_g - 1)$ (Eq. 19).
3. $F_s = 1.25$ if $0.5 \\le p < 2.1$ and $\\sigma < \\Delta_\\phi$, else $F_s = 3$.
4. With $\\epsilon_\\phi(\\phi_i) = |\\delta(h_i)|$ of the selected fit,

$$U_\\phi(\\phi_i) = F_s\\,\\epsilon_\\phi(\\phi_i) + \\sigma + |\\phi_i - \\phi_\\mathrm{fit}|
  \\quad (\\sigma < \\Delta_\\phi), \\qquad
  U_\\phi(\\phi_i) = 3\\,\\frac{\\sigma}{\\Delta_\\phi}\\left(\\epsilon_\\phi(\\phi_i) + \\sigma
  + |\\phi_i - \\phi_\\mathrm{fit}|\\right) \\quad (\\sigma \\ge \\Delta_\\phi),$$

an interval meant to contain the exact solution with 95 % coverage (Eq. 18). For
monotonic data without scatter the method reduces to the GCI with $F_s = 1.25$.

Where Section 2.4 and Appendix A differ (Section 2.4 first picks the better fit with
$p > 0$ and then checks its range; Appendix A accepts any in-range fit), Appendix A,
the authors' summary of the procedure, is followed. The procedure assumes a
discretization of second order at most, negligible round-off and iterative errors, and
geometrically similar grids characterized by one cell size.

Numerical choices not specified in the paper: $\\delta_{RE}$ is fitted by minimizing
the residual over $p$ (for fixed $p$ the fit is linear), scanning $-8 \\le p \\le 8$ and
refining the best point; cell sizes are scaled by the finest one internally, which
changes neither $\\phi_0$, $p$, nor $\\sigma$.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Final, Literal, TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import minimize_scalar

from combusta.exceptions import PhysicalBoundsError

FloatArray: TypeAlias = NDArray[np.float64]
Estimator: TypeAlias = Literal["observed", "first", "second", "first_second"]
Behaviour: TypeAlias = Literal["monotonic", "anomalous"]

MIN_GRIDS: Final[int] = 4
"""Minimum number of grids of the procedure."""

ORDER_RANGE: Final[tuple[float, float]] = (0.5, 2.0)
"""Observed orders for which the error is estimated with $\\delta_{RE}$."""

RELIABLE_ORDER_LIMIT: Final[float] = 2.1
"""Upper observed order (exclusive) for the safety factor 1.25 (tolerance of their footnote 4)."""

SAFETY_FACTOR_RELIABLE: Final[float] = 1.25
SAFETY_FACTOR_UNRELIABLE: Final[float] = 3.0

_P_SCAN: Final[FloatArray] = np.linspace(-8.0, 8.0, 3201)
_P_MIN_ABS: Final[float] = 1.0e-3


@dataclass(frozen=True, slots=True)
class PowerSeriesFit:
    """One least-squares fit of a truncated power series of the cell size.

    Attributes
    ----------
    estimator : {"observed", "first", "second", "first_second"}
        $\\delta_{RE}$, $\\delta_1$, $\\delta_2$, or $\\delta_{12}$.
    weighted : bool
        Fitted with the weights $w_i \\propto 1/h_i$.
    phi0 : float
        Estimate of the exact solution $\\phi_0$.
    coefficients : tuple[float, ...]
        $\\alpha$, or $(\\alpha_1, \\alpha_2)$ for $\\delta_{12}$, for the cell size in the
        caller's units.
    order : float
        Exponent of the single-term series ($p$, 1, or 2); ``nan`` for $\\delta_{12}$.
    sigma : float
        Standard deviation of the fit $\\sigma$.
    """

    estimator: Estimator
    weighted: bool
    phi0: float
    coefficients: tuple[float, ...]
    order: float
    sigma: float

    def error(self, h: ArrayLike) -> FloatArray:
        """Discretization error $\\delta(h) = \\phi_\\mathrm{fit}(h) - \\phi_0$."""
        x = np.asarray(h, dtype=np.float64)
        if self.estimator == "first_second":
            a1, a2 = self.coefficients
            return np.asarray(a1 * x + a2 * x**2, dtype=np.float64)
        return np.asarray(self.coefficients[0] * x**self.order, dtype=np.float64)

    def value(self, h: ArrayLike) -> FloatArray:
        """Fitted solution $\\phi_\\mathrm{fit}(h) = \\phi_0 + \\delta(h)$."""
        return np.asarray(self.phi0 + self.error(h), dtype=np.float64)


@dataclass(frozen=True, slots=True)
class LeastSquaresUncertaintyResult:
    """Numerical uncertainty of a grid study by the procedure of Eça & Hoekstra (2014).

    Arrays are ordered from the finest to the coarsest grid.

    Attributes
    ----------
    h, phi : FloatArray
        Typical cell sizes and solutions.
    observed_fits : tuple[PowerSeriesFit, ...]
        The unweighted and weighted fits of $\\delta_{RE}$.
    candidate_fits : tuple[PowerSeriesFit, ...]
        Fits among which the error estimate was chosen.
    selected : PowerSeriesFit
        Fit with the smallest standard deviation among the candidates.
    observed_order : float
        Observed order $p$ deciding the estimator and the safety factor (``nan`` when no
        fit of $\\delta_{RE}$ has $p > 0$).
    behaviour : {"monotonic", "anomalous"}
        ``"anomalous"`` when no fit of $\\delta_{RE}$ has $p > 0$.
    data_range : float
        $\\Delta_\\phi$ (Eq. 19).
    safety_factor : float
        $F_s$.
    uncertainty : FloatArray
        $U_\\phi(\\phi_i)$ for every grid (95 % coverage intended).
    """

    h: FloatArray
    phi: FloatArray
    observed_fits: tuple[PowerSeriesFit, ...]
    candidate_fits: tuple[PowerSeriesFit, ...]
    selected: PowerSeriesFit
    observed_order: float
    behaviour: Behaviour
    data_range: float
    safety_factor: float
    uncertainty: FloatArray

    @property
    def phi_fine(self) -> float:
        """Finest-grid solution $\\phi_1$."""
        return float(self.phi[0])

    @property
    def uncertainty_fine(self) -> float:
        """Uncertainty $U_\\phi$ of the finest-grid solution."""
        return float(self.uncertainty[0])

    @property
    def error_estimate(self) -> FloatArray:
        """$\\epsilon_\\phi(\\phi_i) = |\\delta(h_i)|$ of the selected fit."""
        return np.abs(self.selected.error(self.h))

    @property
    def reliable(self) -> bool:
        """Error estimate deemed reliable ($F_s = 1.25$)."""
        return self.safety_factor == SAFETY_FACTOR_RELIABLE


def grid_weights(h: ArrayLike) -> FloatArray:
    """Weights $w_i = h_i^{-1} / \\sum_j h_j^{-1}$ (Eq. 16)."""
    inv = 1.0 / np.asarray(h, dtype=np.float64)
    return np.asarray(inv / inv.sum(), dtype=np.float64)


def _linear_fit(columns: FloatArray, phi: FloatArray, w: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Weighted linear least squares: coefficients and fitted values."""
    sw = np.sqrt(w)
    coef, *_ = np.linalg.lstsq(columns * sw[:, None], phi * sw, rcond=None)
    return np.asarray(coef, dtype=np.float64), np.asarray(columns @ coef, dtype=np.float64)


def _sigma(phi: FloatArray, fitted: FloatArray, nw: FloatArray, n_params: int) -> float:
    return math.sqrt(float(np.sum(nw * (phi - fitted) ** 2)) / (phi.size - n_params))


def _fit_fixed(estimator: Estimator, x: FloatArray, h_scale: float, phi: FloatArray,
               w: FloatArray, nw: FloatArray, weighted: bool) -> PowerSeriesFit:
    if estimator == "first_second":
        cols = np.column_stack([np.ones_like(x), x, x**2])
        coef, fitted = _linear_fit(cols, phi, w)
        return PowerSeriesFit(estimator, weighted, float(coef[0]),
                              (float(coef[1]) / h_scale, float(coef[2]) / h_scale**2), math.nan,
                              _sigma(phi, fitted, nw, 3))
    order = 1.0 if estimator == "first" else 2.0
    cols = np.column_stack([np.ones_like(x), x**order])
    coef, fitted = _linear_fit(cols, phi, w)
    return PowerSeriesFit(estimator, weighted, float(coef[0]), (float(coef[1]) / h_scale**order,), order,
                          _sigma(phi, fitted, nw, 2))


def _fit_observed(x: FloatArray, h_scale: float, phi: FloatArray, w: FloatArray, nw: FloatArray,
                  weighted: bool) -> PowerSeriesFit:
    wn = w / w.sum()
    mean_phi = float(wn @ phi)

    def profile(p: FloatArray) -> FloatArray:
        # Residual of the linear fit phi ~ a + b x^p for each p, in closed form.
        t = x[None, :] ** p[:, None]
        dt = t - (t @ wn)[:, None]
        dphi = phi - mean_phi
        slope = (dt @ (wn * dphi)) / ((dt**2) @ wn)
        resid = dphi[None, :] - slope[:, None] * dt
        return np.asarray(w.sum() * ((resid**2) @ wn), dtype=np.float64)

    def residual(p: float) -> float:
        return float(profile(np.array([p]))[0])

    scan = _P_SCAN[np.abs(_P_SCAN) >= _P_MIN_ABS]
    values = profile(scan)
    k = int(np.argmin(values))
    lo, hi = float(scan[max(k - 1, 0)]), float(scan[min(k + 1, scan.size - 1)])
    p = float(scan[k])
    if lo < hi and not (lo < 0.0 < hi):
        res = minimize_scalar(residual, bounds=(lo, hi), method="bounded", options={"xatol": 1.0e-12})
        if res.success and float(res.fun) <= values[k]:
            p = float(res.x)
    coef, fitted = _linear_fit(np.column_stack([np.ones_like(x), x**p]), phi, w)
    return PowerSeriesFit("observed", weighted, float(coef[0]), (float(coef[1]) / h_scale**p,), p,
                          _sigma(phi, fitted, nw, 3))


def least_squares_uncertainty(phi: Sequence[float] | ArrayLike, h: Sequence[float] | ArrayLike
                              ) -> LeastSquaresUncertaintyResult:
    """Numerical uncertainty of a grid study with four or more grids (Eça & Hoekstra, 2014).

    Parameters
    ----------
    phi : array_like
        Solutions $\\phi_i$ of the quantity of interest.
    h : array_like
        Typical cell sizes $h_i$ of the same grids, in any order (e.g.
        $(N_1 / N_i)^{1/3}$ for 3-D cell counts). The grids must be geometrically
        similar.

    Returns
    -------
    LeastSquaresUncertaintyResult

    Raises
    ------
    PhysicalBoundsError
        Fewer than four grids, non-positive or repeated cell sizes, non-finite values,
        or identical solutions on all grids (no error can be estimated).
    """
    phi_arr = np.asarray(phi, dtype=np.float64).ravel()
    h_arr = np.asarray(h, dtype=np.float64).ravel()
    if phi_arr.size != h_arr.size:
        raise PhysicalBoundsError("phi and h must have the same length.")
    if phi_arr.size < MIN_GRIDS:
        raise PhysicalBoundsError(f"The least-squares procedure needs at least {MIN_GRIDS} grids.")
    if not (np.all(np.isfinite(phi_arr)) and np.all(np.isfinite(h_arr)) and np.all(h_arr > 0.0)):
        raise PhysicalBoundsError("phi must be finite and h finite and > 0.")
    order = np.argsort(h_arr)
    h_arr, phi_arr = h_arr[order], phi_arr[order]
    if np.any(np.diff(h_arr) <= 0.0):
        raise PhysicalBoundsError("Cell sizes must be distinct.")
    n_g = phi_arr.size
    data_range = float(phi_arr.max() - phi_arr.min()) / (n_g - 1)
    if data_range == 0.0:
        raise PhysicalBoundsError("The solution is identical on all grids; no discretization error can be estimated.")

    h_scale = float(h_arr[0])
    x = h_arr / h_scale
    weightings = ((False, np.ones(n_g), np.ones(n_g)), (True, grid_weights(h_arr), n_g * grid_weights(h_arr)))

    observed = tuple(_fit_observed(x, h_scale, phi_arr, w, nw, weighted) for weighted, w, nw in weightings)
    positive = [f for f in observed if f.order > 0.0]
    in_range = [f for f in positive if ORDER_RANGE[0] <= f.order <= ORDER_RANGE[1]]
    p_obs = min(in_range or positive, key=lambda f: f.sigma).order if positive else math.nan

    if in_range:
        candidates: tuple[PowerSeriesFit, ...] = tuple(in_range)
    else:
        estimators: tuple[Estimator, ...] = (("first", "second") if positive and p_obs > ORDER_RANGE[1]
                                             else ("first", "second", "first_second"))
        candidates = tuple(_fit_fixed(e, x, h_scale, phi_arr, w, nw, weighted)
                           for e in estimators for weighted, w, nw in weightings)
    selected = min(candidates, key=lambda f: f.sigma)
    sigma = selected.sigma

    reliable = bool(positive) and ORDER_RANGE[0] <= p_obs < RELIABLE_ORDER_LIMIT and sigma < data_range
    fs = SAFETY_FACTOR_RELIABLE if reliable else SAFETY_FACTOR_UNRELIABLE
    eps = np.abs(selected.error(h_arr))
    deviation = np.abs(phi_arr - selected.value(h_arr))
    if sigma < data_range:
        uncertainty = fs * eps + sigma + deviation
    else:
        uncertainty = 3.0 * sigma / data_range * (eps + sigma + deviation)

    return LeastSquaresUncertaintyResult(
        h=h_arr, phi=phi_arr, observed_fits=observed, candidate_fits=candidates, selected=selected,
        observed_order=p_obs, behaviour="monotonic" if positive else "anomalous", data_range=data_range,
        safety_factor=fs, uncertainty=np.asarray(uncertainty, dtype=np.float64),
    )
