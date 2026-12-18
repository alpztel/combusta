"""Iterative error from runs with different convergence criteria (Eça et al., 2019).

In implicit transient computations a nonlinear problem is solved at every time step,
and the iterative error of one step propagates to the next. Eça, Vaz, Toxopeus &
Hoekstra (2019, Sec. 2.2) estimate it without a solution converged to machine accuracy,
using the convergence criterion $\\varepsilon_\\mathrm{it}$ applied at each time step
as the independent variable (Eq. 3):

$$e(\\phi_\\mathrm{it}) = \\phi_\\mathrm{it} - \\phi_{o,\\mathrm{it}}
  = \\alpha_\\mathrm{it} \\exp\\left(H(\\varepsilon_\\mathrm{it})\\,\\beta_\\mathrm{it}\\right),
  \\qquad \\beta_\\mathrm{it} > 0,$$

with $H = \\ln \\varepsilon_\\mathrm{it}$ (a single-term power series,
$\\alpha \\varepsilon^\\beta$) or $H = -1/\\varepsilon_\\mathrm{it}^{p_\\mathrm{it}}$ with
$p_\\mathrm{it} = 0.1, 0.2, \\ldots, 3$. Both are fitted in the least-squares sense to at
least four levels of $\\varepsilon_\\mathrm{it}$ (with three levels $p_\\mathrm{it}$ cannot
be chosen), and the option with the smaller standard deviation is selected. The
criterion must be a residual or change between nonlinear iterations, not a number of
iterations, which may stagnate (their footnote 3).

The result is an error estimate. Its magnitude at the criterion actually used is the
iterative contribution $U_I$ for :func:`combusta.combine_numerical_uncertainties`,
where it is added to the discretization contributions: Eça et al. (2019, Sec. 4.4) show
that iterative and discretization errors are not independent.

Numerical choices not specified in the paper: $\\beta$ is found by scanning a
logarithmic range and refining the best point; $\\varepsilon$ is scaled by its largest
value internally; the standard deviation uses $n - 3$ degrees of freedom as in Eça &
Hoekstra (2014), whose fitting procedure the paper refers to.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Final, Literal, TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import minimize_scalar

from combusta.exceptions import PhysicalBoundsError

FloatArray: TypeAlias = NDArray[np.float64]
IterativeModel: TypeAlias = Literal["power", "exponential"]

MIN_LEVELS: Final[int] = 4
"""Minimum number of convergence-criterion levels (Eça et al., 2019, Sec. 2.2)."""

P_IT_VALUES: Final[FloatArray] = np.round(np.arange(0.1, 3.0001, 0.1), 10)
"""Exponents $p_\\mathrm{it}$ tested for $H = -1/\\varepsilon^{p_\\mathrm{it}}$ (0.1 to 3, step 0.1)."""

_GAMMA_SCAN: Final[FloatArray] = np.logspace(-4.0, 2.0, 241)


@dataclass(frozen=True, slots=True)
class IterativeErrorFit:
    """Fit of $\\phi_\\mathrm{it} = \\phi_o + \\alpha \\exp(H(\\varepsilon)\\beta)$.

    Attributes
    ----------
    model : {"power", "exponential"}
        $H = \\ln\\varepsilon$ or $H = -1/\\varepsilon^{p_\\mathrm{it}}$.
    phi0 : float
        Estimate of the iteratively converged solution $\\phi_{o,\\mathrm{it}}$.
    alpha, beta : float
        $\\alpha_\\mathrm{it}$ and $\\beta_\\mathrm{it} > 0$.
    p_it : float
        Exponent of the exponential model (``nan`` for the power model).
    sigma : float
        Standard deviation of the fit.
    tolerances, phi : FloatArray
        Data, ordered from the strictest criterion.
    """

    model: IterativeModel
    phi0: float
    alpha: float
    beta: float
    p_it: float
    sigma: float
    tolerances: FloatArray
    phi: FloatArray

    def error(self, tolerance: ArrayLike) -> FloatArray:
        """Iterative error estimate $\\alpha \\exp(H(\\varepsilon)\\beta)$ at criterion ``tolerance``."""
        eps = np.asarray(tolerance, dtype=np.float64)
        if self.model == "power":
            return np.asarray(self.alpha * eps**self.beta, dtype=np.float64)
        return np.asarray(self.alpha * np.exp(-self.beta / eps**self.p_it), dtype=np.float64)

    @property
    def errors(self) -> FloatArray:
        """Error estimates at the tolerances of the data."""
        return self.error(self.tolerances)


def _linear(phi: FloatArray, column: FloatArray) -> tuple[float, float, float]:
    cols = np.column_stack([np.ones_like(column), column])
    coef, *_ = np.linalg.lstsq(cols, phi, rcond=None)
    res = phi - cols @ coef
    return float(coef[0]), float(coef[1]), float(res @ res)


def _fit_family(phi: FloatArray, s: FloatArray) -> tuple[float, float, float, float]:
    """Best gamma > 0 for phi = a + b exp(gamma s) (s = ln x gives the power law b x**gamma)."""
    def column(gamma: float) -> FloatArray:
        return np.exp(gamma * s)

    def sse(gamma: float) -> float:
        return _linear(phi, column(gamma))[2]

    values = np.array([sse(float(g)) for g in _GAMMA_SCAN])
    k = int(np.argmin(values))
    lo, hi = _GAMMA_SCAN[max(k - 1, 0)], _GAMMA_SCAN[min(k + 1, _GAMMA_SCAN.size - 1)]
    gamma = float(_GAMMA_SCAN[k])
    res = minimize_scalar(lambda lg: sse(float(np.exp(lg))), bounds=(math.log(lo), math.log(hi)),
                          method="bounded", options={"xatol": 1e-12})
    if res.success and float(res.fun) <= values[k]:
        gamma = float(np.exp(res.x))
    a, b, e = _linear(phi, column(gamma))
    return gamma, a, b, e


def iterative_error_estimate(phi: ArrayLike, tolerances: ArrayLike) -> IterativeErrorFit:
    """Estimate the iterative error from runs with four or more convergence criteria.

    Parameters
    ----------
    phi : array_like
        Quantity of interest from runs that differ only in the convergence criterion.
    tolerances : array_like
        Convergence criterion $\\varepsilon_\\mathrm{it}$ of each run (a residual or a
        change between iterations), distinct and > 0.
    """
    phi_arr = np.asarray(phi, dtype=np.float64).ravel()
    eps = np.asarray(tolerances, dtype=np.float64).ravel()
    if phi_arr.size != eps.size:
        raise PhysicalBoundsError("phi and tolerances must have the same length.")
    if phi_arr.size < MIN_LEVELS:
        raise PhysicalBoundsError(f"At least {MIN_LEVELS} convergence criteria are required (Eça et al., 2019).")
    if not (np.all(np.isfinite(phi_arr)) and np.all(np.isfinite(eps)) and np.all(eps > 0.0)):
        raise PhysicalBoundsError("phi must be finite and tolerances finite and > 0.")
    order = np.argsort(eps)
    eps, phi_arr = eps[order], phi_arr[order]
    if np.any(np.diff(eps) <= 0.0):
        raise PhysicalBoundsError("Tolerances must be distinct.")
    if float(phi_arr.max() - phi_arr.min()) == 0.0:
        raise PhysicalBoundsError("The solution does not change with the criterion; no iterative error can be estimated.")
    dof = phi_arr.size - 3
    eps_ref = float(eps[-1])

    # Power model: alpha eps^beta = alpha' (eps/eps_ref)^beta = alpha' exp(beta ln(eps/eps_ref)).
    beta_p, a_p, b_p, e_p = _fit_family(phi_arr, np.log(eps / eps_ref))
    best = IterativeErrorFit("power", a_p, b_p / eps_ref**beta_p, beta_p, math.nan, math.sqrt(e_p / dof),
                             eps, phi_arr)
    # Exponential model: exp(-beta / eps^p) = exp(gamma s), s = -(eps_ref/eps)^p, gamma = beta / eps_ref^p.
    for p in P_IT_VALUES:
        s = -((eps_ref / eps) ** p)
        gamma, a, b, e = _fit_family(phi_arr, s)
        sigma = math.sqrt(e / dof)
        if sigma < best.sigma:
            beta = gamma * eps_ref ** float(p)
            best = IterativeErrorFit("exponential", a, b, beta, float(p), sigma, eps, phi_arr)
    return best
