r"""Compression ratio, pressure level, and TDC position from the compression stroke.

A wrong clearance volume does not change the IMEP, but it changes the heat release and the
burn angles. The pressure of the compression stroke contains information about it. Between
intake valve closing and combustion the charge is taken as polytropic,

$$(p_j + \Delta p)\,\big[V_c + V_s(\theta_j + \Delta\theta)\big]^{\,n} = C ,$$

with the measured pressure $p_j$, the clearance volume $V_c$, and the volume $V_s$ displaced
by the piston, which follows from bore, stroke, and connecting rod. Klein, Eriksson & Åslund
(2006) compare estimators of the compression ratio based on this equation, and one with a heat
transfer and crevice model. :func:`estimate_compression` minimizes the logarithmic residuals

$$r_j = \ln(p_j + \Delta p) + n \ln V(\theta_j) - \ln C$$

over $V_c$, $n$, and $C$, as their variable-projection method does, and optionally over
$\Delta\theta$. With an unknown $\Delta p$ it minimizes the pressure residuals
$p_j + \Delta p - C\,V(\theta_j)^{-n}$, as their Levenberg-Marquardt method does. Logarithmic
residuals would then be biased: a larger $\Delta p$ makes the same noise smaller, so the fit would
prefer it. The compression ratio is $r_c = 1 + V_d / V_c$.

**Uncertainty.** With the Jacobian $J$ of the residuals and their variance $s^2$, the
covariance of the parameters is $s^2 (J^T J)^{-1}$. This covers noise that is independent
between the samples. Three errors are not in it:

* *Errors of quantities that were held fixed.* An error $\delta$ of the pressure level or the
  TDC position shifts the solution by $-(J^T J)^{-1} J^T g\,\delta$, where $g$ is the derivative
  of the residuals with respect to it. :meth:`CompressionEstimate.ratio_uncertainty` combines
  these shifts with the fit (JCGM 100:2008, Eq. 10).
* *Correlated residuals.* The deviation of a real compression from a polytropic process is
  smooth. The lag-1 autocorrelation of the residuals is reported; if it is clearly positive, the
  uncertainty of the fit is too small, often by a large factor.
* *The model itself.* The heat capacity rises with temperature and the wall takes up heat, so
  the exponent falls during compression. The constant exponent makes the estimate **too low**,
  and more so at a high compression ratio (Klein et al., 2006, also find a bias that grows with it).
  ``docs/theory.md`` gives the size for manufactured motored cycles.

**What cannot be determined together.** Clearance volume and exponent both change the slope of
the compression line; only its curvature separates them, and their correlation is between -0.93 and
-0.99 for compression ratios from 6 to 22 and the usual windows. A pressure level or a TDC offset changes nearly the same curvature. Each can be estimated
only when the others are known well, and the four together are practically undetermined. Fix what
is known from an independent measurement and state its uncertainty.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
import math
from typing import Final, Literal, TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import least_squares

from combusta.case import EngineCase
from combusta.exceptions import PhysicalBoundsError
from combusta.thermo.kinematics import SliderCrankGeometry

FloatArray: TypeAlias = NDArray[np.float64]
ExtraParameter: TypeAlias = Literal["pressure_offset_pa", "tdc_offset_deg"]

_EXTRA: Final[tuple[ExtraParameter, ...]] = ("pressure_offset_pa", "tdc_offset_deg")
_PRESSURE_SCALE_PA: Final[float] = 1.0e5
_MAX_TDC_OFFSET_DEG: Final[float] = 10.0

CHECK_START_DEG: Final[float] = -100.0
"""Earliest start of the window of :func:`check_compression_line` [deg ATDC] (heuristic)."""

CHECK_END_DEG: Final[float] = -10.0
"""Latest end of the window of :func:`check_compression_line` [deg ATDC] (heuristic)."""

CHECK_LEVEL_UNCERTAINTY_PA: Final[float] = 5.0e3
"""Standard uncertainty of the pressure level assumed by :func:`check_compression_line` [Pa] (heuristic)."""

CHECK_TDC_UNCERTAINTY_DEG: Final[float] = 0.5
"""Standard uncertainty of the TDC position assumed by :func:`check_compression_line` [deg] (heuristic)."""

CHECK_MODEL_BIAS: Final[float] = 0.15
"""Relative amount by which the polytropic model may underestimate the ratio (heuristic, from manufactured cycles)."""

USUAL_EXPONENTS: Final[tuple[float, float]] = (1.25, 1.35)
"""Usual range of the polytropic exponent of the compression (Randolph, 1990)."""


@dataclass(frozen=True, slots=True)
class CompressionEstimate:
    """Result of :func:`estimate_compression`.

    Attributes
    ----------
    compression_ratio : float
        $r_c = 1 + V_d / V_c$ [-].
    clearance_volume_m3 : float
        $V_c$ [m^3].
    polytropic_exponent : float
        $n$ [-].
    pressure_offset_pa, tdc_offset_deg : float
        Estimated offsets; 0 when they were not estimated. Add the pressure offset to the
        measured pressure [Pa] and the TDC offset to the measured crank angle [deg].
    parameters : tuple[str, ...]
        Names of the estimated parameters, in the order of ``correlation``.
    standard_uncertainties : dict[str, float]
        Standard uncertainty of every estimated parameter and of ``clearance_volume_m3`` from the
        scatter of the fit. See the module docstring for what it does not contain.
    correlation : NDArray[np.float64]
        Correlation matrix of ``parameters``. The clearance volume has the correlations of the
        compression ratio with the opposite sign.
    ratio_per_pa, ratio_per_deg : float
        Change of the compression ratio when the measured pressure is raised [1/Pa], or when the
        crank angle is increased [1/deg]; 0 for an estimated offset.
    residual_rms_pa : float
        Root-mean-square difference between the shifted pressure and $C\\,V^{-n}$ (divisor:
        degrees of freedom) [Pa].
    lag1_autocorrelation : float
        Lag-1 autocorrelation of the residuals [-].
    n_samples : int
        Samples in the window.
    window_deg : tuple[float, float]
        Window of the fit [deg ATDC].
    """

    compression_ratio: float
    clearance_volume_m3: float
    polytropic_exponent: float
    pressure_offset_pa: float
    tdc_offset_deg: float
    parameters: tuple[str, ...]
    standard_uncertainties: dict[str, float]
    correlation: FloatArray
    ratio_per_pa: float
    ratio_per_deg: float
    residual_rms_pa: float
    lag1_autocorrelation: float
    n_samples: int
    window_deg: tuple[float, float]

    @property
    def correlated_residuals(self) -> bool:
        """Whether $r_1 > 2/\\sqrt N$: the uncertainties of the fit are then too small."""
        return self.lag1_autocorrelation > 2.0 / math.sqrt(self.n_samples)

    def ratio_uncertainty(self, *, level_pa: float, tdc_deg: float) -> float:
        """Standard uncertainty of the compression ratio with those of the pressure level and the TDC position.

        Parameters
        ----------
        level_pa, tdc_deg : float
            Standard uncertainties of the pressure level [Pa] and the TDC position [deg]. They
            must be stated, 0 if they are negligible, and have no effect for an estimated offset.
        """
        if not (math.isfinite(level_pa) and math.isfinite(tdc_deg) and level_pa >= 0.0 and tdc_deg >= 0.0):
            raise PhysicalBoundsError("level_pa and tdc_deg must be finite and >= 0.")
        return math.hypot(self.standard_uncertainties["compression_ratio"], self.ratio_per_pa * level_pa,
                          self.ratio_per_deg * tdc_deg)

    def correlation_of(self, first: str, second: str) -> float:
        """Correlation coefficient of two of :attr:`parameters`."""
        return float(self.correlation[self.parameters.index(first), self.parameters.index(second)])


def estimate_compression(
    crank_angle_deg: ArrayLike,
    pressure_pa: ArrayLike,
    geometry: SliderCrankGeometry,
    *,
    window_deg: tuple[float, float],
    estimate: Collection[ExtraParameter] = (),
) -> CompressionEstimate:
    """Clearance volume from the pressure of the compression stroke (module docstring).

    Use the mean of many motored cycles where possible.

    Parameters
    ----------
    crank_angle_deg, pressure_pa : ArrayLike
        Crank angle [deg ATDC] and absolute pressure [Pa] of one trace.
    geometry : SliderCrankGeometry
        Bore, stroke, connecting rod, and pin offset are used; ``compression_ratio`` is only the
        starting value of the search.
    window_deg : tuple[float, float]
        Window [deg ATDC] after intake valve closing and before fuel injection or combustion,
        ending at or before TDC. There is no default. A window that ends early leaves the ratio
        poorly determined.
    estimate : Collection[{"pressure_offset_pa", "tdc_offset_deg"}], default=()
        Parameters to estimate in addition to clearance volume and exponent. The others are
        taken as exact; state their uncertainty in :meth:`CompressionEstimate.ratio_uncertainty`.

    Raises
    ------
    PhysicalBoundsError
        A pressure of 0 Pa or less in the window.
    ValueError
        An unsuitable window, or a pressure that contains no solution with a finite, positive
        clearance volume.
    """
    theta = np.asarray(crank_angle_deg, dtype=np.float64)
    p = np.asarray(pressure_pa, dtype=np.float64)
    if theta.ndim != 1 or p.shape != theta.shape or np.any(~(np.diff(theta) > 0.0)):
        raise ValueError("crank_angle_deg and pressure_pa must be matching 1D arrays with increasing crank angle.")
    unknown = set(estimate) - set(_EXTRA)
    if unknown:
        raise ValueError(f"estimate must be a selection of {_EXTRA}, got {sorted(unknown)}.")
    extra = tuple(name for name in _EXTRA if name in estimate)
    lo, hi = window_deg
    if not -180.0 <= lo < hi <= 0.0:
        raise ValueError("window_deg must lie on the compression stroke, between -180 and 0 deg ATDC.")
    inside = (theta >= lo - 1e-9) & (theta <= hi + 1e-9)
    t, p = theta[inside], p[inside]
    if t.size < 10 * (3 + len(extra)):
        raise ValueError(f"The window [{lo:g}, {hi:g}] deg contains {t.size} samples; at least {10 * (3 + len(extra))} are needed.")
    if not np.all(np.isfinite(p)) or np.any(p <= 0.0):
        raise PhysicalBoundsError("The pressure in the window must be finite and > 0 Pa (absolute pressure).")

    swept, start = geometry.displaced_volume_m3, geometry.clearance_volume_m3
    bar = p / _PRESSURE_SCALE_PA

    # Unknowns: ln(V_c / V_d), n, ln C, and the extra offsets [bar, deg].
    in_pressure = "pressure_offset_pa" in extra

    def state(x: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        """Volume over V_d, its derivative, shifted pressure, and fitted pressure C V^-n."""
        offsets = dict(zip(extra, x[3:]))
        kin = geometry.evaluate(t + float(offsets.get("tdc_offset_deg", 0.0)))
        volume = math.exp(float(x[0])) + (kin.volume_m3 - start) / swept
        level = bar + float(offsets.get("pressure_offset_pa", 0.0))
        return volume, kin.dv_dtheta_m3_per_deg / swept, level, np.exp(x[2] - x[1] * np.log(volume))

    def residuals(x: FloatArray) -> FloatArray:
        _, _, level, model = state(x)
        return np.asarray(level - model if in_pressure else np.log(level / model), dtype=np.float64)

    def offset_derivatives(x: FloatArray) -> dict[ExtraParameter, FloatArray]:
        volume, slope, level, model = state(x)
        weight = model if in_pressure else np.ones_like(t)
        return {"pressure_offset_pa": np.ones_like(t) if in_pressure else 1.0 / level,
                "tdc_offset_deg": weight * x[1] * slope / volume}

    def jacobian(x: FloatArray) -> FloatArray:
        volume, _, _, model = state(x)
        weight = model if in_pressure else np.ones_like(t)
        derivatives = offset_derivatives(x)
        return np.column_stack([weight * x[1] * math.exp(float(x[0])) / volume, weight * np.log(volume), -weight,
                                *(derivatives[name] for name in extra)])

    ln_ratio, ln_p = np.log(start / swept), np.log(bar)
    slope0, c0 = np.polyfit(np.log(state(np.array([ln_ratio, 1.3, 0.0] + [0.0] * len(extra)))[0]), ln_p, 1)
    limits = {"pressure_offset_pa": (-0.999 * float(bar.min()), np.inf), "tdc_offset_deg": (-_MAX_TDC_OFFSET_DEG, _MAX_TDC_OFFSET_DEG)}
    # Compression ratios between 1.05 and 200; a solution at a limit is rejected below.
    lower = [math.log(1.0 / 199.0), 0.5, -np.inf, *(limits[name][0] for name in extra)]
    upper = [math.log(1.0 / 0.05), 3.0, np.inf, *(limits[name][1] for name in extra)]
    first = np.clip([ln_ratio, -slope0, c0] + [0.0] * len(extra), np.array(lower) + 1e-6, np.array(upper) - 1e-6)
    fit = least_squares(residuals, first, jacobian, bounds=(lower, upper), x_scale="jac",
                        xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=1000)
    x = np.asarray(fit.x, dtype=np.float64)
    if not fit.success or np.any(fit.active_mask != 0):
        raise ValueError(f"No compression ratio fits the pressure between {lo:g} and {hi:g} deg ATDC: the window is not "
                         "polytropic, too short, or too noisy.")

    j, r = jacobian(x), residuals(x)
    # Scaled to unit columns, because the normal matrix is badly conditioned.
    scale = np.linalg.norm(j, axis=0)
    inverse = np.linalg.pinv(j / scale, rcond=1e-14) / scale[:, None]
    dof = t.size - x.size
    _, _, level, model = state(x)
    variance = float(r @ r) / dof
    covariance = variance * (inverse @ inverse.T)
    ratio = 1.0 + math.exp(-float(x[0]))
    # d(r_c) = -(r_c - 1) d(ln V_c); offsets from bar to Pa.
    keep = [0, 1, *range(3, x.size)]
    to_output = np.array([-(ratio - 1.0), 1.0, *(_PRESSURE_SCALE_PA if name == "pressure_offset_pa" else 1.0 for name in extra)])
    cov = covariance[np.ix_(keep, keep)] * np.outer(to_output, to_output)
    u = np.sqrt(np.diag(cov))
    # A compression line without any scatter has no covariance; the correlation does not depend on the variance.
    shape = (inverse @ inverse.T)[np.ix_(keep, keep)] * np.outer(np.sign(to_output), np.sign(to_output))
    norm = np.sqrt(np.diag(shape))
    names = ("compression_ratio", "polytropic_exponent", *extra)
    sensitivity = {name: 0.0 if name in extra else (ratio - 1.0) * float(inverse[0] @ g)
                   for name, g in offset_derivatives(x).items()}
    offsets = dict(zip(extra, x[3:]))
    clearance = swept / (ratio - 1.0)
    uncertainties = {name: float(value) for name, value in zip(names, u)}
    uncertainties["clearance_volume_m3"] = clearance * math.sqrt(float(covariance[0, 0]))
    total = float(r @ r)
    return CompressionEstimate(
        compression_ratio=ratio, clearance_volume_m3=clearance, polytropic_exponent=float(x[1]),
        pressure_offset_pa=float(offsets.get("pressure_offset_pa", 0.0)) * _PRESSURE_SCALE_PA,
        tdc_offset_deg=float(offsets.get("tdc_offset_deg", 0.0)),
        parameters=names, standard_uncertainties=uncertainties,
        correlation=np.asarray(shape / np.outer(norm, norm), dtype=np.float64),
        ratio_per_pa=sensitivity["pressure_offset_pa"] / _PRESSURE_SCALE_PA, ratio_per_deg=sensitivity["tdc_offset_deg"],
        residual_rms_pa=_PRESSURE_SCALE_PA * float(np.linalg.norm(level - model)) / math.sqrt(dof),
        lag1_autocorrelation=float(r[1:] @ r[:-1]) / total if total > 0.0 else 0.0,
        n_samples=t.size, window_deg=(float(lo), float(hi)),
    )


def check_compression_line(case: EngineCase, *, combustion_start_deg: float) -> str | None:
    """A note if the compression line of ``case`` does not fit its compression ratio, otherwise ``None``.

    The check informs; the geometry of the case is not changed. It fits the window from
    :data:`CHECK_START_DEG`, or intake valve closing if that is later, to the ignition timing, or
    ``combustion_start_deg`` if the case has none, but not beyond :data:`CHECK_END_DEG` and the start
    of a direct injection. It reports a
    mismatch only if both of these hold (a Combusta heuristic, not a literature criterion):

    1. The stated ratio lies outside the estimate by more than twice its uncertainty, with
       :data:`CHECK_LEVEL_UNCERTAINTY_PA` and :data:`CHECK_TDC_UNCERTAINTY_DEG`. A stated ratio above the
       estimate is given another :data:`CHECK_MODEL_BIAS`, because the polytropic model
       underestimates the ratio.
    2. With the stated ratio, the exponent of the compression line lies outside
       :data:`USUAL_EXPONENTS`.

    ``None`` does not confirm the ratio: smaller errors stay unnoticed, and so does a trace
    without a usable compression stroke. The earlier the window ends, the larger are the errors that
    stay unnoticed, so give the ignition timing. A note does not prove an error either: with twice the
    wall heat loss of the Hohenberg correlation at 600 rev/min and a window that ends at -40 deg, it
    appeared for the true ratio (``docs/theory.md``, Section 16). The slider-crank volume is used, not a traced one.
    """
    op, geometry = case.operating_point, case.geometry
    theta, p = case.trace.crank_angle_deg, case.trace.pressure_pa
    start = max(CHECK_START_DEG, float(theta[0]), CHECK_START_DEG if op.intake_valve_closing_deg is None else op.intake_valve_closing_deg)
    end = min(CHECK_END_DEG, combustion_start_deg if op.ignition_timing_deg is None else op.ignition_timing_deg)
    if op.direct_injection is not None:
        end = min(end, op.direct_injection.window_deg[0])
    if end <= start:
        return None
    try:
        found = estimate_compression(theta, p, geometry, window_deg=(start, end))
    except (PhysicalBoundsError, ValueError):
        return None
    stated = geometry.compression_ratio
    expanded = 2.0 * found.ratio_uncertainty(level_pa=CHECK_LEVEL_UNCERTAINTY_PA, tdc_deg=CHECK_TDC_UNCERTAINTY_DEG)
    if found.compression_ratio - expanded <= stated and stated * (1.0 - CHECK_MODEL_BIAS) <= found.compression_ratio + expanded:
        return None
    inside = (theta >= start - 1e-9) & (theta <= end + 1e-9)
    exponent = -float(np.polyfit(np.log(geometry.evaluate(theta[inside]).volume_m3), np.log(p[inside]), 1)[0])
    if USUAL_EXPONENTS[0] <= exponent <= USUAL_EXPONENTS[1]:
        return None
    return (f"The compression line does not fit the compression ratio of {stated:g}: between {start:g} and {end:g} deg ATDC a "
            f"polytropic fit gives {found.compression_ratio:.1f} ± {expanded:.1f} with an exponent of "
            f"{found.polytropic_exponent:.2f}, and the stated ratio needs an exponent of {exponent:.2f} (usual: "
            f"{USUAL_EXPONENTS[0]:g} to {USUAL_EXPONENTS[1]:g}). The interval assumes standard uncertainties of "
            f"{CHECK_LEVEL_UNCERTAINTY_PA / 1e3:g} kPa in the pressure level and {CHECK_TDC_UNCERTAINTY_DEG:g} deg in TDC. The "
            "pressure cannot tell which of ratio, level, and TDC is wrong, and a very high heat loss to the walls has the same effect "
            "as a stated ratio that is too high. The geometry was not changed. Heat release and burn angles depend on the ratio, "
            "the IMEP does not.")
