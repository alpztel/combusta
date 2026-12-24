"""Comparison of engine configurations at matched combustion phasing or at MBT timing.

Two combustion systems with different burn rates (for example an open chamber and a
pre-chamber) reach different combustion phasing at the same spark timing, so a
comparison at equal spark timing mixes the effect of the combustion system with the
effect of phasing. The usual practice is to run a spark-timing sweep per configuration
and compare either

- at **matched CA50**: every metric is interpolated to the same crank angle of 50 %
  mass fraction burned, or
- at **MBT timing**: each configuration at the spark timing that maximizes its torque
  (maximum brake torque, MBT; Heywood, 2018, Sec. 9.2).

A :class:`Sweep` holds the cycle metrics of one configuration at several spark
timings. :func:`metrics_at` interpolates all metrics of a sweep to a target CA50 or
spark timing with a monotone piecewise-cubic Hermite interpolant (PCHIP; Fritsch &
Carlson, 1980); targets outside the sweep are rejected rather than extrapolated.
:func:`find_mbt` fits a quadratic to gross IMEP against spark timing around the
sweep maximum and returns its vertex,

$$\\theta_\\mathrm{MBT} = -\\frac{b}{2c}, \\qquad
  u^2(\\theta_\\mathrm{MBT}) = \\mathbf{g}^\\mathsf{T}\\,\\boldsymbol{\\Sigma}\\,\\mathbf{g},
  \\qquad \\mathbf{g} = \\left(0,\\; -\\frac{1}{2c},\\; \\frac{b}{2c^2}\\right),$$

with $\\boldsymbol{\\Sigma} = s^2 (\\mathbf{X}^\\mathsf{T}\\mathbf{X})^{-1}$ the covariance of
the least-squares coefficients $(a, b, c)$ and $s^2$ the residual variance (first-order
propagation, JCGM 100:2008, Sec. 5.1). MBT is defined on gross IMEP, which assumes that
friction and pumping work do not change with spark timing.
:func:`compare_matched` tabulates several configurations at the matched condition with
the same significance test as :func:`combusta.compare.compare_cases`.

At MBT the metrics are interpolated to a fitted timing, so the timing uncertainty
carries over to every metric $y$ to first order (JCGM 100:2008, Sec. 5.1),

$$u_\\theta(y) = \\left|\\frac{\\mathrm{d}y}{\\mathrm{d}\\theta_s}\\right| u(\\theta_\\mathrm{MBT}),$$

with the slope from the PCHIP interpolant at $\\theta_\\mathrm{MBT}$. The residual
variance of the fit has $\\nu = n - 3$ degrees of freedom, so the 95 % expanded part is
$U_\\theta = t_{0.975}(\\nu)\\, u_\\theta$ (JCGM 100:2008, Annex G). It is combined
in quadrature with the numerical uncertainty $U$ of the cases, both being treated as
95 % intervals of independent errors, $U^2 = U_\\mathrm{num}^2 + U_\\theta^2$; the
fitted metric itself (gross IMEP) has nearly zero slope at its maximum and gains little.

Errors of the pressure measurement and of the other analysis inputs
(:mod:`combusta.measurement`) act twice: they change the metrics of every case, and they move
the matched point, because CA50 and the fitted MBT timing come from the same analysis. Let $x_j$ and $y_j$ be the control variable and a metric
of case $j$, and $s^x_{j,i}$, $s^y_{j,i}$ their signed standard uncertainties from source $i$.
With $P(x^*; \\mathbf{x}, \\mathbf{y})$ the interpolant at the target, the signed contribution
of a systematic source is the central difference

$$s_i = \\tfrac{1}{2}\\left[P(x^*_+; \\mathbf{x} + \\mathbf{s}^x_i, \\mathbf{y} + \\mathbf{s}^y_i)
  - P(x^*_-; \\mathbf{x} - \\mathbf{s}^x_i, \\mathbf{y} - \\mathbf{s}^y_i)\\right],$$

where $x^*_\\pm$ is the target CA50 or the MBT timing fitted again to the disturbed IMEP. A
systematic error is taken as one and the same error in all cases of a sweep (one
transducer, one TDC setting, one pegging procedure, one engine geometry). Noise is independent between the
cases; its variance is the sum over the cases of the variance of $P$ when only that case
is disturbed, with the joint samples of $x_j$ and $y_j$. At MBT the noise acts at a fixed
timing, because the scatter it causes in the fit is already part of
$u(\\theta_\\mathrm{MBT})$; without such an estimate (three-point fit) it moves the timing too.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
import math
from typing import Final, Literal, TypeAlias

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import PchipInterpolator
from scipy.stats import t as student_t

from combusta.case import EngineCase
from combusta.compare import (
    ComparisonRow,
    CycleMetrics,
    build_comparison_rows,
    check_shared_errors,
    compute_cycle_metrics,
    latex_escape,
    rows_to_dataframe,
    rows_to_latex,
    rows_to_markdown,
)
from combusta.exceptions import CombustaError
from combusta.measurement import MeasurementContributions

FloatArray: TypeAlias = NDArray[np.float64]
Control: TypeAlias = Literal["ca50", "ignition_timing"]

DEFAULT_MBT_FIT_POINTS: Final[int] = 5
"""Number of sweep points around the IMEP maximum used for the quadratic MBT fit."""

MBT_TIMING_COVERAGE: Final[float] = 0.95
"""Coverage probability of the expanded MBT-timing contribution."""


class SweepError(CombustaError, ValueError):
    """Raised when a sweep cannot support the requested matching or MBT search."""


@dataclass(frozen=True, slots=True)
class Sweep:
    """Cycle metrics of one engine configuration at several operating points.

    Attributes
    ----------
    name : str
        Configuration name (column label in comparisons).
    case_names : tuple[str, ...]
        Member case names.
    metrics : tuple[CycleMetrics, ...]
        Cycle metrics per member.
    uncertainties : tuple[Mapping[str, float], ...]
        Absolute numerical uncertainty $U$ [SI] per member and metric.
    contains_synthetic : bool
        ``True`` if any member is a synthetic verification case.
    measurement : tuple[MeasurementContributions, ...]
        Measurement errors per member; empty if they are not included.
    """

    name: str
    case_names: tuple[str, ...]
    metrics: tuple[CycleMetrics, ...]
    uncertainties: tuple[Mapping[str, float], ...]
    contains_synthetic: bool
    measurement: tuple[MeasurementContributions, ...] = ()

    def values(self, key: str) -> FloatArray:
        """Metric ``key`` [SI] of every member, in member order (``nan`` if missing)."""
        return np.array([float(m.values.get(key, math.nan)) for m in self.metrics])


def build_sweep(
    name: str,
    cases: Sequence[EngineCase],
    *,
    uncertainties: Mapping[str, Mapping[str, float]] | None = None,
    measurement: Mapping[str, MeasurementContributions] | None = None,
    **metric_kwargs: object,
) -> Sweep:
    """Compute the cycle metrics of every case of one configuration.

    Parameters
    ----------
    name : str
        Configuration name.
    cases : Sequence[EngineCase]
        Two or more cases of the same configuration (typically a spark-timing sweep).
    uncertainties : Mapping[str, Mapping[str, float]] | None
        Absolute numerical uncertainty $U$ [SI] per case name and metric key.
    measurement : Mapping[str, MeasurementContributions] | None
        Measurement errors per case name, from
        :func:`combusta.measurement.measurement_contributions` with the same analysis
        settings. They must cover every case of the sweep or none, and the standard
        uncertainty of every systematic source must be the same in all cases, because it is
        one error of the whole sweep.
    **metric_kwargs
        Forwarded to :func:`combusta.compare.compute_cycle_metrics`.
    """
    if len(cases) < 2:
        raise SweepError(f"Sweep '{name}' needs at least two cases.")
    names = tuple(c.name for c in cases)
    if len(set(names)) != len(names):
        raise SweepError(f"Case names in sweep '{name}' must be unique, got {names}.")
    unc = uncertainties or {}
    unknown = set(unc) - set(names)
    if unknown:
        raise SweepError(f"Uncertainties given for cases not in sweep '{name}': {sorted(unknown)}.")
    contributions = measurement or {}
    unknown = set(contributions) - set(names)
    if unknown:
        raise SweepError(f"Measurement uncertainties given for cases not in sweep '{name}': {sorted(unknown)}.")
    if contributions:
        missing = [n for n in names if n not in contributions]
        if missing:
            raise SweepError(f"Sweep '{name}': no measurement uncertainty for {missing}; give it for every case of "
                             "the sweep or for none.")
        _check_one_measurement_chain(name, contributions)
    metrics = tuple(compute_cycle_metrics(c, **metric_kwargs) for c in cases)  # type: ignore[arg-type]
    return Sweep(
        name=name,
        case_names=names,
        metrics=metrics,
        uncertainties=tuple(dict(unc.get(n, {})) for n in names),
        contains_synthetic=any(c.is_synthetic for c in cases),
        measurement=tuple(contributions[n] for n in names) if contributions else (),
    )


def _check_one_measurement_chain(name: str, contributions: Mapping[str, MeasurementContributions]) -> None:
    """The systematic errors of a sweep are common to its cases, so their inputs must agree."""
    def systematic(c: MeasurementContributions) -> tuple[object, object]:
        return replace(c.inputs, noise_pa=0.0), c.analysis_inputs

    first, *others = contributions.values()
    differing = [c.case_name for c in others if systematic(c) != systematic(first)]
    if differing:
        raise SweepError(
            f"Sweep '{name}': the uncertainties of {differing}, except the noise, differ from those "
            f"of '{first.case_name}'. A systematic error is one error of the whole sweep; give equal values."
        )


@dataclass(frozen=True, slots=True)
class MBTResult:
    """Spark timing of maximum gross IMEP from a quadratic least-squares fit.

    Attributes
    ----------
    theta_mbt_deg : float
        Vertex of the fitted parabola [deg ATDC].
    u_theta_mbt_deg : float | None
        Standard uncertainty of the vertex from the fit residuals [deg]; ``None`` when
        the fit has no residual degrees of freedom (three points).
    metric_at_mbt : float
        Fitted metric value at the vertex [SI].
    coefficients : tuple[float, float, float]
        $(a, b, c)$ of $y = a + b\\,\\theta + c\\,\\theta^2$ [SI, deg].
    fit_case_names : tuple[str, ...]
        Cases used in the fit.
    residual_rms : float
        Root-mean-square fit residual [SI].
    metric : str
        Fitted metric key (``"imep_gross"`` by default).
    residual_dof : int
        Degrees of freedom of the residual variance, $n - 3$.
    """

    theta_mbt_deg: float
    u_theta_mbt_deg: float | None
    metric_at_mbt: float
    coefficients: tuple[float, float, float]
    fit_case_names: tuple[str, ...]
    residual_rms: float
    metric: str
    residual_dof: int = 0

    @property
    def coverage_factor(self) -> float | None:
        """$t_{0.975}(\\nu)$ for the 95 % expanded timing uncertainty (``None`` without residual dof)."""
        if self.u_theta_mbt_deg is None or self.residual_dof < 1:
            return None
        return float(student_t.ppf(0.5 + MBT_TIMING_COVERAGE / 2.0, self.residual_dof))


def fit_quadratic_vertex(
    x: FloatArray, y: FloatArray
) -> tuple[float, float | None, float, tuple[float, float, float], float]:
    """Least-squares parabola through ``(x, y)``; return vertex, its uncertainty, and fit data.

    Returns
    -------
    tuple
        ``(x_vertex, u_x_vertex or None, y_vertex, (a, b, c), residual_rms)``.

    Raises
    ------
    SweepError
        Fewer than three points, or a parabola that is not concave.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = x.size
    if n < 3:
        raise SweepError("A quadratic fit needs at least three points.")
    x0 = float(np.mean(x))
    xc = x - x0
    design = np.column_stack([np.ones(n), xc, xc**2])
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    a_c, b_c, c_c = (float(v) for v in coef)
    if not c_c < 0.0:
        raise SweepError("The fitted parabola is not concave; the sweep shows no maximum.")
    vertex_c = -b_c / (2.0 * c_c)
    residual = y - design @ coef
    rms = float(math.sqrt(float(np.mean(residual**2))))
    u_vertex: float | None = None
    if n > 3:
        s2 = float(residual @ residual) / (n - 3)
        cov = s2 * np.linalg.inv(design.T @ design)
        grad = np.array([0.0, -1.0 / (2.0 * c_c), b_c / (2.0 * c_c**2)])
        u_vertex = float(math.sqrt(max(float(grad @ cov @ grad), 0.0)))
    y_vertex = a_c + b_c * vertex_c + c_c * vertex_c**2
    # Coefficients in the original (uncentred) variable.
    a = a_c - b_c * x0 + c_c * x0**2
    b = b_c - 2.0 * c_c * x0
    return vertex_c + x0, u_vertex, y_vertex, (a, b, c_c), rms


def find_mbt(
    sweep: Sweep,
    *,
    metric: str = "imep_gross",
    fit_points: int = DEFAULT_MBT_FIT_POINTS,
) -> MBTResult:
    """Spark timing of maximum ``metric`` (gross IMEP) from a quadratic fit around the maximum.

    The ``fit_points`` sweep points nearest to the sampled maximum (in spark-timing
    order) are fitted. The maximum must be bracketed: if the largest value lies at the
    earliest or latest spark timing, the MBT timing is outside the sweep and no value is
    returned. Knock- or pre-ignition-limited configurations often cannot reach MBT; use
    a matched-CA50 comparison for them.

    Raises
    ------
    SweepError
        Missing spark timings or metric values, duplicate timings, an unbracketed
        maximum, a non-concave fit, or a vertex outside the fitted range.
    """
    if fit_points < 3:
        raise SweepError("fit_points must be at least 3.")
    timing = sweep.values("ignition_timing")
    y = sweep.values(metric)
    if not np.all(np.isfinite(timing)):
        raise SweepError(f"Sweep '{sweep.name}': every case needs ignition_timing_deg for an MBT search.")
    if not np.all(np.isfinite(y)):
        raise SweepError(f"Sweep '{sweep.name}': metric '{metric}' is missing for some cases.")
    order = np.argsort(timing)
    t_sorted, y_sorted = timing[order], y[order]
    if np.any(np.diff(t_sorted) <= 0.0):
        raise SweepError(f"Sweep '{sweep.name}': spark timings must be distinct.")
    i_max = int(np.argmax(y_sorted))
    if i_max in (0, t_sorted.size - 1):
        edge = "earliest" if i_max == 0 else "latest"
        raise SweepError(
            f"Sweep '{sweep.name}': the maximum of '{metric}' is at the {edge} spark timing "
            f"({t_sorted[i_max]:g} deg ATDC); MBT is not bracketed by the sweep."
        )
    k = min(fit_points, t_sorted.size)
    lo = min(max(i_max - k // 2, 0), t_sorted.size - k)
    sel = slice(lo, lo + k)
    vertex, u_vertex, y_vertex, coef, rms = fit_quadratic_vertex(t_sorted[sel], y_sorted[sel])
    if not t_sorted[sel][0] <= vertex <= t_sorted[sel][-1]:
        raise SweepError(
            f"Sweep '{sweep.name}': the fitted MBT timing {vertex:.2f} deg ATDC lies outside the "
            f"fitted range [{t_sorted[sel][0]:g}, {t_sorted[sel][-1]:g}]."
        )
    names = tuple(sweep.case_names[int(i)] for i in order[sel])
    return MBTResult(
        theta_mbt_deg=vertex,
        u_theta_mbt_deg=u_vertex,
        metric_at_mbt=y_vertex,
        coefficients=coef,
        fit_case_names=names,
        residual_rms=rms,
        metric=metric,
        residual_dof=len(names) - 3,
    )


@dataclass(frozen=True, slots=True)
class MatchedPoint:
    """All metrics of one sweep interpolated to a target value of a control variable.

    Attributes
    ----------
    sweep_name : str
        Configuration name.
    control : {"ca50", "ignition_timing"}
        Control variable.
    target : float
        Target value of the control variable [deg ATDC].
    values : Mapping[str, float]
        Interpolated metric values [SI] (PCHIP).
    uncertainties : Mapping[str, float]
        Numerical uncertainty [SI] linearly interpolated between the two bracketing
        cases, for metrics where both give one.
    interpolation_spread : Mapping[str, float]
        $|y_\\mathrm{PCHIP} - y_\\mathrm{linear}|$ per metric [SI]. A heuristic indicator
        of how strongly the result depends on the interpolant (large values mean the
        sweep is too coarse); it is not an uncertainty estimate.
    bracket : tuple[str, str]
        Names of the cases on either side of the target.
    notes : tuple[str, ...]
        Warnings, e.g. CA50 not monotonic in spark timing.
    sensitivities : Mapping[str, float]
        Slope $\\mathrm{d}y/\\mathrm{d}x$ of the PCHIP interpolant at the target per
        metric [SI per deg]; 1 for the control variable itself.
    """

    sweep_name: str
    control: Control
    target: float
    values: Mapping[str, float]
    uncertainties: Mapping[str, float]
    interpolation_spread: Mapping[str, float]
    bracket: tuple[str, str]
    notes: tuple[str, ...] = ()
    sensitivities: Mapping[str, float] = field(default_factory=dict)


def metrics_at(sweep: Sweep, *, control: Control, target: float) -> MatchedPoint:
    """Interpolate every metric of ``sweep`` to ``control = target``.

    Parameters
    ----------
    sweep : Sweep
        Configuration sweep.
    control : {"ca50", "ignition_timing"}
        Control variable; its values must be finite and distinct across the sweep.
    target : float
        Target [deg ATDC]; must lie within the sweep range (no extrapolation).

    Notes
    -----
    Only metrics that are finite for every member are interpolated. At a member's own
    control value the result equals that member's metrics.
    """
    if control not in ("ca50", "ignition_timing"):
        raise SweepError(f"Unknown control variable '{control}'.")
    x = sweep.values(control)
    if not np.all(np.isfinite(x)):
        raise SweepError(f"Sweep '{sweep.name}': '{control}' is undefined for some cases.")
    order = np.argsort(x)
    xs = x[order]
    if np.any(np.diff(xs) <= 0.0):
        raise SweepError(f"Sweep '{sweep.name}': '{control}' values must be distinct.")
    if not xs[0] <= target <= xs[-1]:
        raise SweepError(
            f"Sweep '{sweep.name}': target {control} = {target:g} lies outside the sweep range "
            f"[{xs[0]:g}, {xs[-1]:g}]; extend the sweep instead of extrapolating."
        )
    notes: list[str] = []
    if control == "ca50":
        timing = sweep.values("ignition_timing")
        if np.all(np.isfinite(timing)):
            t_by_ca50 = timing[order]
            d = np.diff(t_by_ca50)
            if not (np.all(d < 0.0) or np.all(d > 0.0)):
                notes.append("CA50 is not monotonic in spark timing across the sweep; check for "
                             "partial burns or misfires before trusting the interpolation.")

    keys = sorted({k for m in sweep.metrics for k in m.values})
    values: dict[str, float] = {}
    spread: dict[str, float] = {}
    slopes: dict[str, float] = {}
    for key in keys:
        y = sweep.values(key)[order]
        if not np.all(np.isfinite(y)):
            continue
        interpolant = PchipInterpolator(xs, y)
        pchip = float(interpolant(target))
        linear = float(np.interp(target, xs, y))
        values[key] = pchip
        spread[key] = abs(pchip - linear)
        slopes[key] = float(interpolant.derivative()(target))
    values[control] = float(target)
    spread[control] = 0.0
    slopes[control] = 1.0

    hi = int(np.searchsorted(xs, target, side="left"))
    hi = min(max(hi, 1), xs.size - 1)
    lo = hi - 1
    i_lo, i_hi = int(order[lo]), int(order[hi])
    w = (target - xs[lo]) / (xs[hi] - xs[lo])
    unc_lo, unc_hi = sweep.uncertainties[i_lo], sweep.uncertainties[i_hi]
    uncertainties = {
        key: (1.0 - w) * unc_lo[key] + w * unc_hi[key]
        for key in set(unc_lo) & set(unc_hi)
        if key in values
    }
    return MatchedPoint(
        sweep_name=sweep.name,
        control=control,
        target=float(target),
        values=values,
        uncertainties=uncertainties,
        interpolation_spread=spread,
        bracket=(sweep.case_names[i_lo], sweep.case_names[i_hi]),
        notes=tuple(notes),
        sensitivities=slopes,
    )


def _interpolate_all(xs: FloatArray, ys: FloatArray, target: float, sweep_name: str) -> FloatArray:
    """PCHIP through the rows of ``ys`` (cases by metrics) at ``target``, for disturbed cases.

    ``xs`` is in the order of the undisturbed sweep, which the errors must not change. The
    disturbed range may end a little before the target; the outer polynomial is continued.
    """
    if np.any(np.diff(xs) <= 0.0):
        raise SweepError(f"Sweep '{sweep_name}': the measurement errors change the order of the cases in CA50; the "
                         "sweep is too fine for errors of this size.")
    return np.asarray(PchipInterpolator(xs, ys, axis=0)(target), dtype=np.float64)


def matched_measurement(
    sweep: Sweep, point: MatchedPoint, mbt: MBTResult | None = None
) -> dict[str, dict[str, float]]:
    """Signed standard uncertainty [SI] of every metric at the matched point, per error source.

    Parameters
    ----------
    sweep : Sweep
        Sweep with measurement contributions for every case.
    point : MatchedPoint
        Matched point of the undisturbed sweep.
    mbt : MBTResult | None
        MBT fit behind ``point``; its cases are fitted again to the disturbed metric.
        ``None``: the target is held, as in a comparison at matched CA50.

    Returns
    -------
    dict[str, dict[str, float]]
        Per metric and source, as :attr:`combusta.measurement.MeasurementContributions.values`.
        A metric that does not depend on the pressure still changes with the matched point.
        Metrics that a disturbed trace leaves undefined are missing. The source ``"noise"``
        has no sign.
    """
    if not sweep.measurement:
        raise SweepError(f"Sweep '{sweep.name}' has no measurement uncertainties.")
    undefined = {k for c in sweep.measurement for k in c.undefined}
    matching = [point.control] if mbt is None else [point.control, mbt.metric]
    if undefined & set(matching):
        raise SweepError(f"Sweep '{sweep.name}': {sorted(undefined & set(matching))} is not defined for every trace "
                         "disturbed by the measurement errors, so the matched point has no uncertainty.")
    keys = [k for k in point.values if k not in undefined]
    x = sweep.values(point.control)
    y = np.column_stack([sweep.values(k) for k in keys])
    i_control = keys.index(point.control)
    order = np.argsort(x)
    fitted = None if mbt is None else [sweep.case_names.index(n) for n in mbt.fit_case_names]

    def at_match(dy: FloatArray, *, move_mbt: bool = True) -> FloatArray:
        disturbed = y + dy
        target = point.target
        if mbt is not None and fitted is not None and move_mbt:
            target = fit_quadratic_vertex(x[fitted], disturbed[fitted, keys.index(mbt.metric)])[0]
        return _interpolate_all((x + dy[:, i_control])[order], disturbed[order], target, sweep.name)

    result: dict[str, dict[str, float]] = {k: {} for k in keys}
    first = sweep.measurement[0]
    inputs = () if first.analysis_inputs is None else first.analysis_inputs.stated()
    for source in (*first.inputs.budget_sources(), *inputs):
        # The thermal-shock residual scales the gross work of all cases alike, which does not
        # move the maximum of the IMEP.
        moved = source != "thermal_shock" and any(source in c.values.get(matching[-1], {}) for c in sweep.measurement)
        s = np.array([[c.values.get(k, {}).get(source, 0.0) for k in keys] for c in sweep.measurement])
        change = (at_match(s) - at_match(-s)) / 2.0
        for i, k in enumerate(keys):
            # A source that neither acts on the metric nor moves the matched point says nothing about it.
            if moved or any(source in c.values.get(k, {}) for c in sweep.measurement):
                result[k][source] = float(change[i])

    noisy = [j for j, c in enumerate(sweep.measurement) if c.noise_deviations]
    if noisy:
        move = mbt is not None and mbt.u_theta_mbt_deg is None
        variance = np.zeros(len(keys))
        for j in noisy:
            deviations = sweep.measurement[j].noise_deviations
            trials = np.column_stack([deviations.get(k, np.zeros(next(iter(deviations.values())).size)) for k in keys])
            samples = []
            for trial in trials[np.all(np.isfinite(trials), axis=1)]:
                dy = np.zeros_like(y)
                dy[j] = trial
                samples.append(at_match(dy, move_mbt=move))
            if len(samples) < 2:
                raise SweepError(f"Sweep '{sweep.name}': fewer than two noise trials of '{sweep.case_names[j]}' define "
                                 "every metric.")
            variance += np.var(samples, axis=0, ddof=1)
        for i, k in enumerate(keys):
            result[k]["noise"] = float(math.sqrt(variance[i]))
    return result


def _tested_measurement(
    sweep: Sweep, point: MatchedPoint, mbt: MBTResult | None, known: Mapping[str, float]
) -> dict[str, dict[str, float]]:
    """:func:`matched_measurement` for the metrics whose difference it may decide.

    The error of an emission index or another input that does not come from the pressure is
    not part of the measurement contributions. The shift of the matched point alone would
    understate it, so it enlarges an uncertainty that is ``known`` for such a metric but does
    not replace a missing one. The spark timing is set, not measured: at matched CA50 the
    shift is its whole error.
    """
    own = {k for c in sweep.measurement for k in c.values}
    if point.control == "ca50":
        own.add("ignition_timing")
    return {k: s for k, s in matched_measurement(sweep, point, mbt).items() if s and (k in own or k in known)}


@dataclass(frozen=True, slots=True)
class MatchedComparison:
    """Configurations compared at matched CA50 or at their own MBT timing.

    Attributes
    ----------
    mode : {"ca50", "mbt"}
        Matching mode.
    case_names : tuple[str, ...]
        Configuration names (table columns).
    baseline_index : int
        Reference configuration.
    points : tuple[MatchedPoint, ...]
        Interpolated metrics per configuration.
    mbt : tuple[MBTResult | None, ...]
        MBT fit per configuration (``None`` in CA50 mode).
    rows : tuple[ComparisonRow, ...]
        Metric rows with differences and significance.
    contains_synthetic : bool
        ``True`` if any sweep contains synthetic cases.
    timing_uncertainties : tuple[Mapping[str, float], ...]
        95 % expanded contribution of the MBT-timing uncertainty per configuration and
        metric [SI] (empty in CA50 mode or for a three-point fit). The row
        uncertainties combine it with the numerical uncertainty in quadrature.
    coverage_factor : float | None
        Coverage factor $k$ of the measurement uncertainty; ``None`` when it is not included.
    shared_errors : tuple[str, ...]
        Measurement error sources treated as one error common to all measured configurations.
    """

    mode: Literal["ca50", "mbt"]
    case_names: tuple[str, ...]
    baseline_index: int
    points: tuple[MatchedPoint, ...]
    mbt: tuple[MBTResult | None, ...]
    rows: tuple[ComparisonRow, ...]
    contains_synthetic: bool
    timing_uncertainties: tuple[Mapping[str, float], ...] = ()
    coverage_factor: float | None = None
    shared_errors: tuple[str, ...] = ()

    @property
    def uncertainty_basis(self) -> str:
        """Which uncertainties the significance test uses, for tables and captions."""
        if self.coverage_factor is None:
            return "numerical uncertainty"
        return f"numerical and measurement uncertainty (k = {self.coverage_factor:g})"

    def row(self, key: str) -> ComparisonRow:
        """Return the row of metric ``key``."""
        for r in self.rows:
            if r.key == key:
                return r
        raise KeyError(f"Metric '{key}' not in comparison.")

    def describe(self) -> str:
        """One sentence stating the matching condition."""
        if self.mode == "ca50":
            return f"All configurations interpolated to CA50 = {self.points[0].target:g} deg ATDC."
        return "Each configuration at its own MBT spark timing (maximum gross IMEP)."

    def to_markdown(self, *, digits: int = 4) -> str:
        """Matching condition, comparison table, bracketing cases, and MBT fits."""
        lines = [self.describe(), ""]
        lines.append(rows_to_markdown(self.case_names, self.baseline_index, self.rows,
                                      self.contains_synthetic, digits=digits, basis=self.uncertainty_basis))
        lines += ["", "| Configuration | Interpolated between | Notes |", "|---|---|---|"]
        for p in self.points:
            lines.append(f"| {p.sweep_name} | {p.bracket[0]}, {p.bracket[1]} | {' '.join(p.notes) or '–'} |")
        if self.mode == "mbt":
            lines += ["", "| Configuration | MBT timing [deg ATDC] | u [deg] | Fit points | k (95 %) | "
                      "RMS residual [bar] |", "|---|---|---|---|---|---|"]
            for name, res in zip(self.case_names, self.mbt):
                if res is None:
                    continue
                u = "–" if res.u_theta_mbt_deg is None else f"{res.u_theta_mbt_deg:.2f}"
                k = res.coverage_factor
                lines.append(f"| {name} | {res.theta_mbt_deg:.2f} | {u} | {len(res.fit_case_names)} | "
                             f"{'–' if k is None else f'{k:.2f}'} | {res.residual_rms * 1e-5:.3g} |")
            lines += self._timing_table(digits)
        return "\n".join(lines)

    def to_latex(self, *, digits: int = 4, caption: str | None = None, label: str | None = "tab:matched") -> str:
        """The comparison table as a LaTeX ``table`` (booktabs); the caption states the matching condition.

        In MBT mode the row uncertainties used for the markers include the propagated
        MBT-timing uncertainty, as in :meth:`to_markdown`.
        """
        condition = self.describe()
        if self.mode == "mbt":
            condition += (" Uncertainties include the MBT-timing contribution." if any(self.timing_uncertainties)
                          else " The MBT timing has no uncertainty estimate (three-point fits).")
        # ``caption`` is LaTeX source; the generated condition is plain text and is escaped.
        text = latex_escape(condition) if caption is None else f"{caption.rstrip('.')}. {latex_escape(condition)}"
        return rows_to_latex(self.case_names, self.baseline_index, self.rows, self.contains_synthetic,
                             digits=digits, caption=text, label=label, basis=self.uncertainty_basis)

    def _timing_table(self, digits: int) -> list[str]:
        """Expanded MBT-timing contribution per metric (rows where any configuration has one)."""
        if not any(self.timing_uncertainties):
            return ["", "The MBT timing has no uncertainty estimate (three-point fits); nothing is propagated."]
        out = ["", "MBT-timing contribution $U_\\theta$ (95 %), included in the uncertainties above:", "",
               "| Metric | Unit | " + " | ".join(self.case_names) + " |",
               "|" + "---|" * (len(self.case_names) + 2)]
        for r in self.rows:
            cells = [t.get(r.key) for t in self.timing_uncertainties]
            if not any(c is not None and c > 0.0 for c in cells):
                continue
            fmt = ["–" if c is None else f"{c * r.si_to_display:.{digits}g}" for c in cells]
            out.append(f"| {r.label} | {r.display_unit} | " + " | ".join(fmt) + " |")
        return out

    def to_dataframe(self):  # noqa: ANN201 - pandas imported at call time
        """Tidy ``pandas.DataFrame`` with one row per metric and configuration."""
        frame = rows_to_dataframe(self.case_names, self.rows, split_uncertainty=self.coverage_factor is not None)
        spread = {(p.sweep_name, k): v for p in self.points for k, v in p.interpolation_spread.items()}
        frame["interpolation_spread_si"] = [spread.get((c, m), math.nan) for c, m in zip(frame["case"], frame["metric"])]
        timing = {(name, k): v for name, t in zip(self.case_names, self.timing_uncertainties) for k, v in t.items()}
        frame["u_mbt_timing_si"] = [timing.get((c, m), math.nan) for c, m in zip(frame["case"], frame["metric"])]
        return frame


def compare_matched(
    sweeps: Sequence[Sweep],
    *,
    ca50_deg: float | None = None,
    at_mbt: bool = False,
    baseline: int | str = 0,
    mbt_metric: str = "imep_gross",
    fit_points: int = DEFAULT_MBT_FIT_POINTS,
    scalar_units: Mapping[str, tuple[str, float]] | None = None,
    shared_errors: Collection[str] = (),
    coverage_factor: float = 2.0,
) -> MatchedComparison:
    """Compare configurations at matched CA50 (``ca50_deg``) or at MBT timing (``at_mbt``).

    Exactly one of ``ca50_deg`` and ``at_mbt`` must be given. In MBT mode each
    configuration is evaluated at its own fitted MBT timing (:func:`find_mbt`) by
    interpolating all metrics to that spark timing; the timing uncertainty is
    propagated into the metric uncertainties (see the module description).

    Measurement errors are included for the sweeps that carry them (``measurement`` of
    :func:`build_sweep`). ``shared_errors`` names the sources among ``"tdc"``, ``"offset"``,
    ``"gain"``, ``"thermal_shock"``, and the inputs of
    :class:`combusta.input_uncertainty.AnalysisInputUncertainty` that are one and the same error
    in all measured sweeps; ``coverage_factor`` is the factor $k$ from standard to expanded measurement
    uncertainty, as in :func:`combusta.compare.compare_cases`.
    """
    if (ca50_deg is None) == (not at_mbt):
        raise SweepError("Give exactly one of ca50_deg and at_mbt=True.")
    if len(sweeps) < 2:
        raise SweepError("Provide at least two sweeps to compare.")
    names = tuple(s.name for s in sweeps)
    if len(set(names)) != len(names):
        raise SweepError(f"Sweep names must be unique, got {names}.")
    base_idx = names.index(baseline) if isinstance(baseline, str) else baseline
    if not 0 <= base_idx < len(sweeps):
        raise SweepError("baseline index out of range.")
    measured = {s.name: s.measurement[0] for s in sweeps if s.measurement}
    if not (math.isfinite(coverage_factor) and coverage_factor > 0.0):
        raise SweepError("coverage_factor must be finite and > 0.")
    if shared_errors and not measured:
        raise SweepError("shared_errors needs sweeps with measurement uncertainties.")
    check_shared_errors(shared_errors, measured)

    if at_mbt:
        mbt = tuple(find_mbt(s, metric=mbt_metric, fit_points=fit_points) for s in sweeps)
        points = tuple(
            metrics_at(s, control="ignition_timing", target=r.theta_mbt_deg) for s, r in zip(sweeps, mbt)
        )
        mbt_out: tuple[MBTResult | None, ...] = mbt
        mode: Literal["ca50", "mbt"] = "mbt"
    else:
        assert ca50_deg is not None
        points = tuple(metrics_at(s, control="ca50", target=ca50_deg) for s in sweeps)
        mbt_out = tuple(None for _ in sweeps)
        mode = "ca50"

    timing: list[dict[str, float]] = []
    combined: list[dict[str, float]] = []
    for p, r in zip(points, mbt_out):
        t_unc: dict[str, float] = {}
        k = None if r is None else r.coverage_factor
        if r is not None and k is not None and r.u_theta_mbt_deg is not None:
            t_unc = {key: k * abs(slope) * r.u_theta_mbt_deg for key, slope in p.sensitivities.items()
                     if math.isfinite(slope)}
        timing.append(t_unc)
        keys = set(p.uncertainties) | {key for key, v in t_unc.items() if v > 0.0}
        combined.append({key: math.hypot(p.uncertainties.get(key, 0.0), t_unc.get(key, 0.0)) for key in keys})
    rows = build_comparison_rows(
        names, [p.values for p in points], base_idx, combined, scalar_units=scalar_units,
        measurement=[_tested_measurement(s, p, r, known) if s.measurement else {}
                     for s, p, r, known in zip(sweeps, points, mbt_out, combined)],
        shared_errors=shared_errors, coverage_factor=coverage_factor,
    )
    # The numerical part alone; the MBT-timing part is in ``timing_uncertainties``.
    rows = tuple(replace(r, numerical_uncertainties=tuple(p.uncertainties.get(r.key) for p in points)) for r in rows)
    return MatchedComparison(
        mode=mode,
        case_names=names,
        baseline_index=base_idx,
        points=points,
        mbt=mbt_out,
        rows=rows,
        contains_synthetic=any(s.contains_synthetic for s in sweeps),
        timing_uncertainties=tuple(timing) if at_mbt else (),
        coverage_factor=coverage_factor if measured else None,
        shared_errors=tuple(shared_errors) if measured else (),
    )
