r"""Validation of a simulation at several operating points (ASME V&V 20, point by point).

A model that agrees with one operating point can still follow a load, speed, or $\lambda$ sweep wrongly.
:func:`validation_sweep` takes the validation of every point
(:func:`combusta.case_validation.validate_cases`) and gives, for every metric, the comparison error
$E_i = S_i - D_i$, the interval of the model error, and the verdict over the varied quantity $x$, and
two linear functions $\sum_i w_i E_i$ of the errors:

* the mean $\bar E$, with $w_i = 1 / n$, and
* the slope of the least-squares line, with $w_i = (x_i - \bar x) / \sum_j (x_j - \bar x)^2$.

**Uncertainty.** Errors that are common to all points do not average out (JCGM 100:2008, Sec. 5.2):

$$u^2\Big(\sum_i w_i E_i\Big) = \sum_{s} \Big(\sum_i w_i c_{i,s}\Big)^2
+ \sum_{b} \Big(\sum_i |w_i|\, u_{i,b}\Big)^2 + \sum_i w_i^2\, u_{i,a}^2 .$$

* $c_{i,s}$ are the signed effects of the errors of the pressure measurement (TDC, offset, gain) and of the
  other analysis inputs (compression ratio, wall heat loss, ...). One transducer and one engine measure all
  points, so each is one error of the whole sweep. Errors that differ from point to point can be named as
  independent.
* $u_{i,b}$ are the numerical uncertainty and the further systematic uncertainty of the experiment. Neither
  their signs nor their correlation between the points are known. The sum of the absolute values is the
  largest standard uncertainty that any correlation can give.
* $u_{i,a}$ is the uncertainty of the mean of the measured cycles, which is independent between the points.

The uncertainty of $x$ is neglected. This matters for the measured load, ``"imep_gross"``: an error of $D$ then moves
$x$ and $E$ of the same point together, which alone gives the errors of the work metrics a slope.

**What the result does not say.** There is no verdict for the sweep as a whole. The verdicts of the points and
metrics are not independent, because they share errors, and the method for a joint assessment (ASME VVUQ 20.1,
*Multivariate Metric for Validation*) is not implemented. The mean and the slope describe the given points; they
do not show that the errors lie on a line, and say nothing about conditions between or beyond the points.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Final, TypeAlias

import numpy as np
from numpy.typing import NDArray

from combusta.case import EngineCase
from combusta.case_validation import CaseValidation, MetricValidation
from combusta.measurement import ALL_SOURCE_LABELS

FloatArray: TypeAlias = NDArray[np.float64]

MIN_POINTS_TREND: Final[int] = 3
"""Number of different values of the varied quantity that a slope needs; two points always lie on a line."""
SPREAD: Final[float] = 0.02
"""Relative spread above which a quantity counts as varied (heuristic)."""
TIMING_SPREAD_DEG: Final[float] = 0.1
"""Spread of the spark timing [deg] above which it counts as varied."""


@dataclass(frozen=True, slots=True)
class SweepQuantity:
    """A quantity that can vary over a sweep: display name, unit, and factor from SI to that unit."""

    label: str
    unit: str
    si_to_display: float
    value: Callable[[EngineCase], float | None]


SWEEP_QUANTITIES: Final[Mapping[str, SweepQuantity]] = {
    "rpm": SweepQuantity("Engine speed", "rev/min", 1.0, lambda c: c.operating_point.rpm),
    "lambda_air": SweepQuantity("Air-excess ratio λ", "-", 1.0, lambda c: c.operating_point.lambda_air),
    "fuel_mass_per_cycle_kg": SweepQuantity("Fuel mass per cycle", "mg", 1.0e6, lambda c: c.operating_point.fuel_mass_per_cycle_kg),
    "trapped_mass_kg": SweepQuantity("Trapped mass", "mg", 1.0e6, lambda c: c.operating_point.trapped_mass_kg),
    "intake_pressure_pa": SweepQuantity("Intake pressure", "bar", 1.0e-5, lambda c: c.operating_point.intake_pressure_pa),
    "intake_temperature_k": SweepQuantity("Intake temperature", "K", 1.0, lambda c: c.operating_point.intake_temperature_k),
    "burned_gas_mass_fraction": SweepQuantity("Recirculated and residual gas", "%", 100.0,
                                              lambda c: c.operating_point.burned_gas_mass_fraction),
    "ignition_timing_deg": SweepQuantity("Spark timing", "deg ATDC", 1.0, lambda c: c.operating_point.ignition_timing_deg),
    "compression_ratio": SweepQuantity("Compression ratio", "-", 1.0, lambda c: c.geometry.compression_ratio),
}
"""Inputs of a case over which a sweep can run."""
LOAD: Final[SweepQuantity] = SweepQuantity("Measured gross IMEP", "bar", 1.0e-5, lambda c: None)
"""The load of the experiment, ``"imep_gross"``. It is a result, so it is used only on request."""


def varied_quantity(experiments: Sequence[EngineCase]) -> str:
    """Key of the one input in :data:`SWEEP_QUANTITIES` that varies between the experiments.

    Raises
    ------
    ValueError
        No input varies, or more than one does. In a load sweep, for example, fuel mass and intake
        pressure vary together, and the choice between them is left to the user.
    """
    varied = []
    for key, quantity in SWEEP_QUANTITIES.items():
        values = [v for v in map(quantity.value, experiments) if v is not None]
        if len(values) < len(experiments):
            continue
        spread = max(values) - min(values)
        if spread > (TIMING_SPREAD_DEG if key == "ignition_timing_deg" else SPREAD * max(map(abs, values))):
            varied.append(key)
    if len(varied) != 1:
        found = f"these vary: {', '.join(varied)}" if varied else "none of the inputs varies in all experiments"
        raise ValueError(f"The varied quantity is not clear ({found}). Name one of "
                         f"{', '.join([*SWEEP_QUANTITIES, 'imep_gross'])}.")
    return varied[0]


def point_value(quantity: str, experiment: EngineCase, validation: CaseValidation) -> float:
    """Value [SI] of the varied quantity at one point, ``nan`` if the experiment does not state it."""
    if quantity == "imep_gross":
        return validation.experiment.values["imep_gross"]
    if quantity not in SWEEP_QUANTITIES:
        raise ValueError(f"Unknown quantity '{quantity}'; use one of {', '.join([*SWEEP_QUANTITIES, 'imep_gross'])}.")
    value = SWEEP_QUANTITIES[quantity].value(experiment)
    return math.nan if value is None else float(value)


@dataclass(frozen=True, slots=True)
class ValidationPoint:
    """One operating point: its name, the value of the varied quantity [SI], and its validation."""

    name: str
    value: float
    validation: CaseValidation


@dataclass(frozen=True, slots=True)
class MetricSweep:
    """Validation of one metric at the points where all parts of its uncertainty are known (SI units).

    Attributes
    ----------
    key, label, display_unit : str
        Metric key, display name, and display unit.
    si_to_display : float
        Factor from SI to the display unit.
    names : tuple[str, ...]
        Names of these points, in ascending order of the varied quantity.
    x : NDArray[np.float64]
        Varied quantity.
    points : tuple[MetricValidation, ...]
        Validation at every point.
    mean_error, u_mean_error : float
        Mean of $E$ and its standard uncertainty (module docstring).
    slope, u_slope : float
        Slope of the least-squares line of $E$ over ``x`` and its standard uncertainty; ``nan`` with fewer than
        :data:`MIN_POINTS_TREND` different values of ``x``.
    largest_residual : float
        Largest distance of an error from that line, ``nan`` without one.
    """

    key: str
    label: str
    display_unit: str
    si_to_display: float
    names: tuple[str, ...]
    x: FloatArray
    points: tuple[MetricValidation, ...]
    mean_error: float
    u_mean_error: float
    slope: float
    u_slope: float
    largest_residual: float

    @property
    def errors(self) -> FloatArray:
        """$E$ at every point."""
        return np.array([float(p.result.comparison_error) for p in self.points])

    @property
    def resolved(self) -> tuple[bool, ...]:
        """Whether $|E| > k\\,u_{val}$ at every point."""
        return tuple(bool(p.result.error_exceeds_uncertainty) for p in self.points)


def _uncertainty(weights: FloatArray, points: Sequence[MetricValidation], independent: Collection[str]) -> float:
    """Standard uncertainty of ``sum(weights * E)`` (module docstring)."""
    signed = {s for p in points for s in p.signed_contributions}
    parts = [float(weights @ [p.signed_contributions.get(s, 0.0) for p in points]) for s in signed - set(independent)]
    single = [(w * p.signed_contributions.get(s, 0.0)) for s in signed & set(independent) for w, p in zip(weights, points)]
    single += [w * p.contributions.get("cycle_scatter", 0.0) for w, p in zip(weights, points)]
    bounds = [float(np.abs(weights) @ [p.contributions.get(part, 0.0) for p in points]) for part in ("numerical", "systematic")]
    return math.hypot(*parts, *single, *bounds)


@dataclass(frozen=True, slots=True)
class ValidationSweep:
    """Result of :func:`validation_sweep`.

    Attributes
    ----------
    quantity : str
        Key of the varied quantity.
    points : tuple[ValidationPoint, ...]
        Operating points in ascending order of the varied quantity.
    metrics : tuple[MetricSweep, ...]
        Metrics with a verdict at one point or more.
    coverage_factor : float
        $k$ of the intervals.
    independent_errors : tuple[str, ...]
        Error sources taken as independent between the points.
    """

    quantity: str
    points: tuple[ValidationPoint, ...]
    metrics: tuple[MetricSweep, ...]
    coverage_factor: float
    independent_errors: tuple[str, ...] = ()

    @property
    def axis(self) -> SweepQuantity:
        """Display name and unit of the varied quantity."""
        return LOAD if self.quantity == "imep_gross" else SWEEP_QUANTITIES[self.quantity]

    def metric(self, key: str) -> MetricSweep:
        """The sweep of metric ``key``."""
        for m in self.metrics:
            if m.key == key:
                return m
        raise KeyError(f"No validation of '{key}'; available: {[m.key for m in self.metrics]}.")

    def to_markdown(self) -> str:
        """Table of the mean and the slope of $E$ for every metric."""
        if not self.metrics:
            return "No metric has enough information for a validation."
        axis, k = self.axis, self.coverage_factor
        x_unit = "" if axis.unit == "-" else f" per {axis.unit}"
        lines = [f"| Metric | Unit | Points | Model error resolved | Mean of E ± k·u | Slope of E ± k·u{x_unit} | "
                 "Largest distance from the line |", "|" + "---|" * 7]
        for m in self.metrics:
            f, per = m.si_to_display, m.si_to_display / axis.si_to_display
            slope = "–" if not math.isfinite(m.slope) else f"{m.slope * per:.3g} ± {k * m.u_slope * per:.2g}"
            rest = "–" if not math.isfinite(m.largest_residual) else f"{m.largest_residual * f:.2g}"
            names = [n for n, r in zip(m.names, m.resolved) if r]
            lines.append(f"| {m.label} | {m.display_unit} | {len(m.points)} of {len(self.points)} | "
                         f"{', '.join(names) if names else 'none'} | "
                         f"{m.mean_error * f:.3g} ± {k * m.u_mean_error * f:.2g} | {slope} | {rest} |")
        lines += ["", f"k = {k:g}. The uncertainties of the mean and the slope take the errors of the pressure measurement and "
                  "of the other analysis inputs as common to all points"
                  + (f", except {', '.join(ALL_SOURCE_LABELS[s] for s in self.independent_errors)}" if self.independent_errors else "")
                  + ". Such errors do not average out: they act on all points together, and more points do not "
                  "reduce them. For the numerical and the other systematic uncertainty, whose correlation is not known, the "
                  "largest possible value is used. Mean and slope describe these points only; there is no verdict for the "
                  "sweep as a whole."]
        if self.quantity == "imep_gross":
            lines[-1] += (" The varied quantity is a measured result. Its uncertainty is neglected, and because its errors "
                          "are also in E of the work metrics, the slope of these metrics is not evidence of a trend by itself.")
        return "\n".join(lines)

    def metric_markdown(self, key: str) -> str:
        """Table of one metric with a row per operating point, also for points without a verdict."""
        axis = self.axis
        found = {n: p for m in self.metrics if m.key == key for n, p in zip(m.names, m.points)}
        unit = "" if axis.unit == "-" else f" [{axis.unit}]"
        lines = [f"| Point | {axis.label}{unit} | Simulation S | Experiment D | E = S − D | u_val | Model error, E ± k·u_val | Result |",
                 "|" + "---|" * 8]
        for point in self.points:
            head = f"| {point.name} | {point.value * axis.si_to_display:.4g} |"
            m = found.get(point.name)
            if m is None:
                gap = next((i for i in point.validation.incomplete if i.key == key), None)
                s, d = ("–" if gap is None or not math.isfinite(v) else f"{v * gap.si_to_display:.4g}"
                        for v in ((math.nan, math.nan) if gap is None else (gap.simulation, gap.experiment)))
                lines.append(f"{head} {s} | {d} | – | – | – | not enough information |")
                continue
            f, r = m.si_to_display, m.result
            verdict = "model error resolved" if bool(r.error_exceeds_uncertainty) else "within the uncertainty"
            lines.append(f"{head} {m.simulation * f:.4g} | {m.experiment * f:.4g} | {float(r.comparison_error) * f:.3g} | "
                         f"{float(r.u_val) * f:.3g} | {float(r.model_error_lower) * f:.3g} to "
                         f"{float(r.model_error_upper) * f:.3g} | {verdict} |")
        return "\n".join(lines)

    def to_dataframe(self):  # noqa: ANN201 - pandas imported at call time
        """Tidy ``pandas.DataFrame`` in SI units with one row per point and metric."""
        import pandas as pd

        frames = []
        for point in self.points:
            frame = point.validation.to_dataframe()
            frame.insert(0, "point", point.name)
            frame.insert(1, f"{self.quantity}_si", point.value)
            frames.append(frame)
        return pd.concat(frames, ignore_index=True)

    def trends_dataframe(self):  # noqa: ANN201 - pandas imported at call time
        """``pandas.DataFrame`` in SI units with the mean and the slope of $E$, one row per metric."""
        import pandas as pd

        return pd.DataFrame([
            {"metric": m.key, "label": m.label, "points": len(m.points), "points_resolved": sum(m.resolved),
             "mean_error_si": m.mean_error, "u_mean_error_si": m.u_mean_error, "varied_quantity": self.quantity,
             "slope_si": m.slope, "u_slope_si": m.u_slope, "largest_residual_si": m.largest_residual,
             "coverage_factor": self.coverage_factor, "display_unit": m.display_unit, "si_to_display": m.si_to_display}
            for m in self.metrics])


def validation_sweep(
    points: Sequence[ValidationPoint], *, quantity: str, independent_errors: Collection[str] = (),
) -> ValidationSweep:
    """Mean and slope of the comparison error over the operating points (module docstring).

    Parameters
    ----------
    points : Sequence[ValidationPoint]
        Two or more points with different names, validated with the same coverage factors.
    quantity : str
        Key of the varied quantity in :data:`SWEEP_QUANTITIES`, or ``"imep_gross"`` for the measured load.
    independent_errors : Collection[str]
        Error sources of the experiment that differ from point to point instead of being common to all, for
        example ``"trapped_mass"``; keys of :data:`combusta.measurement.ALL_SOURCE_LABELS`.
    """
    if quantity not in SWEEP_QUANTITIES and quantity != "imep_gross":
        raise ValueError(f"Unknown quantity '{quantity}'; use one of {', '.join([*SWEEP_QUANTITIES, 'imep_gross'])}.")
    unknown = sorted(set(independent_errors) - set(ALL_SOURCE_LABELS))
    if unknown:
        raise ValueError(f"Unknown error source(s) {unknown}; use {', '.join(ALL_SOURCE_LABELS)}.")
    if len(points) < 2:
        raise ValueError("A validation sweep needs at least two operating points.")
    names = [p.name for p in points]
    if len(set(names)) < len(names):
        raise ValueError(f"The names of the operating points must differ, got {names}.")
    if not all(math.isfinite(p.value) for p in points):
        raise ValueError(f"The value of '{quantity}' is missing for {[p.name for p in points if not math.isfinite(p.value)]}.")
    factors = {(p.validation.coverage_factor, p.validation.numerical_coverage_factor) for p in points}
    if len(factors) > 1:
        raise ValueError("The operating points were validated with different coverage factors.")

    ordered = tuple(sorted(points, key=lambda p: p.value))
    keys = dict.fromkeys(m.key for p in ordered for m in p.validation.metrics)
    metrics = []
    for key in keys:
        known = [(p, m) for p in ordered for m in p.validation.metrics if m.key == key]
        x = np.array([p.value for p, _ in known], dtype=np.float64)
        found = tuple(m for _, m in known)
        error = np.array([float(m.result.comparison_error) for m in found])
        n = x.size
        slope = u_slope = residual = math.nan
        if np.unique(x).size >= MIN_POINTS_TREND:
            deviation = x - x.mean()
            weights = deviation / float(deviation @ deviation)
            slope, u_slope = float(weights @ error), _uncertainty(weights, found, independent_errors)
            residual = float(np.max(np.abs(error - error.mean() - slope * deviation)))
        metrics.append(MetricSweep(
            key=key, label=found[0].label, display_unit=found[0].display_unit, si_to_display=found[0].si_to_display,
            names=tuple(p.name for p, _ in known), x=x, points=found,
            mean_error=float(error.mean()), u_mean_error=_uncertainty(np.full(n, 1.0 / n), found, independent_errors),
            slope=slope, u_slope=u_slope, largest_residual=residual))
    return ValidationSweep(quantity=quantity, points=ordered, metrics=tuple(metrics),
                           coverage_factor=ordered[0].validation.coverage_factor,
                           independent_errors=tuple(s for s in ALL_SOURCE_LABELS if s in independent_errors))
