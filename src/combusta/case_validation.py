"""Validation of a simulation case against an experiment case, metric by metric (ASME V&V 20).

:func:`validate_cases` evaluates the cycle metrics of both cases with
:func:`combusta.compare.compute_cycle_metrics` and forms, for every metric, the comparison
error $E = S - D$ and the validation uncertainty of :func:`combusta.vv.validation.validate`:

$$u_{val}^2 = \\Big(\\frac{U_{num}}{k_{num}}\\Big)^2 + \\sum_i (c_i u_i)^2 + u_B^2 + u(\\bar x)^2 .$$

* $U_{num}$ is the expanded numerical uncertainty of the simulation (GCI or least squares) and
  $k_{num}$ the factor that turns it into a standard uncertainty.
* $c_i u_i$ are the systematic errors of the cylinder-pressure measurement
  (:func:`combusta.measurement.pressure_measurement_uncertainty`) and of the other inputs of the
  heat-release analysis of the experiment, such as the compression ratio and the wall heat loss
  (:class:`combusta.input_uncertainty.AnalysisInputUncertainty`).
* $u_B$ is a further systematic standard uncertainty of the measured metric, such as the effect
  of the fuel-flow or exhaust-gas measurement.
* $u(\\bar x)$ is the Type A uncertainty of the mean of the measured cycles. For recorded cycles it is
  corrected for their correlation (:attr:`combusta.multicycle.CycleStatistics.u_mean`). For a stated
  standard deviation $s$ of $n$ cycles it is $s / \\sqrt n$ (JCGM 100:2008, Sec. 4.2), which assumes
  independent cycles.

**No double counting.** The scatter $s$ of measured cycles already contains the sample noise of
the pressure signal, so the noise is not added again (JCGM 100:2008, Sec. 4.3.10).

**Corrections.** With a thermal-shock correlation, the estimated correction is added to the
measured value, because the residual uncertainty belongs to the corrected value (JCGM 100:2008,
Sec. 3.2.4).

**Recorded cycles.** If the experiment is a multi-cycle recording, $D$, $s$, and $n$ of every metric
that depends on the pressure come from its cycles: $D$ is the mean of the single-cycle values, to
which $u(\\bar x)$ belongs, and not the metric of the averaged trace. ISFC and specific emissions
are an exception, because the fuel of $n$ cycles divided by their work is not the mean of the
single-cycle ratios: they follow from the mean work, and the relative uncertainty of their mean is that of the IMEP.

**Missing information.** A part of $u_{val}$ that was not stated makes $u_{val}$ too small, and the
test would then report a model error that may not exist. Such metrics are listed with the missing
part and get no verdict. A part that is negligible has to be stated as 0. Within the
pressure-measurement uncertainty, error sources left at 0 are named in the notes, and so are the
inputs of the heat-release analysis without a stated uncertainty: they are taken as exact.

The uncertainty of the simulation inputs is not evaluated ($u_{input} = 0$). The interval
$E \\pm k\\,u_{val}$ therefore contains the model error together with the effect of input errors.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
import math
from typing import Final

from combusta.case import EngineCase
from combusta.compare import METRIC_SPECS, CycleMetrics, compute_cycle_metrics, metric_spec
from combusta.exceptions import PhysicalBoundsError
from combusta.input_uncertainty import INPUT_METRICS, AnalysisInputUncertainty, unstated_inputs_note
from combusta.measurement import (
    ALL_SOURCE_LABELS,
    CORRECTION_NOT_APPLIED,
    SOURCE_LABELS,
    PressureMeasurementUncertainty,
    depends_on_pressure,
    gross_work_exponent,
    pressure_measurement_uncertainty,
)
from combusta.multicycle import MultiCycleResult, sequence_notes
from combusta.vv.validation import (
    DEFAULT_GCI_COVERAGE_FACTOR,
    DEFAULT_VALIDATION_COVERAGE_FACTOR,
    ValidationResult,
    validate,
)

PRESSURE_METRICS: Final[frozenset[str]] = frozenset({
    "p_max", "theta_p_max", "max_prr", "imep_gross", "imep_net", "indicated_power_gross",
    "ca10", "ca50", "ca90", "burn_duration_10_90", "q_gross",
})
"""Metrics whose only measured signal is the cylinder pressure. All others also depend on the
fuel mass, the exhaust-gas analysis, or another instrument."""

CONTRIBUTION_LABELS: Final[Mapping[str, str]] = {
    "numerical": "Numerical (simulation)",
    **ALL_SOURCE_LABELS,
    "systematic": "Other systematic errors",
    "cycle_scatter": "Cycle-to-cycle scatter",
}
"""Display names of the parts of $u_{val}$."""

_SETTINGS: Final[frozenset[str]] = frozenset({"ignition_timing"})
"""Metrics that are inputs of both cases, not results."""


@dataclass(frozen=True, slots=True)
class ExperimentUncertainty:
    """Uncertainties of measured metrics that do not come from the pressure transducer.

    Parameters
    ----------
    averaged_cycles : int | None
        Number $n$ of cycles whose mean the measured values represent (1 for a single cycle).
    standard_deviation : Mapping[str, float]
        Cycle-to-cycle standard deviation $s$ per metric [SI]; needs ``averaged_cycles``.
    systematic_uncertainty : Mapping[str, float]
        Systematic standard uncertainty $u_B$ per metric [SI] from sources that neither the
        pressure-measurement uncertainty nor the uncertainty of the analysis inputs contains.
    """

    averaged_cycles: int | None = None
    standard_deviation: Mapping[str, float] = field(default_factory=dict)
    systematic_uncertainty: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.averaged_cycles is not None and self.averaged_cycles < 1:
            raise ValueError("averaged_cycles must be >= 1.")
        if self.standard_deviation and self.averaged_cycles is None:
            raise ValueError("standard_deviation needs averaged_cycles.")
        for name in ("standard_deviation", "systematic_uncertainty"):
            for key, value in getattr(self, name).items():
                if not (math.isfinite(value) and value >= 0.0):
                    raise PhysicalBoundsError(f"{name}: '{key}' must be finite and >= 0, got {value}.")


@dataclass(frozen=True, slots=True)
class MetricValidation:
    """Validation of one metric (SI units).

    Attributes
    ----------
    key, label, display_unit : str
        Metric key, display name, and display unit.
    si_to_display : float
        Factor from SI to the display unit.
    simulation, experiment : float
        $S$ and $D$; $D$ includes ``correction``.
    correction : float
        Thermal-shock correction contained in ``experiment``.
    contributions : Mapping[str, float]
        Standard uncertainties whose root-sum-square is $u_{val}$, keyed as
        :data:`CONTRIBUTION_LABELS`.
    result : ValidationResult
        $E$, $u_{num}$, $u_D$, $u_{val}$, and the interval of the model error.
    signed_contributions : Mapping[str, float]
        The parts from the pressure measurement and the other analysis inputs with the sign of their
        effect on $D$. Errors common to several operating points add up with these signs.
    """

    key: str
    label: str
    display_unit: str
    si_to_display: float
    simulation: float
    experiment: float
    correction: float
    contributions: Mapping[str, float]
    result: ValidationResult
    signed_contributions: Mapping[str, float] = field(default_factory=dict)

    @property
    def error_ratio(self) -> float:
        """$|E| / u_{val}$ [-] (infinite for an error without any uncertainty)."""
        error, u_val = abs(float(self.result.comparison_error)), float(self.result.u_val)
        if u_val > 0.0:
            return error / u_val
        return math.inf if error > 0.0 else math.nan


@dataclass(frozen=True, slots=True)
class IncompleteMetric:
    """A metric without a verdict: its values [SI] and what is missing."""

    key: str
    label: str
    display_unit: str
    si_to_display: float
    simulation: float
    experiment: float
    missing: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class CaseValidation:
    """Result of :func:`validate_cases`.

    Attributes
    ----------
    simulation, experiment : CycleMetrics
        Cycle analysis of both cases.
    metrics : tuple[MetricValidation, ...]
        Metrics for which every part of $u_{val}$ is known.
    incomplete : tuple[IncompleteMetric, ...]
        Metrics without enough information.
    coverage_factor : float
        $k$ of the interval $E \\pm k\\,u_{val}$.
    numerical_coverage_factor : float
        $k_{num}$ by which the numerical uncertainties were divided.
    notes : tuple[str, ...]
        Assumptions applied to the measurement uncertainty.
    contains_synthetic : bool
        Whether one of the cases is synthetic verification data.
    """

    simulation: CycleMetrics
    experiment: CycleMetrics
    metrics: tuple[MetricValidation, ...]
    incomplete: tuple[IncompleteMetric, ...]
    coverage_factor: float
    numerical_coverage_factor: float
    notes: tuple[str, ...]
    contains_synthetic: bool

    def metric(self, key: str) -> MetricValidation:
        """The validation of metric ``key``."""
        for m in self.metrics:
            if m.key == key:
                return m
        raise KeyError(f"No validation of '{key}'; available: {[m.key for m in self.metrics]}.")

    def to_markdown(self) -> str:
        """Table of $S$, $D$, $E$, $u_{val}$, and the model-error interval in display units."""
        if not self.metrics:
            return "No metric has enough information for a validation."
        lines = [
            "| Metric | Unit | Simulation S | Experiment D | E = S − D | u_val | \\|E\\| / u_val | "
            "Model error, E ± k·u_val | Result |",
            "|" + "---|" * 9,
        ]
        for m in self.metrics:
            f, r = m.si_to_display, m.result
            low, high = float(r.model_error_lower) * f, float(r.model_error_upper) * f
            verdict = "model error resolved" if bool(r.error_exceeds_uncertainty) else "within the uncertainty"
            cells = [m.label, m.display_unit, f"{m.simulation * f:.4g}", f"{m.experiment * f:.4g}",
                     f"{float(r.comparison_error) * f:.3g}", f"{float(r.u_val) * f:.3g}",
                     _number(m.error_ratio), f"{low:.3g} to {high:.3g}", verdict]
            lines.append("| " + " | ".join(cells) + " |")
        lines += ["", f"\"Model error resolved\" means \\|E\\| > k·u_val with k = {self.coverage_factor:g}. "
                  "\"Within the uncertainty\" does not show that the model is correct, only that its error "
                  "cannot be told apart from the uncertainty."]
        corrected = [f"{m.label} {m.correction * m.si_to_display:+.3g} {m.display_unit}" for m in self.metrics
                     if m.correction != 0.0]
        if corrected:
            lines += ["", f"D contains the estimated thermal-shock correction: {', '.join(corrected)}."]
        return "\n".join(lines)

    def contributions_markdown(self) -> str:
        """Table of the parts of $u_{val}$ in display units."""
        used = [c for c in CONTRIBUTION_LABELS if any(c in m.contributions for m in self.metrics)]
        header = ["Metric", "Unit", *(CONTRIBUTION_LABELS[c] for c in used), "u_val"]
        lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
        for m in self.metrics:
            parts = [*(m.contributions.get(c, math.nan) for c in used), float(m.result.u_val)]
            lines.append("| " + " | ".join([m.label, m.display_unit, *(_number(p * m.si_to_display) for p in parts)])
                         + " |")
        return "\n".join(lines)

    def incomplete_markdown(self) -> str:
        """Table of the metrics without a verdict and what is missing for each."""
        lines = ["| Metric | Unit | Simulation S | Experiment D | Missing |", "|---|---|---|---|---|"]
        for m in self.incomplete:
            s, d = (_number(v * m.si_to_display, 4) for v in (m.simulation, m.experiment))
            lines.append(f"| {m.label} | {m.display_unit} | {s} | {d} | {'; '.join(m.missing)} |")
        return "\n".join(lines)

    def to_dataframe(self):  # noqa: ANN201 - pandas imported at call time
        """Tidy ``pandas.DataFrame`` in SI units, one row per metric, with and without a verdict."""
        import pandas as pd

        rows: list[dict[str, object]] = []
        for m in self.metrics:
            r = m.result
            rows.append({
                "metric": m.key, "label": m.label, "simulation_si": m.simulation, "experiment_si": m.experiment,
                "correction_si": m.correction, "comparison_error_si": float(r.comparison_error),
                "u_num_si": float(r.u_num), "u_d_si": float(r.u_d), "u_val_si": float(r.u_val),
                "error_ratio": m.error_ratio, "coverage_factor": r.coverage_factor,
                "model_error_lower_si": float(r.model_error_lower),
                "model_error_upper_si": float(r.model_error_upper),
                "error_exceeds_uncertainty": bool(r.error_exceeds_uncertainty),
                **{f"u_{c}_si": v for c, v in m.contributions.items() if c != "numerical"},
                "display_unit": m.display_unit, "si_to_display": m.si_to_display, "missing": "",
            })
        for i in self.incomplete:
            rows.append({
                "metric": i.key, "label": i.label, "simulation_si": i.simulation, "experiment_si": i.experiment,
                "display_unit": i.display_unit, "si_to_display": i.si_to_display, "missing": "; ".join(i.missing),
            })
        return pd.DataFrame(rows)


def _number(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}g}" if math.isfinite(value) else "–"


def _pressure_part(
    case: EngineCase,
    values: Mapping[str, float],
    inputs: PressureMeasurementUncertainty | None,
    metric_kwargs: Mapping[str, object],
) -> tuple[dict[str, Mapping[str, float]], Mapping[str, float], list[str]]:
    """Signed systematic contributions and thermal-shock correction per metric, and notes."""
    if inputs is None:
        return {}, {}, []
    notes = []
    if inputs.noise_pa > 0.0:
        notes.append("The noise of the pressure signal is not added: the cycle-to-cycle scatter already contains it.")
    if not inputs.budget_sources():
        return {}, {}, notes
    unstated = [SOURCE_LABELS[s] for s in ("tdc", "offset", "gain") if s not in inputs.systematic()]
    if unstated:
        notes.append(f"Not stated in the pressure-measurement uncertainty and taken as 0: {', '.join(unstated)}.")
    keys = [k for k, v in values.items() if k not in case.scalars and math.isfinite(v)]
    budget = pressure_measurement_uncertainty(case, replace(inputs, noise_pa=0.0), n_samples=0, metrics=keys,
                                              **metric_kwargs)  # type: ignore[arg-type]
    notes += [n.replace(CORRECTION_NOT_APPLIED, "(added to the measured values)") for n in budget.notes]
    return {k: m.signed_contributions for k, m in budget.metrics.items()}, budget.corrections, notes


def _input_part(
    case: EngineCase, values: Mapping[str, float], inputs: AnalysisInputUncertainty | None, metric_kwargs: Mapping[str, object],
) -> tuple[dict[str, Mapping[str, float]], list[str]]:
    """Signed contributions of the analysis inputs other than the pressure, and notes."""
    unstated = unstated_inputs_note(case, inputs)
    notes = [] if unstated is None else [unstated]
    keys = [k for k, v in values.items() if k in INPUT_METRICS and k not in case.scalars and math.isfinite(v)]
    if inputs is None or not inputs.stated() or not keys:
        return {}, notes
    budget = pressure_measurement_uncertainty(case, PressureMeasurementUncertainty(), n_samples=0, metrics=keys,
                                              analysis_inputs=inputs, **metric_kwargs)  # type: ignore[arg-type]
    return {k: m.signed_contributions for k, m in budget.metrics.items()}, [*budget.notes, *notes]


def validate_cases(
    simulation: EngineCase,
    experiment: EngineCase,
    *,
    numerical_uncertainties: Mapping[str, float] | None = None,
    measurement: PressureMeasurementUncertainty | None = None,
    analysis_inputs: AnalysisInputUncertainty | None = None,
    experiment_uncertainty: ExperimentUncertainty | None = None,
    cycles: MultiCycleResult | None = None,
    coverage_factor: float = DEFAULT_VALIDATION_COVERAGE_FACTOR,
    numerical_coverage_factor: float = DEFAULT_GCI_COVERAGE_FACTOR,
    **metric_kwargs: object,
) -> CaseValidation:
    """Validate the cycle metrics of ``simulation`` against ``experiment`` (ASME V&V 20-2009).

    Parameters
    ----------
    simulation, experiment : EngineCase
        Both cases at the same operating point. A measured case cannot be the simulation, and
        a computed case cannot be the experiment; synthetic cases can be either.
    numerical_uncertainties : Mapping[str, float] | None
        Expanded numerical uncertainty $U_{num}$ of the simulation per metric [SI], as
        :func:`combusta.compare.uncertainty_from_gci` gives it.
    measurement : PressureMeasurementUncertainty | None
        Standard uncertainties of the pressure measurement of the experiment.
    analysis_inputs : AnalysisInputUncertainty | None
        Standard uncertainties of the other inputs of the heat-release analysis of the
        experiment: compression ratio, wall heat loss, wall temperature, trapped mass, lambda.
    experiment_uncertainty : ExperimentUncertainty | None
        Cycle-to-cycle scatter and further systematic uncertainties of the experiment.
        Without ``measurement``, the systematic values must contain the pressure errors too.
    cycles : MultiCycleResult | None
        Analysis of the recorded cycles of the experiment with the same settings
        (:func:`combusta.multicycle.analyze_cycles`). It gives $D$ and $u(\\bar x)$ of the
        metrics that depend on the pressure; ``experiment`` is then the mean cycle.
    coverage_factor : float, default=2.0
        $k$ of the interval of the model error (about 95 % for a normal distribution).
    numerical_coverage_factor : float, default=1.15
        $k_{num}$ from expanded to standard numerical uncertainty, see
        :data:`combusta.vv.validation.DEFAULT_GCI_COVERAGE_FACTOR`.
    **metric_kwargs
        Settings of :func:`combusta.compare.compute_cycle_metrics`, used for both cases.
    """
    for name, k in (("coverage_factor", coverage_factor), ("numerical_coverage_factor", numerical_coverage_factor)):
        if not (math.isfinite(k) and k > 0.0):
            raise ValueError(f"{name} must be finite and > 0.")
    if simulation.source == "test_bench":
        raise ValueError(f"'{simulation.name}' is a test-bench case and cannot be the simulation; give the "
                         "simulation first and the experiment second.")
    if experiment.source not in ("test_bench", "synthetic"):
        raise ValueError(f"'{experiment.name}' has the source '{experiment.source}' and cannot be the experiment; "
                         "use compare_cases for two simulations.")
    s_metrics = compute_cycle_metrics(simulation, **metric_kwargs)  # type: ignore[arg-type]
    d_metrics = compute_cycle_metrics(experiment, **metric_kwargs)  # type: ignore[arg-type]
    pressure, corrections, notes = _pressure_part(experiment, d_metrics.values, measurement, metric_kwargs)
    analysis, input_notes = _input_part(experiment, d_metrics.values, analysis_inputs, metric_kwargs)
    notes += [n for n in input_notes if n not in notes]
    u_num = numerical_uncertainties or {}
    extra = experiment_uncertainty or ExperimentUncertainty()
    u_mean = {k: s / math.sqrt(extra.averaged_cycles or 1) for k, s in extra.standard_deviation.items()}
    recorded = {} if cycles is None else {
        k: st for k, st in cycles.statistics.items() if k not in experiment.scalars and depends_on_pressure(k, experiment)}
    twice = sorted(set(u_mean) & set(recorded))
    if twice:
        raise ValueError(f"standard_deviation of {twice} is given, but it follows from the recorded cycles; remove it.")
    measured = {k: float(v) for k, v in d_metrics.values.items()}
    for k, st in recorded.items():
        if gross_work_exponent(k) == -1:  # per unit of work: from the mean work, which the mean cycle has
            work = recorded["imep_gross"]
            u_mean[k] = abs(measured[k]) * work.u_mean / work.mean if work.mean > 0.0 else math.nan
        else:
            measured[k], u_mean[k] = st.mean, st.u_mean
    if cycles is not None:
        left_out = [f"{metric_spec(k).label} ({len(cycles.cycle_numbers) - st.n})" for k, st in recorded.items()
                    if st.n < len(cycles.cycle_numbers) and gross_work_exponent(k) != -1]
        if left_out:
            notes.append(f"Not defined in every cycle; number of cycles left out of the mean: {', '.join(left_out)}.")

    metrics: list[MetricValidation] = []
    incomplete: list[IncompleteMetric] = []
    keys = [k for k in METRIC_SPECS if k not in _SETTINGS]
    keys += sorted({*s_metrics.values, *d_metrics.values} - set(METRIC_SPECS))
    for key in keys:
        s = float(s_metrics.values.get(key, math.nan))
        value = measured.get(key, math.nan)
        if not (math.isfinite(s) or math.isfinite(value)):
            continue
        spec = metric_spec(key)
        correction = corrections.get(key, 0.0)
        d = value + correction
        measured_pressure = pressure.get(key, {})
        sources = {**measured_pressure, **analysis.get(key, {})}
        missing = [f"no value from the {name}" for name, v in (("simulation", s), ("experiment", d))
                   if not math.isfinite(v)]
        if not missing:
            missing = _missing_parts(key, u_num, sources, bool(measured_pressure), extra, key in u_mean)
        if missing:
            incomplete.append(IncompleteMetric(key, spec.label, spec.display_unit, spec.si_to_display, s, d,
                                               tuple(missing)))
            continue
        parts = {source: abs(v) for source, v in sources.items()}
        if key in extra.systematic_uncertainty:
            parts["systematic"] = extra.systematic_uncertainty[key]
        u_d = math.hypot(u_mean[key], *parts.values())
        numerical = u_num[key] / numerical_coverage_factor
        metrics.append(MetricValidation(
            key=key, label=spec.label, display_unit=spec.display_unit, si_to_display=spec.si_to_display,
            simulation=s, experiment=d, correction=correction,
            contributions={"numerical": numerical, **parts, "cycle_scatter": u_mean[key]},
            result=validate(s, d, u_num=numerical, u_d=u_d, coverage_factor=coverage_factor),
            signed_contributions=dict(sources),
        ))
    if cycles is not None:
        used = {m.key: recorded["imep_gross" if gross_work_exponent(m.key) == -1 else m.key]
                for m in metrics if m.key in recorded}
        notes += sequence_notes(used, cycles.cycle_numbers)
    return CaseValidation(
        simulation=s_metrics, experiment=d_metrics, metrics=tuple(metrics), incomplete=tuple(incomplete),
        coverage_factor=coverage_factor, numerical_coverage_factor=numerical_coverage_factor, notes=tuple(notes),
        contains_synthetic=simulation.is_synthetic or experiment.is_synthetic,
    )


def _missing_parts(
    key: str, u_num: Mapping[str, float], sources: Mapping[str, float], pressure_known: bool,
    extra: ExperimentUncertainty, scatter_known: bool,
) -> list[str]:
    """The parts of $u_{val}$ that were not stated for metric ``key``."""
    missing = []
    if key not in u_num:
        missing.append("numerical uncertainty ([uncertainty])")
    if not all(math.isfinite(v) for v in sources.values()):
        missing.append("metric not defined for every disturbed input")
    if key not in extra.systematic_uncertainty:
        if key not in PRESSURE_METRICS:
            missing.append("systematic errors other than the pressure ([experiment.systematic_uncertainty])")
        elif not pressure_known:
            missing.append("systematic errors of the pressure ([measurement])")
    if not scatter_known:
        missing.append("cycle scatter ([experiment.standard_deviation])")
    return missing
