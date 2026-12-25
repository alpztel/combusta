"""Uncertainty of cycle metrics caused by cylinder-pressure measurement errors.

Pressure-derived metrics of a test-bench case inherit the errors of the pressure
measurement. Brunt & Emtage (1996) identify thermal shock, crank-angle phasing, and
transducer sensitivity as the main sources of IMEP error; absolute referencing
("pegging") of piezoelectric transducers is discussed by Randolph (1990). This module
propagates four of these error sources into every metric of
:func:`combusta.compare.compute_cycle_metrics`. The measured trace is modelled as

$$p_\\mathrm{meas}(\\theta) = (1 + \\varepsilon_g)\\,p(\\theta + \\delta_\\theta) + \\Delta p_0
  + n(\\theta),$$

with crank-angle phasing (TDC) error $\\delta_\\theta$, transducer gain error
$\\varepsilon_g$, pegging offset $\\Delta p_0$, and uncorrelated sample noise $n$. The
inputs are standard uncertainties of normally distributed, mutually independent errors.

Two estimates are reported:

- **Linear propagation** (JCGM 100:2008, Sec. 5.1) of the three systematic sources.
  Each contribution $c_i u_i$ is a central difference of the metric at
  $x_i = \\pm u_i$; their root-sum-square is $u_\\mathrm{lin}$. This is the uncertainty
  budget: it shows which source dominates.
- **Monte Carlo** propagation of all four sources (in the manner of JCGM 101:2008)
  with $M$ trials. Its standard deviation $u_\\mathrm{MC}$ includes noise and
  nonlinearity. Because each trial is a full heat-release analysis, $M$ is far below
  the number JCGM 101 recommends for coverage intervals; only the mean and standard
  deviation are reported, the latter with its standard error
  $u_\\mathrm{MC} / \\sqrt{2(M - 1)}$.

Thermal shock of the transducer is optional and enters at the metric level: a
gross-IMEP correlation of the form of Rai et al. (1999) (see
:mod:`combusta.thermal_shock`) gives the correction to add to every gross-work metric
and, as a further source, the relative residual of the corrected IMEP, rectangular
between the published bounds and centred on zero. Metrics not proportional to the gross
indicated work (net IMEP, heat release, burn angles, peak pressure) receive no
thermal-shock contribution because the correlation does not describe them.

The uncertainties of the other inputs of the heat-release analysis (compression ratio, wall heat
loss, wall temperature, trapped mass, air-excess ratio;
:class:`combusta.input_uncertainty.AnalysisInputUncertainty`) are propagated in the same way, as
further systematic sources. They act on the heat release, the burn angles, and the wall heat loss
only, and are normally distributed; draws that leave no positive value are repeated.

Not modelled: crank-angle encoder resolution and errors of bore, stroke, and connecting rod.
Noise is added to the pressure before the analysis; if real data are filtered, pass the
same filter as ``noise_filter`` so that its effect on the noise is reproduced.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
import math
from typing import Final, Literal, TypeAlias

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import CubicSpline

from combusta.case import EngineCase
from combusta.compare import EMISSION_INDEX_PREFIX, METRIC_SPECS, SPECIFIC_EMISSION_PREFIX, compute_cycle_metrics
from combusta.exceptions import PhysicalBoundsError
from combusta.input_uncertainty import (
    INPUT_METRICS,
    INPUT_SOURCE_LABELS,
    AnalysisInputUncertainty,
    InputSource,
    perturb_input,
    smallest_lambda_change,
    unstated_inputs_note,
)
from combusta.thermal_shock import ThermalShockImepCorrelation

FloatArray: TypeAlias = NDArray[np.float64]
Source: TypeAlias = Literal["tdc", "offset", "gain"]
BudgetSource: TypeAlias = Literal["tdc", "offset", "gain", "thermal_shock"]
NoiseFilter: TypeAlias = Callable[[FloatArray, FloatArray], FloatArray]

DEFAULT_METRICS: Final[tuple[str, ...]] = (
    "p_max", "theta_p_max", "max_prr", "imep_gross", "imep_net", "eta_indicated_gross",
    "ca10", "ca50", "ca90", "burn_duration_10_90", "q_gross",
)
"""Metrics evaluated by default."""

SOURCE_LABELS: Final[Mapping[str, str]] = {
    "tdc": "TDC phasing",
    "offset": "Pegging offset",
    "gain": "Transducer gain",
    "thermal_shock": "Thermal shock (residual)",
}
"""Systematic error sources of the pressure measurement and their display names."""

ALL_SOURCE_LABELS: Final[Mapping[str, str]] = {**SOURCE_LABELS, **INPUT_SOURCE_LABELS}
"""Display names of the errors of the pressure measurement and of the other analysis inputs."""

CORRECTION_NOT_APPLIED: Final[str] = "(not applied to the nominal values)"
"""Wording of the notes on the thermal-shock correction, replaced where the correction is applied."""

GROSS_WORK_EXPONENTS: Final[Mapping[str, int]] = {
    "imep_gross": 1, "indicated_power_gross": 1, "eta_indicated_gross": 1, "isfc_gross": -1,
}
"""Metrics proportional to a power of the gross indicated work (thermal-shock correction)."""


def depends_on_pressure(key: str, case: EngineCase) -> bool:
    """Whether metric ``key`` is computed from the cylinder pressure of ``case``."""
    if key == "wall_heat_loss":  # traced, or from a correlation that uses the pressure
        return case.trace.wall_heat_loss_j_per_deg is None
    return key not in ("ignition_timing", "combustion_efficiency") and not key.startswith(EMISSION_INDEX_PREFIX)


def gross_work_exponent(key: str) -> int | None:
    """Power of the gross indicated work in metric ``key``; ``None`` if it does not depend on it."""
    return -1 if key.startswith(SPECIFIC_EMISSION_PREFIX) else GROSS_WORK_EXPONENTS.get(key)


@dataclass(frozen=True, slots=True)
class PressureMeasurementUncertainty:
    """Standard uncertainties of the cylinder-pressure measurement.

    Parameters
    ----------
    tdc_offset_deg : float, default=0
        Crank-angle phasing (TDC) error [deg].
    pegging_offset_pa : float, default=0
        Absolute pressure referencing error [Pa].
    gain_relative : float, default=0
        Relative transducer sensitivity error [-] (0.01 = 1 %).
    noise_pa : float, default=0
        Standard deviation of uncorrelated sample-to-sample noise [Pa].
    thermal_shock : ThermalShockImepCorrelation | None, default=None
        Gross-IMEP thermal-shock correlation of the transducer, e.g.
        :data:`combusta.thermal_shock.RAI_1999_KISTLER_6125A`.
    """

    tdc_offset_deg: float = 0.0
    pegging_offset_pa: float = 0.0
    gain_relative: float = 0.0
    noise_pa: float = 0.0
    thermal_shock: ThermalShockImepCorrelation | None = None

    def __post_init__(self) -> None:
        for name in ("tdc_offset_deg", "pegging_offset_pa", "gain_relative", "noise_pa"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value >= 0.0):
                raise PhysicalBoundsError(f"{name} must be finite and >= 0, got {value}.")
        if self.gain_relative >= 0.5:
            raise PhysicalBoundsError("gain_relative must be below 0.5.")

    def systematic(self) -> dict[Source, float]:
        """Non-zero systematic standard uncertainties by source."""
        values: dict[Source, float] = {
            "tdc": self.tdc_offset_deg, "offset": self.pegging_offset_pa, "gain": self.gain_relative,
        }
        return {k: v for k, v in values.items() if v > 0.0}

    def budget_sources(self) -> list[BudgetSource]:
        """Sources with a column in the uncertainty budget."""
        sources: list[BudgetSource] = list(self.systematic())
        if self.thermal_shock is not None:
            sources.append("thermal_shock")
        return sources


def perturb_pressure(
    crank_angle_deg: FloatArray,
    pressure_pa: FloatArray,
    *,
    tdc_shift_deg: float = 0.0,
    offset_pa: float = 0.0,
    gain: float = 0.0,
    noise_pa: FloatArray | None = None,
) -> FloatArray:
    """Measured pressure $(1 + \\varepsilon_g) p(\\theta + \\delta_\\theta) + \\Delta p_0 + n$ [Pa].

    The phase shift interpolates the trace with a cubic spline (extrapolating by at most
    ``tdc_shift_deg`` at the ends).
    """
    theta = np.asarray(crank_angle_deg, dtype=np.float64)
    p = np.asarray(pressure_pa, dtype=np.float64)
    shifted = p if tdc_shift_deg == 0.0 else np.asarray(CubicSpline(theta, p)(theta + tdc_shift_deg))
    out = (1.0 + gain) * shifted + offset_pa
    if noise_pa is not None:
        out = out + np.asarray(noise_pa, dtype=np.float64)
    if np.any(out <= 0.0):
        raise PhysicalBoundsError("Perturbed pressure is not positive; the uncertainties are too large.")
    return np.asarray(out, dtype=np.float64)


@dataclass(frozen=True, slots=True)
class MetricUncertainty:
    """Measurement uncertainty of one metric (SI units).

    Attributes
    ----------
    key : str
        Metric key.
    nominal : float
        Metric of the unperturbed case.
    contributions : Mapping[str, float]
        $|c_i u_i|$ per systematic source.
    u_linear : float
        Root-sum-square of the contributions.
    mc_mean, mc_std, mc_std_se : float
        Monte Carlo mean, standard deviation, and the standard error of the standard
        deviation (``nan`` without Monte Carlo trials).
    mc_valid : int
        Number of trials in which the metric was defined.
    signed_contributions : Mapping[str, float]
        $c_i u_i$ per systematic source with the sign of the sensitivity, needed when an
        error is shared by several cases.
    mc_samples : FloatArray
        Metric of every Monte Carlo trial (``nan`` where it is undefined). Entry $j$ of all
        metrics belongs to the same trial, so the samples keep the correlation of the metrics.
    """

    key: str
    nominal: float
    contributions: Mapping[str, float]
    u_linear: float
    mc_mean: float
    mc_std: float
    mc_std_se: float
    mc_valid: int
    signed_contributions: Mapping[str, float] = field(default_factory=dict)
    mc_samples: FloatArray = field(default_factory=lambda: np.empty(0), repr=False, compare=False)

    @property
    def standard_uncertainty(self) -> float:
        """Monte Carlo standard deviation if available, else the linear estimate."""
        return self.mc_std if math.isfinite(self.mc_std) else self.u_linear


@dataclass(frozen=True, slots=True)
class MeasurementUncertaintyResult:
    """Uncertainty of the cycle metrics of one case due to pressure-measurement errors.

    Attributes
    ----------
    case_name : str
        Analyzed case.
    inputs : PressureMeasurementUncertainty
        Standard uncertainties of the error sources.
    metrics : Mapping[str, MetricUncertainty]
        Result per metric key.
    n_samples : int
        Monte Carlo trials (0 = linear propagation only).
    seed : int | None
        Random seed of the Monte Carlo trials.
    notes : tuple[str, ...]
        Assumptions applied (e.g. temperature reconstruction).
    corrections : Mapping[str, float]
        Thermal-shock correction to add to the nominal metric [SI]; empty without a
        thermal-shock correlation.
    analysis_inputs : AnalysisInputUncertainty | None
        Standard uncertainties of the other inputs of the heat-release analysis, if propagated.
    """

    case_name: str
    inputs: PressureMeasurementUncertainty
    metrics: Mapping[str, MetricUncertainty]
    n_samples: int
    seed: int | None
    notes: tuple[str, ...] = ()
    corrections: Mapping[str, float] = field(default_factory=dict)
    analysis_inputs: AnalysisInputUncertainty | None = None

    def sources(self) -> list[str]:
        """Sources with a column in the uncertainty budget."""
        stated = {} if self.analysis_inputs is None else self.analysis_inputs.stated()
        return [*self.inputs.budget_sources(), *stated]

    def uncertainties(self) -> dict[str, float]:
        """Standard uncertainty per metric [SI], e.g. as ``u_D`` for :func:`combusta.vv.validate`."""
        return {k: m.standard_uncertainty for k, m in self.metrics.items()
                if math.isfinite(m.standard_uncertainty)}

    def to_markdown(self, *, digits: int = 3) -> str:
        """Uncertainty budget in display units."""
        sources = self.sources()
        header = ["Metric", "Unit", "Nominal"]
        if self.corrections:
            header += ["Thermal-shock correction"]
        header += [ALL_SOURCE_LABELS[s] for s in sources] + ["u (linear)"]
        if self.n_samples:
            header += [f"u (Monte Carlo, M = {self.n_samples})"]
        lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
        for key, m in self.metrics.items():
            spec = METRIC_SPECS.get(key)
            unit, factor = (spec.display_unit, spec.si_to_display) if spec else ("", 1.0)

            def fmt(v: float) -> str:
                return "–" if not math.isfinite(v) else f"{v * factor:.{digits}g}"

            cells = [spec.label if spec else key, unit, fmt(m.nominal)]
            if self.corrections:
                corr = self.corrections.get(key)
                cells.append("–" if corr is None else f"{corr * factor:+.{digits}g}")
            cells += [fmt(m.contributions.get(s, math.nan)) for s in sources] + [fmt(m.u_linear)]
            if self.n_samples:
                cells.append("–" if not math.isfinite(m.mc_std)
                             else f"{m.mc_std * factor:.{digits}g} ± {m.mc_std_se * factor:.1g}")
            lines.append("| " + " | ".join(cells) + " |")
        return "\n".join(lines)

    def to_dataframe(self):  # noqa: ANN201 - pandas imported at call time
        """Tidy ``pandas.DataFrame`` with one row per metric."""
        import pandas as pd

        rows = []
        for key, m in self.metrics.items():
            row: dict[str, object] = {"metric": key, "nominal_si": m.nominal, "u_linear_si": m.u_linear,
                                      "mc_mean_si": m.mc_mean, "mc_std_si": m.mc_std,
                                      "mc_std_se_si": m.mc_std_se, "mc_valid": m.mc_valid}
            row.update({f"contribution_{s}_si": v for s, v in m.contributions.items()})
            if self.corrections:
                row["thermal_shock_correction_si"] = self.corrections.get(key, math.nan)
            rows.append(row)
        return pd.DataFrame(rows)


def _perturbed_case(case: EngineCase, pressure: FloatArray, drop_temperature: bool) -> EngineCase:
    trace = replace(case.trace, pressure_pa=pressure,
                    temperature_k=None if drop_temperature else case.trace.temperature_k)
    return replace(case, trace=trace)


def _evaluate(case: EngineCase, keys: Sequence[str], metric_kwargs: Mapping[str, object]) -> dict[str, float]:
    values = compute_cycle_metrics(case, **metric_kwargs).values  # type: ignore[arg-type]
    return {k: float(values.get(k, math.nan)) for k in keys}


def _draw_inputs(case: EngineCase, inputs: Mapping[InputSource, float], rng: np.random.Generator) -> EngineCase:
    """``case`` with one normally distributed error of every input; draws that are not physical are repeated."""
    for source, u in inputs.items():
        lowest = smallest_lambda_change(case) if source == "lambda_air" else -math.inf
        while True:
            try:
                case = perturb_input(case, source, max(float(rng.normal(0.0, u)), lowest))
                break
            except PhysicalBoundsError:
                continue
    return case


def pressure_measurement_uncertainty(
    case: EngineCase,
    inputs: PressureMeasurementUncertainty,
    *,
    n_samples: int = 500,
    seed: int | None = 0,
    metrics: Sequence[str] = DEFAULT_METRICS,
    noise_filter: NoiseFilter | None = None,
    analysis_inputs: AnalysisInputUncertainty | None = None,
    **metric_kwargs: object,
) -> MeasurementUncertaintyResult:
    """Propagate errors of the pressure and of the other analysis inputs into the metrics of ``case``.

    Parameters
    ----------
    case : EngineCase
        Case whose trace is the measured pressure.
    inputs : PressureMeasurementUncertainty
        Standard uncertainties of the error sources.
    n_samples : int, default=500
        Monte Carlo trials; 0 skips the Monte Carlo propagation.
    seed : int | None, default=0
        Random seed (``None`` for a non-reproducible run).
    metrics : Sequence[str]
        Metric keys to evaluate.
    noise_filter : callable, optional
        ``f(theta, p) -> p`` applied to every perturbed trace (and to the nominal one),
        e.g. the zero-phase filter used for the real data.
    analysis_inputs : AnalysisInputUncertainty | None
        Standard uncertainties of compression ratio, wall heat loss, wall temperature, trapped
        mass, and air-excess ratio.
    **metric_kwargs
        Forwarded to :func:`combusta.compare.compute_cycle_metrics`.

    Notes
    -----
    A traced gas temperature cannot follow a perturbed pressure or volume. When the operating
    point has a trapped mass, the temperature is dropped and reconstructed from the
    perturbed pressure; otherwise the traced temperature is kept, which understates the
    effect of the pressure errors on the gas properties (stated in ``notes``).

    With ``inputs.thermal_shock``, the correction is evaluated at the nominal peak
    pressure and engine speed and reported in ``corrections``; it is not applied to
    ``nominal``. The residual enters every metric $y \\propto W_\\mathrm{gross}^e$ as
    $y\\,(1 + r)^e$ with $r$ rectangular on $\\pm(r_\\mathrm{high} - r_\\mathrm{low})/2$.
    """
    if n_samples < 0:
        raise ValueError("n_samples must be >= 0.")
    if n_samples == 1:
        raise ValueError("n_samples must be 0 or at least 2.")
    systematic = inputs.systematic()
    shock = inputs.thermal_shock
    trace_perturbed = bool(systematic) or inputs.noise_pa > 0.0
    stated = {} if analysis_inputs is None else analysis_inputs.stated()
    if analysis_inputs is not None:
        analysis_inputs.check(case)
    if not trace_perturbed and shock is None and not stated:
        raise ValueError("All standard uncertainties are zero; nothing to propagate.")
    if inputs.noise_pa > 0.0 and n_samples == 0:
        raise ValueError("Noise is propagated by Monte Carlo only; set n_samples >= 2.")

    theta = case.trace.crank_angle_deg
    p_nominal = case.trace.pressure_pa
    eval_keys = list(metrics) if shock is None else list(dict.fromkeys([*metrics, "imep_gross", "p_max"]))
    notes: list[str] = []
    drop_temperature = case.trace.temperature_k is not None and case.operating_point.trapped_mass_kg is not None
    if drop_temperature:
        notes.append("Traced temperature replaced by the ideal-gas reconstruction from the perturbed inputs.")
    elif case.trace.temperature_k is not None:
        notes.append("Traced temperature kept (no trapped mass); gas-property effects of the errors are "
                     "not propagated.")
    if noise_filter is not None:
        notes.append("Noise filter applied to every trace, including the nominal one.")

    def run(tdc: float = 0.0, offset: float = 0.0, gain: float = 0.0,
            noise: FloatArray | None = None, varied: EngineCase = case) -> dict[str, float]:
        p = perturb_pressure(theta, p_nominal, tdc_shift_deg=tdc, offset_pa=offset, gain=gain, noise_pa=noise)
        if noise_filter is not None:
            p = np.asarray(noise_filter(theta, p), dtype=np.float64)
        return _evaluate(_perturbed_case(varied, p, drop_temperature), eval_keys, metric_kwargs)

    nominal = run()
    signed: dict[str, dict[str, float]] = {k: {} for k in metrics}
    corrections: dict[str, float] = {}
    shock_keys = {k: e for k in metrics if (e := gross_work_exponent(k)) is not None}
    half_width = 0.0
    if shock is not None:
        imep, p_max, rpm = nominal["imep_gross"], nominal["p_max"], case.operating_point.rpm
        if not (math.isfinite(imep) and imep > 0.0):
            raise ValueError("Thermal-shock correction needs a positive gross IMEP.")
        relative = shock.correction_pa(p_max, rpm) / imep
        u_r = shock.residual_standard_uncertainty
        half_width = (shock.residual_high - shock.residual_low) / 2.0
        for k, e in shock_keys.items():
            if math.isfinite(nominal[k]):
                corrections[k] = nominal[k] * ((1.0 + relative) ** e - 1.0)
                signed[k]["thermal_shock"] = e * nominal[k] * u_r
        notes.append(f"Thermal shock: {shock.name}; gross IMEP correction {relative * 100:+.2g} % "
                     f"{CORRECTION_NOT_APPLIED}, residual u = {u_r * 100:.2g} % of the gross-work "
                     "metrics. Net IMEP, heat release, burn angles, and peak pressure are not corrected.")
        notes.append(f"Thermal-shock correlation valid for: {shock.validity}.")
        reasons = shock.out_of_range(p_max, rpm)
        if reasons:
            notes.append("Thermal-shock correlation extrapolated: " + "; ".join(reasons) + ".")
    def run_source(source: Source, value: float) -> dict[str, float]:
        if source == "tdc":
            return run(tdc=value)
        if source == "offset":
            return run(offset=value)
        return run(gain=value)

    for source, u in systematic.items():
        plus = run_source(source, u)
        minus = run_source(source, -u)
        for k in metrics:
            signed[k][source] = (plus[k] - minus[k]) / 2.0

    input_keys = [k for k in metrics if k in INPUT_METRICS and k not in case.scalars]
    for name, u in stated.items():
        if u == 0.0:
            for k in input_keys:
                signed[k][name] = 0.0 if math.isfinite(nominal[k]) else math.nan
            continue
        below = max(-u, smallest_lambda_change(case)) if name == "lambda_air" else -u
        plus, minus = (run(varied=perturb_input(case, name, change)) for change in (u, below))
        for k in input_keys:
            signed[k][name] = (plus[k] - minus[k]) * u / (u - below)
        if name == "lambda_air" and case.operating_point.trapped_mass_flow_ratio is not None:
            notes.append("Air-excess ratio: the trapped mass was computed from the flows and changes with it.")
        if below > -u:
            notes.append("Air-excess ratio: rich mixtures of this fuel are not supported, so the sensitivity comes from "
                         "lambda >= 1, and Monte Carlo draws below 1 are evaluated at 1.")
    drawn = {name: u for name, u in stated.items() if u > 0.0}

    samples: dict[str, list[float]] = {k: [] for k in metrics}
    if n_samples:
        rng = np.random.default_rng(seed)
        for _ in range(n_samples):
            if trace_perturbed or drawn:
                noise = rng.normal(0.0, inputs.noise_pa, theta.size) if inputs.noise_pa > 0.0 else None
                values = run(
                    tdc=float(rng.normal(0.0, inputs.tdc_offset_deg)) if inputs.tdc_offset_deg else 0.0,
                    offset=float(rng.normal(0.0, inputs.pegging_offset_pa)) if inputs.pegging_offset_pa else 0.0,
                    gain=float(rng.normal(0.0, inputs.gain_relative)) if inputs.gain_relative else 0.0,
                    noise=noise,
                    varied=_draw_inputs(case, drawn, rng),
                )
            else:
                values = dict(nominal)
            if shock is not None:
                r = float(rng.uniform(-half_width, half_width))
                for k, e in shock_keys.items():
                    values[k] *= (1.0 + r) ** e
            for k in metrics:
                samples[k].append(values[k])

    result: dict[str, MetricUncertainty] = {}
    for k in metrics:
        contrib = {s: abs(v) for s, v in signed[k].items()}
        u_lin = math.sqrt(sum(v**2 for v in contrib.values())) if contrib else math.nan
        arr = np.array(samples[k], dtype=np.float64)
        valid = arr[np.isfinite(arr)]
        if valid.size >= 2 and (contrib or trace_perturbed):
            std = float(np.std(valid, ddof=1))
            mean = float(np.mean(valid))
            se = std / math.sqrt(2.0 * (valid.size - 1))
        else:
            std = mean = se = math.nan
        result[k] = MetricUncertainty(
            key=k, nominal=nominal[k], contributions=contrib, u_linear=u_lin,
            mc_mean=mean, mc_std=std, mc_std_se=se, mc_valid=valid.size, signed_contributions=signed[k],
            mc_samples=arr,
        )
    return MeasurementUncertaintyResult(
        case_name=case.name, inputs=inputs, metrics=result, n_samples=n_samples, seed=seed, notes=tuple(notes),
        corrections=corrections, analysis_inputs=analysis_inputs,
    )


@dataclass(frozen=True, slots=True)
class MeasurementContributions:
    """Measurement errors of one case, resolved by source, for the comparisons.

    Used by :func:`combusta.compare.compare_cases` and :func:`combusta.sweep.compare_matched`.

    Attributes
    ----------
    case_name : str
        Analyzed case.
    inputs : PressureMeasurementUncertainty
        Standard uncertainties of the error sources.
    values : Mapping[str, Mapping[str, float]]
        Per metric and source the standard uncertainty with the sign of the sensitivity
        [SI]. The source ``"noise"`` is a Monte Carlo standard deviation and has no sign.
        Metrics on which none of the stated errors acts are left out; an effect of 0 is kept.
    notes : tuple[str, ...]
        Assumptions applied.
    undefined : tuple[str, ...]
        Metrics left out of ``values`` because a perturbed trace does not define them. Their
        measurement uncertainty is unknown, not zero.
    noise_deviations : Mapping[str, FloatArray]
        Deviation of the metrics from their undisturbed value [SI] per noise trial; entry $j$
        of all metrics belongs to the same trial.
    analysis_inputs : AnalysisInputUncertainty | None
        Standard uncertainties of the other inputs of the heat-release analysis, if stated.
    """

    case_name: str
    inputs: PressureMeasurementUncertainty
    values: Mapping[str, Mapping[str, float]]
    notes: tuple[str, ...] = ()
    undefined: tuple[str, ...] = ()
    noise_deviations: Mapping[str, FloatArray] = field(default_factory=dict, repr=False, compare=False)
    analysis_inputs: AnalysisInputUncertainty | None = None


def measurement_contributions(
    case: EngineCase,
    inputs: PressureMeasurementUncertainty | None = None,
    *,
    analysis_inputs: AnalysisInputUncertainty | None = None,
    noise_samples: int = 200,
    seed: int | None = 0,
    **metric_kwargs: object,
) -> MeasurementContributions:
    """Standard uncertainty of every metric of ``case``, resolved by error source.

    The systematic sources, those of the pressure (``inputs``) and those of the other analysis
    inputs, are propagated linearly (two analyses each), noise alone by ``noise_samples`` Monte
    Carlo trials. Keeping the sources apart allows a comparison to treat an error that two cases
    share, such as the gain of one transducer or the compression ratio of one engine, as the same
    error in both. ``metric_kwargs`` are the settings of
    :func:`combusta.compare.compute_cycle_metrics` and must be those of the comparison.

    Without ``inputs``, only the metrics that depend on the analysis inputs get an uncertainty.
    """
    pressure = PressureMeasurementUncertainty() if inputs is None else inputs
    values = compute_cycle_metrics(case, **metric_kwargs).values  # type: ignore[arg-type]
    known = [k for k, v in values.items() if k not in case.scalars and math.isfinite(v)]
    keys = [k for k in known if depends_on_pressure(k, case)]
    varied = [k for k in known if k in INPUT_METRICS]
    sources: dict[str, dict[str, float]] = {k: {} for k in known}
    notes: list[str] = []
    deviations: dict[str, FloatArray] = {}

    def add(result: MeasurementUncertaintyResult) -> None:
        notes.extend(n for n in result.notes if n not in notes)
        for k, metric in result.metrics.items():
            sources[k].update(metric.signed_contributions)

    if pressure.budget_sources():
        add(pressure_measurement_uncertainty(case, replace(pressure, noise_pa=0.0), n_samples=0, metrics=keys,
                                             **metric_kwargs))  # type: ignore[arg-type]
    if analysis_inputs is not None and analysis_inputs.stated():
        add(pressure_measurement_uncertainty(case, PressureMeasurementUncertainty(), n_samples=0, metrics=varied,
                                             analysis_inputs=analysis_inputs, **metric_kwargs))  # type: ignore[arg-type]
    if pressure.noise_pa > 0.0:
        noise = pressure_measurement_uncertainty(case, PressureMeasurementUncertainty(noise_pa=pressure.noise_pa),
                                                 n_samples=noise_samples, seed=seed, metrics=keys,
                                                 **metric_kwargs)  # type: ignore[arg-type]
        notes += [n for n in noise.notes if n not in notes]
        notes.append(f"Noise propagated by {noise_samples} Monte Carlo trials without a filter.")
        for k in keys:
            sources[k]["noise"] = noise.metrics[k].mc_std
            deviations[k] = noise.metrics[k].mc_samples - noise.metrics[k].nominal
    if inputs is None:
        notes.append("No uncertainty of the pressure measurement stated ([measurement]); it is not part of the result.")
    unstated = unstated_inputs_note(case, analysis_inputs)
    if unstated is not None:
        notes.append(unstated)
    undefined = [k for k, s in sources.items() if not all(math.isfinite(v) for v in s.values())]
    if undefined:
        notes.append(f"Not defined for every perturbed input, no measurement uncertainty given: {', '.join(undefined)}.")
    return MeasurementContributions(
        case_name=case.name, inputs=pressure, notes=tuple(notes), analysis_inputs=analysis_inputs,
        values={k: s for k, s in sources.items() if k not in undefined and s},
        undefined=tuple(undefined),
        noise_deviations={k: d for k, d in deviations.items() if k not in undefined},
    )
