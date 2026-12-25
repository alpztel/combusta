"""Calibration of the wall heat loss from the fuel energy, with its uncertainty.

The published constants of the Woschni and Hohenberg correlations were fitted to other
engines, so the heat-transfer sub-model of a one-zone analysis is calibrated for the engine
at hand (Cheung & Heywood, 1993). The condition used here is the First Law of the closed
cycle: the gross heat release equals the fuel energy that was converted. The factor $C_i$
of operating point $i$ solves

$$Q_{g,i}(C_i) = \\eta_{c,i}\\, m_{f,i}\\, Q_\\mathrm{LHV} = \\eta_{c,i} E_i ,$$

where $Q_{g,i}(C)$ is the metric ``q_gross`` of :func:`combusta.compare.compute_cycle_metrics`
with the correlation multiplied by $C$, and $\\eta_c$ is the combustion efficiency from the
exhaust gas.

**Several points.** One common factor $C$ minimizes the sum of the squared energy residuals
$r_i(C) = \\eta_{c,i} - Q_{g,i}(C)/E_i$. With the sensitivity
$s_i = E_i^{-1}\\, \\partial Q_{g,i}/\\partial C$, $Q_{g,i}$ is almost linear in $C$, and

$$C = \\sum_i w_i C_i, \\qquad w_i = s_i^2 / \\textstyle\\sum_j s_j^2 .$$

Points at which the wall loss is a large part of the fuel energy therefore count most.

**Uncertainty** (JCGM 100:2008, Sec. 5). An input error that changes the converted fuel
energy by $\\delta_E$ and the heat release at a fixed factor by $\\delta_Q$ changes the factor by
$c = (\\delta_E - \\delta_Q) / (\\partial Q_g / \\partial C)$; $\\delta_Q$ is a central difference.
An error of the fuel mass has both parts if the trapped mass was computed from the flows, and only
the first if it was stated.
For the common factor,

$$u^2(C) = \\sum_{k\\,\\mathrm{shared}} \\Big(\\sum_i w_i c_{i,k}\\Big)^2
  + \\sum_{k\\,\\mathrm{independent}} \\sum_i (w_i c_{i,k})^2 .$$

A shared source is one error that acts on all points, such as the gain of one transducer. It
does not average out, so all sources are shared by default. The weights are treated as
constants.

The fit also absorbs the common part of the input errors, so a residual $r_i = s_i (C_i - C)$ is
better known than the balance of its point:

$$u^2(r_i) = s_i^2 \\Big[\\sum_{k\\,\\mathrm{shared}} \\Big(c_{i,k} - \\sum_j w_j c_{j,k}\\Big)^2
  + \\sum_{k\\,\\mathrm{independent}} \\sum_j \\big((\\delta_{ij} - w_j)\\, c_{j,k}\\big)^2\\Big] .$$

Terms proportional to the residual itself (from changes of $w_i$ and $s_i$) are left out. A
residual well above this value shows that one factor does not describe the points. Comparing it
with the uncertainty of the balance instead would hide a trend of the factor with the load.

The compression line of every case is checked against its compression ratio
(:func:`combusta.compression.check_compression_line`), which finds large errors only.

The fit assigns *every* missing joule to the wall. Blow-by, crevices, a wrong compression
ratio, or a wrong combustion loss change the factor and are not visible in it; none of them is
part of the stated uncertainty. Calibrated on the compression stroke, simple correlations did not
cover a whole engine map with one set of constants (Le Guen et al., 2018), so the scatter of the single factors is reported next
to the uncertainty from the inputs, and the result carries the load range of its data.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cache
import math
from typing import Final, Literal, TypeAlias

import numpy as np
from scipy.optimize import brentq

from combusta.case import EngineCase
from combusta.compare import DEFAULT_COMBUSTION_WINDOW_DEG, compute_cycle_metrics
from combusta.compression import check_compression_line
from combusta.exceptions import PhysicalBoundsError
from combusta.measurement import PressureMeasurementUncertainty, pressure_measurement_uncertainty
from combusta.thermo.heat_transfer import WallHeatTransfer

CalibrationSource: TypeAlias = Literal[
    "fuel_mass", "combustion_efficiency", "trapped_mass", "offset", "gain", "tdc", "wall_temperature"]

CALIBRATION_SOURCES: Final[Mapping[str, str]] = {
    "fuel_mass": "Fuel mass",
    "combustion_efficiency": "Combustion efficiency",
    "trapped_mass": "Trapped mass",
    "offset": "Pressure level",
    "gain": "Transducer gain",
    "tdc": "TDC phasing",
    "wall_temperature": "Wall temperature",
}
"""Error sources of a calibration and their labels."""

PLAUSIBLE_MULTIPLIER_RANGE: Final[tuple[float, float]] = (0.5, 2.0)
"""Range outside which a factor is reported as implausible and not applied by default [-].

A Combusta heuristic, not a literature criterion: a factor of two in either direction."""

MAX_MULTIPLIER: Final[float] = 16.0
"""Largest factor the search for the closed energy balance tries [-] (heuristic)."""

RESIDUAL_COVERAGE_FACTOR: Final[float] = 2.0
"""A residual above this multiple of its standard uncertainty is reported [-]."""

_SENSITIVITY_STEP: Final[float] = 0.05


@dataclass(frozen=True, slots=True)
class CalibrationUncertainty:
    """Standard uncertainties of the inputs of a calibration point; 0 means *not stated*.

    Parameters
    ----------
    fuel_mass_relative : float, default=0
        Relative uncertainty of the fuel mass per cycle [-] (0.01 = 1 %).
    trapped_mass_relative : float, default=0
        Relative uncertainty of the trapped mass [-]; for a mass from the flows, without the part
        that comes from the fuel mass.
    combustion_efficiency : float, default=0
        Absolute uncertainty of the combustion efficiency [-].
    wall_temperature_k : float, default=0
        Uncertainty of the wall temperature [K].
    pressure : PressureMeasurementUncertainty
        TDC phasing, pressure level, and gain. Sample noise and thermal shock are not
        propagated into the factor.
    """

    fuel_mass_relative: float = 0.0
    trapped_mass_relative: float = 0.0
    combustion_efficiency: float = 0.0
    wall_temperature_k: float = 0.0
    pressure: PressureMeasurementUncertainty = field(default_factory=PressureMeasurementUncertainty)

    def __post_init__(self) -> None:
        for name in ("fuel_mass_relative", "trapped_mass_relative", "combustion_efficiency", "wall_temperature_k"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value >= 0.0):
                raise PhysicalBoundsError(f"{name} must be finite and >= 0, got {value}.")
        for name in ("fuel_mass_relative", "trapped_mass_relative", "combustion_efficiency"):
            value = getattr(self, name)
            if value >= 0.5:
                raise PhysicalBoundsError(f"{name} is a standard uncertainty and must be below 0.5, got {value}.")


@dataclass(frozen=True, slots=True)
class CalibrationPoint:
    """Energy balance of one operating point (energies as fractions of the fuel energy).

    Attributes
    ----------
    case_name, fuel_name : str
        Case and fuel.
    rpm, imep_gross_pa : float
        Engine speed [rev/min] and gross IMEP [Pa].
    lambda_air : float | None
        Air-excess ratio [-].
    fuel_energy_j : float
        Fuel energy per cycle $E$ [J].
    combustion_efficiency : float
        $\\eta_c$ [-].
    released_without_loss : float
        $Q_g / E$ if no wall loss is considered [-].
    wall_loss : float
        Wall loss of the whole closed cycle with the factor of this point [-].
    multiplier : float
        Factor $C_i$ that closes the balance of this point [-].
    contributions : Mapping[str, float]
        Change of the factor per standard uncertainty of each stated source, with sign [-].
    sensitivity : float
        $s_i = E^{-1} \\partial Q_g / \\partial C$ [-].
    weight : float
        $w_i$ in the common factor [-].
    residual : float
        $r_i = \\eta_c - Q_g(C) / E$ with the common factor [-]; positive if energy is missing.
    residual_uncertainty : float
        Standard uncertainty of the residual after the fit [-]; ``nan`` for a single point or
        without stated uncertainties.
    """

    case_name: str
    fuel_name: str
    rpm: float
    imep_gross_pa: float
    lambda_air: float | None
    fuel_energy_j: float
    combustion_efficiency: float
    released_without_loss: float
    wall_loss: float
    multiplier: float
    contributions: Mapping[str, float]
    sensitivity: float
    weight: float
    residual: float
    residual_uncertainty: float

    @property
    def standard_uncertainty(self) -> float:
        """Standard uncertainty of ``multiplier`` from the stated inputs; ``nan`` if none is stated."""
        return math.hypot(*self.contributions.values()) if self.contributions else math.nan


@dataclass(frozen=True, slots=True)
class WallHeatTransferCalibration:
    """Factor on a wall heat-transfer correlation, fitted to the fuel energy.

    Attributes
    ----------
    multiplier : float
        Common factor $C$ on the published correlation [-].
    standard_uncertainty : float
        $u(C)$ from the stated input uncertainties [-]; ``nan`` if none is stated.
    scatter : float
        Sample standard deviation of the single factors [-]; ``nan`` for one point.
    points : tuple[CalibrationPoint, ...]
        Balance and residual of every point.
    shared_errors : tuple[str, ...]
        Sources treated as one error common to all points.
    origin : str
        Data, load range, and uncertainty of the fit in one phrase.
    warnings : tuple[str, ...]
        Findings that speak against using the factor.
    notes : tuple[str, ...]
        Assumptions and what the uncertainty leaves out.
    """

    multiplier: float
    standard_uncertainty: float
    scatter: float
    points: tuple[CalibrationPoint, ...]
    shared_errors: tuple[str, ...]
    origin: str
    warnings: tuple[str, ...]
    notes: tuple[str, ...]
    _settings: WallHeatTransfer = field(repr=False)

    @property
    def is_plausible(self) -> bool:
        """Whether the common factor lies in :data:`PLAUSIBLE_MULTIPLIER_RANGE`."""
        return _plausible(self.multiplier)

    def wall_heat_transfer(self, *, accept_implausible: bool = False) -> WallHeatTransfer:
        """The calibrated correlation, for :class:`combusta.case.EngineCase`.

        Raises
        ------
        PhysicalBoundsError
            The factor is implausible and ``accept_implausible`` is false.
        """
        if not (self.is_plausible or accept_implausible):
            raise PhysicalBoundsError(
                f"The factor {self.multiplier:.3g} lies outside the plausible range {_range_text()} and is not applied. "
                "Check the inputs of the energy balance, or accept it explicitly.")
        return replace(self._settings, multiplier=self.multiplier, origin=self.origin)

    def to_markdown(self) -> str:
        """Table of the points."""
        header = ["Case", "Gross IMEP [bar]", "Speed [rpm]", "Combustion efficiency [%]", "Released without loss [%]",
                  "Wall loss [%]", "Factor", "u (factor)", "Weight", "Residual [% of fuel energy]", "u (residual) [%]"]
        lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
        for p in self.points:
            lines.append("| " + " | ".join([
                p.case_name, f"{p.imep_gross_pa * 1e-5:.3g}", f"{p.rpm:g}", f"{100 * p.combustion_efficiency:.2f}",
                f"{100 * p.released_without_loss:.2f}", f"{100 * p.wall_loss:.2f}", f"{p.multiplier:.3f}",
                _number(p.standard_uncertainty, ".3f"), f"{p.weight:.2f}", f"{round(100 * p.residual, 2) + 0.0:+.2f}",
                _number(100 * p.residual_uncertainty, ".2f")]) + " |")
        return "\n".join(lines)

    def to_dataframe(self):  # noqa: ANN201 - pandas imported at call time
        """``pandas.DataFrame`` with one row per point (SI units, fractions of the fuel energy)."""
        import pandas as pd

        return pd.DataFrame([{
            "case": p.case_name, "fuel": p.fuel_name, "rpm": p.rpm, "lambda_air": p.lambda_air,
            "imep_gross_pa": p.imep_gross_pa, "fuel_energy_j": p.fuel_energy_j,
            "combustion_efficiency": p.combustion_efficiency, "released_without_loss": p.released_without_loss,
            "wall_loss": p.wall_loss, "multiplier": p.multiplier, "u_multiplier": p.standard_uncertainty,
            **{f"contribution_{k}": v for k, v in p.contributions.items()},
            "sensitivity": p.sensitivity, "weight": p.weight, "residual": p.residual,
            "u_residual": p.residual_uncertainty, "common_multiplier": self.multiplier,
        } for p in self.points])


def _plausible(multiplier: float) -> bool:
    return PLAUSIBLE_MULTIPLIER_RANGE[0] <= multiplier <= PLAUSIBLE_MULTIPLIER_RANGE[1]


def _range_text() -> str:
    return f"{PLAUSIBLE_MULTIPLIER_RANGE[0]:g} to {PLAUSIBLE_MULTIPLIER_RANGE[1]:g}"


def _number(value: float, spec: str) -> str:
    return format(value, spec) if math.isfinite(value) else "–"


def _span(values: Sequence[float], unit: str, digits: int = 3) -> str:
    low, high = f"{min(values):.{digits}g}", f"{max(values):.{digits}g}"
    return f"{low} {unit}" if low == high else f"{low} to {high} {unit}"


def _uncalibrated(model: WallHeatTransfer) -> WallHeatTransfer:
    return replace(model, multiplier=1.0, origin=None)


def _common_model(cases: Sequence[EngineCase]) -> WallHeatTransfer:
    """The correlation of the cases, which must agree up to the factor."""
    models = []
    for case in cases:
        if case.wall_heat_transfer is None:
            raise ValueError(f"{case.name}: no wall heat-transfer correlation given (model or [wall_heat_transfer]).")
        models.append(_uncalibrated(case.wall_heat_transfer))
    if any(m != models[0] for m in models):
        raise ValueError("The cases use different wall heat-transfer correlations or settings; one factor needs one correlation.")
    return models[0]


def _check_case(case: EngineCase) -> None:
    """Refuse a case whose energy balance cannot be formed."""
    if case.trace.wall_heat_loss_j_per_deg is not None:
        raise ValueError(f"{case.name}: the trace has a wall heat loss, which takes precedence over a correlation. "
                         "Remove it to calibrate a correlation.")
    if case.operating_point.wall_temperature_k is None:
        raise ValueError(f"{case.name}: wall_temperature_k is required.")
    if case.operating_point.fuel_mass_per_cycle_kg is None:
        raise ValueError(f"{case.name}: fuel_mass_per_cycle_kg is required.")


def _calibrate_point(
    case: EngineCase, model: WallHeatTransfer, inputs: CalibrationUncertainty, settings: Mapping[str, object],
) -> tuple[CalibrationPoint, Callable[[float], float]]:
    """Balance of one point (weight and residual still open) and its $Q_g(C)/E$."""
    _check_case(case)
    energy = case.operating_point.fuel_energy_per_cycle_j

    def metrics(factor: float, varied: EngineCase = case) -> Mapping[str, float]:
        chosen = replace(model, multiplier=factor) if factor > 0.0 else None
        return compute_cycle_metrics(replace(varied, wall_heat_transfer=chosen), **settings).values  # type: ignore[arg-type]

    @cache
    def released(factor: float) -> float:
        return metrics(factor)["q_gross"] / energy

    without = metrics(0.0)
    efficiency = without.get("combustion_efficiency", math.nan)
    if not math.isfinite(efficiency):
        raise ValueError(f"{case.name}: the combustion efficiency is unknown. Give the emissions of unburned species, or the "
                         "case scalar 'combustion_efficiency' (a fraction).")
    if not 0.0 < efficiency <= 1.0:
        raise PhysicalBoundsError(f"{case.name}: combustion_efficiency must lie in (0, 1], got {efficiency:g}.")
    bare = without["q_gross"] / energy
    if bare >= efficiency:
        raise PhysicalBoundsError(
            f"{case.name}: the heat release without a wall loss is already {100 * bare:.1f} % of the fuel energy, but only "
            f"{100 * efficiency:.1f} % was converted. No positive wall loss closes the balance; check the fuel mass, the "
            "combustion efficiency, the pressure, and the compression ratio.")
    upper = 1.0
    while released(upper) < efficiency:
        upper *= 2.0
        if upper > MAX_MULTIPLIER:
            raise PhysicalBoundsError(f"{case.name}: no factor up to {MAX_MULTIPLIER:g} closes the energy balance; check the inputs.")
    factor = float(brentq(lambda c: (released(c) if c > 0.0 else bare) - efficiency, 0.0, upper, xtol=1e-6, rtol=1e-9))

    step = _SENSITIVITY_STEP * factor
    slope = (released(factor + step) - released(factor - step)) / (2.0 * step)

    def heat_release_change(varied: Callable[[float], EngineCase]) -> float:
        return (metrics(factor, varied(1.0))["q_gross"] - metrics(factor, varied(-1.0))["q_gross"]) / (2.0 * energy)

    op = case.operating_point
    changes: dict[str, float] = {}  # of eta_c E - Q_g(C), as a fraction of E
    if inputs.fuel_mass_relative > 0.0:
        changes["fuel_mass"] = efficiency * inputs.fuel_mass_relative
        if op.trapped_mass_flow_ratio is not None:  # the trapped mass follows the fuel mass
            fuel = op.fuel_mass_per_cycle_kg
            assert fuel is not None
            changes["fuel_mass"] -= heat_release_change(lambda sign: replace(
                case, operating_point=op.with_inputs(fuel_mass_per_cycle_kg=fuel * (1.0 + sign * inputs.fuel_mass_relative))))
    if inputs.combustion_efficiency > 0.0:
        changes["combustion_efficiency"] = inputs.combustion_efficiency
    trapped = op.trapped_mass_kg
    # With a traced temperature, the trapped mass only sets the mass of directly injected fuel.
    if inputs.trapped_mass_relative > 0.0 and trapped is not None and (
            case.trace.temperature_k is None or op.direct_injection is not None):
        changes["trapped_mass"] = -heat_release_change(lambda sign: replace(
            case, operating_point=op.with_inputs(trapped_mass_kg=trapped * (1.0 + sign * inputs.trapped_mass_relative))))
    pressure = replace(inputs.pressure, noise_pa=0.0, thermal_shock=None)
    if pressure.systematic():
        fitted_case = replace(case, wall_heat_transfer=replace(model, multiplier=factor))
        budget = pressure_measurement_uncertainty(fitted_case, pressure, n_samples=0, metrics=("q_gross",), **settings)  # type: ignore[arg-type]
        changes.update({k: -v / energy for k, v in budget.metrics["q_gross"].signed_contributions.items()})
    wall = op.wall_temperature_k
    if inputs.wall_temperature_k > 0.0 and wall is not None:
        changes["wall_temperature"] = -heat_release_change(lambda sign: replace(
            case, operating_point=op.with_inputs(wall_temperature_k=wall + sign * inputs.wall_temperature_k)))

    fitted = metrics(factor)
    return CalibrationPoint(
        case_name=case.name, fuel_name=op.fuel.name, rpm=op.rpm, imep_gross_pa=fitted["imep_gross"], lambda_air=op.lambda_air,
        fuel_energy_j=energy, combustion_efficiency=efficiency, released_without_loss=bare,
        wall_loss=fitted["wall_heat_loss"] / energy, multiplier=factor,
        contributions={k: changes[k] / slope for k in CALIBRATION_SOURCES if k in changes},
        sensitivity=slope, weight=1.0, residual=0.0, residual_uncertainty=math.nan,
    ), released


def _combined_uncertainty(points: Sequence[CalibrationPoint], shared: Collection[str]) -> float:
    variance, stated = 0.0, False
    for source in CALIBRATION_SOURCES:
        parts = [p.weight * p.contributions[source] for p in points if source in p.contributions]
        stated = stated or bool(parts)
        variance += sum(parts) ** 2 if source in shared else sum(c**2 for c in parts)
    return math.sqrt(variance) if stated else math.nan


def _residual_uncertainty(points: Sequence[CalibrationPoint], index: int, shared: Collection[str]) -> float:
    """Standard uncertainty of the residual of one point after the fit [-]."""
    variance, stated = 0.0, False
    for source in CALIBRATION_SOURCES:
        parts = [(float(j == index) - p.weight) * p.contributions[source] for j, p in enumerate(points) if source in p.contributions]
        stated = stated or bool(parts)
        variance += sum(parts) ** 2 if source in shared else sum(c**2 for c in parts)
    return points[index].sensitivity * math.sqrt(variance) if stated and len(points) > 1 else math.nan


def _findings(
    cases: Sequence[EngineCase], points: Sequence[CalibrationPoint], multiplier: float, combustion_start_deg: float,
) -> list[str]:
    out = [f"{c.name}: {note}" for c in cases
           if (note := check_compression_line(c, combustion_start_deg=combustion_start_deg)) is not None]
    if not _plausible(multiplier):
        out.append(f"The common factor {multiplier:.3g} lies outside the plausible range {_range_text()} (a Combusta heuristic). "
                   "Another error in the energy balance is more likely than such a wall loss.")
    outside = [f"{p.case_name} ({p.multiplier:.3g})" for p in points if not _plausible(p.multiplier)]
    if outside and len(points) > 1:
        out.append(f"Single factors outside {_range_text()}: {', '.join(outside)}.")
    open_balance = [f"{p.case_name} ({100 * p.residual:+.1f} %)" for p in points
                    if abs(p.residual) > RESIDUAL_COVERAGE_FACTOR * p.residual_uncertainty]
    if open_balance:
        out.append(f"With the common factor, the energy balance stays open by more than {RESIDUAL_COVERAGE_FACTOR:g} standard "
                   f"uncertainties: {', '.join(open_balance)}. One factor does not describe these points.")
    elif len(points) > 1 and not all(math.isfinite(p.residual_uncertainty) for p in points):
        out.append("No input uncertainty is stated, so the residuals cannot show whether one factor describes the points.")
    if any(c.geometry != cases[0].geometry for c in cases):
        out.append("The cases have different geometries; a factor belongs to one engine.")
    if len({p.fuel_name for p in points}) > 1:
        out.append("The cases use different fuels; the factor may depend on the fuel.")
    return out


def _notes(cases: Sequence[EngineCase], points: Sequence[CalibrationPoint], inputs: Sequence[CalibrationUncertainty]) -> list[str]:
    notes = ["The fit assigns all energy that is missing in the balance to the wall. Blow-by, crevices, and errors of the "
             "compression ratio, the heating value, the air-excess ratio, and the gas properties change the factor and are not part of "
             "its uncertainty."]
    if len(points) == 1:
        notes.append("Fitted to a single point: the balance closes by construction and shows no other error.")
    unstated = [label.lower() if label != "TDC phasing" else label for source, label in CALIBRATION_SOURCES.items()
                if any(source not in p.contributions for p in points)]
    if unstated:
        notes.append(f"No uncertainty stated for every point, or no effect on it: {', '.join(unstated)}. "
                     "The uncertainty of the factor does not include them.")
    if any(u.pressure.noise_pa > 0.0 or u.pressure.thermal_shock is not None for u in inputs):
        notes.append("Sample noise and thermal shock of the pressure measurement are not propagated into the factor.")
    if any(c.operating_point.trapped_mass_flow_ratio is not None for c in cases):
        notes.append("The trapped mass was computed from the flows and follows the fuel mass, so the contribution of the fuel mass "
                     "includes its effect on the trapped mass. The uncertainty of the trapped mass must then hold the other errors "
                     "only, among them that of the air-excess ratio, which changes the trapped mass too.")
    if any(c.trace.temperature_k is not None for c in cases):
        notes.append("The factor is fitted with the traced gas temperature, on which the trapped mass has no effect"
                     + ("; it sets the mass of the injected fuel only." if any(c.operating_point.direct_injection is not None for c in cases)
                        else "."))
    return notes


def calibrate_wall_heat_transfer(
    cases: EngineCase | Sequence[EngineCase],
    model: WallHeatTransfer | None = None,
    *,
    uncertainty: CalibrationUncertainty | Sequence[CalibrationUncertainty] | None = None,
    shared_errors: Collection[str] = tuple(CALIBRATION_SOURCES),
    **metric_kwargs: object,
) -> WallHeatTransferCalibration:
    """Fit the factor on a wall heat-transfer correlation to the fuel energy of one or more cases.

    Parameters
    ----------
    cases : EngineCase | Sequence[EngineCase]
        Operating points of one engine. Each needs ``fuel_mass_per_cycle_kg``,
        ``wall_temperature_k``, no traced wall heat loss, and a combustion efficiency: from
        its emissions of unburned species, or as the scalar ``"combustion_efficiency"``. It is
        never assumed to be 1.
    model : WallHeatTransfer | None
        Correlation and settings; by default those of the cases, which must agree. A factor
        that is already set is ignored: the result refers to the published constants.
    uncertainty : CalibrationUncertainty | Sequence[CalibrationUncertainty] | None
        Standard uncertainties of the inputs, for all cases or one per case.
    shared_errors : Collection[str]
        Keys of :data:`CALIBRATION_SOURCES` that are one error common to all points (default:
        all). The others are independent from point to point.
    **metric_kwargs
        Settings of :func:`combusta.compare.compute_cycle_metrics`. The combustion window has
        to contain the whole combustion, and the analyses that use the factor should use the
        same window.

    Raises
    ------
    PhysicalBoundsError
        No positive factor up to :data:`MAX_MULTIPLIER` closes the balance of a point.
    ValueError
        Missing inputs, or cases that do not fit together.
    """
    group = [cases] if isinstance(cases, EngineCase) else list(cases)
    if not group:
        raise ValueError("At least one case is needed.")
    unknown = sorted(set(shared_errors) - set(CALIBRATION_SOURCES))
    if unknown:
        raise ValueError(f"Unknown shared_errors {unknown}; allowed: {sorted(CALIBRATION_SOURCES)}.")
    if uncertainty is None or isinstance(uncertainty, CalibrationUncertainty):
        inputs = [uncertainty or CalibrationUncertainty()] * len(group)
    else:
        inputs = list(uncertainty)
        if len(inputs) != len(group):
            raise ValueError(f"{len(inputs)} uncertainties given for {len(group)} cases.")
    settings = _common_model(group) if model is None else _uncalibrated(model)

    single = [_calibrate_point(c, settings, u, metric_kwargs) for c, u in zip(group, inputs)]
    squares = np.array([p.sensitivity**2 for p, _ in single])
    weights = squares / squares.sum()
    multiplier = float(np.dot(weights, [p.multiplier for p, _ in single]))
    points = tuple(replace(p, weight=float(w), residual=p.combustion_efficiency - released(multiplier) if len(single) > 1 else 0.0)
                   for (p, released), w in zip(single, weights))
    points = tuple(replace(p, residual_uncertainty=_residual_uncertainty(points, i, shared_errors)) for i, p in enumerate(points))
    u = _combined_uncertainty(points, shared_errors)
    scatter = float(np.std([p.multiplier for p in points], ddof=1)) if len(points) > 1 else math.nan

    window: tuple[float, float] = metric_kwargs.get("combustion_window_deg", DEFAULT_COMBUSTION_WINDOW_DEG)  # type: ignore[assignment]
    fuels = ", ".join(dict.fromkeys(p.fuel_name for p in points))
    origin = (f"fit to the fuel energy of {len(points)} {'synthetic ' if any(c.is_synthetic for c in group) else ''}"
              f"operating point{'s' if len(points) > 1 else ''}, {fuels}, "
              f"{_span([p.imep_gross_pa * 1e-5 for p in points], 'bar')} gross IMEP, {_span([p.rpm for p in points], 'rpm', 5)}; "
              f"standard uncertainty {_number(u, '.2g') if math.isfinite(u) else 'not stated'}")
    if len(points) > 1:
        origin += f", standard deviation of the single factors {scatter:.2g}"
    return WallHeatTransferCalibration(
        multiplier=multiplier, standard_uncertainty=u, scatter=scatter, points=points,
        shared_errors=tuple(s for s in CALIBRATION_SOURCES if s in shared_errors), origin=origin,
        warnings=tuple(_findings(group, points, multiplier, window[0])), notes=tuple(_notes(group, points, inputs)), _settings=settings,
    )
