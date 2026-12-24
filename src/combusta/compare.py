"""Cycle metrics for one engine case and side-by-side comparison of several cases.

:func:`compute_cycle_metrics` reduces an :class:`~combusta.case.EngineCase` to the
standard indicated-cycle quantities (Heywood, 2018, Ch. 2 and 9): peak pressure and
its phasing, maximum pressure-rise rate, gross/net IMEP, gross indicated power,
efficiency and specific fuel consumption, CA10/CA50/CA90, and cumulative heat release.

:func:`compare_cases` tabulates these metrics for several cases against a baseline.
When numerical uncertainties are supplied (for example from a three-grid GCI study,
see :func:`uncertainty_from_gci`), each difference is tested against the combined
uncertainty of the two cases,

$$U_\\Delta = \\sqrt{U_a^2 + U_b^2},$$

and flagged significant when $|\\Delta| > U_\\Delta$. Combining in quadrature assumes
independent numerical errors; when both designs share the same meshing strategy their
errors are usually positively correlated, which makes this test conservative.

Cases with a measured pressure trace can bring the contributions $s_{i}$ of its error
sources and of the other inputs of the analysis, such as the compression ratio and the wall
heat loss (:func:`combusta.measurement.measurement_contributions`, standard uncertainties with
the sign of the sensitivity). With the coverage factor $k$,

$$U_\\Delta^2 = U_a^2 + U_b^2 + k^2 \\Big[\\sum_{i\\,\\mathrm{shared}} (s_{a,i} - s_{b,i})^2
  + \\sum_{i\\,\\mathrm{independent}} (s_{a,i}^2 + s_{b,i}^2)\\Big] .$$

A shared source is one error that acts on both cases, such as the gain of the same
transducer or the compression ratio of the same engine (fully correlated inputs, JCGM 100:2008, Sec. 5.2); noise is always independent.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
import math
from typing import TYPE_CHECKING, Final, TypeAlias

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import cumulative_trapezoid, trapezoid

from combusta.case import EngineCase
from combusta.compression import check_compression_line
from combusta.emissions import (
    combustion_efficiency,
    emission_index,
    has_heating_value,
    specific_emission,
)
from combusta.exceptions import PhysicalBoundsError
from combusta.input_uncertainty import INPUT_FIELDS
from combusta.signal.filtering import compute_derivative
from combusta.thermo.heat_release import (
    BurnFractionMetrics,
    HeatReleaseResult,
    compute_heat_release,
    compute_imep,
    extract_burn_fractions,
)
from combusta.thermo.nasa_polynomials import DRY_AIR, NASAGasMixture
from combusta.vv.gci import GCIResult

if TYPE_CHECKING:  # measurement imports this module
    from combusta.measurement import MeasurementContributions

FloatArray: TypeAlias = NDArray[np.float64]

J_PER_KWH: Final[float] = 3.6e6

DETECTION_INTERVAL_DEG: Final[float] = 5.0
"""Crank-angle interval over which the heat release is summed to detect combustion [deg] (heuristic)."""

MIN_NET_TO_ABSOLUTE: Final[float] = 0.4
"""Smallest ratio of net to absolute heat release of a cycle with combustion (heuristic)."""

MIN_EXPANSION_TO_COMPRESSION_WORK: Final[float] = 1.2
"""Smallest ratio of expansion to compression work that shows combustion by itself (heuristic)."""


@dataclass(frozen=True, slots=True)
class MetricSpec:
    """Display metadata of a cycle metric; values are always stored in SI units."""

    label: str
    display_unit: str
    si_to_display: float


METRIC_SPECS: Final[Mapping[str, MetricSpec]] = {
    "ignition_timing": MetricSpec("Spark timing / start of injection", "deg ATDC", 1.0),
    "p_max": MetricSpec("Peak cylinder pressure", "MPa", 1.0e-6),
    "theta_p_max": MetricSpec("Crank angle of peak pressure", "deg ATDC", 1.0),
    "max_prr": MetricSpec("Maximum pressure-rise rate", "bar/deg", 1.0e-5),
    "imep_gross": MetricSpec("Gross IMEP", "bar", 1.0e-5),
    "imep_net": MetricSpec("Net IMEP (full trace)", "bar", 1.0e-5),
    "indicated_power_gross": MetricSpec("Gross indicated power per cylinder", "kW", 1.0e-3),
    "eta_indicated_gross": MetricSpec("Gross indicated fuel conversion efficiency", "%", 100.0),
    "isfc_gross": MetricSpec("Gross indicated specific fuel consumption", "g/kWh", 1.0e3 * J_PER_KWH),
    "ca10": MetricSpec("CA10", "deg ATDC", 1.0),
    "ca50": MetricSpec("CA50", "deg ATDC", 1.0),
    "ca90": MetricSpec("CA90", "deg ATDC", 1.0),
    "burn_duration_10_90": MetricSpec("Combustion duration CA10-CA90", "deg", 1.0),
    "q_gross": MetricSpec("Cumulative gross heat release", "J", 1.0),
    "heat_release_fraction": MetricSpec("Gross heat release / fuel energy", "%", 100.0),
    "wall_heat_loss": MetricSpec("Cumulative wall heat loss", "J", 1.0),
    "combustion_efficiency": MetricSpec("Combustion efficiency (exhaust chemical energy)", "%", 100.0),
}

SPECIFIC_EMISSION_PREFIX: Final[str] = "is_"
EMISSION_INDEX_PREFIX: Final[str] = "ei_"

MISSING_WALL_LOSS_NOTE: Final[str] = (
    "No wall heat-loss data: the loss is taken as zero, so the gross heat release is too low by the "
    "actual loss and the burn angles are affected."
)
"""Note of an analysis without a wall heat-loss trace."""

PLAUSIBLE_RELEASED_FRACTION: Final[tuple[float, float]] = (0.80, 1.05)
"""Gross heat release over fuel energy outside of which :func:`compute_cycle_metrics` adds a note.

A Combusta heuristic, not a literature criterion. The upper limit is the First Law with a margin for
the measurement; the lower one, used only with a wall heat loss, lies just below the smallest value of
the 59 measured points with uncalibrated Hohenberg correlation in docs/validation.md (0.81).
"""

DEFAULT_COMBUSTION_WINDOW_DEG: Final[tuple[float, float]] = (-40.0, 90.0)
"""Default window of the mass fraction burned [deg ATDC]."""


def _fuel_energy_note(released: float, *, wall_loss: bool) -> str | None:
    """A note if the gross heat release does not fit the fuel energy (:data:`PLAUSIBLE_RELEASED_FRACTION`)."""
    low, high = PLAUSIBLE_RELEASED_FRACTION
    if released > high:
        return (f"The gross heat release is {100.0 * released:.0f} % of the fuel energy, more than the fuel contains. Check the fuel "
                "mass and its heating value, the TDC position, the pressure level (pegging), the compression ratio, and the wall heat loss.")
    if wall_loss and released < low:
        return (f"The gross heat release is only {100.0 * released:.0f} % of the fuel energy, although a wall heat loss is included. If "
                "the exhaust gas does not show that much unburned fuel, check the TDC position, the compression ratio, the fuel "
                "mass, the combustion window, and the wall heat loss.")
    return None


def metric_keys(case: EngineCase) -> frozenset[str]:
    """Keys that the metrics of ``case`` can have: standard metrics, its emissions, and its scalars."""
    emissions = {prefix + species for species in case.emissions_kg_per_cycle
                 for prefix in (SPECIFIC_EMISSION_PREFIX, EMISSION_INDEX_PREFIX)}
    return frozenset(METRIC_SPECS) | emissions | frozenset(case.scalars)


@dataclass(frozen=True, slots=True)
class CycleMetrics:
    """Indicated-cycle metrics of one case (SI units; ``nan`` when not computable).

    Attributes
    ----------
    case_name : str
        Name of the analyzed case.
    values : Mapping[str, float]
        Metric values keyed as in ``METRIC_SPECS`` plus any case scalars. A scalar with the
        name of a computed metric is rejected.
    heat_release : HeatReleaseResult
        Underlying heat-release analysis.
    burn : BurnFractionMetrics | None
        Burn-fraction analysis, or ``None`` when no positive heat release was found.
    notes : tuple[str, ...]
        Assumptions and fallbacks applied during the analysis.
    """

    case_name: str
    values: Mapping[str, float]
    heat_release: HeatReleaseResult
    burn: BurnFractionMetrics | None
    notes: tuple[str, ...] = ()

    def __getitem__(self, key: str) -> float:
        return self.values[key]


def _mixtures(case: EngineCase) -> tuple[NASAGasMixture, NASAGasMixture | None, str]:
    op = case.operating_point
    if op.lambda_air is None:
        return DRY_AIR, None, "lambda_air not given: dry-air properties, frozen composition."
    residual = " No residual gas is stated; it is neglected." if op.residual_mass_fraction is None else ""
    missing = ", ".join(op.fuel.gases_without_species)
    vapor = (f" No vapor_species is set for {missing}, so the unburned charge is taken without this gas. For hydrogen this lowers the "
             "heat release by several percent.") if missing else ""
    return op.unburned_mixture(), op.burned_mixture(), (
        f"{op.describe_charge()}: x_b-weighted unburned/burned properties.{residual}{vapor}"
    )


def compute_cycle_metrics(
    case: EngineCase,
    *,
    combustion_window_deg: tuple[float, float] = DEFAULT_COMBUSTION_WINDOW_DEG,
    gross_window_deg: tuple[float, float] = (-180.0, 180.0),
    revolutions_per_cycle: int = 2,
    variable_composition: bool = True,
    min_net_to_absolute: float = MIN_NET_TO_ABSOLUTE,
) -> CycleMetrics:
    """Reduce one :class:`EngineCase` to standard indicated-cycle metrics.

    Parameters
    ----------
    case : EngineCase
        Case to analyze. Needs a temperature trace, or trapped mass and ``lambda_air``.
    combustion_window_deg : tuple[float, float], default=(-40, 90)
        Window [deg ATDC] for the mass fraction burned and CA10/50/90; clipped to the trace.
    gross_window_deg : tuple[float, float], default=(-180, 180)
        Compression-expansion window for gross indicated work (Heywood, 2018, Sec. 2.4).
    revolutions_per_cycle : int, default=2
        Crank revolutions per cycle $n_R$ (2 for four-stroke, 1 for two-stroke).
    variable_composition : bool, default=True
        Use $x_b$-weighted unburned/burned gas properties when ``lambda_air`` is known.
    min_net_to_absolute : float, default=0.4
        Plausibility check (a Combusta heuristic, not a literature criterion): burn
        fractions are reported only if $\\sum \\Delta Q \\ge$ ``min_net_to_absolute`` $\\cdot
        \\sum |\\Delta Q|$, with the heat release $\\Delta Q$ of intervals of
        :data:`DETECTION_INTERVAL_DEG`. The intervals average out knock oscillations and
        noise. In the measured recordings described in docs/validation.md, the
        ratio is negative for all motored cycles and above 0.4 for all fired cycles whose
        compression ratio fits the pressure. A cycle below the limit still counts as burning if
        its expansion work, between crank angles symmetric to TDC, is at least
        :data:`MIN_EXPANSION_TO_COMPRESSION_WORK` times its compression work (measured: 0.79 to
        0.87 motored). This ratio hardly depends on the compression ratio, the gas properties,
        and the trapped mass; the notes then say that the energy balance does not close.

    Notes
    -----
    Gross indicated power per cylinder is $P_{ig} = W_{c,ig} N / (60 n_R)$, the gross
    indicated fuel conversion efficiency $\\eta_{f,ig} = W_{c,ig} / (m_f Q_{LHV})$, and
    the indicated specific fuel consumption $m_f / W_{c,ig}$ (Heywood, 2018, Eqs. 2.13,
    2.22, 2.24). The trace wall heat-loss channel, when present, must be positive for
    heat leaving the gas. Without it, the correlation of ``case.wall_heat_transfer`` is
    evaluated at the gas temperature of the analysis; without either, the loss is zero.

    If the fuel mass is known, a note says when the gross heat release does not fit the fuel
    energy (:data:`PLAUSIBLE_RELEASED_FRACTION`). No value changes.

    The closed-system energy balance is evaluated inside ``gross_window_deg`` and between the
    valve timings of the operating point, if they are given. In a trace over the full
    four-stroke cycle, the gas exchange contributes to the net IMEP only.
    """
    if revolutions_per_cycle not in (1, 2):
        raise ValueError("revolutions_per_cycle must be 1 (two-stroke) or 2 (four-stroke).")
    op = case.operating_point
    theta = case.trace.crank_angle_deg
    pressure = case.trace.pressure_pa
    notes: list[str] = []

    if case.trace.volume_m3 is not None:
        volume = case.trace.volume_m3
        dv = compute_derivative(theta, volume)
        notes.append("Volume and dV/dtheta from the trace.")
    else:
        kin = case.kinematics()
        volume, dv = kin.volume_m3, kin.dv_dtheta_m3_per_deg
        notes.append("Volume and dV/dtheta from slider-crank geometry.")

    unburned, burned, mixture_note = _mixtures(case)
    if not variable_composition:
        burned = None
        mixture_note = "Frozen unburned-gas composition (variable_composition=False)."
    notes.append(mixture_note)

    ivc, evo = op.intake_valve_closing_deg, op.exhaust_valve_opening_deg
    closed = _closed_part(theta, (
        gross_window_deg[0] if ivc is None else max(ivc, gross_window_deg[0]),
        gross_window_deg[1] if evo is None else min(evo, gross_window_deg[1])))
    if closed != slice(0, theta.size):
        notes.append(f"Heat release between {theta[closed][0]:g} and {theta[closed][-1]:g} deg ATDC only; during "
                     "the gas exchange the cylinder is not a closed system.")
    w_start = max(combustion_window_deg[0], float(theta[closed][0]))
    w_end = min(combustion_window_deg[1], float(theta[closed][-1]))
    if w_end <= w_start:
        raise ValueError("combustion_window_deg does not overlap the trace.")

    traced_loss = case.trace.wall_heat_loss_j_per_deg
    dq_ht: FloatArray | Callable[[FloatArray], FloatArray] | None = None if traced_loss is None else traced_loss[closed]
    model, t_wall = case.wall_heat_transfer, op.wall_temperature_k
    if model is not None and t_wall is not None:
        if dq_ht is None:
            notes.append(model.describe(t_wall))
            dq_ht = partial(model.loss_rate, theta[closed], pressure[closed], volume[closed], geometry=case.geometry, rpm=op.rpm,
                            wall_temperature_k=t_wall)
        else:
            notes.append(f"Wall heat loss from the trace; the {model.model.capitalize()} correlation is not used.")
    elif dq_ht is None:
        notes.append(MISSING_WALL_LOSS_NOTE)
    temperature: FloatArray | None
    if case.trace.temperature_k is None and op.trapped_mass_kg is not None:
        # T = PV/(m R(x_b)) is reconstructed inside the heat-release iteration rather
        # than with the unburned gas constant of EngineCase.temperature_k().
        temperature = None
        notes.append("Temperature from the ideal-gas law with trapped mass and composition-dependent R.")
    else:
        temperature = case.temperature_k()[closed]

    injection = op.fuel_injection(theta[closed])

    def heat_release(burned_gas: NASAGasMixture | None) -> HeatReleaseResult:
        result = compute_heat_release(
            theta[closed],
            pressure[closed],
            volume[closed],
            temperature_k=temperature,
            trapped_mass_kg=op.trapped_mass_kg if temperature is None or injection is not None else None,
            dv_dtheta_m3_per_deg=dv[closed],
            dq_ht_j_per_deg=dq_ht,
            mixture=unburned,
            burned_mixture=burned_gas,
            combustion_window_deg=(w_start, w_end) if burned_gas is not None else None,
            injection=injection,
        )
        return result if result.crank_angle_deg.size == theta.size else _on_full_trace(
            result, closed, theta, pressure, dv, traced_loss)

    try:
        hrr = heat_release(burned)
    except PhysicalBoundsError:
        if burned is None:
            raise
        hrr = heat_release(None)
        notes.append("No positive heat release in the window: frozen composition used.")

    burn: BurnFractionMetrics | None = None
    ratio = _net_to_absolute(theta, hrr.dq_gross_j_per_deg, w_start, w_end)
    worked = _expansion_to_compression_work(theta[closed], pressure[closed], dv[closed]) >= MIN_EXPANSION_TO_COMPRESSION_WORK
    if ratio >= min_net_to_absolute or worked:
        try:
            burn = extract_burn_fractions(theta, hrr.dq_gross_j_per_deg, start_deg=w_start, end_deg=w_end)
        except (PhysicalBoundsError, ValueError):
            burn = None
    if worked and -1.0 < ratio < min_net_to_absolute:
        lost = (1.0 - ratio) / (1.0 + ratio)
        notes.append("The cycle burns, but its energy balance does not close: apparent heat uptake in the combustion window "
                     f"is {100.0 * lost:.0f} % of the heat release. The burn angles and the heat release are not reliable. "
                     "Check the compression ratio, the pressure level (pegging), the TDC position, and the wall heat loss.")
    elif burn is None:
        notes.append("No combustion detected in the window: burn fractions undefined.")

    imep = compute_imep(
        theta, pressure, volume,
        displaced_volume_m3=case.geometry.displaced_volume_m3,
        dv_dtheta_m3_per_deg=dv,
        gross_window_deg=gross_window_deg,
    )
    dp = hrr.dp_dtheta_pa_per_deg
    i_max = int(np.argmax(pressure))

    nan = float("nan")
    values: dict[str, float] = {
        "ignition_timing": nan if op.ignition_timing_deg is None else float(op.ignition_timing_deg),
        "p_max": float(pressure[i_max]),
        "theta_p_max": _refined_peak_angle(theta, pressure, i_max),
        "max_prr": float(np.max(dp)),
        "imep_gross": imep.imep_gross_pa,
        "imep_net": imep.imep_net_pa,
        "indicated_power_gross": imep.indicated_work_gross_j * op.rpm / (60.0 * revolutions_per_cycle),
        "eta_indicated_gross": nan,
        "isfc_gross": nan,
        "ca10": burn.ca10_deg if burn else nan,
        "ca50": burn.ca50_deg if burn else nan,
        "ca90": burn.ca90_deg if burn else nan,
        "burn_duration_10_90": burn.burn_duration_10_90_deg if burn else nan,
        "q_gross": _window_integral(hrr.cumulative_gross_j, theta, w_start, w_end),
        "heat_release_fraction": nan,
        "wall_heat_loss": nan,
    }
    if op.fuel_mass_per_cycle_kg is not None:
        q_fuel = op.fuel_energy_per_cycle_j
        values["eta_indicated_gross"] = imep.indicated_work_gross_j / q_fuel
        values["heat_release_fraction"] = values["q_gross"] / q_fuel
        doubt = _fuel_energy_note(values["heat_release_fraction"], wall_loss=dq_ht is not None) if burn is not None else None
        if doubt is not None:
            notes.append(doubt)
        if imep.indicated_work_gross_j > 0.0:
            values["isfc_gross"] = op.fuel_mass_per_cycle_kg / imep.indicated_work_gross_j
    if dq_ht is not None:
        part = slice(None) if traced_loss is not None else closed
        values["wall_heat_loss"] = float(trapezoid(hrr.dq_ht_j_per_deg[part], theta[part]))
    values.update(_emission_metrics(case, imep.indicated_work_gross_j))
    supplied = _merge_scalars(values, case)
    if supplied:
        notes.append(f"Taken from the case scalars, not computed: {', '.join(supplied)}.")

    return CycleMetrics(
        case_name=case.name, values=values, heat_release=hrr, burn=burn, notes=tuple(notes)
    )


def with_compression_check(
    metrics: CycleMetrics, case: EngineCase, combustion_window_deg: tuple[float, float] = DEFAULT_COMBUSTION_WINDOW_DEG
) -> CycleMetrics:
    """``metrics`` with the note of :func:`combusta.compression.check_compression_line`, if there is one."""
    note = check_compression_line(case, combustion_start_deg=combustion_window_deg[0])
    return metrics if note is None else replace(metrics, notes=(*metrics.notes, note))


def _closed_part(theta: FloatArray, window_deg: tuple[float, float]) -> slice:
    """Samples inside the window in which the cylinder is a closed system."""
    inside = np.flatnonzero((theta >= window_deg[0] - 1e-6) & (theta <= window_deg[1] + 1e-6))
    if inside.size < 5:
        raise ValueError("The closed part of the cycle (gross_window_deg, valve timings) contains fewer than 5 samples "
                         "of the trace.")
    return slice(int(inside[0]), int(inside[-1]) + 1)


def _on_full_trace(
    result: HeatReleaseResult, closed: slice, theta: FloatArray, pressure: FloatArray, dv: FloatArray,
    traced_loss: FloatArray | None,
) -> HeatReleaseResult:
    """``result`` of the closed part on the grid of the whole trace.

    Outside the closed part the heat release is zero, the cumulative values stay constant, and
    the gas properties keep the value at the end of the closed part.
    """
    pad = (closed.start, theta.size - closed.stop)

    def zero(values: FloatArray) -> FloatArray:
        return np.pad(values, pad)

    def constant(values: FloatArray) -> FloatArray:
        return np.pad(values, pad, mode="edge")

    x_b, factor = result.mass_fraction_burned, result.composition_factor
    return replace(
        result, crank_angle_deg=theta, gamma=constant(result.gamma), dp_dtheta_pa_per_deg=compute_derivative(theta, pressure),
        dv_dtheta_m3_per_deg=dv, dq_net_j_per_deg=zero(result.dq_net_j_per_deg),
        dq_ht_j_per_deg=zero(result.dq_ht_j_per_deg) if traced_loss is None else traced_loss,
        dq_gross_j_per_deg=zero(result.dq_gross_j_per_deg), cumulative_net_j=constant(result.cumulative_net_j),
        cumulative_gross_j=constant(result.cumulative_gross_j),
        mass_fraction_burned=None if x_b is None else constant(x_b),
        composition_factor=None if factor is None else constant(factor),
    )


def _merge_scalars(values: dict[str, float], case: EngineCase) -> list[str]:
    """Add the case scalars to ``values``; return the standard metrics they supply.

    A scalar may stand in for a standard metric that could not be computed, but never
    replaces a computed value.
    """
    conflicts = sorted(k for k in case.scalars if math.isfinite(values.get(k, math.nan)))
    if conflicts:
        raise ValueError(
            f"{case.name}: scalars {conflicts} have the names of metrics computed from the trace. "
            "Rename them (for example 'solver_p_max') to compare both values."
        )
    supplied = sorted(k for k in case.scalars if k in METRIC_SPECS)
    values.update(case.scalars)
    return supplied


def _emission_metrics(case: EngineCase, work_gross_j: float) -> dict[str, float]:
    """Gross indicated specific emissions, emission indices, and combustion efficiency."""
    emissions = case.emissions_kg_per_cycle
    m_fuel = case.operating_point.fuel_mass_per_cycle_kg
    out: dict[str, float] = {}
    for species, mass in emissions.items():
        out[f"{SPECIFIC_EMISSION_PREFIX}{species}"] = (
            specific_emission(mass, work_gross_j) if work_gross_j > 0.0 else float("nan")
        )
        out[f"{EMISSION_INDEX_PREFIX}{species}"] = (
            emission_index(mass, m_fuel) if m_fuel is not None else float("nan")
        )
    if m_fuel is not None and any(has_heating_value(sp) for sp in emissions):
        out["combustion_efficiency"] = combustion_efficiency(
            case.operating_point.fuel, m_fuel, emissions
        )
    return out


def _dynamic_spec(key: str) -> MetricSpec | None:
    if key.startswith(SPECIFIC_EMISSION_PREFIX):
        species = key.removeprefix(SPECIFIC_EMISSION_PREFIX)
        return MetricSpec(f"Gross indicated specific {species}", "g/kWh", 1.0e3 * J_PER_KWH)
    if key.startswith(EMISSION_INDEX_PREFIX):
        species = key.removeprefix(EMISSION_INDEX_PREFIX)
        return MetricSpec(f"Emission index {species}", "g/kg fuel", 1.0e3)
    return None


def metric_spec(key: str, scalar_units: Mapping[str, tuple[str, float]] | None = None) -> MetricSpec:
    """Display metadata of any metric key; case scalars are shown as stored unless ``scalar_units`` lists them."""
    spec = METRIC_SPECS.get(key) or _dynamic_spec(key)
    return spec or MetricSpec(key, *(scalar_units or {}).get(key, ("", 1.0)))


def _net_to_absolute(theta: FloatArray, dq: FloatArray, start: float, end: float) -> float:
    """Net over absolute heat release of intervals of :data:`DETECTION_INTERVAL_DEG`; -1 if there is none."""
    mask = (theta >= start) & (theta <= end)
    if int(np.count_nonzero(mask)) < 5:
        return -1.0
    cumulative = cumulative_trapezoid(dq[mask], theta[mask], initial=0)
    edges = np.linspace(start, end, max(round((end - start) / DETECTION_INTERVAL_DEG), 1) + 1)
    released = np.diff(np.interp(edges, theta[mask], cumulative))
    absolute = float(np.sum(np.abs(released)))
    return float(np.sum(released)) / absolute if absolute > 0.0 else -1.0


def _expansion_to_compression_work(theta: FloatArray, pressure: FloatArray, dv: FloatArray) -> float:
    """Expansion over compression work between crank angles symmetric to TDC; ``nan`` without both strokes."""
    reach = min(-float(theta[0]), float(theta[-1]))
    before, after = (theta >= -reach) & (theta <= 0.0), (theta >= 0.0) & (theta <= reach)
    if min(int(np.count_nonzero(before)), int(np.count_nonzero(after))) < 2:
        return math.nan
    power = pressure * dv
    compression = -float(trapezoid(power[before], theta[before]))
    return float(trapezoid(power[after], theta[after])) / compression if compression > 0.0 else math.nan


def _refined_peak_angle(theta: FloatArray, values: FloatArray, idx: int) -> float:
    """Sub-grid peak location from a parabola through the three samples around ``idx``."""
    if idx == 0 or idx == theta.size - 1:
        return float(theta[idx])
    x = theta[idx - 1 : idx + 2]
    y = values[idx - 1 : idx + 2]
    a, b, _ = np.polyfit(x - x[1], y, 2)
    if a >= 0.0:
        return float(theta[idx])
    return float(x[1] - b / (2.0 * a))


def _window_integral(cumulative: FloatArray, theta: FloatArray, start: float, end: float) -> float:
    return float(np.interp(end, theta, cumulative) - np.interp(start, theta, cumulative))


def uncertainty_from_gci(gci: GCIResult) -> float:
    """Absolute numerical uncertainty $U = \\mathrm{GCI}_{fine}^{21} |\\phi_1|$ of the fine-grid value.

    Celik et al. (2008) report the GCI as a fraction of the fine-grid solution
    $\\phi_1$, so the case value to compare must be the fine-grid result.
    """
    if gci.convergence_regime == "DIVERGENT":
        raise PhysicalBoundsError("Divergent grid triplet: the GCI is not a valid uncertainty.")
    if not math.isfinite(gci.gci_fine_21):
        raise PhysicalBoundsError("GCI is not finite; no numerical uncertainty can be derived.")
    return float(gci.gci_fine_21 * abs(gci.phi1))


@dataclass(frozen=True, slots=True)
class ComparisonRow:
    """One metric across all cases, with differences relative to the baseline (SI units).

    Attributes
    ----------
    key, label, display_unit : str
        Metric identifier and display metadata.
    si_to_display : float
        Factor converting SI values to ``display_unit``.
    baseline_value : float
        Value of the baseline case.
    values : tuple[float, ...]
        Metric value per case (case order of the comparison).
    deltas : tuple[float, ...]
        Difference to the baseline value per case.
    uncertainties : tuple[float | None, ...]
        Absolute uncertainty $U$ per case, if supplied: numerical and measurement parts combined.
    significant : tuple[bool | None, ...]
        ``True``/``False`` when $|\\Delta|$ exceeds / stays within $U_\\Delta$; ``None``
        when an uncertainty is missing (and for the baseline itself).
    numerical_uncertainties, measurement_uncertainties : tuple[float | None, ...]
        The two parts of ``uncertainties``; the measurement part is expanded with the
        coverage factor of the comparison.
    delta_uncertainties : tuple[float | None, ...]
        $U_\\Delta$ of the difference to the baseline (``None`` where no test is made).
    """

    key: str
    label: str
    display_unit: str
    si_to_display: float
    baseline_value: float
    values: tuple[float, ...]
    deltas: tuple[float, ...]
    uncertainties: tuple[float | None, ...]
    significant: tuple[bool | None, ...]
    numerical_uncertainties: tuple[float | None, ...] = ()
    measurement_uncertainties: tuple[float | None, ...] = ()
    delta_uncertainties: tuple[float | None, ...] = ()

    def relative_deltas(self) -> tuple[float, ...]:
        """Differences relative to the baseline value [-] (``nan`` for a zero baseline)."""
        base = self.baseline_value
        if base == 0.0 or not math.isfinite(base):
            return tuple(float("nan") for _ in self.deltas)
        return tuple(d / base for d in self.deltas)


@dataclass(frozen=True, slots=True)
class CaseComparison:
    """Side-by-side comparison of several engine cases.

    Attributes
    ----------
    case_names : tuple[str, ...]
        Case labels in table order.
    baseline_index : int
        Index of the reference case for differences.
    metrics : tuple[CycleMetrics, ...]
        Per-case metrics.
    rows : tuple[ComparisonRow, ...]
        Metric rows (only metrics finite for at least one case).
    contains_synthetic : bool
        ``True`` if any case is a synthetic verification fixture.
    coverage_factor : float | None
        Coverage factor $k$ of the measurement uncertainty; ``None`` when it is not included.
    shared_errors : tuple[str, ...]
        Measurement error sources treated as one error common to all cases.
    """

    case_names: tuple[str, ...]
    baseline_index: int
    metrics: tuple[CycleMetrics, ...]
    rows: tuple[ComparisonRow, ...]
    contains_synthetic: bool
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

    def to_markdown(self, *, digits: int = 4) -> str:
        """Render the comparison as a Markdown table in display units.

        Each non-baseline cell shows the value, the difference to the baseline, and a
        marker: ``*`` significant (|Δ| > U_Δ), ``~`` within numerical uncertainty.
        """
        return rows_to_markdown(
            self.case_names, self.baseline_index, self.rows, self.contains_synthetic, digits=digits,
            basis=self.uncertainty_basis,
        )

    def to_latex(self, *, digits: int = 4, caption: str | None = None, label: str | None = "tab:comparison") -> str:
        """Render the comparison as a LaTeX ``table`` (booktabs) in display units.

        Cells and markers are those of :meth:`to_markdown`; the caption explains them.
        ``caption`` (LaTeX source, not escaped) is placed before that explanation; case
        names, labels, and units are escaped. Needs ``\\usepackage{booktabs}``.
        """
        return rows_to_latex(self.case_names, self.baseline_index, self.rows, self.contains_synthetic,
                             digits=digits, caption=caption, label=label, basis=self.uncertainty_basis)

    def to_dataframe(self):  # noqa: ANN201 - pandas is an optional-at-call-time import
        """Return a tidy ``pandas.DataFrame`` (one row per metric and case, SI and display units)."""
        return rows_to_dataframe(self.case_names, self.rows, split_uncertainty=self.coverage_factor is not None)


def rows_to_markdown(
    case_names: Sequence[str],
    baseline_index: int,
    rows: Sequence[ComparisonRow],
    contains_synthetic: bool,
    *,
    digits: int = 4,
    basis: str = "numerical uncertainty",
) -> str:
    """Render comparison rows as a Markdown table (shared by all comparison types).

    ``basis`` names the uncertainty behind the markers.
    """
    base = case_names[baseline_index]
    header = ["Metric", "Unit"] + [
        f"{n} (baseline)" if i == baseline_index else n for i, n in enumerate(case_names)
    ]
    lines = []
    if contains_synthetic:
        lines.append("> **Synthetic verification data** — not engineering results.\n")
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "---|" * len(header))
    for r in rows:
        cells = [r.label, r.display_unit]
        for i, (v, d, s) in enumerate(zip(r.values, r.deltas, r.significant)):
            if not math.isfinite(v):
                cells.append("–")
                continue
            text = f"{v * r.si_to_display:.{digits}g}"
            if i != baseline_index:
                mark = {True: " *", False: " ~", None: ""}[s]
                text += f" (Δ {d * r.si_to_display:+.{digits}g}{mark})"
            cells.append(text)
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    lines.append(f"Δ relative to **{base}**. `*` exceeds the combined {basis}, "
                 "`~` lies within it; no marker means no uncertainty was supplied.")
    return "\n".join(lines)


_LATEX_SPECIAL: Final[dict[str, str]] = {
    "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
    "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
    "Δ": r"$\Delta$", "λ": r"$\lambda$", "μ": r"$\mu$", "°": r"$^{\circ}$", "²": r"$^{2}$",
    "³": r"$^{3}$", "±": r"$\pm$", "·": r"$\cdot$", "≤": r"$\leq$", "≥": r"$\geq$", "–": "--", "—": "---",
}


def latex_escape(text: str) -> str:
    """Escape LaTeX special characters and map the Unicode symbols used in Combusta labels."""
    return "".join(_LATEX_SPECIAL.get(ch, ch) for ch in text)


def _latex_number(value: float, digits: int, *, signed: bool = False) -> str:
    """Number with ``digits`` significant digits; exponents as $\\times 10^{n}$."""
    text = f"{value:+.{digits}g}" if signed else f"{value:.{digits}g}"
    if "e" not in text:
        return text.replace("-", "$-$") if text.startswith("-") else text
    mantissa, exponent = text.split("e")
    sign = "-" if mantissa.startswith("-") else ("+" if mantissa.startswith("+") else "")
    return f"${sign}{mantissa.lstrip('+-')}\\times 10^{{{int(exponent)}}}$"


def rows_to_latex(
    case_names: Sequence[str],
    baseline_index: int,
    rows: Sequence[ComparisonRow],
    contains_synthetic: bool,
    *,
    digits: int = 4,
    caption: str | None = None,
    label: str | None = None,
    basis: str = "numerical uncertainty",
) -> str:
    """Render comparison rows as a LaTeX ``table`` with booktabs rules (shared by all comparisons).

    Non-baseline cells show the value and, in parentheses, the difference to the
    baseline with the significance marker of :func:`rows_to_markdown`: $^{*}$ the
    difference exceeds the combined uncertainty named by ``basis``, $^{\\sim}$ it lies within it.
    """
    base = case_names[baseline_index]
    head = ["Metric", "Unit"] + [
        latex_escape(n) + (" (baseline)" if i == baseline_index else "") for i, n in enumerate(case_names)
    ]
    body = []
    for r in rows:
        cells = [latex_escape(r.label), latex_escape(r.display_unit)]
        for i, (v, d, sig) in enumerate(zip(r.values, r.deltas, r.significant)):
            if not math.isfinite(v):
                cells.append("--")
                continue
            text = _latex_number(v * r.si_to_display, digits)
            if i != baseline_index:
                mark = {True: r"$^{*}$", False: r"$^{\sim}$", None: ""}[sig]
                text += f" ({latex_escape('Δ')}\\,{_latex_number(d * r.si_to_display, digits, signed=True)}{mark})"
            cells.append(text)
        body.append(" & ".join(cells) + r" \\")
    notes = [] if caption is None else [caption.rstrip(".") + "."]
    if contains_synthetic:
        notes.insert(0, r"\textbf{Synthetic verification data, not engineering results.}")
    notes.append(f"{latex_escape('Δ')}: difference to {latex_escape(base)}. "
                 rf"$^{{*}}$: the difference exceeds the combined {latex_escape(basis)}; "
                 r"$^{\sim}$: it lies within it; no marker: no uncertainty was supplied.")
    lines = [
        "% Generated by Combusta; requires \\usepackage{booktabs}.",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{" + " ".join(notes) + "}",
    ]
    if label:
        lines.append(r"\label{" + label + "}")
    lines += [
        r"\begin{tabular}{ll" + "r" * len(case_names) + "}",
        r"\toprule",
        " & ".join(head) + r" \\",
        r"\midrule",
        *body,
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def rows_to_dataframe(  # noqa: ANN201 - pandas imported at call time
    case_names: Sequence[str], rows: Sequence[ComparisonRow], *, split_uncertainty: bool = False
):
    """Tidy ``pandas.DataFrame`` of comparison rows (one row per metric and case).

    ``split_uncertainty`` adds the numerical and measurement parts and $U_\\Delta$.
    """
    import pandas as pd

    records = []
    for r in rows:
        for i, (name, v, d, u, s) in enumerate(
                zip(case_names, r.values, r.deltas, r.uncertainties, r.significant)):
            parts = {} if not split_uncertainty else {
                "numerical_uncertainty_si": r.numerical_uncertainties[i],
                "measurement_uncertainty_si": r.measurement_uncertainties[i],
                "delta_uncertainty_si": r.delta_uncertainties[i],
            }
            records.append({
                "metric": r.key,
                "label": r.label,
                "case": name,
                "value_si": v,
                "delta_si": d,
                "uncertainty_si": u,
                "significant": s,
                "value_display": v * r.si_to_display,
                "display_unit": r.display_unit,
                **parts,
            })
    return pd.DataFrame.from_records(records)


def build_comparison_rows(
    case_names: Sequence[str],
    values: Sequence[Mapping[str, float]],
    baseline_index: int,
    uncertainties: Sequence[Mapping[str, float]],
    *,
    scalar_units: Mapping[str, tuple[str, float]] | None = None,
    measurement: Sequence[Mapping[str, Mapping[str, float]]] | None = None,
    shared_errors: Collection[str] = (),
    coverage_factor: float = 2.0,
) -> tuple[ComparisonRow, ...]:
    """Metric rows with baseline differences and the significance test $|\\Delta| > U_\\Delta$.

    Parameters
    ----------
    case_names : Sequence[str]
        Column labels.
    values : Sequence[Mapping[str, float]]
        Metric values [SI] per column.
    baseline_index : int
        Reference column.
    uncertainties : Sequence[Mapping[str, float]]
        Absolute uncertainty $U$ [SI] per column and metric (missing keys: no test).
    scalar_units : Mapping[str, tuple[str, float]] | None
        Display unit and factor for metrics without a :data:`METRIC_SPECS` entry.
    measurement : Sequence[Mapping[str, Mapping[str, float]]] | None
        Signed standard uncertainty [SI] per column, metric, and error source.
    shared_errors, coverage_factor
        Sources common to all columns, and the factor $k$ of the measurement part.
    """
    keys = list(METRIC_SPECS)
    keys += sorted({k for v in values for k in v} - set(METRIC_SPECS))
    rows = []
    for key in keys:
        vals = tuple(float(v.get(key, float("nan"))) for v in values)
        if not any(math.isfinite(v) for v in vals):
            continue
        spec = metric_spec(key, scalar_units)
        base_val = vals[baseline_index]
        deltas = tuple(v - base_val for v in vals)
        numerical = tuple(u.get(key) for u in uncertainties)
        sources = tuple(m.get(key) for m in measurement) if measurement is not None else (None,) * len(vals)
        measured = tuple(None if s is None else coverage_factor * math.hypot(*s.values()) for s in sources)
        u_vals = tuple(_combine(n, m) for n, m in zip(numerical, measured))
        u_deltas: list[float | None] = []
        for i, d in enumerate(deltas):
            if i == baseline_index or u_vals[i] is None or u_vals[baseline_index] is None or not math.isfinite(d):
                u_deltas.append(None)
                continue
            in_delta = _measurement_of_difference(sources[i] or {}, sources[baseline_index] or {}, shared_errors)
            u_deltas.append(math.hypot(numerical[i] or 0.0, numerical[baseline_index] or 0.0, coverage_factor * in_delta))
        significant = [None if u is None else abs(d) > u for d, u in zip(deltas, u_deltas)]
        rows.append(
            ComparisonRow(
                key=key,
                label=spec.label,
                display_unit=spec.display_unit,
                si_to_display=spec.si_to_display,
                baseline_value=base_val,
                values=vals,
                deltas=deltas,
                uncertainties=u_vals,
                significant=tuple(significant),
                numerical_uncertainties=numerical,
                measurement_uncertainties=measured,
                delta_uncertainties=tuple(u_deltas),
            )
        )
    return tuple(rows)


def _combine(numerical: float | None, measured: float | None) -> float | None:
    """Root-sum-square of the parts that are given."""
    if numerical is None or measured is None:
        return measured if numerical is None else numerical
    return math.hypot(numerical, measured)


def _measurement_of_difference(
    a: Mapping[str, float], b: Mapping[str, float], shared: Collection[str]
) -> float:
    """Standard uncertainty of $a - b$ from the signed contributions per source."""
    terms = []
    for source in set(a) | set(b):
        s_a, s_b = a.get(source, 0.0), b.get(source, 0.0)
        terms += [s_a - s_b] if source in shared else [s_a, s_b]
    return math.hypot(*terms)


SHAREABLE_ERRORS: Final[Mapping[str, str]] = {
    "tdc": "tdc_offset_deg", "offset": "pegging_offset_pa", "gain": "gain_relative", "thermal_shock": "thermal_shock",
}
"""Error sources of the pressure measurement that several cases can share, and their input."""

SHARED_ERROR_SOURCES: Final[tuple[str, ...]] = (*SHAREABLE_ERRORS, *INPUT_FIELDS)
"""All error sources that several cases can share: pressure measurement and other analysis inputs."""


def check_shared_errors(shared: Collection[str], measurement: Mapping[str, MeasurementContributions]) -> None:
    """Raise ``ValueError`` for a source that cannot be shared or has different inputs."""
    unknown = sorted(set(shared) - set(SHARED_ERROR_SOURCES))
    if unknown:
        raise ValueError(f"Error sources {unknown} cannot be shared; choose from {sorted(SHARED_ERROR_SOURCES)}. "
                         "Noise differs between recordings.")
    for source in shared:
        if source in INPUT_FIELDS:
            inputs = {name: None if m.analysis_inputs is None else getattr(m.analysis_inputs, INPUT_FIELDS[source])
                      for name, m in measurement.items()}
            if inputs and all(v is None for v in inputs.values()):
                raise ValueError(f"A shared '{source}' error needs its standard uncertainty ({INPUT_FIELDS[source]}), but no "
                                 "case states one.")
        else:
            inputs = {name: getattr(m.inputs, SHAREABLE_ERRORS[source]) for name, m in measurement.items()}
        if len(set(inputs.values())) > 1:
            raise ValueError(f"A shared '{source}' error needs the same standard uncertainty in every case, got "
                             + ", ".join(f"{n}: {'not stated' if v is None else v}" for n, v in inputs.items()) + ".")


def compare_cases(
    cases: Sequence[EngineCase],
    *,
    baseline: int | str = 0,
    uncertainties: Mapping[str, Mapping[str, float]] | None = None,
    scalar_units: Mapping[str, tuple[str, float]] | None = None,
    measurement: Mapping[str, MeasurementContributions] | None = None,
    shared_errors: Collection[str] = (),
    coverage_factor: float = 2.0,
    **metric_kwargs: object,
) -> CaseComparison:
    """Compare engine cases metric by metric against a baseline case.

    The notes of a case say if its compression line does not fit its compression ratio
    (:func:`combusta.compression.check_compression_line`).

    Parameters
    ----------
    cases : Sequence[EngineCase]
        Two or more cases with unique names.
    baseline : int | str, default=0
        Baseline case index or name.
    uncertainties : Mapping[str, Mapping[str, float]] | None
        Absolute numerical uncertainty $U$ [SI] per case name and metric key, e.g.
        ``{"open": {"p_max": uncertainty_from_gci(gci_open)}}``.
    scalar_units : Mapping[str, tuple[str, float]] | None
        Display unit and SI-to-display factor for case scalars, e.g.
        ``{"NOx_g_per_kWh": ("g/kWh", 1.0)}``. Unlisted scalars are shown as stored.
    measurement : Mapping[str, MeasurementContributions] | None
        Measurement errors per case name, from
        :func:`combusta.measurement.measurement_contributions` with the same analysis
        settings. A case may have a numerical uncertainty, a measurement uncertainty, or
        both; a metric is tested when both cases of a difference have at least one.
    shared_errors : Collection[str]
        Sources of :data:`SHARED_ERROR_SOURCES` that are one and the same error in all cases with
        a measurement uncertainty: ``"tdc"``, ``"offset"``, ``"gain"``, ``"thermal_shock"``, and the
        analysis inputs ``"compression_ratio"``, ``"wall_heat_loss"``, ``"wall_temperature"``,
        ``"trapped_mass"``, and ``"lambda_air"``. Share a pressure error only if the instrument
        and its setting did not change between the recordings, and an analysis input only if its
        error is the same in all cases: the compression ratio of one engine, for example, but not
        that of two pistons.
    coverage_factor : float, default=2.0
        Factor $k$ from standard to expanded measurement uncertainty (2 corresponds to about
        95 % for a normal distribution, as the numerical uncertainties intend).
    **metric_kwargs
        Forwarded to :func:`compute_cycle_metrics`.
    """
    if len(cases) < 2:
        raise ValueError("Provide at least two cases to compare.")
    names = tuple(c.name for c in cases)
    if len(set(names)) != len(names):
        raise ValueError(f"Case names must be unique, got {names}.")
    base_idx = names.index(baseline) if isinstance(baseline, str) else baseline
    if not 0 <= base_idx < len(cases):
        raise IndexError("baseline index out of range.")
    unc = uncertainties or {}
    unknown = set(unc) - set(names)
    if unknown:
        raise KeyError(f"Uncertainties given for unknown cases: {sorted(unknown)}.")

    contributions = measurement or {}
    unknown = set(contributions) - set(names)
    if unknown:
        raise KeyError(f"Measurement uncertainties given for unknown cases: {sorted(unknown)}.")
    if not (math.isfinite(coverage_factor) and coverage_factor > 0.0):
        raise ValueError("coverage_factor must be finite and > 0.")
    check_shared_errors(shared_errors, contributions)

    window: tuple[float, float] = metric_kwargs.get("combustion_window_deg", DEFAULT_COMBUSTION_WINDOW_DEG)  # type: ignore[assignment]
    metrics = tuple(with_compression_check(compute_cycle_metrics(c, **metric_kwargs), c, window)  # type: ignore[arg-type]
                    for c in cases)
    rows = build_comparison_rows(
        names,
        [m.values for m in metrics],
        base_idx,
        [unc.get(n, {}) for n in names],
        scalar_units=scalar_units,
        measurement=[contributions[n].values if n in contributions else {} for n in names],
        shared_errors=shared_errors,
        coverage_factor=coverage_factor,
    )

    return CaseComparison(
        case_names=names,
        baseline_index=base_idx,
        metrics=metrics,
        rows=rows,
        contains_synthetic=any(c.is_synthetic for c in cases),
        coverage_factor=coverage_factor if contributions else None,
        shared_errors=tuple(shared_errors) if contributions else (),
    )
