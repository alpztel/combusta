"""Standard uncertainties of the inputs of the heat-release analysis.

The First-Law analysis needs more than the cylinder pressure: the compression ratio, the wall
heat loss, the wall temperature, the trapped mass, and the air-excess ratio enter the gross heat
release and the burn angles. :class:`AnalysisInputUncertainty` states how well they are known, and
:func:`perturb_input` returns the case with one of them changed. The propagation itself (JCGM
100:2008, Sec. 5.1; JCGM 101:2008) is in :mod:`combusta.measurement`, next to the errors of the
pressure measurement.

There are no default values. An input that is ``None`` is *not stated*, which differs from 0
(*known exactly*); reports name the inputs that the analysis uses and that were not stated.

**Affected metrics.** The inputs act on the quantities of :data:`INPUT_METRICS` only. Peak
pressure, its rise rate, IMEP, and what follows from the indicated work do not depend on them: a
compression-ratio error adds a constant to the volume, which leaves $\\oint p\\,dV$ unchanged.

**Not covered.** The errors are independent of each other. A wall-loss factor calibrated with the
same trapped mass and wall temperature (:mod:`combusta.calibration`) is correlated with them, which
the propagation does not see. Whatever happened before the analysis is not repeated with the
changed input: the pegging of a recording with a polytropic exponent uses the compression ratio, and
the conversion of emissions from ppm uses $\\lambda$. The recirculated and residual gas, the humidity,
and the direct injection have no uncertainty here. The uncertainty of the fuel mass belongs to the
systematic uncertainty of the metrics that need it.

**Trapped mass from the flows** (``trapped_mass_kg = "from_flows"``). It follows $\\lambda$: an error of
$\\lambda$ acts on the gas properties and on the trapped mass. The uncertainty of the trapped mass is
then that of everything else in it: fresh charge that was lost, recirculated and residual gas, and
the fuel mass, whose relative error is one of the trapped mass.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
import math
from typing import Final, Literal, TypeAlias, cast

from combusta.case import EngineCase
from combusta.exceptions import PhysicalBoundsError

InputSource: TypeAlias = Literal["compression_ratio", "wall_heat_loss", "wall_temperature", "trapped_mass", "lambda_air"]

INPUT_SOURCE_LABELS: Final[Mapping[str, str]] = {
    "compression_ratio": "Compression ratio",
    "wall_heat_loss": "Wall heat loss",
    "wall_temperature": "Wall temperature",
    "trapped_mass": "Trapped mass",
    "lambda_air": "Air-excess ratio",
}
"""Inputs of the heat-release analysis and their display names."""

INPUT_FIELDS: Final[Mapping[str, str]] = {
    "compression_ratio": "compression_ratio",
    "wall_heat_loss": "wall_heat_loss_relative",
    "wall_temperature": "wall_temperature_k",
    "trapped_mass": "trapped_mass_relative",
    "lambda_air": "lambda_air_relative",
}
"""Field of :class:`AnalysisInputUncertainty` that holds the standard uncertainty of each input."""

INPUT_METRICS: Final[frozenset[str]] = frozenset({
    "ca10", "ca50", "ca90", "burn_duration_10_90", "q_gross", "heat_release_fraction", "wall_heat_loss",
})
"""Metrics of :func:`combusta.compare.compute_cycle_metrics` that depend on these inputs."""

MAX_RELATIVE_UNCERTAINTY: Final[float] = 0.5
"""Limit of a relative standard uncertainty [-]; above it a normal distribution of a positive quantity makes no sense."""


@dataclass(frozen=True, slots=True)
class AnalysisInputUncertainty:
    """Standard uncertainties of the inputs of the heat-release analysis; ``None`` means *not stated*.

    Parameters
    ----------
    compression_ratio : float | None
        Uncertainty of the compression ratio [-] (absolute: 0.2 for 12 ± 0.2).
    wall_heat_loss_relative : float | None
        Relative uncertainty of the wall heat loss [-]: of the multiplier of the correlation, or
        of the traced loss if the case has one.
    wall_temperature_k : float | None
        Uncertainty of the wall temperature of the correlation [K].
    trapped_mass_relative : float | None
        Relative uncertainty of the trapped mass [-]; for a mass from the flows, the part that does
        not come from $\\lambda$.
    lambda_air_relative : float | None
        Relative uncertainty of the air-excess ratio [-], which sets the gas properties and a
        trapped mass from the flows.
    """

    compression_ratio: float | None = None
    wall_heat_loss_relative: float | None = None
    wall_temperature_k: float | None = None
    trapped_mass_relative: float | None = None
    lambda_air_relative: float | None = None

    def __post_init__(self) -> None:
        for name in INPUT_FIELDS.values():
            value = getattr(self, name)
            if value is None:
                continue
            if not (math.isfinite(value) and value >= 0.0):
                raise PhysicalBoundsError(f"{name} must be finite and >= 0, got {value}.")
            if name.endswith("_relative") and value >= MAX_RELATIVE_UNCERTAINTY:
                raise PhysicalBoundsError(f"{name} is a relative standard uncertainty and must be below "
                                          f"{MAX_RELATIVE_UNCERTAINTY:g}, got {value}.")

    def stated(self) -> dict[InputSource, float]:
        """Stated standard uncertainties by input, including those stated as 0."""
        values = {source: getattr(self, name) for source, name in INPUT_FIELDS.items()}
        return cast("dict[InputSource, float]", {s: float(v) for s, v in values.items() if v is not None})

    def check(self, case: EngineCase) -> None:
        """Refuse an uncertainty of an input that the analysis of ``case`` does not use."""
        unused = {s: reason for s in self.stated() if (reason := _why_unused(s, case)) is not None}
        if unused:
            raise ValueError("; ".join(f"{INPUT_FIELDS[s]} is given, but {reason}" for s, reason in unused.items()) + ".")
        ratio, u = case.geometry.compression_ratio, self.compression_ratio
        if u is not None and ratio - u <= 1.0:
            raise PhysicalBoundsError(f"compression_ratio: the standard uncertainty {u:g} is too large for a ratio of {ratio:g}.")
        wall, u = case.operating_point.wall_temperature_k, self.wall_temperature_k
        if u is not None and wall is not None and u >= wall:
            raise PhysicalBoundsError(f"wall_temperature_k: the standard uncertainty {u:g} K is too large for {wall:g} K.")


def _why_unused(source: InputSource, case: EngineCase) -> str | None:
    """Why the heat-release analysis of ``case`` does not use an input; ``None`` if it does."""
    op, traced = case.operating_point, case.trace.wall_heat_loss_j_per_deg is not None
    correlation = case.wall_heat_transfer is not None
    if source == "wall_heat_loss" and not (traced or correlation):
        return "the case has no wall heat loss (no trace and no correlation)"
    if source == "wall_temperature" and (traced or not correlation):
        return "the wall temperature is not used: the wall heat loss does not come from a correlation"
    if source == "trapped_mass" and op.trapped_mass_kg is None:
        return "the case has no trapped mass"
    if source == "lambda_air" and op.lambda_air is None:
        return "the case has no lambda_air"
    return None


def unstated_inputs(case: EngineCase, inputs: AnalysisInputUncertainty | None) -> list[str]:
    """Names of the inputs that the analysis of ``case`` uses and whose uncertainty was not stated."""
    stated = {} if inputs is None else inputs.stated()
    labels = dict(INPUT_SOURCE_LABELS)
    if case.operating_point.trapped_mass_flow_ratio is not None:
        labels["trapped_mass"] = "Trapped mass from the flows (fuel mass, lost charge, and residual gas in it)"
    return [label for source, label in labels.items()
            if source not in stated and _why_unused(cast("InputSource", source), case) is None]


def unstated_inputs_note(case: EngineCase, inputs: AnalysisInputUncertainty | None) -> str | None:
    """Note on :func:`unstated_inputs` for a report, or ``None`` if every input was stated."""
    names = unstated_inputs(case, inputs)
    if not names:
        return None
    return ("Heat release, burn angles, and wall heat loss: no uncertainty stated for the inputs "
            f"{', '.join(n[0].lower() + n[1:] for n in names)}; they are taken as exact ([input_uncertainty]).")


def smallest_lambda_change(case: EngineCase) -> float:
    """Smallest relative change of $\\lambda$ that the gas model can evaluate [-].

    Burned gas of a rich mixture is available for hydrogen only
    (:func:`combusta.thermo.fuels.product_moles`), so $\\lambda$ of a fuel with carbon cannot go below 1.
    """
    op = case.operating_point
    if op.lambda_air is None or op.fuel.carbon_atoms == 0.0 or op.lambda_air < 1.0:
        return -math.inf
    return 1.0 / op.lambda_air - 1.0


def perturb_input(case: EngineCase, source: InputSource, change: float) -> EngineCase:
    """``case`` with one input of the heat-release analysis changed.

    ``change`` is absolute for the compression ratio [-] and the wall temperature [K], and relative
    for the other inputs [-]. A traced volume is shifted by the change of the clearance volume
    $V_c = V_d / (r_c - 1)$, as the slider-crank volume is. A trapped mass from the flows follows
    $\\lambda$ (:meth:`combusta.case.OperatingPoint.with_inputs`).
    """
    op, trace, geometry = case.operating_point, case.trace, case.geometry
    if source == "compression_ratio":
        changed = replace(geometry, compression_ratio=geometry.compression_ratio + change)
        if trace.volume_m3 is not None:
            shift = changed.clearance_volume_m3 - geometry.clearance_volume_m3
            trace = replace(trace, volume_m3=trace.volume_m3 + shift)
        return replace(case, geometry=changed, trace=trace)
    reason = _why_unused(source, case)
    if reason is not None:
        raise ValueError(f"{INPUT_SOURCE_LABELS[source]}: {reason}.")
    if source == "wall_temperature":
        assert op.wall_temperature_k is not None
        return replace(case, operating_point=op.with_inputs(wall_temperature_k=op.wall_temperature_k + change))
    factor = 1.0 + change
    if factor <= 0.0:
        raise PhysicalBoundsError(f"{INPUT_SOURCE_LABELS[source]}: a relative change of {change:g} leaves no positive value.")
    if source == "wall_heat_loss":
        if trace.wall_heat_loss_j_per_deg is not None:
            return replace(case, trace=replace(trace, wall_heat_loss_j_per_deg=factor * trace.wall_heat_loss_j_per_deg))
        model = case.wall_heat_transfer
        assert model is not None
        return replace(case, wall_heat_transfer=replace(model, multiplier=factor * model.multiplier))
    if source == "trapped_mass":
        assert op.trapped_mass_kg is not None
        return replace(case, operating_point=op.with_inputs(trapped_mass_kg=factor * op.trapped_mass_kg))
    assert op.lambda_air is not None
    return replace(case, operating_point=op.with_inputs(lambda_air=factor * op.lambda_air))
