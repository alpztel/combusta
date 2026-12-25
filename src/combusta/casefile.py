"""Engine case definitions in TOML files (``case.toml``).

A case file describes one :class:`~combusta.case.EngineCase` without code: geometry,
operating point, the trace file and how to read it, scalar results, emissions, and the
numerical uncertainties to use in comparisons. Keys are the field names of the
corresponding Combusta dataclasses and carry SI units in their names (``bore_m``,
``intake_pressure_pa``); unknown keys are rejected so that a typing error cannot pass
silently. ``docs/case-file.md`` documents the format.

Example::

    name = "open_chamber"
    source = "cfd"

    [geometry]
    bore_m = 0.0920
    stroke_m = 0.0850
    conrod_m = 0.1450
    compression_ratio = 11.0

    [operating_point]
    rpm = 2000.0
    fuel = "hydrogen"
    lambda_air = 2.0
    fuel_mass_per_cycle_kg = 1.0e-5

    [trace]
    file = "thermo.csv"
    format = "forte_thermo"           # or "converge_thermo", "csv", "csv_cycles"
    wall_heat_loss_sign = 1.0

    [trace.columns]
    pressure = { column = "Pressure", unit = "MPa" }

    [uncertainty]
    p_max = 5.0e4
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
import hashlib
import math
from pathlib import Path
import tomllib
from typing import Any, Final, TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

from combusta.case import CycleTrace, DirectInjection, EngineCase, OperatingPoint
from combusta.case_validation import ExperimentUncertainty
from combusta.compare import metric_keys
from combusta.emissions import SPECIES_MOLAR_MASS, species_mass_from_mole_fraction
from combusta.exceptions import CaseFileError, CombustaError
from combusta.grid_study import Discretization
from combusta.io.converge_out import parse_converge_thermo
from combusta.io.forte_parser import THERMO_FIELDS, parse_thermo_csv
from combusta.io.cycles_csv import CYCLE_FIELDS, CycleTableData, parse_cycles_csv
from combusta.io.table import ColumnSpec
from combusta.io.trace_csv import TRACE_FIELDS, parse_trace_csv
from combusta.input_uncertainty import AnalysisInputUncertainty
from combusta.measurement import PressureMeasurementUncertainty
from combusta.multicycle import MultiCycleTrace, PeggedTrace, PeggingResult, PeggingSettings, peg_recording, peg_single_trace
from combusta.thermal_shock import THERMAL_SHOCK_CORRELATIONS
from combusta.prechamber import PreChamberGeometry, PreChamberWallLoss
from combusta.prechamber_fuelling import PreChamberFuelling
from combusta.thermo.fuels import (
    DIESEL_SURROGATE,
    FUEL_LIBRARY,
    HYDROGEN,
    ISO_OCTANE,
    JET_A1_SURROGATE,
    METHANE,
    N_DODECANE,
    Fuel,
    blend_fuels,
)
from combusta.thermo.heat_transfer import WallHeatTransfer
from combusta.thermo.kinematics import SliderCrankGeometry

FloatArray: TypeAlias = NDArray[np.float64]

CASE_FILE_NAME: Final[str] = "case.toml"
"""File name looked up when a directory is given instead of a case file."""

TRACE_FORMATS: Final[tuple[str, ...]] = ("forte_thermo", "converge_thermo", "csv", "csv_cycles")
"""Supported trace formats: ANSYS Forte ``thermo.csv``, a generic crank-angle table, and a table
of many consecutive cycles."""

FUEL_ALIASES: Final[Mapping[str, Fuel]] = {
    **{name.lower(): fuel for name, fuel in FUEL_LIBRARY.items()},
    "h2": HYDROGEN,
    "ch4": METHANE,
    "isooctane": ISO_OCTANE,
    "c8h18": ISO_OCTANE,
    "c12h26": N_DODECANE,
    "diesel": DIESEL_SURROGATE,
    "jet-a1": JET_A1_SURROGATE,
    "jp-8": JET_A1_SURROGATE,
}
"""Fuel names accepted by ``operating_point.fuel`` (case-insensitive)."""

TRAPPED_MASS_FROM_FLOWS: Final[str] = "from_flows"
"""Value of ``operating_point.trapped_mass_kg`` that asks for :meth:`~combusta.case.OperatingPoint.trapped_mass_from_flows`."""

_TOP_LEVEL_KEYS: Final[frozenset[str]] = frozenset({
    "name", "source", "description", "configuration", "geometry", "operating_point", "trace",
    "scalars", "emissions_kg_per_cycle", "emissions_ppm", "uncertainty", "metadata", "pre_chamber",
    "measurement", "wall_heat_transfer", "experiment", "pegging", "discretization", "input_uncertainty",
    "validation_point",
})
_TRACE_KEYS: Final[frozenset[str]] = frozenset({"file", "format", "wall_heat_loss_sign", "columns", "cycle"})
_PRE_CHAMBER_KEYS: Final[frozenset[str]] = frozenset({
    "volume_m3", "orifice_count", "orifice_diameter_m", "discharge_coefficient", "file", "columns",
    "reference_window_deg", "pressure_offset_uncertainty_pa", "wall_heat_loss_fraction", "wall_temperature_k", "injection",
})


@dataclass(frozen=True, slots=True)
class PreChamberInput:
    """Pre-chamber geometry and signals from the ``[pre_chamber]`` table of a case file.

    Attributes
    ----------
    geometry : PreChamberGeometry
        Volume and orifices.
    pressure_pa : NDArray[np.float64]
        Pre-chamber pressure on the case's crank-angle grid [Pa].
    temperature_k : NDArray[np.float64] | None
        Pre-chamber temperature [K], if exported.
    wall_heat_loss_j_per_deg : NDArray[np.float64] | None
        Pre-chamber wall heat loss [J/deg] in the Combusta sign convention, if exported.
    file : Path
        File the signals were read from.
    sha256 : str
        SHA-256 digest of that file.
    reference_window_deg : tuple[float, float] | None
        Compression window [deg ATDC] from which the offset between the two pressure
        traces is estimated and removed; ``None`` leaves the traces unchanged.
    pressure_offset_uncertainty_pa : float | None
        Offset uncertainty [Pa] for which the report gives the change of the results.
    wall_heat_loss_fraction : float | None
        Wall heat loss of the pre-chamber divided by its gross heat release [-], if stated instead
        of a trace (:class:`~combusta.prechamber.PreChamberWallLoss`).
    wall_temperature_k : float | None
        Wall temperature of the pre-chamber [K] for that loss.
    injection : PreChamberFuelling | None
        Fuel injected into the pre-chamber; ``None`` if both volumes share one charge.
    """

    geometry: PreChamberGeometry
    pressure_pa: FloatArray
    temperature_k: FloatArray | None
    wall_heat_loss_j_per_deg: FloatArray | None
    file: Path
    sha256: str
    reference_window_deg: tuple[float, float] | None = None
    pressure_offset_uncertainty_pa: float | None = None
    wall_heat_loss_fraction: float | None = None
    wall_temperature_k: float | None = None
    injection: PreChamberFuelling | None = None


@dataclass(frozen=True, slots=True)
class LoadedCase:
    """An :class:`EngineCase` together with the provenance of its case file.

    Attributes
    ----------
    case : EngineCase
        The case. Its metadata records the case file, trace file, and trace SHA-256.
    uncertainties : Mapping[str, float]
        Absolute numerical uncertainty $U$ [SI] per metric key, from ``[uncertainty]``.
    case_file : Path
        Resolved path of the case file.
    trace_file : Path
        Resolved path of the trace file.
    trace_sha256 : str
        SHA-256 digest of the trace file, so a report identifies its input exactly.
    configuration : str | None
        Engine configuration the case belongs to (``configuration`` key), used to group
        the cases of a spark-timing sweep.
    pre_chamber : PreChamberInput | None
        Pre-chamber data from ``[pre_chamber]``; the case trace then describes the main
        chamber only.
    measurement : PressureMeasurementUncertainty | None
        Standard uncertainties of the pressure measurement from ``[measurement]``.
    input_uncertainty : AnalysisInputUncertainty | None
        Standard uncertainties of compression ratio, wall heat loss, wall temperature, trapped
        mass, and air-excess ratio from ``[input_uncertainty]``.
    experiment : ExperimentUncertainty | None
        Cycle-to-cycle scatter and further systematic uncertainties from ``[experiment]``.
    pegging : PeggingResult | None
        Pegged cycles of a multi-cycle recording (``format = "csv_cycles"``) and the offsets
        added to them; the trace of ``case`` is then the mean cycle.
    discretization : Discretization | None
        Cell size and time step of a simulation from ``[discretization]``, used by ``combusta grid``.
    validation_point : str | None
        Operating point (``validation_point`` key) by which ``combusta validate-sweep`` matches a
        simulation with its experiment.
    """

    case: EngineCase
    uncertainties: Mapping[str, float]
    case_file: Path
    trace_file: Path
    trace_sha256: str
    configuration: str | None = None
    pre_chamber: PreChamberInput | None = None
    measurement: PressureMeasurementUncertainty | None = None
    experiment: ExperimentUncertainty | None = None
    pegging: PeggingResult | None = None
    discretization: Discretization | None = None
    input_uncertainty: AnalysisInputUncertainty | None = None
    validation_point: str | None = None


def _table(data: Mapping[str, Any], key: str, where: str, *, required: bool) -> dict[str, Any]:
    value = data.get(key)
    if value is None:
        if required:
            raise CaseFileError(f"{where}: missing [{key}] table.")
        return {}
    if not isinstance(value, dict):
        raise CaseFileError(f"{where}: '{key}' must be a table.")
    return value


def _check_keys(table: Mapping[str, Any], allowed: frozenset[str] | set[str], where: str) -> None:
    unknown = sorted(set(table) - set(allowed))
    if unknown:
        raise CaseFileError(f"{where}: unknown key(s) {unknown}; allowed: {sorted(allowed)}.")


def _numbers(table: Mapping[str, Any], where: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for key, value in table.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise CaseFileError(f"{where}: '{key}' must be a number, got {value!r}.")
        if not math.isfinite(float(value)):
            raise CaseFileError(f"{where}: '{key}' must be finite.")
        out[key] = float(value)
    return out


def _build(cls: type, table: Mapping[str, Any], where: str, **extra: Any) -> Any:
    allowed = {f.name for f in fields(cls)} - set(extra)
    _check_keys(table, allowed, where)
    try:
        return cls(**table, **extra)
    except (TypeError, ValueError, CombustaError) as exc:
        raise CaseFileError(f"{where}: {exc}") from exc


def _fuel(value: Any, where: str) -> Fuel:
    if isinstance(value, str):
        fuel = FUEL_ALIASES.get(value.strip().lower())
        if fuel is None:
            raise CaseFileError(
                f"{where}: unknown fuel '{value}'. Use one of {sorted(FUEL_ALIASES)} "
                "or define it as a table with the fields of combusta.thermo.fuels.Fuel."
            )
        return fuel
    if isinstance(value, dict):
        return _blend(value, f"{where}.fuel") if "components" in value else _build(Fuel, value, f"{where}.fuel", components=())
    raise CaseFileError(f"{where}: 'fuel' must be a fuel name or a table.")


def _blend(table: Mapping[str, Any], where: str) -> Fuel:
    """A fuel table with ``basis`` and ``components = [{ fuel, share }, ...]``."""
    _check_keys(table, {"name", "basis", "components"}, where)
    items, name = table["components"], table.get("name")
    if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
        raise CaseFileError(f"{where}: 'components' must be a list of {{ fuel, share }} tables.")
    if "basis" not in table:
        raise CaseFileError(f"{where}: a blend needs 'basis': \"mass\", \"energy\", or \"mole\".")
    if name is not None and (not isinstance(name, str) or not name.strip()):
        raise CaseFileError(f"{where}: 'name' must be a non-empty string.")
    parts = []
    for i, item in enumerate(items, start=1):
        i_where = f"{where}.components, entry {i}"
        if set(item) != {"fuel", "share"}:
            raise CaseFileError(f"{i_where}: needs exactly the keys 'fuel' and 'share'.")
        parts.append((_fuel(item["fuel"], i_where), _numbers({"share": item["share"]}, i_where)["share"]))
    try:
        return blend_fuels(parts, table["basis"], name=name)
    except (ValueError, CombustaError) as exc:
        raise CaseFileError(f"{where}: {exc}") from exc


def _column_map(
    table: Mapping[str, Any], allowed: Mapping[str, tuple[str, ...]], where: str
) -> dict[str, ColumnSpec]:
    _check_keys(table, set(allowed), where)
    out: dict[str, ColumnSpec] = {}
    for key, value in table.items():
        if isinstance(value, str):
            out[key] = ColumnSpec(column=value)
        elif isinstance(value, dict):
            out[key] = _build(ColumnSpec, value, f"{where}.{key}")
        else:
            raise CaseFileError(f"{where}.{key}: expected a header name or {{ column, unit }}.")
    return out


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_case_path(path: str | Path) -> Path:
    """Return the case file for ``path``: the file itself or ``<dir>/case.toml``."""
    p = Path(path)
    if p.is_dir():
        p = p / CASE_FILE_NAME
    if not p.is_file():
        raise CaseFileError(f"Case file not found: {p}")
    return p.resolve()


def load_case(path: str | Path) -> LoadedCase:
    """Load an engine case from a ``case.toml`` file or a directory containing one.

    The trace file path is resolved relative to the case file. Trace format
    ``"forte_thermo"`` uses :func:`~combusta.io.forte_parser.parse_thermo_csv` (volume
    required), format ``"csv"`` uses :func:`~combusta.io.trace_csv.parse_trace_csv`
    (volume optional; taken from the geometry when absent; pegged if ``[pegging]`` is given), and format ``"converge_thermo"``
    uses :func:`~combusta.io.converge_out.parse_converge_thermo`. Format ``"csv_cycles"`` uses
    :func:`~combusta.io.cycles_csv.parse_cycles_csv`; the cycles are pegged as ``[pegging]``
    states, and the case holds their mean.

    Raises
    ------
    CaseFileError
        Missing or unknown keys, wrong types, unknown fuel or trace format, or values
        rejected by the Combusta data classes.
    ForteParseError, UnitDetectionError, PhysicalBoundsError
        Problems in the trace file itself.
    """
    case_file = resolve_case_path(path)
    where = str(case_file)
    try:
        data = tomllib.loads(case_file.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise CaseFileError(f"{where}: invalid TOML: {exc}") from exc
    _check_keys(data, _TOP_LEVEL_KEYS, where)

    name = data.get("name")
    if not isinstance(name, str) or not name.strip():
        raise CaseFileError(f"{where}: 'name' must be a non-empty string.")
    configuration = data.get("configuration")
    if configuration is not None and (not isinstance(configuration, str) or not configuration.strip()):
        raise CaseFileError(f"{where}: 'configuration' must be a non-empty string.")
    validation_point = data.get("validation_point")
    if validation_point is not None and (not isinstance(validation_point, str) or not validation_point.strip()):
        raise CaseFileError(f"{where}: 'validation_point' must be a non-empty string.")
    source = data.get("source")
    if source not in ("cfd", "test_bench", "model_1d", "synthetic"):
        raise CaseFileError(
            f"{where}: 'source' must be one of cfd, test_bench, model_1d, synthetic; got {source!r}."
        )

    geo_where = f"{where} [geometry]"
    geometry = _build(
        SliderCrankGeometry, _numbers(_table(data, "geometry", where, required=True), geo_where), geo_where
    )

    op_table = dict(_table(data, "operating_point", where, required=True))
    if "fuel" not in op_table:
        raise CaseFileError(f"{where} [operating_point]: 'fuel' is required.")
    fuel = _fuel(op_table.pop("fuel"), f"{where} [operating_point]")
    injection = _direct_injection(op_table.pop("direct_injection", None), f"{where} [operating_point.direct_injection]")
    from_flows = op_table.get("trapped_mass_kg") == TRAPPED_MASS_FROM_FLOWS
    if from_flows:
        del op_table["trapped_mass_kg"]
    operating_point = _build(
        OperatingPoint, _numbers(op_table, f"{where} [operating_point]"),
        f"{where} [operating_point]", fuel=fuel, trapped_mass_flow_ratio=None,
    )
    try:
        if from_flows:
            operating_point = replace(operating_point, trapped_mass_kg=operating_point.trapped_mass_from_flows(),
                                      trapped_mass_flow_ratio=1.0)
        if injection is not None:
            operating_point = replace(operating_point, direct_injection=injection)
    except ValueError as exc:
        raise CaseFileError(f"{where} [operating_point]: {exc}") from exc
    if injection is not None and "pre_chamber" in data:
        raise CaseFileError(f"{where}: [operating_point.direct_injection] cannot be combined with [pre_chamber]; the fuel "
                            "of the main chamber is premixed there. [pre_chamber.injection] states fuel injected into the pre-chamber.")

    trace_table = _table(data, "trace", where, required=True)
    _check_keys(trace_table, _TRACE_KEYS, f"{where} [trace]")
    fmt = trace_table.get("format", "forte_thermo")
    if fmt not in TRACE_FORMATS:
        raise CaseFileError(f"{where} [trace]: 'format' must be one of {TRACE_FORMATS}, got {fmt!r}.")
    rel = trace_table.get("file")
    if not isinstance(rel, str) or not rel:
        raise CaseFileError(f"{where} [trace]: 'file' is required.")
    trace_file = (case_file.parent / rel).resolve()
    if not trace_file.is_file():
        raise CaseFileError(f"{where} [trace]: trace file not found: {trace_file}")
    sign = trace_table.get("wall_heat_loss_sign", 1.0)
    if isinstance(sign, bool) or sign not in (1, -1):
        raise CaseFileError(f"{where} [trace]: 'wall_heat_loss_sign' must be +1 or -1.")
    sign = float(sign)
    columns_table = _table(trace_table, "columns", f"{where} [trace]", required=False)

    cycle = trace_table.get("cycle")
    if cycle is not None:
        if fmt != "converge_thermo":
            raise CaseFileError(f"{where} [trace]: 'cycle' needs format \"converge_thermo\".")
        if isinstance(cycle, bool) or not isinstance(cycle, int):
            raise CaseFileError(f"{where} [trace]: 'cycle' must be an integer.")

    pegging: PeggingResult | None = None
    cycle_metadata: dict[str, str] = {}
    if fmt not in ("csv", "csv_cycles") and "pegging" in data:
        raise CaseFileError(f"{where}: [pegging] needs trace format \"csv\" or \"csv_cycles\"; the pressure of a simulation is absolute.")
    if fmt == "csv_cycles":
        if "wall_heat_loss_sign" in trace_table:
            raise CaseFileError(f"{where} [trace]: 'wall_heat_loss_sign' is not used with format \"csv_cycles\".")
        if "pre_chamber" in data:
            raise CaseFileError(f"{where}: [pre_chamber] cannot be combined with format \"csv_cycles\".")
        settings = _pegging(data, where)
        cycles = parse_cycles_csv(trace_file, columns=_column_map(columns_table, CYCLE_FIELDS, f"{where} [trace.columns]"))
        pegging = _pegged(cycles, settings, geometry, where)
        volume = temperature = wall = None
        theta, pressure, units = cycles.crank_angle_deg, pegging.trace.mean_pressure(), cycles.source_units
        cycle_metadata = {"cycles": str(pegging.trace.n_cycles), "pegging": settings.describe(),
                          "cycle_layout": cycles.layout}
        if cycles.ignored_columns:
            cycle_metadata["ignored_columns"] = ", ".join(cycles.ignored_columns)
    elif fmt == "converge_thermo":
        for key in ("wall_heat_loss_sign", "columns"):
            if key in trace_table:
                raise CaseFileError(f"{where} [trace]: '{key}' is not used with format \"converge_thermo\".")
        averages = parse_converge_thermo(trace_file, cycle=cycle)
        volume, temperature, wall = averages.volume_m3, averages.temperature_k, None
        theta, pressure, units = averages.crank_angle_deg, averages.pressure_pa, averages.source_units
        if cycle is not None:
            cycle_metadata = {"cycle": str(cycle)}
    elif fmt == "forte_thermo":
        cmap = _column_map(columns_table, THERMO_FIELDS, f"{where} [trace.columns]")
        parsed = parse_thermo_csv(trace_file, columns=cmap)
        volume, temperature, wall = parsed.volume_m3, parsed.temperature_k, parsed.wall_heat_loss_j_per_deg
        theta, pressure, units = parsed.crank_angle_deg, parsed.pressure_pa, parsed.source_units or {}
    else:
        cmap = _column_map(columns_table, TRACE_FIELDS, f"{where} [trace.columns]")
        table = parse_trace_csv(trace_file, columns=cmap, absolute_pressure="pegging" not in data)
        volume, temperature, wall = table.volume_m3, table.temperature_k, table.wall_heat_loss_j_per_deg
        theta, pressure, units = table.crank_angle_deg, table.pressure_pa, table.source_units
        if "pegging" in data:
            single = _pegged_single(theta, pressure, _pegging(data, where), geometry, where)
            pressure = single.trace.pressure_pa
            cycle_metadata = {"pegging": single.settings.describe(), "pegging_offset_pa": f"{single.offset_pa:.6g}"}

    try:
        trace = CycleTrace(
            crank_angle_deg=theta,
            pressure_pa=pressure,
            volume_m3=volume,
            temperature_k=temperature,
            wall_heat_loss_j_per_deg=None if wall is None else sign * wall,
        )
    except (ValueError, CombustaError) as exc:
        raise CaseFileError(f"{trace_file}: {exc}") from exc

    metadata_table = _table(data, "metadata", where, required=False)
    metadata = {k: str(v) for k, v in metadata_table.items()}
    if isinstance(data.get("description"), str):
        metadata["description"] = data["description"]
    if configuration is not None:
        metadata["configuration"] = configuration.strip()
    digest = _sha256(trace_file)
    metadata.update({f"unit:{k}": v for k, v in units.items()})
    metadata.update({
        "case_file": str(case_file),
        "trace_file": str(trace_file),
        "trace_format": fmt,
        "trace_sha256": digest,
        "wall_heat_loss_sign": f"{sign:+.0f}",
        **({"trapped_mass": "from fuel mass, lambda, and recirculated and residual gas"} if from_flows else {}),
        **cycle_metadata,
    })

    emissions, emission_sources = _emissions(data, where, operating_point)
    metadata.update({f"emission_source:{sp}": text for sp, text in emission_sources.items()})

    uncertainties = _numbers(_table(data, "uncertainty", where, required=False), f"{where} [uncertainty]")
    if any(u < 0.0 for u in uncertainties.values()):
        raise CaseFileError(f"{where} [uncertainty]: uncertainties must be >= 0.")

    try:
        case = EngineCase(
            name=name.strip(),
            geometry=geometry,
            operating_point=operating_point,
            trace=trace,
            source=source,
            scalars=_numbers(_table(data, "scalars", where, required=False), f"{where} [scalars]"),
            emissions_kg_per_cycle=emissions,
            metadata=metadata,
            wall_heat_transfer=_wall_heat_transfer(data, where),
        )
    except (ValueError, CombustaError) as exc:
        raise CaseFileError(f"{where}: {exc}") from exc

    _check_keys(uncertainties, metric_keys(case), f"{where} [uncertainty]")

    pre_chamber = _pre_chamber(data, where, case_file, trace_file, theta, sign, operating_point.wall_temperature_k)
    if pre_chamber is not None:
        if pre_chamber.injection is not None:
            _check_injection(pre_chamber.injection, operating_point, theta, from_flows, f"{where} [pre_chamber.injection]")
        metadata_extra = {"pre_chamber_file": str(pre_chamber.file), "pre_chamber_sha256": pre_chamber.sha256}
        case = replace(case, metadata={**case.metadata, **metadata_extra})

    return LoadedCase(
        case=case,
        uncertainties=uncertainties,
        case_file=case_file,
        trace_file=trace_file,
        trace_sha256=digest,
        configuration=None if configuration is None else configuration.strip(),
        validation_point=None if validation_point is None else validation_point.strip(),
        pre_chamber=pre_chamber,
        measurement=_measurement(data, where),
        experiment=_experiment(data, where, metric_keys(case)),
        pegging=pegging,
        discretization=_discretization(data, where),
        input_uncertainty=_input_uncertainty(data, where, case),
    )


def _window(value: Any, name: str, where: str) -> tuple[float, float]:
    """A crank-angle window ``[start, end]``."""
    if not isinstance(value, list) or len(value) != 2 or not all(
            isinstance(w, (int, float)) and not isinstance(w, bool) for w in value):
        raise CaseFileError(f"{where}: '{name}' must be two angles [start, end].")
    return float(value[0]), float(value[1])


def _pegging(data: Mapping[str, Any], where: str) -> PeggingSettings:
    """Read the ``[pegging]`` table, which a multi-cycle recording must have."""
    table = dict(_table(data, "pegging", where, required=False))
    p_where = f"{where} [pegging]"
    if not table:
        raise CaseFileError(f"{p_where}: required with trace format \"csv_cycles\"; use method = \"none\" if the "
                            "recorded pressures are absolute.")
    values: dict[str, Any] = {k: table.pop(k) for k in ("method", "polytropic_exponent")
                              if isinstance(table.get(k), str)}
    if "window_deg" in table:
        values["window_deg"] = _window(table.pop("window_deg"), "window_deg", p_where)
    return _build(PeggingSettings, {**values, **_numbers(table, p_where)}, p_where)


def _pegged(cycles: CycleTableData, settings: PeggingSettings, geometry: SliderCrankGeometry, where: str) -> PeggingResult:
    try:
        trace = MultiCycleTrace(cycles.crank_angle_deg, cycles.pressure_pa, cycles.cycle_numbers)
        return peg_recording(trace, settings, geometry)
    except (ValueError, CombustaError) as exc:
        raise CaseFileError(f"{where}: {exc}") from exc


def _pegged_single(theta: ArrayLike, pressure: ArrayLike, settings: PeggingSettings, geometry: SliderCrankGeometry,
                   where: str) -> PeggedTrace:
    try:
        return peg_single_trace(theta, pressure, settings, geometry)
    except (ValueError, CombustaError) as exc:
        raise CaseFileError(f"{where}: {exc}") from exc


def _emissions(data: Mapping[str, Any], where: str, op: OperatingPoint) -> tuple[dict[str, float], dict[str, str]]:
    """Species masses per cycle from ``[emissions_kg_per_cycle]`` and ``[emissions_ppm]``, with their source units."""
    masses = _numbers(_table(data, "emissions_kg_per_cycle", where, required=False),
                      f"{where} [emissions_kg_per_cycle]")
    if any(m < 0.0 for m in masses.values()):
        raise CaseFileError(f"{where} [emissions_kg_per_cycle]: masses must be >= 0.")
    sources = {sp: f"{m:g} kg per cycle" for sp, m in masses.items()}
    table = _table(data, "emissions_ppm", where, required=False)
    if not table:
        return masses, sources
    ppm_where = f"{where} [emissions_ppm]"
    values = dict(table)
    basis = values.pop("basis", None)
    if basis not in ("wet", "dry"):
        raise CaseFileError(f"{ppm_where}: 'basis' must be \"wet\" or \"dry\", got {basis!r}.")
    ppm = _numbers(values, ppm_where)
    if op.lambda_air is None or op.fuel_mass_per_cycle_kg is None:
        raise CaseFileError(f"{ppm_where}: converting mole fractions needs operating_point.lambda_air and "
                            "operating_point.fuel_mass_per_cycle_kg.")
    for species, value in ppm.items():
        if species in masses:
            raise CaseFileError(f"{ppm_where}: '{species}' is also given in [emissions_kg_per_cycle].")
        if species not in SPECIES_MOLAR_MASS:
            raise CaseFileError(f"{ppm_where}: unknown species '{species}'; known: {sorted(SPECIES_MOLAR_MASS)}.")
        if not 0.0 <= value < 1.0e6:
            raise CaseFileError(f"{ppm_where}: '{species}' must lie in [0, 1e6) ppm, got {value:g}.")
        masses[species] = species_mass_from_mole_fraction(
            value * 1.0e-6, species, fuel=op.fuel, lambda_air=op.lambda_air,
            fuel_mass_kg=op.fuel_mass_per_cycle_kg, basis=basis, humidity_kg_per_kg=op.intake_humidity_kg_per_kg or 0.0,
        )
        sources[species] = f"{value:g} ppm ({basis})"
    return masses, sources


def _direct_injection(table: Any, where: str) -> DirectInjection | None:
    """Read the optional ``[operating_point.direct_injection]`` table."""
    if table is None:
        return None
    if not isinstance(table, dict):
        raise CaseFileError(f"{where} must be a table.")
    values = dict(table)
    lists: dict[str, tuple[float, ...]] = {}
    for key in ("crank_angle_deg", "relative_rate"):
        if key in values:
            entries = values.pop(key)
            if not isinstance(entries, list):
                raise CaseFileError(f"{where}: '{key}' must be a list of numbers.")
            lists[key] = tuple(_numbers({f"{key}[{i}]": v for i, v in enumerate(entries)}, where).values())
    return _build(DirectInjection, {**_numbers(values, where), **lists}, where)


def _wall_heat_transfer(data: Mapping[str, Any], where: str) -> WallHeatTransfer | None:
    """Read the optional ``[wall_heat_transfer]`` table."""
    table = dict(_table(data, "wall_heat_transfer", where, required=False))
    if not table:
        return None
    w_where = f"{where} [wall_heat_transfer]"
    if "model" not in table:
        raise CaseFileError(f"{w_where}: 'model' is required (\"woschni\" or \"hohenberg\").")
    text = {"model": table.pop("model")}
    if "origin" in table:
        text["origin"] = table.pop("origin")
        if not isinstance(text["origin"], str):
            raise CaseFileError(f"{w_where}: 'origin' must be a string.")
    return _build(WallHeatTransfer, {**text, **_numbers(table, w_where)}, w_where)


def _measurement(data: Mapping[str, Any], where: str) -> PressureMeasurementUncertainty | None:
    """Read the optional ``[measurement]`` table of pressure-measurement uncertainties."""
    table = _table(data, "measurement", where, required=False)
    if not table:
        return None
    m_where = f"{where} [measurement]"
    values = dict(table)
    shock_key = values.pop("thermal_shock", None)
    shock = None
    if shock_key is not None:
        if not isinstance(shock_key, str) or shock_key not in THERMAL_SHOCK_CORRELATIONS:
            raise CaseFileError(f"{m_where}: 'thermal_shock' must be one of "
                                f"{sorted(THERMAL_SHOCK_CORRELATIONS)}, got {shock_key!r}.")
        shock = THERMAL_SHOCK_CORRELATIONS[shock_key]
    return _build(PressureMeasurementUncertainty, _numbers(values, m_where), m_where, thermal_shock=shock)


def _input_uncertainty(data: Mapping[str, Any], where: str, case: EngineCase) -> AnalysisInputUncertainty | None:
    """Read the optional ``[input_uncertainty]`` table and compare it with the inputs that ``case`` has."""
    table = _table(data, "input_uncertainty", where, required=False)
    if not table:
        return None
    u_where = f"{where} [input_uncertainty]"
    inputs = _build(AnalysisInputUncertainty, _numbers(table, u_where), u_where)
    try:
        inputs.check(case)
    except (ValueError, CombustaError) as exc:
        raise CaseFileError(f"{u_where}: {exc}") from exc
    return inputs


def _experiment(data: Mapping[str, Any], where: str, keys: frozenset[str]) -> ExperimentUncertainty | None:
    """Read the optional ``[experiment]`` table; ``keys`` are the valid metric keys."""
    table = dict(_table(data, "experiment", where, required=False))
    if not table:
        return None
    e_where = f"{where} [experiment]"
    cycles = table.get("averaged_cycles")
    if cycles is not None and (isinstance(cycles, bool) or not isinstance(cycles, int)):
        raise CaseFileError(f"{e_where}: 'averaged_cycles' must be an integer, got {cycles!r}.")
    for name in ("standard_deviation", "systematic_uncertainty"):
        if name in table:
            s_where = f"{where} [experiment.{name}]"
            table[name] = _numbers(_table(table, name, e_where, required=True), s_where)
            _check_keys(table[name], keys, s_where)
    return _build(ExperimentUncertainty, table, e_where)


def _discretization(data: Mapping[str, Any], where: str) -> Discretization | None:
    """Read the optional ``[discretization]`` table of a simulation."""
    table = _table(data, "discretization", where, required=False)
    d_where = f"{where} [discretization]"
    return _build(Discretization, _numbers(table, d_where), d_where) if table else None


def _pre_chamber(
    data: Mapping[str, Any],
    where: str,
    case_file: Path,
    trace_file: Path,
    theta: FloatArray,
    sign: float,
    cylinder_wall_temperature_k: float | None,
) -> PreChamberInput | None:
    """Read the optional ``[pre_chamber]`` table and its signals onto the case grid."""
    table = _table(data, "pre_chamber", where, required=False)
    if not table:
        return None
    pc_where = f"{where} [pre_chamber]"
    _check_keys(table, _PRE_CHAMBER_KEYS, pc_where)
    geo_values = {k: table[k] for k in ("volume_m3", "orifice_count", "orifice_diameter_m", "discharge_coefficient")
                  if k in table}
    if isinstance(geo_values.get("orifice_count"), float) and float(geo_values["orifice_count"]).is_integer():
        geo_values["orifice_count"] = int(geo_values["orifice_count"])
    geometry = _build(PreChamberGeometry, geo_values, pc_where)
    window = table.get("reference_window_deg")
    if window is not None:
        window = _window(window, "reference_window_deg", pc_where)
    numbers = _numbers({k: v for k, v in table.items() if k in (
        "pressure_offset_uncertainty_pa", "wall_heat_loss_fraction", "wall_temperature_k")}, pc_where)
    offset_u = numbers.get("pressure_offset_uncertainty_pa")
    if offset_u is not None and offset_u < 0.0:
        raise CaseFileError(f"{pc_where}: 'pressure_offset_uncertainty_pa' must be >= 0.")
    fraction, t_wall = numbers.get("wall_heat_loss_fraction"), numbers.get("wall_temperature_k")
    if fraction is None and t_wall is not None:
        raise CaseFileError(f"{pc_where}: 'wall_temperature_k' is used only with 'wall_heat_loss_fraction'.")
    if fraction is not None:
        t_wall = cylinder_wall_temperature_k if t_wall is None else t_wall
        if t_wall is None:
            raise CaseFileError(f"{pc_where}: 'wall_heat_loss_fraction' needs 'wall_temperature_k' here or in [operating_point].")
        _build(PreChamberWallLoss, {"fraction": fraction, "wall_temperature_k": t_wall}, pc_where)
    rel = table.get("file")
    pc_file = trace_file if rel is None else (case_file.parent / str(rel)).resolve()
    if not pc_file.is_file():
        raise CaseFileError(f"{pc_where}: file not found: {pc_file}")
    columns = _column_map(_table(table, "columns", pc_where, required=False), TRACE_FIELDS, f"{pc_where}.columns")
    if pc_file == trace_file and "pressure" not in columns:
        raise CaseFileError(
            f"{pc_where}: the pre-chamber signals come from the trace file, so "
            "[pre_chamber.columns] must name the pre-chamber pressure column explicitly."
        )
    signals = parse_trace_csv(pc_file, columns=columns)
    th = signals.crank_angle_deg
    if th[0] > theta[0] + 1e-9 or th[-1] < theta[-1] - 1e-9:
        raise CaseFileError(
            f"{pc_where}: pre-chamber signals cover [{th[0]:g}, {th[-1]:g}] deg but the case trace "
            f"covers [{theta[0]:g}, {theta[-1]:g}] deg."
        )

    def on_grid(values: FloatArray | None) -> FloatArray | None:
        if values is None:
            return None
        if th.shape == theta.shape and np.allclose(th, theta, rtol=0.0, atol=1e-9):
            return values
        return np.asarray(np.interp(theta, th, values), dtype=np.float64)

    pressure = on_grid(signals.pressure_pa)
    assert pressure is not None
    wall = on_grid(signals.wall_heat_loss_j_per_deg)
    if wall is not None and fraction is not None:
        raise CaseFileError(f"{pc_where}: give the wall heat loss as a column or as 'wall_heat_loss_fraction', not both.")
    return PreChamberInput(
        geometry=geometry,
        pressure_pa=pressure,
        temperature_k=on_grid(signals.temperature_k),
        wall_heat_loss_j_per_deg=None if wall is None else sign * wall,
        file=pc_file,
        sha256=_sha256(pc_file),
        reference_window_deg=window,
        pressure_offset_uncertainty_pa=offset_u,
        wall_heat_loss_fraction=fraction,
        wall_temperature_k=t_wall,
        injection=_pre_chamber_injection(table, pc_where),
    )


def _pre_chamber_injection(table: Mapping[str, Any], where: str) -> PreChamberFuelling | None:
    """Read the optional ``[pre_chamber.injection]`` table."""
    values = dict(_table(table, "injection", where, required=False))
    if not values:
        return None
    i_where = f"{where[:-1]}.injection]"
    required = {"fuel", "mass_kg", "start_deg", "duration_deg", "fuel_temperature_k"}
    if missing := sorted(required - set(values)):
        raise CaseFileError(f"{i_where}: missing key(s) {missing}.")
    fuel = _fuel(values.pop("fuel"), i_where)
    return _build(PreChamberFuelling, _numbers(values, i_where), i_where, fuel=fuel)


def _check_injection(injection: PreChamberFuelling, op: OperatingPoint, theta: FloatArray, from_flows: bool, where: str) -> None:
    """Reject an injection that the rest of the case file contradicts."""
    if op.lambda_air is None:
        raise CaseFileError(f"{where}: needs operating_point.lambda_air, the air-excess ratio with the fuel of both volumes.")
    if injection.start_deg < theta[0] or injection.end_deg > theta[-1]:
        raise CaseFileError(f"{where}: the injection from {injection.start_deg:g} to {injection.end_deg:g} deg must lie inside "
                            f"the trace [{theta[0]:g}, {theta[-1]:g}] deg.")
    if from_flows and injection.fuel != op.fuel:
        raise CaseFileError(f"{where}: trapped_mass_kg = \"{TRAPPED_MASS_FROM_FLOWS}\" needs one fuel for both volumes. "
                            "State the trapped mass as a number.")
