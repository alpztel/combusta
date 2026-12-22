"""ANSYS Forte CSV parsers with automatic header unit detection and SI conversion.

Converts spatially averaged 3D CFD monitor files (``thermo.csv``, ``spray.csv``,
``dynamic.csv``) into strictly typed SI data containers prior to any numerical
differentiation or thermodynamic integration, eliminating $10^6$-order $P\\,dV$
scaling errors (Heywood, 2018; NIST SP 811, Thompson & Taylor, 2008).

Columns are found through lists of common header aliases. Because export headers
differ between solver versions and user configurations, every parser also accepts an
explicit ``columns`` mapping from a canonical field name to a
:class:`~combusta.io.table.ColumnSpec`
(header name and, if the file carries none, its unit). :func:`inspect_columns` lists
the headers of a file and the field each one is matched to, which is the first step
when a new export format arrives.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from typing import IO, Final

import numpy as np
from numpy.typing import NDArray

from combusta.constants import (
    ANGLE_TO_DEG,
    HEAT_RATE_TO_J_PER_DEG,
    LENGTH_TO_M,
    MASS_TO_KG,
    PRESSURE_TO_PA,
    TIME_TO_S,
    VOLUME_TO_M3,
)
from combusta.exceptions import (
    ForteParseError,
    PhysicalBoundsError,
    UnitDetectionError,
)
from combusta.io.converge_out import CONVERGE_FIELDS, CONVERGE_SIGNATURE, read_converge_table
from combusta.io.table import (
    ColumnMap,
    ColumnSpec as ColumnSpec,  # kept importable from here, as in 0.5.0
    check_column_map,
    locate,
    read_columns,
    read_table,
    read_text,
    resolve_scaled,
    resolve_temperature,
)

FloatArray = NDArray[np.float64]

_CA_ALIASES: Final[tuple[str, ...]] = ("crank_angle", "crankangle", "ca", "theta")
_TIME_ALIASES: Final[tuple[str, ...]] = ("time", "sim_time", "time_after_soi", "asoi")
_PRESSURE_ALIASES: Final[tuple[str, ...]] = (
    "pressure", "cyl_pressure", "cylinder_pressure", "cyl_press", "mean_pressure", "p",
)
_VOLUME_ALIASES: Final[tuple[str, ...]] = (
    "volume", "cyl_volume", "cylinder_volume", "in_cylinder_volume", "total_volume", "v",
)
_TEMP_ALIASES: Final[tuple[str, ...]] = (
    "temperature", "temp", "mean_temp", "mean_temperature", "cyl_temp", "t",
)
_MASS_ALIASES: Final[tuple[str, ...]] = (
    "mass", "total_mass", "trapped_mass", "gas_mass", "cyl_mass", "in_cylinder_mass",
)
_WALL_HEAT_LOSS_ALIASES: Final[tuple[str, ...]] = (
    "wall_heat_loss", "dq_ht", "dq_wall", "heat_loss",
    "wall_heat_transfer", "wall_heat_transfer_rate",
)
_LIQ_PEN_ALIASES: Final[tuple[str, ...]] = (
    "liquid_penetration", "liq_pen", "liq_penetration",
    "liquid_tip_penetration", "liquid_length",
)
_VAP_PEN_ALIASES: Final[tuple[str, ...]] = (
    "vapor_penetration", "vap_pen", "vap_penetration",
    "vapor_tip_penetration", "fuel_vapor_penetration",
)
_SMD_ALIASES: Final[tuple[str, ...]] = ("smd", "sauter_mean_diameter", "d32")
_INJ_MASS_ALIASES: Final[tuple[str, ...]] = (
    "injected_mass", "inj_mass", "fuel_injected", "cum_injected_mass",
)
_CELL_COUNT_ALIASES: Final[tuple[str, ...]] = (
    "total_cells", "active_cells", "cell_count", "num_cells", "ncells",
)
_CELL_VOL_ALIASES: Final[tuple[str, ...]] = (
    "mean_cell_volume", "avg_cell_volume", "cell_volume",
)
_MIN_SIZE_ALIASES: Final[tuple[str, ...]] = ("min_cell_size", "min_grid_size")


THERMO_FIELDS: Final[Mapping[str, tuple[str, ...]]] = {
    "crank_angle": _CA_ALIASES,
    "pressure": _PRESSURE_ALIASES,
    "volume": _VOLUME_ALIASES,
    "temperature": _TEMP_ALIASES,
    "time": _TIME_ALIASES,
    "trapped_mass": _MASS_ALIASES,
    "wall_heat_loss": _WALL_HEAT_LOSS_ALIASES,
}
"""Canonical fields of ``thermo.csv`` and the header aliases searched for each."""

SPRAY_FIELDS: Final[Mapping[str, tuple[str, ...]]] = {
    "liquid_penetration": _LIQ_PEN_ALIASES,
    "vapor_penetration": _VAP_PEN_ALIASES,
    "smd": _SMD_ALIASES,
    "time": _TIME_ALIASES,
    "crank_angle": _CA_ALIASES,
    "injected_mass": _INJ_MASS_ALIASES,
}
"""Canonical fields of ``spray.csv`` and the header aliases searched for each."""

DYNAMIC_FIELDS: Final[Mapping[str, tuple[str, ...]]] = {
    "cell_count": _CELL_COUNT_ALIASES,
    "crank_angle": _CA_ALIASES,
    "time": _TIME_ALIASES,
    "mean_cell_volume": _CELL_VOL_ALIASES,
    "min_cell_size": _MIN_SIZE_ALIASES,
}
"""Canonical fields of ``dynamic.csv`` and the header aliases searched for each."""


@dataclass(frozen=True, slots=True)
class ColumnInfo:
    """One column of a CSV export as seen by the parsers.

    Attributes
    ----------
    header : str
        Header text as written in the file.
    name : str
        Normalized name used for matching.
    unit : str
        Unit token from the header or the unit row (empty if none).
    matched_fields : tuple[str, ...]
        Canonical fields whose alias list contains ``name`` (empty if none).
    """

    header: str
    name: str
    unit: str
    matched_fields: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ForteThermoData:
    """SI-normalized in-cylinder thermodynamic state history from ``thermo.csv``.

    Attributes
    ----------
    crank_angle_deg : NDArray[np.float64]
        Crank angle $\\theta$ [deg].
    crank_angle_rad : NDArray[np.float64]
        Crank angle $\\theta$ [rad].
    pressure_pa : NDArray[np.float64]
        Spatially averaged absolute cylinder pressure $P$ [Pa].
    volume_m3 : NDArray[np.float64]
        Instantaneous cylinder volume $V$ [$\\text{m}^3$].
    temperature_k : NDArray[np.float64] | None
        Mass-averaged in-cylinder gas temperature $T$ [K], if present in input.
    time_s : NDArray[np.float64] | None
        Simulation time $t$ [s], if present in input.
    trapped_mass_kg : NDArray[np.float64] | None
        In-cylinder trapped gas mass $m$ [kg], if present in input.
    wall_heat_loss_j_per_deg : NDArray[np.float64] | None
        Crank-angle wall heat-loss rate $dQ_{ht}/d\\theta$ [$\\text{J/deg}$], if present in input.
    source_units : dict[str, str]
        Original unit tokens detected from file headers for audit traceability.
    """

    crank_angle_deg: FloatArray
    crank_angle_rad: FloatArray
    pressure_pa: FloatArray
    volume_m3: FloatArray
    temperature_k: FloatArray | None = None
    time_s: FloatArray | None = None
    trapped_mass_kg: FloatArray | None = None
    wall_heat_loss_j_per_deg: FloatArray | None = None
    source_units: dict[str, str] | None = None


@dataclass(frozen=True, slots=True)
class ForteSprayData:
    """SI-normalized fuel spray evolution history from ``spray.csv``.

    Attributes
    ----------
    time_s : NDArray[np.float64]
        Elapsed spray/simulation time $t$ [s].
    liquid_penetration_m : NDArray[np.float64]
        Liquid-phase spray tip penetration $S_L$ [m].
    vapor_penetration_m : NDArray[np.float64] | None
        Vapor-phase spray penetration $S_V$ [m], if available.
    smd_m : NDArray[np.float64] | None
        Droplet Sauter Mean Diameter $D_{32}$ [m], if available.
    crank_angle_deg : NDArray[np.float64] | None
        Crank angle $\\theta$ [deg], if available.
    crank_angle_rad : NDArray[np.float64] | None
        Crank angle $\\theta$ [rad], if available.
    injected_mass_kg : NDArray[np.float64] | None
        Cumulative injected fuel mass $m_{\\text{inj}}$ [kg], if available.
    source_units : dict[str, str] | None
        Original unit tokens detected from file headers for audit traceability.
    """

    time_s: FloatArray
    liquid_penetration_m: FloatArray
    vapor_penetration_m: FloatArray | None = None
    smd_m: FloatArray | None = None
    crank_angle_deg: FloatArray | None = None
    crank_angle_rad: FloatArray | None = None
    injected_mass_kg: FloatArray | None = None
    source_units: dict[str, str] | None = None


@dataclass(frozen=True, slots=True)
class ForteDynamicData:
    """SI-normalized dynamic mesh / AMR history from ``dynamic.csv``.

    Attributes
    ----------
    cell_count : NDArray[np.float64]
        Instantaneous active computational cell count $N_i$ [-].
    crank_angle_deg : NDArray[np.float64] | None
        Crank angle $\\theta$ [deg], if available.
    time_s : NDArray[np.float64] | None
        Simulation time $t$ [s], if available.
    mean_cell_volume_m3 : NDArray[np.float64] | None
        Mean cell volume $\\Delta V_{\\text{mean}}$ [$\\text{m}^3$], if available.
    min_cell_size_m : NDArray[np.float64] | None
        Minimum AMR grid spacing $\\Delta x_{\\min}$ [m], if available.
    source_units : dict[str, str] | None
        Original unit tokens detected from file headers for audit traceability.
    """

    cell_count: FloatArray
    crank_angle_deg: FloatArray | None = None
    time_s: FloatArray | None = None
    mean_cell_volume_m3: FloatArray | None = None
    min_cell_size_m: FloatArray | None = None
    source_units: dict[str, str] | None = None


def inspect_columns(
    source: Path | str | IO[str],
    fields: Mapping[str, tuple[str, ...]] | None = None,
) -> tuple[ColumnInfo, ...]:
    """List the columns of a CSV export or CONVERGE table and the canonical fields they match.

    Parameters
    ----------
    source : Path | str | IO[str]
        Filesystem path or text stream of the export.
    fields : Mapping[str, tuple[str, ...]] | None
        Field alias table to match against; defaults to the union of
        :data:`THERMO_FIELDS`, :data:`SPRAY_FIELDS`, and :data:`DYNAMIC_FIELDS`.

    Returns
    -------
    tuple[ColumnInfo, ...]
        One entry per column, in file order.
    """
    tables = (THERMO_FIELDS, SPRAY_FIELDS, DYNAMIC_FIELDS) if fields is None else (fields,)
    text = read_text(source)
    if text.lstrip().startswith(CONVERGE_SIGNATURE):
        columns, headers = read_converge_table(StringIO(text))
        tables = (CONVERGE_FIELDS,)
    else:
        columns, headers = read_table(StringIO(text))
    infos = []
    for raw_hdr, (name, (_, unit)) in zip(headers, columns.items()):
        matched = sorted({f for table in tables for f, aliases in table.items() if name in aliases})
        infos.append(ColumnInfo(header=raw_hdr, name=name, unit=unit, matched_fields=tuple(matched)))
    return tuple(infos)


def parse_thermo_csv(
    source: Path | str | IO[str],
    *,
    columns: ColumnMap | None = None,
) -> ForteThermoData:
    """Parse ANSYS Forte ``thermo.csv`` and convert state variables to strict SI.

    Enforces pre-differentiation conversion $P \\to \\text{Pa}$, $V \\to \\text{m}^3$,
    and $T \\to \\text{K}$ so First-Law $P\\,dV$ and $V\\,dP$ terms avoid $10^6$
    unit scaling errors (Heywood, 2018).

    Parameters
    ----------
    source : Path | str | IO[str]
        Filesystem path or text stream of an ANSYS Forte ``thermo.csv`` export.
    columns : ColumnMap | None, optional
        Explicit header (and unit) per canonical field of :data:`THERMO_FIELDS`;
        unmapped fields are searched by alias.

    Returns
    -------
    ForteThermoData
        Frozen SI-normalized thermodynamic dataset (Pa, $\\text{m}^3$, K, kg, s, deg/rad).

    Raises
    ------
    ForteParseError
        If required columns are missing or numeric parsing fails.
    UnitDetectionError
        If any physical column lacks a valid pressure, volume, temperature, or angle unit.
    PhysicalBoundsError
        If converted $P \\le 0\\,\\text{Pa}$, $V \\le 0\\,\\text{m}^3$, or $T \\le 0\\,\\text{K}$.
    """
    spec = check_column_map(columns, THERMO_FIELDS)
    data = read_columns(source)

    ca_deg, ca_unit = resolve_scaled(
        data, _CA_ALIASES, ANGLE_TO_DEG, "crank_angle", override=spec.get("crank_angle")
    )
    pres_pa, p_unit = resolve_scaled(
        data, _PRESSURE_ALIASES, PRESSURE_TO_PA, "pressure", override=spec.get("pressure")
    )
    vol_m3, v_unit = resolve_scaled(
        data, _VOLUME_ALIASES, VOLUME_TO_M3, "volume", override=spec.get("volume")
    )
    temp_k, t_unit = resolve_temperature(data, _TEMP_ALIASES, required=False, override=spec.get("temperature"))
    time_s, time_unit = resolve_scaled(
        data, _TIME_ALIASES, TIME_TO_S, "time", required=False, override=spec.get("time")
    )
    mass_kg, m_unit = resolve_scaled(
        data, _MASS_ALIASES, MASS_TO_KG, "trapped_mass", required=False,
        override=spec.get("trapped_mass"),
    )
    wall_ht, ht_unit = resolve_scaled(
        data, _WALL_HEAT_LOSS_ALIASES, HEAT_RATE_TO_J_PER_DEG, "wall_heat_loss",
        required=False, override=spec.get("wall_heat_loss"),
    )

    assert ca_deg is not None and pres_pa is not None and vol_m3 is not None
    assert ca_unit is not None and p_unit is not None and v_unit is not None

    if np.any(pres_pa <= 0.0):
        raise PhysicalBoundsError("Converted cylinder pressure contains values <= 0 Pa.")
    if np.any(vol_m3 <= 0.0):
        raise PhysicalBoundsError("Converted cylinder volume contains values <= 0 m^3.")
    if temp_k is not None and np.any(temp_k <= 0.0):
        raise PhysicalBoundsError("Converted cylinder temperature contains values <= 0 K.")
    if mass_kg is not None and np.any(mass_kg <= 0.0):
        raise PhysicalBoundsError("Converted trapped gas mass contains values <= 0 kg.")

    units: dict[str, str] = {
        "crank_angle": ca_unit,
        "pressure": p_unit,
        "volume": v_unit,
    }
    if t_unit is not None:
        units["temperature"] = t_unit
    if time_unit is not None:
        units["time"] = time_unit
    if m_unit is not None:
        units["trapped_mass"] = m_unit
    if ht_unit is not None:
        units["wall_heat_loss"] = ht_unit

    return ForteThermoData(
        crank_angle_deg=ca_deg,
        crank_angle_rad=np.deg2rad(ca_deg),
        pressure_pa=pres_pa,
        volume_m3=vol_m3,
        temperature_k=temp_k,
        time_s=time_s,
        trapped_mass_kg=mass_kg,
        wall_heat_loss_j_per_deg=wall_ht,
        source_units=units,
    )


def parse_spray_csv(
    source: Path | str | IO[str],
    *,
    rpm: float | None = None,
    columns: ColumnMap | None = None,
) -> ForteSprayData:
    """Parse ANSYS Forte ``spray.csv`` and convert penetration/time arrays to SI.

    Converts liquid/vapor penetration and droplet SMD to meters [m] and time to
    seconds [s] for Hiroyasu & Arai (1990) and Naber & Siebers (1996) scaling validation.
    When ``Time`` is absent from ``spray.csv``, elapsed time is computed from
    crank angle via $\\Delta t = (\\theta - \\theta_0) / (6\\,\\text{RPM})$.

    Parameters
    ----------
    source : Path | str | IO[str]
        Filesystem path or text stream of an ANSYS Forte ``spray.csv`` export.
    rpm : float | None, optional
        Engine speed $N$ [rev/min] used to convert crank angle to seconds [s]
        only when an explicit ``Time`` column is absent.
    columns : ColumnMap | None, optional
        Explicit header (and unit) per canonical field of :data:`SPRAY_FIELDS`.

    Returns
    -------
    ForteSprayData
        Frozen SI-normalized spray evolution dataset (s, m, kg, deg/rad).
    """
    spec = check_column_map(columns, SPRAY_FIELDS)
    data = read_columns(source)

    liq_m, liq_unit = resolve_scaled(
        data, _LIQ_PEN_ALIASES, LENGTH_TO_M, "liquid_penetration",
        override=spec.get("liquid_penetration"),
    )
    vap_m, vap_unit = resolve_scaled(
        data, _VAP_PEN_ALIASES, LENGTH_TO_M, "vapor_penetration", required=False,
        override=spec.get("vapor_penetration"),
    )
    smd_m, smd_unit = resolve_scaled(
        data, _SMD_ALIASES, LENGTH_TO_M, "smd", required=False, override=spec.get("smd")
    )
    time_s, time_unit = resolve_scaled(
        data, _TIME_ALIASES, TIME_TO_S, "time", required=False, override=spec.get("time")
    )
    ca_deg, ca_unit = resolve_scaled(
        data, _CA_ALIASES, ANGLE_TO_DEG, "crank_angle", required=False,
        override=spec.get("crank_angle"),
    )
    inj_kg, inj_unit = resolve_scaled(
        data, _INJ_MASS_ALIASES, MASS_TO_KG, "injected_mass", required=False,
        override=spec.get("injected_mass"),
    )

    assert liq_m is not None and liq_unit is not None

    if time_s is None:
        if ca_deg is None or rpm is None:
            raise ForteParseError(
                "spray.csv lacks a 'Time' column; provide crank angle column and rpm > 0."
            )
        if rpm <= 0.0:
            raise PhysicalBoundsError("Engine speed rpm must be strictly positive (> 0).")
        time_s = (ca_deg - ca_deg[0]) / (6.0 * rpm)
        time_unit = "derived_from_ca_rpm"

    if np.any(liq_m < 0.0):
        raise PhysicalBoundsError("Liquid spray penetration cannot be negative (< 0 m).")
    if vap_m is not None and np.any(vap_m < 0.0):
        raise PhysicalBoundsError("Vapor spray penetration cannot be negative (< 0 m).")
    if smd_m is not None and np.any(smd_m < 0.0):
        raise PhysicalBoundsError("Droplet SMD cannot be negative (< 0 m).")
    if inj_kg is not None and np.any(inj_kg < 0.0):
        raise PhysicalBoundsError("Cumulative injected fuel mass cannot be negative (< 0 kg).")

    assert time_unit is not None
    units: dict[str, str] = {"time": time_unit, "liquid_penetration": liq_unit}
    if vap_unit is not None:
        units["vapor_penetration"] = vap_unit
    if smd_unit is not None:
        units["smd"] = smd_unit
    if ca_unit is not None:
        units["crank_angle"] = ca_unit
    if inj_unit is not None:
        units["injected_mass"] = inj_unit

    return ForteSprayData(
        time_s=time_s,
        liquid_penetration_m=liq_m,
        vapor_penetration_m=vap_m,
        smd_m=smd_m,
        crank_angle_deg=ca_deg,
        crank_angle_rad=np.deg2rad(ca_deg) if ca_deg is not None else None,
        injected_mass_kg=inj_kg,
        source_units=units,
    )


def parse_dynamic_csv(
    source: Path | str | IO[str],
    *,
    columns: ColumnMap | None = None,
) -> ForteDynamicData:
    """Parse ANSYS Forte ``dynamic.csv`` AMR / mesh statistics into SI units.

    Extracts active computational cell count $N_i$ and optional mean cell volume
    $\\Delta V_{\\text{mean}}$ [$\\text{m}^3$] for ASME V&V 20-2009 representative
    grid size calculation $h_i = (N_1 / N_i)^{1/3}$ or $(\\Delta V_{\\text{mean}})^{1/3}$
    (Celik et al., 2008).

    Parameters
    ----------
    source : Path | str | IO[str]
        Filesystem path or text stream of an ANSYS Forte ``dynamic.csv`` export.
    columns : ColumnMap | None, optional
        Explicit header (and unit) per canonical field of :data:`DYNAMIC_FIELDS`.

    Returns
    -------
    ForteDynamicData
        Frozen SI-normalized dynamic mesh history.
    """
    spec = check_column_map(columns, DYNAMIC_FIELDS)
    data = read_columns(source)

    found = locate(data, _CELL_COUNT_ALIASES, "cell_count", spec.get("cell_count"), True)
    assert found is not None
    alias, cell_count, raw_u = found
    if raw_u not in ("", "-", "count", "cells", "none"):
        raise UnitDetectionError(
            f"Cell count column '{alias}' must be dimensionless, got '{raw_u}'."
        )
    cell_unit = raw_u or "dimensionless"
    if np.any(cell_count <= 0.0):
        raise PhysicalBoundsError("Computational cell count must be strictly positive (> 0).")

    ca_deg, ca_unit = resolve_scaled(
        data, _CA_ALIASES, ANGLE_TO_DEG, "crank_angle", required=False,
        override=spec.get("crank_angle"),
    )
    time_s, time_unit = resolve_scaled(
        data, _TIME_ALIASES, TIME_TO_S, "time", required=False, override=spec.get("time")
    )
    mean_vol_m3, vol_unit = resolve_scaled(
        data, _CELL_VOL_ALIASES, VOLUME_TO_M3, "mean_cell_volume", required=False,
        override=spec.get("mean_cell_volume"),
    )
    min_size_m, size_unit = resolve_scaled(
        data, _MIN_SIZE_ALIASES, LENGTH_TO_M, "min_cell_size", required=False,
        override=spec.get("min_cell_size"),
    )

    if mean_vol_m3 is not None and np.any(mean_vol_m3 <= 0.0):
        raise PhysicalBoundsError("Mean cell volume must be strictly positive (> 0 m^3).")
    if min_size_m is not None and np.any(min_size_m <= 0.0):
        raise PhysicalBoundsError("Minimum cell size must be strictly positive (> 0 m).")

    units: dict[str, str] = {"cell_count": cell_unit}
    if ca_unit is not None:
        units["crank_angle"] = ca_unit
    if time_unit is not None:
        units["time"] = time_unit
    if vol_unit is not None:
        units["mean_cell_volume"] = vol_unit
    if size_unit is not None:
        units["min_cell_size"] = size_unit

    return ForteDynamicData(
        cell_count=cell_count,
        crank_angle_deg=ca_deg,
        time_s=time_s,
        mean_cell_volume_m3=mean_vol_m3,
        min_cell_size_m=min_size_m,
        source_units=units,
    )

