"""Reader for the cylinder averages of CONVERGE CFD (``thermo.out``, ``thermo_region<n>.out``).

CONVERGE writes whitespace-separated tables. The header is a block of comment lines; one of
them holds the column names and the next one the units in parentheses::

    #           Crank         Pressure  ...    Integrated_HR          HR_Rate
    #           (DEG)            (MPa)  ...              (J)          (J/DEG)

``thermo.out`` averages the whole domain. If ports are part of it, use the file of the cylinder
region. The files contain no wall heat loss. Older versions label the heat-release rate of
crank-angle runs ``(J/time)``; the reader uses the accumulated heat release instead.

The format was checked on published files of the versions 2.3.29, 3.0.22, and 4.0.3.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from io import StringIO
import math
from pathlib import Path
from typing import IO, Final

import numpy as np

from combusta.constants import ANGLE_TO_DEG, MASS_TO_KG, PRESSURE_TO_PA, VOLUME_TO_M3
from combusta.exceptions import ForteParseError, PhysicalBoundsError
from combusta.io.table import Columns, FloatArray, normalize_name, normalize_unit, read_text, resolve_scaled, resolve_temperature

CONVERGE_SIGNATURE: Final[str] = "# CONVERGE"
"""Start of the first line of every CONVERGE output table."""

CONVERGE_FIELDS: Final[Mapping[str, tuple[str, ...]]] = {
    "crank_angle": ("crank",), "pressure": ("pressure",), "volume": ("volume",), "temperature": ("mean_temp",),
    "trapped_mass": ("mass",), "accumulated_heat_release": ("integrated_hr",),
}
"""Fields of ``thermo.out`` and the column that holds each of them."""


@dataclass(frozen=True, slots=True)
class ConvergeThermoData:
    """Cylinder averages of one engine cycle in SI units.

    Attributes
    ----------
    crank_angle_deg : NDArray[np.float64]
        Crank angle [deg ATDC], with the firing TDC of the selected cycle at 0.
    pressure_pa, volume_m3, temperature_k, mass_kg : NDArray[np.float64]
        Mean pressure [Pa], volume [m^3], mean temperature [K], and mass [kg].
    accumulated_heat_release_j : NDArray[np.float64]
        Chemical heat release accumulated from the first row of the cycle [J].
    source_units : dict[str, str]
        Unit tokens of the file, per field.
    """

    crank_angle_deg: FloatArray
    pressure_pa: FloatArray
    volume_m3: FloatArray
    temperature_k: FloatArray
    mass_kg: FloatArray
    accumulated_heat_release_j: FloatArray
    source_units: dict[str, str]


def read_converge_table(source: Path | str | IO[str]) -> tuple[Columns, list[str]]:
    """Columns of a CONVERGE output table by normalized name, and its headers as written."""
    lines = read_text(source).splitlines()
    header = [line.lstrip()[1:].split() for line in lines if line.lstrip().startswith("#")]
    names, units = next(
        ((above, below) for above, below in zip(header, header[1:])
         if below and len(above) == len(below) and all(u.startswith("(") and u.endswith(")") for u in below)), ([], []))
    if not names:
        raise ForteParseError("CONVERGE output: no header line with column names above a line with units in parentheses.")
    rows = "\n".join(line for line in lines if line.strip() and not line.lstrip().startswith("#"))
    if not rows:
        raise ForteParseError("CONVERGE output contains no data rows.")
    try:
        data = np.loadtxt(StringIO(rows), dtype=np.float64, ndmin=2)
    except ValueError as exc:
        raise ForteParseError(f"CONVERGE output: {exc}") from exc
    if data.shape[1] != len(names):
        raise ForteParseError(f"CONVERGE output: {len(names)} column names but {data.shape[1]} data columns.")
    if not np.all(np.isfinite(data)):
        raise ForteParseError("CONVERGE output contains NaN or infinite values.")
    return {normalize_name(n): (data[:, i].copy(), normalize_unit(u)) for i, (n, u) in enumerate(zip(names, units))}, names


def parse_converge_thermo(source: Path | str | IO[str], *, cycle: int | None = None) -> ConvergeThermoData:
    """Read one engine cycle of a ``thermo.out`` or ``thermo_region<n>.out`` file.

    Parameters
    ----------
    source : Path | str | IO[str]
        Filesystem path or text stream.
    cycle : int | None
        Cycle to read: rows from ``720 cycle - 360`` to ``720 cycle + 360`` deg, shifted so that
        firing TDC lies at 0. Required if the file contains more than one firing TDC.

    Raises
    ------
    ForteParseError
        Not a CONVERGE table, a run over time instead of crank angle, missing columns, or a
        cycle that the file does not contain.
    """
    columns, names = read_converge_table(source)
    if normalize_name(names[0]) != "crank":
        raise ForteParseError(f"The first column is '{names[0]}', not 'Crank': the run was calculated over time, "
                              "not over the crank angle of an engine.")
    found = {
        "crank_angle": resolve_scaled(columns, CONVERGE_FIELDS["crank_angle"], ANGLE_TO_DEG, "crank_angle"),
        "pressure": resolve_scaled(columns, CONVERGE_FIELDS["pressure"], PRESSURE_TO_PA, "pressure"),
        "volume": resolve_scaled(columns, CONVERGE_FIELDS["volume"], VOLUME_TO_M3, "volume"),
        "temperature": resolve_temperature(columns, CONVERGE_FIELDS["temperature"], required=True),
        "trapped_mass": resolve_scaled(columns, CONVERGE_FIELDS["trapped_mass"], MASS_TO_KG, "trapped_mass"),
        "accumulated_heat_release": resolve_scaled(columns, CONVERGE_FIELDS["accumulated_heat_release"], {"J": 1.0},
                                                   "accumulated_heat_release"),
    }
    values = {}
    for name, (array, _) in found.items():
        assert array is not None
        values[name] = array
    theta = values["crank_angle"]
    if np.any(np.diff(theta) <= 0.0):
        raise ForteParseError("CONVERGE output: the crank angle must increase from row to row (restarted run?).")
    present = [k for k in range(math.floor(theta[0] / 720.0), math.ceil(theta[-1] / 720.0) + 1) if theta[0] < 720.0 * k < theta[-1]]
    covered = f"The file covers {theta[0]:g} to {theta[-1]:g} deg"
    if cycle is None:
        if len(present) != 1:
            raise ForteParseError(f"{covered} with {len(present)} firing TDCs (multiples of 720 deg). "
                                  + (f"Select one with cycle = {' or '.join(map(str, present))}." if present else "None can be analyzed."))
        cycle = present[0]
    elif cycle not in present:
        raise ForteParseError(f"{covered} and has no firing TDC at {720 * cycle:g} deg (cycle = {cycle}).")
    centre = 720.0 * cycle
    rows = (theta >= centre - 360.0) & (theta < centre + 360.0)
    part = {name: np.asarray(array[rows], dtype=np.float64) for name, array in values.items()}
    for name in ("pressure", "volume", "temperature", "trapped_mass"):
        if np.any(part[name] <= 0.0):
            raise PhysicalBoundsError(f"CONVERGE output: {name} must be > 0.")
    heat = part["accumulated_heat_release"]
    return ConvergeThermoData(
        crank_angle_deg=part["crank_angle"] - centre, pressure_pa=part["pressure"], volume_m3=part["volume"],
        temperature_k=part["temperature"], mass_kg=part["trapped_mass"], accumulated_heat_release_j=heat - heat[0],
        source_units={name: str(unit) for name, (_, unit) in found.items()})
