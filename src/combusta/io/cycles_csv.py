"""Reader for tables with the cylinder pressure of many consecutive cycles.

Two layouts are read, with the header, unit, and column-mapping rules of
:mod:`combusta.io.trace_csv`:

* **columns**: one crank-angle column and one pressure column per cycle. The headers are a
  number (``12``), ``Cycle 12``, or a pressure name with a number (``Pressure 12``,
  ``Cylinder Pressure Cycle 12``). Repeated pressure headers are numbered in file order.
* **rows**: a cycle-number, a crank-angle, and a pressure column, one row per sample.

The pressure may be relative and even negative, as a piezoelectric transducer gives it; the
absolute level is set afterwards (:mod:`combusta.multicycle`). All cycles must have the same
crank angles, so incomplete cycles at the start or end of a recording are an error. Columns
that are not used are returned by name.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
import re
from typing import IO, Final, Literal

import numpy as np
from numpy.typing import NDArray

from combusta.constants import ANGLE_TO_DEG, PRESSURE_TO_PA
from combusta.exceptions import ForteParseError
from combusta.io.forte_parser import (
    THERMO_FIELDS,
    ColumnMap,
    ColumnSpec,
    _check_column_map,
    _locate,
    _normalize_name,
    _read_raw_columns,
    _resolve_scaled,
)

FloatArray = NDArray[np.float64]

CYCLE_FIELDS: Final[Mapping[str, tuple[str, ...]]] = {
    "crank_angle": THERMO_FIELDS["crank_angle"],
    "pressure": THERMO_FIELDS["pressure"],
    "cycle": ("cycle", "cycle_number", "cycle_no", "cycle_nr", "cycle_index", "cycle_id"),
}
"""Canonical fields of a multi-cycle table and the header aliases searched for each."""

ANGLE_TOLERANCE_DEG: Final[float] = 1.0e-6
"""Largest crank-angle difference between cycles that counts as the same grid [deg]."""


@dataclass(frozen=True, slots=True)
class CycleTableData:
    """Cylinder pressure of consecutive cycles in SI units.

    Attributes
    ----------
    crank_angle_deg : NDArray[np.float64]
        Common crank angles [deg], shape ``(n_theta,)``.
    pressure_pa : NDArray[np.float64]
        Pressure as recorded [Pa], shape ``(n_cycles, n_theta)``, in file order.
    cycle_numbers : tuple[int, ...]
        Cycle numbers of the file.
    layout : {"columns", "rows"}
        Layout of the file.
    source_units : dict[str, str]
        Unit tokens of crank angle and pressure.
    ignored_columns : tuple[str, ...]
        Normalized names of the columns that were not used.
    """

    crank_angle_deg: FloatArray
    pressure_pa: FloatArray
    cycle_numbers: tuple[int, ...]
    layout: Literal["columns", "rows"]
    source_units: dict[str, str]
    ignored_columns: tuple[str, ...]


def _cycle_columns(names: list[str], override: ColumnSpec | None) -> dict[int, list[str]]:
    """Names of the pressure columns by cycle number."""
    if override is None:
        bases = "|".join(CYCLE_FIELDS["pressure"])
        pattern = re.compile(rf"(?:(?:{bases})|(?:(?:{bases})_)?cycle_(?P<a>\d+)|(?:{bases})_(?P<b>\d+)|(?P<c>\d+))")
    else:
        base = re.escape(_normalize_name(override.column))
        pattern = re.compile(rf"{base}(?:_(?:cycle_)?(?P<a>\d+))?(?P<b>)(?P<c>)")
    found: dict[int, list[str]] = {}
    for name in names:
        match = pattern.fullmatch(name)
        if match:
            number = next((int(g) for g in match.group("a", "b", "c") if g), 1)
            found.setdefault(number, []).append(name)
    return found


def parse_cycles_csv(source: Path | str | IO[str], *, columns: ColumnMap | None = None) -> CycleTableData:
    """Read a multi-cycle pressure table; the layout follows from the presence of a cycle column.

    Parameters
    ----------
    source : Path | str | IO[str]
        Filesystem path or text stream.
    columns : ColumnMap | None, optional
        Explicit header (and unit) per field of :data:`CYCLE_FIELDS`. With one column per
        cycle, ``pressure`` names the common part of the headers: ``"Zyl1"`` stands for
        ``Zyl1_1``, ``Zyl1_2``, and so on.

    Raises
    ------
    ForteParseError
        Missing columns, fewer than two cycles, or cycles with different crank angles.
    UnitDetectionError
        Missing or unknown unit of a used column.
    """
    spec = _check_column_map(columns, CYCLE_FIELDS)
    data = _read_raw_columns(source)
    located = _locate(data, CYCLE_FIELDS["crank_angle"], "crank_angle", spec.get("crank_angle"), True)
    theta, theta_unit = _resolve_scaled(data, CYCLE_FIELDS["crank_angle"], ANGLE_TO_DEG, "crank_angle",
                                        override=spec.get("crank_angle"))
    assert located is not None and theta is not None and theta_unit is not None
    used = {located[0]}
    layout: Literal["columns", "rows"]
    cycle = _locate(data, CYCLE_FIELDS["cycle"], "cycle", spec.get("cycle"), False)
    if cycle is not None:
        layout = "rows"
        pressure_column = _locate(data, CYCLE_FIELDS["pressure"], "pressure", spec.get("pressure"), True)
        values, unit = _resolve_scaled(data, CYCLE_FIELDS["pressure"], PRESSURE_TO_PA, "pressure",
                                       override=spec.get("pressure"))
        assert pressure_column is not None and values is not None and unit is not None
        used |= {cycle[0], pressure_column[0]}
        theta, pressure, numbers = _from_rows(cycle[1], theta, values)
    else:
        layout = "columns"
        names = _cycle_columns([n for n in data if n not in used], spec.get("pressure"))
        repeated = {number: cols for number, cols in names.items() if len(cols) > 1}
        if repeated:
            raise ForteParseError(f"Cycles with more than one column: {repeated}.")
        if len(names) < 2:
            raise ForteParseError(
                f"Found {len(names)} pressure columns of single cycles, but at least two cycles are needed. "
                f"Available columns: {sorted(data)}. Map the common part of the headers with 'pressure'.")
        unit_override = None if spec.get("pressure") is None else spec["pressure"].unit
        rows, units = [], set()
        for (name,) in names.values():
            row, unit = _resolve_scaled(data, (name,), PRESSURE_TO_PA, "pressure",
                                        override=ColumnSpec(name, unit_override))
            rows.append(row)
            units.add(str(unit))
            used.add(name)
        unit = ", ".join(sorted(units))
        pressure, numbers = np.vstack(rows), tuple(names)
    if np.any(np.diff(theta) <= 0.0):
        raise ForteParseError("The crank angle of a cycle must be strictly increasing.")
    return CycleTableData(
        crank_angle_deg=theta, pressure_pa=np.asarray(pressure, dtype=np.float64), cycle_numbers=numbers,
        layout=layout, source_units={"crank_angle": theta_unit, "pressure": unit},
        ignored_columns=tuple(n for n in data if n not in used),
    )


def _from_rows(
    cycle: FloatArray, theta: FloatArray, pressure: FloatArray
) -> tuple[FloatArray, FloatArray, tuple[int, ...]]:
    """Common crank angles, pressure per cycle, and cycle numbers in the order of the file."""
    if np.any(cycle != np.round(cycle)):
        raise ForteParseError("The cycle column must hold whole numbers.")
    labels, first, inverse = np.unique(cycle, return_index=True, return_inverse=True)
    if labels.size < 2:
        raise ForteParseError("Found one cycle, but at least two cycles are needed.")
    rows = np.argsort(inverse, kind="stable")  # samples of a cycle stay in file order
    parts = np.split(rows, np.cumsum(np.bincount(inverse))[:-1])
    order = np.argsort(first)
    # The grid that most cycles share in length; the first of them defines the angles.
    sizes = np.array([parts[i].size for i in order])
    usual = int(np.bincount(sizes).argmax()) if np.unique(sizes).size < sizes.size else int(sizes.max())
    grid = theta[parts[order[int(np.argmax(sizes == usual))]]]
    different = [int(labels[i]) for i in order if parts[i].size != grid.size
                 or np.any(np.abs(theta[parts[i]] - grid) > ANGLE_TOLERANCE_DEG)]
    if different:
        shown = str(different[:10]) + (" and more" if len(different) > 10 else "")
        raise ForteParseError(f"Cycles {shown} do not have the crank angles of the other cycles. Remove incomplete "
                              "cycles at the start and end of the recording.")
    return grid, np.vstack([pressure[parts[i]] for i in order]), tuple(int(labels[i]) for i in order)
