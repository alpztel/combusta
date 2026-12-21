"""Shared reading of text tables: headers, units, and column matching.

All readers of :mod:`combusta.io` use this module. A table has one header row with inline
units (``"Pressure [bar]"``) or a header row followed by a unit row, then numbers. Headers are
normalized to lower case with underscores and are found by a list of aliases or by an explicit
:class:`ColumnSpec`. The functions are internal building blocks; use the readers instead.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
import re
from typing import IO, Final, TypeAlias

import numpy as np
from numpy.typing import NDArray
import pandas as pd

from combusta.constants import TEMP_TO_K
from combusta.exceptions import ForteParseError, UnitDetectionError

FloatArray = NDArray[np.float64]
Columns: TypeAlias = dict[str, tuple[FloatArray, str]]
"""Values and unit token by normalized column name."""

HEADER_UNIT_RE: Final[re.Pattern[str]] = re.compile(
    r"^(.*?)\s*(?:\[([^\]]*)\]|\(([^)]*)\))\s*$"
)


@dataclass(frozen=True, slots=True)
class TableFormat:
    """What differs between the text tables: comments, delimiter, and the wording of errors.

    Attributes
    ----------
    comments : tuple[str, ...]
        Prefixes of comment lines.
    whitespace : bool
        Whether a header without a comma means a table delimited by whitespace.
    table, column : str
        Names of the table and of a column in error messages.
    non_numeric, column_count : str
        Error messages with ``{error}``, and with ``{headers}`` and ``{columns}``.
    """

    comments: tuple[str, ...] = ("#",)
    whitespace: bool = False
    table: str = "CSV"
    column: str = "Column"
    non_numeric: str = "Non-numeric entries detected in data block: {error}"
    column_count: str = "Column count mismatch: {headers} headers vs {columns} data columns."


CSV_FORMAT: Final[TableFormat] = TableFormat()
"""Comma-separated exports with ``#`` comments."""


@dataclass(frozen=True, slots=True)
class ColumnSpec:
    """Explicit location of one canonical field in a CSV export.

    Parameters
    ----------
    column : str
        Header name as written in the file, with or without its unit in brackets or
        parentheses (``"In-cylinder volume (cm3)"`` or ``"In-cylinder volume"``).
        Matching ignores case and treats runs of non-alphanumeric characters as one
        underscore, so ``"Cyl. Pressure"`` and ``"cyl_pressure"`` are equivalent.
    unit : str | None, default=None
        Unit token (for example ``"MPa"``) that overrides the unit in the header. Required
        when the file has no unit for this column.
    """

    column: str
    unit: str | None = None

    def __post_init__(self) -> None:
        if not normalize_name(self.column):
            raise ValueError("ColumnSpec.column must contain at least one letter or digit.")


ColumnMap: TypeAlias = Mapping[str, ColumnSpec | str]
"""Canonical field name -> :class:`ColumnSpec` or bare header name."""


def check_column_map(columns: ColumnMap | None, allowed: Mapping[str, tuple[str, ...]]) -> dict[str, ColumnSpec]:
    """Column map with every entry as :class:`ColumnSpec`; unknown fields are an error."""
    if columns is None:
        return {}
    unknown = sorted(set(columns) - set(allowed))
    if unknown:
        raise ValueError(f"Unknown field(s) {unknown} in column map; expected a subset of {sorted(allowed)}.")
    return {
        field: spec if isinstance(spec, ColumnSpec) else ColumnSpec(column=spec)
        for field, spec in columns.items()
    }


def normalize_name(raw_name: str) -> str:
    """Lower-case name with runs of other characters as one underscore."""
    return re.sub(r"[^a-z0-9]+", "_", raw_name.strip().lower()).strip("_")


def normalize_unit(raw_unit: str) -> str:
    """Unit token without brackets and spaces, in ASCII notation."""
    return (
        raw_unit.strip()
        .strip("[]()")
        .strip()
        .replace("³", "^3")
        .replace("²", "^2")
        .replace("µ", "u")
        .replace("μ", "u")
        .replace("°", "")
        .replace(" ", "")
    )


def _is_numeric(tokens: list[str]) -> bool:
    """Whether every non-empty token is a number; an empty cell does not make a unit row."""
    values = [tok for tok in tokens if tok]
    try:
        for tok in values:
            float(tok)
    except ValueError:
        return False
    return bool(values)


def read_text(source: Path | str | IO[str]) -> str:
    """Text of a file path or stream, without a byte-order mark."""
    return Path(source).read_text(encoding="utf-8-sig") if isinstance(source, (str, Path)) else source.read()


def read_columns(source: Path | str | IO[str], table: TableFormat = CSV_FORMAT) -> Columns:
    """Columns of a table by normalized name."""
    return read_table(source, table)[0]


def read_table(source: Path | str | IO[str], table: TableFormat = CSV_FORMAT) -> tuple[Columns, list[str]]:
    """Columns of a table by normalized name, and its headers as written.

    A header that appears twice gets a numeric suffix in file order (``pressure``,
    ``pressure_2``), so no column replaces another one.
    """
    lines = [ln.strip() for ln in read_text(source).splitlines()
             if ln.strip() and not ln.lstrip().startswith(table.comments)]
    if len(lines) < 2:
        raise ForteParseError(f"{table.table} contains insufficient header/data rows.")
    delimiter = r"\s+" if table.whitespace and "," not in lines[0] else ","

    def split(line: str) -> list[str]:
        return [tok.strip() for tok in (line.split(",") if delimiter == "," else line.split())]

    header_tokens, second = split(lines[0]), split(lines[1])
    has_unit_row = not _is_numeric(second)
    if has_unit_row and len(lines) < 3:
        raise ForteParseError(f"{table.table} contains header and unit rows but zero numeric rows.")
    unit_row_tokens = second if has_unit_row else [""] * len(header_tokens)

    try:
        df = pd.read_csv(StringIO("\n".join(lines[2 if has_unit_row else 1:])), header=None, sep=delimiter,
                         dtype=np.float64, skipinitialspace=True)
    except ValueError as exc:
        raise ForteParseError(table.non_numeric.format(error=exc)) from exc
    if df.shape[1] != len(header_tokens):
        raise ForteParseError(table.column_count.format(headers=len(header_tokens), columns=df.shape[1]))

    columns: Columns = {}
    for idx, raw_hdr in enumerate(header_tokens):
        match = HEADER_UNIT_RE.match(raw_hdr)
        if match:
            col_name = normalize_name(match.group(1))
            inline_unit = match.group(2) if match.group(2) is not None else (match.group(3) or "")
        else:
            col_name = normalize_name(raw_hdr)
            inline_unit = ""

        row_unit = unit_row_tokens[idx] if idx < len(unit_row_tokens) else ""
        unit_token = normalize_unit(inline_unit or row_unit)
        arr: FloatArray = df.iloc[:, idx].to_numpy(dtype=np.float64, copy=True)
        if not np.all(np.isfinite(arr)):
            raise ForteParseError(f"{table.column} '{col_name}' contains NaN or infinite values.")
        if col_name in columns:
            # Repeated headers (e.g. one "Pressure" per region) get a numeric suffix in
            # file order, "pressure", "pressure_2", ..., so no column is silently dropped.
            suffix = 2
            while f"{col_name}_{suffix}" in columns:
                suffix += 1
            col_name = f"{col_name}_{suffix}"
        columns[col_name] = (arr, unit_token)

    return columns, header_tokens


def locate(
    columns: Columns,
    aliases: tuple[str, ...],
    canonical_name: str,
    override: ColumnSpec | None,
    required: bool,
) -> tuple[str, FloatArray, str] | None:
    """Name, values, and unit of a column, found by explicit spec or by alias."""
    if override is not None:
        name = normalize_name(override.column)
        if name not in columns:
            # The header may be given as written in the file, unit included.
            match = HEADER_UNIT_RE.match(override.column)
            if match:
                name = normalize_name(match.group(1))
        if name not in columns:
            raise ForteParseError(
                f"Column '{override.column}' mapped to '{canonical_name}' not found. "
                f"Available columns: {sorted(columns)}."
            )
        raw_arr, unit = columns[name]
        return name, raw_arr, normalize_unit(override.unit) if override.unit else unit
    for alias in aliases:
        if alias in columns:
            raw_arr, unit = columns[alias]
            return alias, raw_arr, unit
    if required:
        raise ForteParseError(
            f"Required '{canonical_name}' column not found. Checked aliases: {aliases}. "
            f"Available columns: {sorted(columns)}. Map it explicitly with "
            f"columns={{'{canonical_name}': ColumnSpec('<header>', '<unit>')}}."
        )
    return None


def resolve_scaled(
    columns: Columns,
    aliases: tuple[str, ...],
    scale_map: dict[str, float],
    canonical_name: str,
    *,
    required: bool = True,
    override: ColumnSpec | None = None,
) -> tuple[FloatArray | None, str | None]:
    """Values in SI units and the unit token of a column, or ``(None, None)``."""
    found = locate(columns, aliases, canonical_name, override, required)
    if found is None:
        return None, None
    alias, raw_arr, unit = found
    if not unit or unit not in scale_map:
        raise UnitDetectionError(
            f"Column '{alias}' ({canonical_name}) has missing or invalid unit "
            f"'{unit}'. Expected one of {sorted(scale_map.keys())}."
        )
    return raw_arr * scale_map[unit], unit


def resolve_temperature(
    columns: Columns,
    aliases: tuple[str, ...],
    *,
    required: bool = False,
    override: ColumnSpec | None = None,
) -> tuple[FloatArray | None, str | None]:
    """Temperature in K and its unit token, or ``(None, None)``."""
    found = locate(columns, aliases, "temperature", override, required)
    if found is None:
        return None, None
    alias, raw_arr, unit = found
    if not unit or unit not in TEMP_TO_K:
        raise UnitDetectionError(
            f"Temperature column '{alias}' has missing or invalid unit '{unit}'. "
            f"Expected one of {sorted(TEMP_TO_K.keys())}."
        )
    scale, offset = TEMP_TO_K[unit]
    return raw_arr * scale + offset, unit
