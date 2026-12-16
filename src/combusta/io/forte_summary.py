"""Reader for the scalar cycle summary of ANSYS Forte (``engine_summary.csv``).

The file holds one ``label [unit], value`` pair per line (for example
``IMEP [MPa],            0.45857``). Its values are the solver's own cycle results and
serve as an independent cross-check of Combusta's analysis of the crank-angle traces.

Forte writes the burn-point crank angles (``CA ATDC @ 50% Heat Release [deg]``) on a
0-720 deg cycle, so an angle 5.4 deg before TDC appears as 714.6. They are mapped to
(-360, 360] deg ATDC here.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
import re
from typing import IO, Final

from combusta.exceptions import ForteParseError

_LINE_RE: Final[re.Pattern[str]] = re.compile(r"^\s*(?P<label>.*?)\s*(?:\[(?P<unit>[^\]]*)\])?\s*,\s*(?P<value>\S+)\s*$")

_TO_SI: Final[Mapping[str, float]] = {
    "MPa": 1.0e6, "kPa": 1.0e3, "bar": 1.0e5, "Pa": 1.0,
    "kJ": 1.0e3, "J": 1.0,
    "kW": 1.0e3, "W": 1.0,
    "g": 1.0e-3, "kg": 1.0,
    "cm3": 1.0e-6, "cm": 1.0e-2, "mm": 1.0e-3, "m": 1.0,
    "K": 1.0, "deg": 1.0, "": 1.0,
}
"""Factors to SI for units of simple quantities (not for ratios such as ``per kW-h``)."""

_CA_PREFIX: Final[str] = "CA ATDC @"
_RATIO_RE: Final[re.Pattern[str]] = re.compile(r"\bper (kW|kg)")
"""Labels of specific quantities (``per kW-h``, ``per kg-fuel``) whose unit is only the numerator."""


@dataclass(frozen=True, slots=True)
class ForteEngineSummary:
    """Scalar results of one Forte run, as written in ``engine_summary.csv``.

    Attributes
    ----------
    values : Mapping[str, float]
        Value per label, in the file's units; crank angles mapped to (-360, 360] deg ATDC.
    units : Mapping[str, str]
        Unit per label as written in brackets (empty if none).
    """

    values: Mapping[str, float]
    units: Mapping[str, str]

    def value(self, label: str) -> float:
        """Value of ``label`` (without the unit) in the file's unit."""
        try:
            return self.values[label]
        except KeyError:
            raise KeyError(f"'{label}' not in engine summary; available: {sorted(self.values)}") from None

    def si(self, label: str) -> float:
        """Value of ``label`` converted to SI (Pa, J, W, kg, m, m^3, K, deg)."""
        unit = self.units[label] if label in self.units else ""
        if unit not in _TO_SI or _RATIO_RE.search(label):
            raise ValueError(f"No SI conversion for '{label}' [{unit}].")
        return self.value(label) * _TO_SI[unit]

    def burn_angle_deg(self, percent: int) -> float:
        """Crank angle [deg ATDC] at ``percent`` % of the solver's cumulative heat release."""
        return self.value(f"{_CA_PREFIX} {percent}% Heat Release")

    @property
    def imep_pa(self) -> float:
        """Gross IMEP [Pa] as reported by the solver."""
        return self.si("IMEP")

    @property
    def p_max_pa(self) -> float:
        """Peak pressure [Pa]."""
        return self.si("Max Pressure")

    @property
    def gross_indicated_work_j(self) -> float:
        """Gross indicated work [J]."""
        return self.si("Gross Indicated Work")

    @property
    def chemical_heat_release_j(self) -> float:
        """Total chemical heat release [J]."""
        return self.si("Total Chemical Heat Release")

    @property
    def wall_heat_loss_j(self) -> float:
        """Total wall heat-transfer loss [J]."""
        return self.si("Total Wall Heat Transfer Loss")

    @property
    def fuel_mass_kg(self) -> float:
        """Fuel mass per engine cycle [kg]."""
        return self.si("Fuel Mass per Engine Cycle")


def _wrap_atdc(angle_deg: float) -> float:
    """Map a 0-720 deg cycle angle to (-360, 360] deg ATDC."""
    return angle_deg - 720.0 if angle_deg > 360.0 else angle_deg


def parse_engine_summary(source: Path | str | IO[str]) -> ForteEngineSummary:
    """Parse an ANSYS Forte ``engine_summary.csv``.

    Parameters
    ----------
    source : Path | str | IO[str]
        Path or text stream of the file.

    Returns
    -------
    ForteEngineSummary
        Labels (units removed), values, and units.

    Raises
    ------
    ForteParseError
        If a non-empty line is not a ``label [unit], number`` pair or a label repeats.
    """
    text = Path(source).read_text(encoding="utf-8-sig") if isinstance(source, (str, Path)) else source.read()
    values: dict[str, float] = {}
    units: dict[str, str] = {}
    for number, line in enumerate(StringIO(text), start=1):
        if not line.strip():
            continue
        match = _LINE_RE.match(line.rstrip("\r\n"))
        if match is None:
            raise ForteParseError(f"Line {number} is not a 'label [unit], value' pair: {line.strip()!r}")
        label = match.group("label")
        try:
            val = float(match.group("value"))
        except ValueError:
            raise ForteParseError(f"Line {number}: value {match.group('value')!r} is not a number.") from None
        if label in values:
            raise ForteParseError(f"Line {number}: label '{label}' appears twice.")
        if label.startswith(_CA_PREFIX):
            val = _wrap_atdc(val)
        values[label] = val
        units[label] = (match.group("unit") or "").strip()
    if not values:
        raise ForteParseError("Engine summary contains no values.")
    return ForteEngineSummary(values=values, units=units)
