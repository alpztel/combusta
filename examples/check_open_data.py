"""Check the comparison with measured engines against the committed results.

    python examples/open_engine_data.py --data DIR --out OUT
    python examples/open_energy_balance.py --data DIR --out OUT/energy
    python examples/check_open_data.py OUT OUT/energy             # exit code 0, 1, or 3
    python examples/check_open_data.py OUT OUT/energy --update    # accept the new results

``open_data_expected/`` holds the results that ``docs/validation.md`` reports and a tolerance for
every column: a tenth of the last digit reported there, or less. The results of the oldest and the
newest supported dependencies differ by less than 1e-8, so a larger change comes from Combusta. A data set that was not
available is listed as not compared (exit code 3); this is neither agreement nor a difference
(exit code 1).
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass, field
import math
from pathlib import Path

from open_data import DATA_MISSING, NAMES  # pyrefly: ignore[missing-import]
import pandas as pd

EXPECTED = Path(__file__).with_name("open_data_expected")
# Table: columns that name a row, and the column with the unit if the unit differs between rows.
TABLES: dict[str, tuple[tuple[str, ...], str | None]] = {
    "results": (("engine", "quantity"), "unit"),
    "values": (("quantity",), "unit"),
    "energy": (("series", "point"), None),
    "prediction": (("left out", "point"), None),
    "orifice": (("jet fuel", "window start [deg]"), None),
    "jet_fuel": (("jet fuel", "own fuel", "offset [mbar]"), None),
}


@dataclass
class DataSetResult:
    """Outcome for one data set."""

    compared: int = 0
    differences: list[str] = field(default_factory=list)
    not_available: str = ""

    @property
    def state(self) -> str:
        """One phrase for the summary."""
        if self.not_available:
            return f"NOT COMPARED: {self.not_available}"
        return f"DIFFERS in {len(self.differences)} places" if self.differences else f"agrees ({self.compared} values)"


def _tolerances(folder: Path) -> dict[tuple[str, str, str], float]:
    table = pd.read_csv(folder / "tolerances.csv", keep_default_na=False)
    return {(str(t), str(c), str(u)): float(v) for t, c, u, v in zip(table["table"], table["column"], table["unit"], table["tolerance"])}


def _read(folders: Sequence[Path], table: str) -> pd.DataFrame | None:
    found = [f / f"{table}.csv" for f in folders if (f / f"{table}.csv").is_file()]
    if len(found) > 1:
        raise ValueError(f"{table}.csv exists in more than one of the result directories.")
    return pd.read_csv(found[0]) if found else None


def _agree(expected: float, actual: float, tolerance: float) -> bool:
    if math.isnan(expected) or math.isnan(actual):
        return math.isnan(expected) and math.isnan(actual)
    # The committed values are rounded to nine digits.
    return abs(actual - expected) <= tolerance + 1e-8 * abs(expected)


def check(folders: Sequence[Path], expected: Path = EXPECTED) -> dict[str, DataSetResult]:
    """Compare the result files in ``folders`` with the committed ones.

    Rows that are missing, rows without a committed value, and data sets that no analysis reported
    count as differences, unless the data set was not available.
    """
    status = [pd.read_csv(f / "data_sets.csv", keep_default_na=False) for f in folders if (f / "data_sets.csv").is_file()]
    outcome = {name: DataSetResult() for name in NAMES}
    reported = {str(name): str(reason) for table in status for name, reason in zip(table["data_set"], table["not_available"])}
    for name, result in outcome.items():
        if name not in reported:
            result.differences.append("no analysis reported on this data set")
        else:
            result.not_available = reported[name]
    tolerances = _tolerances(expected)
    for table, (keys, unit) in TABLES.items():
        index = ["data_set", *keys]
        wanted, own = pd.read_csv(expected / f"{table}.csv").set_index(index), _read(folders, table)
        own = wanted.iloc[:0] if own is None else own.set_index(index)
        if own.index.has_duplicates or wanted.index.has_duplicates:
            raise ValueError(f"{table}.csv names a row twice.")
        columns = [c for c in wanted.columns if c != unit]
        for key in wanted.index.union(own.index, sort=False):
            needed = [outcome[name] for name in str(key[0]).split("+")]  # a result can need more than one data set
            if any(r.not_available for r in needed):
                continue
            result, label = needed[0], f"{table}: {', '.join(str(k) for k in key[1:])}"
            if key not in own.index:
                result.differences.append(f"{label}: no result")
                continue
            if key not in wanted.index:
                result.differences.append(f"{label}: no committed value")
                continue
            a, b = wanted.loc[key], own.loc[key]
            if unit is not None and a[unit] != b[unit]:
                result.differences.append(f"{label}: unit {b[unit]} instead of {a[unit]}")
                continue
            for column in columns:
                tolerance = tolerances[table, column, "" if unit is None else str(a[unit])]
                result.compared += 1
                value = float(b[column]) if column in own.columns else math.nan
                if not _agree(float(a[column]), value, tolerance):
                    result.differences.append(f"{label}, {column}: {value:.6g} instead of {float(a[column]):.6g} (tolerance {tolerance:g})")
    for result in outcome.values():
        if not (result.not_available or result.differences or result.compared):
            result.differences.append("no value was compared")
    return outcome


def exit_code(outcome: dict[str, DataSetResult]) -> int:
    """1 if a result differs, 3 if the only problem is a data set that was not available, else 0."""
    if any(r.differences and not r.not_available for r in outcome.values()):
        return 1
    return DATA_MISSING if any(r.not_available for r in outcome.values()) else 0


def report(outcome: dict[str, DataSetResult]) -> str:
    """Markdown summary."""
    headline = {0: "All results agree with the committed ones.",
                1: "Results differ from the committed ones.",
                DATA_MISSING: "No result differs, but not every data set could be compared. Repeat the run later."}[exit_code(outcome)]
    lines = ["## Comparison with measured engines", "", headline, "", "| Data set | Result |", "| :--- | :--- |"]
    lines += [f"| {NAMES[name]} | {r.state.replace('|', '/')} |" for name, r in outcome.items()]
    for name, r in outcome.items():
        if r.differences and not r.not_available:
            lines += ["", f"### {NAMES[name]}", "", *(f"- {d}" for d in r.differences)]
    return "\n".join(lines) + "\n"


def update(folders: Sequence[Path], expected: Path = EXPECTED) -> None:
    """Replace the committed results of all data sets that were available."""
    for table in TABLES:
        own, path = _read(folders, table), expected / f"{table}.csv"
        if own is None:
            continue
        if path.is_file():
            old = pd.read_csv(path)
            own = pd.concat([old[~old["data_set"].isin(own["data_set"].unique())], own])
        order = {name: i for i, name in enumerate(NAMES)}
        own.sort_values("data_set", key=lambda c: c.str.split("+").str[0].map(order), kind="stable").to_csv(path, index=False, float_format="%.9g", lineterminator="\n")


def main() -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Check the comparison with measured engines against the committed results.")
    parser.add_argument("results", type=Path, nargs="+", help="Output directories of the two analysis scripts.")
    parser.add_argument("--summary", type=Path, help="Append the summary to this file (GitHub job summary).")
    parser.add_argument("--update", action="store_true", help="Replace the committed results instead of checking.")
    args = parser.parse_args()
    if args.update:
        update(args.results)
        return 0
    outcome = check(args.results)
    text = report(outcome)
    print(text)
    if args.summary is not None:
        with args.summary.open("a", encoding="utf-8") as handle:
            handle.write(text)
    return exit_code(outcome)


if __name__ == "__main__":
    raise SystemExit(main())
