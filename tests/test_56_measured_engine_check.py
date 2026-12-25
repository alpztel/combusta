"""Check of the comparison with measured engines (issue #87): downloads, committed results, and documentation.

The workflow ``measured_engines.yml`` runs the comparison on the complete data sets. These tests
need no network. They show that the check finds a difference in any column, tells a data set
that was not available from a difference, and that the tables of ``docs/validation.md`` are the
committed results.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from email.message import Message
import hashlib
import io
from pathlib import Path
import re
import sys
import urllib.error

import numpy as np
import pandas as pd
import pytest

from combusta import CalibrationUncertainty, WallHeatTransfer, calibrate_wall_heat_transfer, manufactured_cycle

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))

import check_open_data as checker  # noqa: E402  # pyrefly: ignore[missing-import]
import open_data  # noqa: E402  # pyrefly: ignore[missing-import]
import open_energy_balance  # noqa: E402  # pyrefly: ignore[missing-import]
import open_engine_data  # noqa: E402  # pyrefly: ignore[missing-import]

Tables = dict[str, pd.DataFrame]


@pytest.fixture()
def committed() -> Tables:
    return {name: pd.read_csv(checker.EXPECTED / f"{name}.csv") for name in checker.TABLES}


@pytest.fixture()
def check(tmp_path: Path) -> Callable[..., dict]:
    """Write result files and check them against the committed ones."""

    def run(tables: Tables, missing: dict[str, str] | None = None, sets: tuple[str, ...] = tuple(open_data.NAMES)) -> dict:
        for name, table in tables.items():
            table.to_csv(tmp_path / f"{name}.csv", index=False)
        open_data.write_status(tmp_path / "data_sets.csv", sets, missing or {})
        return checker.check([tmp_path])

    return run


# ---------------------------------------------------------------------------- committed files
def test_every_data_set_is_listed_with_checksums() -> None:
    files = open_data.listed_files()
    assert {f.data_set for f in files} == set(open_data.NAMES)
    assert set(open_engine_data.DATA_SETS) | set(open_energy_balance.DATA_SETS) == set(open_data.NAMES)
    assert len({(f.data_set, f.name) for f in files}) == len(files)
    for f in files:
        assert re.fullmatch(r"[0-9a-f]{64}", f.sha256), f.name
        assert re.match(r"https://(zenodo\.org|data\.mendeley\.com|data\.4tu\.nl)/", f.url), f.url
        assert Path(f.name).name == f.name
    assert sum(f.size for f in files) == pytest.approx(555e6, rel=0.01)  # the size that the documentation states


def test_every_column_has_a_tolerance_far_above_rounding(committed: Tables) -> None:
    tolerances = checker._tolerances(checker.EXPECTED)
    used = set()
    for name, (keys, unit) in checker.TABLES.items():
        table = committed[name]
        for column in table.columns.difference(["data_set", *keys, *([unit] if unit else [])]):
            for u in table[unit].unique() if unit else [""]:
                used.add((name, column, u))
                counted = column in ("n", "points in the fit") or u == "cycles"
                assert tolerances[name, column, u] == 0.0 if counted else 1e-5 < tolerances[name, column, u] <= 0.1
    assert used == set(tolerances)  # no tolerance without a column


# ---------------------------------------------------------------------------- the check
def test_the_committed_results_agree_with_themselves(committed: Tables, check) -> None:
    outcome = check(committed)
    assert checker.exit_code(outcome) == 0
    values = sum(int(t.select_dtypes("number").size) for t in committed.values())
    assert sum(r.compared for r in outcome.values()) == values - len(committed["orifice"]) - len(committed["jet_fuel"])  # one number names the row
    assert "All results agree" in checker.report(outcome)


def test_a_change_in_any_column_is_found(committed: Tables, check) -> None:
    tolerances = checker._tolerances(checker.EXPECTED)
    rng = np.random.default_rng(87)
    for name, (keys, unit) in checker.TABLES.items():
        table = committed[name]
        for column in table.select_dtypes("number").columns.difference(list(keys)):
            row = int(rng.choice(np.flatnonzero(table[column].notna())))
            tolerance = tolerances[name, column, str(table.at[row, unit]) if unit else ""]
            first = str(table.at[row, "data_set"]).split("+")[0]
            for factor, code in ((0.5, 0), (-0.5, 0), (2.0, 1), (-2.0, 1)):
                if tolerance == 0.0 and code == 0:
                    continue
                values = table[column].to_numpy(dtype=float, copy=True)
                values[row] += factor * (tolerance or 0.5)
                outcome = check({**committed, name: table.assign(**{column: values})})
                assert checker.exit_code(outcome) == code, (name, column, factor)
                assert sum(len(r.differences) for r in outcome.values()) == code
                assert len(outcome[first].differences) == code


def test_missing_new_and_undefined_results_are_differences(committed: Tables, check) -> None:
    energy, results = committed["energy"], committed["results"]
    undefined = energy.copy()
    undefined.loc[3, "wall loss [%]"] = np.nan
    defined = energy.copy()
    defined.loc[energy["published CA50 [deg]"].isna().idxmax(), "published CA50 [deg]"] = 8.0
    other_unit = results.assign(unit=results["unit"].replace("mbar", "bar"))
    extra = pd.concat([results, results.iloc[[0]].assign(quantity="new quantity")])
    cases: dict[str, tuple[Tables, str]] = {
        "row": ({"energy": energy.drop(index=5)}, "no result"),
        "new row": ({"results": extra}, "no committed value"),
        "column": ({"energy": energy.drop(columns="wall loss [%]")}, "nan instead of"),
        "undefined": ({"energy": undefined}, "nan instead of"),
        "defined": ({"energy": defined}, "instead of nan"),
        "unit": ({"results": other_unit}, "unit bar instead of mbar"),
    }
    for name, (changed, text) in cases.items():
        outcome = check({**committed, **changed})
        assert checker.exit_code(outcome) == 1, name
        assert text in checker.report(outcome), name


def test_an_analysis_that_did_not_run_is_no_agreement(committed: Tables, check, tmp_path: Path) -> None:
    outcome = check(committed, sets=open_engine_data.DATA_SETS)
    assert checker.exit_code(outcome) == 1
    assert "no analysis reported" in outcome[open_data.HEAVY_DUTY].differences[0]
    empty = tmp_path / "empty"
    empty.mkdir()
    assert all(r.differences for r in checker.check([empty]).values())


def test_a_data_set_that_was_not_available_is_not_a_difference(committed: Tables, check) -> None:
    gone = {open_data.CFR: "HTTP Error 503"}
    tables = {name: t[t["data_set"] != open_data.CFR] for name, t in committed.items()}
    outcome = check(tables, gone)
    assert checker.exit_code(outcome) == open_data.DATA_MISSING == 3
    text = checker.report(outcome)
    assert "No result differs, but not every data set could be compared" in text
    assert "| CFR (Mendeley Data) | NOT COMPARED: HTTP Error 503 |" in text
    # A difference elsewhere is still found.
    tables["energy"] = tables["energy"].assign(**{"wall loss [%]": tables["energy"]["wall loss [%]"] + 1.0})
    assert checker.exit_code(check(tables, gone)) == 1


def _manufactured_point(from_fuel_flow: tuple[str, ...], efficiency: float = 1.0) -> open_energy_balance.Point:
    fuel = open_energy_balance.ETHANOL
    case = manufactured_cycle("point", open_energy_balance._geometry(16.4), fuel, lambda_air=1.6, rpm=2000.0).case
    mass = case.operating_point.trapped_mass_kg
    fuel_mass = mass / (1.0 + 1.6 * fuel.stoichiometric_afr)
    return open_energy_balance.Point(
        "point", "series", case.trace.crank_angle_deg, case.trace.pressure_pa, fuel, case.geometry, 2000.0,
        fuel_mass * fuel.lhv_j_per_kg, fuel_mass, mass - fuel_mass, 1.6, efficiency, float("nan"), float("nan"), from_fuel_flow)


def test_a_changed_constant_is_found_from_the_trace_to_the_report(monkeypatch, tmp_path: Path) -> None:
    """The chain of the workflow on a manufactured cycle: analysis, table, check."""
    point = _manufactured_point(())
    expected, own = tmp_path / "expected", tmp_path / "own"
    for folder in (expected, own):
        folder.mkdir()
        for name in checker.TABLES:
            pd.read_csv(checker.EXPECTED / f"{name}.csv").iloc[:0].to_csv(folder / f"{name}.csv", index=False)
    (expected / "tolerances.csv").write_bytes((checker.EXPECTED / "tolerances.csv").read_bytes())
    open_data.write_status(own / "data_sets.csv", open_data.NAMES, {n: "left out" for n in open_data.NAMES if n != open_data.ORIENTATION})

    def analyze(folder: Path) -> None:
        pd.DataFrame([{"data_set": open_data.ORIENTATION, **open_energy_balance.energy_row(point)}]).to_csv(folder / "energy.csv", index=False)

    analyze(expected)
    analyze(own)
    assert not checker.check([own], expected)[open_data.ORIENTATION].differences
    from combusta.thermo import nasa_polynomials

    monkeypatch.setattr(nasa_polynomials, "R_UNIVERSAL", 1.001 * nasa_polynomials.R_UNIVERSAL)
    analyze(own)
    outcome = checker.check([own], expected)
    assert checker.exit_code(outcome) == 1
    assert any("heat release, Hohenberg" in d for d in outcome[open_data.ORIENTATION].differences)


# ---------------------------------------------------------------------------- error of the fuel flow
def test_an_error_of_the_fuel_flow_changes_the_values_computed_from_it() -> None:
    fuel = open_energy_balance.ETHANOL
    measured, from_lambda, from_flows = (_manufactured_point(derived, 0.9) for derived in ((), ("air",), ("lambda", "efficiency")))
    for point in (measured, from_lambda, from_flows):
        more = point.with_fuel_flow(1.02)
        assert more.fuel_energy / point.fuel_energy == more.fuel_mass / point.fuel_mass == pytest.approx(1.02)
    more = measured.with_fuel_flow(1.02)
    assert (more.air_mass, more.lambda_air) == (measured.air_mass, measured.lambda_air)
    assert more.combustion_efficiency == pytest.approx(0.9)
    more = from_lambda.with_fuel_flow(1.02)  # the same λ needs more air
    assert more.air_mass / more.fuel_mass / fuel.stoichiometric_afr == pytest.approx(more.lambda_air) == pytest.approx(1.6)
    more = from_flows.with_fuel_flow(1.02)  # the same air is a lower λ, and the same loss a smaller share of the energy
    assert more.air_mass / more.fuel_mass / fuel.stoichiometric_afr == pytest.approx(more.lambda_air) == pytest.approx(1.6 / 1.02)
    assert (1.0 - more.combustion_efficiency) * more.fuel_energy == pytest.approx(0.1 * from_flows.fuel_energy)


def test_the_energy_balance_contains_the_error_of_the_fuel_flow_in_full() -> None:
    model, point = WallHeatTransfer("hohenberg"), _manufactured_point(("air",), 0.9)
    nominal, more, heavier = (open_energy_balance.balance(point, model, **v) for v in ({}, {"fuel": 1.03}, {"mass": 1.03}))
    assert heavier["released"] < 0.999 * nominal["released"]
    assert more["released"] == pytest.approx(heavier["released"] / 1.03, rel=1e-9)
    # A known loss of unburned fuel is a smaller share of more fuel, which adds to the change of the heat release.
    point = replace(point, from_fuel_flow=("efficiency",))
    nominal, more = (open_energy_balance.balance(point, model, fuel=f) for f in (1.0, 1.03))
    change = more["not explained"] - nominal["not explained"]
    assert change == pytest.approx(0.1 - 0.1 / 1.03 + nominal["released"] - more["released"], rel=1e-9)


def test_the_calibration_agrees_with_the_library_where_the_mass_follows_from_the_flows() -> None:
    """``calibrate_wall_heat_transfer`` propagates this case by itself (``trapped_mass_flow_ratio``)."""
    point = _manufactured_point(("air",)).with_fuel_flow(1.1)  # leaves heat for a wall loss
    own = open_energy_balance.calibration_point(point)
    case = open_energy_balance.engine_case(point, WallHeatTransfer("hohenberg"))
    op = case.operating_point
    case = replace(case, operating_point=replace(op, trapped_mass_flow_ratio=op.trapped_mass_kg / op.trapped_mass_from_flows()))
    library = calibrate_wall_heat_transfer(case, uncertainty=CalibrationUncertainty(fuel_mass_relative=0.01),
                                           combustion_window_deg=open_energy_balance.WINDOW).points[0]
    assert own.multiplier == pytest.approx(library.multiplier, rel=1e-6)
    assert own.contributions["fuel_mass"] == pytest.approx(library.contributions["fuel_mass"], rel=1e-2)
    fixed_air = open_energy_balance.calibration_point(replace(point, from_fuel_flow=()))
    assert own.contributions["fuel_mass"] > 1.1 * fixed_air.contributions["fuel_mass"]


def test_update_replaces_only_available_data_sets(committed: Tables, tmp_path: Path) -> None:
    expected, own = tmp_path / "expected", tmp_path / "own"
    for folder in (expected, own):
        folder.mkdir()
    for name, table in committed.items():
        table.to_csv(expected / f"{name}.csv", index=False)
    changed = committed["results"][committed["results"]["data_set"] == open_data.AVL].assign(mean_difference=1.0)
    changed.to_csv(own / "results.csv", index=False)
    checker.update([own], expected)
    after = pd.read_csv(expected / "results.csv")
    assert list(after["quantity"]) == list(committed["results"]["quantity"])
    avl = after["data_set"] == open_data.AVL
    assert (after.loc[avl, "mean_difference"] == 1.0).all()
    pd.testing.assert_frame_equal(after[~avl], committed["results"][~avl])


def test_the_committed_files_are_what_update_writes(tmp_path: Path) -> None:
    checker.update([checker.EXPECTED], tmp_path)
    for name in checker.TABLES:
        assert (tmp_path / f"{name}.csv").read_text() == (checker.EXPECTED / f"{name}.csv").read_text()


# ---------------------------------------------------------------------------- downloads
class _Server:
    """Stands in for the data repositories."""

    def __init__(self, files: dict[str, bytes | int]) -> None:
        self.files, self.requests = files, []

    def __call__(self, request, timeout: float) -> io.BytesIO:
        self.requests.append(request.full_url)
        answer = self.files[request.full_url]
        if isinstance(answer, int):
            raise urllib.error.HTTPError(request.full_url, answer, "no", Message(), io.BytesIO())
        return io.BytesIO(answer)


@pytest.fixture()
def server(monkeypatch) -> _Server:
    """Two data sets with two files each."""
    files, content = [], {}
    for data_set in (open_data.AVL, open_data.CFR):
        for name in ("a", "b"):
            url, data = f"https://host/{data_set}/{name}", f"{data_set} {name}".encode()
            files.append(open_data.DataFile(data_set, name, len(data), hashlib.sha256(data).hexdigest(), url))
            content[url] = data
    fake = _Server(content)
    monkeypatch.setattr(open_data, "listed_files", lambda: files)
    monkeypatch.setattr(open_data, "WAITS_S", (0.0, 0.0))
    monkeypatch.setattr(open_data.urllib.request, "urlopen", fake)
    return fake


SETS = (open_data.AVL, open_data.CFR)


def test_an_unchanged_copy_needs_no_repository(server: _Server, tmp_path: Path) -> None:
    assert open_data.provide(tmp_path, SETS, download=True) == {}
    assert len(server.requests) == 4
    server.files = {}
    assert open_data.provide(tmp_path, SETS, download=True) == {}
    assert open_data.provide(tmp_path, SETS, download=False) == {}
    assert len(server.requests) == 4


@pytest.mark.parametrize(("code", "attempts"), [(503, 3), (429, 3), (404, 1)])
def test_a_repository_that_does_not_deliver_stops_only_its_data_set(server: _Server, tmp_path: Path, capsys, code: int, attempts: int) -> None:
    for name in ("a", "b"):
        server.files[f"https://host/{open_data.CFR}/{name}"] = code
    missing = open_data.provide(tmp_path, SETS, download=True)
    assert list(missing) == [open_data.CFR]
    assert f"HTTP Error {code}" in missing[open_data.CFR]
    assert "NOT AVAILABLE: CFR" in capsys.readouterr().out
    # The files are fetched at the same time, so either of the two can be the first to fail.
    assert max(server.requests.count(f"https://host/{open_data.CFR}/{name}") for name in ("a", "b")) == attempts
    assert (tmp_path / open_data.AVL / "b").is_file()


def test_a_changed_file_is_not_analyzed(server: _Server, tmp_path: Path) -> None:
    assert open_data.provide(tmp_path, SETS, download=True) == {}
    path = tmp_path / open_data.AVL / "a"
    good = path.read_bytes()
    path.write_bytes(good[:-1] + b"?")
    assert "local file differs" in open_data.provide(tmp_path, SETS, download=False)[open_data.AVL]
    assert open_data.provide(tmp_path, SETS, download=True) == {}  # fetched again
    assert path.read_bytes() == good
    path.unlink()
    server.files[f"https://host/{open_data.AVL}/a"] = good + b"more"
    assert "downloaded file differs" in open_data.provide(tmp_path, SETS, download=True)[open_data.AVL]
    assert not path.exists()


@pytest.mark.parametrize("script", [open_engine_data, open_energy_balance])
def test_scripts_without_data_say_so(script, monkeypatch, tmp_path: Path, capsys) -> None:
    monkeypatch.setattr(sys, "argv", ["script", "--data", str(tmp_path), "--out", str(tmp_path / "out")])
    assert script.main() == open_data.DATA_MISSING
    assert capsys.readouterr().out.count("NOT AVAILABLE") == len(script.DATA_SETS)
    status = pd.read_csv(tmp_path / "out" / "data_sets.csv")
    assert status["not_available"].str.contains("--download fetches it").all()


# ---------------------------------------------------------------------------- documentation
def _page_table(heading: str) -> list[list[str]]:
    """Cells of the first table under a heading of the validation page, without its header."""
    text = (ROOT / "docs" / "validation.md").read_text(encoding="utf-8").split(f"# {heading}\n", 1)[1]
    lines = [line for line in re.split(r"\n##+ ", text, maxsplit=1)[0].splitlines()]
    start = next(i for i, line in enumerate(lines) if line.startswith("| :---"))
    rows = []
    for line in lines[start + 1:]:
        if not line.startswith("|"):
            break
        rows.append([cell.strip().replace("−", "-") for cell in line.strip("|").split("|")])
    return rows


# Rows of the page: engine and quantity of the committed results. The unit is that of the page.
PAGE_ROWS = {
    ("Gross IMEP", "RWTH hydrogen"): ("RWTH hydrogen, 48 points", "gross IMEP"),
    ("Net IMEP", "RWTH hydrogen"): ("RWTH hydrogen, 48 points", "net IMEP"),
    ("Net IMEP", "AVL, single cycles"): ("AVL optical, single cycles", "net IMEP"),
    ("Gross IMEP", "CFR, single cycles"): ("CFR, single cycles", "gross IMEP"),
    ("Net IMEP", "CFR, single cycles"): ("CFR, single cycles", "net IMEP"),
    ("Net IMEP, published end error removed", "CFR, single cycles"): ("CFR, single cycles", "net IMEP, published end error removed"),
    ("COV of net IMEP", "AVL, fired cycles"): ("AVL optical, 7 recordings", "COV of net IMEP, fired cycles"),
    ("COV of net IMEP", "RWTH pre-chamber"): ("RWTH pre-chamber, 2 x 200 cycles", "COV of net IMEP"),
    ("CA10, no wall heat loss", "RWTH hydrogen"): ("RWTH hydrogen, 48 points", "CA10, no wall loss"),
    ("CA50, no wall heat loss", "RWTH hydrogen"): ("RWTH hydrogen, 48 points", "CA50, no wall loss"),
    ("CA50, Hohenberg, uncalibrated", "RWTH hydrogen"): ("RWTH hydrogen, 48 points", "CA50, Hohenberg, uncalibrated"),
    ("CA90, no wall heat loss", "RWTH hydrogen"): ("RWTH hydrogen, 48 points", "CA90, no wall loss"),
    ("CA90, Hohenberg, uncalibrated", "RWTH hydrogen"): ("RWTH hydrogen, 48 points", "CA90, Hohenberg, uncalibrated"),
    ("CA50, no wall heat loss", "RWTH pre-chamber"): ("RWTH pre-chamber, 2 x 200 cycles", "CA50"),
    ("CA50 against the published heat release", "CNR, single cycles"): ("CNR dual fuel, single cycles", "CA50 against the published heat release"),
}


def test_the_results_table_of_the_page_is_the_committed_one(committed: Tables) -> None:
    results = {(r["engine"], r["quantity"]): r for r in committed["results"].to_dict("records")}
    page = _page_table("Results")
    assert {(r[0], r[1]) for r in page} == set(PAGE_ROWS)
    for quantity, data, n, *cells in page:
        row = results[PAGE_ROWS[quantity, data]]
        assert int(n) == row["n"], (quantity, data)
        for cell, column in zip(cells, ("mean_difference", "standard_deviation", "largest_absolute")):
            number = re.match(r"[+-]?\d+(?:\.(\d+))?", cell)
            assert number is not None, cell
            assert float(number[0]) == pytest.approx(round(row[column], len(number[1] or "")), abs=1e-9), (quantity, data, column)


def test_the_energy_table_of_the_page_is_the_committed_one(committed: Tables) -> None:
    energy, seen = committed["energy"], 0
    for engine, load, count, *cells in _page_table("Energy balance"):
        limits = [float(x) for x in re.findall(r"[\d.]+", load)]
        half = 0.05 if "." in load else 0.5
        imep = energy["gross IMEP [bar]"]
        rows = energy[(energy["series"] == engine) & (imep >= limits[0] - half) & (imep <= limits[-1] + half)]
        assert len(rows) == int(count), (engine, load)
        seen += len(rows)
        columns = ("combustion efficiency [%]", "heat release, no wall loss [%]", "heat release, Hohenberg [%]", "not explained [%]")
        for cell, column in zip(cells, columns, strict=True):
            stated = [float(x) for x in re.findall(r"(?<![\d.])-?\d+\.\d", cell)]
            assert [stated[0], stated[-1]] == [round(rows[column].min(), 1), round(rows[column].max(), 1)], (engine, load, column)
    assert seen == len(energy)
    # The two sentences below the table: range of the uncertainty, and the share of k = 2 that the closest four points above 12 bar use.
    text, u = (ROOT / "docs" / "validation.md").read_text(encoding="utf-8"), energy["standard uncertainty [%]"]
    assert f"The standard uncertainty of the balance is {u.min():.1f} to {u.max():.1f} % of the fuel energy." in text
    used = (energy["not explained [%]"].abs() / (2.0 * u))[energy["gross IMEP [bar]"] > 11.9].nlargest(5).to_numpy()
    assert f"though four of them use {100 * used[3]:.0f} to {100 * used[0]:.0f} % of it." in text and used[4] < used[3] - 0.03


def test_the_prediction_table_of_the_page_is_the_committed_one(committed: Tables) -> None:
    prediction = committed["prediction"]
    names = {("RWTH, ethanol", "One point"): "RWTH, ethanol: one point", ("RWTH, ethanol", "One of two loads"): "RWTH, ethanol: one load",
             ("RWTH, ethanol and methanol", "One fuel"): "RWTH: one fuel", ("TNO, diesel", "One point"): "TNO, diesel: one point",
             ("TNO, methanol and diesel", "One point"): "TNO, methanol and diesel: one point",
             ("TNO, methanol and diesel", "One of four sweeps"): "TNO, methanol and diesel: one sweep",
             ("TNO, both fuel sets", "One fuel set"): "TNO: one fuel"}
    page = _page_table("Does a calibrated wall loss predict other points?")
    assert {(r[0], r[1]) for r in page} == set(names) and set(names.values()) == set(prediction["left out"])
    for engine, left_out, count, *cells in page:
        rows = prediction[prediction["left out"] == names[engine, left_out]]
        residual, factor = rows["residual [%]"], rows["factor of the fit"]
        own = [[factor.min(), factor.max()], [residual.min(), residual.max()], [(residual**2).mean() ** 0.5],
               [(rows["residual, uncalibrated [%]"] ** 2).mean() ** 0.5]]
        assert len(rows) == int(count)
        for cell, values, digits in zip(cells, own, (2, 1, 1, 1), strict=True):
            stated = [float(x) for x in re.findall(r"(?<![\d.])[+-]?\d+\.\d+", cell)]
            assert stated == [round(v, digits) for v in values], (engine, left_out, cell)


def test_the_table_of_the_pre_chamber_is_the_committed_one(committed: Tables) -> None:
    jet = committed["jet_fuel"].copy()
    jet["share"] = 100.0 * jet["released before -5 deg [J]"] / jet["fuel energy [J]"]
    quantities = {"λ in the pre-chamber at -19°": ("lambda, pre-chamber at -19 deg", 2), "λ when 10 % are burned": ("lambda, pre-chamber", 2),
                  "λ published": ("published lambda", 2), "Fuel energy in the pre-chamber when 10 % are burned": ("fuel energy [J]", 0),
                  "Heat released in the pre-chamber until -5°": ("released before -5 deg [J]", 0), "Released share of that fuel energy": ("share", 0)}
    page = _page_table("Heat release in the pre-chamber")
    assert {row[0] for row in page} == set(quantities)
    for quantity, *cells in page:
        column, digits = quantities[quantity]
        for cell, (fuel, own) in zip(cells, [(f, o) for f in ("Methanol", "Diethoxymethane") for o in ("yes", "no")], strict=True):
            values = jet.loc[(jet["jet fuel"] == fuel) & (jet["own fuel"] == own), column]
            stated = [float(x) for x in re.findall(r"[\d.]+", cell)]
            if stated or own == "yes":
                assert stated in ([round(values.min(), digits), round(values.max(), digits)], [round(values.mean(), digits)]), (quantity, cell)
                assert len(stated) == 2 or values.max() - values.min() < 0.5 * 10.0**-digits, (quantity, cell)


def test_a_result_that_needs_two_data_sets_is_skipped_if_one_is_missing(committed: Tables, check) -> None:
    both = committed["prediction"]["data_set"].str.contains("+", regex=False)
    assert both.sum() == 8
    tables = {name: t[~t["data_set"].str.contains(open_data.AUTOIGNITION)] for name, t in committed.items()}
    outcome = check(tables, {open_data.AUTOIGNITION: "HTTP Error 503"})
    assert checker.exit_code(outcome) == open_data.DATA_MISSING
    assert not outcome[open_data.ORIENTATION].differences
