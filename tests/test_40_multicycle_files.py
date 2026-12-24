"""Multi-cycle files, the ``combusta multicycle`` command, and their use in a validation (issue #53).

Manufactured cycles are written with one pressure column per cycle and with a cycle-number
column; read back, both files must give the statistics of the arrays they came from. Known
offsets are added before writing and must be removed by the pegging of the case file.
"""

from __future__ import annotations

from dataclasses import replace
import inspect
from io import StringIO
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from combusta import (
    HYDROGEN,
    CaseFileError,
    ColumnSpec,
    ExperimentUncertainty,
    ForteParseError,
    MultiCycleTrace,
    PeggingSettings,
    PressureMeasurementUncertainty,
    SliderCrankGeometry,
    UnitDetectionError,
    analyze_cycles,
    compute_cycle_metrics,
    cov_convergence,
    cycle_statistics,
    load_case,
    manufactured_cycle,
    parse_cycles_csv,
    peg_polytropic,
    peg_to_mean_pressure,
    peg_to_reference_pressure,
    validate_cases,
    write_case_directory,
    write_comparison_report,
    write_multicycle_report,
    write_validation_report,
)
from combusta.cli import main
from combusta.thermal_shock import RAI_1999_KISTLER_6125A

GEOM = SliderCrankGeometry(bore_m=0.086, stroke_m=0.086, conrod_m=0.145, compression_ratio=12.0)
P_IVC = 1.0e5
MISFIRE, PARTIAL = 3, 6
NUMBERS = tuple(range(101, 111))
PEGGING = PeggingSettings("reference_pressure", reference_pressure_pa=P_IVC)
LAYOUTS = ("columns", "rows")


def _cycle(start: float, efficiency: float = 1.0, loss_j: float = 0.0):
    return manufactured_cycle("bench", GEOM, HYDROGEN, lambda_air=2.0, rpm=2000.0, p_ivc_pa=P_IVC,
                              combustion_start_deg=start, combustion_efficiency=efficiency, wall_heat_loss_j=loss_j,
                              resolution_deg=1.0).case


@pytest.fixture(scope="module")
def case():
    return _cycle(-14.0)


@pytest.fixture(scope="module")
def cycles(case) -> MultiCycleTrace:
    starts = -14.0 + 1.5 * np.random.default_rng(53).standard_normal(len(NUMBERS))
    # The misfire only loses heat, so it has no burn angles.
    special = {MISFIRE: _cycle(-14.0, 1e-3, 30.0), PARTIAL: _cycle(-14.0, 0.5)}
    rows = [special.get(i) or _cycle(float(s)) for i, s in enumerate(starts)]
    return MultiCycleTrace(case.trace.crank_angle_deg, np.vstack([c.trace.pressure_pa for c in rows]), NUMBERS)


@pytest.fixture(scope="module")
def expected(case, cycles):
    """Statistics of the arrays, without any file."""
    bare = replace(case, trace=replace(case.trace, volume_m3=None))
    return analyze_cycles(bare, cycles, misfire_fraction=0.1, partial_burn_fraction=0.8)


@pytest.fixture(scope="module")
def offsets() -> np.ndarray:
    return np.linspace(-1.5e5, 0.8e5, len(NUMBERS))


@pytest.fixture(scope="module")
def paths(case, cycles, offsets, tmp_path_factory) -> dict[str, Path]:
    """The unpegged recording, partly below 0 Pa as a piezoelectric transducer gives it."""
    root = tmp_path_factory.mktemp("cycles")
    return {layout: write_case_directory(case, root / layout, cycles=cycles.with_offsets(offsets),
                                         cycle_layout=layout, pegging=PEGGING) for layout in LAYOUTS}


@pytest.mark.strict_audit
class TestRoundTrip:
    @pytest.mark.parametrize("layout", LAYOUTS)
    def test_both_layouts_give_the_statistics_of_the_arrays(self, paths, cycles, offsets, expected, layout) -> None:
        loaded = load_case(paths[layout])
        assert loaded.pegging is not None
        trace = loaded.pegging.trace
        assert trace.cycle_numbers == NUMBERS
        np.testing.assert_allclose(loaded.pegging.offsets_pa, -offsets, atol=1e-3)
        np.testing.assert_allclose(trace.pressure_pa, cycles.pressure_pa, atol=1e-3)
        result = analyze_cycles(loaded.case, trace, misfire_fraction=0.1, partial_burn_fraction=0.8)
        assert result.classification == expected.classification
        for key in ("p_max", "imep_gross", "ca50", "q_gross"):
            a, b = result.statistics[key], expected.statistics[key]
            assert a.n == b.n and (a.mean, a.std, a.u_mean_type_a) == pytest.approx(
                (b.mean, b.std, b.u_mean_type_a), rel=1e-6), key

    def test_the_case_holds_the_mean_cycle(self, paths, cycles, expected) -> None:
        """So every command can read a multi-cycle case; the IMEP of the mean cycle is the mean IMEP."""
        loaded = load_case(paths["columns"])
        np.testing.assert_allclose(loaded.case.trace.pressure_pa, cycles.mean_pressure(), atol=1e-3)
        imep = compute_cycle_metrics(loaded.case).values["imep_gross"]
        assert imep == pytest.approx(expected.statistics["imep_gross"].mean, rel=1e-9)
        assert loaded.case.metadata["cycles"] == "10"


HEAD = "Crank Angle [deg]"


def _wide(headers: str, rows: int = 5, units: str = "") -> StringIO:
    n = headers.count(",")
    body = "\n".join(",".join([str(10 * i), *(str(1 + i + j) for j in range(n))]) for i in range(rows))
    return StringIO(headers + "\n" + (units + "\n" if units else "") + body + "\n")


@pytest.mark.unit
class TestReader:
    @pytest.mark.parametrize("headers, numbers", [
        ("Cycle 4 [bar],Cycle 5 [bar]", (4, 5)),
        ("Pressure_1 [bar],Pressure_2 [bar]", (1, 2)),
        ("Pressure [bar],Pressure [bar],Pressure [bar]", (1, 2, 3)),
        ("Cylinder Pressure Cycle 7 [bar],Cylinder Pressure Cycle 9 [bar]", (7, 9)),
        ("12 [bar],13 [bar]", (12, 13)),
    ])
    def test_headers_of_the_cycle_columns(self, headers: str, numbers: tuple[int, ...]) -> None:
        data = parse_cycles_csv(_wide(f"{HEAD},{headers}"))
        assert data.cycle_numbers == numbers and data.layout == "columns" and data.ignored_columns == ()
        assert data.pressure_pa.shape == (len(numbers), 5)
        np.testing.assert_allclose(data.pressure_pa[1], 1e5 * np.arange(2, 7))

    def test_unit_row_and_mapped_names(self) -> None:
        source = _wide("KW,Zyl1_1,Zyl1_2,Tq_1", units="deg,bar,bar,Nm")
        data = parse_cycles_csv(source, columns={"crank_angle": "KW", "pressure": "Zyl1"})
        assert data.cycle_numbers == (1, 2) and data.ignored_columns == ("tq_1",)
        no_unit = parse_cycles_csv(_wide("KW [deg],Zyl1_1,Zyl1_2"),
                                   columns={"crank_angle": "KW", "pressure": ColumnSpec("Zyl1", "MPa")})
        assert no_unit.pressure_pa[0, 0] == 1.0e6

    def test_rows_in_any_order_of_cycles_and_angles(self) -> None:
        """Sorted by angle instead of by cycle; the cycles keep the order of the file."""
        rows = [f"{c},{a},{c + a}" for a in range(0, 50, 10) for c in (8, 3)]
        data = parse_cycles_csv(StringIO("Cycle No,CA [deg],P [kPa]\n" + "\n".join(rows)))
        assert data.cycle_numbers == (8, 3) and data.layout == "rows"
        np.testing.assert_allclose(data.pressure_pa[1], 1e3 * (3 + np.arange(0, 50, 10)))

    @pytest.mark.parametrize("text, error, message", [
        (f"{HEAD},Cycle 1 [bar]\n0,1\n1,1\n", ForteParseError, "at least two cycles"),
        (f"{HEAD},Cycle 1 [bar],Cycle 2 [deg]\n0,1,1\n1,1,1\n", UnitDetectionError, "cycle_2"),
        (f"{HEAD},Cycle 1 [bar],Pressure 1 [bar]\n0,1,1\n1,1,1\n", ForteParseError, "more than one column"),
        (f"{HEAD},Cycle 1 [bar],Cycle 2 [bar]\n1,1,1\n0,1,1\n", ForteParseError, "increasing"),
        (f"Cycle,{HEAD},P [bar]\n1,0,1\n1,1,1\n2,0,1\n", ForteParseError, r"\[2\].*incomplete"),
        (f"Cycle,{HEAD},P [bar]\n1,0,1\n1,1,1\n2,0,1\n2,1.5,1\n", ForteParseError, r"\[2\]"),
        (f"Cycle,{HEAD},P [bar]\n1.5,0,1\n2,0,1\n", ForteParseError, "whole numbers"),
        (f"Cycle,{HEAD},P [bar]\n1,0,1\n1,1,1\n", ForteParseError, "at least two cycles"),
    ])
    def test_errors_name_the_problem(self, text: str, error: type[Exception], message: str) -> None:
        with pytest.raises(error, match=message):
            parse_cycles_csv(StringIO(text))


@pytest.mark.strict_audit
class TestPeggingSettings:
    """The settings of a case file give the result of the pegging functions."""

    def test_methods(self, cycles, offsets) -> None:
        raw = cycles.with_offsets(offsets)
        volume = GEOM.evaluate(raw.crank_angle_deg).volume_m3
        window = (-120.0, -40.0)
        for settings, direct in (
            (PEGGING, peg_to_reference_pressure(raw, P_IVC)),
            (PeggingSettings("reference_pressure", reference_pressure_pa=1.1e5, reference_angle_deg=-170.0,
                             half_window_deg=2.0),
             peg_to_reference_pressure(raw, 1.1e5, reference_angle_deg=-170.0, window_deg=2.0)),
            (PeggingSettings("mean_pressure", reference_pressure_pa=1.2e5, window_deg=window),
             peg_to_mean_pressure(raw, 1.2e5, window_deg=window)),
            (PeggingSettings("polytropic", window_deg=window, polytropic_exponent=1.36),
             peg_polytropic(raw, volume, window_deg=window, polytropic_exponent=1.36)),
            (PeggingSettings("polytropic", window_deg=window, polytropic_exponent="estimate"),
             peg_polytropic(raw, volume, window_deg=window, polytropic_exponent=None)),
        ):
            result = settings.apply(raw, volume)
            np.testing.assert_array_equal(result.offsets_pa, direct.offsets_pa)
            assert result.method == direct.method
        unchanged = PeggingSettings("none").apply(raw, volume)
        np.testing.assert_array_equal(unchanged.trace.pressure_pa, raw.pressure_pa)
        assert not np.any(unchanged.offsets_pa)

    @pytest.mark.parametrize("kwargs, message", [
        ({"method": "zero"}, "method"),
        ({"method": "reference_pressure"}, "reference_pressure_pa"),
        ({"method": "mean_pressure", "reference_pressure_pa": 1e5}, "window_deg"),
        ({"method": "polytropic", "window_deg": (-120.0, -40.0)}, "polytropic_exponent"),
        ({"method": "polytropic", "window_deg": (-120.0, -40.0), "polytropic_exponent": "guess"}, "estimate"),
        ({"method": "none", "reference_pressure_pa": 1e5}, "reference_pressure_pa"),
        ({"method": "reference_pressure", "reference_pressure_pa": 1e5, "polytropic_exponent": 1.3},
         "polytropic_exponent"),
    ])
    def test_required_and_unused_settings(self, kwargs: dict[str, Any], message: str) -> None:
        with pytest.raises(ValueError, match=message):
            PeggingSettings(**kwargs)


def _edited(path: Path, target: Path, old: str, new: str) -> Path:
    target.mkdir()
    text = path.read_text(encoding="utf-8")
    assert text.count(old) == 1
    (target / "case.toml").write_text(text.replace(old, new), encoding="utf-8")
    (target / "cycles.csv").write_bytes((path.parent / "cycles.csv").read_bytes())
    return target


@pytest.mark.unit
class TestCaseFile:
    def test_all_pegging_keys_are_written_and_read(self, case, cycles, tmp_path: Path) -> None:
        for i, settings in enumerate((
            PeggingSettings("reference_pressure", reference_pressure_pa=1.1e5, reference_angle_deg=-170.0,
                            half_window_deg=2.0),
            PeggingSettings("polytropic", window_deg=(-120.0, -40.0), polytropic_exponent=1.36),
            PeggingSettings("polytropic", window_deg=(-120.0, -40.0), polytropic_exponent="estimate"),
        )):
            path = write_case_directory(case, tmp_path / str(i), cycles=cycles, pegging=settings)
            direct = settings.apply(cycles, GEOM.evaluate(cycles.crank_angle_deg).volume_m3)
            loaded = load_case(path)
            assert loaded.pegging is not None
            np.testing.assert_allclose(loaded.pegging.offsets_pa, direct.offsets_pa, atol=1e-2)

    @pytest.mark.parametrize("old, new, message", [
        ('method = "reference_pressure"\n', "", "method"),
        ("reference_pressure_pa = 100000.0", "reference_pressure = 1.0", "reference_pressure"),
        ("reference_pressure_pa = 100000.0", 'reference_pressure_pa = "p_im"', "reference_pressure_pa"),
        ("reference_pressure_pa = 100000.0", "reference_pressure_pa = 1000.0\nreference_angle_deg = -120.0", r"<= 0 Pa.*101"),
        ('format = "csv_cycles"', 'format = "forte_thermo"', "csv_cycles"),
        ("[pegging]", "[pre_chamber]\nvolume_m3 = 1.0e-6\n\n[pegging]", "pre_chamber"),
        ('format = "csv_cycles"', 'format = "csv_cycles"\nwall_heat_loss_sign = -1.0', "wall_heat_loss_sign"),
    ])
    def test_errors(self, paths, tmp_path: Path, old: str, new: str, message: str) -> None:
        with pytest.raises(CaseFileError, match=message):
            load_case(_edited(paths["columns"], tmp_path / "x", old, new))

    def test_pegging_is_required(self, paths, tmp_path: Path) -> None:
        text = paths["columns"].read_text(encoding="utf-8")
        start = text.index("[pegging]")
        target = _edited(paths["columns"], tmp_path / "x", text[start:text.index("\n\n", start) if "\n\n" in text[start:]
                                                                 else len(text)], "")
        with pytest.raises(CaseFileError, match=r"\[pegging\].*none"):
            load_case(target)


@pytest.fixture(scope="module")
def report(paths, tmp_path_factory):
    return write_multicycle_report(paths["rows"], tmp_path_factory.mktemp("report"), misfire_fraction=0.1,
                                   partial_burn_fraction=0.8)


@pytest.mark.unit
class TestReport:
    def test_text(self, report, expected) -> None:
        text = report.report_path.read_text(encoding="utf-8")
        for part in ("synthetic verification data", "## Pegging", "reference_pressure", "## Statistics",
                     "## Classification", "## Convergence of the COV", "![Cycles"):
            assert part in text, part
        assert f"Misfire: cycles {NUMBERS[MISFIRE]}." in text and f"Partial burn: cycles {NUMBERS[PARTIAL]}." in text
        # Offsets in bar: minus those that were added.
        assert "-0.8 to 1.5 bar" in text

    def test_tables(self, report, expected) -> None:
        import pandas as pd

        statistics = pd.read_csv(report.statistics_path).set_index("metric")
        st = expected.statistics["imep_gross"]
        row = statistics.loc["imep_gross"]
        for column, value in (("cycles", st.n), ("mean_si", st.mean), ("std_si", st.std), ("cov", st.cov),
                              ("lnv", st.lnv), ("p5_si", st.percentiles[5.0]), ("p95_si", st.percentiles[95.0]),
                              ("u_mean_type_a_si", st.u_mean_type_a), ("lag1_autocorrelation", st.lag1_autocorrelation),
                              ("mean_cycle_si", expected.mean_cycle["imep_gross"])):
            assert row[column] == pytest.approx(value, rel=1e-6), column
        per_cycle = pd.read_csv(report.cycles_path)
        assert tuple(per_cycle["cycle"]) == NUMBERS
        np.testing.assert_allclose(per_cycle["p_max"], expected.values["p_max"], rtol=1e-6)
        assert per_cycle["class"][MISFIRE] == "misfire" and per_cycle["pegging_offset_pa"][0] == pytest.approx(1.5e5)

    def test_figure_formats(self, report, paths, tmp_path: Path) -> None:
        assert report.figure_path.stat().st_size > 10_000
        svg = write_multicycle_report(paths["rows"], tmp_path, figure_format="svg")
        assert svg.figure_path.suffix == ".svg" and svg.figure_path.is_file()
        none = write_multicycle_report(paths["rows"], tmp_path / "none", figure=False)
        assert not none.figure_path.exists() and "![" not in none.markdown
        assert "Not classified" in none.markdown

    def test_correlated_cycles_are_reported(self, case, tmp_path: Path) -> None:
        """A drift links consecutive cycles, so s/sqrt(n) is too small."""
        gains = {"drift": np.linspace(0.95, 1.05, 30), "alternating": 1.0 + 0.05 * (-1.0) ** np.arange(30)}
        for name, gain in gains.items():
            trace = MultiCycleTrace(case.trace.crank_angle_deg, gain[:, None] * case.trace.pressure_pa)
            path = write_case_directory(case, tmp_path / name, cycles=trace, pegging=PeggingSettings("none"))
            text = " ".join(write_multicycle_report(path, tmp_path / name / "out", figure=False).warnings)
            assert ("autocorrelation" in text) == ("not stationary" in text) == (name == "drift")
        assert cycle_statistics("imep_gross", gains["drift"]).correlated
        # The limit is 2/sqrt(n).
        assert not replace(cycle_statistics("p_max", gains["drift"]), lag1_autocorrelation=0.36).correlated
        assert replace(cycle_statistics("p_max", gains["drift"]), lag1_autocorrelation=0.37).correlated

    def test_default_settings(self) -> None:
        report = inspect.signature(write_multicycle_report).parameters
        analysis = inspect.signature(analyze_cycles).parameters
        for name in ("combustion_window_deg", "gross_window_deg", "revolutions_per_cycle", "variable_composition"):
            assert report[name].default == analysis[name].default, name
        assert report["cov_tolerance"].default == inspect.signature(cov_convergence).parameters["tolerance"].default
        assert report["misfire_fraction"].default is None and report["partial_burn_fraction"].default is None

    def test_exponents_at_a_limit_are_reported(self, case, tmp_path: Path) -> None:
        """Exact polytropes: only the exponents outside the search interval of 1.05 to 1.6 end at a limit."""
        theta = case.trace.crank_angle_deg
        volume = GEOM.evaluate(theta).volume_m3
        exponents = (1.02, 1.055, 1.3, 1.595, 1.7)
        trace = MultiCycleTrace(theta, np.vstack([P_IVC * (volume / volume[0]) ** (-n) for n in exponents]))
        path = write_case_directory(case, tmp_path, cycles=trace, pegging=PeggingSettings(
            "polytropic", window_deg=(-120.0, -40.0), polytropic_exponent="estimate"))
        report = write_multicycle_report(path, tmp_path / "out", figure=False)
        assert sum("exponent of 2 cycles lies at a limit" in w and "[1.05, 1.6]" in w for w in report.warnings) == 1
        assert "Estimated exponents: 1.050 to 1.600" in report.markdown

    def test_unused_columns_are_reported(self, paths, tmp_path: Path) -> None:
        target = tmp_path / "x"
        target.mkdir()
        (target / "case.toml").write_bytes(paths["columns"].read_bytes())
        lines = (paths["columns"].parent / "cycles.csv").read_text(encoding="utf-8").splitlines()
        (target / "cycles.csv").write_text("\n".join([lines[0] + ",Torque [Nm]", *(x + ",1" for x in lines[1:])]),
                                           encoding="utf-8")
        assert any("torque" in w for w in write_multicycle_report(target, tmp_path / "out", figure=False).warnings)

    def test_command_line(self, paths, tmp_path: Path, capsys) -> None:
        args = ["multicycle", str(paths["columns"].parent), "--out", str(tmp_path / "cli"), "--no-figure"]
        assert main([*args, "--misfire-fraction", "0.1", "--partial-burn-fraction", "0.8", "--cov-tolerance", "0.2"]) == 0
        out = capsys.readouterr().out
        assert "10 cycles of **bench**" in out and "1 misfire" in out
        assert "0.2" in (tmp_path / "cli" / "multicycle_report.md").read_text(encoding="utf-8")
        assert main([*args, "--misfire-fraction", "0.1"]) == 1
        assert "both" in capsys.readouterr().err

    def test_a_single_cycle_case_is_rejected(self, case, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="csv_cycles"):
            write_multicycle_report(write_case_directory(case, tmp_path / "one"), tmp_path / "out")

    def test_compare_says_that_it_uses_the_mean_cycle(self, case, paths, tmp_path: Path) -> None:
        single = write_case_directory(replace(case, name="cfd"), tmp_path / "cfd")
        warnings = write_comparison_report([single, paths["rows"]], tmp_path / "out", figure=False).warnings
        assert sum("mean of 10 cycles" in w and "bench" in w for w in warnings) == 1


@pytest.fixture(scope="module")
def recording(case):
    gain = 1.0 + 0.02 * np.random.default_rng(7).standard_normal(25)
    base = replace(case, trace=replace(case.trace, volume_m3=None, temperature_k=None))
    trace = MultiCycleTrace(case.trace.crank_angle_deg, gain[:, None] * case.trace.pressure_pa)
    mean = replace(base, trace=replace(base.trace, pressure_pa=trace.mean_pressure()))
    return mean, trace, gain, compute_cycle_metrics(base).values


@pytest.mark.strict_audit
class TestValidation:
    """D, s, and n of a recording come from its cycles."""

    def test_closed_form(self, recording) -> None:
        """Every cycle is the same trace times a known gain, so mean and scatter are known.

        The gains are independent, but by chance their autocorrelation is positive at the first lags."""
        mean, trace, gain, truth = recording
        d = gain - gain.mean()
        r = [float(d[:-k] @ d[k:] / (d @ d)) for k in range(1, 25)]
        n_eff = 25.0 / (1.0 + 2.0 * sum(r[:next(i for i, v in enumerate(r) if v <= 0.0)]))
        simulation = replace(mean, name="cfd")
        result = validate_cases(simulation, mean, numerical_uncertainties={"p_max": 0.0, "imep_gross": 0.0},
                                measurement=PressureMeasurementUncertainty(gain_relative=0.01),
                                cycles=analyze_cycles(mean, trace))
        assert [m.key for m in result.metrics] == ["p_max", "imep_gross"]
        for key in ("p_max", "imep_gross"):
            m = result.metric(key)
            assert m.experiment == pytest.approx(float(np.mean(gain)) * truth[key], rel=1e-9)
            scatter = math.sqrt(float(d @ d) / (25.0 * (n_eff - 1.0))) * truth[key]
            assert m.contributions["cycle_scatter"] == pytest.approx(scatter, rel=1e-7)

    def test_mean_of_the_cycles_not_metric_of_the_mean_cycle(self, case, paths, tmp_path: Path, expected) -> None:
        sim = write_case_directory(replace(case, name="cfd"), tmp_path / "cfd", uncertainty={"p_max": 0.0, "ca50": 0.0})
        with paths["rows"].open(encoding="utf-8") as handle:
            text = handle.read()
        bench = tmp_path / "bench"
        bench.mkdir()
        (bench / "case.toml").write_text(text + "\n[measurement]\ngain_relative = 0.01\n", encoding="utf-8")
        (bench / "cycles.csv").write_bytes((paths["rows"].parent / "cycles.csv").read_bytes())
        report = write_validation_report(sim, bench, tmp_path / "out")
        p_max = report.validation.metric("p_max").experiment
        assert p_max == pytest.approx(expected.statistics["p_max"].mean, rel=1e-6)
        assert p_max > 1.01 * expected.mean_cycle["p_max"]
        assert "mean of the single-cycle values of 10 cycles" in report.markdown
        # The misfire has no CA50.
        assert expected.statistics["ca50"].n == 9
        assert any("CA50 (1)" in n for n in report.validation.notes)

    def test_thermal_shock_correction_is_added_to_the_mean(self, recording) -> None:
        mean, trace, gain, truth = recording
        shock = RAI_1999_KISTLER_6125A
        m = validate_cases(replace(mean, name="cfd"), mean, numerical_uncertainties={"imep_gross": 0.0},
                           measurement=PressureMeasurementUncertainty(thermal_shock=shock),
                           cycles=analyze_cycles(mean, trace)).metric("imep_gross")
        imep, p_max = (float(np.mean(gain)) * truth[k] for k in ("imep_gross", "p_max"))
        assert m.experiment == pytest.approx(imep + shock.correction_pa(p_max, 2000.0), rel=1e-9)

    def test_specific_quantities_use_the_mean_work(self, case) -> None:
        """ISFC of n cycles is their fuel divided by their work. The mean of the single-cycle values
        is larger and grows without limit when a cycle does almost no work."""
        gain = np.array([1.0, 1.02, 0.98, 0.7, 1.0, 1.01])
        trace = MultiCycleTrace(case.trace.crank_angle_deg, gain[:, None] * case.trace.pressure_pa)
        base = replace(case, trace=replace(case.trace, volume_m3=None, temperature_k=None),
                       emissions_kg_per_cycle={"NOx": 2.0e-8})
        mean = replace(base, trace=replace(base.trace, pressure_pa=trace.mean_pressure()))
        keys = ("isfc_gross", "is_NOx")
        result = validate_cases(replace(base, name="cfd"), mean, numerical_uncertainties=dict.fromkeys(keys, 0.0),
                                cycles=analyze_cycles(mean, trace), experiment_uncertainty=ExperimentUncertainty(
                                    systematic_uncertainty=dict.fromkeys(keys, 0.0)))
        for key in keys:
            value = compute_cycle_metrics(base).values[key] / float(np.mean(gain))
            m = result.metric(key)
            assert m.experiment == pytest.approx(value, rel=1e-9)
            relative = float(np.std(gain, ddof=1) / np.mean(gain)) / math.sqrt(gain.size)
            assert m.contributions["cycle_scatter"] == pytest.approx(value * relative, rel=1e-6)
        assert "fuel" in analyze_cycles(mean, trace).to_markdown()

    def test_quantities_the_cycles_do_not_resolve(self, recording) -> None:
        """A scalar is constant over the cycles; its scatter is unknown, not zero."""
        mean, trace, _, _ = recording
        measured = replace(mean, scalars={"nox_ppm": 100.0})
        kw: dict[str, Any] = {"numerical_uncertainties": {"nox_ppm": 0.0}, "cycles": analyze_cycles(measured, trace)}
        simulation = replace(measured, name="cfd")
        result = validate_cases(simulation, measured, experiment_uncertainty=ExperimentUncertainty(
            systematic_uncertainty={"nox_ppm": 1.0}), **kw)
        assert "standard_deviation" in next(m for m in result.incomplete if m.key == "nox_ppm").missing[0]
        stated = ExperimentUncertainty(4, {"nox_ppm": 6.0}, {"nox_ppm": 4.0})
        m = validate_cases(simulation, measured, experiment_uncertainty=stated, **kw).metric("nox_ppm")
        assert m.experiment == 100.0 and float(m.result.u_d) == pytest.approx(5.0)

    def test_scatter_given_twice_is_rejected(self, recording) -> None:
        mean, trace, _, _ = recording
        with pytest.raises(ValueError, match="p_max.*recorded cycles"):
            validate_cases(replace(mean, name="cfd"), mean, cycles=analyze_cycles(mean, trace),
                           experiment_uncertainty=ExperimentUncertainty(5, {"p_max": 1.0}))

    def test_correlated_cycles_are_noted(self, case) -> None:
        gain = np.linspace(0.95, 1.05, 30)
        trace = MultiCycleTrace(case.trace.crank_angle_deg, gain[:, None] * case.trace.pressure_pa)
        result = validate_cases(replace(case, name="cfd"), case, cycles=analyze_cycles(case, trace),
                                numerical_uncertainties={"p_max": 0.0},
                                measurement=PressureMeasurementUncertainty(gain_relative=0.01))
        for text in ("autocorrelation", "not stationary"):
            assert any(text in n and "Peak cylinder pressure" in n for n in result.notes)
        scatter = result.metric("p_max").contributions["cycle_scatter"]
        assert scatter > 2.0 * analyze_cycles(case, trace).statistics["p_max"].u_mean_type_a
        assert math.isfinite(result.metric("p_max").error_ratio)
