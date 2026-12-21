"""ASME V&V 20 validation of a simulation case against an experiment case (issue #52).

The manufactured pair has a known model error: the simulated pressure is the true pressure
times 1.03, so peak pressure and IMEP are 3 % too high. The uncertainties are known too: a
gain error scales both metrics, a pegging offset shifts the peak pressure only, and the mean
of n cycles has the standard uncertainty s/sqrt(n) (JCGM 100:2008). A Monte Carlo experiment
draws all errors and checks that E scatters with u_val and that E -/+ k u_val contains the
known model error as often as a normal distribution predicts.
"""

from __future__ import annotations

from dataclasses import replace
import inspect
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from combusta import (
    HYDROGEN,
    CaseFileError,
    ExperimentUncertainty,
    PhysicalBoundsError,
    PressureMeasurementUncertainty,
    SliderCrankGeometry,
    WallHeatTransfer,
    compute_cycle_metrics,
    load_case,
    manufactured_cycle,
    perturb_pressure,
    validate_cases,
    write_case_directory,
    write_comparison_report,
    write_validation_report,
)
from combusta.cli import main
from combusta.thermal_shock import RAI_1999_KISTLER_6125A

GEOM = SliderCrankGeometry(bore_m=0.086, stroke_m=0.086, conrod_m=0.145, compression_ratio=12.0)
MODEL_ERROR = 0.03
GAIN = 0.01
OFFSET = 4.0e3
CYCLES = 100


@pytest.fixture(scope="module")
def experiment():
    """A cycle as a test bench records it: pressure only."""
    case = manufactured_cycle("bench", GEOM, HYDROGEN, lambda_air=2.0, rpm=2000.0, wall_heat_loss_j=60.0).case
    return replace(case, trace=replace(case.trace, temperature_k=None))


@pytest.fixture(scope="module")
def simulation(experiment):
    trace = replace(experiment.trace, pressure_pa=(1.0 + MODEL_ERROR) * experiment.trace.pressure_pa)
    return replace(experiment, name="cfd", trace=trace)


@pytest.fixture(scope="module")
def truth(experiment):
    return compute_cycle_metrics(experiment).values


def _scatter(truth, **systematic: float) -> ExperimentUncertainty:
    return ExperimentUncertainty(
        averaged_cycles=CYCLES,
        standard_deviation={"p_max": 0.02 * truth["p_max"], "imep_gross": 0.015 * truth["imep_gross"]},
        systematic_uncertainty=systematic,
    )


@pytest.mark.strict_audit
class TestClosedForm:
    def test_known_model_error_and_known_uncertainties(self, simulation, experiment, truth) -> None:
        result = validate_cases(
            simulation, experiment,
            numerical_uncertainties={"p_max": 2.3e5, "imep_gross": 1.15e4},
            measurement=PressureMeasurementUncertainty(gain_relative=GAIN, pegging_offset_pa=OFFSET),
            experiment_uncertainty=_scatter(truth),
        )
        assert [m.key for m in result.metrics] == ["p_max", "imep_gross"]
        expected = {
            # numerical (U / 1.15), offset, cycle scatter (s / 10)
            "p_max": (2.0e5, OFFSET, 0.002 * truth["p_max"]),
            "imep_gross": (1.0e4, 0.0, 0.0015 * truth["imep_gross"]),
        }
        for key, (u_num, offset, scatter) in expected.items():
            m, value = result.metric(key), truth[key]
            assert m.simulation == pytest.approx((1.0 + MODEL_ERROR) * value, rel=1e-9)
            assert m.experiment == pytest.approx(value, rel=1e-9)
            assert float(m.result.comparison_error) == pytest.approx(MODEL_ERROR * value, rel=1e-7)
            assert m.contributions["numerical"] == pytest.approx(u_num, rel=1e-12)
            assert m.contributions["gain"] == pytest.approx(GAIN * value, rel=1e-6)
            # The IMEP from BDC to BDC does not depend on the pegging offset.
            assert m.contributions["offset"] == pytest.approx(offset, rel=1e-6, abs=1.0)
            assert m.contributions["cycle_scatter"] == pytest.approx(scatter, rel=1e-12)
            u_d = math.sqrt((GAIN * value) ** 2 + offset**2 + scatter**2)
            assert float(m.result.u_d) == pytest.approx(u_d, rel=1e-6)
            assert float(m.result.u_val) == pytest.approx(math.hypot(u_num, u_d), rel=1e-6)
            assert m.error_ratio == pytest.approx(MODEL_ERROR * value / math.hypot(u_num, u_d), rel=1e-6)

    def test_verdict_follows_the_coverage_factor(self, simulation, experiment, truth) -> None:
        def verdict(k: float) -> bool:
            result = validate_cases(
                simulation, experiment, numerical_uncertainties={"p_max": 0.0},
                measurement=PressureMeasurementUncertainty(gain_relative=GAIN),
                experiment_uncertainty=ExperimentUncertainty(averaged_cycles=1, standard_deviation={"p_max": 0.0}),
                coverage_factor=k)
            return bool(result.metric("p_max").result.error_exceeds_uncertainty)

        # |E| / u_val = 0.03 / 0.01 = 3
        assert verdict(2.95) and not verdict(3.05)

    def test_numerical_coverage_factor(self, simulation, experiment, truth) -> None:
        result = validate_cases(simulation, experiment, numerical_uncertainties={"p_max": 2.0e5},
                                measurement=PressureMeasurementUncertainty(gain_relative=GAIN),
                                experiment_uncertainty=_scatter(truth), numerical_coverage_factor=2.0)
        assert float(result.metric("p_max").result.u_num) == pytest.approx(1.0e5, rel=1e-12)

    def test_thermal_shock_correction_is_applied_to_the_measured_value(self, simulation, experiment, truth) -> None:
        """The residual uncertainty holds for the corrected value (JCGM 100:2008, Sec. 3.2.4)."""
        shock = RAI_1999_KISTLER_6125A
        result = validate_cases(simulation, experiment, numerical_uncertainties={"p_max": 0.0, "imep_gross": 0.0},
                                measurement=PressureMeasurementUncertainty(thermal_shock=shock, gain_relative=GAIN),
                                experiment_uncertainty=_scatter(truth))
        correction = shock.correction_pa(truth["p_max"], 2000.0)
        imep = result.metric("imep_gross")
        assert imep.correction == pytest.approx(correction, rel=1e-9) and correction != 0.0
        assert imep.experiment == pytest.approx(truth["imep_gross"] + correction, rel=1e-9)
        assert imep.contributions["thermal_shock"] == pytest.approx(
            shock.residual_standard_uncertainty * truth["imep_gross"], rel=1e-9)
        assert result.metric("p_max").correction == 0.0
        text = result.to_markdown()
        assert f"Gross IMEP {correction * 1e-5:+.3g} bar" in text and "Peak cylinder pressure +" not in text
        assert not any("not applied" in n for n in result.notes)

    def test_noise_is_not_counted_twice(self, simulation, experiment, truth) -> None:
        """The scatter of measured cycles already contains the noise (JCGM 100:2008, Sec. 4.3.10)."""
        def u_d(noise: float) -> float:
            result = validate_cases(
                simulation, experiment, numerical_uncertainties={"imep_gross": 0.0},
                measurement=PressureMeasurementUncertainty(gain_relative=GAIN, noise_pa=noise),
                experiment_uncertainty=_scatter(truth))
            assert any("noise" in n for n in result.notes) == (noise > 0.0)
            return float(result.metric("imep_gross").result.u_d)

        assert u_d(2.0e4) == u_d(0.0)


@pytest.mark.strict_audit
def test_interval_contains_the_model_error_as_often_as_stated(simulation, experiment, truth) -> None:
    """All errors are drawn; S and D are evaluated from the disturbed traces."""
    keys, trials, k = ("p_max", "imep_gross"), 400, 2.0
    u_numerical = {"p_max": 1.0e5, "imep_gross": 8.0e3}
    result = validate_cases(
        simulation, experiment, numerical_uncertainties={key: 1.15 * u for key, u in u_numerical.items()},
        measurement=PressureMeasurementUncertainty(gain_relative=GAIN, pegging_offset_pa=OFFSET),
        experiment_uncertainty=_scatter(truth), coverage_factor=k)
    rng = np.random.default_rng(52)
    errors: dict[str, list[float]] = {key: [] for key in keys}
    scatter = _scatter(truth).standard_deviation
    theta, p = experiment.trace.crank_angle_deg, experiment.trace.pressure_pa
    for _ in range(trials):
        measured = perturb_pressure(theta, p, gain=float(rng.normal(0.0, GAIN)), offset_pa=float(rng.normal(0.0, OFFSET)))
        d = compute_cycle_metrics(replace(experiment, trace=replace(experiment.trace, pressure_pa=measured))).values
        for key in keys:
            s = result.metric(key).simulation + rng.normal(0.0, u_numerical[key])
            errors[key].append(s - (d[key] + float(np.mean(rng.normal(0.0, scatter[key], CYCLES)))))
    for key in keys:
        u_val, e = float(result.metric(key).result.u_val), np.array(errors[key])
        assert abs(float(np.std(e, ddof=1)) / u_val - 1.0) < 4.0 / math.sqrt(2.0 * (trials - 1)), key
        share = float(np.mean(np.abs(e - MODEL_ERROR * truth[key]) <= k * u_val))
        p_normal = math.erf(k / math.sqrt(2.0))
        assert abs(share - p_normal) < 4.0 * math.sqrt(p_normal * (1.0 - p_normal) / trials), key


@pytest.mark.unit
class TestMissingInformation:
    """A verdict needs every part of u_val; a part that was not stated is not taken as zero."""

    def _incomplete(self, simulation, experiment, key: str, **kw) -> str:
        result = validate_cases(simulation, experiment, **kw)
        assert key not in [m.key for m in result.metrics]
        return " ".join(next(m for m in result.incomplete if m.key == key).missing)

    def test_each_missing_part_is_named(self, simulation, experiment, truth) -> None:
        complete = {
            "numerical_uncertainties": {"p_max": 1.0e5},
            "measurement": PressureMeasurementUncertainty(gain_relative=GAIN),
            "experiment_uncertainty": _scatter(truth),
        }
        assert [m.key for m in validate_cases(simulation, experiment, **complete).metrics] == ["p_max"]
        for part, name in (("numerical_uncertainties", "[uncertainty]"), ("measurement", "[measurement]"),
                           ("experiment_uncertainty", "standard_deviation")):
            text = self._incomplete(simulation, experiment, "p_max", **{**complete, part: None})
            assert name in text, part
            others = {"[uncertainty]", "[measurement]", "standard_deviation"} - {name}
            assert not any(o in text for o in others), part

    def test_noise_alone_is_not_a_systematic_uncertainty(self, simulation, experiment, truth) -> None:
        text = self._incomplete(simulation, experiment, "p_max", numerical_uncertainties={"p_max": 1.0e5},
                                measurement=PressureMeasurementUncertainty(noise_pa=2.0e3),
                                experiment_uncertainty=_scatter(truth))
        assert "[measurement]" in text

    def test_metrics_that_need_more_than_the_pressure(self, simulation, experiment, truth) -> None:
        """The efficiency also depends on the fuel mass, whose uncertainty [measurement] does not hold."""
        eta = truth["eta_indicated_gross"]
        kw = {"numerical_uncertainties": {"eta_indicated_gross": 0.0},
              "measurement": PressureMeasurementUncertainty(gain_relative=GAIN)}
        scatter = ExperimentUncertainty(averaged_cycles=4, standard_deviation={"eta_indicated_gross": 0.01 * eta})
        text = self._incomplete(simulation, experiment, "eta_indicated_gross", experiment_uncertainty=scatter, **kw)
        assert "systematic_uncertainty" in text
        stated = replace(scatter, systematic_uncertainty={"eta_indicated_gross": 0.02 * eta})
        m = validate_cases(simulation, experiment, experiment_uncertainty=stated, **kw).metric("eta_indicated_gross")
        assert m.contributions["systematic"] == pytest.approx(0.02 * eta)
        assert float(m.result.u_d) == pytest.approx(eta * math.sqrt(0.01**2 + 0.02**2 + 0.005**2), rel=1e-6)

    def test_declared_systematic_uncertainty_replaces_a_missing_measurement_table(self, simulation, experiment,
                                                                                  truth) -> None:
        m = validate_cases(simulation, experiment, numerical_uncertainties={"p_max": 0.0},
                           experiment_uncertainty=_scatter(truth, p_max=3.0e4)).metric("p_max")
        assert float(m.result.u_d) == pytest.approx(math.hypot(3.0e4, 0.002 * truth["p_max"]), rel=1e-12)

    def test_a_value_that_only_one_case_has(self, simulation, experiment, truth) -> None:
        with_scalar = replace(simulation, scalars={"nox_ppm": 120.0})
        assert "experiment" in self._incomplete(with_scalar, experiment, "nox_ppm")
        measured = replace(experiment, scalars={"nox_ppm": 100.0})
        result = validate_cases(
            with_scalar, measured, numerical_uncertainties={"nox_ppm": 11.5},
            measurement=PressureMeasurementUncertainty(gain_relative=GAIN),
            experiment_uncertainty=ExperimentUncertainty(averaged_cycles=100, standard_deviation={"nox_ppm": 20.0},
                                                         systematic_uncertainty={"nox_ppm": 4.0}))
        m = result.metric("nox_ppm")
        assert float(m.result.comparison_error) == 20.0
        assert float(m.result.u_val) == pytest.approx(math.sqrt(10.0**2 + 4.0**2 + 2.0**2))
        assert set(m.contributions) == {"numerical", "systematic", "cycle_scatter"}

    def test_settings_are_not_validated(self, simulation, experiment) -> None:
        pair = [replace(c, operating_point=replace(c.operating_point, ignition_timing_deg=-15.0))
                for c in (simulation, experiment)]
        result = validate_cases(*pair)
        assert "ignition_timing" not in [m.key for m in result.incomplete]

    def test_a_metric_undefined_under_the_measurement_error(self, simulation, experiment, truth, monkeypatch) -> None:
        import combusta.case_validation as module

        original = module.pressure_measurement_uncertainty

        def undefined(*args, **kw):
            result = original(*args, **kw)
            broken = replace(result.metrics["p_max"], signed_contributions={"gain": math.nan})
            return replace(result, metrics={**result.metrics, "p_max": broken})

        monkeypatch.setattr(module, "pressure_measurement_uncertainty", undefined)
        text = self._incomplete(simulation, experiment, "p_max", numerical_uncertainties={"p_max": 0.0},
                                measurement=PressureMeasurementUncertainty(gain_relative=GAIN),
                                experiment_uncertainty=_scatter(truth))
        assert "not defined" in text


    def test_errors_left_out_of_the_measurement_table_are_named(self, simulation, experiment) -> None:
        def note(**inputs: Any) -> str:
            notes = validate_cases(simulation, experiment, measurement=PressureMeasurementUncertainty(**inputs)).notes
            return " ".join(n for n in notes if "taken as 0" in n)

        partial = note(gain_relative=GAIN)
        assert "TDC phasing" in partial and "Pegging offset" in partial and "Transducer gain" not in partial
        assert note(gain_relative=GAIN, tdc_offset_deg=0.1, pegging_offset_pa=OFFSET) == ""


@pytest.mark.unit
class TestInvalidInput:
    @pytest.mark.parametrize("kwargs", [
        {"averaged_cycles": 0}, {"averaged_cycles": None, "standard_deviation": {"p_max": 1.0}},
        {"averaged_cycles": 5, "standard_deviation": {"p_max": -1.0}},
        {"systematic_uncertainty": {"p_max": math.nan}},
    ])
    def test_experiment_uncertainty(self, kwargs) -> None:
        with pytest.raises((ValueError, PhysicalBoundsError)):
            ExperimentUncertainty(**kwargs)

    def test_swapped_cases(self, simulation, experiment) -> None:
        cfd, bench = replace(simulation, source="cfd"), replace(experiment, source="test_bench")
        validate_cases(cfd, bench)
        with pytest.raises(ValueError, match="simulation"):
            validate_cases(bench, bench)
        with pytest.raises(ValueError, match="experiment"):
            validate_cases(cfd, cfd)

    @pytest.mark.parametrize("name", ["coverage_factor", "numerical_coverage_factor"])
    def test_coverage_factors(self, simulation, experiment, name: str) -> None:
        for bad in (0.0, math.inf):
            kwargs: dict[str, Any] = {name: bad}
            with pytest.raises(ValueError, match=name):
                validate_cases(simulation, experiment, **kwargs)


EXPERIMENT_TABLE = """
[measurement]
gain_relative = 0.01

[experiment]
averaged_cycles = 100

[experiment.standard_deviation]
p_max = 2.0e5
imep_gross = 2.0e4

[experiment.systematic_uncertainty]
imep_gross = 1.0e3
"""


def _append(path: Path, text: str) -> Path:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(text)
    return path


@pytest.fixture(scope="module")
def pair(simulation, experiment, tmp_path_factory) -> tuple[Path, Path]:
    root = tmp_path_factory.mktemp("pair")
    sim = write_case_directory(simulation, root / "cfd", uncertainty={"p_max": 1.15e5, "imep_gross": 1.15e4, "ca50": 0.2})
    return sim, _append(write_case_directory(experiment, root / "bench", trace_format="csv"), EXPERIMENT_TABLE)


@pytest.mark.unit
class TestCaseFile:
    def test_experiment_table(self, pair) -> None:
        loaded = load_case(pair[1]).experiment
        assert loaded == ExperimentUncertainty(
            averaged_cycles=100, standard_deviation={"p_max": 2.0e5, "imep_gross": 2.0e4},
            systematic_uncertainty={"imep_gross": 1.0e3})
        assert load_case(pair[0]).experiment is None

    @pytest.mark.parametrize("table, message", [
        ("[experiment]\ncycles = 5\n", "cycles"),
        ("[experiment]\naveraged_cycles = 5.5\n", "averaged_cycles"),
        ("[experiment]\naveraged_cycles = true\n", "averaged_cycles"),
        ("[experiment]\naveraged_cycles = 5\n[experiment.standard_deviation]\npmax = 1.0\n", "pmax"),
        ("[experiment.systematic_uncertainty]\npmax = 1.0\n", "pmax"),
        ("[experiment.standard_deviation]\np_max = 1.0\n", "averaged_cycles"),
    ])
    def test_errors_are_named(self, experiment, tmp_path: Path, table: str, message: str) -> None:
        path = _append(write_case_directory(experiment, tmp_path, trace_format="csv"), "\n" + table)
        with pytest.raises(CaseFileError, match=message):
            load_case(path)


@pytest.mark.unit
class TestReport:
    def test_report_and_csv(self, pair, truth, tmp_path: Path) -> None:
        import pandas as pd

        report = write_validation_report(pair[0], pair[1], tmp_path / "out")
        text = report.report_path.read_text(encoding="utf-8")
        assert "synthetic verification data" in text
        assert "k = 2" in text and "1.15" in text and "u_input" in text
        for heading in ("## Results", "## Origin of the validation uncertainty", "## Not enough information"):
            assert heading in text
        assert "Transducer gain" in text and "Cycle-to-cycle scatter" in text
        table = pd.read_csv(report.metrics_path).set_index("metric")
        p_max = table.loc["p_max"]
        assert p_max["comparison_error_si"] == pytest.approx(MODEL_ERROR * truth["p_max"], rel=1e-6)
        assert p_max["u_num_si"] == pytest.approx(1.0e5)
        assert p_max["u_val_si"] == pytest.approx(math.sqrt(1.0e5**2 + (GAIN * truth["p_max"]) ** 2 + 2.0e4**2), rel=1e-6)
        assert p_max["error_ratio"] == pytest.approx(abs(p_max["comparison_error_si"]) / p_max["u_val_si"])
        assert table.loc["imep_gross", "u_systematic_si"] == 1.0e3
        ca50 = table.loc["ca50"]
        assert "standard_deviation" in str(ca50["missing"]) and bool(np.isnan(ca50["u_val_si"]))

    def test_displayed_values(self, pair, truth, tmp_path: Path) -> None:
        report = write_validation_report(pair[0], pair[1], tmp_path / "out")
        row = next(line for line in report.markdown.splitlines() if line.startswith("| Peak cylinder pressure"))
        cells = [c.strip() for c in row.strip("|").split("|")]
        m = report.validation.metric("p_max")
        e, u, k = (float(m.result.comparison_error) * 1e-6, float(m.result.u_val) * 1e-6, 2.0)
        assert cells[1] == "MPa"
        assert [float(c) for c in cells[2:7]] == pytest.approx(
            [m.simulation * 1e-6, m.experiment * 1e-6, e, u, m.error_ratio], rel=1e-2)
        assert cells[7] == f"{e - k * u:.3g} to {e + k * u:.3g}"
        assert cells[8] == ("model error resolved" if m.error_ratio > k else "within the uncertainty")

    def test_displayed_units_of_the_other_tables(self, pair, tmp_path: Path) -> None:
        report = write_validation_report(pair[0], pair[1], tmp_path / "out")
        validation = report.validation

        def cells(table: str, label: str) -> list[str]:
            row = next(line for line in table.splitlines() if line.startswith(f"| {label}"))
            return [c.strip() for c in row.strip("|").split("|")]

        m = validation.metric("p_max")
        shown = cells(validation.contributions_markdown(), "Peak cylinder pressure")
        # numerical, gain, other systematic (none), scatter, u_val [MPa]
        assert [float(shown[i]) for i in (2, 3, 5, 6)] == pytest.approx(
            [0.1, m.contributions["gain"] * 1e-6, 0.02, float(m.result.u_val) * 1e-6], rel=1e-2)
        assert shown[4] == "–"
        prr = next(i for i in validation.incomplete if i.key == "max_prr")
        assert [float(c) for c in cells(validation.incomplete_markdown(), "Maximum pressure-rise rate")[2:4]] == (
            pytest.approx([prr.simulation * 1e-5, prr.experiment * 1e-5], rel=1e-3))

    def test_default_settings_are_those_of_the_cycle_analysis(self) -> None:
        default, report = (inspect.signature(f).parameters for f in (compute_cycle_metrics, write_validation_report))
        for name in ("combustion_window_deg", "gross_window_deg", "revolutions_per_cycle", "variable_composition"):
            assert report[name].default == default[name].default, name

    def test_command_line(self, pair, tmp_path: Path, capsys) -> None:
        code = main(["validate", str(pair[0]), str(pair[1].parent), "--out", str(tmp_path / "cli"),
                     "--coverage-factor", "3", "--numerical-coverage-factor", "2"])
        out = capsys.readouterr().out
        assert code == 0 and "k = 3" in out and "Peak cylinder pressure" in out
        assert (tmp_path / "cli" / "validation_report.md").is_file()
        assert "`numerical_coverage_factor` = `2.0`" in (tmp_path / "cli" / "validation_report.md").read_text("utf-8")

    def test_no_metric_with_enough_information(self, pair, experiment, tmp_path: Path) -> None:
        bare = write_case_directory(experiment, tmp_path / "bare", trace_format="csv")
        report = write_validation_report(pair[0], bare, tmp_path / "out")
        assert not report.validation.metrics and "No metric has enough information" in report.markdown

    def test_differences_between_the_cases_are_reported(self, simulation, experiment, tmp_path: Path) -> None:
        """Part of E then comes from the operating point, the geometry, or the analysis."""
        op = replace(experiment.operating_point, rpm=2100.0, intake_pressure_pa=1.0e5, ignition_timing_deg=-12.0,
                     wall_temperature_k=450.0)
        other = replace(experiment, operating_point=op, geometry=replace(GEOM, compression_ratio=12.5),
                        trace=replace(experiment.trace, wall_heat_loss_j_per_deg=None, volume_m3=None),
                        wall_heat_transfer=WallHeatTransfer("hohenberg"))
        sim = replace(simulation, operating_point=replace(simulation.operating_point, ignition_timing_deg=-15.0))
        paths = [write_case_directory(c, tmp_path / c.name, trace_format="csv") for c in (sim, other)]
        text = " ".join(write_validation_report(paths[0], paths[1], tmp_path / "out").warnings)
        for part in ("speed (2000 and 2100 rpm)", "compression ratio (12 and 12.5)", "spark timing (-15 and -12 deg ATDC)",
                     "comes from the trace for cfd and from the Hohenberg correlation for bench"):
            assert part in text, part
        assert "bore" not in text and "lambda" not in text and "intake pressure" not in text

    def test_size_of_the_reported_differences(self, simulation, experiment, tmp_path: Path) -> None:
        """Above 1 % (0.1 deg for the spark timing), shown in display units."""
        op = simulation.operating_point
        fuel_mass, trapped_mass = float(op.fuel_mass_per_cycle_kg), float(op.trapped_mass_kg)

        def warnings(name: str, scale: float, timing: float) -> str:
            sim = replace(simulation, operating_point=replace(op, ignition_timing_deg=10.0))
            geometry = replace(GEOM, bore_m=scale * GEOM.bore_m, stroke_m=scale * GEOM.stroke_m,
                               conrod_m=scale * GEOM.conrod_m)
            other = replace(experiment, geometry=geometry, trace=replace(experiment.trace, volume_m3=None),
                            operating_point=replace(op, ignition_timing_deg=timing, rpm=scale * op.rpm,
                                                    fuel_mass_per_cycle_kg=scale * fuel_mass,
                                                    trapped_mass_kg=scale * trapped_mass))
            paths = [write_case_directory(c, tmp_path / name / c.name, trace_format="csv") for c in (sim, other)]
            return " ".join(write_validation_report(paths[0], paths[1], tmp_path / name).warnings)

        assert "differ" not in warnings("small", 1.005, 10.05)
        text = warnings("large", 1.05, 10.101)
        for label, value, unit in (("bore", 86.0, "mm"), ("stroke", 86.0, "mm"), ("connecting rod", 145.0, "mm"),
                                   ("fuel mass per cycle", fuel_mass * 1e6, "mg"),
                                   ("trapped mass", trapped_mass * 1e6, "mg")):
            assert f"{label} ({value:.4g} and {1.05 * value:.4g} {unit})" in text
        assert "spark timing (10 and 10.101 deg ATDC)" in text

    def test_matching_cases_give_no_warning_about_differences(self, pair, tmp_path: Path) -> None:
        assert not any("differ" in w for w in write_validation_report(pair[0], pair[1], tmp_path / "out").warnings)

    def test_tables_of_the_wrong_case_are_reported(self, simulation, experiment, tmp_path: Path) -> None:
        sim = _append(write_case_directory(simulation, tmp_path / "cfd"), EXPERIMENT_TABLE)
        exp = write_case_directory(experiment, tmp_path / "bench", trace_format="csv", uncertainty={"p_max": 1.0})
        warnings = write_validation_report(sim, exp, tmp_path / "out").warnings
        for table, name in (("[uncertainty]", "bench"), ("[measurement]", "cfd"), ("[experiment]", "cfd")):
            assert sum(table in w and name in w for w in warnings) == 1, table

    def test_compare_says_that_the_scatter_is_not_used(self, pair, tmp_path: Path) -> None:
        report = write_comparison_report(pair, tmp_path / "out", figure=False)
        assert sum("[experiment]" in w and "bench" in w for w in report.warnings) == 1
