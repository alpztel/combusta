"""Validation of a simulation at several operating points (issue #86).

The manufactured sweep has a known model error at every point: the simulated pressure is the true pressure times
1 + delta_i, so the errors of peak pressure and gross IMEP are delta_i times their true values. The mean and the
slope of these errors follow in closed form. A Monte Carlo experiment draws one gain, offset, and TDC error for the
whole sweep and the cycle scatter for every point, and compares the scatter of the mean and the slope with the
stated uncertainties.
"""

from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path

from matplotlib.collections import LineCollection
import numpy as np
import pytest

from combusta import (
    HYDROGEN,
    CaseFileError,
    ExperimentUncertainty,
    PressureMeasurementUncertainty,
    SliderCrankGeometry,
    ValidationPoint,
    ValidationSweep,
    compute_cycle_metrics,
    load_case,
    manufactured_cycle,
    perturb_pressure,
    plot_validation_sweep,
    validate_cases,
    validation_sweep,
    write_case_directory,
    write_validation_report,
    write_validation_sweep_report,
)
from combusta.cli import main
from combusta.thermo.heat_release import compute_imep
from combusta.validation_sweep import varied_quantity

GEOM = SliderCrankGeometry(bore_m=0.086, stroke_m=0.086, conrod_m=0.145, compression_ratio=12.0)
RPM = (1000.0, 1500.0, 2500.0, 3000.0)
MODEL_ERROR = (0.05, 0.03, 0.0, -0.02)
"""Relative error of the simulated pressure; at 2500 rev/min the simulation is exact."""
START = (-20.0, -15.0, -10.0, -5.0)
GAIN, OFFSET, TDC = 0.01, 4.0e3, 0.1
CYCLES = 100
KEYS = ("p_max", "imep_gross")
NUMERICAL = {"p_max": 1.0e5, "imep_gross": 5.0e3}
SCATTER = {"p_max": 2.0e5, "imep_gross": 2.0e4}


@pytest.fixture(scope="module")
def experiments():
    cases = []
    for rpm, start in zip(RPM, START):
        case = manufactured_cycle(f"bench {rpm:g}", GEOM, HYDROGEN, lambda_air=2.0, rpm=rpm, combustion_start_deg=start).case
        cases.append(replace(case, trace=replace(case.trace, temperature_k=None)))
    return cases


@pytest.fixture(scope="module")
def simulations(experiments):
    return [replace(c, name=c.name.replace("bench", "cfd"), trace=replace(c.trace, pressure_pa=(1.0 + e) * c.trace.pressure_pa))
            for c, e in zip(experiments, MODEL_ERROR)]


@pytest.fixture(scope="module")
def truth(experiments):
    values = [compute_cycle_metrics(c).values for c in experiments]
    return {key: np.array([v[key] for v in values]) for key in KEYS}


def _points(simulations, experiments, *, measurement=None, numerical=NUMERICAL, scatter=SCATTER, systematic=None, **kw):
    measurement = measurement or PressureMeasurementUncertainty(gain_relative=GAIN)
    return [ValidationPoint(f"{d.operating_point.rpm:g}", d.operating_point.rpm, validate_cases(
        s, d, numerical_uncertainties={k: 1.15 * u for k, u in numerical.items()}, measurement=measurement,
        experiment_uncertainty=ExperimentUncertainty(averaged_cycles=CYCLES, standard_deviation=scatter,
                                                     systematic_uncertainty=systematic or {}), **kw))
        for s, d in zip(simulations, experiments)]


ZERO = {"p_max": 0.0, "imep_gross": 0.0}


@pytest.mark.strict_audit
class TestClosedForm:
    def test_known_model_error_at_every_point(self, simulations, experiments, truth) -> None:
        sweep = validation_sweep(_points(simulations, experiments), quantity="rpm")
        assert [m.key for m in sweep.metrics] == list(KEYS)
        for key in KEYS:
            m, error = sweep.metric(key), np.array(MODEL_ERROR) * truth[key]
            assert m.x == pytest.approx(RPM)
            assert m.errors == pytest.approx(error, rel=1e-7, abs=1e-6 * truth[key][0])
            slope, intercept = np.polyfit(RPM, error, 1)
            assert m.mean_error == pytest.approx(error.mean(), rel=1e-7)
            assert m.slope == pytest.approx(slope, rel=1e-7)
            assert m.largest_residual == pytest.approx(np.max(np.abs(error - intercept - slope * np.array(RPM))), rel=1e-5)
            for i, p in enumerate(m.points):
                assert float(p.result.model_error_lower) < error[i] < float(p.result.model_error_upper)
            # u_val is a little above 1 % of the metric, and k = 2
            assert m.resolved == (True, m.resolved[1], False, m.resolved[3])

    def test_common_gain_error_does_not_average_out(self, simulations, experiments, truth) -> None:
        sweep = validation_sweep(_points(simulations, experiments, numerical=ZERO, scatter=ZERO), quantity="rpm")
        w = np.array(RPM) - np.mean(RPM)
        w /= w @ w
        for key in KEYS:
            m = sweep.metric(key)
            assert m.u_mean_error == pytest.approx(GAIN * truth[key].mean(), rel=1e-6)
            assert m.u_slope == pytest.approx(GAIN * abs(w @ truth[key]), rel=1e-4)
        apart = validation_sweep(_points(simulations, experiments, numerical=ZERO, scatter=ZERO), quantity="rpm",
                                 independent_errors=["gain"])
        for key in KEYS:
            m = apart.metric(key)
            assert m.u_mean_error == pytest.approx(GAIN * np.linalg.norm(truth[key]) / 4, rel=1e-6)
            assert m.u_slope == pytest.approx(GAIN * np.linalg.norm(w * truth[key]), rel=1e-6)

    def test_common_offset_shifts_the_mean_and_not_the_slope(self, simulations, experiments) -> None:
        points = _points(simulations, experiments, numerical=ZERO, scatter=ZERO,
                         measurement=PressureMeasurementUncertainty(pegging_offset_pa=OFFSET))
        m = validation_sweep(points, quantity="rpm").metric("p_max")
        assert m.u_mean_error == pytest.approx(OFFSET, rel=1e-6)
        assert m.u_slope < 1e-6 * OFFSET / (RPM[-1] - RPM[0])

    def test_cycle_scatter_averages_out(self, simulations, experiments) -> None:
        small = PressureMeasurementUncertainty(gain_relative=1e-9)
        m = validation_sweep(_points(simulations, experiments, numerical=ZERO, measurement=small), quantity="rpm").metric("p_max")
        u, x = SCATTER["p_max"] / math.sqrt(CYCLES), np.array(RPM)
        assert m.u_mean_error == pytest.approx(u / 2.0, rel=1e-6)
        assert m.u_slope == pytest.approx(u / np.linalg.norm(x - x.mean()), rel=1e-6)

    def test_common_errors_add_with_their_signs(self, simulations, experiments, truth) -> None:
        """An error that raises D at one point and lowers it at another cancels in the mean."""
        point = _points(simulations, experiments, numerical=ZERO, scatter=ZERO,
                        measurement=PressureMeasurementUncertainty(tdc_offset_deg=TDC))[0]
        trace = experiments[0].trace
        shifted = [compute_imep(trace.crank_angle_deg, perturb_pressure(trace.crank_angle_deg, trace.pressure_pa, tdc_shift_deg=t),
                                trace.volume_m3).imep_gross_pa for t in (TDC, -TDC)]
        effect = (shifted[0] - shifted[1]) / 2.0
        metric = point.validation.metric("imep_gross")
        assert effect < 0.0 and metric.signed_contributions["tdc"] == pytest.approx(effect, rel=1e-3)
        opposite = replace(metric, signed_contributions={"tdc": -metric.signed_contributions["tdc"]})
        other = ValidationPoint("other", 3000.0, replace(point.validation, metrics=(opposite,)))
        m = validation_sweep([point, other], quantity="rpm").metric("imep_gross")
        assert m.u_mean_error == pytest.approx(0.0, abs=1e-9 * abs(effect))

    def test_parts_of_unknown_correlation_are_an_upper_bound(self, simulations, experiments) -> None:
        small = PressureMeasurementUncertainty(gain_relative=1e-9)
        points = _points(simulations, experiments, scatter=ZERO, measurement=small, systematic={"p_max": 3.0e5})
        m = validation_sweep(points, quantity="rpm").metric("p_max")
        x = np.array(RPM)
        w = (x - x.mean()) / np.sum((x - x.mean()) ** 2)
        both = math.hypot(NUMERICAL["p_max"], 3.0e5)
        assert m.u_mean_error == pytest.approx(both, rel=1e-6)
        assert m.u_slope == pytest.approx(np.abs(w).sum() * both, rel=1e-6)


@pytest.mark.strict_audit
def test_scatter_of_mean_and_slope(simulations, experiments, truth) -> None:
    """The errors of the measurement are drawn once per sweep, and D is evaluated from the disturbed traces."""
    trials = 1000
    measurement = PressureMeasurementUncertainty(gain_relative=GAIN, pegging_offset_pa=OFFSET, tdc_offset_deg=TDC)
    sweep = validation_sweep(_points(simulations, experiments, numerical=ZERO, measurement=measurement), quantity="rpm")
    rng = np.random.default_rng(86)
    mean: dict[str, list[float]] = {key: [] for key in KEYS}
    slope: dict[str, list[float]] = {key: [] for key in KEYS}
    for _ in range(trials):
        gain, offset, tdc = rng.normal(0.0, GAIN), rng.normal(0.0, OFFSET), rng.normal(0.0, TDC)
        d = []
        for case in experiments:
            p = perturb_pressure(case.trace.crank_angle_deg, case.trace.pressure_pa, gain=gain, offset_pa=offset, tdc_shift_deg=tdc)
            imep = compute_imep(case.trace.crank_angle_deg, p, case.trace.volume_m3)
            d.append({"p_max": float(p.max()), "imep_gross": imep.imep_gross_pa})
        for key in KEYS:
            noise = rng.normal(0.0, SCATTER[key] / math.sqrt(CYCLES), len(RPM))
            error = (1.0 + np.array(MODEL_ERROR)) * truth[key] - np.array([v[key] for v in d]) - noise
            mean[key].append(float(error.mean()))
            slope[key].append(float(np.polyfit(RPM, error, 1)[0]))
    band = 4.0 / math.sqrt(2.0 * (trials - 1))
    for key in KEYS:
        m = sweep.metric(key)
        assert abs(np.std(mean[key], ddof=1) / m.u_mean_error - 1.0) < band, key
        assert abs(np.std(slope[key], ddof=1) / m.u_slope - 1.0) < band, key
        assert abs(np.mean(mean[key]) - m.mean_error) < 4.0 * m.u_mean_error / math.sqrt(trials) + 1e-4 * truth[key].mean()
    # Taken as independent, the same errors would give an uncertainty of the mean that the scatter clearly exceeds.
    apart = validation_sweep(sweep.points, quantity="rpm", independent_errors=["gain", "offset", "tdc"])
    assert np.std(mean["p_max"], ddof=1) > 1.5 * apart.metric("p_max").u_mean_error


@pytest.mark.unit
class TestSweep:
    def test_points_are_sorted_and_the_result_does_not_depend_on_the_order(self, simulations, experiments) -> None:
        points = _points(simulations, experiments)
        a, b = validation_sweep(points, quantity="rpm"), validation_sweep(points[::-1], quantity="rpm")
        assert [p.name for p in b.points] == [f"{r:g}" for r in RPM]
        assert a.to_markdown() == b.to_markdown()

    def test_two_points_give_no_slope(self, simulations, experiments) -> None:
        points = _points(simulations, experiments)
        m = validation_sweep(points[:2], quantity="rpm").metric("p_max")
        assert math.isnan(m.slope) and math.isnan(m.u_slope) and math.isfinite(m.mean_error)
        repeated = [points[0], replace(points[0], name="again"), points[1]]
        assert math.isnan(validation_sweep(repeated, quantity="rpm").metric("p_max").slope)

    def test_point_without_a_verdict_is_shown(self, simulations, experiments) -> None:
        points = _points(simulations, experiments)
        points[1] = _points(simulations[1:2], experiments[1:2], numerical={"p_max": 1.0e5})[0]
        sweep = validation_sweep(points, quantity="rpm")
        assert len(sweep.metric("p_max").points) == 4 and sweep.metric("imep_gross").names == ("1000", "2500", "3000")
        table = sweep.metric_markdown("imep_gross")
        assert "| 1500 | 1500 |" in table and table.count("not enough information") == 1
        assert "| Gross IMEP | bar | 3 of 4 |" in sweep.to_markdown()

    def test_no_verdict_for_the_sweep(self, simulations, experiments) -> None:
        assert "there is no verdict for the sweep as a whole" in validation_sweep(
            _points(simulations, experiments), quantity="rpm").to_markdown()

    def test_dataframes(self, simulations, experiments) -> None:
        sweep = validation_sweep(_points(simulations, experiments), quantity="rpm")
        data, trends = sweep.to_dataframe(), sweep.trends_dataframe()
        assert set(data["point"]) == {f"{r:g}" for r in RPM} and set(data["rpm_si"]) == set(RPM)
        row = trends.set_index("metric").loc["p_max"]
        assert row["slope_si"] == sweep.metric("p_max").slope and row["points_resolved"] == sum(sweep.metric("p_max").resolved)

    def test_invalid_input(self, simulations, experiments) -> None:
        points = _points(simulations, experiments)
        for bad, quantity, independent, text in (
            (points[:1], "rpm", (), "at least two"),
            ([points[0], points[0]], "rpm", (), "must differ"),
            (points, "speed", (), "Unknown quantity"),
            (points, "rpm", ("noise",), "Unknown error source"),
            ([points[0], replace(points[1], value=math.nan)], "rpm", (), "missing for"),
            ([points[0], *_points(simulations[1:2], experiments[1:2], coverage_factor=3.0)], "rpm", (), "coverage factors"),
        ):
            with pytest.raises(ValueError, match=text):
                validation_sweep(bad, quantity=quantity, independent_errors=independent)
        with pytest.raises(KeyError, match="ca50"):
            validation_sweep(points, quantity="rpm").metric("ca50")

    def test_varied_quantity(self, experiments) -> None:
        assert varied_quantity(experiments) == "rpm"
        with pytest.raises(ValueError, match="none of the inputs varies"):
            varied_quantity([experiments[0], experiments[0]])
        timing = [replace(c, operating_point=replace(c.operating_point, ignition_timing_deg=t))
                  for c, t in zip(experiments, (-20.0, -15.0, -10.0, -5.0))]
        with pytest.raises(ValueError, match="these vary: rpm, ignition_timing_deg"):
            varied_quantity(timing)

        close = [replace(c, operating_point=replace(c.operating_point, ignition_timing_deg=t))
                 for c, t in zip(experiments, (-15.0, -15.02, -15.05, -15.0))]
        assert varied_quantity(close) == "rpm"

    def test_table_units(self, simulations, experiments, truth) -> None:
        """Peak pressure over the measured load: MPa, and MPa per bar."""
        points = [replace(p, value=float(v)) for p, v in zip(_points(simulations, experiments), truth["imep_gross"])]
        sweep = validation_sweep(points, quantity="imep_gross")
        m = sweep.metric("p_max")
        row = next(line for line in sweep.to_markdown().splitlines() if line.startswith("| Peak cylinder pressure"))
        cells = [c.strip() for c in row.strip("|").split("|")]
        assert cells[4] == f"{m.mean_error * 1e-6:.3g} ± {2.0 * m.u_mean_error * 1e-6:.2g}"
        assert cells[5] == f"{m.slope * 0.1:.3g} ± {2.0 * m.u_slope * 0.1:.2g}"  # 1 Pa/Pa = 0.1 MPa/bar
        assert f"| {sweep.points[0].name} | {sweep.points[0].value * 1e-5:.4g} |" in sweep.metric_markdown("p_max")

    def test_figure(self, simulations, experiments) -> None:
        sweep = validation_sweep(_points(simulations, experiments), quantity="rpm")
        fig = plot_validation_sweep(sweep)
        assert len(fig.axes) == 2 and fig.axes[0].get_xlabel() == "Engine speed [rev/min]"
        ax, m = fig.axes[0], sweep.metric("p_max")
        bars = next(c for c in ax.collections if isinstance(c, LineCollection)).get_segments()
        for bar, p in zip(bars, m.points):
            assert bar[:, 1] == pytest.approx([float(p.result.model_error_lower) * 1e-6, float(p.result.model_error_upper) * 1e-6])
        filled = next(line for line in ax.lines if line.get_marker() == "o" and line.get_markerfacecolor() != "white")
        assert np.asarray(filled.get_xdata()) == pytest.approx([x for x, r in zip(RPM, m.resolved) if r])
        trend = next(line for line in ax.lines if line.get_linestyle() == "--")
        assert trend.get_ydata() == pytest.approx(np.polyval(np.polyfit(RPM, m.errors * 1e-6, 1), [RPM[0], RPM[-1]]))
        with pytest.raises(ValueError, match="no metric"):
            plot_validation_sweep(ValidationSweep("rpm", sweep.points, (), 2.0))


EXPERIMENT_TABLE = """
[measurement]
gain_relative = 0.01

[experiment]
averaged_cycles = 100

[experiment.standard_deviation]
p_max = 2.0e5
imep_gross = 2.0e4
"""


@pytest.fixture(scope="module")
def files(simulations, experiments, tmp_path_factory) -> tuple[list[Path], list[Path]]:
    root = tmp_path_factory.mktemp("sweep")
    sims, exps = [], []
    for rpm, s, d in zip(RPM, simulations, experiments):
        sims.append(write_case_directory(s, root / f"cfd_{rpm:g}", validation_point=f"n{rpm:g}",
                                         uncertainty={"p_max": 1.15e5, "imep_gross": 5.75e3}))
        exps.append(write_case_directory(d, root / f"bench_{rpm:g}", trace_format="csv", validation_point=f"n{rpm:g}"))
        with exps[-1].open("a", encoding="utf-8") as handle:
            handle.write(EXPERIMENT_TABLE)
    return sims, exps


@pytest.mark.unit
class TestReport:
    def test_same_verdicts_as_the_single_validation(self, files, tmp_path) -> None:
        sims, exps = files
        report = write_validation_sweep_report(sims, exps[::-1], tmp_path)  # matched by the key, not by the order
        assert [p.name for p in report.sweep.points] == [f"n{r:g}" for r in RPM]
        for point, s, d in zip(report.sweep.points, sims, exps):
            single = write_validation_report(s, d, tmp_path / point.name).validation
            for key in KEYS:
                assert point.validation.metric(key).result == single.metric(key).result
        for path in (report.report_path, report.metrics_path, report.trends_path, report.figure_path):
            assert path is not None and path.stat().st_size > 0
        text = report.markdown
        assert "synthetic verification data" in text and "### Peak cylinder pressure" in text
        assert "Not enough information" in text and "| CA50 | all |" in text
        assert "`over` = `rpm`" in text and "validation_sweep.png" in text

    def test_unmatched_and_repeated_points_are_errors(self, files, experiments, tmp_path) -> None:
        sims, exps = files
        with pytest.raises(ValueError, match="'n3000' has no experiment"):
            write_validation_sweep_report(sims, exps[:3], tmp_path)
        with pytest.raises(ValueError, match="'n1000' has no simulation"):
            write_validation_sweep_report(sims[1:], exps, tmp_path)
        with pytest.raises(ValueError, match="Two simulations have the validation_point 'n1000'"):
            write_validation_sweep_report([sims[0], *sims], exps, tmp_path)
        bare = write_case_directory(experiments[0], tmp_path / "bare", trace_format="csv")
        with pytest.raises(ValueError, match="No validation_point in"):
            write_validation_sweep_report(sims, [bare, *exps[1:]], tmp_path)

    def test_measured_load_as_varied_quantity(self, files, tmp_path, truth) -> None:
        report = write_validation_sweep_report(files[0], files[1], tmp_path, over="imep_gross", figure=False)
        assert [p.value for p in report.sweep.points] == pytest.approx(sorted(truth["imep_gross"]), rel=1e-6)
        assert report.figure_path is None and "measured result" in report.markdown
        assert "measured result" not in write_validation_sweep_report(files[0], files[1], tmp_path, figure=False).markdown

    def test_unknown_quantity_and_missing_value(self, files, tmp_path) -> None:
        with pytest.raises(ValueError, match="Unknown quantity 'speed'"):
            write_validation_sweep_report(files[0], files[1], tmp_path, over="speed")
        with pytest.raises(ValueError, match="'ignition_timing_deg' is missing"):
            write_validation_sweep_report(files[0], files[1], tmp_path, over="ignition_timing_deg")

    def test_case_file_key(self, files, experiments, tmp_path) -> None:
        assert load_case(files[0][0]).validation_point == "n1000"
        path = write_case_directory(experiments[0], tmp_path, trace_format="csv")
        assert load_case(path).validation_point is None
        for bad in ('"  "', "3"):
            path.write_text(f"validation_point = {bad}\n" + path.read_text(encoding="utf-8").split("validation_point = 3\n")[-1]
                            .split('validation_point = "  "\n')[-1], encoding="utf-8")
            with pytest.raises(CaseFileError, match="validation_point"):
                load_case(path)

    def test_command(self, files, tmp_path, capsys) -> None:
        sims, exps = files
        root = sims[0].parent.parent
        argv = ["validate-sweep", "--simulations", str(root / "cfd_*"), "--experiments", *map(str, exps), "--out", str(tmp_path)]
        assert main([*argv, "--independent-errors", "gain", "--figure-format", "svg"]) == 0
        out = capsys.readouterr().out
        assert "Mean of E" in out and "except Transducer gain" in out and "validation_sweep.svg" in out
        assert main(["validate-sweep", "--simulations", *map(str, sims), "--experiments", *map(str, exps[:2])]) == 1
        assert "has no experiment" in capsys.readouterr().err
        with pytest.raises(SystemExit):
            main(["validate-sweep", "--simulations", str(sims[0]), "--experiments", *map(str, exps)])
        with pytest.raises(SystemExit):
            main(["validate-sweep", "--simulations", str(root / "none_*"), "--experiments", *map(str, exps)])
