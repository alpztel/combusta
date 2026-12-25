"""Uncertainty of compression ratio, wall heat loss, wall temperature, trapped mass, and lambda (issue #76).

Closed forms: a wrong compression ratio adds a constant to the volume, so the indicated work and
the peak pressure do not change; with gas properties of constant composition, a relative error of a
traced wall loss changes the gross heat release by that fraction of the loss. The linear propagation
is compared with Monte Carlo experiments whose errors are applied here, not by the library (JCGM
101:2008), and an error that two identical cases share cancels in their difference (JCGM 100:2008,
Sec. 5.2).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
import math
from pathlib import Path

import numpy as np
import pytest

from combusta import (
    HYDROGEN,
    METHANE,
    AnalysisInputUncertainty,
    EngineCase,
    PhysicalBoundsError,
    PressureMeasurementUncertainty,
    SliderCrankGeometry,
    WallHeatTransfer,
    compare_cases,
    compute_cycle_metrics,
    load_case,
    manufactured_cycle,
    measurement_contributions,
    perturb_input,
    pressure_measurement_uncertainty,
    validate_cases,
    write_case_directory,
)
from combusta.calibration import CalibrationUncertainty
from combusta.case_validation import ExperimentUncertainty
from combusta.casefile import CaseFileError
from combusta.cli import main
from combusta.input_uncertainty import INPUT_METRICS, INPUT_SOURCE_LABELS
from combusta.report import write_calibration_report, write_comparison_report, write_measurement_report, write_validation_report

GEOM = SliderCrankGeometry(bore_m=0.086, stroke_m=0.086, conrod_m=0.145, compression_ratio=12.0)
HOHENBERG = WallHeatTransfer("hohenberg")
WALL_K = 450.0
NO_PRESSURE = PressureMeasurementUncertainty()
STATED = AnalysisInputUncertainty(compression_ratio=0.1, wall_heat_loss_relative=0.1, wall_temperature_k=15.0,
                                  trapped_mass_relative=0.02, lambda_air_relative=0.02)
BURN = ("ca10", "ca50", "ca90", "q_gross", "wall_heat_loss")


def _cycle(name: str, start: float = -15.0, duration: float = 45.0, *, fuel=HYDROGEN, lambda_air: float = 2.0) -> EngineCase:
    """A manufactured cycle that loses heat by the Hohenberg correlation, as a test bench would record it."""
    case = manufactured_cycle(name, GEOM, fuel, lambda_air=lambda_air, rpm=2000.0, wall_heat_transfer=HOHENBERG,
                              wall_temperature_k=WALL_K, combustion_start_deg=start, combustion_duration_deg=duration).case
    trace = replace(case.trace, volume_m3=None, temperature_k=None, wall_heat_loss_j_per_deg=None)
    return replace(case, trace=trace, wall_heat_transfer=HOHENBERG,
                   operating_point=replace(case.operating_point, wall_temperature_k=WALL_K))


def _with_errors(case: EngineCase, ratio: float, loss: float, wall: float, mass: float, lam: float) -> EngineCase:
    """``case`` analysed with wrong inputs; written out here so that the library is not tested with itself."""
    op = case.operating_point
    assert op.trapped_mass_kg is not None and op.lambda_air is not None
    return replace(
        case, geometry=replace(GEOM, compression_ratio=12.0 + ratio),
        wall_heat_transfer=WallHeatTransfer("hohenberg", multiplier=1.0 + loss),
        operating_point=replace(op, wall_temperature_k=WALL_K + wall, trapped_mass_kg=op.trapped_mass_kg * (1.0 + mass),
                                lambda_air=op.lambda_air * (1.0 + lam)))


@pytest.fixture(scope="module")
def cases() -> tuple[EngineCase, EngineCase]:
    return _cycle("a"), _cycle("b", -8.0, 30.0)


@pytest.fixture(scope="module")
def nominal(cases) -> Mapping[str, float]:
    return compute_cycle_metrics(cases[0]).values


@pytest.mark.strict_audit
class TestClosedForm:
    def test_traced_volume_follows_the_compression_ratio(self) -> None:
        """A traced volume and the slider-crank volume give the same case after the change."""
        traced = manufactured_cycle("v", GEOM, HYDROGEN, lambda_air=2.0, rpm=2000.0).case
        assert traced.trace.volume_m3 is not None
        changed = perturb_input(traced, "compression_ratio", 0.5).trace.volume_m3
        expected = replace(GEOM, compression_ratio=12.5).evaluate(traced.trace.crank_angle_deg).volume_m3
        assert changed is not None
        np.testing.assert_allclose(changed, expected, rtol=1e-12)

    def test_no_influence_on_work_and_peak_pressure(self, cases, nominal) -> None:
        changed = compute_cycle_metrics(_with_errors(cases[0], 0.5, 0.2, 30.0, 0.05, 0.05)).values
        for key, value in nominal.items():
            if math.isfinite(value) and key not in INPUT_METRICS:
                assert changed[key] == pytest.approx(value, rel=1e-12), key
        for key in INPUT_METRICS:
            assert abs(changed[key] - nominal[key]) > 1e-4 * abs(nominal[key]), key

    def test_traced_wall_loss_with_constant_composition(self) -> None:
        """Q_gross = Q_net + Q_wall, so a relative error u of the loss changes Q_gross by u times the loss."""
        case = manufactured_cycle("loss", GEOM, HYDROGEN, lambda_air=2.0, rpm=2000.0, wall_heat_loss_j=80.0).case
        inputs = AnalysisInputUncertainty(wall_heat_loss_relative=0.2)
        settings = {"variable_composition": False, "combustion_window_deg": (-180.0, 180.0)}
        r = pressure_measurement_uncertainty(case, NO_PRESSURE, analysis_inputs=inputs, n_samples=0,
                                             metrics=("q_gross", "wall_heat_loss"), **settings)
        loss = compute_cycle_metrics(case, **settings).values["wall_heat_loss"]
        assert loss == pytest.approx(80.0, rel=1e-3)
        for key in ("q_gross", "wall_heat_loss"):
            assert r.metrics[key].signed_contributions["wall_heat_loss"] == pytest.approx(0.2 * loss, rel=1e-9)

    def test_size_and_sign_of_every_input(self, cases) -> None:
        """Central differences of the hand-made changes; the signs are those of the table in issue #76."""
        r = measurement_contributions(cases[0], analysis_inputs=STATED)
        errors = {"compression_ratio": (0.1, 0, 0, 0, 0), "wall_heat_loss": (0, 0.1, 0, 0, 0), "wall_temperature": (0, 0, 15.0, 0, 0),
                  "trapped_mass": (0, 0, 0, 0.02, 0), "lambda_air": (0, 0, 0, 0, 0.02)}
        for source, e in errors.items():
            up, down = (compute_cycle_metrics(_with_errors(cases[0], *(s * x for x in e))).values for s in (1.0, -1.0))
            for key in BURN:
                assert r.values[key][source] == pytest.approx((up[key] - down[key]) / 2.0, rel=1e-6, abs=1e-9), (source, key)
        q, ca50 = r.values["q_gross"], r.values["ca50"]
        assert q["wall_heat_loss"] > 0.0 > max(q["trapped_mass"], q["wall_temperature"], q["compression_ratio"])
        assert min(ca50["wall_heat_loss"], ca50["compression_ratio"], ca50["trapped_mass"]) > 0.0 > ca50["wall_temperature"]

    @pytest.mark.parametrize("source, change, heat_percent, ca50, ca90", [
        ("wall_heat_loss", 0.3, 5.0, 0.32, 1.31),
        ("compression_ratio", 0.2, -0.2, 0.35, 0.92),
        ("trapped_mass", 0.05, -1.7, 0.04, 0.10),
        ("wall_temperature", 50.0, -0.8, -0.02, -0.15),
        ("lambda_air", 0.05, 0.4, 0.01, 0.08),
    ])
    def test_table_of_the_formulation(self, cases, nominal, source, change: float, heat_percent: float, ca50: float, ca90: float) -> None:
        """The table in docs/theory.md, Section 8."""
        changed = compute_cycle_metrics(perturb_input(cases[0], source, change)).values
        assert 100.0 * (changed["q_gross"] / nominal["q_gross"] - 1.0) == pytest.approx(heat_percent, abs=0.051)
        assert changed["ca50"] - nominal["ca50"] == pytest.approx(ca50, abs=0.0051)
        assert changed["ca90"] - nominal["ca90"] == pytest.approx(ca90, abs=0.0051)

    def test_lambda_with_a_trapped_mass_from_the_flows(self, cases, nominal) -> None:
        """The last row of the same table: the trapped mass follows lambda. The cycle has no residual gas."""
        op = replace(cases[0].operating_point, residual_mass_fraction=0.0)
        assert op.trapped_mass_kg == pytest.approx(op.trapped_mass_from_flows(), rel=1e-12)
        case = replace(cases[0], operating_point=replace(op, trapped_mass_flow_ratio=1.0))
        changed = compute_cycle_metrics(perturb_input(case, "lambda_air", 0.05)).values
        assert 100.0 * (changed["q_gross"] / nominal["q_gross"] - 1.0) == pytest.approx(-1.4, abs=0.051)
        assert changed["ca50"] - nominal["ca50"] == pytest.approx(0.04, abs=0.0051)
        assert changed["ca90"] - nominal["ca90"] == pytest.approx(0.18, abs=0.0051)


TRIALS = 250


@pytest.fixture(scope="module")
def experiment(cases) -> list[list[Mapping[str, float]]]:
    """Both cycles analysed with the same wrong inputs, drawn anew for every trial."""
    draws = np.random.default_rng(76).normal(0.0, [0.1, 0.1, 15.0, 0.02, 0.02], (TRIALS, 5))
    return [[compute_cycle_metrics(_with_errors(c, *(float(x) for x in e))).values for c in cases] for e in draws]


@pytest.mark.strict_audit
class TestAgainstMonteCarlo:
    def test_linear_propagation(self, cases, experiment) -> None:
        linear = pressure_measurement_uncertainty(cases[0], NO_PRESSURE, analysis_inputs=STATED, n_samples=0, metrics=BURN)
        for key in BURN:
            std = float(np.std([t[0][key] for t in experiment], ddof=1))
            assert abs(linear.metrics[key].u_linear - std) < 3.0 * std / math.sqrt(2.0 * (TRIALS - 1)), key

    def test_true_value_lies_in_the_interval(self, cases, experiment) -> None:
        """The heat release and CA50 prescribed in the cycle, not those of the analysis."""
        truth = manufactured_cycle("a", GEOM, HYDROGEN, lambda_air=2.0, rpm=2000.0, wall_heat_transfer=HOHENBERG,
                                   wall_temperature_k=WALL_K, combustion_start_deg=-15.0, combustion_duration_deg=45.0)
        u = measurement_contributions(cases[0], analysis_inputs=STATED).values
        ca50 = float(np.interp(0.5, truth.mass_fraction_burned, truth.case.trace.crank_angle_deg))
        for key, true in (("q_gross", truth.total_heat_release_j), ("ca50", ca50)):
            half = 2.0 * math.hypot(*u[key].values())
            inside = sum(abs(t[0][key] - true) <= half for t in experiment) / TRIALS
            assert 0.91 <= inside <= 0.985, key  # 95.4 % expected, standard error 1.3 %

    def test_shared_errors_in_a_difference(self, cases, experiment) -> None:
        contributions = {c.name: measurement_contributions(c, analysis_inputs=STATED) for c in cases}
        shared = compare_cases(cases, measurement=contributions, shared_errors=tuple(INPUT_SOURCE_LABELS), coverage_factor=1.0)
        independent = compare_cases(cases, measurement=contributions, coverage_factor=1.0)
        for key in ("ca50", "ca90", "q_gross"):
            std = float(np.std([t[1][key] - t[0][key] for t in experiment], ddof=1))
            u = shared.row(key).delta_uncertainties[1]
            assert u is not None and abs(u - std) < 3.0 * std / math.sqrt(2.0 * (TRIALS - 1)), key
            assert u < 0.5 * independent.row(key).delta_uncertainties[1], key  # type: ignore[operator]

    def test_library_draws(self, cases) -> None:
        """The Monte Carlo column combines the inputs with the pressure errors."""
        pressure = PressureMeasurementUncertainty(tdc_offset_deg=0.1, gain_relative=0.01)
        r = pressure_measurement_uncertainty(cases[0], pressure, analysis_inputs=STATED, n_samples=150, seed=5)
        for key in ("ca50", "q_gross"):
            m = r.metrics[key]
            assert set(m.contributions) == {"tdc", "gain", *INPUT_SOURCE_LABELS}
            assert m.u_linear == pytest.approx(math.hypot(*m.contributions.values()))
            assert abs(m.mc_std - m.u_linear) < 3.0 * m.mc_std_se, key
        assert set(r.metrics["p_max"].contributions) == {"tdc", "gain"}


@pytest.mark.strict_audit
class TestComparison:
    @pytest.mark.parametrize("source", list(INPUT_SOURCE_LABELS))
    def test_shared_error_cancels_between_identical_cases(self, cases, source: str) -> None:
        twin = replace(cases[0], name="twin")
        m = {c.name: measurement_contributions(c, analysis_inputs=STATED) for c in (cases[0], twin)}
        shared = compare_cases((cases[0], twin), measurement=m, shared_errors=[source]).row("ca50")
        others = [v for s, v in m["a"].values["ca50"].items() if s != source]
        assert shared.delta_uncertainties[1] == pytest.approx(2.0 * math.sqrt(2.0) * math.hypot(*others), rel=1e-9)
        everything = compare_cases((cases[0], twin), measurement=m, shared_errors=list(INPUT_SOURCE_LABELS)).row("ca50")
        assert everything.delta_uncertainties[1] == pytest.approx(0.0, abs=1e-9) and everything.significant[1] is False

    def test_metrics_without_a_stated_uncertainty_are_not_tested(self, cases) -> None:
        """Only the inputs are stated: the peak pressure is not known exactly, its uncertainty is unknown."""
        m = {c.name: measurement_contributions(c, analysis_inputs=STATED) for c in cases}
        cmp = compare_cases(cases, measurement=m)
        for row in cmp.rows:
            tested = row.significant[1] is not None
            assert tested == (row.key in INPUT_METRICS), row.key
        assert any("[measurement]" in n for n in m["a"].notes)

    def test_wall_loss_can_remove_a_significance(self, cases) -> None:
        """The reason for issue #76: a later CA90 that the wall loss alone could explain."""
        later = replace(_cycle("later", -15.0, 46.0), name="later")
        pressure = PressureMeasurementUncertainty(tdc_offset_deg=0.05, gain_relative=0.005)
        inputs = AnalysisInputUncertainty(wall_heat_loss_relative=0.3)
        before = {c.name: measurement_contributions(c, pressure) for c in (cases[0], later)}
        after = {c.name: measurement_contributions(c, pressure, analysis_inputs=inputs) for c in (cases[0], later)}
        assert compare_cases((cases[0], later), measurement=before).row("ca90").significant[1] is True
        assert compare_cases((cases[0], later), measurement=after).row("ca90").significant[1] is False
        assert any("wall heat loss" in n and "taken as exact" in n for n in before["a"].notes)
        assert any("compression ratio" in n and "wall heat loss," not in n for n in after["a"].notes)

    def test_sharing_needs_the_same_stated_value(self, cases) -> None:
        a = measurement_contributions(cases[0], analysis_inputs=AnalysisInputUncertainty(compression_ratio=0.1))
        b = measurement_contributions(cases[1], analysis_inputs=AnalysisInputUncertainty(compression_ratio=0.2))
        c = measurement_contributions(cases[1], PressureMeasurementUncertainty(gain_relative=0.01))
        with pytest.raises(ValueError, match="same standard uncertainty"):
            compare_cases(cases, measurement={"a": a, "b": b}, shared_errors=["compression_ratio"])
        with pytest.raises(ValueError, match="b: not stated"):
            compare_cases(cases, measurement={"a": a, "b": c}, shared_errors=["compression_ratio"])
        with pytest.raises(ValueError, match="no case states one"):
            compare_cases(cases, measurement={"a": a, "b": b}, shared_errors=["trapped_mass"])


@pytest.mark.unit
class TestStatedAndUnstated:
    def test_zero_is_not_the_same_as_unstated(self, cases) -> None:
        zero = measurement_contributions(cases[0], analysis_inputs=AnalysisInputUncertainty(compression_ratio=0.0))
        assert zero.values["ca50"] == {"compression_ratio": 0.0}
        assert not any("compression ratio" in n for n in zero.notes)
        with pytest.raises(ValueError, match="nothing to propagate"):
            pressure_measurement_uncertainty(cases[0], NO_PRESSURE, analysis_inputs=AnalysisInputUncertainty())

    def test_metrics_without_any_source_have_no_uncertainty(self, cases) -> None:
        r = pressure_measurement_uncertainty(cases[0], NO_PRESSURE, analysis_inputs=STATED, n_samples=4)
        assert math.isnan(r.metrics["p_max"].mc_std) and "p_max" not in r.uncertainties()
        assert r.uncertainties()["ca50"] > 0.0

    @pytest.mark.parametrize("change, inputs, message", [
        ({"trapped_mass_kg": None}, {"trapped_mass_relative": 0.01}, "no trapped mass"),
        ({"lambda_air": None}, {"lambda_air_relative": 0.01}, "no lambda_air"),
        ({"wall_heat_transfer": None}, {"wall_heat_loss_relative": 0.1}, "no wall heat loss"),
        ({"wall_heat_transfer": None}, {"wall_temperature_k": 10.0}, "does not come from a correlation"),
        ({}, {"compression_ratio": 11.5}, "too large"),
        ({}, {"wall_temperature_k": 500.0}, "too large"),
    ])
    def test_an_input_that_the_analysis_does_not_use(self, cases, change, inputs, message: str) -> None:
        case = (replace(cases[0], **change) if "wall_heat_transfer" in change
                else replace(cases[0], operating_point=replace(cases[0].operating_point, **change)))
        with pytest.raises((ValueError, PhysicalBoundsError), match=message):
            AnalysisInputUncertainty(**inputs).check(case)

    def test_wall_temperature_is_unused_with_a_traced_loss(self, cases) -> None:
        n = cases[0].trace.crank_angle_deg.size
        traced = replace(cases[0], trace=replace(cases[0].trace, wall_heat_loss_j_per_deg=np.full(n, 0.2)))
        with pytest.raises(ValueError, match="does not come from a correlation"):
            AnalysisInputUncertainty(wall_temperature_k=10.0).check(traced)
        calibrated = replace(cases[0], wall_heat_transfer=WallHeatTransfer("hohenberg", multiplier=1.4, origin="fuel energy"))
        changed = perturb_input(calibrated, "wall_heat_loss", 0.5).wall_heat_transfer
        assert changed is not None and changed.multiplier == pytest.approx(2.1) and changed.origin == "fuel energy"
        assert perturb_input(traced, "wall_heat_loss", 0.5).trace.wall_heat_loss_j_per_deg == pytest.approx(np.full(n, 0.3))

    @pytest.mark.parametrize("inputs", [{"compression_ratio": -0.1}, {"wall_temperature_k": math.inf},
                                        {"wall_heat_loss_relative": 0.5}, {"trapped_mass_relative": 5.0}])
    def test_invalid_values(self, inputs) -> None:
        with pytest.raises(PhysicalBoundsError):
            AnalysisInputUncertainty(**inputs)

    def test_stoichiometric_fuel_with_carbon(self) -> None:
        """Rich products of methane are not available: the slope comes from lambda >= 1."""
        case, u = _cycle("stoich", fuel=METHANE, lambda_air=1.0), 0.01
        r = pressure_measurement_uncertainty(case, NO_PRESSURE, analysis_inputs=AnalysisInputUncertainty(lambda_air_relative=u),
                                             n_samples=8, metrics=("q_gross",))
        lean, here = (compute_cycle_metrics(c).values["q_gross"] for c in (perturb_input(case, "lambda_air", u), case))
        assert r.metrics["q_gross"].signed_contributions["lambda_air"] == pytest.approx(lean - here, rel=1e-9)
        assert r.metrics["q_gross"].mc_valid == 8 and any("lambda >= 1" in n for n in r.notes)


@pytest.mark.strict_audit
class TestValidation:
    def _validate(self, cases, **kw):
        simulation = replace(cases[0], name="cfd", source="synthetic")
        u_num = {k: 0.0 for k in compute_cycle_metrics(cases[0]).values}
        scatter = ExperimentUncertainty(averaged_cycles=1, standard_deviation={k: 0.0 for k in ("ca50", "p_max", "q_gross")})
        return validate_cases(simulation, cases[0], numerical_uncertainties=u_num, experiment_uncertainty=scatter, **kw)

    def test_inputs_enter_u_val(self, cases) -> None:
        pressure = PressureMeasurementUncertainty(tdc_offset_deg=0.1)
        result = self._validate(cases, measurement=pressure, analysis_inputs=STATED)
        expected = measurement_contributions(cases[0], pressure, analysis_inputs=STATED).values
        for key in ("ca50", "q_gross"):
            m = result.metric(key)
            assert {s: m.contributions[s] for s in expected[key]} == pytest.approx({s: abs(v) for s, v in expected[key].items()})
            assert float(m.result.u_val) == pytest.approx(math.hypot(*expected[key].values()))
        assert not set(result.metric("p_max").contributions) & set(INPUT_SOURCE_LABELS)
        assert "Compression ratio" in result.contributions_markdown()
        assert not any("taken as exact" in n for n in result.notes)

    def test_inputs_do_not_replace_the_pressure_errors(self, cases) -> None:
        result = self._validate(cases, analysis_inputs=STATED)
        missing = {m.key: " ".join(m.missing) for m in result.incomplete}
        assert "errors of the pressure" in missing["ca50"] and "errors of the pressure" in missing["p_max"]

    def test_unstated_inputs_are_named(self, cases) -> None:
        note = next(n for n in self._validate(cases, measurement=PressureMeasurementUncertainty(tdc_offset_deg=0.1)).notes
                    if "taken as exact" in n)
        for label in INPUT_SOURCE_LABELS.values():
            assert label.lower() in note.lower()


TABLE = """
[input_uncertainty]
compression_ratio = 0.1
wall_heat_loss_relative = 0.1
wall_temperature_k = 15.0
trapped_mass_relative = 0.02
lambda_air_relative = 0.02
"""


def _write(case: EngineCase, folder: Path, extra: str = TABLE) -> Path:
    path = write_case_directory(case, folder / case.name, trace_format="csv")
    with path.open("a", encoding="utf-8") as handle:
        handle.write("\n" + extra)
    return path


@pytest.fixture(scope="module")
def paths(cases, tmp_path_factory) -> list[Path]:
    root = tmp_path_factory.mktemp("inputs")
    return [_write(c, root) for c in cases]


@pytest.mark.unit
class TestFilesAndCommands:
    def test_case_file(self, paths) -> None:
        assert load_case(paths[0]).input_uncertainty == STATED

    @pytest.mark.parametrize("table, message", [
        ("[input_uncertainty]\ncompression = 0.1\n", "compression"),
        ("[input_uncertainty]\ncompression_ratio = -0.1\n", "compression_ratio"),
        ("[input_uncertainty]\ntrapped_mass_relative = 2.0\n", "below 0.5"),
        ("[input_uncertainty]\nwall_temperature_k = 900.0\n", "too large"),
    ])
    def test_errors_name_the_table(self, cases, tmp_path: Path, table: str, message: str) -> None:
        with pytest.raises(CaseFileError, match=rf"\[input_uncertainty\].*{message}"):
            load_case(_write(cases[0], tmp_path, table))

    def test_measurement_report(self, paths, tmp_path: Path) -> None:
        text = write_measurement_report(paths[0], tmp_path / "m", n_samples=0).markdown
        assert "Pressure measurement: not given" in text and "Wall heat loss: 10 %" in text
        assert "Compression ratio: 0.1" in text and "Wall temperature: 15 K" in text and "without a stated" not in text

    def test_comparison_report(self, paths, tmp_path: Path) -> None:
        report = write_comparison_report(paths, tmp_path / "c", figure=False, measurement=True,
                                         shared_errors=["compression_ratio", "wall_heat_loss"])
        assert "common to all measured cases: Compression ratio, Wall heat loss." in report.markdown
        assert report.comparison.row("ca50").measurement_uncertainties[0] is not None
        unused = write_comparison_report(paths, tmp_path / "u", figure=False)
        assert sum("[input_uncertainty]" in w and "--measurement" in w for w in unused.warnings) == 1

    def test_validation_report(self, paths, cases, tmp_path: Path) -> None:
        report = write_validation_report(paths[0], paths[1], tmp_path / "v")
        assert any("[input_uncertainty] table is not used for the simulation" in w for w in report.warnings)
        assert "([input_uncertainty])" not in report.markdown  # all inputs of the experiment are stated
        bare = write_validation_report(paths[0], _write(cases[1], tmp_path, ""), tmp_path / "w")
        assert "they are taken as exact ([input_uncertainty])" in bare.markdown

    def test_calibration_reads_the_table(self, cases, tmp_path: Path) -> None:
        """Trapped mass and wall temperature of a case file replace the common values; the rest is kept."""
        case = replace(cases[0], scalars={"combustion_efficiency": 1.0})
        common = CalibrationUncertainty(fuel_mass_relative=0.01, trapped_mass_relative=0.04)
        contributions = [write_calibration_report([_write(case, tmp_path / name, table)], tmp_path / f"{name}_out",
                                                  uncertainty=common).calibration.points[0].contributions
                         for name, table in (("options", ""), ("table", TABLE))]
        assert set(contributions[0]) == {"fuel_mass", "trapped_mass"}
        assert set(contributions[1]) == {"fuel_mass", "trapped_mass", "wall_temperature"}
        assert contributions[1]["trapped_mass"] == pytest.approx(0.5 * contributions[0]["trapped_mass"], rel=0.02)

    def test_command_line(self, paths, cases, tmp_path: Path, capsys) -> None:
        files = [str(p) for p in paths]
        assert main(["compare", *files, "--out", str(tmp_path / "c"), "--no-figure", "--measurement",
                     "--shared-errors", *INPUT_SOURCE_LABELS]) == 0
        bare = str(_write(cases[0], tmp_path, ""))
        assert main(["measurement", bare, "--samples", "0", "--out", str(tmp_path / "m"),
                     "--compression-ratio-uncertainty", "0.1", "--wall-heat-loss-uncertainty", "0.1",
                     "--wall-temperature-uncertainty", "15", "--trapped-mass-uncertainty", "0.02",
                     "--lambda-uncertainty", "0.02"]) == 0
        out = capsys.readouterr().out
        assert all(label in out for label in INPUT_SOURCE_LABELS.values())
        assert main(["measurement", bare, "--out", str(tmp_path / "n")]) == 1
        assert "[input_uncertainty]" in capsys.readouterr().err
