"""Calibration of the wall heat loss from the fuel energy (issue #75, synthetic part).

Reference: manufactured cycles that lose heat by a correlation with a known multiplier, evaluated
in the forward integration with separate plain-float code. The stated uncertainty is compared with
the scatter of randomly perturbed inputs (JCGM 101:2008) and with closed forms. The tests verify the
method; they do not show that one factor describes a real engine.
"""

from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import trapezoid

from combusta import (
    HYDROGEN,
    METHANE,
    CalibrationUncertainty,
    EngineCase,
    PressureMeasurementUncertainty,
    SliderCrankGeometry,
    WallHeatTransfer,
    calibrate_wall_heat_transfer,
    compute_cycle_metrics,
    load_case,
    manufactured_cycle,
    write_case_directory,
)
from combusta.cli import main
from combusta.exceptions import CaseFileError, PhysicalBoundsError
from combusta.measurement import perturb_pressure
from combusta.thermal_shock import RAI_1999_KISTLER_6125A

GEOM = SliderCrankGeometry(bore_m=0.086, stroke_m=0.086, conrod_m=0.145, compression_ratio=12.0)
HOHENBERG = WallHeatTransfer("hohenberg")
WOSCHNI = WallHeatTransfer("woschni", motored_exponent=1.36, swirl_velocity_m_s=3.0)
INPUTS = CalibrationUncertainty(
    fuel_mass_relative=0.01, trapped_mass_relative=0.02, combustion_efficiency=0.005, wall_temperature_k=20.0,
    pressure=PressureMeasurementUncertainty(tdc_offset_deg=0.1, pegging_offset_pa=2.0e3, gain_relative=0.005))
LOADS = ((0.6e5, 1500.0), (1.0e5, 2000.0), (1.8e5, 2500.0))


def _case(multiplier: float, *, model: WallHeatTransfer = HOHENBERG, fuel=HYDROGEN, efficiency: float = 0.97,
          p_ivc: float = 1.0e5, rpm: float = 2000.0, name: str = "point") -> EngineCase:
    """What a test bench knows of a manufactured cycle: neither the wall loss nor the temperature."""
    case = manufactured_cycle(name, GEOM, fuel, lambda_air=2.0 if fuel is HYDROGEN else 1.2, rpm=rpm, p_ivc_pa=p_ivc,
                              combustion_efficiency=efficiency, wall_heat_transfer=replace(model, multiplier=multiplier),
                              wall_temperature_k=450.0).case
    return replace(case, trace=replace(case.trace, wall_heat_loss_j_per_deg=None, temperature_k=None),
                   scalars={"combustion_efficiency": efficiency}, wall_heat_transfer=model)


@pytest.fixture(scope="module")
def point() -> EngineCase:
    return _case(1.4)


@pytest.fixture(scope="module")
def engine() -> list[EngineCase]:
    """Three loads of an engine whose factor falls with the load."""
    return [_case(c, p_ivc=p, rpm=n, name=f"load {i}") for i, (c, (p, n)) in enumerate(zip((1.6, 1.4, 1.3), LOADS))]


@pytest.mark.strict_audit
class TestKnownFactor:
    @pytest.mark.parametrize("model", [HOHENBERG, WOSCHNI], ids=lambda m: m.model)
    @pytest.mark.parametrize("fuel", [HYDROGEN, METHANE], ids=lambda f: f.name)
    @pytest.mark.parametrize("factor", [0.6, 1.0, 1.9])
    def test_one_point(self, model: WallHeatTransfer, fuel, factor: float) -> None:
        case = _case(factor, model=model, fuel=fuel, efficiency=0.95)
        result = calibrate_wall_heat_transfer(case)
        assert result.multiplier == pytest.approx(factor, rel=2e-3)
        assert result.is_plausible and math.isnan(result.standard_uncertainty) and math.isnan(result.scatter)

    def test_wall_loss_of_the_forward_integration(self) -> None:
        cycle = manufactured_cycle("loss", GEOM, HYDROGEN, lambda_air=2.0, rpm=2000.0, wall_temperature_k=450.0,
                                   wall_heat_transfer=replace(HOHENBERG, multiplier=1.4))
        trace = cycle.case.trace
        assert trace.wall_heat_loss_j_per_deg is not None
        lost = trapezoid(trace.wall_heat_loss_j_per_deg, trace.crank_angle_deg)
        found = calibrate_wall_heat_transfer(_case(1.4, efficiency=1.0)).points[0]
        assert found.wall_loss * found.fuel_energy_j == pytest.approx(float(lost), rel=2e-3)

    def test_several_points_with_one_factor(self) -> None:
        cases = [_case(1.4, p_ivc=p, rpm=n) for p, n in LOADS]
        result = calibrate_wall_heat_transfer(cases, uncertainty=INPUTS)
        assert result.multiplier == pytest.approx(1.4, rel=1e-3)
        assert result.scatter < 1e-3 and max(abs(p.residual) for p in result.points) < 1e-4
        assert result.warnings == ()

    def test_traced_temperature_is_used_as_in_the_analysis(self) -> None:
        """The factor closes the balance of the case as every other analysis sees it."""
        case = _case(1.4)
        cycle = manufactured_cycle("t", GEOM, HYDROGEN, lambda_air=2.0, rpm=2000.0, combustion_efficiency=0.97,
                                   wall_heat_transfer=replace(HOHENBERG, multiplier=1.4), wall_temperature_k=450.0).case
        assert cycle.trace.temperature_k is not None
        case = replace(case, trace=replace(case.trace, temperature_k=1.02 * cycle.trace.temperature_k))
        result = calibrate_wall_heat_transfer(case, uncertainty=INPUTS)
        metrics = compute_cycle_metrics(replace(case, wall_heat_transfer=result.wall_heat_transfer()))
        assert metrics["heat_release_fraction"] == pytest.approx(0.97, abs=1e-5)
        assert "trapped_mass" not in result.points[0].contributions and any("traced gas temperature" in n for n in result.notes)

    def test_factor_already_set_is_ignored(self, point: EngineCase) -> None:
        """The result refers to the published constants, not to an earlier calibration."""
        again = replace(point, wall_heat_transfer=replace(HOHENBERG, multiplier=1.7, origin="an earlier fit"))
        assert calibrate_wall_heat_transfer(again).multiplier == pytest.approx(1.4, rel=1e-3)
        assert calibrate_wall_heat_transfer([again, point]).multiplier == pytest.approx(1.4, rel=1e-3)

    def test_calibrated_case_releases_the_converted_fuel_energy(self, point: EngineCase) -> None:
        model = calibrate_wall_heat_transfer(point).wall_heat_transfer()
        metrics = compute_cycle_metrics(replace(point, wall_heat_transfer=model))
        assert metrics["heat_release_fraction"] == pytest.approx(0.97, abs=1e-5)
        assert any("multiplier from fit to the fuel energy of 1 synthetic operating point" in n for n in metrics.notes)


@pytest.mark.strict_audit
class TestSeveralPoints:
    def test_common_factor_minimizes_the_squared_residuals(self, engine: list[EngineCase]) -> None:
        result = calibrate_wall_heat_transfer(engine)
        assert [p.multiplier for p in result.points] == pytest.approx([1.6, 1.4, 1.3], rel=2e-3)
        assert result.scatter == pytest.approx(np.std([1.6, 1.4, 1.3], ddof=1), rel=0.01)

        def squares(factor: float) -> float:
            model = replace(HOHENBERG, multiplier=factor)
            return sum((0.97 - compute_cycle_metrics(replace(c, wall_heat_transfer=model))["heat_release_fraction"]) ** 2
                       for c in engine)

        steps = np.array([-0.05, 0.0, 0.05])
        a, b, _ = np.polyfit(steps, [squares(result.multiplier + s) for s in steps], 2)
        assert a > 0.0 and abs(-b / (2.0 * a)) < 2e-3
        assert sum(p.residual**2 for p in result.points) == pytest.approx(squares(result.multiplier), rel=1e-6)
        assert result.points[0].residual > 0.0 > result.points[2].residual

    def test_open_balance_is_reported(self, engine: list[EngineCase]) -> None:
        small = CalibrationUncertainty(fuel_mass_relative=0.001)
        warnings = calibrate_wall_heat_transfer(engine, uncertainty=small).warnings
        assert any("load 0" in w and "One factor does not describe" in w for w in warnings)

    def test_common_errors_do_not_hide_a_trend_with_the_load(self, engine: list[EngineCase]) -> None:
        """Common errors shift every point alike. They widen u(C), but must not excuse the residuals."""
        result = calibrate_wall_heat_transfer(engine, uncertainty=INPUTS)
        first = result.points[0]
        assert abs(first.residual) < 2.0 * first.sensitivity * first.standard_uncertainty  # the naive comparison sees nothing
        assert first.residual > 2.0 * first.residual_uncertainty
        assert any("load 0" in w and "One factor does not describe" in w for w in result.warnings)
        unknown = calibrate_wall_heat_transfer(engine)
        assert any("cannot show whether one factor describes" in w for w in unknown.warnings)

    @pytest.mark.parametrize("shared", [True, False])
    def test_residual_uncertainty_against_perturbed_fits(self, shared: bool) -> None:
        """Refit with each error applied to all points at once, or to one point after the other.

        The points have one factor: the formula leaves out terms proportional to the residual itself.
        """
        cases = [_case(1.4, p_ivc=p, rpm=n) for p, n in LOADS]
        sources = ("trapped_mass", "gain")
        only = CalibrationUncertainty(trapped_mass_relative=0.02, pressure=PressureMeasurementUncertainty(gain_relative=0.005))
        nominal = calibrate_wall_heat_transfer(cases, uncertainty=only, shared_errors=sources if shared else ())
        variance = np.zeros(3)
        for source in sources:
            for group in ([{0, 1, 2}] if shared else [{0}, {1}, {2}]):
                fits = [calibrate_wall_heat_transfer([_perturbed(c, **{source: sign}) if i in group else c for i, c in enumerate(cases)])
                        for sign in (1.0, -1.0)]
                variance += np.array([(a.residual - b.residual) / 2.0 for a, b in zip(fits[0].points, fits[1].points)]) ** 2
        found = np.array([p.residual_uncertainty for p in nominal.points])
        np.testing.assert_allclose(found, np.sqrt(variance), rtol=0.05, atol=2e-5)

    def test_shared_and_independent_errors(self, engine: list[EngineCase]) -> None:
        shared = calibrate_wall_heat_transfer(engine, uncertainty=INPUTS)
        independent = calibrate_wall_heat_transfer(engine, uncertainty=INPUTS, shared_errors=())
        terms = {s: np.array([p.weight * p.contributions[s] for p in shared.points]) for s in shared.points[0].contributions}
        assert len(terms) == 7
        assert shared.standard_uncertainty == pytest.approx(math.sqrt(sum(t.sum() ** 2 for t in terms.values())), rel=1e-12)
        assert independent.standard_uncertainty == pytest.approx(math.sqrt(sum((t**2).sum() for t in terms.values())), rel=1e-12)
        assert independent.standard_uncertainty < 0.7 * shared.standard_uncertainty

    def test_mixed_engines_and_fuels_are_reported(self, point: EngineCase) -> None:
        other = _case(1.4, fuel=METHANE)
        other = replace(other, geometry=replace(GEOM, conrod_m=0.146))
        text = " ".join(calibrate_wall_heat_transfer([point, other]).warnings)
        assert "different geometries" in text and "different fuels" in text


@pytest.mark.strict_audit
class TestUncertainty:
    def test_fuel_energy_in_closed_form(self, point: EngineCase) -> None:
        """At a fixed heat release, dC = d(eta E) / (dQ/dC)."""
        only = CalibrationUncertainty(fuel_mass_relative=0.01, combustion_efficiency=0.005)
        p = calibrate_wall_heat_transfer(point, uncertainty=only).points[0]
        assert p.contributions == pytest.approx({"fuel_mass": 0.0097 / p.sensitivity, "combustion_efficiency": 0.005 / p.sensitivity})
        assert p.sensitivity * p.standard_uncertainty == pytest.approx(math.hypot(0.0097, 0.005))
        assert math.isnan(p.residual_uncertainty)

    @pytest.mark.parametrize("source", ["trapped_mass", "offset", "gain", "tdc", "wall_temperature"])
    def test_each_input_against_a_repeated_fit(self, point: EngineCase, source: str) -> None:
        """Size and sign of every propagated input."""
        contribution = calibrate_wall_heat_transfer(point, uncertainty=INPUTS).points[0].contributions[source]
        plus, minus = (calibrate_wall_heat_transfer(_perturbed(point, **{source: s})).multiplier for s in (1.0, -1.0))
        assert contribution == pytest.approx((plus - minus) / 2.0, rel=0.02)

    def test_scatter_of_perturbed_inputs(self, point: EngineCase) -> None:
        """200 fits with all inputs perturbed at once; the standard error of their deviation is 5 %."""
        stated = calibrate_wall_heat_transfer(point, uncertainty=INPUTS).standard_uncertainty
        rng = np.random.default_rng(75)
        names = ("fuel_mass", "combustion_efficiency", "trapped_mass", "offset", "gain", "tdc", "wall_temperature")
        factors = np.array([calibrate_wall_heat_transfer(_perturbed(point, **dict(zip(names, rng.normal(size=7))))).multiplier
                            for _ in range(200)])
        assert np.std(factors, ddof=1) == pytest.approx(stated, rel=0.15)
        assert np.mean(factors) == pytest.approx(1.4, abs=3.0 * stated / math.sqrt(200))
        assert 0.90 < np.mean(np.abs(factors - 1.4) < 2.0 * stated) < 0.99

    def test_wrong_compression_ratio_looks_like_a_wall_loss(self, point: EngineCase) -> None:
        """An error outside the budget: 13 instead of 12 raises the factor by 6 %, and no finding shows it."""
        wrong = replace(point, geometry=replace(GEOM, compression_ratio=13.0), trace=replace(point.trace, volume_m3=None))
        result = calibrate_wall_heat_transfer(wrong, uncertainty=INPUTS)
        assert result.multiplier == pytest.approx(1.485, abs=0.01)
        assert result.warnings == () and any("compression ratio" in n for n in result.notes)

    @pytest.mark.parametrize("ratio, timing, reported", [(16.0, -15.0, True), (10.0, -15.0, True), (15.0, -15.0, False), (18.0, None, False)])
    def test_only_large_errors_of_the_compression_ratio_are_reported(
        self, point: EngineCase, ratio: float, timing: float | None, reported: bool,
    ) -> None:
        """True ratio 12. Without an ignition timing the check has a shorter window and misses even 18."""
        wrong = replace(point, name="wrong ratio", geometry=replace(GEOM, compression_ratio=ratio), trace=replace(point.trace, volume_m3=None),
                        operating_point=replace(point.operating_point, ignition_timing_deg=timing))
        warnings = calibrate_wall_heat_transfer([point, wrong]).warnings
        found = [w.split(":")[0] for w in warnings if "does not fit the compression ratio" in w]
        assert found == (["wrong ratio"] if reported else [])

    def test_notes_name_what_is_missing(self, point: EngineCase) -> None:
        pressure = PressureMeasurementUncertainty(gain_relative=0.01, noise_pa=500.0, thermal_shock=RAI_1999_KISTLER_6125A)
        result = calibrate_wall_heat_transfer(point, uncertainty=CalibrationUncertainty(pressure=pressure))
        text = " ".join(result.notes)
        assert "fuel mass, combustion efficiency, trapped mass, pressure level, TDC phasing, wall temperature" in text
        assert "noise and thermal shock" in text and "single point" in text
        assert set(result.points[0].contributions) == {"gain"}


def _perturbed(case: EngineCase, *, fuel_mass: float = 0.0, combustion_efficiency: float = 0.0, trapped_mass: float = 0.0,
               offset: float = 0.0, gain: float = 0.0, tdc: float = 0.0, wall_temperature: float = 0.0) -> EngineCase:
    """The case with its inputs changed by multiples of the standard uncertainties in ``INPUTS``."""
    op, u = case.operating_point, INPUTS
    assert op.fuel_mass_per_cycle_kg and op.trapped_mass_kg and op.wall_temperature_k
    pressure = perturb_pressure(case.trace.crank_angle_deg, case.trace.pressure_pa, tdc_shift_deg=tdc * u.pressure.tdc_offset_deg,
                                offset_pa=offset * u.pressure.pegging_offset_pa, gain=gain * u.pressure.gain_relative)
    return replace(
        case, trace=replace(case.trace, pressure_pa=pressure),
        scalars={"combustion_efficiency": 0.97 + combustion_efficiency * u.combustion_efficiency},
        operating_point=replace(op, fuel_mass_per_cycle_kg=op.fuel_mass_per_cycle_kg * (1.0 + fuel_mass * u.fuel_mass_relative),
                                trapped_mass_kg=op.trapped_mass_kg * (1.0 + trapped_mass * u.trapped_mass_relative),
                                wall_temperature_k=op.wall_temperature_k + wall_temperature * u.wall_temperature_k))


@pytest.mark.strict_audit
class TestRefusals:
    def test_implausible_factor_is_not_applied_silently(self) -> None:
        result = calibrate_wall_heat_transfer(_case(2.6))
        assert result.multiplier == pytest.approx(2.6, rel=2e-3)
        assert not result.is_plausible and any("plausible range" in w for w in result.warnings)
        with pytest.raises(PhysicalBoundsError, match="not applied"):
            result.wall_heat_transfer()
        assert result.wall_heat_transfer(accept_implausible=True).multiplier == result.multiplier

    def test_balance_that_no_wall_loss_closes(self, point: EngineCase) -> None:
        with pytest.raises(PhysicalBoundsError, match="without a wall loss is already"):
            calibrate_wall_heat_transfer(replace(point, scalars={"combustion_efficiency": 0.6}))
        op = point.operating_point
        assert op.fuel_mass_per_cycle_kg is not None
        rich = replace(point, operating_point=replace(op, fuel_mass_per_cycle_kg=20.0 * op.fuel_mass_per_cycle_kg))
        with pytest.raises(PhysicalBoundsError, match="no factor up to 16"):
            calibrate_wall_heat_transfer(rich)

    def test_missing_or_contradictory_inputs(self, point: EngineCase) -> None:
        op = point.operating_point
        traced = replace(point, trace=replace(point.trace, wall_heat_loss_j_per_deg=np.zeros_like(point.trace.pressure_pa)))
        for case, message in (
            (replace(point, scalars={}), "combustion efficiency is unknown"),
            (replace(point, wall_heat_transfer=None), "no wall heat-transfer correlation"),
            (replace(point, operating_point=replace(op, fuel_mass_per_cycle_kg=None)), "fuel_mass_per_cycle_kg"),
            (traced, "takes precedence"),
        ):
            with pytest.raises(ValueError, match=message):
                calibrate_wall_heat_transfer(case)
        no_wall = replace(point, wall_heat_transfer=None, operating_point=replace(op, wall_temperature_k=None))
        with pytest.raises(ValueError, match="wall_temperature_k is required"):
            calibrate_wall_heat_transfer(no_wall, HOHENBERG)
        with pytest.raises(PhysicalBoundsError, match="combustion_efficiency"):
            calibrate_wall_heat_transfer(replace(point, scalars={"combustion_efficiency": 1.2}))
        with pytest.raises(ValueError, match="different wall heat-transfer correlations"):
            calibrate_wall_heat_transfer([point, replace(point, wall_heat_transfer=WOSCHNI)])
        with pytest.raises(ValueError, match="At least one"):
            calibrate_wall_heat_transfer([])
        with pytest.raises(ValueError, match="2 uncertainties given for 1"):
            calibrate_wall_heat_transfer(point, uncertainty=[INPUTS, INPUTS])
        with pytest.raises(ValueError, match="shared_errors"):
            calibrate_wall_heat_transfer(point, shared_errors=("blow-by",))

    @pytest.mark.parametrize("values", [{"fuel_mass_relative": -0.1}, {"trapped_mass_relative": 0.6}, {"wall_temperature_k": math.nan}])
    def test_invalid_uncertainties(self, values: dict[str, float]) -> None:
        with pytest.raises(PhysicalBoundsError):
            CalibrationUncertainty(**values)  # type: ignore[arg-type]


@pytest.mark.strict_audit
class TestFilesAndCommand:
    @staticmethod
    def _write(case: EngineCase, folder: Path) -> Path:
        path = write_case_directory(case, folder, trace_format="csv")
        path.write_text(path.read_text(encoding="utf-8") + "\n[measurement]\ngain_relative = 0.005\ntdc_offset_deg = 0.1\n",
                        encoding="utf-8")
        return path

    def test_command_writes_a_table_that_a_case_file_accepts(self, engine: list[EngineCase], tmp_path: Path, capsys) -> None:
        paths = [self._write(c, tmp_path / f"case{i}") for i, c in enumerate(engine)]
        out = tmp_path / "out"
        assert main(["calibrate", *map(str, paths), "--fuel-mass-uncertainty", "0.01", "--out", str(out)]) == 0
        assert "Factor 1.4" in capsys.readouterr().out
        report = (out / "calibration_report.md").read_text(encoding="utf-8")
        assert "synthetic verification data" in report and "Transducer gain" in report and "Trapped mass" not in report
        assert (out / "calibration.csv").read_text(encoding="utf-8").count("\n") == 4

        table = (out / "wall_heat_transfer.toml").read_text(encoding="utf-8")
        text = paths[0].read_text(encoding="utf-8")
        start = text.index("[wall_heat_transfer]")
        paths[0].write_text(text[:start] + table + text[text.index("\n[", start):], encoding="utf-8")
        model = load_case(paths[0]).case.wall_heat_transfer
        assert model is not None and model.origin is not None
        assert model.multiplier == pytest.approx(calibrate_wall_heat_transfer(engine).multiplier, rel=1e-5)
        assert "3 synthetic operating points" in model.origin and "bar gross IMEP" in model.origin

    def test_implausible_factor_writes_no_table(self, tmp_path: Path, capsys) -> None:
        path, out = self._write(_case(2.6), tmp_path / "case"), tmp_path / "out"
        table = out / "wall_heat_transfer.toml"
        assert main(["calibrate", str(path), "--accept-implausible", "--out", str(out)]) == 0
        assert table.is_file()
        assert main(["calibrate", str(path), "--out", str(out)]) == 0
        assert not table.exists() and "no [wall_heat_transfer] table was written" in capsys.readouterr().out
        assert "was not written as a table" in (out / "calibration_report.md").read_text(encoding="utf-8")

    def test_a_value_is_not_taken_for_an_uncertainty(self, capsys) -> None:
        with pytest.raises(SystemExit):
            main(["calibrate", "case", "--wall-temperature", "400"])
        assert "unrecognized arguments: --wall-temperature" in capsys.readouterr().err

    def test_origin(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="origin"):
            WallHeatTransfer("hohenberg", origin="two\nlines")
        assert "not calibrated" in HOHENBERG.describe(450.0)
        path = self._write(_case(1.4), tmp_path)
        text = path.read_text(encoding="utf-8").replace('model = "hohenberg"', 'model = "hohenberg"\norigin = 3')
        path.write_text(text, encoding="utf-8")
        with pytest.raises(CaseFileError, match="'origin' must be a string"):
            load_case(path)
