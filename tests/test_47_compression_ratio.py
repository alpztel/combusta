"""Compression ratio, pressure level, and TDC position from the compression stroke (issue #81).

References: closed-form polytropic compression; manufactured motored cycles; Klein, Eriksson &
Åslund (2006), doi:10.1016/j.conengprac.2005.03.022, for the method; excerpts of measured engines
(CC BY 4.0, see ``data/open_engines/README.md``).
"""

from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from combusta import (
    HYDROGEN,
    METHANE,
    CycleTrace,
    EngineCase,
    MultiCycleTrace,
    OperatingPoint,
    SliderCrankGeometry,
    WallHeatTransfer,
    analyze_cycles,
    check_compression_line,
    compare_cases,
    estimate_compression,
    load_case,
    write_multicycle_report,
)
from combusta.exceptions import PhysicalBoundsError
from combusta.synthetic import manufactured_cycle

DATA = Path(__file__).parent / "data" / "open_engines"
WINDOW = (-100.0, -15.0)
LEVEL, TDC = "pressure_offset_pa", "tdc_offset_deg"
MISMATCH = "does not fit the compression ratio"
CFR = SliderCrankGeometry(bore_m=0.08255, stroke_m=0.1143, conrod_m=0.254, compression_ratio=6.8)


def _geometry(ratio: float, offset: float = 0.0) -> SliderCrankGeometry:
    return SliderCrankGeometry(bore_m=0.085, stroke_m=0.09, conrod_m=0.145, compression_ratio=ratio, pin_offset_m=offset)


def _polytropic(ratio: float, n: float = 1.32, offset: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    theta = np.arange(-180.0, 180.25, 0.5)
    volume = _geometry(ratio, offset).evaluate(theta).volume_m3
    return theta, 1.0e5 * (volume.max() / volume) ** n


def _motored(ratio: float, loss: float | None, fuel=METHANE) -> EngineCase:
    model = None if loss is None else WallHeatTransfer("hohenberg", multiplier=loss)
    return manufactured_cycle("motored", _geometry(ratio), fuel, lambda_air=2.0, rpm=1500.0, combustion_efficiency=0.0,
                              wall_heat_transfer=model, wall_temperature_k=400.0).case


@pytest.fixture(scope="module")
def cfr_mean() -> tuple[np.ndarray, np.ndarray]:
    table = pd.read_csv(DATA / "cfr_motored" / "mean.csv").to_numpy()
    return table[:, 0], table[:, 1] * 1e3


@pytest.mark.unit
class TestClosedForm:
    """Exactly polytropic compression returns every parameter."""

    @pytest.mark.parametrize("ratio", [7.0, 12.0, 18.0])
    @pytest.mark.parametrize("offset", [0.0, 0.01])
    def test_ratio_and_exponent(self, ratio: float, offset: float) -> None:
        theta, p = _polytropic(ratio, offset=offset)
        found = estimate_compression(theta, p, _geometry(10.0, offset), window_deg=WINDOW)
        assert found.compression_ratio == pytest.approx(ratio, rel=1e-6)
        assert found.polytropic_exponent == pytest.approx(1.32, rel=1e-6)
        assert found.clearance_volume_m3 == pytest.approx(_geometry(ratio, offset).clearance_volume_m3, rel=1e-6)

    @pytest.mark.parametrize("estimate", [(LEVEL,), (TDC,), (LEVEL, TDC)])
    def test_offsets(self, estimate) -> None:
        theta, p = _polytropic(12.0)
        level = 6.0e3 if LEVEL in estimate else 0.0
        shift = 0.7 if TDC in estimate else 0.0
        # The recording reads `level` too low and its crank angle `shift` too small.
        found = estimate_compression(theta - shift, p - level, _geometry(10.0), window_deg=WINDOW, estimate=estimate)
        assert found.compression_ratio == pytest.approx(12.0, rel=1e-5)
        assert found.pressure_offset_pa == pytest.approx(level, abs=0.5)
        assert found.tdc_offset_deg == pytest.approx(shift, abs=1e-4)
        assert found.parameters == ("compression_ratio", "polytropic_exponent", *estimate)

    def test_sensitivities_are_those_of_a_shifted_trace(self) -> None:
        """Against a repeated fit with a small error of the level and of the crank angle."""
        theta, p = _polytropic(12.0)
        geometry = _geometry(12.0)
        found = estimate_compression(theta, p, geometry, window_deg=(-100.25, -15.25))

        def ratio(dp: float, dt: float) -> float:
            return estimate_compression(theta + dt, p + dp, geometry, window_deg=(-100.25, -15.25)).compression_ratio

        assert found.ratio_per_pa == pytest.approx((ratio(50.0, 0.0) - ratio(-50.0, 0.0)) / 100.0, rel=1e-3)
        assert found.ratio_per_deg == pytest.approx((ratio(0.0, 0.01) - ratio(0.0, -0.01)) / 0.02, rel=1e-3)
        expected = math.sqrt((found.ratio_per_pa * 5e3) ** 2 + (found.ratio_per_deg * 0.5) ** 2)
        assert found.ratio_uncertainty(level_pa=5e3, tdc_deg=0.5) == pytest.approx(expected, rel=1e-4)

    def test_rejected_input(self) -> None:
        theta, p = _polytropic(12.0)
        geometry = _geometry(12.0)
        with pytest.raises(ValueError, match="compression stroke"):
            estimate_compression(theta, p, geometry, window_deg=(-60.0, 20.0))
        with pytest.raises(ValueError, match="samples"):
            estimate_compression(theta, p, geometry, window_deg=(-20.0, -15.0))
        with pytest.raises(ValueError, match="selection"):
            estimate_compression(theta, p, geometry, window_deg=WINDOW, estimate=("gain",))  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="increasing"):
            estimate_compression(theta[::-1], p, geometry, window_deg=WINDOW)
        with pytest.raises(PhysicalBoundsError, match="absolute"):
            estimate_compression(theta, p - 2.0e5, geometry, window_deg=WINDOW)
        with pytest.raises(ValueError, match="No compression ratio fits"):
            estimate_compression(theta, np.full_like(p, 1e5), geometry, window_deg=WINDOW)
        with pytest.raises(PhysicalBoundsError, match=">= 0"):
            estimate_compression(theta, p, geometry, window_deg=WINDOW).ratio_uncertainty(level_pa=-1.0, tdc_deg=0.0)


@pytest.mark.strict_audit
class TestUncertainty:
    """Scatter of repeated noisy traces against the stated uncertainty and correlation."""

    @pytest.mark.parametrize("estimate", [(), (LEVEL,), (TDC,), (LEVEL, TDC)])
    def test_noise(self, estimate) -> None:
        theta, p = _polytropic(12.0)
        rng = np.random.default_rng(5)
        fits = [estimate_compression(theta, p + rng.normal(0.0, 1e3, p.size), _geometry(12.0), window_deg=WINDOW, estimate=estimate)
                for _ in range(150)]
        ratios = np.array([f.compression_ratio for f in fits])
        stated = float(np.median([f.standard_uncertainties["compression_ratio"] for f in fits]))
        # The standard deviation of 150 values is known to 6 %; noise of constant size weights a
        # logarithmic fit wrongly, so its uncertainty is approximate.
        assert ratios.std(ddof=1) == pytest.approx(stated, rel=0.3)
        assert abs(ratios.mean() - 12.0) < 4.0 * ratios.std(ddof=1) / math.sqrt(ratios.size)
        exponents = np.array([f.polytropic_exponent for f in fits])
        measured = float(np.corrcoef(ratios, exponents)[0, 1])
        assert measured == pytest.approx(fits[0].correlation_of("compression_ratio", "polytropic_exponent"), abs=0.02)
        assert measured < -0.95
        # The scatter of the residuals is the noise, and the clearance volume scatters as stated.
        assert np.median([f.residual_rms_pa for f in fits]) == pytest.approx(1e3, rel=0.03)
        volumes = np.array([f.clearance_volume_m3 for f in fits])
        assert volumes.std(ddof=1) == pytest.approx(float(np.median([f.standard_uncertainties["clearance_volume_m3"] for f in fits])), rel=0.3)
        assert not np.median([f.lag1_autocorrelation for f in fits]) > 0.1

    def test_free_offsets_cost_precision(self) -> None:
        theta, p = _polytropic(12.0)
        p = p + np.random.default_rng(1).normal(0.0, 1e3, p.size)
        u = [estimate_compression(theta, p, _geometry(12.0), window_deg=WINDOW, estimate=e).standard_uncertainties["compression_ratio"]
             for e in ((), (LEVEL, TDC))]
        assert u[1] > 4.0 * u[0]


@pytest.mark.strict_audit
class TestMotoredCycles:
    """Manufactured motored cycles with real-gas heat capacity: the bias documented in docs/theory.md, Section 16."""

    @pytest.mark.parametrize(("ratio", "adiabatic", "hohenberg", "doubled"),
                             [(7.0, -3.4, -6.2, -8.8), (10.0, -4.5, -7.6, -10.3), (14.0, -5.9, -9.2, -12.1), (18.0, -7.0, -10.6, -13.7)])
    def test_documented_bias(self, ratio: float, adiabatic: float, hohenberg: float, doubled: float) -> None:
        for loss, expected in ((None, adiabatic), (1.0, hohenberg), (2.0, doubled)):
            trace = _motored(ratio, loss).trace
            found = estimate_compression(trace.crank_angle_deg, trace.pressure_pa, _geometry(ratio), window_deg=WINDOW)
            assert 100.0 * (found.compression_ratio / ratio - 1.0) == pytest.approx(expected, abs=0.1)
            assert found.correlated_residuals

    def test_free_offsets_absorb_the_model_error(self) -> None:
        """Exact level and TDC, but the fit reports offsets, because the compression is not polytropic."""
        trace = _motored(10.0, 1.0).trace
        found = estimate_compression(trace.crank_angle_deg, trace.pressure_pa, _geometry(10.0), window_deg=WINDOW, estimate=(LEVEL, TDC))
        assert found.pressure_offset_pa > 1.0e3
        assert abs(found.compression_ratio - 10.0) > 5.0 * found.standard_uncertainties["compression_ratio"]


@pytest.mark.strict_audit
class TestCfrEngine:
    """The published finding of docs/validation.md: 6.8 is stated, the compression line gives 8.3."""

    def test_finding(self, cfr_mean) -> None:
        theta, p = cfr_mean
        found = estimate_compression(theta, p, CFR, window_deg=WINDOW)
        assert found.compression_ratio == pytest.approx(8.3, abs=0.05)
        assert found.polytropic_exponent == pytest.approx(1.31, abs=0.005)
        assert found.correlated_residuals

    def test_range_with_plausible_errors(self, cfr_mean) -> None:
        """Errors of 10 kPa and 1 deg together; the windows and both ranges are those of docs/validation.md."""
        theta, p = cfr_mean

        def extremes(*ends: float) -> tuple[float, float]:
            ratios = [estimate_compression(theta + dt, p + dp, CFR, window_deg=(lo, hi)).compression_ratio
                      for dp in (-1e4, 0.0, 1e4) for dt in (-1.0, 0.0, 1.0) for lo in (-100.0, -80.0) for hi in ends]
            return min(ratios), max(ratios)

        assert extremes(-30.0, -20.0, -15.0) == pytest.approx((7.1, 9.6), abs=0.05)
        assert extremes(-40.0) == pytest.approx((6.9, 9.9), abs=0.05)
        assert extremes(-50.0)[0] < 6.8


def _measured_cases() -> list[EngineCase]:
    def case(name: str, table: str, column: int, geometry: SliderCrankGeometry, ignition: float | None = None) -> EngineCase:
        data = pd.read_csv(DATA / table / "pressure.csv").to_numpy()
        return EngineCase(name=name, geometry=geometry, source="test_bench", trace=CycleTrace(data[:, 0], data[:, column] * 1e5),
                          operating_point=OperatingPoint(rpm=1500.0, fuel=HYDROGEN, ignition_timing_deg=ignition))

    spark = pd.read_csv(DATA / "rwth_hydrogen" / "published.csv")["Spark_advance_mean_degBTDC"]
    rwth = SliderCrankGeometry(bore_m=0.0719, stroke_m=0.082, conrod_m=0.137, compression_ratio=11.4)
    cases = [case(f"hydrogen {i}", "rwth_hydrogen", i + 1, rwth, -float(s)) for i, s in enumerate(spark)]
    cases += [case(f"alcohol {i}", "rwth_energy", i + 1, SliderCrankGeometry(bore_m=0.075, stroke_m=0.1132, conrod_m=0.22, compression_ratio=r))
              for i, r in enumerate((16.4, 16.4, 17.6))]
    tno = SliderCrankGeometry(bore_m=0.17, stroke_m=0.18, conrod_m=0.3397, compression_ratio=14.0)
    cases += [case(f"diesel {i}", "tno_diesel", i + 1, tno) for i in range(5)]
    for folder in ("avl_optical", "cnr_dual_fuel"):
        loaded = load_case(DATA / folder)
        assert loaded.pegging is not None
        trace = loaded.pegging.trace
        cases.append(replace(loaded.case, trace=CycleTrace(trace.crank_angle_deg, trace.mean_pressure())))
    return cases


class TestCheck:
    """The note of ``compare`` and ``multicycle``."""

    def test_measured_engines(self) -> None:
        """Mean traces of five engines give no note. The allowances of the check were chosen with these data in view."""
        cases = _measured_cases()
        assert len(cases) == 14
        for case in cases:
            for start in (-57.0, -40.0, -20.0):
                assert check_compression_line(case, combustion_start_deg=start) is None, (case.name, start)

    def test_cfr_motored(self, cfr_mean) -> None:
        case = EngineCase(name="CFR", geometry=CFR, source="test_bench", trace=CycleTrace(cfr_mean[0], cfr_mean[1]),
                          operating_point=OperatingPoint(rpm=586.0, fuel=METHANE))
        note = check_compression_line(case, combustion_start_deg=-15.0)
        assert note is not None and MISMATCH in note and "of 6.8" in note and "gives 8.3 ±" in note
        assert check_compression_line(replace(case, geometry=replace(CFR, compression_ratio=8.4)), combustion_start_deg=-15.0) is None

    def test_multicycle_analysis_and_report(self, tmp_path) -> None:
        loaded = load_case(DATA / "cfr_fired")
        assert loaded.pegging is not None
        result = analyze_cycles(loaded.case, loaded.pegging.trace, combustion_window_deg=(-13.0, 90.0))
        assert sum(MISMATCH in note for note in result.mean_cycle.notes) == 1
        report = write_multicycle_report(DATA / "cfr_fired", tmp_path, figure=False, combustion_window_deg=(-13.0, 90.0))
        assert report.markdown.count(MISMATCH) == 1

    def test_comparison(self) -> None:
        """Only the case with the wrong ratio gets the note, and its numbers stay those of the stated geometry."""
        right = _motored(10.0, 1.0)
        right = replace(right, trace=CycleTrace(right.trace.crank_angle_deg, right.trace.pressure_pa))
        wrong = replace(right, name="wrong", geometry=_geometry(7.5))
        comparison = compare_cases([right, wrong])
        notes = [[n for n in m.notes if MISMATCH in n] for m in comparison.metrics]
        assert [len(n) for n in notes] == [0, 1]
        assert "of 7.5" in notes[1][0]
        assert wrong.geometry.compression_ratio == 7.5

    @pytest.mark.parametrize("ratio", [7.0, 10.0, 14.0, 18.0])
    def test_documented_detection_limits(self, ratio: float) -> None:
        """Stated ratios 20 % too low or 55 % too high are reported, the true one and errors of 10 % are not."""
        for loss in (None, 1.0):
            for fuel in (METHANE, HYDROGEN):
                case = _motored(ratio, loss, fuel)
                found = {f: check_compression_line(replace(case, geometry=_geometry(f * ratio)), combustion_start_deg=-15.0) is not None
                         for f in (0.8, 0.9, 1.0, 1.1, 1.55)}
                assert found == {0.8: True, 0.9: False, 1.0: False, 1.1: False, 1.55: True}, (loss, fuel.name)

    def test_window(self) -> None:
        """The window ends at the ignition timing and starts at intake valve closing; without samples there is no note."""
        case = _motored(10.0, None)
        wrong = replace(case, geometry=_geometry(7.0))
        early = replace(wrong, operating_point=replace(wrong.operating_point, ignition_timing_deg=-30.0, intake_valve_closing_deg=-90.0))
        note = check_compression_line(early, combustion_start_deg=-15.0)
        assert note is not None and "between -90 and -30 deg" in note
        late = replace(wrong, operating_point=replace(wrong.operating_point, ignition_timing_deg=5.0))
        note = check_compression_line(late, combustion_start_deg=-40.0)
        assert note is not None and "between -100 and -10 deg" in note
        for ivc in (-20.0, -5.0):
            closed = replace(wrong, operating_point=replace(wrong.operating_point, intake_valve_closing_deg=ivc))
            assert check_compression_line(closed, combustion_start_deg=-15.0) is None

    def test_combustion_window_reaches_the_check(self) -> None:
        """Without an ignition timing, the window of both analyses ends where the combustion window starts."""
        case = replace(_motored(10.0, None), geometry=_geometry(7.0))
        case = replace(case, trace=CycleTrace(case.trace.crank_angle_deg, case.trace.pressure_pa))
        trace = MultiCycleTrace(case.trace.crank_angle_deg, np.stack([case.trace.pressure_pa] * 2))
        for start in (-40.0, -20.0):
            expected = f"between -100 and {start:g} deg"
            multi = analyze_cycles(case, trace, combustion_window_deg=(start, 90.0))
            pair = compare_cases([case, replace(case, name="second")], combustion_window_deg=(start, 90.0))
            for metrics in (multi.mean_cycle, *pair.metrics):
                assert [expected in n for n in metrics.notes if MISMATCH in n] == [True], start
