"""Thermal-shock error of piezoelectric pressure transducers.

Checks against the published correlations:

- Rai et al. (1999), Eq. 2: hand calculations for both transducers; the Kistler 6125A
  correction is about one third of the Kistler 6123 correction, as the paper states;
  the speed polynomial reproduces the per-speed regressions of their Fig. 18 within
  0.07 bar over 10-60 bar peak pressure;
- Lee et al. (2005), Eq. 3: hand calculation; the error depends only on the temperature
  rise above the cycle minimum, not on the absolute level;
- integration into the measurement-uncertainty budget: the correction and the residual
  reach exactly the gross-work metrics, and the Monte Carlo standard deviation of the
  residual matches its rectangular standard uncertainty.
"""

from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pytest

from combusta import (
    HYDROGEN,
    RAI_1999_KISTLER_6123,
    RAI_1999_KISTLER_6125A,
    PhysicalBoundsError,
    SliderCrankGeometry,
    manufactured_cycle,
    thermal_shock_pressure_error,
)
from combusta.measurement import PressureMeasurementUncertainty, pressure_measurement_uncertainty

GEOM = SliderCrankGeometry(bore_m=0.086, stroke_m=0.086, conrod_m=0.145, compression_ratio=12.0)
BAR = 1.0e5


@pytest.fixture(scope="module")
def bench_case():
    case = manufactured_cycle("bench", GEOM, HYDROGEN, lambda_air=2.0, rpm=2000.0, wall_heat_loss_j=60.0).case
    return replace(case, trace=replace(case.trace, temperature_k=None), source="test_bench")


@pytest.mark.unit
class TestRaiCorrelation:
    def test_kistler_6123_hand_calculation(self) -> None:
        # n = 2: F = 0.0004*4 - 0.006*2 + 0.0315 = 0.0211; O = 0.048*2 = 0.096 bar
        assert RAI_1999_KISTLER_6123.multiplier(2000.0) == pytest.approx(0.0211, rel=1e-12)
        assert RAI_1999_KISTLER_6123.correction_pa(50.0 * BAR, 2000.0) == pytest.approx(1.151 * BAR, rel=1e-12)

    def test_kistler_6125a_hand_calculation(self) -> None:
        # n = 3: F = 0.000133*9 - 0.002*3 + 0.0105 = 0.005697; O = 0.036 bar
        assert RAI_1999_KISTLER_6125A.correction_pa(40.0 * BAR, 3000.0) == pytest.approx(
            (0.005697 * 40.0 + 0.036) * BAR, rel=1e-12)

    def test_6125a_is_about_one_third_of_6123(self) -> None:
        for rpm in np.linspace(1000.0, 5000.0, 9):
            for p_max in np.linspace(20.0, 60.0, 5) * BAR:
                ratio = RAI_1999_KISTLER_6125A.correction_pa(p_max, rpm) / RAI_1999_KISTLER_6123.correction_pa(
                    p_max, rpm)
                assert abs(ratio - 1.0 / 3.0) < 0.15 / 3.0

    @pytest.mark.parametrize(("rpm", "slope", "intercept"), [
        (1000.0, -0.0085, 0.0149), (2000.0, -0.0082, -0.0013), (3500.0, -0.0056, -0.0525), (5000.0, -0.0045, -0.0846),
    ])
    def test_reproduces_fig18_regressions(self, rpm: float, slope: float, intercept: float) -> None:
        # Fig. 18: measured-minus-reference IMEP [bar] against peak pressure [bar], Kistler 6125A.
        for p_bar in np.linspace(10.0, 60.0, 11):
            predicted = -RAI_1999_KISTLER_6125A.correction_pa(p_bar * BAR, rpm) / BAR
            assert abs(predicted - (slope * p_bar + intercept)) < 0.07

    def test_residual_uncertainty_and_range(self) -> None:
        assert RAI_1999_KISTLER_6125A.residual_standard_uncertainty == pytest.approx(0.012 / math.sqrt(12.0))
        assert RAI_1999_KISTLER_6123.residual_standard_uncertainty == pytest.approx(0.029 / math.sqrt(12.0))
        assert RAI_1999_KISTLER_6125A.out_of_range(40.0 * BAR, 2000.0) == []
        reasons = RAI_1999_KISTLER_6125A.out_of_range(80.0 * BAR, 600.0)
        assert len(reasons) == 2 and "600 rpm" in reasons[0] and "80 bar" in reasons[1]

    def test_validation(self) -> None:
        with pytest.raises(PhysicalBoundsError, match="Residual"):
            replace(RAI_1999_KISTLER_6125A, residual_low=0.001)
        with pytest.raises(PhysicalBoundsError, match="rpm_range"):
            replace(RAI_1999_KISTLER_6125A, rpm_range=(3000.0, 1000.0))
        with pytest.raises(PhysicalBoundsError):
            RAI_1999_KISTLER_6125A.correction_pa(-1.0, 2000.0)


@pytest.mark.unit
class TestLeeSurfaceTemperatureModel:
    def test_hand_calculation(self) -> None:
        # dT = 10 K: -sqrt(62.7*100 + 3.5*10) kPa = -79.404 kPa
        dp = thermal_shock_pressure_error([400.0, 410.0, 405.0])
        np.testing.assert_allclose(dp, [0.0, -math.sqrt(6305.0) * 1.0e3, -math.sqrt(62.7 * 25 + 17.5) * 1.0e3],
                                   rtol=1e-12)

    def test_depends_on_fluctuation_only(self) -> None:
        theta = np.linspace(-360.0, 360.0, 721)
        swing = 8.0 * np.exp(-(((theta - 20.0) / 60.0) ** 2))
        low = thermal_shock_pressure_error(420.0 + swing)
        high = thermal_shock_pressure_error(520.0 + swing)
        np.testing.assert_allclose(low, high, rtol=1e-9, atol=1e-2)  # sqrt amplifies round-off at dT ~ 0
        order = np.argsort(swing)
        assert np.all(np.diff(low[order]) <= 1e-9)
        assert low.min() == pytest.approx(-math.sqrt(62.7e6 * 64.0 + 3.5e6 * 8.0), rel=1e-9)

    def test_negative_b_clipped(self) -> None:
        dp = thermal_shock_pressure_error([400.0, 400.2, 402.0], a_pa2_per_k2=60.0e6, b_pa2_per_k=-30.0e6)
        assert dp[1] == 0.0 and dp[2] == pytest.approx(-math.sqrt(60.0e6 * 4.0 - 60.0e6))

    def test_validation(self) -> None:
        with pytest.raises(PhysicalBoundsError):
            thermal_shock_pressure_error([400.0])
        with pytest.raises(PhysicalBoundsError):
            thermal_shock_pressure_error([400.0, 410.0], a_pa2_per_k2=0.0)


@pytest.mark.unit
class TestUncertaintyBudget:
    def test_correction_and_residual_reach_gross_work_metrics_only(self, bench_case) -> None:
        shock = RAI_1999_KISTLER_6125A
        res = pressure_measurement_uncertainty(
            bench_case, PressureMeasurementUncertainty(thermal_shock=shock), n_samples=0)
        imep = res.metrics["imep_gross"].nominal
        p_max = res.metrics["p_max"].nominal
        assert res.corrections["imep_gross"] == pytest.approx(shock.correction_pa(p_max, 2000.0), rel=1e-12)
        eta = res.metrics["eta_indicated_gross"].nominal
        assert res.corrections["eta_indicated_gross"] / eta == pytest.approx(res.corrections["imep_gross"] / imep)
        u_r = shock.residual_standard_uncertainty
        assert res.metrics["imep_gross"].contributions["thermal_shock"] == pytest.approx(imep * u_r)
        assert res.metrics["imep_gross"].u_linear == pytest.approx(imep * u_r)
        for key in ("imep_net", "p_max", "ca50", "q_gross"):
            assert key not in res.corrections and res.metrics[key].contributions == {}
        assert any("not applied" in n for n in res.notes)
        assert not any("extrapolated" in n for n in res.notes)
        text = res.to_markdown()
        assert "Thermal-shock correction" in text and "Thermal shock (residual)" in text

    def test_monte_carlo_matches_rectangular_residual(self, bench_case) -> None:
        shock = RAI_1999_KISTLER_6123
        res = pressure_measurement_uncertainty(
            bench_case, PressureMeasurementUncertainty(thermal_shock=shock), n_samples=2000, seed=3)
        m = res.metrics["imep_gross"]
        assert abs(m.mc_std - m.u_linear) < 3.0 * m.mc_std_se
        assert m.mc_mean == pytest.approx(m.nominal, rel=3.0 * shock.residual_standard_uncertainty / math.sqrt(2000))

    def test_combined_with_trace_sources(self, bench_case) -> None:
        shock = RAI_1999_KISTLER_6125A
        res = pressure_measurement_uncertainty(
            bench_case, PressureMeasurementUncertainty(gain_relative=0.01, thermal_shock=shock), n_samples=0)
        m = res.metrics["imep_gross"]
        assert m.contributions["gain"] == pytest.approx(0.01 * m.nominal, rel=1e-6)
        assert m.u_linear == pytest.approx(math.hypot(m.contributions["gain"], m.contributions["thermal_shock"]))

    def test_extrapolation_is_reported(self) -> None:
        case = manufactured_cycle("slow", GEOM, HYDROGEN, lambda_air=2.0, rpm=600.0).case
        res = pressure_measurement_uncertainty(
            case, PressureMeasurementUncertainty(thermal_shock=RAI_1999_KISTLER_6125A), n_samples=0,
            metrics=("imep_gross",))
        assert any("extrapolated" in n and "600 rpm" in n for n in res.notes)


@pytest.mark.unit
class TestCaseFileAndCli:
    def write(self, bench_case, tmp_path, table: str):
        from combusta import write_case_directory

        path = write_case_directory(bench_case, tmp_path / "bench", trace_format="csv", fuel_key="hydrogen")
        path.write_text(path.read_text(encoding="utf-8") + "\n[measurement]\n" + table, encoding="utf-8")
        return path

    def test_case_file_and_report(self, bench_case, tmp_path) -> None:
        from combusta import load_case, write_measurement_report

        path = self.write(bench_case, tmp_path, 'gain_relative = 0.01\nthermal_shock = "rai1999_kistler_6125a"\n')
        loaded = load_case(path)
        assert loaded.measurement is not None and loaded.measurement.thermal_shock is RAI_1999_KISTLER_6125A
        report = write_measurement_report(path, tmp_path / "out", n_samples=0)
        text = report.report_path.read_text(encoding="utf-8")
        assert "Kistler 6125A (Rai et al., 1999)" in text and "add it to the nominal value" in text
        assert "thermal_shock_correction_si" in report.metrics_path.read_text(encoding="utf-8")

    def test_unknown_correlation_rejected(self, bench_case, tmp_path) -> None:
        from combusta import CaseFileError, load_case

        path = self.write(bench_case, tmp_path, 'thermal_shock = "kistler_9999"\n')
        with pytest.raises(CaseFileError, match="thermal_shock"):
            load_case(path)

    def test_cli(self, bench_case, tmp_path, capsys) -> None:
        from combusta.cli import main

        path = self.write(bench_case, tmp_path, "tdc_offset_deg = 0.1\n")
        code = main(["measurement", str(path), "--thermal-shock", "rai1999_kistler_6123", "--samples", "0",
                     "--out", str(tmp_path / "o")])
        assert code == 0
        assert "Thermal shock (residual)" in capsys.readouterr().out
