"""Measurement uncertainty in the significance test of a comparison (issue #51).

Closed forms: a gain error scales the peak pressure and IMEP, a pegging offset shifts the
peak pressure and leaves the BDC-to-BDC IMEP unchanged, and an error shared by two cases
enters their difference with the difference of the sensitivities (JCGM 100:2008, Sec. 5.2).
The shared TDC error is compared with a Monte Carlo experiment on the difference itself.
"""

from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path

import numpy as np
import pytest

from combusta import (
    HYDROGEN,
    PressureMeasurementUncertainty,
    SliderCrankGeometry,
    WallHeatTransfer,
    compare_cases,
    compute_cycle_metrics,
    manufactured_cycle,
    measurement_contributions,
    perturb_pressure,
    write_case_directory,
)
from combusta.cli import main
from combusta.report import write_comparison_report
from combusta.thermal_shock import RAI_1999_KISTLER_6125A

GEOM = SliderCrankGeometry(bore_m=0.086, stroke_m=0.086, conrod_m=0.145, compression_ratio=12.0)
K = 2.0


def _bench(name: str, start: float, duration: float):
    """A manufactured cycle as a test bench would record it: no temperature trace."""
    case = manufactured_cycle(name, GEOM, HYDROGEN, lambda_air=2.0, rpm=2000.0, wall_heat_loss_j=60.0,
                              combustion_start_deg=start, combustion_duration_deg=duration).case
    return replace(case, trace=replace(case.trace, temperature_k=None), emissions_kg_per_cycle={"NOx": 2.0e-8})


@pytest.fixture(scope="module")
def cases():
    return _bench("a", -15.0, 45.0), _bench("b", -8.0, 30.0)


@pytest.fixture(scope="module")
def nominal(cases):
    return [compute_cycle_metrics(c).values for c in cases]


def _compare(cases, inputs, *, shared=(), uncertainties=None, **kw):
    contributions = {c.name: measurement_contributions(c, inputs, **kw) for c in cases}
    return compare_cases(list(cases), measurement=contributions, shared_errors=shared, uncertainties=uncertainties)


@pytest.mark.strict_audit
class TestClosedForm:
    def test_gain_of_independent_transducers(self, cases, nominal) -> None:
        g = 0.01
        cmp = _compare(cases, PressureMeasurementUncertainty(gain_relative=g))
        for key in ("p_max", "imep_gross"):
            a, b = nominal[0][key], nominal[1][key]
            row = cmp.row(key)
            assert row.measurement_uncertainties == pytest.approx((K * g * a, K * g * b), rel=1e-6)
            assert row.delta_uncertainties[0] is None
            assert row.delta_uncertainties[1] == pytest.approx(K * g * math.hypot(a, b), rel=1e-6)

    def test_gain_of_the_same_transducer_partly_cancels(self, cases, nominal) -> None:
        g = 0.01
        cmp = _compare(cases, PressureMeasurementUncertainty(gain_relative=g), shared=["gain"])
        for key in ("p_max", "imep_gross"):
            a, b = nominal[0][key], nominal[1][key]
            assert cmp.row(key).delta_uncertainties[1] == pytest.approx(K * g * abs(b - a), rel=1e-4)
            # The uncertainty of each value itself does not change.
            assert cmp.row(key).measurement_uncertainties[1] == pytest.approx(K * g * b, rel=1e-6)

    def test_pegging_offset(self, cases) -> None:
        inputs = PressureMeasurementUncertainty(pegging_offset_pa=4.0e3)
        independent, shared = _compare(cases, inputs), _compare(cases, inputs, shared=["offset"])
        assert independent.row("p_max").delta_uncertainties[1] == pytest.approx(K * 4.0e3 * math.sqrt(2.0), rel=1e-9)
        assert shared.row("p_max").delta_uncertainties[1] == pytest.approx(0.0, abs=1e-3)
        # The IMEP from BDC to BDC does not depend on the offset.
        assert independent.row("imep_gross").measurement_uncertainties[0] == pytest.approx(0.0, abs=1.0)

    def test_an_effect_of_exactly_zero_is_known(self, cases, monkeypatch) -> None:
        """The offset has no effect on the IMEP. Whether rounding leaves 0.0 or 1e-12 depends on the
        processor, so the exact zero is set here: it is a known effect, not a missing one."""
        import combusta.measurement as module

        original = module.pressure_measurement_uncertainty

        def exact(*args, **kw):
            result = original(*args, **kw)
            imep = replace(result.metrics["imep_gross"], signed_contributions={"offset": 0.0})
            return replace(result, metrics={**result.metrics, "imep_gross": imep})

        monkeypatch.setattr(module, "pressure_measurement_uncertainty", exact)
        row = _compare(cases, PressureMeasurementUncertainty(pegging_offset_pa=4.0e3)).row("imep_gross")
        assert row.measurement_uncertainties == (0.0, 0.0) and row.significant[1] is True

    def test_numerical_and_measurement_parts_add_in_quadrature(self, cases, nominal) -> None:
        g = 0.01
        numerical = {"a": {"p_max": 3.0e4}, "b": {"p_max": 5.0e4}}
        row = _compare(cases, PressureMeasurementUncertainty(gain_relative=g), uncertainties=numerical).row("p_max")
        a, b = K * g * nominal[0]["p_max"], K * g * nominal[1]["p_max"]
        assert row.numerical_uncertainties == (3.0e4, 5.0e4)
        assert row.uncertainties == pytest.approx((math.hypot(3.0e4, a), math.hypot(5.0e4, b)), rel=1e-6)
        expected = math.sqrt(3.0e4**2 + 5.0e4**2 + a**2 + b**2)
        assert row.delta_uncertainties[1] == pytest.approx(expected, rel=1e-6)
        assert row.significant == (None, abs(row.deltas[1]) > expected)

    def test_identical_cases_with_shared_errors_are_never_different(self, cases) -> None:
        twin = replace(cases[0], name="twin")
        inputs = PressureMeasurementUncertainty(tdc_offset_deg=0.2, pegging_offset_pa=4.0e3, gain_relative=0.01)
        cmp = _compare((cases[0], twin), inputs, shared=["tdc", "offset", "gain"])
        for row in cmp.rows:
            if row.delta_uncertainties[1] is not None:
                assert row.delta_uncertainties[1] == pytest.approx(0.0, abs=1e-9 * abs(row.baseline_value))
                assert row.significant[1] is False

    def test_thermal_shock_residual_reaches_every_metric_of_the_gross_work(self, cases, nominal) -> None:
        inputs = PressureMeasurementUncertainty(thermal_shock=RAI_1999_KISTLER_6125A)
        cmp = _compare(cases, inputs)
        u = RAI_1999_KISTLER_6125A.residual_standard_uncertainty
        for key in ("imep_gross", "indicated_power_gross", "eta_indicated_gross", "isfc_gross", "is_NOx"):
            assert cmp.row(key).measurement_uncertainties[0] == pytest.approx(K * u * nominal[0][key], rel=1e-9), key
        assert cmp.row("p_max").measurement_uncertainties[0] is None


@pytest.mark.strict_audit
class TestAgainstMonteCarlo:
    def test_shared_tdc_error_in_the_difference(self, cases) -> None:
        """One phasing error drawn per trial and applied to both cases."""
        u, trials = 0.2, 150
        cmp = _compare(cases, PressureMeasurementUncertainty(tdc_offset_deg=u), shared=["tdc"])
        independent = _compare(cases, PressureMeasurementUncertainty(tdc_offset_deg=u))
        rng = np.random.default_rng(11)
        deltas: dict[str, list[float]] = {"imep_gross": [], "ca50": [], "theta_p_max": []}
        for shift in rng.normal(0.0, u, trials):
            values = [compute_cycle_metrics(replace(c, trace=replace(c.trace, pressure_pa=perturb_pressure(
                c.trace.crank_angle_deg, c.trace.pressure_pa, tdc_shift_deg=float(shift))))).values for c in cases]
            for key, d in deltas.items():
                d.append(values[1][key] - values[0][key])
        for key, d in deltas.items():
            std = float(np.std(d, ddof=1))
            expected = cmp.row(key).delta_uncertainties[1]
            assert expected is not None and independent.row(key).delta_uncertainties[1] is not None
            # The error cancels in the angle of peak pressure; about 1e-3 deg of resolution remains.
            assert abs(expected / K - std) < 4.0 * std / math.sqrt(2.0 * (trials - 1)) + 1e-2 * u, key
        # The IMEP errors of both cases have the same sign, so the shared error matters less.
        assert cmp.row("imep_gross").delta_uncertainties[1] < 0.5 * independent.row("imep_gross").delta_uncertainties[1]  # type: ignore[operator]

    def test_noise_is_never_shared(self, cases) -> None:
        inputs = PressureMeasurementUncertainty(noise_pa=2.0e3, gain_relative=0.01)
        cmp = _compare((cases[0], replace(cases[0], name="twin")), inputs, shared=["gain"], noise_samples=40)
        row = cmp.row("imep_gross")
        contributions = measurement_contributions(cases[0], inputs, noise_samples=40).values["imep_gross"]
        assert contributions["noise"] > 0.0
        assert row.delta_uncertainties[1] == pytest.approx(K * math.sqrt(2.0) * contributions["noise"], rel=1e-6)


@pytest.mark.unit
class TestInterface:
    def test_a_simulation_is_tested_against_a_measurement(self, cases) -> None:
        """Each case brings the kind of uncertainty it has."""
        inputs = PressureMeasurementUncertainty(gain_relative=0.01)
        cmp = compare_cases(list(cases), uncertainties={"a": {"p_max": 3.0e4}},
                            measurement={"b": measurement_contributions(cases[1], inputs)})
        row = cmp.row("p_max")
        assert row.numerical_uncertainties == (3.0e4, None) and row.measurement_uncertainties[0] is None
        assert row.significant[1] is not None
        assert cmp.row("ca50").significant[1] is None  # the simulation states none for CA50

    def test_coverage_factor(self, cases) -> None:
        m = {c.name: measurement_contributions(c, PressureMeasurementUncertainty(gain_relative=0.01)) for c in cases}
        one, three = (compare_cases(list(cases), measurement=m, coverage_factor=k).row("p_max") for k in (1.0, 3.0))
        assert three.delta_uncertainties[1] == pytest.approx(3.0 * one.delta_uncertainties[1], rel=1e-12)  # type: ignore[operator]

    def test_quantities_that_pressure_does_not_affect_have_no_measurement_part(self, cases) -> None:
        values = measurement_contributions(cases[0], PressureMeasurementUncertainty(gain_relative=0.01)).values
        assert "is_NOx" in values
        assert not {"ignition_timing", "ei_NOx", "combustion_efficiency", "wall_heat_loss"} & set(values)

    def test_wall_loss_from_a_correlation_depends_on_the_pressure(self, cases) -> None:
        case = replace(cases[0], trace=replace(cases[0].trace, wall_heat_loss_j_per_deg=None),
                       operating_point=replace(cases[0].operating_point, wall_temperature_k=450.0),
                       wall_heat_transfer=WallHeatTransfer("hohenberg"))
        values = measurement_contributions(case, PressureMeasurementUncertainty(gain_relative=0.01)).values
        assert values["wall_heat_loss"]["gain"] > 0.0

    @pytest.mark.parametrize("shared, second, message", [
        (["noise"], 0.01, "noise"),
        (["drift"], 0.01, "drift"),
        (["gain"], 0.02, "same standard uncertainty"),
    ])
    def test_invalid_shared_errors(self, cases, shared, second: float, message: str) -> None:
        m = {c.name: measurement_contributions(c, PressureMeasurementUncertainty(gain_relative=g))
             for c, g in zip(cases, (0.01, second))}
        with pytest.raises(ValueError, match=message):
            compare_cases(list(cases), measurement=m, shared_errors=shared)

    def test_without_measurement_the_comparison_is_unchanged(self, cases) -> None:
        u = {"a": {"p_max": 3.0e4}, "b": {"p_max": 4.0e4}}
        cmp = compare_cases(list(cases), uncertainties=u)
        row = cmp.row("p_max")
        assert row.uncertainties == (3.0e4, 4.0e4) and row.delta_uncertainties[1] == pytest.approx(5.0e4)
        assert row.measurement_uncertainties == (None, None)
        assert "exceeds the combined numerical uncertainty" in cmp.to_markdown()


@pytest.fixture(scope="module")
def case_paths(cases, tmp_path_factory) -> list[Path]:
    root, paths = tmp_path_factory.mktemp("bench"), []
    for case in cases:
        path = write_case_directory(case, root / case.name, trace_format="csv", uncertainty={"p_max": 2.0e4})
        with path.open("a", encoding="utf-8") as handle:
            handle.write("\n[measurement]\ntdc_offset_deg = 0.1\ngain_relative = 0.01\n")
        paths.append(path)
    return paths


@pytest.mark.unit
class TestReport:
    def test_both_parts_are_shown(self, case_paths, tmp_path: Path) -> None:
        import pandas as pd

        report = write_comparison_report(case_paths, tmp_path / "out", figure=False, measurement=True,
                                         shared_errors=["gain"])
        text = report.markdown
        assert "## Uncertainty of the differences" in text and "k = 2" in text
        assert "Transducer gain" in text  # named as shared
        assert "numerical and measurement uncertainty" in report.comparison.to_markdown()
        assert "numerical and measurement uncertainty" in report.table_path.read_text(encoding="utf-8")
        table = pd.read_csv(report.metrics_path).query("metric == 'p_max' and case == 'b'").iloc[0]
        row = report.comparison.row("p_max")
        assert table["numerical_uncertainty_si"] == 2.0e4
        assert table["measurement_uncertainty_si"] == pytest.approx(row.measurement_uncertainties[1])
        assert table["delta_uncertainty_si"] == pytest.approx(row.delta_uncertainties[1])

    def test_unused_measurement_table_is_reported(self, case_paths, tmp_path: Path) -> None:
        report = write_comparison_report(case_paths, tmp_path / "out", figure=False)
        assert sum("[measurement]" in w and "--measurement" in w for w in report.warnings) == 1

    def test_command_line(self, case_paths, tmp_path: Path, capsys) -> None:
        paths = [str(p) for p in case_paths]
        code = main(["compare", *paths, "--out", str(tmp_path / "cli"), "--no-figure", "--measurement",
                     "--shared-errors", "tdc", "gain", "--coverage-factor", "1.96"])
        assert code == 0 and "k = 1.96" in capsys.readouterr().out

    def test_measurement_without_any_table_is_an_error(self, cases, tmp_path: Path, capsys) -> None:
        paths = [str(write_case_directory(c, tmp_path / c.name, trace_format="csv")) for c in cases]
        assert main(["compare", *paths, "--out", str(tmp_path / "cli"), "--no-figure", "--measurement"]) != 0
        assert "[measurement]" in capsys.readouterr().err
