"""Measurement uncertainty of a comparison at matched CA50 or at MBT timing (issue #84).

Closed forms use sweeps with linear metrics and an exactly parabolic IMEP, for which the
interpolant and the MBT fit are exact. A disturbance that shifts CA50 by $s^x$ and a metric
$y = a + b\\,x$ by $s^y$ changes the metric at a fixed CA50 by $s^y - b\\,s^x$; a disturbance
$e\\,\\theta$ of the IMEP $c\\,(\\theta - \\theta_0)^2$ moves the MBT timing by $-e / (2 c)$.
The whole chain is compared with a Monte Carlo experiment that disturbs the pressure traces
of two manufactured sweeps and repeats the matched comparison in every trial. The random draws
are scaled to the exact mean, variance, and zero correlation, so that few trials suffice.
"""

from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from scipy.interpolate import PchipInterpolator

from combusta import (
    HYDROGEN,
    AnalysisInputUncertainty,
    CycleMetrics,
    MeasurementContributions,
    PressureMeasurementUncertainty,
    SliderCrankGeometry,
    Sweep,
    SweepError,
    build_sweep,
    compare_matched,
    find_mbt,
    manufactured_cycle,
    matched_measurement,
    measurement_contributions,
    metrics_at,
    perturb_pressure,
    write_case_directory,
    write_matched_report,
)
from combusta.cli import main
from combusta.thermal_shock import RAI_1999_KISTLER_6125A

GEOM = SliderCrankGeometry(bore_m=0.086, stroke_m=0.086, conrod_m=0.145, compression_ratio=12.0)
K = 2.0
T = np.array([-36.0, -31.0, -26.0, -21.0, -16.0, -11.0])
CA50 = 0.8 * T + 25.0
P_MAX = 7.0e6 - 6.0e4 * CA50
CURVATURE = -300.0
IMEP = 9.0e5 + CURVATURE * (T + 22.0) ** 2

GAIN = PressureMeasurementUncertainty(gain_relative=0.01)
TDC = PressureMeasurementUncertainty(tdc_offset_deg=0.2)


def exact_normal(seed: int, trials: int, columns: int) -> np.ndarray:
    """Normal samples scaled to mean 0, variance 1, and no correlation between the columns."""
    z = np.random.default_rng(seed).normal(size=(trials, columns))
    z -= z.mean(axis=0)
    return z @ np.linalg.inv(np.linalg.cholesky(np.cov(z.T).reshape(columns, columns))).T


def linear_sweep(
    name: str,
    disturbances: dict[str, dict[str, Any]],
    inputs: PressureMeasurementUncertainty,
    *,
    noise: list[dict[str, np.ndarray]] | None = None,
    undefined: tuple[str, ...] = (),
    uncertainties: dict[str, float] | None = None,
) -> Sweep:
    """Sweep with the metrics above; ``disturbances`` holds one value or one per case for every
    metric and source."""
    values = {"ignition_timing": T, "ca50": CA50, "p_max": P_MAX, "imep_gross": IMEP, "ei_NOx": 0.01 + 1.0e-4 * CA50}
    metrics = tuple(CycleMetrics(case_name=f"{name}_{i}", values={k: float(v[i]) for k, v in values.items()},
                                 heat_release=cast(Any, None), burn=None) for i in range(T.size))
    measurement = tuple(
        MeasurementContributions(
            case_name=m.case_name, inputs=inputs, undefined=undefined,
            values={k: {s: float(np.broadcast_to(v, T.shape)[i]) for s, v in by_source.items()}
                    for k, by_source in disturbances.items()},
            noise_deviations=noise[i] if noise else {},
        ) for i, m in enumerate(metrics))
    return Sweep(name=name, case_names=tuple(m.case_name for m in metrics), metrics=metrics,
                 uncertainties=tuple(uncertainties or {} for _ in metrics), contains_synthetic=True,
                 measurement=measurement)


def at_ca50(sweep: Sweep, target: float) -> dict[str, dict[str, float]]:
    return matched_measurement(sweep, metrics_at(sweep, control="ca50", target=target))


@pytest.mark.unit
class TestClosedForm:
    def test_error_of_ca50_moves_the_matched_point(self) -> None:
        s = at_ca50(linear_sweep("s", {"ca50": {"tdc": -0.2}, "p_max": {"tdc": 3.0e3}}, TDC), 6.5)
        assert s["p_max"]["tdc"] == pytest.approx(3.0e3 - (-6.0e4) * (-0.2), rel=1e-9)
        assert s["ca50"]["tdc"] == pytest.approx(0.0, abs=1e-12)  # the target is held
        # Not disturbed itself, but read at another point of the sweep.
        assert s["ignition_timing"]["tdc"] == pytest.approx(0.2 / 0.8, rel=1e-9)
        assert s["ei_NOx"]["tdc"] == pytest.approx(1.0e-4 * 0.2, rel=1e-9)

    def test_disturbed_imep_moves_the_mbt_timing(self) -> None:
        slope = 40.0  # Pa/deg
        sweep = linear_sweep("s", {"imep_gross": {"tdc": slope * T}, "ca50": {"tdc": -0.2}}, TDC)
        mbt = find_mbt(sweep)
        s = matched_measurement(sweep, metrics_at(sweep, control="ignition_timing", target=mbt.theta_mbt_deg), mbt)
        shift = -slope / (2.0 * CURVATURE)
        assert s["ignition_timing"]["tdc"] == pytest.approx(shift, rel=1e-6)
        assert s["ca50"]["tdc"] == pytest.approx(-0.2 + 0.8 * shift, rel=1e-6)

    def test_common_gain_does_not_move_the_mbt_timing(self) -> None:
        g = 0.01
        sweep = linear_sweep("s", {"imep_gross": {"gain": g * IMEP}, "p_max": {"gain": g * P_MAX}}, GAIN)
        mbt = find_mbt(sweep)
        point = metrics_at(sweep, control="ignition_timing", target=mbt.theta_mbt_deg)
        s = matched_measurement(sweep, point, mbt)
        assert s["ignition_timing"]["gain"] == pytest.approx(0.0, abs=1e-9)
        assert s["p_max"]["gain"] == pytest.approx(g * point.values["p_max"], rel=1e-9)

    def test_noise_is_independent_between_the_cases(self) -> None:
        """The variances add with the squared weight of every case in the interpolant."""
        sigma = 5.0e3
        noise = [{"p_max": sigma * exact_normal(j, 60, 1)[:, 0]} for j in range(T.size)]
        sweep = linear_sweep("s", {}, PressureMeasurementUncertainty(noise_pa=1.0), noise=noise)
        mbt = find_mbt(sweep)
        assert mbt.theta_mbt_deg == pytest.approx(-22.0)
        s = matched_measurement(sweep, metrics_at(sweep, control="ignition_timing", target=-22.0), mbt)
        weights = []
        for j in range(T.size):
            y = P_MAX.copy()
            y[j] += 1.0
            weights.append(float(PchipInterpolator(T, y)(-22.0)) - float(np.interp(-22.0, T, P_MAX)))
        assert sum(weights) == pytest.approx(1.0, abs=1e-6)
        assert s["p_max"]["noise"] == pytest.approx(sigma * math.hypot(*weights), rel=0.01)

    def test_correlated_noise_of_ca50_and_a_metric(self) -> None:
        """Noise that moves a case along the curve does not change the curve."""
        rng = np.random.default_rng(4)
        d = [rng.normal(0.0, 0.05, 50) for _ in T]
        inputs = PressureMeasurementUncertainty(noise_pa=1.0)
        along = linear_sweep("s", {}, inputs, noise=[{"ca50": x, "p_max": -6.0e4 * x} for x in d])
        across = linear_sweep("s", {}, inputs, noise=[{"ca50": x, "p_max": 6.0e4 * x} for x in d])
        assert at_ca50(along, 6.5)["p_max"]["noise"] == pytest.approx(0.0, abs=1e-3)
        assert at_ca50(across, 6.5)["p_max"]["noise"] > 1.0e3

    def test_noise_moves_the_timing_of_a_three_point_fit_only(self) -> None:
        """With more points the residuals of the fit already contain the scatter."""
        sigma = 200.0
        noise = [{"imep_gross": sigma * exact_normal(j, 60, 1)[:, 0]} for j in range(T.size)]
        sweep = linear_sweep("s", {}, PressureMeasurementUncertainty(noise_pa=1.0), noise=noise)
        for points in (3, 5):
            mbt = find_mbt(sweep, fit_points=points)
            s = matched_measurement(sweep, metrics_at(sweep, control="ignition_timing", target=mbt.theta_mbt_deg), mbt)
            if points == 5:
                assert s["ignition_timing"]["noise"] == pytest.approx(0.0, abs=1e-9)
            else:
                # Vertex of a parabola through (-h, 0, h): gradient of -b / (2 c) at the three points.
                h, offset = 5.0, -22.0 - (-21.0)
                c, b = CURVATURE, -2.0 * CURVATURE * offset
                gradient = [-(db - 2.0 * offset * -dc) / (2.0 * c) for db, dc in (
                    (-1.0 / (2 * h), 1.0 / (2 * h * h)), (0.0, -1.0 / (h * h)), (1.0 / (2 * h), 1.0 / (2 * h * h)))]
                assert -b / (2.0 * c) == pytest.approx(offset)
                assert s["ignition_timing"]["noise"] == pytest.approx(sigma * math.hypot(*gradient), rel=0.01)


@pytest.mark.unit
class TestSignificance:
    DISTURBED = {"ca50": {"tdc": -0.2}, "p_max": {"tdc": 3.0e3}, "imep_gross": {"tdc": 1.0e4 + 40.0 * T}}

    @pytest.mark.parametrize("condition", ["ca50", "mbt"])
    def test_shared_error_cancels_between_identical_sweeps(self, condition: str) -> None:
        a, b = (linear_sweep(n, self.DISTURBED, TDC) for n in "ab")
        for shared in ((), ("tdc",)):
            cmp = (compare_matched([a, b], ca50_deg=6.5, shared_errors=shared) if condition == "ca50"
                   else compare_matched([a, b], at_mbt=True, shared_errors=shared))
            for key in ("p_max", "imep_gross"):
                row = cmp.row(key)
                u = row.measurement_uncertainties[1]
                assert u is not None and u > 0.0
                timing = [t.get(key, 0.0) for t in cmp.timing_uncertainties]
                expected = math.hypot(*timing) if shared else math.hypot(*timing, math.sqrt(2.0) * u)
                assert row.delta_uncertainties[1] == pytest.approx(expected, rel=1e-9, abs=1e-6)
                assert row.significant[1] is False

    def test_parts_are_separate_and_add_in_quadrature(self) -> None:
        numerical = {"p_max": 2.0e4}
        rng = np.random.default_rng(6)

        def noisy_sweep(name: str) -> Sweep:
            sweep = linear_sweep(name, self.DISTURBED, TDC, uncertainties=numerical)
            metrics = tuple(replace(m, values={**m.values, "imep_gross": m.values["imep_gross"] + rng.normal(0.0, 2.0e3)})
                            for m in sweep.metrics)
            return replace(sweep, metrics=metrics)

        sweeps = [noisy_sweep("a"), noisy_sweep("b")]
        cmp = compare_matched(sweeps, at_mbt=True, coverage_factor=3.0)
        row = cmp.row("p_max")
        standard = [matched_measurement(s, p, m)["p_max"]["tdc"] for s, p, m in zip(sweeps, cmp.points, cmp.mbt)]
        assert row.measurement_uncertainties == pytest.approx([3.0 * abs(u) for u in standard], rel=1e-12)
        total = 0.0
        for i in (0, 1):
            timing, measured = cmp.timing_uncertainties[i]["p_max"], row.measurement_uncertainties[i]
            assert row.numerical_uncertainties[i] == pytest.approx(2.0e4) and timing > 0.0 and measured is not None
            assert row.uncertainties[i] == pytest.approx(math.hypot(2.0e4, timing, measured), rel=1e-12)
            total += 2.0e4**2 + timing**2 + measured**2
        assert row.delta_uncertainties[1] == pytest.approx(math.sqrt(total), rel=1e-12)
        frame = cmp.to_dataframe().query("metric == 'p_max' and case == 'b'").iloc[0]
        assert frame["numerical_uncertainty_si"] == pytest.approx(2.0e4)
        assert frame["measurement_uncertainty_si"] == pytest.approx(row.measurement_uncertainties[1])
        assert frame["u_mbt_timing_si"] == pytest.approx(cmp.timing_uncertainties[1]["p_max"])

    def test_shift_alone_does_not_test_a_quantity_with_an_unknown_error(self) -> None:
        """The error of the emission analyser is not given, so the emission index gets no marker."""
        cmp = compare_matched([linear_sweep(n, self.DISTURBED, TDC) for n in "ab"], ca50_deg=6.5)
        assert cmp.row("ei_NOx").measurement_uncertainties == (None, None)
        assert cmp.row("ei_NOx").significant[1] is None
        assert cmp.row("ignition_timing").measurement_uncertainties[0] == pytest.approx(K * 0.25)
        known = compare_matched([linear_sweep(n, self.DISTURBED, TDC, uncertainties={"ei_NOx": 1.0e-4}) for n in "ab"],
                                ca50_deg=6.5).row("ei_NOx")
        assert known.uncertainties[0] == pytest.approx(math.hypot(1.0e-4, K * 2.0e-5), rel=1e-9)

    def test_thermal_shock_reaches_the_gross_work_only(self) -> None:
        inputs = PressureMeasurementUncertainty(thermal_shock=RAI_1999_KISTLER_6125A)
        sweeps = [linear_sweep(n, {"imep_gross": {"thermal_shock": 0.004 * IMEP}}, inputs) for n in "ab"]
        cmp = compare_matched(sweeps, at_mbt=True)
        assert cmp.row("imep_gross").measurement_uncertainties[0] == pytest.approx(
            K * 0.004 * cmp.row("imep_gross").values[0], rel=1e-9)
        assert cmp.row("p_max").measurement_uncertainties[0] is None

    def test_measured_against_simulated_sweep(self) -> None:
        measured = linear_sweep("bench", self.DISTURBED, TDC)
        simulated = replace(linear_sweep("cfd", {}, TDC, uncertainties={"p_max": 3.0e4}), measurement=())
        row = compare_matched([simulated, measured], ca50_deg=6.5).row("p_max")
        assert row.measurement_uncertainties[0] is None and row.numerical_uncertainties == (pytest.approx(3.0e4), None)
        assert row.delta_uncertainties[1] == pytest.approx(math.hypot(3.0e4, K * 9.0e3), rel=1e-9)

    def test_without_measurement_nothing_changes(self) -> None:
        plain = [replace(linear_sweep(n, self.DISTURBED, TDC, uncertainties={"p_max": 3.0e4}), measurement=())
                 for n in "ab"]
        cmp = compare_matched(plain, ca50_deg=6.5)
        assert cmp.coverage_factor is None and cmp.row("p_max").uncertainties == pytest.approx((3.0e4, 3.0e4))
        assert cmp.row("p_max").measurement_uncertainties == (None, None)
        assert "combined numerical uncertainty" in cmp.to_markdown()
        assert "measurement_uncertainty_si" not in cmp.to_dataframe().columns


@pytest.mark.unit
class TestInvalidInput:
    def test_undefined_metrics(self) -> None:
        sweep = linear_sweep("s", {"ca50": {"tdc": -0.2}}, TDC, undefined=("p_max",))
        assert "p_max" not in at_ca50(sweep, 6.5)
        with pytest.raises(SweepError, match="not defined for every trace"):
            at_ca50(linear_sweep("s", {}, TDC, undefined=("ca50",)), 6.5)

    def test_errors_that_reorder_the_sweep(self) -> None:
        jump = np.array([0.0, 0.0, 5.0, 0.0, 0.0, 0.0])
        with pytest.raises(SweepError, match="too fine"):
            at_ca50(linear_sweep("s", {"ca50": {"tdc": jump}}, TDC), 6.5)

    def test_arguments(self) -> None:
        a = linear_sweep("a", {"p_max": {"gain": 1.0}}, GAIN)
        b = linear_sweep("b", {"p_max": {"gain": 1.0}}, PressureMeasurementUncertainty(gain_relative=0.02))
        with pytest.raises(ValueError, match="same standard uncertainty"):
            compare_matched([a, b], ca50_deg=6.5, shared_errors=["gain"])
        with pytest.raises(ValueError, match="noise"):
            compare_matched([a, b], ca50_deg=6.5, shared_errors=["noise"])
        with pytest.raises(SweepError, match="coverage_factor"):
            compare_matched([a, b], ca50_deg=6.5, coverage_factor=0.0)
        plain = [replace(s, measurement=()) for s in (a, b)]
        with pytest.raises(SweepError, match="shared_errors"):
            compare_matched(plain, ca50_deg=6.5, shared_errors=["gain"])
        with pytest.raises(SweepError, match="no measurement uncertainties"):
            at_ca50(plain[0], 6.5)


TIMINGS = (-30.0, -24.0, -18.0, -12.0)
U_TDC, U_OFFSET, U_GAIN = 0.2, 4.0e3, 0.01
BENCH = PressureMeasurementUncertainty(tdc_offset_deg=U_TDC, pegging_offset_pa=U_OFFSET, gain_relative=U_GAIN)


@pytest.fixture(scope="module")
def bench_cases():
    """Two manufactured sweeps as a test bench would record them: no temperature trace."""
    sweeps = {}
    for name, delay, duration in (("slow", 4.0, 42.0), ("fast", 5.0, 30.0)):
        cases = [manufactured_cycle(f"{name}_{s:+.0f}", GEOM, HYDROGEN, lambda_air=2.0, rpm=2000.0,
                                    combustion_start_deg=s + delay, combustion_duration_deg=duration,
                                    wall_heat_loss_j=60.0, ignition_timing_deg=s).case for s in TIMINGS]
        sweeps[name] = [replace(c, trace=replace(c.trace, temperature_k=None)) for c in cases]
    return sweeps


def bench_sweeps(bench_cases, inputs: PressureMeasurementUncertainty) -> list[Sweep]:
    return [build_sweep(name, cases, measurement={c.name: measurement_contributions(c, inputs) for c in cases})
            for name, cases in bench_cases.items()]


@pytest.fixture(scope="module")
def disturbed_sweeps(bench_cases):
    """Per trial: the first sweep, the second with the same errors, and the second with its own."""
    def disturbed(name: str, errors: np.ndarray) -> Sweep:
        tdc, offset, gain = (float(v) for v in errors * (U_TDC, U_OFFSET, U_GAIN))
        return build_sweep(name, [replace(c, trace=replace(c.trace, pressure_pa=perturb_pressure(
            c.trace.crank_angle_deg, c.trace.pressure_pa, tdc_shift_deg=tdc, offset_pa=offset, gain=gain)))
            for c in bench_cases[name]])

    return [(disturbed("slow", z[:3]), disturbed("fast", z[:3]), disturbed("fast", z[3:]))
            for z in exact_normal(84, 60, 6)]


@pytest.mark.strict_audit
class TestAgainstMonteCarlo:
    KEYS = ("ignition_timing", "p_max", "imep_gross", "ca10", "ca90")

    @pytest.mark.parametrize("condition", ["ca50", "mbt"])
    @pytest.mark.parametrize("shared", [True, False])
    def test_difference_of_two_sweeps(self, bench_cases, disturbed_sweeps, condition: str, shared: bool) -> None:
        def compare(sweeps: list[Sweep], errors: tuple[str, ...] = ()):
            return (compare_matched(sweeps, ca50_deg=0.0, shared_errors=errors) if condition == "ca50"
                    else compare_matched(sweeps, at_mbt=True, shared_errors=errors, fit_points=3))

        trials = [compare([slow, same if shared else own]) for slow, same, own in disturbed_sweeps]
        predicted = compare(bench_sweeps(bench_cases, BENCH), ("tdc", "offset", "gain") if shared else ())
        for key in self.KEYS:
            expected = predicted.row(key).delta_uncertainties[1]
            if key == "ignition_timing" and condition == "mbt":
                assert expected is None  # a three-point fit has no timing uncertainty
                continue
            std = float(np.std([t.row(key).deltas[1] for t in trials], ddof=1))
            assert expected is not None
            # 50 Pa of IMEP: its curvature at the maximum, which a linear estimate leaves out.
            assert expected / K == pytest.approx(std, rel=0.05, abs=50.0 if key == "imep_gross" else 0.0), key

    def test_shift_of_the_matched_point_matters(self, bench_cases) -> None:
        """A TDC error leaves the peak pressure of every case unchanged, but not the one at matched CA50."""
        sweep = bench_sweeps(bench_cases, PressureMeasurementUncertainty(tdc_offset_deg=U_TDC))[0]
        own = max(abs(c.values["p_max"]["tdc"]) for c in sweep.measurement)
        point = metrics_at(sweep, control="ca50", target=0.0)
        s = matched_measurement(sweep, point)["p_max"]["tdc"]
        assert own < 0.02 * abs(s)
        ca50_error = np.interp(0.0, sweep.values("ca50"), [c.values["ca50"]["tdc"] for c in sweep.measurement])
        assert s == pytest.approx(-float(ca50_error) * point.sensitivities["p_max"], rel=0.05)


@pytest.mark.strict_audit
class TestOtherAnalysisInputs:
    """Compression ratio, wall heat loss, and the other inputs besides the pressure (issue #76)."""

    # A small step: both ways of forming the difference agree in the limit of no nonlinearity.
    U = AnalysisInputUncertainty(compression_ratio=0.02)

    def sweep(self, cases) -> Sweep:
        return build_sweep("slow", cases, measurement={
            c.name: measurement_contributions(c, None, analysis_inputs=self.U) for c in cases})

    def test_compression_ratio_against_repeated_comparisons(self, bench_cases) -> None:
        """The matched values change as when every case is analyzed again with the other ratio."""
        cases = bench_cases["slow"]
        sweep = self.sweep(cases)
        s = matched_measurement(sweep, metrics_at(sweep, control="ca50", target=0.0))
        # Without the traced volume, which belongs to the ratio of 12, the volume follows the geometry.
        low, high = (metrics_at(build_sweep("slow", [
            replace(c, geometry=replace(c.geometry, compression_ratio=12.0 + d), trace=replace(c.trace, volume_m3=None))
            for c in cases]), control="ca50", target=0.0).values
                     for d in (-0.02, 0.02))
        for key in ("p_max", "ignition_timing", "ca90", "q_gross"):
            change = (high[key] - low[key]) / 2.0
            assert abs(change) > 0.0
            assert s[key]["compression_ratio"] == pytest.approx(change, rel=2e-3), key

    def test_peak_pressure_without_a_pressure_uncertainty_is_not_tested(self, bench_cases) -> None:
        a = self.sweep(bench_cases["slow"])
        b = replace(a, name="b")
        ca50, mbt = compare_matched([a, b], ca50_deg=0.0), compare_matched([a, b], at_mbt=True, fit_points=3)
        assert ca50.row("ca90").significant[1] is False and ca50.row("p_max").significant[1] is None
        assert mbt.row("p_max").measurement_uncertainties == (None, None)  # IMEP, and so MBT, does not change
        shared = compare_matched([a, b], ca50_deg=0.0, shared_errors=["compression_ratio"]).row("ca90")
        assert shared.delta_uncertainties[1] == pytest.approx(0.0, abs=1e-12)

    def test_one_value_per_sweep(self, bench_cases) -> None:
        cases = bench_cases["slow"][:2]
        given = {c.name: measurement_contributions(c, None, analysis_inputs=AnalysisInputUncertainty(compression_ratio=u))
                 for c, u in zip(cases, (0.1, 0.2))}
        with pytest.raises(SweepError, match="one error of the whole sweep"):
            build_sweep("slow", cases, measurement=given)


@pytest.mark.unit
class TestBuildSweep:
    def test_noise_trials_keep_the_correlation_of_the_metrics(self, bench_cases) -> None:
        c = measurement_contributions(bench_cases["slow"][1], PressureMeasurementUncertainty(noise_pa=2.0e3),
                                      noise_samples=30)
        d = c.noise_deviations
        for key in ("ca50", "imep_gross", "burn_duration_10_90"):
            assert float(np.std(d[key], ddof=1)) == pytest.approx(c.values[key]["noise"], rel=1e-12)
            assert abs(float(np.mean(d[key]))) < 4.0 * c.values[key]["noise"] / math.sqrt(30)
        assert d["burn_duration_10_90"] == pytest.approx(d["ca90"] - d["ca10"], abs=1e-9)

    def test_every_case_or_none(self, bench_cases) -> None:
        cases = bench_cases["slow"]
        given = {c.name: measurement_contributions(c, GAIN) for c in cases[1:]}
        with pytest.raises(SweepError, match="no measurement uncertainty for"):
            build_sweep("slow", cases, measurement=given)
        with pytest.raises(SweepError, match="not in sweep"):
            build_sweep("slow", cases, measurement={"other": next(iter(given.values()))})

    def test_one_measurement_chain_per_sweep(self, bench_cases) -> None:
        cases = bench_cases["slow"][:2]
        for second, ok in ((replace(GAIN, noise_pa=1.0e3), True), (replace(GAIN, gain_relative=0.02), False)):
            given = {c.name: measurement_contributions(c, i, noise_samples=2) for c, i in zip(cases, (GAIN, second))}
            if ok:  # noise may differ between recordings
                assert len(build_sweep("slow", cases, measurement=given).measurement) == 2
            else:
                with pytest.raises(SweepError, match="one error of the whole sweep"):
                    build_sweep("slow", cases, measurement=given)


@pytest.fixture(scope="module")
def case_paths(bench_cases, tmp_path_factory) -> list[Path]:
    root, paths = tmp_path_factory.mktemp("bench"), []
    for name, cases in bench_cases.items():
        for case in cases:
            path = write_case_directory(case, root / case.name, trace_format="csv", configuration=name,
                                        uncertainty={"p_max": 2.0e4})
            with path.open("a", encoding="utf-8") as handle:
                handle.write("\n[measurement]\ntdc_offset_deg = 0.1\ngain_relative = 0.01\nnoise_pa = 500.0\n"
                             "\n[input_uncertainty]\ncompression_ratio = 0.2\n")
            paths.append(path)
    return paths


@pytest.mark.unit
class TestReport:
    def test_parts_in_the_report(self, case_paths, tmp_path: Path) -> None:
        report = write_matched_report(case_paths, tmp_path / "mbt", at_mbt=True, figure=False, measurement=True,
                                      shared_errors=["gain"], noise_samples=5)
        for text in ("## Uncertainty of the differences", "slow: numerical", "slow: measurement", "slow: MBT timing",
                     "Transducer gain", "fitted again", "Noise propagated by 5"):
            assert text in report.markdown, text
        assert report.markdown.count("Noise propagated by 5") == 1  # equal notes are listed once
        assert "numerical and measurement uncertainty (k = 2)" in report.table_path.read_text(encoding="utf-8")
        assert not any("[measurement]" in w for w in report.warnings)
        ca50 = write_matched_report(case_paths, tmp_path / "ca50", ca50_deg=0.0, figure=False, measurement=True,
                                    noise_samples=2)
        assert "slow: MBT timing" not in ca50.markdown and "at which the cases are matched" in ca50.markdown

    def test_unused_table_is_reported(self, case_paths, tmp_path: Path) -> None:
        report = write_matched_report(case_paths, tmp_path / "out", ca50_deg=0.0, figure=False)
        for table in ("[measurement]", "[input_uncertainty]"):
            assert sum(table in w and "--measurement" in w for w in report.warnings) == 1
        assert "## Uncertainty of the differences" not in report.markdown
        with pytest.raises(ValueError, match="measurement=True"):
            write_matched_report(case_paths, tmp_path / "x", ca50_deg=0.0, figure=False, shared_errors=["tdc"])

    def test_command_line(self, case_paths, tmp_path: Path, capsys) -> None:
        code = main(["matched", *map(str, case_paths), "--ca50", "0", "--out", str(tmp_path / "cli"), "--no-figure",
                     "--measurement", "--shared-errors", "tdc", "gain", "compression_ratio", "--coverage-factor", "1.96",
                     "--noise-samples", "2"])
        assert code == 0 and "k = 1.96" in capsys.readouterr().out
