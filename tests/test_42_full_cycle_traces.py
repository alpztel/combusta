"""Recordings over the full four-stroke cycle (720 deg), as test benches write them.

The closed-system energy balance holds only while the valves are closed. A manufactured closed
cycle is extended by an exhaust and an intake stroke at low pressure; every combustion result must
stay the one of the closed cycle, while the net IMEP gains the pumping work, which is known.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from combusta import (
    HYDROGEN,
    CycleTrace,
    MultiCycleTrace,
    SliderCrankGeometry,
    WallHeatTransfer,
    analyze_cycles,
    compute_cycle_metrics,
    load_case,
    manufactured_cycle,
    measurement_contributions,
    write_case_directory,
    PhysicalBoundsError,
    PressureMeasurementUncertainty,
)

GEOM = SliderCrankGeometry(bore_m=0.086, stroke_m=0.086, conrod_m=0.145, compression_ratio=12.0)
P_EXHAUST, P_INTAKE = 1.2e5, 0.5e5
COMBUSTION = ("ca10", "ca50", "ca90", "q_gross", "heat_release_fraction", "wall_heat_loss", "p_max", "theta_p_max",
              "imep_gross", "eta_indicated_gross")


def _pair(**kwargs):
    """The closed cycle and the same cycle with its gas exchange, both without a temperature."""
    closed = manufactured_cycle("closed", GEOM, HYDROGEN, lambda_air=2.0, rpm=2000.0, resolution_deg=1.0, **kwargs).case
    tr = closed.trace
    closed = replace(closed, trace=CycleTrace(tr.crank_angle_deg, tr.pressure_pa,
                                              wall_heat_loss_j_per_deg=tr.wall_heat_loss_j_per_deg))
    before, after = np.arange(-360.0, -180.0), np.arange(181.0, 360.0)
    loss = closed.trace.wall_heat_loss_j_per_deg
    full = CycleTrace(
        np.concatenate([before, tr.crank_angle_deg, after]),
        np.concatenate([np.full(before.size, P_INTAKE), tr.pressure_pa, np.full(after.size, P_EXHAUST)]),
        wall_heat_loss_j_per_deg=None if loss is None else np.concatenate([0.0 * before, loss, 0.0 * after]))
    return closed, replace(closed, name="full", trace=full)


@pytest.mark.strict_audit
class TestFullCycle:
    @pytest.mark.parametrize("kwargs", [
        {"wall_heat_loss_j": 60.0},
        {"wall_heat_transfer": WallHeatTransfer("hohenberg"), "wall_temperature_k": 450.0},
        {"wall_heat_transfer": WallHeatTransfer("woschni", motored_exponent=1.36), "wall_temperature_k": 450.0},
    ])
    def test_gas_exchange_does_not_change_the_combustion_results(self, kwargs) -> None:
        closed, full = _pair(**kwargs)
        if "wall_heat_transfer" in kwargs:  # evaluate the correlation instead of the traced loss
            closed, full = (replace(
                c, trace=replace(c.trace, wall_heat_loss_j_per_deg=None), wall_heat_transfer=kwargs["wall_heat_transfer"],
                operating_point=replace(c.operating_point, wall_temperature_k=450.0)) for c in (closed, full))
        a, b = compute_cycle_metrics(closed), compute_cycle_metrics(full)
        for key in COMBUSTION:
            assert b.values[key] == pytest.approx(a.values[key], rel=1e-6, abs=1e-4), key
        assert any("gas exchange" in n for n in b.notes) and not any("gas exchange" in n for n in a.notes)

    def test_net_imep_includes_the_pumping_work(self) -> None:
        """Constant pressures over whole strokes: PMEP = p_intake - p_exhaust."""
        _, full = _pair()
        values = compute_cycle_metrics(full).values
        # The step between the strokes is one sample wide, which costs a little work near BDC.
        assert values["imep_net"] - values["imep_gross"] == pytest.approx(P_INTAKE - P_EXHAUST, rel=1e-3)

    def test_the_result_stays_on_the_grid_of_the_trace(self) -> None:
        _, full = _pair(wall_heat_loss_j=60.0)
        hrr = compute_cycle_metrics(full).heat_release
        theta = full.trace.crank_angle_deg
        np.testing.assert_array_equal(hrr.crank_angle_deg, theta)
        outside = np.abs(theta) > 180.0
        assert not np.any(hrr.dq_gross_j_per_deg[outside]) and not np.any(hrr.dq_net_j_per_deg[outside])
        assert np.all(hrr.cumulative_gross_j[theta < -180.0] == 0.0)
        assert np.ptp(hrr.cumulative_gross_j[theta > 180.0]) == 0.0
        assert hrr.cumulative_gross_j[-1] == pytest.approx(hrr.cumulative_gross_j[theta == 180.0][0])
        assert hrr.mass_fraction_burned is not None
        assert hrr.mass_fraction_burned[0] == 0.0 and hrr.mass_fraction_burned[-1] == 1.0

    def test_every_analysis_accepts_a_full_cycle(self) -> None:
        closed, full = _pair()
        trace = MultiCycleTrace(full.trace.crank_angle_deg, np.vstack([full.trace.pressure_pa] * 3))
        assert analyze_cycles(full, trace).values["ca50"] == pytest.approx([compute_cycle_metrics(closed).values["ca50"]] * 3)
        assert measurement_contributions(full, PressureMeasurementUncertainty(gain_relative=0.01)).values["ca50"]


@pytest.mark.strict_audit
class TestValveTimings:
    def test_pressure_after_the_valve_opens_has_no_influence(self) -> None:
        """Between EVO and BDC a drifting transducer can read values that no closed charge can have."""
        closed, _ = _pair(wall_heat_loss_j=60.0)
        timed = replace(closed, operating_point=replace(
            closed.operating_point, intake_valve_closing_deg=-150.0, exhaust_valve_opening_deg=140.0))
        theta = timed.trace.crank_angle_deg
        pressure = np.where(theta > 140.0, 0.2e5, timed.trace.pressure_pa)
        with pytest.raises(PhysicalBoundsError):
            compute_cycle_metrics(replace(closed, trace=replace(closed.trace, pressure_pa=pressure)))
        expected = compute_cycle_metrics(closed).values
        values = compute_cycle_metrics(replace(timed, trace=replace(timed.trace, pressure_pa=pressure))).values
        for key in ("ca10", "ca50", "ca90", "q_gross", "p_max"):
            assert values[key] == pytest.approx(expected[key], rel=2e-3), key

    def test_the_loss_of_a_correlation_ends_with_the_closed_cycle(self) -> None:
        closed, _ = _pair()
        model = WallHeatTransfer("hohenberg")
        case = replace(closed, trace=replace(closed.trace, wall_heat_loss_j_per_deg=None), wall_heat_transfer=model,
                       operating_point=replace(
                           closed.operating_point, wall_temperature_k=450.0, intake_valve_closing_deg=-150.0,
                           exhaust_valve_opening_deg=140.0))
        cut = (closed.trace.crank_angle_deg >= -150.0) & (closed.trace.crank_angle_deg <= 140.0)
        short = replace(case, trace=CycleTrace(closed.trace.crank_angle_deg[cut], closed.trace.pressure_pa[cut]))
        a, b = (compute_cycle_metrics(c).values["wall_heat_loss"] for c in (case, short))
        assert a == pytest.approx(b, rel=1e-6)

    def test_timings_in_a_case_file(self, tmp_path) -> None:
        closed, _ = _pair()
        op = replace(closed.operating_point, intake_valve_closing_deg=-150.0, exhaust_valve_opening_deg=140.0)
        path = write_case_directory(replace(closed, operating_point=op), tmp_path, trace_format="csv")
        loaded = load_case(path).case.operating_point
        assert (loaded.intake_valve_closing_deg, loaded.exhaust_valve_opening_deg) == (-150.0, 140.0)

    @pytest.mark.parametrize("ivc, evo", [(-150.0, -160.0), (20.0, 140.0), (-150.0, -10.0), (float("nan"), 140.0)])
    def test_impossible_timings(self, ivc: float, evo: float) -> None:
        with pytest.raises(PhysicalBoundsError, match="valve"):
            replace(_pair()[0].operating_point, intake_valve_closing_deg=ivc, exhaust_valve_opening_deg=evo)


@pytest.mark.strict_audit
class TestCombustionDetection:
    """Measured signals carry knock oscillations and noise, which must not hide the combustion."""

    @pytest.fixture(scope="class")
    @classmethod
    def closed(cls):
        return manufactured_cycle("closed", GEOM, HYDROGEN, lambda_air=2.0, rpm=2000.0, resolution_deg=0.5).case

    @staticmethod
    def _with(case, pressure):
        return replace(case, trace=CycleTrace(case.trace.crank_angle_deg, pressure))

    def test_knocking_cycle_keeps_its_burn_angles(self, closed) -> None:
        theta, p = closed.trace.crank_angle_deg, closed.trace.pressure_pa
        clean = compute_cycle_metrics(self._with(closed, p)).values
        ringing = np.where(
            theta > 9.0, 3.0e5 * np.exp(-(theta - 9.0) / 20.0) * np.sin(2.0 * np.pi * (theta - 9.0) / 2.5), 0.0)
        knocking = compute_cycle_metrics(self._with(closed, p + ringing)).values
        for key in ("ca10", "ca50"):
            assert knocking[key] == pytest.approx(clean[key], abs=0.5), key

    def test_motored_cycles_with_noise_have_no_burn_angles(self, closed) -> None:
        volume = GEOM.evaluate(closed.trace.crank_angle_deg).volume_m3
        # Compression and expansion with heat loss: the exponent of the expansion is larger.
        exponent = np.where(closed.trace.crank_angle_deg < 0.0, 1.36, 1.39)
        v_min = float(volume.min())
        motored = 1.0e5 * (volume[0] / v_min) ** 1.36 * (volume / v_min) ** (-exponent)
        rng = np.random.default_rng(42)
        for _ in range(20):
            metrics = compute_cycle_metrics(self._with(closed, motored + rng.normal(0.0, 2.0e3, volume.size)))
            assert metrics.burn is None
