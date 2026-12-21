"""Wall heat loss from the Woschni and Hohenberg correlations in the case workflow (issue #48).

References: Woschni (1967, SAE 670931) and Hohenberg (1979, SAE 790825), written out by hand
in the first test; manufactured cycles whose forward integration loses heat by the same
correlation, evaluated there with separate plain-float code.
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
    SliderCrankGeometry,
    WallHeatTransfer,
    analyze_cycles,
    compute_cycle_metrics,
    compute_heat_release,
    load_case,
    manufactured_cycle,
    write_case_directory,
)
from combusta.exceptions import CaseFileError, PhysicalBoundsError
from combusta.multicycle import MultiCycleTrace
from combusta.report import write_comparison_report

GEOM = SliderCrankGeometry(bore_m=0.086, stroke_m=0.086, conrod_m=0.145, compression_ratio=12.0,
                           pin_offset_m=1.0e-3, crown_area_multiplier=1.1)
T_WALL = 450.0
MODELS = {
    "hohenberg": WallHeatTransfer(model="hohenberg", multiplier=1.4),
    "woschni": WallHeatTransfer(model="woschni", multiplier=1.4, motored_exponent=1.36, swirl_velocity_m_s=3.0),
}


@pytest.fixture(scope="module", params=list(MODELS))
def lossy(request):
    """A manufactured cycle that loses heat by a correlation, and that correlation."""
    model = MODELS[request.param]
    return model, manufactured_cycle(request.param, GEOM, HYDROGEN, lambda_air=2.0, rpm=2000.0,
                                     wall_heat_transfer=model, wall_temperature_k=T_WALL)


def _without_loss_column(case, model, *, temperature: bool = True):
    trace = replace(case.trace, wall_heat_loss_j_per_deg=None,
                    temperature_k=case.trace.temperature_k if temperature else None)
    return replace(case, trace=trace, wall_heat_transfer=model)


@pytest.mark.unit
class TestLossRate:
    def test_hand_calculation(self) -> None:
        theta = np.array([-120.0, -20.0, 10.0])
        p, t = np.array([1.2e5, 2.0e6, 5.0e6]), np.array([340.0, 800.0, 2000.0])
        kin = GEOM.evaluate(theta)
        v, n, sp = kin.volume_m3, 2000.0, 2.0 * 0.086 * 2000.0 / 60.0
        area = 2.0 * 1.1 * GEOM.piston_area_m2 + math.pi * 0.086 * v / GEOM.piston_area_m2
        h_h = 130.0 * v**-0.06 * (p / 1e5) ** 0.8 * t**-0.4 * (sp + 1.4) ** 0.8
        motored = p[0] * (v[0] / v) ** 1.36
        w = 2.28 * sp + 0.308 * 3.0 + 3.24e-3 * GEOM.displaced_volume_m3 * t[0] / (p[0] * v[0]) * np.maximum(p - motored, 0)
        h_w = 130.0 * 0.086**-0.2 * (p / 1e5) ** 0.8 * t**-0.53 * w**0.8
        for name, h in (("hohenberg", h_h), ("woschni", h_w)):
            rate = MODELS[name].loss_rate(theta, p, v, t, geometry=GEOM, rpm=n, wall_temperature_k=T_WALL)
            np.testing.assert_allclose(rate, 1.4 * h * area * (t - T_WALL) / (6.0 * n), rtol=1e-12)

    def test_reference_state_is_taken_at_the_given_angle(self) -> None:
        """A trace that starts before IVC must not use its first sample as the motored reference."""
        theta = np.arange(-300.0, 60.5, 1.0)
        kin = GEOM.evaluate(theta)
        p, t = 1.0e5 * np.ones_like(theta), 400.0 * np.ones_like(theta)
        i = int(np.argmin(np.abs(theta + 140.0)))
        closed = np.arange(theta.size) >= i
        p[closed] = 1.0e5 * (kin.volume_m3[i] / kin.volume_m3[closed]) ** 1.4
        p[theta > 0] *= 1.5
        full = WallHeatTransfer(model="woschni", motored_exponent=1.36, reference_angle_deg=-140.0)
        kw = dict(geometry=GEOM, rpm=2000.0, wall_temperature_k=T_WALL)
        rate = full.loss_rate(theta, p, kin.volume_m3, t, **kw)
        cut = full.loss_rate(theta[closed], p[closed], kin.volume_m3[closed], t[closed], **kw)
        np.testing.assert_allclose(rate[closed], cut, rtol=1e-12)

    @pytest.mark.parametrize("arguments, message", [
        (dict(model="annand"), "model"),
        (dict(model="woschni"), "motored_exponent"),
        (dict(model="woschni", motored_exponent=0.9), "motored_exponent"),
        (dict(model="hohenberg", motored_exponent=1.35), "woschni"),
        (dict(model="hohenberg", swirl_velocity_m_s=2.0), "woschni"),
        (dict(model="hohenberg", multiplier=0.0), "multiplier"),
    ])
    def test_invalid_settings(self, arguments, message: str) -> None:
        with pytest.raises((ValueError, PhysicalBoundsError), match=message):
            WallHeatTransfer(**arguments)


@pytest.mark.strict_audit
class TestCycleMetrics:
    @pytest.mark.parametrize("temperature", [True, False])
    def test_prescribed_heat_release_and_loss_are_recovered(self, lossy, temperature: bool) -> None:
        """The loss depends on the temperature, which without a trace depends on the burned fraction."""
        model, cycle = lossy
        loss = cycle.case.trace.wall_heat_loss_j_per_deg
        total = float(trapezoid(loss, cycle.case.trace.crank_angle_deg))
        assert total > 30.0
        m = compute_cycle_metrics(_without_loss_column(cycle.case, model, temperature=temperature))
        assert m["q_gross"] == pytest.approx(cycle.total_heat_release_j, rel=3e-4)
        assert m["wall_heat_loss"] == pytest.approx(total, rel=1e-3)
        assert m["ca50"] == pytest.approx(compute_cycle_metrics(cycle.case)["ca50"], abs=0.01)

    def test_methane(self) -> None:
        model = MODELS["hohenberg"]
        cycle = manufactured_cycle("ch4", GEOM, METHANE, lambda_air=1.2, rpm=1500.0,
                                   wall_heat_transfer=model, wall_temperature_k=T_WALL)
        m = compute_cycle_metrics(_without_loss_column(cycle.case, model, temperature=False))
        assert m["q_gross"] == pytest.approx(cycle.total_heat_release_j, rel=3e-4)

    def test_notes_name_the_correlation_and_its_calibration(self, lossy) -> None:
        model, cycle = lossy
        notes = " ".join(compute_cycle_metrics(_without_loss_column(cycle.case, model)).notes)
        assert model.model.capitalize() in notes and "multiplier 1.4" in notes and "450 K" in notes
        assert "taken as zero" not in notes

    def test_traced_loss_takes_precedence(self, lossy) -> None:
        _, cycle = lossy
        other = WallHeatTransfer(model="hohenberg", multiplier=5.0)
        traced, both = compute_cycle_metrics(cycle.case), compute_cycle_metrics(replace(cycle.case, wall_heat_transfer=other))
        assert both["q_gross"] == traced["q_gross"]
        assert any("trace" in n and "not used" in n for n in both.notes)

    def test_wall_temperature_is_required(self, lossy) -> None:
        model, cycle = lossy
        op = replace(cycle.case.operating_point, wall_temperature_k=None)
        with pytest.raises(ValueError, match="wall_temperature_k"):
            replace(cycle.case, operating_point=op, wall_heat_transfer=model)

    def test_heat_release_needs_a_temperature_for_a_loss_model(self) -> None:
        theta = np.arange(-60.0, 61.0)
        v = GEOM.evaluate(theta).volume_m3
        with pytest.raises(ValueError, match="temperature"):
            compute_heat_release(theta, 1e5 * np.ones_like(theta), v, gamma=1.35, dq_ht_j_per_deg=lambda t: 0.0 * t)


@pytest.mark.unit
def test_every_cycle_of_a_multi_cycle_trace_gets_its_loss(lossy) -> None:
    model, cycle = lossy
    trace = cycle.case.trace
    cycles = MultiCycleTrace(crank_angle_deg=trace.crank_angle_deg,
                             pressure_pa=np.vstack([trace.pressure_pa, trace.pressure_pa]))
    result = analyze_cycles(replace(cycle.case, wall_heat_transfer=model), cycles)
    np.testing.assert_allclose(result.values["q_gross"], cycle.total_heat_release_j, rtol=3e-4)
    text = result.to_markdown()
    assert model.model.capitalize() in text and "taken as zero" not in text


@pytest.mark.unit
class TestCaseFiles:
    def test_round_trip(self, lossy, tmp_path: Path) -> None:
        model, cycle = lossy
        if model.model == "woschni":
            model = replace(model, reference_angle_deg=-170.0)
        case = _without_loss_column(cycle.case, model)
        loaded = load_case(write_case_directory(case, tmp_path / "case")).case
        assert loaded.wall_heat_transfer == case.wall_heat_transfer
        assert loaded.operating_point.wall_temperature_k == T_WALL

    @pytest.mark.parametrize("table, message", [
        ('model = "woschni"', "motored_exponent"),
        ('model = "hohenberg"\nmultplier = 1.2', "multplier"),
        ("multiplier = 1.2", "model"),
        ('model = "hohenberg"\nmultiplier = "high"', "multiplier"),
    ])
    def test_invalid_tables(self, lossy, tmp_path: Path, table: str, message: str) -> None:
        path = write_case_directory(lossy[1].case, tmp_path / "case")
        path.write_text(path.read_text(encoding="utf-8") + f"\n[wall_heat_transfer]\n{table}\n", encoding="utf-8")
        with pytest.raises(CaseFileError, match=message):
            load_case(path)

    def test_report_names_the_correlation_as_uncalibrated(self, lossy, tmp_path: Path) -> None:
        model, cycle = lossy
        a = write_case_directory(cycle.case, tmp_path / "a")
        b = write_case_directory(replace(_without_loss_column(cycle.case, replace(model, multiplier=1.0)), name="model"),
                                 tmp_path / "b")
        report = write_comparison_report([a, b], tmp_path / "out", figure=False)
        hits = [w for w in report.warnings if w.startswith("model:")]
        assert len(hits) == 1 and "original constants" in hits[0]
