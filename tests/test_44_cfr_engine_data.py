"""Measured recordings of a CFR engine: pegging of a raw signal, peak position of motored cycles,
and an energy balance that does not close (issue #11).

The data are excerpts of an open data set (CC BY 4.0, see ``data/open_engines/README.md``).
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from combusta import (
    CycleTrace,
    MultiCycleTrace,
    SliderCrankGeometry,
    analyze_cycles,
    compute_cycle_metrics,
    load_case,
    peg_polytropic,
    verify_tdc_phasing,
    write_multicycle_report,
)
from combusta.compare import _expansion_to_compression_work
from combusta.exceptions import PhysicalBoundsError

DATA = Path(__file__).parent / "data" / "open_engines"
WINDOW = (-13.0, 90.0)
DOUBT = "does not close"


@pytest.fixture(scope="module")
def fired():
    return load_case(DATA / "cfr_fired")


@pytest.fixture(scope="module")
def motored() -> tuple[np.ndarray, np.ndarray]:
    table = pd.read_csv(DATA / "cfr_motored" / "peak.csv")
    return table.iloc[:, 0].to_numpy(), table.iloc[:, 1:].to_numpy().T * 1e3


@pytest.mark.strict_audit
class TestFiredCycles:
    """PRF 95, 600 rev/min: transducer signal without a reference, five single cycles."""

    def test_gross_imep_of_every_cycle(self, fired) -> None:
        published = pd.read_csv(DATA / "cfr_fired" / "published.csv")
        result = analyze_cycles(fired.case, fired.pegging.trace, combustion_window_deg=WINDOW)
        np.testing.assert_allclose(result.values["imep_gross"] / 1e3, published["imep_gross_kpa"], atol=0.1)

    def test_published_net_imep_has_an_end_error(self, fired) -> None:
        """The published pumping work contains -p V_c / 2 of the last sample, as if the volume fell to zero after it."""
        published = pd.read_csv(DATA / "cfr_fired" / "published.csv")
        trace, geometry = fired.pegging.trace, fired.case.geometry
        own = analyze_cycles(fired.case, trace, combustion_window_deg=WINDOW).values["imep_net"]
        end_error = trace.pressure_pa[:, -1] / (2.0 * (geometry.compression_ratio - 1.0))
        assert np.all(own / 1e3 - published["imep_net_kpa"] > 4.0)
        np.testing.assert_allclose((own - end_error) / 1e3, published["imep_net_kpa"], atol=0.2)

    def test_burning_cycles_keep_their_burn_angles(self, fired, tmp_path) -> None:
        """With the documented compression ratio, much of the released heat seems to vanish again."""
        result = analyze_cycles(fired.case, fired.pegging.trace, combustion_window_deg=WINDOW)
        assert np.all(np.isfinite(result.values["ca50"]))
        assert any(DOUBT in note and "compression ratio" in note for note in result.mean_cycle.notes)
        # Apparent uptake over release, in the 21 intervals of about 5 deg of the window.
        released = result.mean_cycle.heat_release
        theta, dq = released.crank_angle_deg, released.dq_gross_j_per_deg
        cumulative = np.concatenate([[0.0], np.cumsum((dq[1:] + dq[:-1]) / 2.0 * np.diff(theta))])
        parts = np.diff(np.interp(np.linspace(*WINDOW, 22), theta, cumulative))
        share = -100.0 * parts[parts < 0.0].sum() / parts[parts > 0.0].sum()
        note = next(n for n in result.mean_cycle.notes if DOUBT in n)
        assert int(note.split(" window is ")[1].split(" %")[0]) == pytest.approx(share, abs=1.0)
        report = write_multicycle_report(DATA / "cfr_fired", tmp_path, figure=False, combustion_window_deg=WINDOW)
        assert DOUBT in report.markdown

    def test_no_doubt_with_a_fitting_compression_ratio(self, fired) -> None:
        case = replace(fired.case, geometry=replace(fired.case.geometry, compression_ratio=8.4))
        metrics = compute_cycle_metrics(case, combustion_window_deg=WINDOW)
        assert np.isfinite(metrics.values["ca50"])
        assert not any(DOUBT in note for note in metrics.notes)


@pytest.mark.strict_audit
class TestMotoredCycles:
    """Motored at 586 rev/min; the ADC step of 0.32 kPa equals the pressure change 0.5 deg from the peak."""

    def test_peak_position_of_single_cycles(self, motored) -> None:
        theta, pressure = motored
        peak = [verify_tdc_phasing(theta, p, raise_on_error=False, tolerance_deg=5.0).theta_pmax_deg for p in pressure]
        assert np.std(peak, ddof=1) < 0.25
        mean = verify_tdc_phasing(theta, pressure.mean(axis=0), tolerance_deg=1.0)
        # All 200 cycles of the recording give 0.54 deg; the standard error of 20 cycles is 0.04 deg.
        assert mean.loss_angle_deg == pytest.approx(0.54, abs=0.12)
        assert np.mean(peak) == pytest.approx(mean.theta_pmax_deg, abs=0.02)

    def test_compression_exceeds_the_isentropic_limit(self) -> None:
        """Documented compression ratio 6.8: the peak lies above lossless compression from BDC."""
        table = pd.read_csv(DATA / "cfr_motored" / "mean.csv").to_numpy()
        reference = np.interp(-175.0, table[:, 0], table[:, 1])
        assert table[:, 1].max() > 1.1 * reference * 6.8**1.4

    def test_estimated_exponent_shows_the_wrong_compression_ratio(self) -> None:
        """With 6.8 the exponent is higher than that of lossless compression of air (1.4)."""
        table = pd.read_csv(DATA / "cfr_motored" / "mean.csv").to_numpy()
        trace = MultiCycleTrace(table[:, 0], np.stack([table[:, 1], table[:, 1]]) * 1e3)

        def exponent(ratio: float) -> float:
            geometry = SliderCrankGeometry(bore_m=0.08255, stroke_m=0.1143, conrod_m=0.254, compression_ratio=ratio)
            volume = geometry.evaluate(table[:, 0]).volume_m3
            result = peg_polytropic(trace, volume, window_deg=(-80.0, -20.0), polytropic_exponent=None)
            assert result.polytropic_exponents is not None
            return float(result.polytropic_exponents[0])

        assert exponent(6.8) > 1.42
        assert 1.2 < exponent(8.4) < 1.38


class TestDetection:
    """Combustion is recognized from the work, where the energy balance fails."""

    @staticmethod
    def _case(fired, pressure: np.ndarray, ratio: float = 6.8):
        geometry = replace(fired.case.geometry, compression_ratio=ratio)
        return replace(fired.case, geometry=geometry, trace=CycleTrace(fired.case.trace.crank_angle_deg, pressure))

    def test_motored_cycle_is_not_rescued(self, fired) -> None:
        """Expansion work equals compression work in a reversible motored cycle, whatever ratio the analysis assumes."""
        theta = fired.case.trace.crank_angle_deg
        for true in (6.0, 8.4, 12.0):
            volume = replace(fired.case.geometry, compression_ratio=true).evaluate(theta).volume_m3
            case = self._case(fired, 9e4 * (volume.max() / volume) ** 1.36)
            metrics = compute_cycle_metrics(case, combustion_window_deg=(-40.0, 40.0))
            assert metrics.burn is None, true
            assert any("No combustion" in note for note in metrics.notes)

    def test_limit_of_the_work_ratio(self) -> None:
        """Expansion pressure k times the compression pressure gives the ratio k."""
        theta = np.linspace(-150.0, 120.0, 541)
        geometry = SliderCrankGeometry(bore_m=0.08, stroke_m=0.09, conrod_m=0.15, compression_ratio=9.0)
        state = geometry.evaluate(theta)
        motored = 1e5 * (state.volume_m3.max() / state.volume_m3) ** 1.3
        for k in (0.8, 1.0, 1.7):
            pressure = np.where(theta > 0.0, k * motored, motored)
            assert _expansion_to_compression_work(theta, pressure, state.dv_dtheta_m3_per_deg) == pytest.approx(k, rel=1e-3)
        assert np.isnan(_expansion_to_compression_work(theta[theta > 5.0], motored[theta > 5.0], state.dv_dtheta_m3_per_deg[theta > 5.0]))


class TestPeakPosition:
    """Least-squares parabola against closed-form peaks."""

    @staticmethod
    def _pressure(theta: np.ndarray, shift: float, ratio: float = 16.0) -> np.ndarray:
        geometry = SliderCrankGeometry(bore_m=0.085, stroke_m=0.09, conrod_m=0.1575, compression_ratio=ratio)
        return 1e5 * (ratio * geometry.evaluate(np.array([0.0])).volume_m3[0] / geometry.evaluate(theta - shift).volume_m3)**1.35

    @pytest.mark.parametrize("step", [0.1, 0.5, 1.0])
    @pytest.mark.parametrize("shift", [-0.73, 0.0, 0.41])
    def test_smooth_trace(self, step: float, shift: float) -> None:
        theta = np.arange(-180.0, 180.0 + step / 2, step)
        result = verify_tdc_phasing(theta, self._pressure(theta, shift), tolerance_deg=2.0)
        assert result.theta_pmax_deg == pytest.approx(shift, abs=5e-3)

    def test_noise(self) -> None:
        theta = np.arange(-180.0, 180.05, 0.1)
        rng = np.random.default_rng(1)
        clean = self._pressure(theta, -0.6)
        found = [verify_tdc_phasing(theta, clean + rng.normal(0.0, 5e3, theta.size), tolerance_deg=3.0).theta_pmax_deg
                 for _ in range(50)]
        assert np.std(found) < 0.05
        assert np.mean(found) == pytest.approx(-0.6, abs=0.03)

    def test_peak_at_the_end_of_the_trace(self) -> None:
        theta = np.arange(-60.0, 0.05, 0.5)
        result = verify_tdc_phasing(theta, self._pressure(theta, 5.0), tolerance_deg=1.0)
        assert result.theta_pmax_deg == 0.0


def test_impossible_temperature_names_its_place(fired) -> None:
    """A motored cycle with blow-by, or a wrong mass, gives a temperature outside the gas properties."""
    theta = fired.case.trace.crank_angle_deg
    pressure = fired.case.trace.pressure_pa.copy()
    pressure[np.argmin(np.abs(theta - 120.0))] = 2.0e4
    case = replace(fired.case, trace=CycleTrace(theta, pressure))
    with pytest.raises(PhysicalBoundsError, match=r"at 120 deg.*trapped_mass_kg.*pegging"):
        compute_cycle_metrics(case, combustion_window_deg=WINDOW)
