"""Knock statistics of recorded cycles: acoustic modes, band, MAPO per cycle, and the share of knocking cycles (issue #83)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import jnp_zeros
from scipy.stats import binom

from combusta import (
    ACOUSTIC_MODES,
    METHANE,
    CycleTrace,
    EngineCase,
    MultiCycleTrace,
    SliderCrankGeometry,
    acoustic_mode_frequencies,
    analyze_knock,
    compute_knock_metrics,
    derive_knock_band,
    load_case,
    manufactured_cycle,
    write_multicycle_report,
)
from combusta.cli import main
from combusta.exceptions import PhysicalBoundsError

CFR = Path(__file__).parent / "data" / "open_engines" / "cfr_fired"
GEOM = SliderCrankGeometry(bore_m=0.086, stroke_m=0.086, conrod_m=0.145, compression_ratio=12.0)
RPM = 2000.0
BAND = (4.0e3, 20.0e3)


@pytest.fixture(scope="module")
def case() -> EngineCase:
    """Manufactured cycle without its temperature; 0.1 deg at 2000 rev/min are 120 kHz."""
    full = manufactured_cycle("base", GEOM, METHANE, lambda_air=1.0, rpm=RPM, resolution_deg=0.1).case
    assert full.trace.temperature_k is not None
    trace = CycleTrace(full.trace.crank_angle_deg, full.trace.pressure_pa)
    return replace(full, trace=trace, metadata={"peak temperature": repr(float(np.max(full.trace.temperature_k)))})


def ringing(theta: np.ndarray, frequency_hz: float, decay_s: float, start_deg: float = 10.0, rise_periods: float = 2.0) -> np.ndarray:
    """Decaying oscillation with a highest absolute value of 1 that sets in over ``rise_periods``."""
    t = (theta - start_deg) / (6.0 * RPM)
    rise = rise_periods / frequency_hz
    envelope = np.where(t < rise, np.sin(0.5 * np.pi * np.clip(t / rise, 0.0, 1.0)) ** 2 if rise_periods else t >= 0.0,
                        np.exp(-np.maximum(t - rise, 0.0) / decay_s))
    wave = envelope * np.sin(2.0 * np.pi * frequency_hz * t)
    return wave / np.max(np.abs(wave))


def recording(case: EngineCase, amplitudes_pa, frequency_hz: float = 8.0e3, decay_s: float = 1.0e-3, **kw) -> MultiCycleTrace:
    theta = case.trace.crank_angle_deg
    return MultiCycleTrace(theta, case.trace.pressure_pa + np.outer(amplitudes_pa, ringing(theta, frequency_hz, decay_s, **kw)))


@pytest.mark.strict_audit
class TestAcousticModes:
    def test_constants_are_the_lowest_zeros_of_the_bessel_derivatives(self) -> None:
        zeros = {(m, n + (m > 0) * -1 + (m == 0)): z for m in range(8) for n, z in enumerate(jnp_zeros(m, 4), start=m > 0)}
        zeros = {(m, n): z for (m, n), z in sorted(zeros.items(), key=lambda item: item[1])[:4]}
        assert list(ACOUSTIC_MODES) == list(zeros)
        np.testing.assert_allclose(list(ACOUSTIC_MODES.values()), list(zeros.values()), atol=6e-6)

    def test_frequency(self) -> None:
        modes = acoustic_mode_frequencies(0.1, 1000.0)
        assert modes[1, 0] == pytest.approx(1.84118 * 1000.0 / (np.pi * 0.1))
        for bore, sound in ((0.0, 1000.0), (0.1, -1.0), (np.nan, 1000.0)):
            with pytest.raises(PhysicalBoundsError):
                acoustic_mode_frequencies(bore, sound)

    def test_band_follows_bore_and_temperature(self, case) -> None:
        gas = case.operating_point.burned_mixture()
        reference = derive_knock_band(0.086, 2500.0, gas)
        larger = derive_knock_band(0.172, 2500.0, gas)
        assert (larger.low_hz, larger.high_hz) == pytest.approx((reference.low_hz / 2.0, reference.high_hz / 2.0))
        gamma = gas.gamma(np.array([2500.0, 1500.0]))
        colder = derive_knock_band(0.086, 1500.0, gas)
        assert colder.low_hz / reference.low_hz == pytest.approx(np.sqrt(gamma[1] * 1500.0 / (gamma[0] * 2500.0)))
        sound = np.sqrt(gamma[0] * gas.specific_gas_constant * 2500.0)
        assert reference.low_hz == pytest.approx(0.6 * 1.84118 * sound / (np.pi * 0.086))
        assert reference.high_hz == pytest.approx(1.05 * 4.20119 * sound / (np.pi * 0.086))

    def test_temperature_of_the_manufactured_cycle(self, case) -> None:
        """The peak temperature follows from pressure, volume, and mass with the burned gas."""
        result = analyze_knock(case, recording(case, [0.0, 0.0]), band_hz="auto")
        assert result.temperature_k == pytest.approx(float(case.metadata["peak temperature"]), rel=1e-3)
        gas = case.operating_point.burned_mixture()
        band = derive_knock_band(GEOM.bore_m, result.temperature_k, gas)
        assert (result.band.low_hz, result.band.high_hz) == (band.low_hz, band.high_hz)
        assert "bore of 86 mm" in result.band.origin


@pytest.mark.strict_audit
class TestMapo:
    @pytest.mark.parametrize("frequency", [6.0e3, 8.0e3, 12.0e3, 16.0e3])
    @pytest.mark.parametrize("decay", [0.5e-3, 1.0e-3, 2.0e-3])
    def test_known_amplitudes_per_cycle(self, case, frequency, decay) -> None:
        amplitude = np.array([0.5, 3.0, 0.8, 1.7, 10.0]) * 1e5
        found = analyze_knock(case, recording(case, amplitude, frequency, decay), band_hz=BAND).mapo_pa
        # The rise and the decay of the oscillation widen its spectrum beyond the band.
        np.testing.assert_allclose(found, amplitude, rtol=0.07)

    def test_negative_peaks_count(self, case) -> None:
        up, down = analyze_knock(case, recording(case, [1e5, -1e5]), band_hz=BAND).mapo_pa
        assert down == pytest.approx(up, rel=0.005)

    def test_ringing_intensity(self, case) -> None:
        trace = recording(case, [1e5, 3e5])
        result = analyze_knock(case, trace, band_hz=BAND)
        gas = case.operating_point.burned_mixture()
        gamma = gas.gamma(np.array([result.temperature_k]))[0]
        sound = np.sqrt(gamma * gas.specific_gas_constant * result.temperature_k)
        assert result.ringing_intensity_w_m2 is not None
        np.testing.assert_allclose(result.ringing_intensity_w_m2,
                                   result.mapo_pa**2 * sound / (2.0 * gamma * trace.pressure_pa.max(axis=1)), rtol=1e-12)

    def test_cycle_without_oscillation(self, case) -> None:
        """What the combustion itself leaves in the band is small."""
        assert np.all(analyze_knock(case, recording(case, [0.0, 0.0]), band_hz=BAND).mapo_pa < 500.0)

    def test_sudden_onset_reads_low(self, case) -> None:
        """An oscillation that starts within one sample loses a part of its first peak (documented in the theory)."""
        loss = [1.0 - analyze_knock(case, recording(case, [1e6, 1e6], 6.0e3, decay, rise_periods=0.0), band_hz=BAND).mapo_pa[0] / 1e6
                for decay in (0.5e-3, 2.0e-3)]
        assert 0.15 < loss[0] < 0.25 and 0.03 < loss[1] < 0.08

    def test_band_limits_halve_the_amplitude(self, case) -> None:
        theta = case.trace.crank_angle_deg
        # With the second phase, the six samples per period at 20 kHz miss the peaks by 30 deg.
        for limit, phase, expected in ((4e3, 0.0, 0.5), (20e3, 0.0, 0.5), (20e3, np.pi / 6.0, 0.5 * np.cos(np.pi / 6.0))):
            wave = 1e5 * np.cos(2.0 * np.pi * limit * theta / (6.0 * RPM) + phase)
            trace = MultiCycleTrace(theta, np.tile(case.trace.pressure_pa + wave, (2, 1)))
            found = analyze_knock(case, trace, band_hz=BAND, window_deg=(0.0, 90.0)).mapo_pa[0]
            assert found == pytest.approx(expected * 1e5, rel=0.01)

    def test_oscillation_outside_the_band_or_the_window(self, case) -> None:
        for frequency in (1.5e3, 45.0e3):
            assert np.all(analyze_knock(case, recording(case, [1e5, 1e5], frequency, 2e-3), band_hz=BAND).mapo_pa < 2e3)
        late = recording(case, [1e5, 1e5], start_deg=120.0)
        assert np.all(analyze_knock(case, late, band_hz=BAND).mapo_pa < 500.0)
        assert analyze_knock(case, late, band_hz=BAND, window_deg=(100.0, 170.0)).mapo_pa[0] == pytest.approx(1e5, rel=0.05)

    def test_pressure_level_does_not_matter(self, case) -> None:
        trace = recording(case, [1e5, 2e5])
        shifted = trace.with_offsets([3e4, -2e4])
        np.testing.assert_allclose(analyze_knock(case, shifted, band_hz=BAND).mapo_pa,
                                   analyze_knock(case, trace, band_hz=BAND).mapo_pa, rtol=1e-6)

    def test_same_as_the_function_for_one_cycle(self, case) -> None:
        trace = recording(case, [1e5, 2e5])
        result = analyze_knock(case, trace, band_hz=BAND, window_deg=(-180.0, 180.0))
        temperature = np.full(trace.crank_angle_deg.size, result.temperature_k)
        for i in range(2):
            one = compute_knock_metrics(trace.crank_angle_deg, trace.pressure_pa[i], temperature, RPM, band_hz=BAND,
                                        mixture=case.operating_point.burned_mixture())
            assert result.mapo_pa[i] == pytest.approx(one.mapo_pa, rel=1e-12)
            assert result.ringing_intensity_w_m2 is not None
            assert result.ringing_intensity_w_m2[i] == pytest.approx(one.ringing_intensity_w_m2, rel=1e-12)


@pytest.mark.unit
class TestNoSilentChange:
    def test_band_above_half_the_sampling_frequency(self, case) -> None:
        coarse = replace(case, operating_point=replace(case.operating_point, rpm=500.0))  # 30 kHz
        with pytest.raises(ValueError, match="no frequencies above 15 kHz"):
            analyze_knock(coarse, recording(case, [0.0, 0.0]), band_hz=BAND)
        with pytest.raises(ValueError, match="no frequencies above 15 kHz"):
            analyze_knock(coarse, recording(case, [0.0, 0.0]), band_hz="auto")
        result = analyze_knock(coarse, recording(case, [0.0, 0.0]), band_hz=(4e3, 14e3))
        assert result.sampling_hz == pytest.approx(30.0e3)
        assert any("above half the sampling frequency: (3,0)" in n for n in result.notes)

    @pytest.mark.parametrize("band", [(5e3, 5e3), (6e3, 5e3), (0.0, 5e3), (4e3, np.inf), (np.nan, 5e3)])
    def test_impossible_band(self, case, band) -> None:
        with pytest.raises(ValueError, match="0 < low < high"):
            analyze_knock(case, recording(case, [0.0, 0.0]), band_hz=band)

    def test_uneven_grid(self, case) -> None:
        trace = recording(case, [0.0, 0.0])
        theta = trace.crank_angle_deg
        rounded = MultiCycleTrace(np.round(theta + 1.0 / 30.0, 3), trace.pressure_pa)
        assert analyze_knock(case, rounded, band_hz=BAND).sampling_hz == pytest.approx(120.0e3, rel=1e-5)
        with pytest.raises(ValueError, match="uneven"):
            analyze_knock(case, MultiCycleTrace(theta + 0.03 * np.sin(theta), trace.pressure_pa), band_hz=BAND)

    def test_gas_properties_are_needed_for_a_derived_band_only(self, case) -> None:
        trace = recording(case, [1e5, 1e5])
        for missing in ({"lambda_air": None}, {"trapped_mass_kg": None}):
            unknown = replace(case, operating_point=replace(case.operating_point, **missing))
            with pytest.raises(ValueError, match="needs lambda_air and trapped_mass_kg"):
                analyze_knock(unknown, trace, band_hz="auto")
            result = analyze_knock(unknown, trace, band_hz=BAND)
            assert result.mapo_pa[0] == analyze_knock(case, trace, band_hz=BAND).mapo_pa[0]
            assert result.ringing_intensity_w_m2 is None and not result.mode_frequencies_hz
            assert any("was not compared" in n for n in result.notes)
            assert "Ringing" not in result.to_markdown()

    def test_notes(self, case) -> None:
        trace = recording(case, [1e5, 1e5])
        narrow = analyze_knock(case, trace, band_hz=(8e3, 13e3)).notes
        assert any(n.startswith("Expected acoustic modes outside the band: (1,0)") and "(3,0)" in n and "(2,0)" not in n for n in narrow)
        assert not any("outside" in n or "averaged" in n for n in analyze_knock(case, trace, band_hz=BAND).notes)
        slow = replace(case, operating_point=replace(case.operating_point, rpm=1000.0))
        for one, noted in ((case, False), (slow, True)):  # 17 and 8.5 samples per period
            assert any("samples per period" in n for n in analyze_knock(one, trace, band_hz=(4e3, 20e3)).notes) == noted
        cfd = analyze_knock(replace(case, source="cfd"), trace, band_hz=BAND)
        assert any("spatially averaged CFD" in n for n in cfd.notes)

    def test_invalid_settings(self, case) -> None:
        trace = recording(case, [1e5, 1e5])
        for threshold in (0.0, -1.0, np.nan):
            with pytest.raises(PhysicalBoundsError):
                analyze_knock(case, trace, band_hz=BAND, threshold_pa=threshold)
        with pytest.raises(ValueError, match="fewer than 5 samples"):
            analyze_knock(case, trace, band_hz=BAND, window_deg=(200.0, 210.0))
        with pytest.raises(ValueError, match="give threshold_pa"):
            _ = analyze_knock(case, trace, band_hz=BAND).share


@pytest.mark.strict_audit
class TestStatistics:
    def test_percentiles_and_share(self, case) -> None:
        amplitude = np.random.default_rng(3).permutation(np.linspace(0.1e5, 4.0e5, 60))
        result = analyze_knock(case, recording(case, amplitude), band_hz=BAND, threshold_pa=2.5e5)
        gain = result.mapo_pa[np.argmax(amplitude)] / 4.0e5
        assert result.percentile(50.0) == pytest.approx(gain * np.median(amplitude), rel=0.01)
        assert result.percentile(90.0) == pytest.approx(gain * np.percentile(amplitude, 90.0), rel=0.01)
        assert np.isnan(result.percentile(95.0))  # three cycles beyond it
        above = np.flatnonzero(result.mapo_pa > 2.5e5)
        assert abs(above.size - np.count_nonzero(gain * amplitude > 2.5e5)) <= 1
        assert result.knocking_cycles == tuple(above) and result.share == above.size / 60
        assert f"in {above.size} of 60 cycles" in result.to_markdown()

    def test_percentile_needs_five_cycles_above_it(self, case) -> None:
        result = analyze_knock(case, recording(case, [1e5, 2e5]), band_hz=BAND)
        for n, q in ((100, 95.0), (50, 90.0), (500, 99.0)):
            assert np.isfinite(replace(result, mapo_pa=np.linspace(1.0, 2.0, n)).percentile(q))
            assert np.isnan(replace(result, mapo_pa=np.linspace(1.0, 2.0, n - 1)).percentile(q))

    def test_interval_of_the_share(self, case) -> None:
        """Clopper & Pearson: at each limit, the observed count or a more extreme one has a probability of 2.5 %."""
        amplitude = np.where(np.arange(40) < 3, 3e5, 0.0)
        result = analyze_knock(case, recording(case, amplitude), band_hz=BAND, threshold_pa=1e5)
        low, high = result.share_interval
        assert result.knocking_cycles == (0, 1, 2)
        assert binom.sf(2, 40, low) == pytest.approx(0.025) and binom.cdf(3, 40, high) == pytest.approx(0.025)
        none = replace(result, threshold_pa=1e9).share_interval
        assert none == pytest.approx((0.0, 1.0 - 0.025 ** (1.0 / 40.0)))
        every = replace(result, threshold_pa=1e-9).share_interval
        assert every == pytest.approx((0.025 ** (1.0 / 40.0), 1.0))

    def test_change_of_the_knock_level_is_reported(self, case) -> None:
        amplitude = np.where(np.arange(80) < 40, 1e5, 2e5) * (1.0 + 0.1 * np.random.default_rng(1).standard_normal(80))
        notes = analyze_knock(case, recording(case, amplitude), band_hz=BAND).notes
        assert any("not stationary" in n and "MAPO (+" in n and "bar from cycle 40 on" in n for n in notes)


@pytest.mark.strict_audit
class TestMeasuredCycles:
    """Five cycles of a CFR engine with PRF 95, stored in steps of 0.2 deg (18 kHz)."""

    def test_knocking_cycles(self) -> None:
        loaded = load_case(CFR)
        assert loaded.pegging is not None
        trace = loaded.pegging.trace
        result = analyze_knock(loaded.case, trace, band_hz=(4e3, 8.9e3), threshold_pa=0.4e5, window_deg=(-13.0, 90.0))
        before = analyze_knock(loaded.case, trace, band_hz=(4e3, 8.9e3), window_deg=(-140.0, -20.0))
        assert result.share == 1.0 and np.all((result.mapo_pa > 0.4e5) & (result.mapo_pa < 2.0e5))
        assert np.all(before.mapo_pa < 0.05e5)
        assert np.isnan(result.percentile(90.0))
        assert any("(2,0)" in n and "wrong frequency" in n for n in result.notes)

    def test_derived_band_needs_the_full_sampling_rate(self) -> None:
        loaded = load_case(CFR)
        assert loaded.pegging is not None
        with pytest.raises(ValueError, match="holds no frequencies above 9.0"):
            analyze_knock(loaded.case, loaded.pegging.trace, band_hz="auto")


@pytest.mark.unit
class TestReport:
    def test_report_and_table(self, tmp_path) -> None:
        plain = write_multicycle_report(CFR, tmp_path / "plain", figure=False)
        assert plain.knock is None and "nock" not in plain.markdown
        assert "mapo_pa" not in pd.read_csv(plain.cycles_path)
        report = write_multicycle_report(CFR, tmp_path / "knock", figure=False, knock_band_hz=(4e3, 8e3),
                                         knock_threshold_pa=1e5, combustion_window_deg=(-13.0, 90.0))
        assert report.knock is not None and report.knock.window_deg == (-13.0, 90.0)
        for text in ("## Knock", "Band 4 to 8 kHz (given by the user)", "MAPO is above 1 bar in", "`knock_threshold_pa` = `100000.0`"):
            assert text in report.markdown
        assert any(w.startswith("Knock: Expected acoustic modes above") for w in report.warnings)
        table = pd.read_csv(report.cycles_path)
        np.testing.assert_allclose(table["mapo_pa"], report.knock.mapo_pa)
        assert report.knock.ringing_intensity_w_m2 is not None
        np.testing.assert_allclose(table["ringing_intensity_w_m2"], report.knock.ringing_intensity_w_m2)
        with pytest.raises(ValueError, match="needs a knock band"):
            write_multicycle_report(CFR, tmp_path, figure=False, knock_threshold_pa=1e5)

    def test_command_line(self, tmp_path, capsys) -> None:
        common = ["multicycle", str(CFR), "--no-figure", "--out", str(tmp_path)]
        assert main([*common, "--knock-band", "4000", "8000", "--knock-threshold", "100000"]) == 0
        assert "MAPO is above 1 bar" in capsys.readouterr().out
        assert main([*common, "--knock-band-auto"]) != 0
        assert "no frequencies above" in capsys.readouterr().err
