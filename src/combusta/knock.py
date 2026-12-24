r"""Knock statistics of recorded cycles: MAPO, its percentiles, and the share of knocking cycles.

**Resonance frequencies.** Knock excites acoustic modes of the combustion chamber. For a flat
cylindrical chamber (Draper, 1935) the mode with $m$ nodal diameters and $n$ nodal circles has the
frequency

$$f_{m,n} = \frac{\alpha_{m,n}\, c}{\pi B}, \qquad c = \sqrt{\gamma R T},$$

with the bore $B$ and the speed of sound $c$; $\alpha_{m,n}$ are the zeros of $J'_m$, the derivative
of the Bessel function (:data:`ACOUSTIC_MODES`). Modes along the cylinder axis are left out. $c$ is
taken with the burned gas of the case at the highest mean gas temperature of the mean cycle.

**MAPO.** The maximum amplitude of the pressure oscillation of a cycle is the largest absolute value
of the band-pass filtered pressure (Bares et al., 2018, Eq. 2), here within a crank-angle window. The filter
is the zero-phase Butterworth filter of :func:`combusta.thermo.heat_release.knock_oscillation`; at the
limits of the band it halves the amplitude. The largest value is that of a sample; with $s$ samples per period
it can lie up to the fraction $1 - \cos(\pi / s)$ below the peak. MAPO depends on the band, the window, the sampling,
and the transducer and its position, so values obtained with different settings cannot be compared.

**Band.** Either both limits are given, or :func:`derive_knock_band` places them around the
four lowest modes. If the sampling does not resolve the band, the analysis stops: neither the band nor
the method is changed.

**Threshold.** The share of knocking cycles is the share with a MAPO above a threshold. Thresholds in
the literature differ with the engine and the transducer (Bares et al. use 0.4 bar), so there is no default. The interval
of the share is that of Clopper and Pearson (1934) for independent cycles.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import math
from typing import Final, Literal, TypeAlias

import numpy as np
from numpy.typing import NDArray

from combusta.case import EngineCase
from combusta.compare import MetricSpec, _mixtures
from combusta.exceptions import PhysicalBoundsError
from combusta.multicycle import CycleStatistics, MultiCycleTrace, cycle_statistics, sequence_notes
from combusta.thermo.heat_release import knock_oscillation, ringing_intensity, sampling_frequency
from combusta.thermo.nasa_polynomials import NASAGasMixture

FloatArray: TypeAlias = NDArray[np.float64]

ACOUSTIC_MODES: Final[Mapping[tuple[int, int], float]] = {
    (1, 0): 1.84118, (2, 0): 3.05424, (0, 1): 3.83171, (3, 0): 4.20119,
}
r"""The four lowest transverse modes $(m, n)$ of a cylinder and their $\alpha_{m,n}$, in ascending order."""
BAND_MARGINS: Final[tuple[float, float]] = (0.6, 1.05)
"""Limits of a derived band relative to the lowest and the highest mode (heuristic of Combusta).

The frequencies are expected at the highest mean gas temperature. The gas cools while it oscillates, which lowers them, so
the lower margin is wide: a first mode 14 % below its expected frequency still passes with 97 % of its amplitude.
Only a burned gas hotter than the mean raises the frequencies, so the upper margin is narrow. The peaks in the spectrum
of a CFR engine lie 14 to 21 % below the expected frequencies (docs/validation.md); the margins were chosen with
these data in view."""
KNOCK_PERCENTILES: Final[tuple[float, ...]] = (50.0, 90.0, 95.0, 99.0)
"""Percentiles of MAPO in reports."""
MIN_CYCLES_BEYOND: Final[int] = 5
"""Cycles that must lie above a percentile for a report to state it (heuristic): 100 cycles for the 95th."""
MAX_SAMPLING_LOSS: Final[float] = 0.05
"""Largest part of the amplitude of the first mode that may lie between two samples without a note (heuristic)."""
SHARE_CONFIDENCE: Final[float] = 0.95
"""Confidence level of :attr:`KnockStatistics.share_interval`."""
_MAPO_SPEC: Final[MetricSpec] = MetricSpec("MAPO", "bar", 1.0e-5)


@dataclass(frozen=True, slots=True)
class KnockBand:
    """Limits of the band-pass filter [Hz] and where they come from."""

    low_hz: float
    high_hz: float
    origin: str = "given by the user"


def acoustic_mode_frequencies(bore_m: float, speed_of_sound_m_s: float) -> dict[tuple[int, int], float]:
    """Frequencies [Hz] of :data:`ACOUSTIC_MODES` in a flat cylinder of diameter ``bore_m`` [m] (module docstring)."""
    if not (math.isfinite(bore_m) and bore_m > 0.0 and math.isfinite(speed_of_sound_m_s) and speed_of_sound_m_s > 0.0):
        raise PhysicalBoundsError("bore_m and speed_of_sound_m_s must be finite and > 0.")
    return {mode: alpha * speed_of_sound_m_s / (math.pi * bore_m) for mode, alpha in ACOUSTIC_MODES.items()}


def speed_of_sound(mixture: NASAGasMixture, temperature_k: float) -> float:
    r"""$\sqrt{\gamma R T}$ [m/s] of an ideal gas mixture at a temperature [K]."""
    if not (math.isfinite(temperature_k) and temperature_k > 0.0):
        raise PhysicalBoundsError("temperature_k must be finite and > 0.")
    gamma = float(mixture.gamma(np.array([temperature_k], dtype=np.float64))[0])
    return math.sqrt(gamma * mixture.specific_gas_constant * temperature_k)


def derive_knock_band(bore_m: float, temperature_k: float, mixture: NASAGasMixture) -> KnockBand:
    """Band around the four lowest acoustic modes, with the margins :data:`BAND_MARGINS`.

    Parameters
    ----------
    bore_m : float
        Cylinder bore [m].
    temperature_k : float
        Gas temperature [K] at the time of knock, for example the highest mean gas temperature.
    mixture : NASAGasMixture
        Burned gas.
    """
    modes = tuple(acoustic_mode_frequencies(bore_m, speed_of_sound(mixture, temperature_k)).values())
    return KnockBand(BAND_MARGINS[0] * modes[0], BAND_MARGINS[1] * modes[-1],
                     f"derived from the bore of {bore_m * 1e3:.4g} mm and burned gas at {temperature_k:.0f} K")


@dataclass(frozen=True, slots=True)
class KnockStatistics:
    """MAPO of every cycle and its statistics (:func:`analyze_knock`).

    Attributes
    ----------
    cycle_numbers : tuple[int, ...]
        Cycle labels.
    mapo_pa : NDArray[np.float64]
        Maximum amplitude of the pressure oscillation of every cycle [Pa].
    statistics : CycleStatistics
        Mean, scatter, uncertainty of the mean, and trend of ``mapo_pa``.
    band : KnockBand
        Limits of the band-pass filter and their origin.
    window_deg : tuple[float, float]
        Crank-angle window [deg ATDC].
    sampling_hz : float
        Sampling frequency of the recording [Hz].
    temperature_k, speed_of_sound_m_s : float
        Highest mean gas temperature of the mean cycle and the speed of sound of the burned gas at it;
        ``nan`` if the case does not state what they need.
    mode_frequencies_hz : Mapping[tuple[int, int], float]
        Expected frequencies of :data:`ACOUSTIC_MODES`; empty without a speed of sound.
    ringing_intensity_w_m2 : NDArray[np.float64] | None
        Eng's (2002) ringing intensity of every cycle with this gas, ``None`` without a speed of sound.
    threshold_pa : float | None
        MAPO above which a cycle counts as knocking.
    notes : tuple[str, ...]
        What limits the result.
    """

    cycle_numbers: tuple[int, ...]
    mapo_pa: FloatArray
    statistics: CycleStatistics
    band: KnockBand
    window_deg: tuple[float, float]
    sampling_hz: float
    temperature_k: float
    speed_of_sound_m_s: float
    mode_frequencies_hz: Mapping[tuple[int, int], float] = field(default_factory=dict)
    ringing_intensity_w_m2: FloatArray | None = None
    threshold_pa: float | None = None
    notes: tuple[str, ...] = ()

    def percentile(self, q: float) -> float:
        """Percentile ``q`` of MAPO [Pa]; ``nan`` if fewer than :data:`MIN_CYCLES_BEYOND` cycles lie above it."""
        beyond = self.mapo_pa.size * (1.0 - q / 100.0)
        # The median needs no tail.
        return float(np.percentile(self.mapo_pa, q)) if q <= 50.0 or beyond >= MIN_CYCLES_BEYOND - 1e-9 else math.nan

    @property
    def knocking_cycles(self) -> tuple[int, ...]:
        """Numbers of the cycles above the threshold (requires a threshold)."""
        return tuple(n for n, above in zip(self.cycle_numbers, self.mapo_pa > self._threshold()) if above)

    @property
    def share(self) -> float:
        """Share of cycles above the threshold (requires a threshold)."""
        return float(np.mean(self.mapo_pa > self._threshold()))

    @property
    def share_interval(self) -> tuple[float, float]:
        """Clopper-Pearson interval of :attr:`share` at the level :data:`SHARE_CONFIDENCE`, for independent cycles."""
        from scipy.stats import beta

        k, n, tail = len(self.knocking_cycles), self.mapo_pa.size, (1.0 - SHARE_CONFIDENCE) / 2.0
        return (0.0 if k == 0 else float(beta.ppf(tail, k, n - k + 1)),
                1.0 if k == n else float(beta.ppf(1.0 - tail, k + 1, n - k)))

    def _threshold(self) -> float:
        if self.threshold_pa is None:
            raise ValueError("No share of knocking cycles: give threshold_pa.")
        return self.threshold_pa

    def to_markdown(self, *, digits: int = 4) -> str:
        """Settings, percentiles, and share of knocking cycles."""
        def num(value: float, scale: float = 1.0e-5) -> str:
            return "–" if not math.isfinite(value) else f"{value * scale:.{digits}g}"

        ri = self.ringing_intensity_w_m2
        rows = [["MAPO [bar]", *(num(self.percentile(q)) for q in KNOCK_PERCENTILES), num(self.statistics.maximum),
                 num(self.statistics.mean), num(self.statistics.u_mean)]]
        if ri is not None:
            ringing = cycle_statistics("ringing_intensity", ri)
            rows.append(["Ringing intensity [MW/m²]",
                         *(num(float(np.percentile(ri, q)) if math.isfinite(self.percentile(q)) else math.nan, 1e-6)
                           for q in KNOCK_PERCENTILES), *(num(v, 1e-6) for v in (ringing.maximum, ringing.mean, ringing.u_mean))])
        head = ["Quantity", *(f"P{q:g}" for q in KNOCK_PERCENTILES), "Maximum", "Mean", "u(mean)"]
        lines = [f"Band {self.band.low_hz * 1e-3:.4g} to {self.band.high_hz * 1e-3:.4g} kHz ({self.band.origin}), window "
                 f"{self.window_deg[0]:g} to {self.window_deg[1]:g} deg ATDC, sampling frequency "
                 f"{self.sampling_hz * 1e-3:.4g} kHz.", ""]
        if self.mode_frequencies_hz:
            modes = ", ".join(f"({m},{n}) {f * 1e-3:.3g} kHz" for (m, n), f in self.mode_frequencies_hz.items())
            lines += [f"Expected acoustic modes at {self.temperature_k:.0f} K (speed of sound "
                      f"{self.speed_of_sound_m_s:.0f} m/s): {modes}.", ""]
        lines += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head),
                  *("| " + " | ".join(row) + " |" for row in rows), "",
                  f"A percentile is given if at least {MIN_CYCLES_BEYOND} cycles lie above it. MAPO depends on the band, the "
                  "window, the sampling, and the transducer and its position; compare only values obtained with the same ones."]
        if self.threshold_pa is None:
            lines += ["", "No share of knocking cycles: no threshold was given."]
        else:
            low, high = self.share_interval
            lines += ["", f"MAPO is above {num(self.threshold_pa)} bar in {len(self.knocking_cycles)} of {self.mapo_pa.size} "
                      f"cycles: {self.share * 100:.3g} % ({SHARE_CONFIDENCE * 100:g} % interval for independent cycles "
                      f"{low * 100:.3g} to {high * 100:.3g} %)."]
        return "\n".join(lines)


def _peak_temperature(case: EngineCase, trace: MultiCycleTrace, window: NDArray[np.bool_]) -> float:
    """Highest mean gas temperature [K] of the mean cycle in the window, ``nan`` if the case lacks its inputs."""
    template, theta = case.trace, trace.crank_angle_deg
    same_grid = np.array_equal(template.crank_angle_deg, theta)
    if same_grid and template.temperature_k is not None:
        return float(np.max(template.temperature_k[window]))
    burned, mass = _mixtures(case)[1], case.operating_point.trapped_mass_kg
    if burned is None or mass is None:
        return math.nan
    volume = (template.volume_m3 if same_grid and template.volume_m3 is not None
              else case.geometry.evaluate(theta).volume_m3)
    return float(np.max((trace.mean_pressure() * volume)[window])) / (mass * burned.specific_gas_constant)


def analyze_knock(
    case: EngineCase,
    trace: MultiCycleTrace,
    *,
    band_hz: tuple[float, float] | Literal["auto"],
    threshold_pa: float | None = None,
    window_deg: tuple[float, float] = (-40.0, 90.0),
) -> KnockStatistics:
    """MAPO of every cycle of ``trace``, with bore, speed, and burned gas of ``case`` (module docstring).

    Parameters
    ----------
    case : EngineCase
        Engine and operating point of the recording.
    trace : MultiCycleTrace
        Pegged cycles on an even crank-angle grid. The pressure must be local (a transducer or a CFD monitor
        point) and not smoothed. The level does not matter for MAPO.
    band_hz : tuple[float, float] | "auto"
        Limits of the band [Hz], or ``"auto"`` for :func:`derive_knock_band`. ``"auto"`` needs ``lambda_air`` and
        ``trapped_mass_kg`` or a traced temperature.
    threshold_pa : float | None
        MAPO [Pa] above which a cycle counts as knocking; without it no share is given.
    window_deg : tuple[float, float], default=(-40, 90)
        Crank angles [deg ATDC] in which the oscillation is evaluated. It keeps the noise of closing valves out.

    Raises
    ------
    ValueError
        Band that the sampling does not resolve, uneven crank-angle grid, or missing inputs of ``"auto"``.
    """
    if threshold_pa is not None and not (math.isfinite(threshold_pa) and threshold_pa > 0.0):
        raise PhysicalBoundsError("threshold_pa must be finite and > 0.")
    theta = trace.crank_angle_deg
    window = (theta >= window_deg[0]) & (theta <= window_deg[1])
    if int(np.count_nonzero(window)) < 5:
        raise ValueError(f"The window [{window_deg[0]:g}, {window_deg[1]:g}] deg contains fewer than 5 samples.")
    sampling = sampling_frequency(theta, case.operating_point.rpm)

    burned, temperature = _mixtures(case)[1], _peak_temperature(case, trace, window)
    known = burned is not None and math.isfinite(temperature)
    sound = speed_of_sound(burned, temperature) if burned is not None and known else math.nan
    modes = acoustic_mode_frequencies(case.geometry.bore_m, sound) if known else {}
    if band_hz != "auto":
        band = KnockBand(float(band_hz[0]), float(band_hz[1]))
    elif burned is not None and known:
        band = derive_knock_band(case.geometry.bore_m, temperature, burned)
    else:
        raise ValueError("A knock band from the bore and the gas temperature needs lambda_air and trapped_mass_kg "
                         "(or a traced temperature); otherwise give both limits.")

    mapo = np.array([np.max(np.abs(knock_oscillation(row, sampling, (band.low_hz, band.high_hz))[window]))
                     for row in trace.pressure_pa])
    ringing = None
    if burned is not None and known:
        gamma = float(burned.gamma(np.array([temperature]))[0])
        ringing = ringing_intensity(mapo, np.max(trace.pressure_pa[:, window], axis=1), gamma, sound)

    def named(selected: list[tuple[int, int]]) -> str:
        return ", ".join(f"({m},{n}) at {modes[m, n] * 1e-3:.3g} kHz" for m, n in selected)

    notes = []
    if case.source == "cfd":
        notes.append("MAPO needs the pressure at one point of the wall. A spatially averaged CFD cylinder pressure does not "
                     "contain the acoustic modes, and its MAPO has no meaning.")
    if not known:
        notes.append("The band was not compared with the acoustic modes, and no ringing intensity is given: this needs "
                     "lambda_air and trapped_mass_kg (or a traced temperature).")
    outside = [k for k, f in modes.items() if f < 0.5 * sampling and not band.low_hz <= f <= band.high_hz]
    if outside:
        notes.append(f"Expected acoustic modes outside the band: {named(outside)}. MAPO does not contain them.")
    folded = [k for k, f in modes.items() if f >= 0.5 * sampling]
    if folded:
        notes.append(f"Expected acoustic modes above half the sampling frequency: {named(folded)}. MAPO does not contain them, or, "
                     "if the signal was not low-pass filtered before sampling, contains them at a wrong frequency.")
    # Two samples can lie half a step before and after a peak.
    loss = 1.0 - math.cos(math.pi * min(modes[1, 0] / sampling, 0.5)) if known else 0.0
    if MAX_SAMPLING_LOSS < loss < 1.0:
        notes.append(f"The recording holds {sampling / modes[1, 0]:.1f} samples per period of the first mode. The highest sample can lie "
                     f"up to {loss * 100:.0f} % below the peak, so MAPO is too low and not comparable with a finer recording.")
    statistics = cycle_statistics("mapo", mapo)
    notes += sequence_notes({"mapo": statistics}, trace.cycle_numbers, specs={"mapo": _MAPO_SPEC})
    return KnockStatistics(
        cycle_numbers=trace.cycle_numbers, mapo_pa=mapo, statistics=statistics, band=band,
        window_deg=(float(window_deg[0]), float(window_deg[1])), sampling_hz=sampling, temperature_k=temperature,
        speed_of_sound_m_s=sound, mode_frequencies_hz=modes, ringing_intensity_w_m2=ringing,
        threshold_pa=threshold_pa, notes=tuple(notes))
