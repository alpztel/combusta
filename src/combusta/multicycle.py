r"""Multi-cycle analysis: pressure pegging, cycle statistics, and misfire classification.

Test-bench data contain many consecutive cycles. :class:`MultiCycleTrace` holds them on
one crank-angle grid; :func:`analyze_cycles` evaluates every cycle with
:func:`combusta.compare.compute_cycle_metrics` and summarizes each metric.

**Pegging.** A piezoelectric transducer measures pressure changes; the absolute level
of every cycle must be set ("pegging"). Randolph (1990) reviews nine procedures and
compares four of them; all methods here add a constant offset $\Delta p_i$ to cycle $i$
and are applied to every cycle, as Randolph recommends.

* :func:`peg_to_reference_pressure` (Randolph's Procedure 1): the cylinder pressure at
  inlet bottom dead centre is set to the intake manifold absolute pressure. Randolph
  averaged the samples at IBDC and 1 deg either side (``window_deg=1``). It performed best
  on his engine, but is limited to untuned intake systems or low speeds.
* :func:`peg_to_mean_pressure` (Procedure 2): the mean cylinder pressure over a window,
  such as the exhaust stroke, is set to a reference pressure, such as the exhaust
  back-pressure (Randolph averaged from 40 deg after BDC to 40 deg before TDC).
* :func:`peg_polytropic` (Procedures 3 and 4): over a compression window between inlet
  valve closing and the start of combustion, the pegged pressure follows a polytropic
  process, $(p_j + \Delta p)\,V_j^{\,n} = C$. The measured pressure is then linear in
  $V^{-n}$,

  $$p_j = -\Delta p + C\,V_j^{-n},$$

  and $\Delta p$ and $C$ follow from linear least squares on the pressure residuals
  (da Silva et al., 2019, Eq. 5; Zhang & Shen, 2017, Eq. 4). With two samples this is the
  two-point relation $\Delta p = (p_2 V_2^{\,n} - p_1 V_1^{\,n}) / (V_1^{\,n} - V_2^{\,n})$.
  Residuals in pressure match additive measurement noise; a fit of $p V^n$ against
  $V^n$ would weight the noise by $V^n$. With a fixed exponent the result is only as good
  as the exponent: Randolph gives 1.25-1.35 as the usual range (1.32 for
  homogeneous-charge and 1.27 for diesel engines after Hohenberg and Killmann), and
  da Silva et al. found 1.31-1.33 on a diesel engine. Combusta provides no default.
  Without an exponent, $n$ is estimated per cycle together with the offset by nonlinear
  least squares (Zhang & Shen, 2017, Eq. 12). Randolph found the variable exponent
  "considerably worse" and da Silva et al. report its noise sensitivity; the estimated
  exponents are returned so that they can be checked.

Randolph (1990) concludes that the pegging procedure has only a secondary influence on
cyclic variability compared with thermal shock of the transducer. The simultaneous
determination of TDC offset and pressure offset from heat-release integrals
(Žvar Baškovič et al., 2017) needs a heat-transfer model and is not implemented.

**Cycle statistics.** For each metric with $N$ finite cycle values $x_i$:
mean $\bar x$, sample standard deviation $s$ (divisor $N - 1$), coefficient of
variation $\mathrm{COV} = s / \bar x$, lowest normalized value $\mathrm{LNV} =
\min_i x_i / \bar x$, the 5th, 50th, and 95th percentiles, and the Type A standard
uncertainty of the mean $s / \sqrt N$ (JCGM 100:2008, Sec. 4.2). The Type A value
assumes independent cycles. Consecutive cycles can be correlated, for example through
residual gas, so the lag-1 autocorrelation
$r_1 = \sum_i (x_i - \bar x)(x_{i+1} - \bar x) / \sum_i (x_i - \bar x)^2$ is reported
as a check; a clearly positive $r_1$ means $s / \sqrt N$ underestimates the uncertainty.
:meth:`CycleStatistics.standard_uncertainty` combines the Type A value with a Type B
part, such as the pressure-measurement uncertainty of
:func:`combusta.measurement.pressure_measurement_uncertainty`, to give $u_D$ for a
validation.

How many cycles are enough depends on the engine and the metric: da Silva et al. (2019)
needed 250-700 cycles for the COV of IMEP of a diesel engine, taking it as stable once it
stayed within 3 % of its value for all 1000 cycles. :func:`cov_convergence` applies that
criterion to the recorded cycles; it shows whether the record is long enough relative
to itself, not whether it is long enough in absolute terms.

The metrics of the ensemble-averaged pressure trace (``mean_cycle``) are reported as
well. They differ from the means of the cycle metrics for nonlinear metrics (peak
pressure, burn angles), and are not a substitute for them.

**Misfire and partial burn.** A cycle is classified by its gross heat release relative
to the median of all cycles: misfire below ``misfire_fraction``, partial burn below
``partial_burn_fraction``. Definitions in the literature differ, so both thresholds
must be given; there are no defaults. A cycle without a detectable positive heat
release has no burn angles and is a misfire whenever a classification is requested.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
import math
from typing import Final, Literal, TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

from combusta.case import CycleTrace, EngineCase
from combusta.compare import (
    METRIC_SPECS,
    CycleMetrics,
    compute_cycle_metrics,
    metric_spec,
    with_compression_check,
)
from combusta.exceptions import PhysicalBoundsError
from combusta.thermo.kinematics import SliderCrankGeometry
from combusta.vv.validation import experimental_uncertainty

FloatArray: TypeAlias = NDArray[np.float64]
CycleClass: TypeAlias = Literal["normal", "partial_burn", "misfire"]

DEFAULT_EXPONENT_BOUNDS: Final[tuple[float, float]] = (1.05, 1.6)
"""Search interval of an estimated polytropic exponent."""

PERCENTILES: Final[tuple[float, float, float]] = (5.0, 50.0, 95.0)
"""Percentiles reported by :class:`CycleStatistics`."""
NORMALIZED_METRICS: Final[tuple[str, ...]] = ("imep_gross", "imep_net")
"""Metrics for which COV and LNV are reported (positive work quantities)."""


@dataclass(frozen=True, slots=True)
class MultiCycleTrace:
    """Consecutive cycles of cylinder pressure on one crank-angle grid.

    Parameters
    ----------
    crank_angle_deg : ArrayLike
        Strictly increasing crank angle [deg ATDC], shape ``(n_theta,)``.
    pressure_pa : ArrayLike
        Cylinder pressure [Pa], shape ``(n_cycles, n_theta)``, one row per cycle in
        recording order.
    cycle_numbers : Sequence[int] | None, optional
        Labels of the cycles (default ``0, 1, ...``).
    """

    crank_angle_deg: FloatArray
    pressure_pa: FloatArray
    cycle_numbers: tuple[int, ...] = field(default=())

    def __post_init__(self) -> None:
        theta = np.asarray(self.crank_angle_deg, dtype=np.float64)
        p = np.asarray(self.pressure_pa, dtype=np.float64)
        if theta.ndim != 1 or theta.size < 5 or np.any(np.diff(theta) <= 0.0):
            raise ValueError("crank_angle_deg must be strictly increasing with at least 5 samples.")
        if p.ndim != 2 or p.shape[1] != theta.size:
            raise ValueError("pressure_pa must have shape (n_cycles, len(crank_angle_deg)).")
        if p.shape[0] < 2:
            raise ValueError("A multi-cycle trace needs at least two cycles.")
        if not np.all(np.isfinite(p)):
            raise PhysicalBoundsError("pressure_pa must be finite.")
        numbers = tuple(self.cycle_numbers) or tuple(range(p.shape[0]))
        if len(numbers) != p.shape[0] or len(set(numbers)) != len(numbers):
            raise ValueError("cycle_numbers must be unique, one per cycle.")
        object.__setattr__(self, "crank_angle_deg", theta)
        object.__setattr__(self, "pressure_pa", p)
        object.__setattr__(self, "cycle_numbers", numbers)

    @property
    def n_cycles(self) -> int:
        """Number of cycles."""
        return int(self.pressure_pa.shape[0])

    def mean_pressure(self) -> FloatArray:
        """Ensemble-averaged pressure trace [Pa] (mean over cycles at each crank angle)."""
        return np.asarray(np.mean(self.pressure_pa, axis=0), dtype=np.float64)

    def with_offsets(self, offsets_pa: ArrayLike) -> MultiCycleTrace:
        """The trace with ``offsets_pa[i]`` added to cycle ``i``."""
        off = np.asarray(offsets_pa, dtype=np.float64)
        if off.shape != (self.n_cycles,):
            raise ValueError("offsets_pa needs one value per cycle.")
        return MultiCycleTrace(self.crank_angle_deg, self.pressure_pa + off[:, None], self.cycle_numbers)


@dataclass(frozen=True, slots=True)
class PeggingResult:
    """Pegged trace, the offset added to each cycle [Pa], and the method.

    ``polytropic_exponents`` holds the exponent of each cycle when
    :func:`peg_polytropic` estimated it (variable exponent), otherwise ``None``.
    """

    trace: MultiCycleTrace
    offsets_pa: FloatArray
    method: str
    polytropic_exponents: FloatArray | None = None


def _window_mask(theta: FloatArray, lo: float, hi: float, minimum: int) -> NDArray[np.bool_]:
    mask = (theta >= lo) & (theta <= hi)
    if int(np.count_nonzero(mask)) < minimum:
        raise ValueError(f"The window [{lo:g}, {hi:g}] deg contains fewer than {minimum} samples.")
    return mask


def peg_to_reference_pressure(
    trace: MultiCycleTrace,
    reference_pressure_pa: float | ArrayLike,
    *,
    reference_angle_deg: float = -180.0,
    window_deg: float = 0.0,
) -> PeggingResult:
    """Set the pressure at a reference crank angle to a reference pressure (module docstring).

    Parameters
    ----------
    trace : MultiCycleTrace
        Cycles to peg.
    reference_pressure_pa : float | ArrayLike
        Reference pressure [Pa], one value or one per cycle (e.g. the intake manifold
        pressure recorded with each cycle).
    reference_angle_deg : float, default=-180.0
        Reference crank angle [deg ATDC]; -180 is inlet bottom dead centre of a
        four-stroke cycle with firing TDC at 0.
    window_deg : float, default=0.0
        Half-width of a window around the reference angle over which the cycle pressure
        is averaged to reduce noise; 0 interpolates at the angle itself.
    """
    theta = trace.crank_angle_deg
    if not theta[0] <= reference_angle_deg <= theta[-1]:
        raise ValueError("reference_angle_deg lies outside the trace.")
    if window_deg < 0.0:
        raise ValueError("window_deg must be >= 0.")
    p_ref = np.broadcast_to(np.asarray(reference_pressure_pa, dtype=np.float64), (trace.n_cycles,))
    if np.any(~np.isfinite(p_ref)) or np.any(p_ref <= 0.0):
        raise PhysicalBoundsError("reference_pressure_pa must be finite and > 0.")
    if window_deg == 0.0:
        level = np.array([np.interp(reference_angle_deg, theta, row) for row in trace.pressure_pa])
    else:
        mask = _window_mask(theta, reference_angle_deg - window_deg, reference_angle_deg + window_deg, 1)
        level = np.mean(trace.pressure_pa[:, mask], axis=1)
    offsets = np.asarray(p_ref - level, dtype=np.float64)
    return PeggingResult(trace.with_offsets(offsets), offsets, "reference_pressure")


def peg_to_mean_pressure(
    trace: MultiCycleTrace,
    reference_pressure_pa: float | ArrayLike,
    *,
    window_deg: tuple[float, float],
) -> PeggingResult:
    """Set the mean cylinder pressure over a crank-angle window to a reference pressure.

    Randolph's (1990) Procedure 2 uses the exhaust stroke and the measured exhaust
    back-pressure (he averaged from 40 deg after BDC to 40 deg before TDC); averaging over
    many samples reduces noise. The window has no default because it depends on the
    crank-angle convention and on which part of the cycle the trace contains.
    """
    lo, hi = window_deg
    mask = _window_mask(trace.crank_angle_deg, lo, hi, 2)
    p_ref = np.broadcast_to(np.asarray(reference_pressure_pa, dtype=np.float64), (trace.n_cycles,))
    if np.any(~np.isfinite(p_ref)) or np.any(p_ref <= 0.0):
        raise PhysicalBoundsError("reference_pressure_pa must be finite and > 0.")
    offsets = np.asarray(p_ref - np.mean(trace.pressure_pa[:, mask], axis=1), dtype=np.float64)
    return PeggingResult(trace.with_offsets(offsets), offsets, "mean_pressure")


def _polytropic_fit(p: FloatArray, v: FloatArray, n: float) -> tuple[FloatArray, FloatArray]:
    """Offsets and residual sums of squares of ``p_j = -dp + C V_j^-n`` for every row of ``p``."""
    x = v ** (-n)
    xc = x - x.mean()
    slope = (p - p.mean(axis=1, keepdims=True)) @ xc / float(xc @ xc)
    intercept = p.mean(axis=1) - slope * x.mean()
    residual = p - intercept[:, None] - slope[:, None] * x
    return np.asarray(-intercept, dtype=np.float64), np.asarray(np.sum(residual**2, axis=1), dtype=np.float64)


def peg_polytropic(
    trace: MultiCycleTrace,
    volume_m3: ArrayLike,
    *,
    window_deg: tuple[float, float],
    polytropic_exponent: float | None,
    exponent_bounds: tuple[float, float] = DEFAULT_EXPONENT_BOUNDS,
) -> PeggingResult:
    """Offset that makes the compression in ``window_deg`` polytropic (module docstring).

    Parameters
    ----------
    trace : MultiCycleTrace
        Cycles to peg.
    volume_m3 : ArrayLike
        Cylinder volume [m^3] on the trace's crank-angle grid.
    window_deg : tuple[float, float]
        Crank-angle window [deg ATDC] on the compression stroke, after inlet valve
        closing and before the start of combustion, with at least two samples (three
        when the exponent is estimated). For diesel engines da Silva et al. (2019) cite
        15 samples between 91 and 49 deg BTDC for the least-squares method.
    polytropic_exponent : float | None
        Fixed exponent $n$ for all cycles (Randolph's Procedure 3), or ``None`` to
        estimate it per cycle by nonlinear least squares (Procedure 4; Zhang & Shen,
        2017). It must be given explicitly; there is no default.
    exponent_bounds : tuple[float, float], default=(1.05, 1.6)
        Search interval of the estimated exponent. It only bounds the search; an
        estimate at a bound means the window is not polytropic or too noisy.
    """
    theta = trace.crank_angle_deg
    v = np.asarray(volume_m3, dtype=np.float64)
    if v.shape != theta.shape or np.any(v <= 0.0):
        raise ValueError("volume_m3 must be positive and match the crank-angle grid.")
    lo, hi = window_deg
    fixed = polytropic_exponent is not None
    mask = _window_mask(theta, lo, hi, 2 if fixed else 3)
    vw = v[mask]
    if float(np.ptp(vw)) == 0.0:
        raise ValueError("The volume does not change in the window.")
    p = trace.pressure_pa[:, mask]
    if polytropic_exponent is not None:
        if not (math.isfinite(polytropic_exponent) and polytropic_exponent > 1.0):
            raise PhysicalBoundsError("polytropic_exponent must be finite and > 1.")
        offsets, _ = _polytropic_fit(p, vw, polytropic_exponent)
        return PeggingResult(trace.with_offsets(offsets), offsets, f"polytropic (n = {polytropic_exponent:g})")

    from scipy.optimize import minimize_scalar

    n_lo, n_hi = exponent_bounds
    if not 1.0 < n_lo < n_hi:
        raise ValueError("exponent_bounds must satisfy 1 < lower < upper.")
    exponents = np.empty(trace.n_cycles)
    offsets = np.empty(trace.n_cycles)
    for i in range(trace.n_cycles):
        row = p[i : i + 1]
        # Variable projection: for a given n the offset and C are linear, so only n is searched.
        best = minimize_scalar(lambda n: float(_polytropic_fit(row, vw, n)[1][0]), bounds=(n_lo, n_hi),
                               method="bounded", options={"xatol": 1e-7})
        exponents[i] = float(best.x)
        offsets[i] = float(_polytropic_fit(row, vw, exponents[i])[0][0])
    return PeggingResult(trace.with_offsets(offsets), offsets, "polytropic (n estimated per cycle)",
                         polytropic_exponents=exponents)


PeggingMethod: TypeAlias = Literal["reference_pressure", "mean_pressure", "polytropic", "none"]

_PEGGING_KEYS: Final[Mapping[str, tuple[frozenset[str], frozenset[str]]]] = {
    "reference_pressure": (frozenset({"reference_pressure_pa"}), frozenset({"reference_angle_deg", "half_window_deg"})),
    "mean_pressure": (frozenset({"reference_pressure_pa", "window_deg"}), frozenset()),
    "polytropic": (frozenset({"window_deg", "polytropic_exponent"}), frozenset()),
    "none": (frozenset(), frozenset()),
}
"""Required and optional settings of every pegging method."""


@dataclass(frozen=True, slots=True)
class PeggingSettings:
    """Pegging method and its reference, as given in the ``[pegging]`` table of a case file.

    There is no default method, reference pressure, window, or exponent. A setting that the
    method does not use is rejected.

    Parameters
    ----------
    method : {"reference_pressure", "mean_pressure", "polytropic", "none"}
        :func:`peg_to_reference_pressure`, :func:`peg_to_mean_pressure`,
        :func:`peg_polytropic`, or no change for a recording that is already absolute.
    reference_pressure_pa : float | None
        Reference pressure [Pa] of the first two methods.
    reference_angle_deg, half_window_deg : float | None
        Reference angle [deg ATDC] (-180 if not given) and half-width of the averaging window
        [deg] (0 if not given) of ``"reference_pressure"``.
    window_deg : tuple[float, float] | None
        Crank-angle window [deg ATDC] of ``"mean_pressure"`` and ``"polytropic"``.
    polytropic_exponent : float | "estimate" | None
        Fixed exponent, or ``"estimate"`` to fit it for every cycle.
    """

    method: PeggingMethod
    reference_pressure_pa: float | None = None
    reference_angle_deg: float | None = None
    half_window_deg: float | None = None
    window_deg: tuple[float, float] | None = None
    polytropic_exponent: float | Literal["estimate"] | None = None

    def __post_init__(self) -> None:
        if self.method not in _PEGGING_KEYS:
            raise ValueError(f"method must be one of {tuple(_PEGGING_KEYS)}, got {self.method!r}.")
        required, optional = _PEGGING_KEYS[self.method]
        given = set(self.settings())
        if required - given:
            raise ValueError(f"method '{self.method}' needs {sorted(required - given)}.")
        if given - required - optional:
            raise ValueError(f"method '{self.method}' does not use {sorted(given - required - optional)}.")
        if isinstance(self.polytropic_exponent, str) and self.polytropic_exponent != "estimate":
            raise ValueError("polytropic_exponent must be a number or \"estimate\".")

    def settings(self) -> dict[str, object]:
        """The settings that were given, without the method."""
        names = ("reference_pressure_pa", "reference_angle_deg", "half_window_deg", "window_deg", "polytropic_exponent")
        return {name: getattr(self, name) for name in names if getattr(self, name) is not None}

    def describe(self) -> str:
        """Method and settings in one line."""
        return ", ".join([self.method, *(f"{k} = {v}" for k, v in self.settings().items())])

    def apply(self, trace: MultiCycleTrace, volume_m3: ArrayLike) -> PeggingResult:
        """Peg ``trace``; ``volume_m3`` is the cylinder volume on its crank-angle grid."""
        if self.method == "reference_pressure":
            assert self.reference_pressure_pa is not None
            return peg_to_reference_pressure(
                trace, self.reference_pressure_pa,
                reference_angle_deg=-180.0 if self.reference_angle_deg is None else self.reference_angle_deg,
                window_deg=self.half_window_deg or 0.0)
        if self.method == "mean_pressure":
            assert self.reference_pressure_pa is not None and self.window_deg is not None
            return peg_to_mean_pressure(trace, self.reference_pressure_pa, window_deg=self.window_deg)
        if self.method == "polytropic":
            assert self.window_deg is not None
            exponent = None if isinstance(self.polytropic_exponent, str) else self.polytropic_exponent
            return peg_polytropic(trace, volume_m3, window_deg=self.window_deg, polytropic_exponent=exponent)
        return PeggingResult(trace, np.zeros(trace.n_cycles), "none")


def peg_recording(
    trace: MultiCycleTrace, settings: PeggingSettings, geometry: SliderCrankGeometry
) -> PeggingResult:
    """Peg a recording with the volume of ``geometry``; the result must be an absolute pressure.

    Raises
    ------
    PhysicalBoundsError
        Pegged pressure of 0 Pa or less, which shows a wrong reference or a wrong unit.
    """
    result = settings.apply(trace, geometry.evaluate(trace.crank_angle_deg).volume_m3)
    low = [n for n, row in zip(trace.cycle_numbers, result.trace.pressure_pa) if float(np.min(row)) <= 0.0]
    if low:
        raise PhysicalBoundsError(f"The pegged pressure is <= 0 Pa in {len(low)} cycles ({', '.join(map(str, low[:10]))}"
                                  f"{', ...' if len(low) > 10 else ''}); check the [pegging] reference and the units.")
    return result


@dataclass(frozen=True, slots=True)
class CycleStatistics:
    """Statistics of one metric over the cycles with a finite value (SI units).

    Attributes
    ----------
    key : str
        Metric key.
    n : int
        Number of cycles with a finite value.
    mean, std : float
        Mean and sample standard deviation (divisor ``n - 1``).
    minimum, maximum : float
        Extremes.
    percentiles : Mapping[float, float]
        Values at :data:`PERCENTILES`.
    cov : float
        $s / \\bar x$ [-] for :data:`NORMALIZED_METRICS`, otherwise ``nan``.
    lnv : float
        $\\min x / \\bar x$ [-] for :data:`NORMALIZED_METRICS`, otherwise ``nan``.
    u_mean_type_a : float
        $s / \\sqrt n$, valid for independent cycles.
    lag1_autocorrelation : float
        $r_1$ of the cycle sequence (``nan`` when cycles with undefined values break
        the sequence or ``n < 3``).
    """

    key: str
    n: int
    mean: float
    std: float
    minimum: float
    maximum: float
    percentiles: Mapping[float, float]
    cov: float
    lnv: float
    u_mean_type_a: float
    lag1_autocorrelation: float

    @property
    def correlated(self) -> bool:
        """Whether $r_1 > 2/\\sqrt n$, about the 95 % limit for independent cycles.

        For a long sequence of independent values $r_1$ is approximately normal with standard
        deviation $1/\\sqrt n$. Then $s/\\sqrt n$ is too small.
        """
        return self.lag1_autocorrelation > 2.0 / math.sqrt(self.n)

    def standard_uncertainty(self, systematic_standard_uncertainty: float = 0.0) -> float:
        """$u_D = \\sqrt{(s/\\sqrt n)^2 + u_B^2}$ of the mean, with a Type B part such as the pressure-measurement uncertainty."""
        return float(experimental_uncertainty(standard_deviation=self.std, n_samples=self.n,
                                              systematic_standard_uncertainty=systematic_standard_uncertainty))


def cycle_statistics(key: str, values: ArrayLike) -> CycleStatistics:
    """:class:`CycleStatistics` of ``values`` in cycle order (non-finite values are skipped)."""
    arr = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(arr)
    x = arr[finite]
    n = x.size
    if n < 2:
        raise ValueError(f"'{key}': at least two cycles with a finite value are needed.")
    mean = float(np.mean(x))
    std = float(np.std(x, ddof=1))
    normalized = key in NORMALIZED_METRICS and mean > 0.0
    r1 = math.nan
    if bool(np.all(finite)) and n >= 3:
        d = x - mean
        denom = float(d @ d)
        r1 = float(d[:-1] @ d[1:]) / denom if denom > 0.0 else math.nan
    return CycleStatistics(
        key=key, n=n, mean=mean, std=std, minimum=float(np.min(x)), maximum=float(np.max(x)),
        percentiles={q: float(v) for q, v in zip(PERCENTILES, np.percentile(x, PERCENTILES))},
        cov=std / mean if normalized else math.nan,
        lnv=float(np.min(x)) / mean if normalized else math.nan,
        u_mean_type_a=std / math.sqrt(n),
        lag1_autocorrelation=r1,
    )


@dataclass(frozen=True, slots=True)
class CovConvergence:
    """COV of the first ``N`` cycles for ``N = 2, ..., n`` and the cycle count from which it stays settled.

    Attributes
    ----------
    n_cycles : NDArray[np.int64]
        ``N`` for every entry of ``cov``.
    cov : NDArray[np.float64]
        COV of the first ``N`` cycles [-].
    tolerance : float
        Relative band around the COV of all cycles.
    cycles_to_settle : int | None
        Smallest ``N`` from which the COV stays within the band for every larger
        ``N``; ``None`` if it only does so for all cycles.
    """

    n_cycles: NDArray[np.int64]
    cov: FloatArray
    tolerance: float
    cycles_to_settle: int | None


def cov_convergence(values: ArrayLike, *, tolerance: float = 0.03) -> CovConvergence:
    """Convergence of the COV with the number of cycles, in recording order.

    The default band of 3 % is the criterion of da Silva et al. (2019, Sec. 3), there
    relative to the COV of 1000 cycles; here it is relative to the COV of all recorded
    cycles. Non-finite values are not allowed (a gap would break the sequence).
    """
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 1 or x.size < 3 or not np.all(np.isfinite(x)):
        raise ValueError("cov_convergence needs at least three finite values in cycle order.")
    if not 0.0 < tolerance < 1.0:
        raise ValueError("tolerance must lie in (0, 1).")
    n = np.arange(1, x.size + 1)
    mean = np.cumsum(x) / n
    var = (np.cumsum(x**2) - n * mean**2) / np.maximum(n - 1, 1)
    cov = np.sqrt(np.maximum(var, 0.0))[1:] / mean[1:]
    counts = n[1:].astype(np.int64)
    if not (math.isfinite(float(cov[-1])) and cov[-1] > 0.0):
        raise ValueError("The COV of all cycles must be positive and finite.")
    outside = np.abs(cov / cov[-1] - 1.0) > tolerance
    if not np.any(outside):
        settle: int | None = int(counts[0])
    else:
        last = int(np.flatnonzero(outside)[-1])
        settle = int(counts[last + 1]) if last + 1 < counts.size - 1 else None
    return CovConvergence(n_cycles=counts, cov=np.asarray(cov, dtype=np.float64), tolerance=tolerance,
                          cycles_to_settle=settle)


@dataclass(frozen=True, slots=True)
class MultiCycleResult:
    """Cycle-by-cycle metrics and their statistics.

    Attributes
    ----------
    case_name : str
        Name of the case template.
    cycle_numbers : tuple[int, ...]
        Cycle labels.
    values : Mapping[str, NDArray[np.float64]]
        Metric values per cycle [SI], ``nan`` where undefined.
    statistics : Mapping[str, CycleStatistics]
        Statistics of every metric with at least two finite values.
    mean_cycle : CycleMetrics
        Metrics of the ensemble-averaged pressure trace.
    classification : tuple[str, ...] | None
        ``"normal"``, ``"partial_burn"``, or ``"misfire"`` per cycle, if thresholds were
        given.
    thresholds : tuple[float, float] | None
        ``(misfire_fraction, partial_burn_fraction)`` of the median gross heat release.
    """

    case_name: str
    cycle_numbers: tuple[int, ...]
    values: Mapping[str, FloatArray]
    statistics: Mapping[str, CycleStatistics]
    mean_cycle: CycleMetrics
    classification: tuple[str, ...] | None = None
    thresholds: tuple[float, float] | None = None

    def count(self, cycle_class: CycleClass) -> int:
        """Number of cycles in ``cycle_class`` (requires a classification)."""
        if self.classification is None:
            raise ValueError("No classification: give misfire_fraction and partial_burn_fraction.")
        return sum(c == cycle_class for c in self.classification)

    def cycles_in(self, cycle_class: CycleClass) -> tuple[int, ...]:
        """Numbers of the cycles in ``cycle_class`` (requires a classification)."""
        if self.classification is None:
            raise ValueError("No classification: give misfire_fraction and partial_burn_fraction.")
        return tuple(n for n, c in zip(self.cycle_numbers, self.classification) if c == cycle_class)

    def statistics_dataframe(self):  # noqa: ANN201 - pandas imported at call time
        """``pandas.DataFrame`` in SI units with one row per metric."""
        import pandas as pd

        return pd.DataFrame([
            {"metric": key, "label": metric_spec(key).label, "cycles": st.n, "mean_si": st.mean, "std_si": st.std,
             "min_si": st.minimum, "max_si": st.maximum,
             **{f"p{q:g}_si": v for q, v in st.percentiles.items()}, "cov": st.cov, "lnv": st.lnv,
             "u_mean_type_a_si": st.u_mean_type_a, "lag1_autocorrelation": st.lag1_autocorrelation,
             "mean_cycle_si": float(self.mean_cycle.values.get(key, math.nan))}
            for key, st in self.statistics.items()
        ])

    def cycles_dataframe(self):  # noqa: ANN201 - pandas imported at call time
        """``pandas.DataFrame`` in SI units with one row per cycle and one column per metric."""
        import pandas as pd

        classes = {} if self.classification is None else {"class": self.classification}
        return pd.DataFrame({"cycle": self.cycle_numbers, **classes, **self.values})

    def to_markdown(self, *, digits: int = 4) -> str:
        """Statistics table in display units, followed by the classification counts."""
        lines = [f"{len(self.cycle_numbers)} cycles of **{self.case_name}**.", "",
                 "| Metric | Unit | Cycles | Mean | Std | COV [%] | LNV [-] | P5 | P50 | P95 | "
                 "u(mean), Type A | r1 | Mean cycle |",
                 "|" + "---|" * 13]
        for key, st in self.statistics.items():
            spec = METRIC_SPECS.get(key)
            if spec is None:
                continue
            f = spec.si_to_display

            def num(v: float, scale: float = f) -> str:
                return "–" if not math.isfinite(v) else f"{v * scale:.{digits}g}"

            p = st.percentiles
            lines.append(
                f"| {spec.label} | {spec.display_unit} | {st.n} | {num(st.mean)} | {num(st.std)} | "
                f"{num(st.cov, 100.0)} | {num(st.lnv, 1.0)} | {num(p[5.0])} | {num(p[50.0])} | {num(p[95.0])} | "
                f"{num(st.u_mean_type_a)} | {num(st.lag1_autocorrelation, 1.0)} | "
                f"{num(float(self.mean_cycle.values.get(key, math.nan)))} |"
            )
        lines += ["", "COV and LNV are given for IMEP only. u(mean) assumes independent cycles; a clearly "
                  "positive lag-1 autocorrelation r1 means it is too small. The mean cycle is the analysis of "
                  "the ensemble-averaged pressure, not the mean of the cycle values. ISFC and specific emissions of the "
                  "whole recording are those of the mean cycle (all fuel divided by all work); their mean over the "
                  "cycles is larger and useless with misfires. "
                  + " ".join(n for n in self.mean_cycle.notes if "wall heat" in n.lower())]
        if self.classification is not None and self.thresholds is not None:
            mis, part = self.thresholds
            lines += ["", f"Classification by gross heat release relative to the median cycle: "
                      f"{self.count('misfire')} misfire (< {mis:g}), {self.count('partial_burn')} partial burn "
                      f"(< {part:g}), {self.count('normal')} normal."]
        return "\n".join(lines)


def analyze_cycles(
    case: EngineCase,
    trace: MultiCycleTrace,
    *,
    misfire_fraction: float | None = None,
    partial_burn_fraction: float | None = None,
    combustion_window_deg: tuple[float, float] = (-40.0, 90.0),
    gross_window_deg: tuple[float, float] = (-180.0, 180.0),
    revolutions_per_cycle: int = 2,
    variable_composition: bool = True,
) -> MultiCycleResult:
    """Metrics of every cycle of ``trace`` with the geometry and operating point of ``case``.

    Each cycle replaces the pressure of ``case``'s trace (its volume, if traced, is kept
    when it is on the same crank-angle grid; temperature and wall heat-loss traces are
    dropped, since they belong to one cycle; the wall heat loss of every cycle comes from
    ``case.wall_heat_transfer`` and is zero without it). The window, revolution, and composition
    settings are passed to :func:`combusta.compare.compute_cycle_metrics`. Give both ``misfire_fraction`` and
    ``partial_burn_fraction`` (fractions of the median gross heat release,
    ``0 < misfire_fraction < partial_burn_fraction <= 1``) to classify the cycles.

    The notes of the mean cycle say if its compression line does not fit the compression ratio
    (:func:`combusta.compression.check_compression_line`).
    """
    if (misfire_fraction is None) != (partial_burn_fraction is None):
        raise ValueError("Give both misfire_fraction and partial_burn_fraction, or neither.")
    if misfire_fraction is not None and partial_burn_fraction is not None:
        if not 0.0 < misfire_fraction < partial_burn_fraction <= 1.0:
            raise ValueError("Require 0 < misfire_fraction < partial_burn_fraction <= 1.")
    theta = trace.crank_angle_deg
    template = case.trace
    volume = (template.volume_m3 if template.volume_m3 is not None
              and np.array_equal(template.crank_angle_deg, theta) else None)

    def cycle_case(name: str, pressure: FloatArray) -> EngineCase:
        return replace(case, name=name, trace=CycleTrace(crank_angle_deg=theta, pressure_pa=pressure, volume_m3=volume))

    def metrics(one: EngineCase) -> CycleMetrics:
        return compute_cycle_metrics(one, combustion_window_deg=combustion_window_deg,
                                     gross_window_deg=gross_window_deg, revolutions_per_cycle=revolutions_per_cycle,
                                     variable_composition=variable_composition)

    per_cycle = [metrics(cycle_case(f"{case.name}#{n}", row)) for n, row in zip(trace.cycle_numbers, trace.pressure_pa)]
    found = {k for m in per_cycle for k in m.values}
    keys = [k for k in METRIC_SPECS if k in found] + sorted(found - set(METRIC_SPECS))
    values = {k: np.array([float(m.values.get(k, math.nan)) for m in per_cycle]) for k in keys}
    statistics = {}
    for k in keys:
        if int(np.count_nonzero(np.isfinite(values[k]))) >= 2:
            statistics[k] = cycle_statistics(k, values[k])

    classification: tuple[str, ...] | None = None
    thresholds: tuple[float, float] | None = None
    if misfire_fraction is not None and partial_burn_fraction is not None:
        q = values.get("q_gross", np.full(trace.n_cycles, math.nan))
        burned = np.isfinite(values.get("ca50", np.full(trace.n_cycles, math.nan)))
        q_ref = float(np.median(np.where(burned, q, 0.0)))
        if not q_ref > 0.0:
            raise PhysicalBoundsError("The median cycle releases no heat; the cycles cannot be classified.")
        ratio = np.where(burned, q, 0.0) / q_ref
        classification = tuple(
            "misfire" if r < misfire_fraction else "partial_burn" if r < partial_burn_fraction else "normal"
            for r in ratio
        )
        thresholds = (misfire_fraction, partial_burn_fraction)

    mean = cycle_case(f"{case.name} (mean cycle)", trace.mean_pressure())
    return MultiCycleResult(
        case_name=case.name,
        cycle_numbers=trace.cycle_numbers,
        values=values,
        statistics=statistics,
        mean_cycle=with_compression_check(metrics(mean), mean, combustion_window_deg),
        classification=classification,
        thresholds=thresholds,
    )

