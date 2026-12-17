"""Thermal-shock error of piezoelectric cylinder-pressure transducers.

Flame contact heats the diaphragm of a piezoelectric transducer within each cycle; its
thermal deformation unloads the quartz, so the transducer reads low during combustion
and expansion and recovers during the exhaust stroke (Rai et al., 1999; Lee et al.,
2005). The error depends on the transducer, its mounting, and the operating point.
Two published, parameterized models are provided; both are empirical and hold only for
the transducers and engines they were calibrated on.

**Gross IMEP correction** (Rai et al., 1999, Eq. 2). From the difference between a test
transducer and a water-cooled reference in a Ford Zetec 1.8 L spark-ignition engine,
for 300-cycle ensemble averages,

$$\\mathrm{IMEP}_\\mathrm{corr} = \\mathrm{IMEP}_\\mathrm{meas} + F\\,p_\\mathrm{max}
  + O, \\quad F = f_2 n^2 + f_1 n + f_0, \\quad O = o_1 n, \\quad n = N / 1000,$$

with IMEP and $p_\\mathrm{max}$ in bar and $N$ in rev/min. After correction, the IMEP
of the Kistler 6123 differed from the reference by -1.5 % to +1.4 % and that of the
Kistler 6125A by -0.4 % to +0.8 %.

**Pressure error from the diaphragm temperature** (Lee et al., 2005, Eq. 3), of the
form proposed by Higuma et al. (1999):

$$\\Delta p = -\\sqrt{A\\,\\Delta T^2 + B\\,\\Delta T},$$

with $\\Delta T$ the diaphragm surface temperature above its cycle minimum. Lee et al.
fitted $A = 62.7$ kPa²/K² and $B = 3.5$ kPa²/K for an uncooled Kistler 6125A in a
12 L diesel engine (1200–1800 rpm, 10–40 % load), measuring the surface temperature
with a fast-response thermocouple. This model needs a measured surface temperature.

Lee et al. (2005, Eq. 4) also give an IMEP correction of the form above for their
engine, but the printed speed polynomial has two linear terms (the exponent of the
first term is evidently missing); it is not implemented. Thermal-shock *diagnostics*
from repeated cycles without a reference transducer (Rosseel et al., 1999) need
multi-cycle data and are not part of this module.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from typing import Final, TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

from combusta.exceptions import PhysicalBoundsError

FloatArray: TypeAlias = NDArray[np.float64]

_BAR: Final[float] = 1.0e5


@dataclass(frozen=True, slots=True)
class ThermalShockImepCorrelation:
    """Gross-IMEP thermal-shock correction of the form of Rai et al. (1999), Eq. 2.

    $\\Delta\\mathrm{IMEP} = F\\,p_\\mathrm{max} + O$ with
    $F = f_2 n^2 + f_1 n + f_0$, $O = o_1 n$, $n = N / 1000$, IMEP and
    $p_\\mathrm{max}$ in bar. The correction is added to the measured gross IMEP.

    Parameters
    ----------
    name : str
        Transducer and source.
    f2, f1, f0 : float
        Coefficients of the peak-pressure multiplier [-].
    o1 : float
        Offset per 1000 rev/min [bar].
    residual_low, residual_high : float
        Bounds of the relative IMEP residual after correction [-], e.g. -0.004, 0.008.
    rpm_range : tuple[float, float]
        Engine-speed range of the calibration data [rev/min].
    p_max_limit_pa : float
        Highest peak pressure of the calibration data [Pa].
    validity : str
        Engine, mounting, and averaging the correlation was calibrated for.
    """

    name: str
    f2: float
    f1: float
    f0: float
    o1: float
    residual_low: float
    residual_high: float
    rpm_range: tuple[float, float]
    p_max_limit_pa: float
    validity: str

    def __post_init__(self) -> None:
        for key in ("f2", "f1", "f0", "o1", "residual_low", "residual_high", "p_max_limit_pa"):
            if not math.isfinite(getattr(self, key)):
                raise PhysicalBoundsError(f"{key} must be finite.")
        if not self.residual_low <= 0.0 <= self.residual_high or self.residual_high == self.residual_low:
            raise PhysicalBoundsError("Residual bounds must satisfy residual_low <= 0 <= residual_high and differ.")
        lo, hi = self.rpm_range
        if not (math.isfinite(lo) and math.isfinite(hi) and 0.0 < lo < hi):
            raise PhysicalBoundsError("rpm_range must be finite with 0 < low < high.")
        if self.p_max_limit_pa <= 0.0:
            raise PhysicalBoundsError("p_max_limit_pa must be > 0.")

    def multiplier(self, rpm: float) -> float:
        """Peak-pressure multiplier $F$ [-]."""
        n = rpm / 1000.0
        return self.f2 * n**2 + self.f1 * n + self.f0

    def correction_pa(self, p_max_pa: float, rpm: float) -> float:
        """Correction $F\\,p_\\mathrm{max} + O$ to add to the measured gross IMEP [Pa]."""
        if not (math.isfinite(p_max_pa) and p_max_pa > 0.0 and math.isfinite(rpm) and rpm > 0.0):
            raise PhysicalBoundsError("p_max_pa and rpm must be finite and > 0.")
        return (self.multiplier(rpm) * p_max_pa / _BAR + self.o1 * rpm / 1000.0) * _BAR

    @property
    def residual_standard_uncertainty(self) -> float:
        """Relative standard uncertainty of the corrected IMEP [-].

        Rectangular distribution between the residual bounds,
        $u = (r_\\mathrm{high} - r_\\mathrm{low}) / \\sqrt{12}$ (JCGM 100:2008, 4.3.7).
        """
        return (self.residual_high - self.residual_low) / math.sqrt(12.0)

    def out_of_range(self, p_max_pa: float, rpm: float) -> list[str]:
        """Reasons why an operating point lies outside the calibration data (empty if inside)."""
        reasons = []
        lo, hi = self.rpm_range
        if not lo <= rpm <= hi:
            reasons.append(f"engine speed {rpm:g} rpm outside {lo:g}–{hi:g} rpm")
        if p_max_pa > self.p_max_limit_pa:
            reasons.append(f"peak pressure {p_max_pa / _BAR:.3g} bar above {self.p_max_limit_pa / _BAR:.3g} bar")
        return reasons


_RAI_VALIDITY: Final[str] = (
    "Ford Zetec 1.8 L four-valve spark-ignition engine, flush-mounted transducer, 300-cycle ensemble averages "
    "(Rai et al., 1999); not valid for individual cycles, other transducer types, or other engines without "
    "recalibration against a reference transducer"
)

RAI_1999_KISTLER_6123: Final[ThermalShockImepCorrelation] = ThermalShockImepCorrelation(
    name="Kistler 6123 (Rai et al., 1999)",
    f2=0.0004, f1=-0.006, f0=0.0315, o1=0.048,
    residual_low=-0.015, residual_high=0.014,
    rpm_range=(1000.0, 5000.0), p_max_limit_pa=65.0e5,
    validity=_RAI_VALIDITY,
)
"""Rai et al. (1999), Eq. 2. Calibration range read from their Figs. 15 and 18."""

RAI_1999_KISTLER_6125A: Final[ThermalShockImepCorrelation] = ThermalShockImepCorrelation(
    name="Kistler 6125A (Rai et al., 1999)",
    f2=0.000133, f1=-0.002, f0=0.0105, o1=0.012,
    residual_low=-0.004, residual_high=0.008,
    rpm_range=(1000.0, 5000.0), p_max_limit_pa=65.0e5,
    validity=_RAI_VALIDITY,
)
"""Rai et al. (1999), modified Eq. 2 for the Kistler 6125A."""

THERMAL_SHOCK_CORRELATIONS: Final[Mapping[str, ThermalShockImepCorrelation]] = {
    "rai1999_kistler_6123": RAI_1999_KISTLER_6123,
    "rai1999_kistler_6125a": RAI_1999_KISTLER_6125A,
}
"""Published correlations by case-file key."""

LEE_2005_A_PA2_PER_K2: Final[float] = 62.7e6
"""$A$ of Lee et al. (2005), Eq. 3 (62.7 kPa²/K²), uncooled Kistler 6125A [Pa²/K²]."""

LEE_2005_B_PA2_PER_K: Final[float] = 3.5e6
"""$B$ of Lee et al. (2005), Eq. 3 (3.5 kPa²/K), uncooled Kistler 6125A [Pa²/K]."""


def thermal_shock_pressure_error(
    surface_temperature_k: ArrayLike,
    *,
    a_pa2_per_k2: float = LEE_2005_A_PA2_PER_K2,
    b_pa2_per_k: float = LEE_2005_B_PA2_PER_K,
) -> FloatArray:
    """Thermal-shock pressure error $\\Delta p = -\\sqrt{A\\,\\Delta T^2 + B\\,\\Delta T}$ [Pa].

    Lee et al. (2005), Eq. 3. The measured pressure is $p + \\Delta p$, so the
    corrected trace is $p_\\mathrm{meas} - \\Delta p$.

    Parameters
    ----------
    surface_temperature_k : array_like
        Diaphragm surface temperature over one cycle [K]; $\\Delta T$ is taken from
        its minimum.
    a_pa2_per_k2, b_pa2_per_k : float
        Model constants; the defaults are Lee et al.'s for an uncooled Kistler 6125A.

    Notes
    -----
    A negative $B$ (some of Lee et al.'s individual fits) makes the radicand negative
    for small $\\Delta T$; the error is set to zero there.
    """
    t = np.asarray(surface_temperature_k, dtype=np.float64)
    if t.ndim != 1 or t.size < 2 or not np.all(np.isfinite(t)) or np.any(t <= 0.0):
        raise PhysicalBoundsError("surface_temperature_k must be a 1-D array of finite, positive values.")
    if not (math.isfinite(a_pa2_per_k2) and a_pa2_per_k2 > 0.0 and math.isfinite(b_pa2_per_k)):
        raise PhysicalBoundsError("a_pa2_per_k2 must be finite and > 0, b_pa2_per_k finite.")
    dt = t - float(np.min(t))
    radicand = np.maximum(a_pa2_per_k2 * dt**2 + b_pa2_per_k * dt, 0.0)
    return np.asarray(-np.sqrt(radicand), dtype=np.float64)
