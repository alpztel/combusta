"""Liquid-phase fuel penetration (liquid length) of diesel sprays, Siebers (1999).

Implements the scaling law of Siebers (1999, SAE 1999-01-0528). An idealized spray with
uniform profiles, constant spreading angle, and no velocity slip vaporizes the fuel
completely at the axial location where enough hot ambient gas has been entrained.
Mass, momentum, and energy balances give

$$\\tilde L = \\frac{L}{x^+} = b\\sqrt{\\left(\\frac{2}{B} + 1\\right)^2 - 1},
  \\qquad x^+ = \\sqrt{\\frac{\\rho_f}{\\rho_a}}\\,\\frac{\\sqrt{C_a}\\,d}{a\\tan(\\theta/2)}
  \\qquad \\text{(Eqs. 18a, 18b, 3, 11, 12)}$$

where $B$ is the fuel-to-ambient mass flow ratio at which the mixture reaches the
saturated condition (Eq. 8):

$$B = \\frac{Z_a(T_s, P_a - P_s)\\,P_s\\,M_f}{Z_f(T_s, P_s)\\,(P_a - P_s)\\,M_a}
    = \\frac{h_a(T_a, P_a) - h_a(T_s, P_a - P_s)}{h_f(T_s) - h_f(T_f, P_a)}.$$

$T_s$ is the saturation temperature of the fuel vapour/ambient gas mixture at the liquid
length and $P_s(T_s)$ the fuel vapour pressure. The analysis gives $b = 0.25$; Siebers
recommends $b = 0.41$, the best fit to cetane and HMN data (standard deviation 4 %),
with $a = 0.66$. The law is for single-component fuels; multi-component fuels need a
single-component surrogate.

Siebers computed the fuel and ambient-gas properties with real-gas (Lee-Kesler)
correlations and API data. Combusta takes the fuel properties from the user
(:class:`FuelVaporizationProperties`) and treats the ambient gas as an ideal-gas NASA
mixture unless a compressibility function is supplied; the effect of the ideal-gas
assumption at diesel pressures has not been quantified here.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import brentq

from combusta.exceptions import PhysicalBoundsError
from combusta.thermo.nasa_polynomials import DRY_AIR, NASAGasMixture

SIEBERS_A: float = 0.66
"""Ratio $\\tan(\\alpha/2)/\\tan(\\theta/2)$ of idealized to measured spreading angle (Eq. 3)."""

SIEBERS_B: float = 0.41
"""Recommended liquid-length constant $b$, fitted to cetane and HMN data (Siebers, 1999)."""

SIEBERS_B_THEORETICAL: float = 0.25
"""Liquid-length constant $b$ that follows from the idealized analysis (Siebers, 1999)."""

SIEBERS_ANGLE_C: float = 0.260
"""Constant $c$ of Eq. (A2) for the 246 um orifice of Siebers (1999); other orifices 0.255-0.276."""


def siebers_spreading_angle_deg(rho_ambient_kg_m3: float, rho_fuel_kg_m3: float, c: float = SIEBERS_ANGLE_C) -> float:
    """Full vaporizing-spray spreading angle $\\theta$ [deg] from Siebers (1999), Eq. (A2).

    $$\\tan(\\theta/2) = c\\left[\\left(\\frac{\\rho_a}{\\rho_f}\\right)^{0.19}
      - 0.0043\\sqrt{\\frac{\\rho_f}{\\rho_a}}\\right]$$

    An empirical fit for one orifice ($c = 0.260$, 246 um); $c$ is orifice dependent
    (0.255-0.276 for the other orifices of the study, $\\pm 7$ % for $\\pm 2\\sigma$). The fit
    covers $\\rho_a/\\rho_f$ from about 0.005 to 0.1.
    """
    if not (rho_fuel_kg_m3 > rho_ambient_kg_m3 > 0.0) or c <= 0.0:
        raise PhysicalBoundsError("Need rho_fuel > rho_ambient > 0 and c > 0.")
    ratio = rho_ambient_kg_m3 / rho_fuel_kg_m3
    tan_half = c * (ratio**0.19 - 0.0043 * math.sqrt(1.0 / ratio))
    if tan_half <= 0.0:
        raise PhysicalBoundsError("Eq. (A2) gives no positive angle at this density ratio.")
    return 2.0 * math.degrees(math.atan(tan_half))


def fuel_ambient_flow_ratio(x_tilde: float | np.ndarray) -> np.ndarray:
    """Fuel-to-ambient mass flow ratio in the idealized spray, $2/(\\sqrt{1 + 16\\tilde x^2} - 1)$ (Eq. 17)."""
    x = np.asarray(x_tilde, dtype=np.float64)
    if np.any(x <= 0.0):
        raise PhysicalBoundsError("x_tilde must be > 0.")
    return np.asarray(2.0 / (np.sqrt(1.0 + 16.0 * x**2) - 1.0), dtype=np.float64)


def dimensionless_liquid_length(b_ratio: float | np.ndarray, b: float = SIEBERS_B) -> np.ndarray:
    """$\\tilde L = b\\sqrt{(2/B + 1)^2 - 1}$ (Eq. 18a)."""
    big_b = np.asarray(b_ratio, dtype=np.float64)
    if np.any(big_b <= 0.0) or b <= 0.0:
        raise PhysicalBoundsError("B and b must be > 0.")
    return np.asarray(b * np.sqrt((2.0 / big_b + 1.0) ** 2 - 1.0), dtype=np.float64)


@dataclass(frozen=True, slots=True)
class FuelVaporizationProperties:
    """Single-component fuel properties needed by the scaling law (user supplied).

    Attributes
    ----------
    name : str
        Fuel name.
    molar_mass_kg_per_mol : float
        Molar mass $M_f$ [kg/mol].
    saturation_pressure_pa : Callable[[float], float]
        Vapour pressure $P_s(T)$ [Pa].
    liquid_enthalpy_j_per_kg : Callable[[float], float]
        Specific enthalpy of the liquid at the orifice exit, $h_f(T_f, P_a)$ [J/kg].
    vapor_enthalpy_j_per_kg : Callable[[float], float]
        Specific enthalpy of the saturated vapour $h_f(T_s)$ [J/kg], on the same reference
        state as the liquid enthalpy (their difference at one temperature is the heat of
        vaporization).
    vapor_compressibility : Callable[[float, float], float] | None
        $Z_f(T, P)$ of the vapour; ``None`` for an ideal gas ($Z_f = 1$).
    """

    name: str
    molar_mass_kg_per_mol: float
    saturation_pressure_pa: Callable[[float], float]
    liquid_enthalpy_j_per_kg: Callable[[float], float]
    vapor_enthalpy_j_per_kg: Callable[[float], float]
    vapor_compressibility: Callable[[float, float], float] | None = None


@dataclass(frozen=True, slots=True)
class SaturationState:
    """Solution of Siebers (1999) Eq. (8).

    Attributes
    ----------
    b_ratio : float
        Fuel-to-ambient mass flow ratio for complete vaporization $B$ [-].
    saturation_temperature_k : float
        Mixture temperature at the liquid length $T_s$ [K].
    fuel_partial_pressure_pa : float
        Fuel vapour (saturation) pressure at the liquid length $P_s$ [Pa].
    """

    b_ratio: float
    saturation_temperature_k: float
    fuel_partial_pressure_pa: float


def siebers_saturation_state(
    *,
    ambient_temperature_k: float,
    ambient_pressure_pa: float,
    fuel_temperature_k: float,
    fuel: FuelVaporizationProperties,
    ambient: NASAGasMixture = DRY_AIR,
    ambient_compressibility: Callable[[float, float], float] | None = None,
) -> SaturationState:
    """Solve Siebers (1999) Eq. (8) for $T_s$ and $B$.

    The equation-of-state side of Eq. (8) rises with $T_s$ (the fuel vapour pressure
    rises) and the energy side falls (less enthalpy is left in the ambient gas), so the
    root is unique and found by bracketing (Brent's method). Ambient enthalpy is that of
    the ideal-gas NASA mixture ``ambient``.

    Parameters
    ----------
    ambient_temperature_k, ambient_pressure_pa : float
        Ambient gas temperature $T_a$ [K] and pressure $P_a$ [Pa].
    fuel_temperature_k : float
        Liquid fuel temperature at the orifice exit $T_f$ [K] (injector tip temperature).
    fuel : FuelVaporizationProperties
        Fuel properties.
    ambient : NASAGasMixture, default=DRY_AIR
        Ambient gas.
    ambient_compressibility : Callable[[float, float], float] | None
        $Z_a(T, P)$; ``None`` for an ideal gas.

    Returns
    -------
    SaturationState
    """
    t_a, p_a, t_f = ambient_temperature_k, ambient_pressure_pa, fuel_temperature_k
    if not (t_a > 0.0 and p_a > 0.0 and t_f > 0.0) or fuel.molar_mass_kg_per_mol <= 0.0:
        raise PhysicalBoundsError("Temperatures, pressure, and molar mass must be > 0.")
    if t_f >= t_a:
        raise PhysicalBoundsError("The scaling law needs an ambient gas hotter than the fuel (T_a > T_f).")
    z_a = ambient_compressibility or (lambda _t, _p: 1.0)
    z_f = fuel.vapor_compressibility or (lambda _t, _p: 1.0)
    m_a = ambient.molar_mass_kg_per_mol
    h_a_ref = float(ambient.enthalpy(np.array([t_a]))[0])
    h_liquid = fuel.liquid_enthalpy_j_per_kg(t_f)

    def b_eos(t_s: float) -> float:
        p_s = fuel.saturation_pressure_pa(t_s)
        return z_a(t_s, p_a - p_s) * p_s * fuel.molar_mass_kg_per_mol / (z_f(t_s, p_s) * (p_a - p_s) * m_a)

    def b_energy(t_s: float) -> float:
        h_a = float(ambient.enthalpy(np.array([t_s]))[0])
        return (h_a_ref - h_a) / (fuel.vapor_enthalpy_j_per_kg(t_s) - h_liquid)

    t_lo = max(200.0, 0.5 * t_f)
    if fuel.vapor_enthalpy_j_per_kg(t_lo) <= h_liquid:
        # Below this temperature the vapour holds less enthalpy than the injected liquid;
        # the energy side of Eq. (8) diverges there, so the root lies above it.
        t_zero = brentq(lambda t: fuel.vapor_enthalpy_j_per_kg(t) - h_liquid, t_lo, t_f, xtol=1e-9)
        t_lo = t_zero + 1e-6 * max(1.0, t_zero)
    t_hi = t_a
    if fuel.saturation_pressure_pa(t_a) >= p_a:
        # The fuel would boil at the ambient pressure below T_a: T_s stays below T_boil(P_a).
        t_boil = brentq(lambda t: fuel.saturation_pressure_pa(t) - p_a, t_lo, t_a, xtol=1e-9)
        t_hi = t_boil * (1.0 - 1e-9)

    def residual(t_s: float) -> float:
        return b_eos(t_s) - b_energy(t_s)

    if not (residual(t_lo) < 0.0 < residual(t_hi)):
        raise PhysicalBoundsError("Eq. (8) has no root between the fuel and ambient temperatures.")
    t_s = brentq(residual, t_lo, t_hi, xtol=1e-10, rtol=1e-13)
    return SaturationState(
        b_ratio=b_eos(t_s), saturation_temperature_k=t_s,
        fuel_partial_pressure_pa=fuel.saturation_pressure_pa(t_s),
    )


@dataclass(frozen=True, slots=True)
class LiquidLengthResult:
    """Liquid length from Siebers (1999).

    Attributes
    ----------
    liquid_length_m : float
        Liquid length $L$ [m] (Eq. 18b).
    dimensionless_liquid_length : float
        $\\tilde L = L/x^+$ [-] (Eq. 18a).
    x_plus_m : float
        Length scale $x^+$ [m] (Eq. 12 with $\\tan(\\alpha/2) = a\\tan(\\theta/2)$).
    b_ratio : float
        Mass flow ratio for complete vaporization $B$ [-].
    saturation : SaturationState | None
        Solution of Eq. (8) when $B$ was computed from properties.
    """

    liquid_length_m: float
    dimensionless_liquid_length: float
    x_plus_m: float
    b_ratio: float
    saturation: SaturationState | None = None


def liquid_length_from_b(
    b_ratio: float,
    *,
    nozzle_diameter_m: float,
    rho_fuel_kg_m3: float,
    rho_ambient_kg_m3: float,
    spreading_angle_deg: float,
    ca: float = 1.0,
    a: float = SIEBERS_A,
    b: float = SIEBERS_B,
) -> LiquidLengthResult:
    """Liquid length for a given $B$ (Siebers, 1999, Eq. 18b).

    $$L = \\frac{b}{a}\\sqrt{\\frac{\\rho_f}{\\rho_a}}\\,\\frac{\\sqrt{C_a}\\,d}{\\tan(\\theta/2)}
      \\sqrt{\\left(\\frac{2}{B} + 1\\right)^2 - 1}$$

    ``spreading_angle_deg`` is the measured full angle $\\theta$ of the spray outer
    boundary (for example from :func:`siebers_spreading_angle_deg`).
    """
    if not (nozzle_diameter_m > 0.0) or not (0.0 < ca <= 1.0) or a <= 0.0:
        raise PhysicalBoundsError("Need d > 0, 0 < ca <= 1, and a > 0.")
    if not (rho_fuel_kg_m3 > rho_ambient_kg_m3 > 0.0) or not (0.0 < spreading_angle_deg < 180.0):
        raise PhysicalBoundsError("Need rho_fuel > rho_ambient > 0 and 0 < angle < 180 deg.")
    tan_alpha = a * math.tan(math.radians(0.5 * spreading_angle_deg))
    x_plus = math.sqrt(rho_fuel_kg_m3 / rho_ambient_kg_m3) * math.sqrt(ca) * nozzle_diameter_m / tan_alpha
    l_tilde = float(dimensionless_liquid_length(b_ratio, b))
    return LiquidLengthResult(liquid_length_m=x_plus * l_tilde, dimensionless_liquid_length=l_tilde,
                              x_plus_m=x_plus, b_ratio=float(b_ratio))


def siebers_liquid_length(
    *,
    ambient_temperature_k: float,
    ambient_pressure_pa: float,
    fuel_temperature_k: float,
    fuel: FuelVaporizationProperties,
    rho_fuel_kg_m3: float,
    rho_ambient_kg_m3: float,
    nozzle_diameter_m: float,
    spreading_angle_deg: float,
    ca: float = 1.0,
    ambient: NASAGasMixture = DRY_AIR,
    ambient_compressibility: Callable[[float, float], float] | None = None,
    a: float = SIEBERS_A,
    b: float = SIEBERS_B,
) -> LiquidLengthResult:
    """Liquid length of a diesel spray from the Siebers (1999) scaling law (Eqs. 8, 18b).

    ``rho_fuel_kg_m3`` is the liquid density at the orifice exit and ``rho_ambient_kg_m3``
    the ambient gas density. The liquid length does not depend on the injection
    pressure (Siebers, 1999).
    """
    state = siebers_saturation_state(
        ambient_temperature_k=ambient_temperature_k, ambient_pressure_pa=ambient_pressure_pa,
        fuel_temperature_k=fuel_temperature_k, fuel=fuel, ambient=ambient,
        ambient_compressibility=ambient_compressibility,
    )
    result = liquid_length_from_b(
        state.b_ratio, nozzle_diameter_m=nozzle_diameter_m, rho_fuel_kg_m3=rho_fuel_kg_m3,
        rho_ambient_kg_m3=rho_ambient_kg_m3, spreading_angle_deg=spreading_angle_deg, ca=ca, a=a, b=b,
    )
    return LiquidLengthResult(
        liquid_length_m=result.liquid_length_m, dimensionless_liquid_length=result.dimensionless_liquid_length,
        x_plus_m=result.x_plus_m, b_ratio=result.b_ratio, saturation=state,
    )
