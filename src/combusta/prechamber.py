"""Two-volume analysis of pre-chamber (turbulent jet ignition) engines.

The pre-chamber (index ``pc``, constant volume $V_{pc}$) and the main chamber (``mc``,
volume $V_{mc}(\\theta)$) are treated as two single-zone open systems connected by the
orifices. Pre-chamber jet ignition systems are reviewed by Toulson, Schock and Attard
(2010).

**Orifice flow.** Quasi-steady isentropic flow of an ideal gas through a restriction
with discharge coefficient $C_D$ and total flow area $A$ (Heywood, 2018, App. C). With
upstream state $(p_0, T_0)$ and downstream pressure $p_T$,

$$\\dot m = \\frac{C_D A p_0}{\\sqrt{R T_0}} \\left(\\frac{p_T}{p_0}\\right)^{1/\\gamma}
  \\left\\{\\frac{2\\gamma}{\\gamma - 1}\\left[1 - \\left(\\frac{p_T}{p_0}\\right)^{(\\gamma-1)/\\gamma}\\right]\\right\\}^{1/2}$$

and, for $p_T/p_0 \\le [2/(\\gamma+1)]^{\\gamma/(\\gamma-1)}$ (choked flow),

$$\\dot m = \\frac{C_D A p_0}{\\sqrt{R T_0}}\\,\\gamma^{1/2}
  \\left(\\frac{2}{\\gamma + 1}\\right)^{(\\gamma+1)/(2(\\gamma-1))}.$$

**Energy balance.** For a zone with mass $m$, fixed composition, $u(T)$, and a net
inflow $dm$ carrying specific enthalpy $h_f$ (the upstream zone's enthalpy), the
First Law with $pV = mRT$ gives the apparent heat release

$$dQ = \\frac{V\\,dp}{\\gamma - 1} + \\frac{\\gamma\\,p\\,dV}{\\gamma - 1}
  + \\left(u - c_v T - h_f\\right) dm .$$

It follows from $dU = m c_v\\,dT + u\\,dm$ and $m\\,dT = (V dp + p dV - RT\\,dm)/R$. For
outflow ($h_f = h = u + RT$) the bracket is $-c_p T$; in a rigid adiabatic zone this
reproduces isentropic blowdown, $dp/p = \\gamma\\,dm/m$. The gross heat release adds
the wall heat loss of the zone. Mass exchange is taken from traced zone masses (or
temperatures) when available, otherwise from the orifice model integrated over the
cycle.

**Burned/unburned composition.** With ``burned_mixture`` each zone is an ideal mixture
of unburned charge and complete-combustion products at a common temperature, with
burned mass fraction $y$ and properties blended as in the single-zone analysis
(:func:`combusta.thermo.fuels.blend_burned_unburned`): $R = (1-y)R_u + yR_b$,
$u = (1-y)u_u(T) + y\\,u_b(T)$ with absolute (formation-inclusive) energies. The flow
carries the upstream zone's enthalpy $h_f$ and burned fraction $y_f$. With
$dU = u\\,dm + m c_v\\,dT + m(u_b - u_u)\\,dy$ and
$V dp + p dV = RT\\,dm + mR\\,dT + mT(R_b - R_u)\\,dy$, the First Law of the open zone,
$dU = -p\\,dV + h_f\\,dm - \\delta Q_{ht}$, becomes

$$\\underbrace{\\frac{V\\,dp}{\\gamma - 1} + \\frac{\\gamma\\,p\\,dV}{\\gamma - 1}
  + \\left(u - c_v T - h_f\\right) dm + \\delta Q_{ht}}_{L} = m D\\,dy, \\qquad
  D = u_u(T) - u_b(T) + c_v T \\frac{R_b - R_u}{R},$$

with $\\gamma$, $c_v$, $u$ and $R$ blended at the zone's $y$ ($D$ is the quantity of
:func:`combusta.thermo.heat_release.composition_change_factor`). The burned mass
changes by inflow and by combustion, $m\\,dy = (y_f - y)\\,dm + m\\,d\\xi$, where $y_f = y$
for outflow and $d\\xi$ is the mass fraction converted from unburned to burned. The
chemical heat release at the reference temperature $T_0 = 298.15$ K,
$dQ_{ch} = m\\,\\Delta h_c\\,d\\xi$ with $\\Delta h_c = h_u(T_0) - h_b(T_0)$, is therefore

$$dQ_{ch} = \\frac{\\Delta h_c}{D}\\,L - \\Delta h_c\\,(y_f - y)\\,dm .$$

The second term removes the energy that burned gas carried by the jet brings into the
receiving zone; without it the main chamber would be credited with heat released in
the pre-chamber. $y$ follows from $dy = L/(mD)$, integrated from $y = 0$ in both zones
at the first crank angle; since $L$ and $D$ depend on $y$ (and, without mass traces,
so do the zone masses), the profiles are found by fixed-point iteration as in the
single-zone analysis. The relations follow from the First Law and the ideal-gas law
(derived for Combusta, the open-zone extension of
:func:`~combusta.thermo.heat_release.composition_change_factor`).

Assumptions: each zone has a uniform state; both zones share one unburned charge (a
passive or homogeneously fuelled pre-chamber), and residual gas present at the first
crank angle is counted as part of that charge; the orifice flow is quasi-steady.
Without ``burned_mixture`` each zone keeps the frozen unburned-charge gas model of
earlier versions, and the gas entering a zone takes on that zone's gas model; with
hydrogen this biases the absolute heat release (see docs/theory.md, Section 3), while timing
quantities are less sensitive.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Callable
from dataclasses import dataclass
import math
from typing import Final, Literal, TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import cumulative_trapezoid, solve_ivp, trapezoid
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar

from combusta.exceptions import PhysicalBoundsError
from combusta.signal.filtering import compute_derivative
from combusta.thermo.fuels import blend_burned_unburned
from combusta.thermo.heat_release import REFERENCE_TEMPERATURE_K, extract_burn_fractions
from combusta.thermo.nasa_polynomials import NASAGasMixture, _ScalarNasa

FloatArray: TypeAlias = NDArray[np.float64]
MassSource: TypeAlias = Literal["trace", "orifice"]


def critical_pressure_ratio(gamma: ArrayLike) -> FloatArray:
    """Critical downstream-to-upstream pressure ratio $[2/(\\gamma+1)]^{\\gamma/(\\gamma-1)}$ [-]."""
    g = np.asarray(gamma, dtype=np.float64)
    return np.asarray((2.0 / (g + 1.0)) ** (g / (g - 1.0)), dtype=np.float64)


def orifice_mass_flow(
    p_upstream_pa: ArrayLike,
    t_upstream_k: ArrayLike,
    p_downstream_pa: ArrayLike,
    *,
    gamma: ArrayLike,
    r_specific: float,
    flow_area_m2: float,
    discharge_coefficient: float,
) -> FloatArray:
    """Quasi-steady isentropic mass flow through a restriction [kg/s] (Heywood, 2018, App. C).

    Requires $p_\\mathrm{downstream} \\le p_\\mathrm{upstream}$; the flow is choked when the
    pressure ratio is at or below :func:`critical_pressure_ratio`.
    """
    p0 = np.asarray(p_upstream_pa, dtype=np.float64)
    t0 = np.asarray(t_upstream_k, dtype=np.float64)
    pt = np.asarray(p_downstream_pa, dtype=np.float64)
    g = np.asarray(gamma, dtype=np.float64)
    if np.any(p0 <= 0.0) or np.any(t0 <= 0.0) or np.any(pt <= 0.0):
        raise PhysicalBoundsError("Pressures and temperature must be > 0.")
    if np.any(pt > p0 * (1.0 + 1e-12)):
        raise ValueError("Downstream pressure exceeds upstream pressure; swap the states.")
    if np.any(g <= 1.0) or r_specific <= 0.0 or flow_area_m2 <= 0.0 or discharge_coefficient <= 0.0:
        raise PhysicalBoundsError("gamma > 1, R > 0, area > 0, and C_D > 0 are required.")
    prefactor = discharge_coefficient * flow_area_m2 * p0 / np.sqrt(r_specific * t0)
    return np.asarray(prefactor * _flow_function(np.minimum(pt / p0, 1.0), g), dtype=np.float64)


@dataclass(frozen=True, slots=True)
class PreChamberGeometry:
    """Pre-chamber volume and orifices.

    Parameters
    ----------
    volume_m3 : float
        Pre-chamber volume $V_{pc}$ [m^3], including the orifices.
    orifice_count : int
        Number of orifices.
    orifice_diameter_m : float
        Orifice diameter [m].
    discharge_coefficient : float
        Discharge coefficient $C_D$ [-] of one orifice, in (0, 1]. It depends on the
        orifice geometry and flow direction and should come from measurement, CFD, or
        :func:`estimate_discharge_coefficient`; Combusta provides no default.
    """

    volume_m3: float
    orifice_count: int
    orifice_diameter_m: float
    discharge_coefficient: float

    def __post_init__(self) -> None:
        if not (self.volume_m3 > 0.0 and self.orifice_diameter_m > 0.0):
            raise PhysicalBoundsError("Pre-chamber volume and orifice diameter must be > 0.")
        if self.orifice_count < 1:
            raise PhysicalBoundsError("orifice_count must be >= 1.")
        if not 0.0 < self.discharge_coefficient <= 1.0:
            raise PhysicalBoundsError("discharge_coefficient must lie in (0, 1].")

    @property
    def flow_area_m2(self) -> float:
        """Total geometric orifice area $A = n \\pi d^2 / 4$ [m^2]."""
        return self.orifice_count * math.pi * self.orifice_diameter_m**2 / 4.0


def transfer_rate(
    p_pc: ArrayLike,
    t_pc: ArrayLike,
    p_mc: ArrayLike,
    t_mc: ArrayLike,
    *,
    mixture_pc: NASAGasMixture,
    mixture_mc: NASAGasMixture,
    geometry: PreChamberGeometry,
    rpm: float,
    discharge_coefficient: float | None = None,
) -> FloatArray:
    """Orifice mass transfer per crank angle [kg/deg], positive from pre-chamber to main chamber.

    The upstream zone is the one with the higher pressure; its temperature, $\\gamma(T)$,
    and gas constant enter :func:`orifice_mass_flow`. $d\\theta/dt = 6N$ deg/s.
    """
    p_a, t_a = np.asarray(p_pc, dtype=np.float64), np.asarray(t_pc, dtype=np.float64)
    p_b, t_b = np.asarray(p_mc, dtype=np.float64), np.asarray(t_mc, dtype=np.float64)
    cd = geometry.discharge_coefficient if discharge_coefficient is None else discharge_coefficient
    return _transfer(
        p_a, t_a, p_b, t_b,
        gamma_pc=mixture_pc.gamma(t_a), gamma_mc=mixture_mc.gamma(t_b),
        r_pc=mixture_pc.specific_gas_constant, r_mc=mixture_mc.specific_gas_constant,
        area_cd=cd * geometry.flow_area_m2, rpm=rpm,
    )


def _transfer(
    p_pc: FloatArray,
    t_pc: FloatArray,
    p_mc: FloatArray,
    t_mc: FloatArray,
    *,
    gamma_pc: FloatArray,
    gamma_mc: FloatArray,
    r_pc: FloatArray | float,
    r_mc: FloatArray | float,
    area_cd: float,
    rpm: float,
) -> FloatArray:
    """:func:`transfer_rate` with the zone properties given as arrays [kg/deg]."""
    out_pc = p_pc >= p_mc
    p_up = np.where(out_pc, p_pc, p_mc)
    p_dn = np.where(out_pc, p_mc, p_pc)
    t_up = np.where(out_pc, t_pc, t_mc)
    gamma = np.where(out_pc, gamma_pc, gamma_mc)
    r_up = np.where(out_pc, r_pc, r_mc)
    mdot = area_cd * p_up / np.sqrt(r_up * t_up) * _flow_function(np.minimum(p_dn / p_up, 1.0), gamma)
    return np.asarray(np.where(out_pc, mdot, -mdot) / (6.0 * rpm), dtype=np.float64)


def _flow_function(ratio: FloatArray, gamma: FloatArray) -> FloatArray:
    """Dimensionless isentropic flow function $\\dot m \\sqrt{RT_0} / (C_D A p_0)$."""
    r = np.maximum(ratio, critical_pressure_ratio(gamma))
    return np.asarray(
        r ** (1.0 / gamma) * np.sqrt(np.maximum(2.0 * gamma / (gamma - 1.0) * (1.0 - r ** ((gamma - 1.0) / gamma)), 0.0)),
        dtype=np.float64,
    )


@dataclass(frozen=True, slots=True)
class _ZoneProperties:
    """Gas properties of a zone on the crank-angle grid."""

    r: FloatArray
    gamma: FloatArray
    cv: FloatArray
    u: FloatArray
    h: FloatArray


@dataclass(frozen=True, slots=True)
class _ZoneGas:
    """Unburned charge, optionally blended with burned gas at burned mass fraction ``y``."""

    unburned: NASAGasMixture
    burned: NASAGasMixture | None = None

    def r(self, y: FloatArray) -> FloatArray:
        r_u = self.unburned.specific_gas_constant
        if self.burned is None:
            return np.full_like(y, r_u)
        return np.asarray((1.0 - y) * r_u + y * self.burned.specific_gas_constant, dtype=np.float64)

    def properties(self, t: FloatArray, y: FloatArray) -> _ZoneProperties:
        gas_u = self.unburned
        if self.burned is None:
            return _ZoneProperties(r=np.full_like(t, gas_u.specific_gas_constant), gamma=gas_u.gamma(t),
                                   cv=gas_u.cv(t), u=gas_u.internal_energy(t), h=gas_u.enthalpy(t))
        blend = blend_burned_unburned(t, y, gas_u, self.burned)
        u = (1.0 - y) * gas_u.internal_energy(t) + y * self.burned.internal_energy(t)
        r = blend.r_specific_j_per_kg_k
        return _ZoneProperties(r=r, gamma=blend.gamma, cv=blend.cv_j_per_kg_k, u=np.asarray(u, dtype=np.float64),
                               h=np.asarray(u + r * t, dtype=np.float64))

    def composition_derivative(self, t: FloatArray, props: _ZoneProperties) -> FloatArray:
        """$D = u_u - u_b + c_v T (R_b - R_u) / R$ [J/kg] (module docstring)."""
        assert self.burned is not None
        gas_u, gas_b = self.unburned, self.burned
        d = (gas_u.internal_energy(t) - gas_b.internal_energy(t)
             + props.cv * t * (gas_b.specific_gas_constant - gas_u.specific_gas_constant) / props.r)
        if np.any(d <= 0.0):
            raise PhysicalBoundsError("Composition term D(T, y) <= 0: the burned gas releases no energy.")
        return np.asarray(d, dtype=np.float64)

    def heat_of_combustion(self) -> float:
        """$\\Delta h_c = h_u(T_0) - h_b(T_0)$ per unit mass of charge [J/kg]."""
        assert self.burned is not None
        t0 = np.array([REFERENCE_TEMPERATURE_K])
        dh = float((self.unburned.enthalpy(t0) - self.burned.enthalpy(t0))[0])
        if dh <= 0.0:
            raise PhysicalBoundsError("Unburned and burned mixtures give no heat of combustion.")
        return dh


def _apparent(
    pressure_pa: FloatArray,
    dp_dtheta: FloatArray,
    volume_m3: FloatArray,
    dv_dtheta: FloatArray,
    temperature_k: FloatArray,
    inflow_kg_per_deg: FloatArray,
    inflow_enthalpy_j_per_kg: FloatArray,
    props: _ZoneProperties,
) -> FloatArray:
    gamma = props.gamma
    return np.asarray(
        volume_m3 * dp_dtheta / (gamma - 1.0)
        + gamma * pressure_pa * dv_dtheta / (gamma - 1.0)
        + (props.u - props.cv * temperature_k - inflow_enthalpy_j_per_kg) * inflow_kg_per_deg,
        dtype=np.float64,
    )


def zone_apparent_heat_release(
    pressure_pa: FloatArray,
    dp_dtheta: FloatArray,
    volume_m3: FloatArray,
    dv_dtheta: FloatArray,
    temperature_k: FloatArray,
    inflow_kg_per_deg: FloatArray,
    inflow_enthalpy_j_per_kg: FloatArray,
    mixture: NASAGasMixture,
) -> FloatArray:
    """Apparent heat-release rate of an open single zone of fixed composition [J/deg] (module docstring)."""
    props = _ZoneGas(mixture).properties(np.asarray(temperature_k, dtype=np.float64), np.zeros_like(temperature_k))
    return _apparent(pressure_pa, dp_dtheta, volume_m3, dv_dtheta, temperature_k, inflow_kg_per_deg,
                     inflow_enthalpy_j_per_kg, props)


@dataclass(frozen=True, slots=True)
class PreChamberResult:
    """Two-volume pre-chamber analysis on a crank-angle grid (SI units).

    Attributes
    ----------
    crank_angle_deg : NDArray[np.float64]
        Crank angle [deg ATDC].
    pressure_difference_pa : NDArray[np.float64]
        $\\Delta p = p_{pc} - p_{mc}$ [Pa].
    transfer_rate_kg_per_deg : NDArray[np.float64]
        Mass transfer from pre-chamber to main chamber [kg/deg] used in the energy
        balance (from the mass trace or the orifice model, see ``mass_source``).
    model_transfer_rate_kg_per_deg : NDArray[np.float64]
        Orifice-model transfer with the geometry's $C_D$ [kg/deg].
    choked : NDArray[np.bool_]
        Orifice flow choked according to the critical pressure ratio.
    pre_chamber_mass_kg, main_chamber_mass_kg : NDArray[np.float64]
        Zone masses [kg].
    pre_chamber_temperature_k, main_chamber_temperature_k : NDArray[np.float64]
        Zone temperatures [K].
    dq_pc_gross_j_per_deg, dq_mc_gross_j_per_deg : NDArray[np.float64]
        Gross heat-release rates of the zones [J/deg]. With burned/unburned composition
        this is the chemical heat release at 298.15 K, comparable with $m_f Q_{LHV}$.
    dq_pc_apparent_j_per_deg, dq_mc_apparent_j_per_deg : NDArray[np.float64]
        Apparent (net) heat-release rates [J/deg]: gross minus wall heat loss.
    mass_source : {"trace", "orifice"}
        Origin of the mass exchange.
    discharge_coefficient : float
        $C_D$ used for ``model_transfer_rate_kg_per_deg`` [-].
    pre_chamber_burned_fraction, main_chamber_burned_fraction : NDArray[np.float64] | None
        Burned mass fraction $y$ of each zone [-]; ``None`` with frozen composition.
    property_iterations : int
        Fixed-point iterations for the composition-dependent properties (0 when frozen).
    pre_chamber_fuel_fraction, main_chamber_fuel_fraction : NDArray[np.float64] | None
        Mass fraction of the fuel that was injected into the pre-chamber, burned or not [-];
        ``None`` without a separate fuel supply.
    pre_chamber_lambda, main_chamber_lambda : NDArray[np.float64] | None
        Air-excess ratio of each zone from its fuel and air, burned or not [-]; ``None``
        without a separate fuel supply.
    """

    crank_angle_deg: FloatArray
    pressure_difference_pa: FloatArray
    transfer_rate_kg_per_deg: FloatArray
    model_transfer_rate_kg_per_deg: FloatArray
    choked: NDArray[np.bool_]
    pre_chamber_mass_kg: FloatArray
    main_chamber_mass_kg: FloatArray
    pre_chamber_temperature_k: FloatArray
    main_chamber_temperature_k: FloatArray
    dq_pc_apparent_j_per_deg: FloatArray
    dq_mc_apparent_j_per_deg: FloatArray
    dq_pc_gross_j_per_deg: FloatArray
    dq_mc_gross_j_per_deg: FloatArray
    mass_source: MassSource
    discharge_coefficient: float
    pre_chamber_burned_fraction: FloatArray | None = None
    main_chamber_burned_fraction: FloatArray | None = None
    property_iterations: int = 0
    pre_chamber_fuel_fraction: FloatArray | None = None
    main_chamber_fuel_fraction: FloatArray | None = None
    pre_chamber_lambda: FloatArray | None = None
    main_chamber_lambda: FloatArray | None = None


PRE_CHAMBER_WINDOW_DEG: Final[tuple[float, float]] = (-40.0, 90.0)
"""Default analysis window of the two-volume analysis [deg ATDC]."""

MAX_WALL_LOSS_FRACTION: Final[float] = 0.9
"""Largest accepted :attr:`PreChamberWallLoss.fraction` [-]."""

MAX_WALL_LOSS_ITERATIONS: Final[int] = 50
"""Limit of the iterations in :func:`solve_wall_losses`."""

WALL_LOSS_TOLERANCE: Final[float] = 1e-6
"""Largest change of a cumulative wall heat loss at convergence, relative to the heat release of both volumes [-]."""

WallLossModel: TypeAlias = "Callable[[PreChamberResult], FloatArray]"
"""Wall heat loss of one volume [J/deg] as a function of the analysis result."""


@dataclass(frozen=True, slots=True)
class PreChamberWallLoss:
    """Prescribed wall heat loss of the pre-chamber.

    The Woschni and Hohenberg correlations take the gas velocity from the piston speed, which does
    not describe a small volume filled by jets. The size of the loss is therefore an input: the
    loss over ``window_deg`` is ``fraction`` times the gross heat release of the pre-chamber over
    this window. Its course follows the gas state,

    $$\\frac{dQ_w}{d\\theta} \\propto p^{0.8}\\,T^{-0.53}\\,(T - T_w),$$

    with the exponents that Woschni (1967) uses for cylinders and Macián et al. (2021, Eq. 14, after
    Bardis et al., 2018) for pre-chambers. The gas velocity in these correlations is taken as
    constant, because their pre-chamber form needs a turbulence model and constants fitted to the
    engine.

    Attributes
    ----------
    fraction : float
        Wall heat loss divided by the gross heat release of the pre-chamber [-], in [0, 0.9].
    wall_temperature_k : float
        Mean wall temperature of the pre-chamber [K].
    window_deg : tuple[float, float]
        Crank angles between which the fraction is defined [deg ATDC].
    """

    fraction: float
    wall_temperature_k: float
    window_deg: tuple[float, float] = PRE_CHAMBER_WINDOW_DEG

    def __post_init__(self) -> None:
        if not (math.isfinite(self.fraction) and 0.0 <= self.fraction <= MAX_WALL_LOSS_FRACTION):
            raise PhysicalBoundsError(f"The wall-loss fraction must lie in [0, {MAX_WALL_LOSS_FRACTION:g}], got {self.fraction}.")
        if not (math.isfinite(self.wall_temperature_k) and self.wall_temperature_k > 0.0):
            raise PhysicalBoundsError("The wall temperature of the pre-chamber must be finite and > 0 K.")
        if not self.window_deg[0] < self.window_deg[1]:
            raise ValueError("window_deg must be (start, end) with start < end.")

    def loss_rate(self, result: PreChamberResult, pressure_pa: FloatArray) -> FloatArray:
        """Wall heat-loss rate [J/deg] for the temperature and the heat release of ``result``.

        With the loss $Q_w$ that ``result`` contains, the heat release without loss is close to
        $Q - Q_w$, so the new loss is $\\varphi\\,(Q - Q_w)/(1 - \\varphi)$. This equals $\\varphi Q$ once
        both agree, and converges faster than $\\varphi Q$ itself.
        """
        theta, t = result.crank_angle_deg, result.pre_chamber_temperature_k
        shape = np.asarray(pressure_pa**0.8 * t**-0.53 * (t - self.wall_temperature_k), dtype=np.float64)
        win = (theta >= self.window_deg[0]) & (theta <= self.window_deg[1])
        if int(np.count_nonzero(win)) < 2:
            raise ValueError("The window of the pre-chamber wall loss does not overlap the trace.")
        area = float(trapezoid(shape[win], theta[win]))
        if area <= 0.0:
            raise PhysicalBoundsError("The pre-chamber gas is on average colder than the stated wall; a loss to it is not possible.")
        without = float(trapezoid(result.dq_pc_apparent_j_per_deg[win], theta[win]))
        return np.asarray(max(without, 0.0) * self.fraction / (1.0 - self.fraction) / area * shape, dtype=np.float64)


def solve_wall_losses(
    analyze: Callable[[FloatArray | None, FloatArray | None], PreChamberResult],
    *,
    pre_chamber: WallLossModel | None = None,
    main_chamber: WallLossModel | None = None,
) -> PreChamberResult:
    """Two-volume analysis with wall heat losses that depend on its own result.

    ``analyze(loss_pc, loss_mc)`` runs the analysis with the given loss traces [J/deg]; ``None``
    stands for no loss. The losses are evaluated from the zone temperatures and the heat release of
    the last result until the cumulative losses change by less than :data:`WALL_LOSS_TOLERANCE` of the
    heat release (fixed-point iteration, as for the correlations of the single-zone analysis).

    Raises
    ------
    PhysicalBoundsError
        If the losses do not converge.
    """
    result = analyze(None, None)
    if pre_chamber is None and main_chamber is None:
        return result
    theta = result.crank_angle_deg
    last = [np.zeros_like(theta), np.zeros_like(theta)]
    for _ in range(MAX_WALL_LOSS_ITERATIONS):
        new = [zero if model is None else model(result) for model, zero in ((pre_chamber, last[0]), (main_chamber, last[1]))]
        change = max(float(np.max(np.abs(cumulative_trapezoid(n - o, theta)))) for n, o in zip(new, last))
        scale = float(trapezoid(np.abs(result.dq_pc_gross_j_per_deg + result.dq_mc_gross_j_per_deg), theta))
        if change <= WALL_LOSS_TOLERANCE * scale:
            return result
        last = new
        result = analyze(None if pre_chamber is None else new[0], None if main_chamber is None else new[1])
    raise PhysicalBoundsError(f"The wall heat losses did not converge within {MAX_WALL_LOSS_ITERATIONS} iterations.")


def _as_trace(values: ArrayLike, shape: tuple[int, ...], name: str, *, positive: bool) -> FloatArray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.shape != shape:
        raise ValueError(f"{name} must match the crank-angle grid {shape}.")
    if not np.all(np.isfinite(arr)) or (positive and np.any(arr <= 0.0)):
        raise PhysicalBoundsError(f"{name} must be finite" + (" and > 0." if positive else "."))
    return arr


class _ScalarSpline:
    """Plain-float evaluation of a cubic spline (same values as ``CubicSpline``)."""

    def __init__(self, x: FloatArray, y: FloatArray) -> None:
        self.x: list[float] = x.tolist()
        self.c: list[list[float]] = np.asarray(CubicSpline(x, y).c).T.tolist()
        self.last = len(self.x) - 2

    def __call__(self, x: float) -> float:
        i = min(max(bisect_right(self.x, x) - 1, 0), self.last)
        d = x - self.x[i]
        c3, c2, c1, c0 = self.c[i]
        return ((c3 * d + c2) * d + c1) * d + c0


class _ScalarLinear:
    """Plain-float linear interpolation inside the grid (same values as ``numpy.interp``)."""

    def __init__(self, x: FloatArray, y: FloatArray) -> None:
        self.x: list[float] = x.tolist()
        self.y: list[float] = y.tolist()
        self.last = len(self.x) - 2

    def __call__(self, x: float) -> float:
        i = min(max(bisect_right(self.x, x) - 1, 0), self.last)
        return self.y[i] + (self.y[i + 1] - self.y[i]) * (x - self.x[i]) / (self.x[i + 1] - self.x[i])


class _ScalarZoneGas:
    """Plain-float counterpart of :class:`_ZoneGas`: gas constant, gamma, and temperature."""

    def __init__(self, gas: _ZoneGas) -> None:
        self.unburned = _ScalarNasa(gas.unburned)
        self.burned = None if gas.burned is None else _ScalarNasa(gas.burned)

    def state(self, y: float, pv_per_mass: float) -> tuple[float, float, float]:
        """$(R, \\gamma, T)$ at burned fraction ``y`` and $pV/m = RT$."""
        gas_u, gas_b = self.unburned, self.burned
        if gas_b is None:
            t = pv_per_mass / gas_u.r
            return gas_u.r, gas_u.gamma(t), t
        r = (1.0 - y) * gas_u.r + y * gas_b.r
        t = pv_per_mass / r
        cp = (1.0 - y) * gas_u.cp(t) + y * gas_b.cp(t)
        return r, cp / (cp - r), t


def _scalar_flow_function(ratio: float, gamma: float) -> float:
    """Plain-float :func:`_flow_function`."""
    r = max(ratio, (2.0 / (gamma + 1.0)) ** (gamma / (gamma - 1.0)))
    head = 2.0 * gamma / (gamma - 1.0) * (1.0 - r ** ((gamma - 1.0) / gamma))
    return r ** (1.0 / gamma) * math.sqrt(max(head, 0.0))


def _integrate_pc_mass(
    theta: FloatArray,
    p_pc: FloatArray,
    p_mc: FloatArray,
    v_mc: FloatArray,
    geometry: PreChamberGeometry,
    rpm: float,
    gas_pc: _ZoneGas,
    gas_mc: _ZoneGas,
    y_pc: FloatArray,
    y_mc: FloatArray,
    trapped_mass_kg: float,
) -> FloatArray:
    """Integrate the pre-chamber mass with the orifice model from a uniform initial temperature.

    The gas constant and $\\gamma$ of each zone follow its burned fraction, interpolated
    linearly in crank angle.
    """
    r_pc0, r_mc0 = float(gas_pc.r(y_pc[:1])[0]), float(gas_mc.r(y_mc[:1])[0])
    # Uniform initial temperature: m_i = p_i V_i / (R_i T0) with m_pc + m_mc = m_total.
    t0 = (p_pc[0] * geometry.volume_m3 / r_pc0 + p_mc[0] * v_mc[0] / r_mc0) / trapped_mass_kg
    m_pc0 = p_pc[0] * geometry.volume_m3 / (r_pc0 * t0)
    s_pc, s_mc, s_v = _ScalarSpline(theta, p_pc), _ScalarSpline(theta, p_mc), _ScalarSpline(theta, v_mc)
    b_pc, b_mc = _ScalarLinear(theta, y_pc), _ScalarLinear(theta, y_mc)
    zone_pc, zone_mc = _ScalarZoneGas(gas_pc), _ScalarZoneGas(gas_mc)
    area_cd = geometry.discharge_coefficient * geometry.flow_area_m2 / (6.0 * rpm)
    v_pc = geometry.volume_m3

    # Plain floats: the solver calls this up to 1e5 times for noisy pressure traces.
    def rhs(th: float, y: FloatArray) -> list[float]:
        m_pc = float(y[0])
        m_mc = trapped_mass_kg - m_pc
        if m_pc <= 0.0 or m_mc <= 0.0:
            raise PhysicalBoundsError("The orifice integration produced a non-positive zone mass.")
        pp, pm = s_pc(th), s_mc(th)
        if pp >= pm:
            r, gamma, t = zone_pc.state(b_pc(th), pp * v_pc / m_pc)
            return [-area_cd * pp / math.sqrt(r * t) * _scalar_flow_function(pm / pp, gamma)]
        r, gamma, t = zone_mc.state(b_mc(th), pm * s_v(th) / m_mc)
        return [area_cd * pm / math.sqrt(r * t) * _scalar_flow_function(pp / pm, gamma)]

    try:
        sol = solve_ivp(rhs, (float(theta[0]), float(theta[-1])), [m_pc0], t_eval=theta,
                        method="LSODA", rtol=1e-9, atol=1e-14)
    except PhysicalBoundsError as exc:
        raise PhysicalBoundsError(
            f"The orifice model gives a non-physical pre-chamber state ({exc}) The mass exchange follows the "
            "small pressure difference across the orifices, so an offset between the two pressure traces of a "
            "few hundred pascals can cause this. Give both traces the same pressure reference, or supply zone "
            "temperatures or masses."
        ) from exc
    if not sol.success:
        raise PhysicalBoundsError(f"Orifice mass integration failed: {sol.message}")
    return np.asarray(sol.y[0], dtype=np.float64)


def analyze_pre_chamber(
    crank_angle_deg: ArrayLike,
    pre_chamber_pressure_pa: ArrayLike,
    main_chamber_pressure_pa: ArrayLike,
    main_chamber_volume_m3: ArrayLike,
    geometry: PreChamberGeometry,
    *,
    rpm: float,
    mixture_pc: NASAGasMixture,
    mixture_mc: NASAGasMixture,
    burned_mixture: NASAGasMixture | None = None,
    pre_chamber_mass_kg: ArrayLike | None = None,
    main_chamber_mass_kg: ArrayLike | None = None,
    pre_chamber_temperature_k: ArrayLike | None = None,
    main_chamber_temperature_k: ArrayLike | None = None,
    trapped_mass_kg: float | None = None,
    wall_heat_loss_pc_j_per_deg: ArrayLike | None = None,
    wall_heat_loss_mc_j_per_deg: ArrayLike | None = None,
    main_chamber_dv_dtheta_m3_per_deg: ArrayLike | None = None,
    max_property_iterations: int = 50,
    property_tolerance: float = 1e-6,
) -> PreChamberResult:
    """Heat release of pre-chamber and main chamber with orifice mass exchange.

    Zone masses are taken, in this order of preference, from

    1. ``pre_chamber_mass_kg`` and ``main_chamber_mass_kg`` traces;
    2. zone temperature traces, via $m = pV/(RT)$;
    3. the orifice model integrated from a uniform initial temperature, which needs
       ``trapped_mass_kg`` (total mass of both zones).

    Wall heat losses [J/deg] are positive when heat leaves the gas.

    Parameters
    ----------
    mixture_pc, mixture_mc : NASAGasMixture
        Unburned charge of each zone. With ``burned_mixture`` both must be the same
        mixture (one charge for both volumes).
    burned_mixture : NASAGasMixture | None, optional
        Complete-combustion products of the charge (e.g. from ``make_product_mixture``).
        When given, each zone tracks its burned mass fraction, the properties are
        blended by it, burned gas carried by the jet is accounted for, and the gross
        heat release is the chemical heat release at 298.15 K (module docstring).
        ``None`` keeps the frozen unburned-charge model in both zones.
    max_property_iterations : int, default=50
        Maximum fixed-point iterations for the burned fractions.
    property_tolerance : float, default=1e-6
        Convergence threshold on $\\max|\\Delta y|$ over both zones [-].

    Raises
    ------
    ValueError
        Missing or inconsistent inputs.
    PhysicalBoundsError
        Non-physical inputs, a failed mass integration, or burned fractions that do not
        converge.
    """
    theta = np.asarray(crank_angle_deg, dtype=np.float64)
    if theta.ndim != 1 or theta.size < 5 or np.any(np.diff(theta) <= 0.0):
        raise ValueError("crank_angle_deg must be strictly increasing with at least 5 samples.")
    if not (np.isfinite(rpm) and rpm > 0.0):
        raise PhysicalBoundsError("rpm must be finite and > 0.")
    if burned_mixture is not None:
        if mixture_pc != mixture_mc:
            raise ValueError(
                "Burned/unburned composition needs one unburned charge for both volumes "
                "(mixture_pc == mixture_mc); use analyze_fuelled_pre_chamber for a pre-chamber with its own fuel supply."
            )
        if max_property_iterations < 1 or not property_tolerance > 0.0:
            raise ValueError("max_property_iterations must be >= 1 and property_tolerance > 0.")
    shape = theta.shape
    p_pc = _as_trace(pre_chamber_pressure_pa, shape, "pre_chamber_pressure_pa", positive=True)
    p_mc = _as_trace(main_chamber_pressure_pa, shape, "main_chamber_pressure_pa", positive=True)
    v_mc = _as_trace(main_chamber_volume_m3, shape, "main_chamber_volume_m3", positive=True)
    v_pc = geometry.volume_m3
    gas_pc, gas_mc = _ZoneGas(mixture_pc, burned_mixture), _ZoneGas(mixture_mc, burned_mixture)

    source: MassSource
    m_pc_in = m_mc_in = t_pc_in = t_mc_in = None
    if pre_chamber_mass_kg is not None and main_chamber_mass_kg is not None:
        m_pc_in = _as_trace(pre_chamber_mass_kg, shape, "pre_chamber_mass_kg", positive=True)
        m_mc_in = _as_trace(main_chamber_mass_kg, shape, "main_chamber_mass_kg", positive=True)
        source = "trace"
    elif pre_chamber_temperature_k is not None and main_chamber_temperature_k is not None:
        t_pc_in = _as_trace(pre_chamber_temperature_k, shape, "pre_chamber_temperature_k", positive=True)
        t_mc_in = _as_trace(main_chamber_temperature_k, shape, "main_chamber_temperature_k", positive=True)
        source = "trace"
    elif trapped_mass_kg is not None:
        if not (np.isfinite(trapped_mass_kg) and trapped_mass_kg > 0.0):
            raise PhysicalBoundsError("trapped_mass_kg must be finite and > 0.")
        source = "orifice"
    else:
        raise ValueError(
            "Provide zone mass traces, zone temperature traces, or trapped_mass_kg for the orifice model."
        )

    dp_pc = compute_derivative(theta, p_pc)
    dp_mc = compute_derivative(theta, p_mc)
    dv_mc = (
        compute_derivative(theta, v_mc)
        if main_chamber_dv_dtheta_m3_per_deg is None
        else _as_trace(main_chamber_dv_dtheta_m3_per_deg, shape, "main_chamber_dv_dtheta_m3_per_deg", positive=False)
    )
    zeros = np.zeros_like(theta)
    v_pc_arr = np.full_like(theta, v_pc)
    q_w_pc = zeros if wall_heat_loss_pc_j_per_deg is None else _as_trace(
        wall_heat_loss_pc_j_per_deg, shape, "wall_heat_loss_pc_j_per_deg", positive=False)
    q_w_mc = zeros if wall_heat_loss_mc_j_per_deg is None else _as_trace(
        wall_heat_loss_mc_j_per_deg, shape, "wall_heat_loss_mc_j_per_deg", positive=False)

    def evaluate(y_pc: FloatArray, y_mc: FloatArray) -> _TwoZoneState:
        r_pc, r_mc = gas_pc.r(y_pc), gas_mc.r(y_mc)
        if m_pc_in is not None and m_mc_in is not None:
            m_pc, m_mc = m_pc_in, m_mc_in
        elif t_pc_in is not None and t_mc_in is not None:
            m_pc, m_mc = p_pc * v_pc / (r_pc * t_pc_in), p_mc * v_mc / (r_mc * t_mc_in)
        else:
            assert trapped_mass_kg is not None
            m_pc = _integrate_pc_mass(theta, p_pc, p_mc, v_mc, geometry, rpm, gas_pc, gas_mc, y_pc, y_mc,
                                      trapped_mass_kg)
            m_mc = trapped_mass_kg - m_pc
        t_pc = p_pc * v_pc / (m_pc * r_pc)
        t_mc = p_mc * v_mc / (m_mc * r_mc)
        props_pc, props_mc = gas_pc.properties(t_pc, y_pc), gas_mc.properties(t_mc, y_mc)
        model_x = _transfer(p_pc, t_pc, p_mc, t_mc, gamma_pc=props_pc.gamma, gamma_mc=props_mc.gamma,
                            r_pc=props_pc.r, r_mc=props_mc.r,
                            area_cd=geometry.discharge_coefficient * geometry.flow_area_m2, rpm=rpm)
        x = model_x if source == "orifice" else -compute_derivative(theta, m_pc)
        # Enthalpy and burned fraction carried by the flow: those of the zone it leaves.
        outflow_pc = x >= 0.0
        h_flow = np.where(outflow_pc, props_pc.h, props_mc.h)
        y_flow = np.where(outflow_pc, y_pc, y_mc)
        app_pc = _apparent(p_pc, dp_pc, v_pc_arr, zeros, t_pc, -x, h_flow, props_pc)
        app_mc = _apparent(p_mc, dp_mc, v_mc, dv_mc, t_mc, x, h_flow, props_mc)
        return _TwoZoneState(m_pc=np.asarray(m_pc, dtype=np.float64), m_mc=np.asarray(m_mc, dtype=np.float64),
                             t_pc=t_pc, t_mc=t_mc, props_pc=props_pc, props_mc=props_mc, x=np.asarray(x),
                             model_x=model_x, y_flow=y_flow, apparent_pc=app_pc, apparent_mc=app_mc)

    y_pc = y_mc = None
    iterations = 0
    if burned_mixture is None:
        state = evaluate(zeros, zeros)
        dq_pc_gross = state.apparent_pc + q_w_pc
        dq_mc_gross = state.apparent_mc + q_w_mc
    else:
        y_pc, y_mc = zeros.copy(), zeros.copy()
        change = math.inf
        while True:
            iterations += 1
            state = evaluate(y_pc, y_mc)
            d_pc = gas_pc.composition_derivative(state.t_pc, state.props_pc)
            d_mc = gas_mc.composition_derivative(state.t_mc, state.props_mc)
            # m D dy = L, integrated from y = 0 (module docstring).
            y_pc_new = _burned_fraction(theta, (state.apparent_pc + q_w_pc) / (state.m_pc * d_pc))
            y_mc_new = _burned_fraction(theta, (state.apparent_mc + q_w_mc) / (state.m_mc * d_mc))
            change = max(float(np.max(np.abs(y_pc_new - y_pc))), float(np.max(np.abs(y_mc_new - y_mc))))
            y_pc, y_mc = y_pc_new, y_mc_new
            if change <= property_tolerance:
                break
            if iterations >= max_property_iterations:
                raise PhysicalBoundsError(
                    f"Burned fractions did not converge within {max_property_iterations} iterations "
                    f"(last max|dy| = {change:.3e})."
                )
        state = evaluate(y_pc, y_mc)
        dh_c = gas_pc.heat_of_combustion()
        d_pc = gas_pc.composition_derivative(state.t_pc, state.props_pc)
        d_mc = gas_mc.composition_derivative(state.t_mc, state.props_mc)
        # dQ_ch = (dh_c / D) L - dh_c (y_f - y) dm, with dm_pc = -x and dm_mc = x.
        dq_pc_gross = dh_c * ((state.apparent_pc + q_w_pc) / d_pc + (state.y_flow - y_pc) * state.x)
        dq_mc_gross = dh_c * ((state.apparent_mc + q_w_mc) / d_mc - (state.y_flow - y_mc) * state.x)

    x = state.x
    gamma_up = np.where(p_pc >= p_mc, state.props_pc.gamma, state.props_mc.gamma)
    ratio = np.minimum(p_pc, p_mc) / np.maximum(p_pc, p_mc)
    choked = np.asarray(ratio <= critical_pressure_ratio(gamma_up))
    dq_pc_gross = np.asarray(dq_pc_gross, dtype=np.float64)
    dq_mc_gross = np.asarray(dq_mc_gross, dtype=np.float64)

    return PreChamberResult(
        crank_angle_deg=theta,
        pressure_difference_pa=p_pc - p_mc,
        transfer_rate_kg_per_deg=np.asarray(x, dtype=np.float64),
        model_transfer_rate_kg_per_deg=state.model_x,
        choked=choked,
        pre_chamber_mass_kg=state.m_pc,
        main_chamber_mass_kg=state.m_mc,
        pre_chamber_temperature_k=np.asarray(state.t_pc, dtype=np.float64),
        main_chamber_temperature_k=np.asarray(state.t_mc, dtype=np.float64),
        dq_pc_apparent_j_per_deg=dq_pc_gross - q_w_pc,
        dq_mc_apparent_j_per_deg=dq_mc_gross - q_w_mc,
        dq_pc_gross_j_per_deg=dq_pc_gross,
        dq_mc_gross_j_per_deg=dq_mc_gross,
        mass_source=source,
        discharge_coefficient=geometry.discharge_coefficient,
        pre_chamber_burned_fraction=y_pc,
        main_chamber_burned_fraction=y_mc,
        property_iterations=iterations,
    )


@dataclass(frozen=True, slots=True)
class _TwoZoneState:
    """Masses, temperatures, properties, transfer and apparent heat release for given burned fractions."""

    m_pc: FloatArray
    m_mc: FloatArray
    t_pc: FloatArray
    t_mc: FloatArray
    props_pc: _ZoneProperties
    props_mc: _ZoneProperties
    x: FloatArray
    model_x: FloatArray
    y_flow: FloatArray
    apparent_pc: FloatArray
    apparent_mc: FloatArray


def _burned_fraction(theta: FloatArray, dy_dtheta: FloatArray) -> FloatArray:
    """Cumulative burned fraction from $y = 0$ at the first sample, clipped to [0, 1]."""
    y = cumulative_trapezoid(dy_dtheta, theta, initial=0)
    return np.asarray(np.clip(y, 0.0, 1.0), dtype=np.float64)


MIN_OFFSET_WINDOW_SAMPLES: Final[int] = 10
"""Smallest number of samples accepted for :func:`estimate_pressure_offset`."""

MAX_DISCHARGE_RATIO: Final[float] = 1.0e4
"""Upper search limit of :func:`estimate_pressure_offset`, relative to the coefficient of choked flow."""


@dataclass(frozen=True, slots=True)
class PressureOffsetEstimate:
    """Result of :func:`estimate_pressure_offset`.

    Attributes
    ----------
    offset_pa : float
        Constant part of the measured $p_{pc} - p_{mc}$ that the orifice flow does not
        explain [Pa]. Subtract it from the pre-chamber pressure.
    standard_uncertainty_pa : float
        Standard uncertainty of the offset from the scatter of the fit [Pa]. It assumes
        independent sample noise and does not contain errors of the model.
    effective_discharge_coefficient : float
        Least-squares $C_D$ of the inflow during compression [-].
    residual_rms_pa : float
        Root-mean-square residual of the fit [Pa].
    window_deg : tuple[float, float]
        Crank-angle window of the fit [deg ATDC].
    """

    offset_pa: float
    standard_uncertainty_pa: float
    effective_discharge_coefficient: float
    residual_rms_pa: float
    window_deg: tuple[float, float]


def estimate_pressure_offset(
    crank_angle_deg: ArrayLike,
    pre_chamber_pressure_pa: ArrayLike,
    main_chamber_pressure_pa: ArrayLike,
    main_chamber_volume_m3: ArrayLike,
    geometry: PreChamberGeometry,
    *,
    rpm: float,
    mixture: NASAGasMixture,
    trapped_mass_kg: float,
    window_deg: tuple[float, float],
) -> PressureOffsetEstimate:
    """Constant offset between the two pressure traces from the compression stroke.

    Before combustion the pre-chamber is a rigid volume filled through the orifices. Its
    pressure rise fixes the inflow without using the small pressure difference,

    $$\\dot m = \\frac{V_{pc}}{\\gamma R T_{mc}} \\frac{dp_{pc}}{dt},$$

    (module docstring, energy balance with $dQ = 0$ and inflow at the main-chamber
    temperature). Inverting the orifice flow gives the pressure difference
    $\\Delta p_m(\\theta; C_D)$ that drives this inflow. The offset $\\delta$ and the effective
    discharge coefficient follow from a least-squares fit of the measured difference to
    $\\delta + \\Delta p_m(\\theta; C_D)$; the declared discharge coefficient is not used.
    $dp_{pc}/dt$ and the main-chamber pressure come from third-order polynomials of $\\ln p$ in
    $\\ln V_{mc}$ over the window, so that noise is not differentiated.

    The method is derived for Combusta. It neglects wall heat transfer in the pre-chamber
    and needs a window without combustion; a long window that starts soon after intake
    valve closing separates $\\delta$ from $k$ best.

    Parameters
    ----------
    crank_angle_deg, pre_chamber_pressure_pa, main_chamber_pressure_pa, main_chamber_volume_m3 : ArrayLike
        Traces on a common grid [deg ATDC, Pa, Pa, m^3].
    geometry : PreChamberGeometry
        Pre-chamber volume and orifices.
    rpm : float
        Engine speed [rev/min].
    mixture : NASAGasMixture
        Unburned charge of both volumes.
    trapped_mass_kg : float
        Mass in both volumes [kg].
    window_deg : tuple[float, float]
        Window after intake valve closing and before ignition [deg ATDC]; required, since
        Combusta does not know either angle.

    Raises
    ------
    ValueError
        Window outside the trace, too short, or not within the compression stroke.
    PhysicalBoundsError
        The measured difference does not follow the orifice model: the pre-chamber pressure
        does not lag behind the main chamber.
    """
    theta = np.asarray(crank_angle_deg, dtype=np.float64)
    if theta.ndim != 1 or theta.size < 5 or np.any(np.diff(theta) <= 0.0):
        raise ValueError("crank_angle_deg must be strictly increasing with at least 5 samples.")
    p_pc = _as_trace(pre_chamber_pressure_pa, theta.shape, "pre_chamber_pressure_pa", positive=True)
    p_mc = _as_trace(main_chamber_pressure_pa, theta.shape, "main_chamber_pressure_pa", positive=True)
    v_mc = _as_trace(main_chamber_volume_m3, theta.shape, "main_chamber_volume_m3", positive=True)
    if not (np.isfinite(rpm) and rpm > 0.0 and np.isfinite(trapped_mass_kg) and trapped_mass_kg > 0.0):
        raise PhysicalBoundsError("rpm and trapped_mass_kg must be finite and > 0.")
    start, end = float(window_deg[0]), float(window_deg[1])
    if not start < end:
        raise ValueError("window_deg must be an increasing pair.")
    if start < theta[0] or end > theta[-1]:
        raise ValueError(f"window_deg must lie inside the trace [{theta[0]:g}, {theta[-1]:g}] deg.")
    sel = (theta >= start) & (theta <= end)
    if int(np.count_nonzero(sel)) < MIN_OFFSET_WINDOW_SAMPLES:
        raise ValueError(f"window_deg holds fewer than {MIN_OFFSET_WINDOW_SAMPLES} samples.")
    v = v_mc[sel]
    if np.any(np.diff(v) >= 0.0):
        raise ValueError("window_deg must lie within the compression stroke (falling main-chamber volume).")

    x = np.log(v)
    x0 = float(x.mean())
    fit_mc, fit_pc = (np.polynomial.Polynomial.fit(x - x0, np.log(trace[sel]), 3) for trace in (p_mc, p_pc))
    p = np.exp(fit_mc(x - x0))
    dx_dt = compute_derivative(theta, v_mc)[sel] / v * 6.0 * rpm
    dp_dt = np.exp(fit_pc(x - x0)) * fit_pc.deriv()(x - x0) * dx_dt

    r, v_pc = mixture.specific_gas_constant, geometry.volume_m3
    t = p * (v + v_pc) / (trapped_mass_kg * r)
    gamma = mixture.gamma(t)
    demand = np.maximum(v_pc * dp_dt / (gamma * r * t), 0.0) / (geometry.flow_area_m2 * p / np.sqrt(r * t))
    measured = (p_pc - p_mc)[sel]

    def model(cd: float) -> FloatArray:
        return -p * (1.0 - _inverse_flow_function(demand / cd, gamma))

    def misfit(log_cd: float) -> float:
        difference = measured - model(math.exp(log_cd))
        return float(np.sum((difference - difference.mean()) ** 2))

    # Smallest coefficient that passes the inflow; far above it the model difference vanishes.
    lowest = float(np.max(demand / _flow_function(critical_pressure_ratio(gamma), gamma)))
    if not lowest > 0.0:
        raise PhysicalBoundsError("The pre-chamber pressure does not rise in the window. Check the assignment of the traces.")
    bounds = math.log(lowest * (1.0 + 1e-9)), math.log(lowest * MAX_DISCHARGE_RATIO)
    best = float(minimize_scalar(misfit, bounds=bounds, method="bounded", options={"xatol": 1e-9}).x)
    if best > bounds[1] - 1e-3:
        raise PhysicalBoundsError(
            "The pressure difference does not follow the orifice model during compression: the pre-chamber "
            "pressure must lag behind the main chamber. Check the assignment of the traces and the window."
        )
    coefficient = math.exp(best)
    modelled = model(coefficient)
    offset = float(np.mean(measured - modelled))
    residual = measured - modelled - offset
    variance = float(residual @ residual) / (measured.size - 2)
    step = 1e-4 * coefficient
    design = np.column_stack([np.ones_like(modelled), (model(coefficient + step) - modelled) / step])
    covariance = np.linalg.inv(design.T @ design) * variance
    return PressureOffsetEstimate(
        offset_pa=offset,
        standard_uncertainty_pa=math.sqrt(float(covariance[0, 0])),
        effective_discharge_coefficient=coefficient,
        residual_rms_pa=math.sqrt(float(np.mean(residual**2))),
        window_deg=(start, end),
    )


def _inverse_flow_function(value: FloatArray, gamma: FloatArray) -> FloatArray:
    """Pressure ratio of subsonic flow with the given :func:`_flow_function` value, by bisection."""
    lo, hi = critical_pressure_ratio(gamma), np.ones_like(gamma)
    if np.any(value < 0.0) or np.any(value > _flow_function(lo, gamma)):
        raise PhysicalBoundsError(
            "The orifices cannot pass the inflow that the pressure rise needs. Check the orifice area and the window."
        )
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        above = _flow_function(mid, gamma) > value
        lo, hi = np.where(above, mid, lo), np.where(above, hi, mid)
    return np.asarray(0.5 * (lo + hi), dtype=np.float64)


def estimate_discharge_coefficient(
    result: PreChamberResult,
    *,
    min_relative_pressure_difference: float = 0.05,
) -> float:
    """Least-squares $C_D$ that best maps the orifice model onto the traced mass transfer.

    $C_D = \\sum x_t x_1 / \\sum x_1^2$, where $x_t$ is the transfer from the zone-mass
    trace and $x_1$ the orifice model with $C_D = 1$, over samples with
    $|\\Delta p| \\ge$ ``min_relative_pressure_difference`` $\\cdot \\max|\\Delta p|$ (near
    $\\Delta p = 0$ the traced transfer is dominated by differentiation noise). It is an
    effective, cycle-averaged value for both flow directions.
    """
    if result.mass_source != "trace":
        raise ValueError("A discharge coefficient can only be estimated from traced zone masses.")
    dp = np.abs(result.pressure_difference_pa)
    mask = dp >= min_relative_pressure_difference * float(np.max(dp))
    # The model rate is proportional to C_D: fit x_t = k * x_model, then C_D = k * C_D(model).
    x_t = result.transfer_rate_kg_per_deg[mask]
    x_m = result.model_transfer_rate_kg_per_deg[mask]
    denom = float(np.dot(x_m, x_m))
    if denom == 0.0:
        raise ValueError("The orifice model predicts no flow.")
    return float(np.dot(x_t, x_m) / denom) * result.discharge_coefficient


@dataclass(frozen=True, slots=True)
class PreChamberMetrics:
    """Scalar pre-chamber metrics (SI units; ``nan`` when not defined).

    Attributes
    ----------
    dp_max_pa, theta_dp_max_deg : float
        Largest $p_{pc} - p_{mc}$ [Pa] and its crank angle [deg ATDC] (jet driving pressure).
    dp_min_pa, theta_dp_min_deg : float
        Most negative $\\Delta p$ [Pa] and its crank angle (flow into the pre-chamber).
    jet_start_deg, jet_end_deg : float
        Zero crossings of $\\Delta p$ around its maximum: start and end of outflow from
        the pre-chamber [deg ATDC] (linear interpolation between samples).
    jet_mass_kg : float
        Mass leaving the pre-chamber between jet start and end [kg].
    jet_mass_fraction : float
        ``jet_mass_kg`` relative to the pre-chamber mass at jet start [-].
    peak_jet_rate_kg_per_s : float
        Largest outflow rate [kg/s].
    choked_fraction : float
        Fraction of the jet interval with choked orifice flow [-].
    q_pc_gross_j, q_mc_gross_j : float
        Cumulative gross heat release of the zones over the window [J].
    pc_energy_share : float
        $Q_{pc} / (Q_{pc} + Q_{mc})$ [-].
    pc_ca50_deg, mc_ca10_deg, mc_ca50_deg, mc_ca90_deg : float
        Burn fractions of the pre-chamber and main-chamber heat release [deg ATDC].
    q_pc_wall_j, q_mc_wall_j : float
        Wall heat loss of the zones over the window [J], 0 if the analysis has none.
    """

    dp_max_pa: float
    theta_dp_max_deg: float
    dp_min_pa: float
    theta_dp_min_deg: float
    jet_start_deg: float
    jet_end_deg: float
    jet_mass_kg: float
    jet_mass_fraction: float
    peak_jet_rate_kg_per_s: float
    choked_fraction: float
    q_pc_gross_j: float
    q_mc_gross_j: float
    pc_energy_share: float
    pc_ca50_deg: float
    mc_ca10_deg: float
    mc_ca50_deg: float
    mc_ca90_deg: float
    q_pc_wall_j: float = 0.0
    q_mc_wall_j: float = 0.0

    def as_dict(self) -> dict[str, float]:
        """Metrics as a plain dictionary (keys as attribute names)."""
        return {name: float(getattr(self, name)) for name in self.__slots__}  # type: ignore[attr-defined]


def _crossing(theta: FloatArray, y: FloatArray, i: int) -> float:
    """Linear zero crossing between samples ``i`` and ``i + 1``."""
    return float(theta[i] - y[i] * (theta[i + 1] - theta[i]) / (y[i + 1] - y[i]))


def pre_chamber_metrics(
    result: PreChamberResult,
    *,
    rpm: float,
    window_deg: tuple[float, float] = PRE_CHAMBER_WINDOW_DEG,
) -> PreChamberMetrics:
    """Jet timing, transferred mass, and heat-release split from a :class:`PreChamberResult`.

    The jet interval is the positive-$\\Delta p$ interval that contains the largest
    $\\Delta p$ inside ``window_deg``.
    """
    theta = result.crank_angle_deg
    dp = result.pressure_difference_pa
    x = result.transfer_rate_kg_per_deg
    lo, hi = max(window_deg[0], float(theta[0])), min(window_deg[1], float(theta[-1]))
    win = (theta >= lo) & (theta <= hi)
    if int(np.count_nonzero(win)) < 5:
        raise ValueError("window_deg does not overlap the trace.")
    idx = np.flatnonzero(win)
    i_max = int(idx[np.argmax(dp[win])])
    i_min = int(idx[np.argmin(dp[win])])
    nan = math.nan

    jet_start = jet_end = jet_mass = jet_fraction = choked_fraction = nan
    if dp[i_max] > 0.0:
        i0 = i_max
        while i0 > 0 and dp[i0 - 1] > 0.0:
            i0 -= 1
        i1 = i_max
        while i1 < theta.size - 1 and dp[i1 + 1] > 0.0:
            i1 += 1
        jet_start = _crossing(theta, dp, i0 - 1) if i0 > 0 else float(theta[0])
        jet_end = _crossing(theta, dp, i1) if i1 < theta.size - 1 else float(theta[-1])
        seg = slice(i0, i1 + 1)
        jet_mass = float(trapezoid(np.maximum(x[seg], 0.0), theta[seg]))
        jet_fraction = jet_mass / float(result.pre_chamber_mass_kg[i0])
        choked_fraction = float(np.mean(result.choked[seg]))

    def cumulative(dq: FloatArray) -> float:
        return float(trapezoid(dq[win], theta[win]))

    q_pc = cumulative(result.dq_pc_gross_j_per_deg)
    q_mc = cumulative(result.dq_mc_gross_j_per_deg)

    def burn(dq: FloatArray) -> tuple[float, float, float]:
        try:
            b = extract_burn_fractions(theta, dq, start_deg=lo, end_deg=hi)
        except (PhysicalBoundsError, ValueError):
            return nan, nan, nan
        return b.ca10_deg, b.ca50_deg, b.ca90_deg

    _, pc50, _ = burn(result.dq_pc_gross_j_per_deg)
    mc10, mc50, mc90 = burn(result.dq_mc_gross_j_per_deg)
    total = q_pc + q_mc
    return PreChamberMetrics(
        dp_max_pa=float(dp[i_max]),
        theta_dp_max_deg=float(theta[i_max]),
        dp_min_pa=float(dp[i_min]),
        theta_dp_min_deg=float(theta[i_min]),
        jet_start_deg=jet_start,
        jet_end_deg=jet_end,
        jet_mass_kg=jet_mass,
        jet_mass_fraction=jet_fraction,
        peak_jet_rate_kg_per_s=float(np.max(np.maximum(x[win], 0.0))) * 6.0 * rpm,
        choked_fraction=choked_fraction,
        q_pc_gross_j=q_pc,
        q_mc_gross_j=q_mc,
        pc_energy_share=q_pc / total if total > 0.0 else nan,
        pc_ca50_deg=pc50,
        mc_ca10_deg=mc10,
        mc_ca50_deg=mc50,
        mc_ca90_deg=mc90,
        q_pc_wall_j=q_pc - cumulative(result.dq_pc_apparent_j_per_deg),
        q_mc_wall_j=q_mc - cumulative(result.dq_mc_apparent_j_per_deg),
    )
