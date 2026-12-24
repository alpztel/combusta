"""Two-volume analysis of a separately fuelled (active) pre-chamber.

An active pre-chamber has an injector of its own, so its charge is richer than that of the
main chamber and changes while the main charge flows in. The volumes, the orifice flow, and
the zone masses are those of :mod:`combusta.prechamber`; the composition of each zone is
described here by four constituents instead of one burned fraction.

**Constituents.** A zone of mass $m$ holds the mass fractions $Y_j$ of

- unburned main charge ($a,u$) and its complete-combustion products ($a,b$),
- vapour of the pre-chamber fuel ($f,u$) and its products ($f,b$): per kilogram of fuel, the
  carbon dioxide and water that it forms *minus* the oxygen that it takes from the main charge.

Complete combustion of a lean mixture is linear in the masses of fuel and charge, so with the
negative oxygen of $f,b$ the four constituents reproduce the products of every mixture with
$\\lambda \\ge 1$ exactly, and their masses, elements, and energies add up. All mass-specific
properties mix linearly: $R = \\sum Y_j R_j$, $c_v = \\sum Y_j c_{v,j}(T)$, $u = \\sum Y_j u_j(T)$ with
absolute (formation-inclusive) energies.

**First Law.** Constituent $j$ of a zone changes by the orifice flow, by the injection, and by
combustion. With $p V = m R T$, the balance $dU = -p\\,dV + \\sum h\\,dm - \\delta Q_w$ becomes

$$L \\equiv \\frac{V\\,dp}{\\gamma - 1} + \\frac{\\gamma\\,p\\,dV}{\\gamma - 1}
   + \\sum_j e_j\\,dm_j^\\mathrm{flow} + e_{f,u}\\,dm_\\mathrm{inj} - h_f\\,dm - h_\\mathrm{inj}\\,dm_\\mathrm{inj}
   + \\delta Q_w = m\\,D\\,d\\xi, \\qquad e_j = u_j(T) - c_v T \\frac{R_j}{R}.$$

$d\\xi$ is the mass fraction of the zone that turns from unburned to burned. Both fuels burn in
the proportion in which the unburned gas of the zone contains them, since that gas is one uniform mixture:
with $\\sigma = Y_{f,u} / (Y_{a,u} + Y_{f,u})$,

$$D = (1 - \\sigma)(e_{a,u} - e_{a,b}) + \\sigma (e_{f,u} - e_{f,b}), \\qquad
  dQ_{ch} = m\\,\\big[(1 - \\sigma)\\,\\Delta h_a + \\sigma\\,\\Delta h_f\\big]\\,d\\xi ,$$

with $\\Delta h = h_u - h_b$ at 298.15 K. Without injected fuel this is the relation of
:mod:`combusta.prechamber`. The mass fractions follow from

$$m\\,dY_j = (Y_{j,\\mathrm{up}} - Y_j)\\,dm_\\mathrm{in} + (\\delta_{j,fu} - Y_j)\\,dm_\\mathrm{inj} + m\\,\\nu_j\\,d\\xi ,$$

integrated from pure main charge at the first crank angle by fixed-point iteration.

**Injected fuel.** The mass enters at a constant rate between the start and the end of
injection. Its enthalpy is that of the vapour at the stated temperature minus the latent heat.
Liquid fuel is assumed to evaporate at once and completely in the gas of the pre-chamber.
Fuels without a gas-phase species in Combusta get the specific heat of air per unit mass (a
simplification) and a formation enthalpy from the heating value, which refers to liquid fuel if a latent heat is
given: $\\Delta h_f = Q_\\mathrm{LHV} + \\Delta h_v$.

**Air-excess ratio of a zone.** With the pre-chamber fuel fraction $Z = Y_{f,u} + Y_{f,b}$ and the
fuel mass $\\varphi = 1 / [1 + \\lambda_a (A/F)_{s,a} (1 + \\omega)]$ per mass of main charge ($\\omega$: humidity),

$$\\lambda = \\frac{(1 - Z)\\,\\varphi\\,\\lambda_a (A/F)_{s,a}}{(1 - Z)\\,\\varphi\\,(A/F)_{s,a} + Z\\,(A/F)_{s,f}} .$$

It counts elements, burned or not, and therefore does not change by combustion.

The relations follow from the First Law and the ideal-gas law (derived for Combusta; they
extend :mod:`combusta.prechamber`). Assumptions beyond those of that module: each zone is mixed
uniformly, so a rich cloud near the spark plug is not resolved; the pre-chamber holds main
charge, with the same share of residual gas, at the first crank angle; and products of rich mixtures
are not supported. The mixture may be rich before ignition, but not while it burns.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Final

import numpy as np
from numpy.typing import ArrayLike
from scipy.integrate import cumulative_trapezoid, solve_ivp

from combusta.exceptions import PhysicalBoundsError
from combusta.prechamber import (
    FloatArray,
    MassSource,
    PreChamberGeometry,
    PreChamberResult,
    _as_trace,
    _scalar_flow_function,
    _ScalarLinear,
    _ScalarSpline,
    _transfer,
    critical_pressure_ratio,
)
from combusta.signal.filtering import compute_derivative
from combusta.thermo.fuels import AIR_MOLE_FRACTIONS, Fuel, make_fuel_gas
from combusta.thermo.heat_release import REFERENCE_TEMPERATURE_K
from combusta.thermo.nasa_polynomials import (
    GAS_TEMPERATURE_RANGE_K,
    SPECIES_DB,
    NASAGasMixture,
    _ScalarNasa,
    mix_nasa_species,
)

RICH_BURN_TOLERANCE: Final[float] = 0.05
"""Part of a zone that may burn while its unburned gas is rich [-], a heuristic.

Noise and a remaining pressure offset look like combustion of a few percent of the charge
during compression, when the pre-chamber is rich."""

EXHAUSTED_FRACTION: Final[float] = 1.0e-4
"""Unburned mass fraction near which the burning mixture is that of the whole zone [-].

The composition of the unburned gas is undefined once it is used up."""

_AU, _AB, _FU, _FB = range(4)  # constituents: main charge and pre-chamber fuel, unburned and burned


@dataclass(frozen=True, slots=True)
class PreChamberFuelling:
    """Fuel that is injected into the pre-chamber.

    Parameters
    ----------
    fuel : Fuel
        Pre-chamber fuel.
    mass_kg : float
        Injected mass per cycle [kg].
    start_deg, duration_deg : float
        Start [deg ATDC] and duration [deg] of an injection with a constant mass flow.
    fuel_temperature_k : float
        Temperature of the fuel at rest before the injector [K].
    latent_heat_j_per_kg : float, default=0
        Latent heat of a fuel that is injected as a liquid [J/kg]; 0 for a gas.
    """

    fuel: Fuel
    mass_kg: float
    start_deg: float
    duration_deg: float
    fuel_temperature_k: float
    latent_heat_j_per_kg: float = 0.0

    def __post_init__(self) -> None:
        if not (math.isfinite(self.mass_kg) and self.mass_kg > 0.0):
            raise PhysicalBoundsError("The mass injected into the pre-chamber must be finite and > 0 kg.")
        if not (math.isfinite(self.start_deg) and math.isfinite(self.duration_deg) and self.duration_deg > 0.0):
            raise PhysicalBoundsError("start_deg must be finite and duration_deg finite and > 0.")
        low, high = GAS_TEMPERATURE_RANGE_K
        if not low <= self.fuel_temperature_k <= high:
            raise PhysicalBoundsError(f"fuel_temperature_k must lie in [{low:g}, {high:g}] K, got {self.fuel_temperature_k}.")
        if not (math.isfinite(self.latent_heat_j_per_kg) and self.latent_heat_j_per_kg >= 0.0):
            raise PhysicalBoundsError("latent_heat_j_per_kg must be finite and >= 0.")

    @property
    def end_deg(self) -> float:
        """End of injection [deg ATDC]."""
        return self.start_deg + self.duration_deg

    def injected_mass_kg(self, crank_angle_deg: ArrayLike) -> FloatArray:
        """Mass injected up to a crank angle [kg]."""
        theta = np.asarray(crank_angle_deg, dtype=np.float64)
        return np.asarray(self.mass_kg * np.clip((theta - self.start_deg) / self.duration_deg, 0.0, 1.0))


def _linear_gas(name: str, moles: dict[str, float], mass_kg: float) -> NASAGasMixture:
    """Gas model of a species vector that may contain negative moles, per ``mass_kg``."""
    total = sum(moles.values())
    low, high = (sum(n * np.asarray(getattr(SPECIES_DB[sp], part)) for sp, n in moles.items()) / total
                 for part in ("low_coeffs", "high_coeffs"))
    return NASAGasMixture(name, mass_kg / total, tuple(map(float, low)), tuple(map(float, high)))  # type: ignore[arg-type]


def fuel_gases(fuel: Fuel, latent_heat_j_per_kg: float = 0.0) -> tuple[NASAGasMixture, NASAGasMixture]:
    """Vapour of a fuel, and its products minus the oxygen they contain from the air (module docstring)."""
    burned = _linear_gas(f"products of {fuel.name} without oxygen from the air", {
        "CO2": fuel.carbon_atoms, "H2O": 0.5 * fuel.hydrogen_atoms, "O2": -fuel.stoich_o2_moles}, fuel.molar_mass_kg_per_mol)
    if fuel.is_gaseous:
        return make_fuel_gas(fuel), burned
    air = mix_nasa_species("air", dict(AIR_MOLE_FRACTIONS))
    ratio = fuel.molar_mass_kg_per_mol / air.molar_mass_kg_per_mol  # same cp per mass
    t0 = REFERENCE_TEMPERATURE_K
    target = float(burned.enthalpy(t0)) + fuel.lhv_j_per_kg + latent_heat_j_per_kg
    shift = (target - float(air.enthalpy(t0))) / (air.specific_gas_constant / ratio)
    low, high = ((*(ratio * c for c in part[:5]), ratio * part[5] + shift, part[6]) for part in (air.low_coeffs, air.high_coeffs))
    return NASAGasMixture(f"vapour of {fuel.name}, cp of air", fuel.molar_mass_kg_per_mol, low, high), burned  # type: ignore[arg-type]


def main_charge_lambda(
    lambda_air: float,
    trapped_mass_kg: float,
    main_fuel: Fuel,
    fuelling: PreChamberFuelling,
    *,
    burned_gas_mass_fraction: float = 0.0,
    humidity_kg_per_kg: float = 0.0,
) -> float:
    """Air-excess ratio of the main charge from that of the whole engine [-].

    An exhaust-gas analysis gives $\\lambda = m_\\mathrm{air} / (m_{f,a} (A/F)_{s,a} + m_{f,p} (A/F)_{s,p})$ with
    the fuel of both volumes. The trapped mass without the burned gas,
    $m_\\mathrm{air}(1 + \\omega) + m_{f,a} + m_{f,p}$, then fixes the main fuel mass $m_{f,a}$, and
    $\\lambda_a = m_\\mathrm{air} / (m_{f,a} (A/F)_{s,a})$.
    """
    afr_a, afr_p, wet = main_fuel.stoichiometric_afr, fuelling.fuel.stoichiometric_afr, 1.0 + humidity_kg_per_kg
    fresh = trapped_mass_kg * (1.0 - burned_gas_mass_fraction)
    main = (fresh - fuelling.mass_kg * (1.0 + lambda_air * wet * afr_p)) / (1.0 + lambda_air * wet * afr_a)
    if main <= 0.0:
        raise PhysicalBoundsError("The fuel of the pre-chamber alone gives a lower air-excess ratio than stated; check its mass.")
    return lambda_air * (main * afr_a + fuelling.mass_kg * afr_p) / (main * afr_a)


@dataclass(frozen=True, slots=True)
class _Zone:
    """Temperature and mixture properties of a zone on the grid."""

    m: FloatArray
    t: FloatArray
    r: FloatArray
    cv: FloatArray
    gamma: FloatArray
    h: FloatArray
    e: FloatArray  # e_j, one row per constituent


def analyze_fuelled_pre_chamber(
    crank_angle_deg: ArrayLike,
    pre_chamber_pressure_pa: ArrayLike,
    main_chamber_pressure_pa: ArrayLike,
    main_chamber_volume_m3: ArrayLike,
    geometry: PreChamberGeometry,
    fuelling: PreChamberFuelling,
    *,
    rpm: float,
    main_unburned: NASAGasMixture,
    main_burned: NASAGasMixture,
    main_fuel: Fuel,
    main_lambda_air: float,
    humidity_kg_per_kg: float = 0.0,
    pre_chamber_mass_kg: ArrayLike | None = None,
    main_chamber_mass_kg: ArrayLike | None = None,
    pre_chamber_temperature_k: ArrayLike | None = None,
    main_chamber_temperature_k: ArrayLike | None = None,
    trapped_mass_kg: float | None = None,
    wall_heat_loss_pc_j_per_deg: ArrayLike | None = None,
    wall_heat_loss_mc_j_per_deg: ArrayLike | None = None,
    main_chamber_dv_dtheta_m3_per_deg: ArrayLike | None = None,
    max_property_iterations: int = 100,
    property_tolerance: float = 1e-6,
) -> PreChamberResult:
    """Heat release of both volumes when the pre-chamber has its own fuel injection.

    The mass sources, their order of preference, and the signs of the wall heat losses are those of
    :func:`combusta.prechamber.analyze_pre_chamber`. The heat release of a zone is the chemical heat
    release of both fuels at 298.15 K, with gaseous fuel as the reference.

    Parameters
    ----------
    fuelling : PreChamberFuelling
        Injected fuel.
    main_unburned, main_burned : NASAGasMixture
        Main charge and its complete-combustion products.
    main_fuel : Fuel
        Fuel of the main charge.
    main_lambda_air : float
        Air-excess ratio of the main charge, not of the whole engine (:func:`main_charge_lambda`).
    humidity_kg_per_kg : float, default=0
        Water in the intake air [kg / kg dry air], for the air-excess ratio of the zones.
    trapped_mass_kg : float | None
        Mass in both volumes at the end of the trace, including the injected fuel [kg].

    Raises
    ------
    ValueError
        Missing or inconsistent inputs, or an injection that starts before or ends after the trace.
    PhysicalBoundsError
        Non-physical inputs, a failed mass integration, compositions that do not converge, or
        more burned fuel than the oxygen of a volume allows.
    """
    theta = np.asarray(crank_angle_deg, dtype=np.float64)
    if theta.ndim != 1 or theta.size < 5 or np.any(np.diff(theta) <= 0.0):
        raise ValueError("crank_angle_deg must be strictly increasing with at least 5 samples.")
    if not (np.isfinite(rpm) and rpm > 0.0):
        raise PhysicalBoundsError("rpm must be finite and > 0.")
    if not (np.isfinite(main_lambda_air) and main_lambda_air >= 1.0):
        raise PhysicalBoundsError("The main charge must be lean or stoichiometric (main_lambda_air >= 1).")
    if max_property_iterations < 1 or not property_tolerance > 0.0:
        raise ValueError("max_property_iterations must be >= 1 and property_tolerance > 0.")
    if fuelling.start_deg < theta[0] or fuelling.end_deg > theta[-1]:
        raise ValueError(f"The injection [{fuelling.start_deg:g}, {fuelling.end_deg:g}] deg must lie inside the trace "
                         f"[{theta[0]:g}, {theta[-1]:g}] deg.")
    shape = theta.shape
    p_pc = _as_trace(pre_chamber_pressure_pa, shape, "pre_chamber_pressure_pa", positive=True)
    p_mc = _as_trace(main_chamber_pressure_pa, shape, "main_chamber_pressure_pa", positive=True)
    v_mc = _as_trace(main_chamber_volume_m3, shape, "main_chamber_volume_m3", positive=True)
    v_pc = np.full_like(theta, geometry.volume_m3)
    zeros = np.zeros_like(theta)

    def optional(values: ArrayLike | None, name: str, *, positive: bool) -> FloatArray | None:
        return None if values is None else _as_trace(values, shape, name, positive=positive)

    m_in = (optional(pre_chamber_mass_kg, "pre_chamber_mass_kg", positive=True),
            optional(main_chamber_mass_kg, "main_chamber_mass_kg", positive=True))
    t_in = (optional(pre_chamber_temperature_k, "pre_chamber_temperature_k", positive=True),
            optional(main_chamber_temperature_k, "main_chamber_temperature_k", positive=True))
    if m_in[0] is None or m_in[1] is None:
        m_in = None, None
    source: MassSource = "orifice" if m_in[0] is None and (t_in[0] is None or t_in[1] is None) else "trace"
    if source == "orifice":
        if trapped_mass_kg is None:
            raise ValueError("Provide zone mass traces, zone temperature traces, or trapped_mass_kg for the orifice model.")
        if not (np.isfinite(trapped_mass_kg) and trapped_mass_kg > fuelling.mass_kg):
            raise PhysicalBoundsError("trapped_mass_kg must be finite and larger than the injected fuel mass.")
    dp_pc, dp_mc = compute_derivative(theta, p_pc), compute_derivative(theta, p_mc)
    dv_mc = (compute_derivative(theta, v_mc) if main_chamber_dv_dtheta_m3_per_deg is None else
             _as_trace(main_chamber_dv_dtheta_m3_per_deg, shape, "main_chamber_dv_dtheta_m3_per_deg", positive=False))
    q_w_pc, q_w_mc = (zeros if q is None else q for q in (
        optional(wall_heat_loss_pc_j_per_deg, "wall_heat_loss_pc_j_per_deg", positive=False),
        optional(wall_heat_loss_mc_j_per_deg, "wall_heat_loss_mc_j_per_deg", positive=False)))

    vapour, fuel_burned = fuel_gases(fuelling.fuel, fuelling.latent_heat_j_per_kg)
    gases = (main_unburned, main_burned, vapour, fuel_burned)
    r_j = np.array([g.specific_gas_constant for g in gases])
    h0 = np.array([float(g.enthalpy(REFERENCE_TEMPERATURE_K)) for g in gases])
    dh_main, dh_fuel = h0[_AU] - h0[_AB], h0[_FU] - h0[_FB]
    if dh_main <= 0.0 or dh_fuel <= 0.0:
        raise PhysicalBoundsError("Unburned and burned mixtures give no heat of combustion.")
    h_injected = float(vapour.enthalpy(fuelling.fuel_temperature_k)) - fuelling.latent_heat_j_per_kg
    injected = fuelling.injected_mass_kg(theta)
    # Mean rate of each interval at its samples, so that the trapezoidal sum is the injected mass.
    rate = np.zeros_like(theta)
    step = np.diff(injected)
    rate[:-1] += step
    rate[1:] += step
    rate /= np.r_[theta[1] - theta[0], theta[2:] - theta[:-2], theta[-1] - theta[-2]]

    def zone(p: FloatArray, v: FloatArray, y: FloatArray, m: FloatArray | None, t: FloatArray | None) -> _Zone:
        r = r_j @ y
        if m is None:
            assert t is not None
            m = p * v / (r * t)
        temperature = np.asarray(p * v / (m * r))
        cp = sum(yj * g.cp(temperature) for yj, g in zip(y, gases))
        h_all = np.array([g.enthalpy(temperature) for g in gases])
        cv = cp - r
        e = h_all - r_j[:, None] * temperature - cv * temperature * r_j[:, None] / r
        return _Zone(m=np.asarray(m), t=temperature, r=r, cv=cv, gamma=cp / cv, h=np.sum(y * h_all, axis=0), e=e)

    def evaluate(y_pc: FloatArray, y_mc: FloatArray) -> tuple[_Zone, _Zone, FloatArray, FloatArray]:
        """Zones and the mass transfer: the one used and that of the orifice model."""
        masses: tuple[FloatArray | None, FloatArray | None] = m_in
        if source == "orifice":
            assert trapped_mass_kg is not None
            m_pc = _integrate_mass(theta, p_pc, p_mc, v_mc, geometry, rpm, gases, y_pc, y_mc, trapped_mass_kg, fuelling)
            masses = m_pc, trapped_mass_kg - fuelling.mass_kg + injected - m_pc
        pc, mc = zone(p_pc, v_pc, y_pc, masses[0], t_in[0]), zone(p_mc, v_mc, y_mc, masses[1], t_in[1])
        model = _transfer(p_pc, pc.t, p_mc, mc.t, gamma_pc=pc.gamma, gamma_mc=mc.gamma, r_pc=pc.r, r_mc=mc.r,
                          area_cd=geometry.discharge_coefficient * geometry.flow_area_m2, rpm=rpm)
        return pc, mc, (model if source == "orifice" else np.asarray(rate - compute_derivative(theta, pc.m))), model

    def burning_share(y: FloatArray) -> FloatArray:
        """Mass fraction of the injected fuel in the gas that burns."""
        return np.asarray((y[_FU] + EXHAUSTED_FRACTION * (y[_FU] + y[_FB])) / (y[_AU] + y[_FU] + EXHAUSTED_FRACTION))

    def burning(z: _Zone, y: FloatArray, y_up: FloatArray, h_up: FloatArray, p: FloatArray, dp: FloatArray, v: FloatArray,
                dv: FloatArray, inflow: FloatArray, injection: FloatArray, q_wall: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Burned mass rate $m\\,d\\xi$ and heat-release rate."""
        lhs = (v * dp + z.gamma * p * dv) / (z.gamma - 1.0) + q_wall
        lhs = lhs + (np.sum(z.e * y_up, axis=0) - h_up) * inflow + (z.e[_FU] - h_injected) * injection
        share = burning_share(y)
        d = (1.0 - share) * (z.e[_AU] - z.e[_AB]) + share * (z.e[_FU] - z.e[_FB])
        if np.any(d <= 0.0):
            raise PhysicalBoundsError("Composition term D <= 0: the burned gas releases no energy.")
        burned = lhs / d
        return burned, burned * ((1.0 - share) * dh_main + share * dh_fuel)

    def advance(z: _Zone, y: FloatArray, y_up: FloatArray, inflow: FloatArray, injection: FloatArray,
                burned: FloatArray) -> FloatArray:
        """New mass fractions from the species balances."""
        entering = np.maximum(inflow, 0.0)
        exchange = (entering + injection) / z.m
        fuel = _march(theta, exchange, (entering * (y_up[_FU] + y_up[_FB]) + injection) / z.m, np.ones_like(theta))
        products = _march(theta, exchange, (entering * (y_up[_AB] + y_up[_FB]) + burned) / z.m, np.ones_like(theta))
        # The unburned fuel is consumed in proportion to itself: implicit, so it converges when the zone burns out.
        consumption = burned / (z.m * np.maximum(1.0 - products, EXHAUSTED_FRACTION))
        unburned_fuel = _march(theta, exchange + consumption, (entering * y_up[_FU] + injection) / z.m,
                               np.minimum(fuel, 1.0 - products))
        fuel_products = np.minimum(fuel - unburned_fuel, products)
        return np.vstack([1.0 - products - unburned_fuel, products - fuel_products, unburned_fuel, fuel_products])

    y_pc = np.zeros((4, theta.size))
    y_pc[_AU] = 1.0
    y_mc = y_pc.copy()
    iterations, converged = 0, False
    while True:
        pc, mc, x, model_x = evaluate(y_pc, y_mc)
        y_up = np.where(x >= 0.0, y_pc, y_mc)
        h_up = np.where(x >= 0.0, pc.h, mc.h)
        burned_pc, dq_pc = burning(pc, y_pc, y_up, h_up, p_pc, dp_pc, v_pc, zeros, -x, rate, q_w_pc)
        burned_mc, dq_mc = burning(mc, y_mc, y_up, h_up, p_mc, dp_mc, v_mc, dv_mc, x, zeros, q_w_mc)
        if converged:
            break
        iterations += 1
        new_pc = advance(pc, y_pc, y_up, -x, rate, burned_pc)
        new_mc = advance(mc, y_mc, y_up, x, zeros, burned_mc)
        change = max(float(np.max(np.abs(new_pc - y_pc))), float(np.max(np.abs(new_mc - y_mc))))
        converged = change <= property_tolerance
        y_pc, y_mc = new_pc, new_mc
        if not converged and iterations >= max_property_iterations:
            raise PhysicalBoundsError(f"The compositions did not converge within {max_property_iterations} iterations "
                                      f"(last max|dY| = {change:.3e}). Check the offset between the pressure traces.")

    afr_a, afr_f = main_fuel.stoichiometric_afr, fuelling.fuel.stoichiometric_afr
    main_fuel_fraction = 1.0 / (1.0 + main_lambda_air * afr_a * (1.0 + humidity_kg_per_kg))

    def air_excess_ratio(fuel_fraction: FloatArray) -> FloatArray:
        charge = (1.0 - fuel_fraction) * main_fuel_fraction * afr_a
        return np.asarray(main_lambda_air * charge / (charge + fuel_fraction * afr_f))

    for y, z, burned, name in ((y_pc, pc, burned_pc, "pre-chamber"), (y_mc, mc, burned_mc, "main chamber")):
        lam = air_excess_ratio(burning_share(y))
        rich = lam < 1.0
        if not np.any(rich):
            continue
        rich_burn = cumulative_trapezoid(np.where(rich, burned / z.m, 0.0), theta, initial=0.0)
        if float(np.max(rich_burn)) > RICH_BURN_TOLERANCE:
            i = int(np.argmax(rich_burn > RICH_BURN_TOLERANCE))
            raise PhysicalBoundsError(
                f"The {name} burns while its mixture is rich (lambda = {lam[i]:.2f} at {theta[i]:g} deg). Products of rich "
                "mixtures are not supported. Without a rich mixture at ignition, check the pressure offset and the injected mass.")

    ratio = np.minimum(p_pc, p_mc) / np.maximum(p_pc, p_mc)
    return PreChamberResult(
        crank_angle_deg=theta,
        pressure_difference_pa=p_pc - p_mc,
        transfer_rate_kg_per_deg=x,
        model_transfer_rate_kg_per_deg=model_x,
        choked=np.asarray(ratio <= critical_pressure_ratio(np.where(p_pc >= p_mc, pc.gamma, mc.gamma))),
        pre_chamber_mass_kg=pc.m,
        main_chamber_mass_kg=mc.m,
        pre_chamber_temperature_k=pc.t,
        main_chamber_temperature_k=mc.t,
        dq_pc_apparent_j_per_deg=dq_pc - q_w_pc,
        dq_mc_apparent_j_per_deg=dq_mc - q_w_mc,
        dq_pc_gross_j_per_deg=dq_pc,
        dq_mc_gross_j_per_deg=dq_mc,
        mass_source=source,
        discharge_coefficient=geometry.discharge_coefficient,
        pre_chamber_burned_fraction=np.asarray(y_pc[_AB] + y_pc[_FB]),
        main_chamber_burned_fraction=np.asarray(y_mc[_AB] + y_mc[_FB]),
        property_iterations=iterations,
        pre_chamber_fuel_fraction=np.asarray(y_pc[_FU] + y_pc[_FB]),
        main_chamber_fuel_fraction=np.asarray(y_mc[_FU] + y_mc[_FB]),
        pre_chamber_lambda=air_excess_ratio(y_pc[_FU] + y_pc[_FB]),
        main_chamber_lambda=air_excess_ratio(y_mc[_FU] + y_mc[_FB]),
    )


def _march(theta: FloatArray, loss: FloatArray, source: FloatArray, upper: FloatArray) -> FloatArray:
    """Integrate $dY/d\\theta = s - a Y$ from 0 with the trapezoidal rule, limited to [0, ``upper``]."""
    a, s, top, half = loss.tolist(), source.tolist(), upper.tolist(), (0.5 * np.diff(theta)).tolist()
    y, out = 0.0, [0.0]
    for i, h in enumerate(half):
        denominator = 1.0 + h * a[i + 1]
        y = (y * (1.0 - h * a[i]) + h * (s[i] + s[i + 1])) / denominator if denominator > 0.5 else y
        y = min(max(y, 0.0), top[i + 1])
        out.append(y)
    return np.asarray(out, dtype=np.float64)


def _integrate_mass(
    theta: FloatArray, p_pc: FloatArray, p_mc: FloatArray, v_mc: FloatArray, geometry: PreChamberGeometry, rpm: float,
    gases: tuple[NASAGasMixture, ...], y_pc: FloatArray, y_mc: FloatArray, trapped_mass_kg: float, fuelling: PreChamberFuelling,
) -> FloatArray:
    """Pre-chamber mass from the orifice model and the injection, from a uniform initial temperature."""
    scalar = [_ScalarNasa(g) for g in gases]
    v_pc, start_mass = geometry.volume_m3, trapped_mass_kg - fuelling.mass_kg
    m0 = start_mass * p_pc[0] * v_pc / (p_pc[0] * v_pc + p_mc[0] * v_mc[0])  # both volumes hold main charge
    s_pc, s_mc, s_v = _ScalarSpline(theta, p_pc), _ScalarSpline(theta, p_mc), _ScalarSpline(theta, v_mc)
    parts = [[_ScalarLinear(theta, row) for row in y] for y in (y_pc, y_mc)]
    area_cd = geometry.discharge_coefficient * geometry.flow_area_m2 / (6.0 * rpm)
    slope = fuelling.mass_kg / fuelling.duration_deg

    def rhs(th: float, state: FloatArray) -> list[float]:
        m_pc = float(state[0])
        elapsed = min(max(th - fuelling.start_deg, 0.0), fuelling.duration_deg)
        m_mc = start_mass + slope * elapsed - m_pc
        if m_pc <= 0.0 or m_mc <= 0.0:
            raise PhysicalBoundsError("The orifice integration produced a non-positive zone mass.")
        pp, pm = s_pc(th), s_mc(th)
        out = pp >= pm
        y = [f(th) for f in parts[0 if out else 1]]
        r = sum(yj * g.r for yj, g in zip(y, scalar))
        up, down = (pp, pm) if out else (pm, pp)
        t = pp * v_pc / (m_pc * r) if out else pm * s_v(th) / (m_mc * r)
        cp = sum(yj * g.cp(t) for yj, g in zip(y, scalar))
        flow = area_cd * up / math.sqrt(r * t) * _scalar_flow_function(down / up, cp / (cp - r))
        return [(-flow if out else flow) + (slope if fuelling.start_deg <= th < fuelling.end_deg else 0.0)]

    pieces, m = [], m0
    # The rate jumps at both ends of the injection: integrate the three parts separately.
    knots = [float(theta[0]), fuelling.start_deg, fuelling.end_deg, float(theta[-1])]
    for i, (a, b) in enumerate(zip(knots[:-1], knots[1:])):
        inside = theta[(theta >= a) & ((theta < b) if i < 2 else (theta <= b))]
        if b <= a:
            continue
        shifted = (lambda th, s, hi=b: rhs(min(th, math.nextafter(hi, -math.inf)), s))
        sol = solve_ivp(shifted, (a, b), [m], t_eval=np.unique(np.r_[inside, b]), method="LSODA", rtol=1e-9, atol=1e-14)
        if not sol.success:
            raise PhysicalBoundsError(f"Orifice mass integration failed: {sol.message}")
        m = float(sol.y[0, -1])
        pieces.append(sol.y[0, :inside.size])
    return np.asarray(np.concatenate(pieces), dtype=np.float64)
