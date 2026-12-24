"""Heat release with fuel injected into the closed cylinder.

The reference is a forward model that shares no equation with the analysis: it integrates the
temperature of an open system whose gas is counted species by species (air, unburned fuel,
products), and the pressure follows from the ideal-gas law. The analysis works with a premixed
charge without the fuel that is still to come (``docs/theory.md``, Section 3). Measured data: TNO
heavy-duty diesel engine (CC BY 4.0, see ``data/open_engines/README.md``).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline

from combusta import (
    DIESEL_SURROGATE,
    HYDROGEN,
    METHANE,
    CaseFileError,
    CycleTrace,
    DirectInjection,
    EngineCase,
    Fuel,
    FuelInjection,
    OperatingPoint,
    PhysicalBoundsError,
    PreChamberGeometry,
    SliderCrankGeometry,
    WallHeatTransfer,
    blend_fuels,
    compute_cycle_metrics,
    compute_heat_release,
    load_case,
    make_fuel_gas,
    make_product_mixture,
    make_reactant_mixture,
    manufactured_cycle,
    write_case_directory,
    write_validation_report,
)
from combusta.compression import check_compression_line
from combusta.report import analyze_case_pre_chamber, estimate_case_pressure_offset
from combusta.synthetic import manufactured_pre_chamber_cycle, write_pre_chamber_case_directory
from combusta.thermo.fuels import product_moles, reactant_moles
from combusta.thermo.nasa_polynomials import SPECIES_DB, NASAGasMixture

GEOM = SliderCrankGeometry(bore_m=0.086, stroke_m=0.086, conrod_m=0.143, compression_ratio=12.0)
R = 8.31446261815324
WINDOW = (-130.0, 140.0)
FUEL_T = 330.0
RAMP = np.linspace(0.0, 1.0, 81)


def smooth_injection(start: float, end: float, temperature: float = FUEL_T, share: float = 1.0) -> DirectInjection:
    """Parabolic rate, which the forward model integrates in closed form."""
    return DirectInjection(temperature, crank_angle_deg=tuple(start + RAMP * (end - start)),
                           relative_rate=tuple(RAMP * (1.0 - RAMP)), fuel_share=share)


@dataclass(frozen=True)
class Forward:
    """Forward cycle: the case for the analysis, the burned fraction of the fuel, and the energy it conserves."""

    case: EngineCase
    burned: np.ndarray
    fuel_mass: float
    energy_residual: float


def forward(fuel: Fuel, lam: float, injection: tuple[float, float], burn: tuple[float, float] = (-10.0, 35.0), *,
            share: float = 1.0, fuel_t: float = FUEL_T, enthalpy_shift: float = 0.0, wall_factor: float = 0.0,
            egr: float | None = None, humidity: float | None = None, start: float = -180.0,
            liquid: tuple[NASAGasMixture, float] | None = None) -> Forward:
    """Open single-zone cycle: smooth injection from ``injection[0]`` to ``[1]``, Wiebe burn from ``burn[0]`` for ``burn[1]`` deg.

    ``liquid`` is the gas model of the vapour and the enthalpy of the injected liquid [J/kg]; it evaporates at once.
    """
    y, w = egr or 0.0, humidity or 0.0
    prod = product_moles(fuel, lam, humidity_kg_per_kg=w)
    before = reactant_moles(fuel, lam, include_fuel_vapor=False, humidity_kg_per_kg=w)
    before = {k: before.get(k, 0.0) + y / (1.0 - y) * prod.get(k, 0.0) for k in set(before) | set(prod)}
    after = {k: before[k] - reactant_moles(fuel, lam, include_fuel_vapor=False, humidity_kg_per_kg=w).get(k, 0.0) + prod.get(k, 0.0)
             for k in before}
    names = sorted(before)
    m0 = np.array([before[k] * SPECIES_DB[k].molar_mass_kg_per_mol for k in names]) / fuel.molar_mass_kg_per_mol
    m1 = np.array([after[k] * SPECIES_DB[k].molar_mass_kg_per_mol for k in names]) / fuel.molar_mass_kg_per_mol
    assert m1.sum() == pytest.approx(m0.sum() + 1.0, rel=1e-3)  # mass: the fuel ends in the products
    gases = [SPECIES_DB[k] for k in names] + [make_fuel_gas(fuel) if liquid is None else liquid[0]]
    gas_r = np.array([R / g.molar_mass_kg_per_mol for g in gases])
    theta = np.arange(start, 150.01, 0.25)
    volume = GEOM.evaluate(theta).volume_m3
    t0, p0 = 330.0, 1.5e5
    held = np.append(m0, 1.0 - share)
    fuel_mass = p0 * volume[0] / (t0 * float(held @ gas_r))
    h_in = float(gases[-1].enthalpy(fuel_t)) + enthalpy_shift if liquid is None else liquid[1]
    model = WallHeatTransfer("hohenberg", multiplier=wall_factor or 1.0)

    def masses(x: float) -> tuple[np.ndarray, np.ndarray, float, float, float]:
        """Species masses and their rates, the injection rate, the injected and the burned fuel, per kg of fuel."""
        u = min(max((x - injection[0]) / (injection[1] - injection[0]), 0.0), 1.0)
        injected, rate = share * u * u * (3.0 - 2.0 * u), share * 6.0 * u * (1.0 - u) / (injection[1] - injection[0])
        z = min(max((x - burn[0]) / burn[1], 0.0), 1.0)
        norm = 1.0 - math.exp(-6.9)
        b = (1.0 - math.exp(-6.9 * z**2.5)) / norm
        db = 6.9 * 2.5 / burn[1] * z**1.5 * math.exp(-6.9 * z**2.5) / norm if 0.0 < z < 1.0 else 0.0
        unburned = 1.0 - share + injected - b
        assert unburned > -1e-9  # nothing burns before it is injected
        return np.append(m0 + b * (m1 - m0), unburned), np.append(db * (m1 - m0), rate - db), rate, injected, b

    def wall(x: float, p: float, v: float, t: float) -> float:
        if wall_factor == 0.0:
            return 0.0
        return float(model.loss_rate(np.array([x]), np.array([p]), np.array([v]), np.array([t]), geometry=GEOM, rpm=1500.0,
                                     wall_temperature_k=450.0)[0])

    def rhs(x: float, state: np.ndarray) -> list[float]:
        t = float(state[0])
        kin = GEOM.evaluate(np.array([x]))
        v, dv = float(kin.volume_m3[0]), float(kin.dv_dtheta_m3_per_deg[0])
        m, dm, rate = masses(x)[:3]
        energy = np.array([float(g.internal_energy(t)) for g in gases])
        capacity = fuel_mass * float(m @ np.array([float(g.cv(t)) for g in gases]))
        p = fuel_mass * float(m @ gas_r) * t / v
        return [(-p * dv - wall(x, p, v, t) + fuel_mass * (h_in * rate - float(dm @ energy))) / capacity]

    sol = solve_ivp(rhs, (theta[0], theta[-1]), [t0], t_eval=theta, rtol=1e-8, atol=1e-5, max_step=2.0)
    t = sol.y[0]
    states = [masses(x) for x in theta]
    m, injected, burned = (np.array([state[i] for state in states]) for i in (0, 3, 4))
    p = fuel_mass * (m @ gas_r) * t / volume
    loss = np.array([wall(*args) for args in zip(theta, p, volume, t)])
    energy = fuel_mass * sum(m[:, i] * g.internal_energy(t) for i, g in enumerate(gases))
    dv = GEOM.evaluate(theta).dv_dtheta_m3_per_deg
    residual = energy - energy[0] + CubicSpline(theta, p * dv + loss).antiderivative()(theta) - fuel_mass * h_in * injected
    mass = fuel_mass * float(m0.sum() + 1.0)
    op = OperatingPoint(rpm=1500.0, fuel=fuel, lambda_air=lam, fuel_mass_per_cycle_kg=fuel_mass, trapped_mass_kg=mass,
                        wall_temperature_k=450.0, residual_mass_fraction=egr, intake_humidity_kg_per_kg=humidity,
                        direct_injection=smooth_injection(*injection, fuel_t, share) if liquid is None else None)
    case = EngineCase(name="forward", source="synthetic", geometry=GEOM, operating_point=op, trace=CycleTrace(
        theta, p, volume_m3=volume, wall_heat_loss_j_per_deg=loss if wall_factor else None))
    return Forward(case, burned, fuel_mass, float(np.max(np.abs(residual))) / (fuel_mass * fuel.lhv_j_per_kg))


def without_injection(case: EngineCase) -> EngineCase:
    return replace(case, operating_point=replace(case.operating_point, direct_injection=None))


def true_angle(cycle: Forward, fraction: float) -> float:
    inside = (cycle.burned > 1e-9) & (cycle.burned < 1.0 - 1e-6)
    return float(np.interp(fraction, cycle.burned[inside], cycle.case.trace.crank_angle_deg[inside]))


CYCLES: dict[str, dict[str, Any]] = {
    "hydrogen, before the burn": {"fuel": HYDROGEN, "lam": 2.0, "injection": (-25.0, -8.0 - 2.0)},
    "hydrogen, during the burn": {"fuel": HYDROGEN, "lam": 2.0, "injection": (-12.0, 14.0), "burn": (-8.0, 45.0)},
    "hydrogen, early, wall loss": {"fuel": HYDROGEN, "lam": 3.0, "injection": (-120.0, -90.0), "wall_factor": 1.0},
    "methane, half premixed": {"fuel": METHANE, "lam": 1.4, "injection": (-30.0, -5.0), "share": 0.5},
    "blend, diluted, humid": {"fuel": blend_fuels([(HYDROGEN, 0.3), (METHANE, 0.7)], "energy"), "lam": 1.5,
                              "injection": (-40.0, -15.0), "egr": 0.2, "humidity": 0.012, "fuel_t": 400.0},
}


@pytest.fixture(scope="module", params=list(CYCLES))
def cycle(request: pytest.FixtureRequest) -> Forward:
    return forward(**CYCLES[request.param])


@pytest.mark.strict_audit
class TestForwardCycles:
    """The analysis returns what an independent open-system model put in."""

    def test_forward_model_conserves_energy(self, cycle: Forward) -> None:
        assert cycle.energy_residual < 2e-5

    def test_heat_release(self, cycle: Forward) -> None:
        metrics = compute_cycle_metrics(cycle.case, combustion_window_deg=WINDOW)
        op = cycle.case.operating_point
        assert op.trapped_mass_kg is not None
        expected = float(op.unburned_mixture().enthalpy(298.15) - op.burned_mixture().enthalpy(298.15)) * op.trapped_mass_kg
        assert metrics.values["q_gross"] == pytest.approx(expected, rel=2e-4)
        assert metrics.values["heat_release_fraction"] == pytest.approx(1.0, abs=2e-3)  # stated heating value
        for key, fraction in (("ca10", 0.1), ("ca50", 0.5), ("ca90", 0.9)):
            assert metrics.values[key] == pytest.approx(true_angle(cycle, fraction), abs=0.02)
        assert metrics.heat_release.mass_fraction_burned == pytest.approx(cycle.burned, abs=1e-3)

    def test_premixed_analysis_reads_the_injection_as_heat_release(self, cycle: Forward) -> None:
        closed = compute_cycle_metrics(without_injection(cycle.case), combustion_window_deg=WINDOW).values
        opened = compute_cycle_metrics(cycle.case, combustion_window_deg=WINDOW).values
        assert closed["q_gross"] / opened["q_gross"] - 1.0 > 0.005
        assert closed["ca50"] < opened["ca50"] - 0.03

    def test_temperature(self, cycle: Forward) -> None:
        """Before the burn, ``EngineCase.temperature_k`` is the temperature of the gas in the cylinder."""
        t = cycle.case.temperature_k()
        assert t[0] == pytest.approx(330.0, rel=2e-3)


def test_size_of_the_effect_for_hydrogen() -> None:
    """The numbers of docs/theory.md, Section 3: +3.2 to +4.6 % if the window contains the injection, 0 if it follows it."""
    for lam in (2.0, 3.0):
        errors = {}
        for injection in ((-140.0, -110.0), (-70.0, -50.0), (-25.0, -10.0)):
            case = without_injection(forward(HYDROGEN, lam, injection).case)
            errors[injection] = [compute_cycle_metrics(case, combustion_window_deg=w).values["heat_release_fraction"] - 1.0
                                 for w in (WINDOW, (-40.0, 90.0))]
        assert errors[(-140.0, -110.0)] == pytest.approx([0.032, 0.0], abs=1.5e-3)
        assert errors[(-70.0, -50.0)] == pytest.approx([0.043, 0.0], abs=1.5e-3)
        assert errors[(-25.0, -10.0)] == pytest.approx([0.043, 0.045], abs=1.5e-3)


def test_errors_of_the_injection_inputs() -> None:
    """Timing and shape of an injection inside the window hardly matter; 50 K of gas temperature are 0.65 % of the fuel energy."""
    case = forward(HYDROGEN, 2.0, (-25.0, -10.0)).case

    def released(injection: DirectInjection) -> float:
        changed = replace(case, operating_point=replace(case.operating_point, direct_injection=injection))
        return compute_cycle_metrics(changed, combustion_window_deg=WINDOW).values["heat_release_fraction"]

    right = released(smooth_injection(-25.0, -10.0))
    assert released(smooth_injection(-27.0, -12.0)) == pytest.approx(right, abs=5e-4)
    assert released(DirectInjection(FUEL_T, start_deg=-25.0, duration_deg=15.0)) == pytest.approx(right, abs=5e-4)
    assert released(smooth_injection(-25.0, -10.0, FUEL_T + 50.0)) - right == pytest.approx(-0.0065, abs=5e-4)
    assert released(smooth_injection(-25.0, -10.0, FUEL_T - 50.0)) - right == pytest.approx(0.0065, abs=5e-4)


def test_injection_before_the_compression_is_a_premixed_charge() -> None:
    """Once all fuel is in the cylinder, both analyses are the same equation."""
    cycle = forward(HYDROGEN, 2.0, (-178.0, -165.0))
    case = replace(cycle.case, operating_point=replace(cycle.case.operating_point, intake_valve_closing_deg=-160.0))
    opened, closed = (compute_cycle_metrics(c, combustion_window_deg=WINDOW).values for c in (case, without_injection(case)))
    assert opened["q_gross"] == pytest.approx(closed["q_gross"], rel=1e-12)
    assert opened["ca50"] == pytest.approx(closed["ca50"], abs=1e-9)
    premixed = manufactured_cycle("premixed", GEOM, HYDROGEN, lambda_air=2.0, rpm=1500.0).case
    long_before = replace(premixed, operating_point=replace(premixed.operating_point, direct_injection=DirectInjection(
        300.0, start_deg=-300.0, duration_deg=30.0)))
    assert compute_cycle_metrics(long_before).values["q_gross"] == pytest.approx(compute_cycle_metrics(premixed).values["q_gross"], rel=1e-12)


def test_correlation_and_temperature_trace() -> None:
    """The wall loss follows the temperature of the open system; a temperature trace gives the same heat release."""
    cycle = forward(HYDROGEN, 2.0, (-25.0, -10.0), wall_factor=1.0)
    trace = replace(cycle.case.trace, wall_heat_loss_j_per_deg=None)
    values = compute_cycle_metrics(replace(cycle.case, trace=trace, wall_heat_transfer=WallHeatTransfer("hohenberg")),
                                   combustion_window_deg=WINDOW).values
    traced = compute_cycle_metrics(cycle.case, combustion_window_deg=WINDOW)
    assert values["q_gross"] == pytest.approx(traced.values["q_gross"], rel=2e-4)
    assert values["wall_heat_loss"] == pytest.approx(traced.values["wall_heat_loss"], rel=1e-3)
    op, x = cycle.case.operating_point, cycle.burned
    injection = op.fuel_injection(trace.crank_angle_deg)
    assert injection is not None and op.trapped_mass_kg is not None and trace.volume_m3 is not None
    content = op.trapped_mass_kg * ((1.0 - x) * op.unburned_mixture().specific_gas_constant
                                    + x * op.burned_mixture().specific_gas_constant)
    content = content - injection.remaining_mass_kg * injection.fuel.specific_gas_constant
    with_t = replace(cycle.case, trace=replace(cycle.case.trace, temperature_k=trace.pressure_pa * trace.volume_m3 / content))
    assert compute_cycle_metrics(with_t, combustion_window_deg=WINDOW).values["q_gross"] == pytest.approx(
        traced.values["q_gross"], rel=2e-4)


def test_motored_cycle_with_injection() -> None:
    """Without a burn, the frozen composition with injected gas gives no heat release."""
    cycle = forward(HYDROGEN, 2.0, (-60.0, -40.0), burn=(149.0, 500.0))
    trace, op = cycle.case.trace, cycle.case.operating_point
    settings = {"dv_dtheta_m3_per_deg": GEOM.evaluate(trace.crank_angle_deg).dv_dtheta_m3_per_deg, "mixture": op.unburned_mixture(),
                "trapped_mass_kg": op.trapped_mass_kg}
    assert trace.volume_m3 is not None
    opened, closed = (compute_heat_release(trace.crank_angle_deg, trace.pressure_pa, trace.volume_m3, injection=i, **settings)
                      for i in (op.fuel_injection(trace.crank_angle_deg), None))
    energy = op.fuel_energy_per_cycle_j
    for released, premixed in ((opened.cumulative_gross_j, closed.cumulative_gross_j),
                               (opened.cumulative_net_j, closed.cumulative_net_j)):
        assert np.max(np.abs(released)) < 1e-4 * energy
        assert np.max(np.abs(premixed)) > 0.02 * energy


def test_enthalpy_of_the_fuel_before_the_injector() -> None:
    """A lower enthalpy, such as the latent heat of a liquid, enters the balance with its full amount."""
    shift = -0.5e6
    cycle = forward(METHANE, 1.6, (-25.0, -10.0), enthalpy_shift=shift)
    trace, op = cycle.case.trace, cycle.case.operating_point
    gas = op.fuel_injection(trace.crank_angle_deg)
    assert gas is not None and trace.volume_m3 is not None
    volume = trace.volume_m3

    def released(injection: FuelInjection) -> float:
        result = compute_heat_release(trace.crank_angle_deg, trace.pressure_pa, volume, mixture=op.unburned_mixture(),
                                      burned_mixture=op.burned_mixture(), trapped_mass_kg=op.trapped_mass_kg, injection=injection)
        return float(result.cumulative_gross_j[-1]) / op.fuel_energy_per_cycle_j

    right = released(replace(gas, enthalpy_j_per_kg=gas.enthalpy_j_per_kg + shift))
    assert right == pytest.approx(1.0, abs=2e-3)
    assert released(gas) - right == pytest.approx(shift / METHANE.lhv_j_per_kg, rel=0.03)


# Vapour of the diesel fuel: heat capacity of n-dodecane per mole, cp/R = sum a_i T^i, fitted within 0.2 % to
# nDodecane_Reitz.yaml of Cantera 3 (300 to 1000 K, and to 3000 K). Heat of vaporization of n-dodecane at 298.15 K
# (CoolProp 7), heat capacity of the liquid 2.3 kJ/(kg K).
VAPOUR_LOW = (-2.62182, 0.147238, -9.4397e-05, 3.07441e-08, -4.03602e-12)
VAPOUR_HIGH = (14.014, 0.104166, -5.32962e-05, 1.35539e-08, -1.37799e-12)
LATENT_HEAT, LIQUID_CP, LIQUID_T = 0.361e6, 2300.0, 350.0


def _diesel_vapour() -> tuple[NASAGasMixture, float]:
    """Gas model of the evaporated fuel and the enthalpy of the liquid at 298.15 K [J/kg], from the heating value."""
    molar = DIESEL_SURROGATE.molar_mass_kg_per_mol
    formation = {k: float(SPECIES_DB[k].enthalpy(298.15)) * SPECIES_DB[k].molar_mass_kg_per_mol for k in ("CO2", "H2O", "O2")}
    liquid = (12.0 * formation["CO2"] + 11.5 * formation["H2O"] - 17.75 * formation["O2"]) / molar + DIESEL_SURROGATE.lhv_j_per_kg

    def sensible(c: tuple[float, ...], t: float) -> float:
        return sum(a * t ** (i + 1) / (i + 1) for i, a in enumerate(c))

    low = (liquid + LATENT_HEAT) * molar / R - sensible(VAPOUR_LOW, 298.15)
    high = low + sensible(VAPOUR_LOW, 1000.0) - sensible(VAPOUR_HIGH, 1000.0)
    return NASAGasMixture("diesel vapour", molar, (*VAPOUR_LOW, low, 0.0), (*VAPOUR_HIGH, high, 0.0)), liquid  # type: ignore[arg-type]


def _mix(parts: list[tuple[float, NASAGasMixture]]) -> NASAGasMixture:
    moles = np.array([m / g.molar_mass_kg_per_mol for m, g in parts])
    share = moles / moles.sum()
    low, high = (tuple(float(v) for v in share @ np.array([getattr(g, k) for _, g in parts])) for k in ("low_coeffs", "high_coeffs"))
    return NASAGasMixture("mixture", sum(m for m, _ in parts) / float(moles.sum()), low, high)  # type: ignore[arg-type]


def _opened(theta: np.ndarray, p: np.ndarray, op: OperatingPoint, geometry: SliderCrankGeometry, injected: np.ndarray,
            model: WallHeatTransfer | None = None) -> tuple[float, float]:
    """Heat release over the fuel energy, and CA50, of a diesel cycle with the injected fuel in the balance."""
    vapour, liquid = _diesel_vapour()
    kin, window = geometry.evaluate(theta), (-25.0, 125.0)
    assert op.trapped_mass_kg is not None and op.lambda_air is not None
    fuel = op.trapped_mass_kg / (1.0 + op.lambda_air * DIESEL_SURROGATE.stoichiometric_afr)
    result = compute_heat_release(
        theta, p, kin.volume_m3, dv_dtheta_m3_per_deg=kin.dv_dtheta_m3_per_deg, trapped_mass_kg=op.trapped_mass_kg,
        mixture=_mix([(fuel, vapour), (op.trapped_mass_kg - fuel, make_reactant_mixture(DIESEL_SURROGATE, op.lambda_air))]),
        burned_mixture=make_product_mixture(DIESEL_SURROGATE, op.lambda_air), combustion_window_deg=window,
        dq_ht_j_per_deg=None if model is None else partial(model.loss_rate, theta, p, kin.volume_m3, geometry=geometry, rpm=op.rpm,
                                                           wall_temperature_k=450.0),
        injection=FuelInjection(vapour, fuel * injected, fuel, liquid + LIQUID_CP * (LIQUID_T - 298.15)))
    q = np.interp(window, theta, result.cumulative_gross_j)
    assert result.mass_fraction_burned is not None
    # The reference reaction burns vapour, which releases the latent heat in addition to the heating value.
    return (float(q[1] - q[0]) / (fuel * (DIESEL_SURROGATE.lhv_j_per_kg + LATENT_HEAT)),
            float(np.interp(0.5, result.mass_fraction_burned, theta)))


@pytest.mark.parametrize("lam", [1.5, 2.5, 4.0])
def test_size_of_the_effect_for_diesel(lam: float) -> None:
    """The closed charge overestimates the heat release by 0.8 to 1.0 %, and its CA50 is late by 0.8 to 1.4 deg."""
    vapour, liquid = _diesel_vapour()
    cycle = forward(DIESEL_SURROGATE, lam, (-10.0, 8.0), (-6.0, 55.0), liquid=(vapour, liquid + LIQUID_CP * (LIQUID_T - 298.15)))
    assert cycle.energy_residual < 2e-5
    trace, op = cycle.case.trace, cycle.case.operating_point
    closed = compute_cycle_metrics(cycle.case, combustion_window_deg=(-25.0, 125.0)).values
    released, ca50 = _opened(trace.crank_angle_deg, trace.pressure_pa, op, GEOM,
                             smooth_injection(-10.0, 8.0).injected_fraction(trace.crank_angle_deg))
    assert released == pytest.approx(1.0, abs=2e-3)
    assert ca50 == pytest.approx(true_angle(cycle, 0.5), abs=0.02)
    assert 0.008 < closed["heat_release_fraction"] - 1.0 < 0.010
    assert 0.75 < closed["ca50"] - ca50 < 1.5


@pytest.mark.strict_audit
def test_measured_diesel_engine() -> None:
    """At the five TNO diesel points the injection changes the heat release by less than 0.5 % of the fuel energy.

    4 to 18 % are not explained there, and the wall-loss factor that would close the balance is 1.4 to 2.2. The data set
    does not state the injection; it is assumed to start 4 or 8 deg before the first heat release and to last 10 to 30 deg.
    """
    folder = Path(__file__).parent / "data" / "open_engines" / "tno_diesel"
    traces, published = pd.read_csv(folder / "pressure.csv"), pd.read_csv(folder / "published.csv")
    geometry = SliderCrankGeometry(bore_m=0.170, stroke_m=0.180, conrod_m=0.3397, compression_ratio=14.0)
    theta = traces["Crank Angle [deg]"].to_numpy()
    inside = (theta >= -140.0) & (theta <= 130.0)
    theta, model = theta[inside], WallHeatTransfer("hohenberg")
    changes, angles = [], []
    for (_, row), first_heat in zip(published.iterrows(), (-3.8, -4.8, -6.2, -7.2, -7.8)):
        p = traces[f"{row['torque_nm']:.0f} Nm [bar]"].to_numpy()[inside] * 1e5
        mass = 1.03 * (row["fuel_kg_per_cycle"] + row["air_kg_per_cycle"])
        fuel = mass / (1.0 + row["lambda_air"] * DIESEL_SURROGATE.stoichiometric_afr)
        op = OperatingPoint(rpm=row["rpm"], fuel=DIESEL_SURROGATE, lambda_air=row["lambda_air"], wall_temperature_k=450.0,
                            trapped_mass_kg=mass, fuel_mass_per_cycle_kg=fuel)
        closed = compute_cycle_metrics(EngineCase(name="closed", source="test_bench", geometry=geometry, operating_point=op,
                                                  wall_heat_transfer=model, trace=CycleTrace(theta, p)),
                                       combustion_window_deg=(-25.0, 125.0)).values
        for lead, duration in ((4.0, 10.0), (8.0, 20.0), (4.0, 30.0)):
            released, ca50 = _opened(theta, p, op, geometry, np.clip((theta - first_heat + lead) / duration, 0.0, 1.0), model)
            changes.append(released - closed["heat_release_fraction"])
            angles.append(ca50 - closed["ca50"])
    assert -0.005 < min(changes) and max(changes) < 0.005
    assert -1.4 < min(angles) and max(angles) < 0.3


class TestDirectInjection:
    def test_injected_fraction(self) -> None:
        constant = DirectInjection(300.0, start_deg=-20.0, duration_deg=10.0)
        assert constant.injected_fraction([-30.0, -20.0, -17.5, -10.0, 5.0]) == pytest.approx([0.0, 0.0, 0.25, 1.0, 1.0])
        assert constant.window_deg == (-20.0, -10.0)
        # Triangle of area 10, then two samples without flow, then a rectangle-like pulse of area 2.5 + 5 + 2.5.
        table = DirectInjection(300.0, crank_angle_deg=(-40.0, -30.0, -20.0, -10.0, -5.0, 0.0, 5.0, 20.0),
                                relative_rate=(0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0))
        assert table.injected_fraction([-50.0, -35.0, -30.0, -20.0, -15.0, -5.0, 0.0, 2.5, 5.0, 30.0]) == pytest.approx(
            [0.0, 1.25 / 20, 0.25, 0.5, 0.5, 12.5 / 20, 17.5 / 20, 19.375 / 20, 1.0, 1.0])
        assert table.window_deg == (-40.0, 5.0)

    @pytest.mark.parametrize(("settings", "error", "message"), [
        ({}, ValueError, "either start_deg"),
        ({"start_deg": -20.0}, ValueError, "either start_deg"),
        ({"start_deg": -20.0, "relative_rate": (0.0, 1.0)}, ValueError, "either start_deg"),
        ({"start_deg": -20.0, "duration_deg": 5.0, "relative_rate": (0.0, 1.0)}, ValueError, "either start_deg"),
        ({"start_deg": -20.0, "duration_deg": 5.0, "crank_angle_deg": (0.0, 1.0), "relative_rate": (0.0, 1.0)}, ValueError, "either start_deg"),
        ({"start_deg": -20.0, "duration_deg": 0.0}, PhysicalBoundsError, "duration_deg"),
        ({"start_deg": math.nan, "duration_deg": 5.0}, PhysicalBoundsError, "start_deg"),
        ({"start_deg": -20.0, "duration_deg": 5.0, "fuel_share": 0.0}, PhysicalBoundsError, "fuel_share"),
        ({"start_deg": -20.0, "duration_deg": 5.0, "fuel_share": 1.1}, PhysicalBoundsError, "fuel_share"),
        ({"start_deg": -20.0, "duration_deg": 5.0, "fuel_temperature_k": 40.0}, PhysicalBoundsError, "fuel_temperature_k"),
        ({"crank_angle_deg": (0.0, 1.0, 2.0), "relative_rate": (0.0, 1.0)}, ValueError, "same length"),
        ({"crank_angle_deg": (0.0, 0.0), "relative_rate": (0.0, 1.0)}, ValueError, "increasing"),
        ({"crank_angle_deg": (0.0, 1.0), "relative_rate": (0.0, 0.0)}, PhysicalBoundsError, "relative_rate"),
        ({"crank_angle_deg": (0.0, 1.0), "relative_rate": (-1.0, 2.0)}, PhysicalBoundsError, "relative_rate"),
    ])
    def test_bad_input(self, settings: dict[str, Any], error: type[Exception], message: str) -> None:
        with pytest.raises(error, match=message):
            DirectInjection(**(dict[str, Any]({"fuel_temperature_k": 300.0}) | settings))

    def test_operating_point_needs_the_charge(self) -> None:
        injection = DirectInjection(300.0, start_deg=-20.0, duration_deg=5.0)
        pilot = blend_fuels([(HYDROGEN, 0.95), (DIESEL_SURROGATE, 0.05)], "energy")
        for fuel in (DIESEL_SURROGATE, pilot):
            with pytest.raises(ValueError, match="gaseous fuel"):
                OperatingPoint(rpm=1000.0, fuel=fuel, lambda_air=2.0, trapped_mass_kg=1e-3, direct_injection=injection)
        for missing in ("lambda_air", "trapped_mass_kg"):
            values = {"lambda_air": 2.0, "trapped_mass_kg": 1e-3, missing: None}
            with pytest.raises(ValueError, match="needs lambda_air and trapped_mass_kg"):
                OperatingPoint(rpm=1000.0, fuel=HYDROGEN, direct_injection=injection, **values)

    def test_no_fuel_before_the_injection(self) -> None:
        """The remaining fuel leaves exactly the air and the residual gas of the charge."""
        op = OperatingPoint(rpm=1000.0, fuel=HYDROGEN, lambda_air=2.0, trapped_mass_kg=1e-3, residual_mass_fraction=0.1,
                            intake_humidity_kg_per_kg=0.01, direct_injection=DirectInjection(300.0, start_deg=-20.0, duration_deg=5.0))
        injection = op.fuel_injection(np.array([-30.0, 0.0]))
        assert injection is not None
        air_and_residual = make_reactant_mixture(HYDROGEN, 2.0, include_fuel_vapor=False, burned_gas_mass_fraction=0.1, humidity_kg_per_kg=0.01)
        t, m = 700.0, 1e-3
        rest = injection.remaining_mass_kg
        assert rest[1] == 0.0
        fuel_moles = rest[0] / HYDROGEN.molar_mass_kg_per_mol
        charge = reactant_moles(HYDROGEN, 2.0, burned_gas_mass_fraction=0.1, humidity_kg_per_kg=0.01)
        assert fuel_moles / (m / op.unburned_mixture().molar_mass_kg_per_mol) == pytest.approx(1.0 / sum(charge.values()), rel=1e-3)
        energy = m * float(op.unburned_mixture().internal_energy(t)) - rest[0] * float(injection.fuel.internal_energy(t))
        assert energy / (m - rest[0]) == pytest.approx(float(air_and_residual.internal_energy(t)), abs=500.0)
        moles = m / op.unburned_mixture().molar_mass_kg_per_mol - fuel_moles
        assert (m - rest[0]) / moles == pytest.approx(air_and_residual.molar_mass_kg_per_mol, rel=1e-3)

    def test_heat_release_checks(self) -> None:
        case = manufactured_cycle("c", GEOM, HYDROGEN, lambda_air=2.0, rpm=1500.0).case
        op, tr = case.operating_point, case.trace
        gas, mass = make_fuel_gas(HYDROGEN), np.zeros_like(tr.crank_angle_deg)
        settings = {"mixture": op.unburned_mixture(), "burned_mixture": op.burned_mixture()}
        assert tr.volume_m3 is not None
        args = (tr.crank_angle_deg, tr.pressure_pa, tr.volume_m3)
        good = FuelInjection(gas, mass, 1e-6, 0.0)
        with pytest.raises(ValueError, match="needs trapped_mass_kg"):
            compute_heat_release(*args, temperature_k=tr.temperature_k, injection=good, **settings)
        with pytest.raises(ValueError, match="composition_change"):
            compute_heat_release(*args, trapped_mass_kg=1e-3, composition_change=False, injection=good, **settings)
        with pytest.raises(ValueError, match="shape"):
            compute_heat_release(*args, trapped_mass_kg=1e-3, injection=replace(good, injected_mass_kg=mass[1:]), **settings)
        with pytest.raises(PhysicalBoundsError, match="smaller than trapped_mass_kg"):
            compute_heat_release(*args, trapped_mass_kg=1e-6, injection=good, **settings)
        bad: dict[str, Any]
        for bad in ({"total_mass_kg": 0.0}, {"enthalpy_j_per_kg": math.nan}, {"injected_mass_kg": np.array([1e-6, 0.0])},
                    {"injected_mass_kg": np.array([0.0, 2e-6])}, {"injected_mass_kg": np.array([-1e-6, 0.0])}):
            with pytest.raises(PhysicalBoundsError):
                replace(good, **bad)
        with pytest.raises(PhysicalBoundsError, match="no gas model"):
            make_fuel_gas(DIESEL_SURROGATE)


class TestCaseFilesAndReports:
    @pytest.mark.parametrize("injection", [DirectInjection(320.0, start_deg=-60.0, duration_deg=20.0, fuel_share=0.8),
                                           smooth_injection(-25.0, -10.0)], ids=["constant", "table"])
    def test_written_case(self, injection: DirectInjection, tmp_path: Path) -> None:
        case = forward(HYDROGEN, 2.0, (-25.0, -10.0)).case
        case = replace(case, operating_point=replace(case.operating_point, direct_injection=injection))
        loaded = load_case(write_case_directory(case, tmp_path)).case
        assert loaded.operating_point == case.operating_point
        assert compute_cycle_metrics(loaded).values["q_gross"] == pytest.approx(compute_cycle_metrics(case).values["q_gross"], rel=1e-8)

    @pytest.mark.parametrize(("table", "message"), [
        ("fuel_temperature_k = 300.0\nstart_deg = -20.0", "either start_deg"),
        ("start_deg = -20.0\nduration_deg = 5.0", "fuel_temperature_k"),
        ("fuel_temperature_k = 300.0\nstart_deg = -20.0\nduration_deg = 5.0\nmass_kg = 1e-5", "unknown key"),
        ("fuel_temperature_k = 300.0\ncrank_angle_deg = -20.0\nrelative_rate = [0.0, 1.0]", "list of numbers"),
        ('fuel_temperature_k = 300.0\ncrank_angle_deg = [-20.0, "a"]\nrelative_rate = [0.0, 1.0]', "must be a number"),
    ])
    def test_errors_name_the_cause(self, table: str, message: str, tmp_path: Path) -> None:
        path = write_case_directory(manufactured_cycle("c", GEOM, HYDROGEN, lambda_air=2.0, rpm=1500.0, resolution_deg=1.0).case, tmp_path)
        text = path.read_text(encoding="utf-8")
        path.write_text(text.replace("\n[trace]", f"\n[operating_point.direct_injection]\n{table}\n\n[trace]"), encoding="utf-8")
        with pytest.raises(CaseFileError, match=message):
            load_case(path)
        path.write_text(text.replace("[operating_point]", "[operating_point]\ndirect_injection = 3"), encoding="utf-8")
        with pytest.raises(CaseFileError, match="must be a table"):
            load_case(path)

    def test_pre_chamber_is_refused(self, tmp_path: Path) -> None:
        chamber = PreChamberGeometry(volume_m3=1.0e-6, orifice_count=6, orifice_diameter_m=1.2e-3, discharge_coefficient=0.7)
        path = write_pre_chamber_case_directory(
            manufactured_pre_chamber_cycle(GEOM, chamber, HYDROGEN, lambda_air=2.0, rpm=1500.0), GEOM, chamber, tmp_path,
            name="pc", fuel_key="hydrogen", lambda_air=2.0)
        loaded = load_case(path)
        injection = DirectInjection(300.0, start_deg=-60.0, duration_deg=5.0)
        op = replace(loaded.case.operating_point, direct_injection=injection, trapped_mass_kg=loaded.case.operating_point.trapped_mass_kg or 1e-3)
        changed = replace(loaded, case=replace(loaded.case, operating_point=op))
        with pytest.raises(ValueError, match="no direct injection"):
            analyze_case_pre_chamber(changed)
        with pytest.raises(ValueError, match="no direct injection"):
            estimate_case_pressure_offset(changed, (-100.0, -40.0))
        text = path.read_text(encoding="utf-8")
        table = "\n[operating_point.direct_injection]\nfuel_temperature_k = 300.0\nstart_deg = -60.0\nduration_deg = 5.0\n\n[trace]"
        path.write_text(text.replace("\n[trace]", table), encoding="utf-8")
        with pytest.raises(CaseFileError, match="direct_injection"):
            load_case(path)

    def test_notes_and_validation(self, tmp_path: Path) -> None:
        case = forward(HYDROGEN, 2.0, (-25.0, -10.0)).case
        assert any("fuel injected between -25 and -10 deg ATDC at 330 K" in n for n in compute_cycle_metrics(case).notes)
        half = replace(case.operating_point, direct_injection=DirectInjection(300.0, start_deg=-20.0, duration_deg=5.0, fuel_share=0.5))
        assert "50 % of the fuel injected between -20 and -15 deg ATDC at 300 K" in half.describe_charge()
        simulation = write_case_directory(case, tmp_path / "s")
        experiment = write_case_directory(replace(without_injection(case), source="test_bench"), tmp_path / "d")
        assert "direct injection ([operating_point.direct_injection])" in write_validation_report(
            simulation, experiment, tmp_path / "v").markdown

    def test_compression_check_ends_at_the_injection(self) -> None:
        """Injected gas raises the pressure, which must not be read as a wrong compression ratio."""
        case = forward(HYDROGEN, 1.2, (-70.0, -45.0), start=-170.0).case
        assert check_compression_line(case, combustion_start_deg=-20.0) is None
        assert check_compression_line(without_injection(case), combustion_start_deg=-20.0) is not None
