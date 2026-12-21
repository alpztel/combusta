"""Exergy budget of a charge that burns from unburned to burned gas (issue #50).

References: Gibbs energy of formation of water vapour (NIST-JANAF) for the reaction
exergy; the entropy balance evaluated from the end states with species sums written out
here; manufactured cycles whose heat release equals the heat of combustion of the charge.
"""

from __future__ import annotations

from dataclasses import replace
import math
import warnings

import numpy as np
import pytest
from scipy.integrate import trapezoid
from scipy.optimize import brentq

from combusta import (
    HYDROGEN,
    ISO_OCTANE,
    METHANE,
    ReactingCharge,
    SliderCrankGeometry,
    compute_exergy_cycle_budget,
    compute_exergy_rates,
    compute_reacting_exergy_rates,
    make_reactant_mixture,
    manufactured_cycle,
)
from combusta.exceptions import PhysicalBoundsError
from combusta.exergy.dead_state import DeadStateConditions
from combusta.thermo.fuels import product_moles, reactant_moles
from combusta.thermo.nasa_polynomials import SPECIES_DB

R_U = 8.314462618
P_REF = 101325.0
T_WALL = 450.0
GEOM = SliderCrankGeometry(bore_m=0.086, stroke_m=0.086, conrod_m=0.145, compression_ratio=12.0)
CHARGES = [(HYDROGEN, 2.0), (HYDROGEN, 1.0), (HYDROGEN, 0.8), (METHANE, 1.0), (METHANE, 1.6)]
SEA_LEVEL = DeadStateConditions.from_altitude(0.0)


def entropy(moles: dict[str, float], t: float, p: float) -> float:
    """Entropy per unit mass of an ideal-gas mixture from its species at their partial pressures."""
    total = sum(moles.values())
    mass = sum(n * SPECIES_DB[k].molar_mass_kg_per_mol for k, n in moles.items())
    s = 0.0
    for k, n in moles.items():
        if n > 0.0:
            c = SPECIES_DB[k].low_coeffs if t < 1000.0 else SPECIES_DB[k].high_coeffs
            s += n * R_U * (c[0] * math.log(t) + c[1] * t + c[2] * t**2 / 2 + c[3] * t**3 / 3 + c[4] * t**4 / 4 + c[6]
                            - math.log(n / total * p / P_REF))
    return s / mass


def complete_cycle(fuel, lam: float):
    """Manufactured cycle that releases the heat of combustion of its whole charge."""
    charge = ReactingCharge.from_fuel(fuel, lam)
    fuel_fraction = 1.0 / (1.0 + lam * fuel.stoichiometric_afr)
    efficiency = min(1.0, charge.heat_of_combustion_j_per_kg / (fuel_fraction * fuel.lhv_j_per_kg))
    cycle = manufactured_cycle("c", GEOM, fuel, lambda_air=lam, rpm=2000.0, wall_heat_loss_j=60.0,
                               combustion_efficiency=efficiency)
    return charge, cycle


def masses(cycle) -> tuple[float, float]:
    """Trapped mass and fuel mass [kg]."""
    op = cycle.case.operating_point
    assert op.trapped_mass_kg is not None and op.fuel_mass_per_cycle_kg is not None
    return op.trapped_mass_kg, op.fuel_mass_per_cycle_kg


def rates_of(charge, cycle, dead_state=SEA_LEVEL):
    tr = cycle.case.trace
    kin = GEOM.evaluate(tr.crank_angle_deg)
    return compute_reacting_exergy_rates(
        tr.crank_angle_deg, tr.pressure_pa, tr.temperature_k, kin.volume_m3, kin.dv_dtheta_m3_per_deg,
        cycle.gross_heat_release_j_per_deg, tr.wall_heat_loss_j_per_deg, dead_state,
        masses(cycle)[0], T_WALL, charge=charge)


@pytest.mark.strict_audit
class TestReactionExergy:
    def test_hydrogen_from_the_gibbs_energy_of_formation(self) -> None:
        """H2 + 1/2 O2 -> H2O(g): 228.57 kJ/mol (NIST-JANAF, 1 bar), plus the mixing terms of both gases."""
        t0, p0 = 298.15, 101325.0
        dead = replace(SEA_LEVEL, t0_k=t0, p0_pa=p0)
        reactants, products = reactant_moles(HYDROGEN, 2.0), product_moles(HYDROGEN, 2.0)

        def mixing(moles: dict[str, float]) -> float:
            total = sum(moles.values())
            return sum(n * math.log(n / total * p0 / 1.0e5) for n in moles.values() if n > 0.0)

        exergy = 228.57e3 + R_U * t0 * (mixing(reactants) - mixing(products))
        mass = sum(n * SPECIES_DB[k].molar_mass_kg_per_mol for k, n in reactants.items())
        charge = ReactingCharge.from_fuel(HYDROGEN, 2.0)
        assert charge.reaction_exergy_j_per_kg(dead) * mass == pytest.approx(exergy, rel=1e-3)
        assert charge.exergy_factor(dead) == pytest.approx(exergy / 241.83e3, rel=1e-3)

    @pytest.mark.parametrize("fuel, lam", CHARGES)
    def test_entropies_equal_the_species_sums(self, fuel, lam: float) -> None:
        charge = ReactingCharge.from_fuel(fuel, lam)
        for t, p in ((288.15, 1.0e5), (900.0, 3.0e6), (2200.0, 6.0e6)):
            assert float(charge.unburned_entropy(t, p)) == pytest.approx(entropy(reactant_moles(fuel, lam), t, p), rel=1e-10)
            assert float(charge.burned_entropy(t, p)) == pytest.approx(entropy(product_moles(fuel, lam), t, p), rel=1e-10)

    def test_thermomechanical_exergy_is_zero_at_the_dead_state(self) -> None:
        charge, x = ReactingCharge.from_fuel(HYDROGEN, 2.0), np.array([0.0, 0.4, 1.0])
        t0, p0, m = SEA_LEVEL.t0_k, SEA_LEVEL.p0_pa, 5.0e-4
        r = (1.0 - x) * charge.unburned.specific_gas_constant + x * charge.burned.specific_gas_constant
        e = charge.thermomechanical_exergy(np.full(3, t0), np.full(3, p0), m * r * t0 / p0, x, SEA_LEVEL, m)
        np.testing.assert_allclose(e, 0.0, atol=1e-9)


@pytest.mark.strict_audit
class TestBudget:
    @pytest.mark.parametrize("altitude_m", [0.0, 9144.0])
    @pytest.mark.parametrize("fuel, lam", CHARGES)
    def test_balance_closes_on_burning_cycles(self, fuel, lam: float, altitude_m: float) -> None:
        """2.7-5 % of the fuel exergy stayed open with dry air as the only gas."""
        charge, cycle = complete_cycle(fuel, lam)
        dead, (mass, fuel_mass) = DeadStateConditions.from_altitude(altitude_m), masses(cycle)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            budget = compute_exergy_cycle_budget(rates_of(charge, cycle, dead), fuel_mass,
                                                 fuel.lhv_j_per_kg, charge.exergy_factor(dead))
        assert budget.closure_error_j < 2.0e-4 * budget.e_released_j
        assert budget.e_released_j == pytest.approx(charge.reaction_exergy_j_per_kg(dead) * mass, rel=2e-4)

    @pytest.mark.parametrize("fuel, lam", CHARGES)
    def test_destruction_is_the_entropy_generated_between_the_end_states(self, fuel, lam: float) -> None:
        charge, cycle = complete_cycle(fuel, lam)
        tr, (m, _) = cycle.case.trace, masses(cycle)
        assert tr.temperature_k is not None and tr.wall_heat_loss_j_per_deg is not None
        s1 = entropy(reactant_moles(fuel, lam), float(tr.temperature_k[0]), float(tr.pressure_pa[0]))
        s2 = entropy(product_moles(fuel, lam), float(tr.temperature_k[-1]), float(tr.pressure_pa[-1]))
        generated = m * (s2 - s1) + float(trapezoid(tr.wall_heat_loss_j_per_deg, tr.crank_angle_deg)) / T_WALL
        rates = rates_of(charge, cycle)
        assert rates.cumulative_exergy_destruction_j[-1] == pytest.approx(SEA_LEVEL.t0_k * generated, rel=3e-4)
        # Never negative, except where the prescribed loss flows from a gas colder than the wall.
        assert float(rates.exergy_destruction_rate_j_per_deg[tr.temperature_k > T_WALL].min()) > -1e-9

    def test_adiabatic_combustion_at_constant_volume(self) -> None:
        """No work and no heat: the released exergy is stored or destroyed, and U stays constant."""
        charge, m, v = ReactingCharge.from_fuel(HYDROGEN, 2.0), 5.0e-4, 5.0e-5
        x = np.linspace(0.0, 1.0, 401)
        gas_u, gas_b = charge.unburned, charge.burned
        u0 = float(gas_u.internal_energy(800.0))
        t = np.array([brentq(lambda tt: (1 - f) * float(gas_u.internal_energy(tt)) + f * float(gas_b.internal_energy(tt)) - u0,
                             700.0, 4000.0, xtol=1e-10) for f in x])
        p = m * ((1 - x) * gas_u.specific_gas_constant + x * gas_b.specific_gas_constant) * t / v
        zeros = np.zeros_like(x)
        dq = np.full_like(x, m * charge.heat_of_combustion_j_per_kg)  # per unit of x
        r = compute_reacting_exergy_rates(x, p, t, np.full_like(x, v), zeros, dq, zeros, SEA_LEVEL, m, T_WALL, charge=charge)
        s1 = entropy(reactant_moles(HYDROGEN, 2.0), float(t[0]), float(p[0]))
        s2 = entropy(product_moles(HYDROGEN, 2.0), float(t[-1]), float(p[-1]))
        assert r.cumulative_exergy_destruction_j[-1] == pytest.approx(SEA_LEVEL.t0_k * m * (s2 - s1), rel=1e-4)
        stored = r.thermomechanical_exergy_j[-1] - r.thermomechanical_exergy_j[0]
        released = charge.reaction_exergy_j_per_kg(SEA_LEVEL) * m
        assert stored + r.cumulative_exergy_destruction_j[-1] == pytest.approx(released, rel=1e-5)

    def test_reduces_to_the_constant_composition_budget(self) -> None:
        """Burned gas that differs only in its formation enthalpy: the former equations with phi = 1."""
        air = make_reactant_mixture(HYDROGEN, 2.0)
        shift = -5000.0
        burned = replace(air, low_coeffs=(*air.low_coeffs[:5], air.low_coeffs[5] + shift, air.low_coeffs[6]),
                         high_coeffs=(*air.high_coeffs[:5], air.high_coeffs[5] + shift, air.high_coeffs[6]))
        charge = ReactingCharge(unburned=air, burned=burned, unburned_mixing_entropy_j_per_kg_k=40.0,
                                burned_mixing_entropy_j_per_kg_k=40.0)
        theta = np.arange(-100.0, 100.5, 0.5)
        kin = GEOM.evaluate(theta)
        m = 5.0e-4
        t = 600.0 + 900.0 * np.exp(-0.5 * ((theta - 15.0) / 25.0) ** 2)
        p = m * air.specific_gas_constant * t / kin.volume_m3
        dq = 0.4 * m * charge.heat_of_combustion_j_per_kg * np.exp(-0.5 * ((theta - 5.0) / 10.0) ** 2) / 25.0
        dw = np.full_like(theta, 0.4)
        args = (theta, p, t, kin.volume_m3, kin.dv_dtheta_m3_per_deg, dq, dw, SEA_LEVEL, m, T_WALL)
        new = compute_reacting_exergy_rates(*args, charge=charge)
        old = compute_exergy_rates(*args, 1.0, gas_mixture=air)
        assert charge.exergy_factor(SEA_LEVEL) == pytest.approx(1.0, rel=1e-12)
        for name in ("exergy_destruction_rate_j_per_deg", "combustion_source_exergy_rate_j_per_deg"):
            np.testing.assert_allclose(getattr(new, name), getattr(old, name), rtol=1e-9, atol=1e-8, err_msg=name)
        # The former function also removes the small entropy step of the polynomials at 1000 K.
        np.testing.assert_allclose(new.thermomechanical_exergy_j, old.thermomechanical_exergy_j, rtol=1e-6)
        np.testing.assert_allclose(new.balance_residual_rate_j_per_deg, old.balance_residual_rate_j_per_deg, atol=1e-3)


@pytest.mark.unit
class TestLimits:
    def test_liquid_fuel_without_vapour_data_is_rejected(self) -> None:
        with pytest.raises(PhysicalBoundsError, match="vapor_species"):
            ReactingCharge.from_fuel(ISO_OCTANE, 1.2)

    def test_more_heat_than_the_charge_holds_is_rejected(self) -> None:
        charge, cycle = complete_cycle(HYDROGEN, 2.0)
        with pytest.raises(PhysicalBoundsError, match="heat of combustion"):
            rates_of(charge, replace(cycle, gross_heat_release_j_per_deg=1.2 * cycle.gross_heat_release_j_per_deg))

    def test_inconsistent_heat_release_does_not_close(self) -> None:
        charge, cycle = complete_cycle(HYDROGEN, 2.0)
        rates = rates_of(charge, replace(cycle, gross_heat_release_j_per_deg=0.9 * cycle.gross_heat_release_j_per_deg))
        with pytest.warns(UserWarning, match="does not close"):
            compute_exergy_cycle_budget(rates, masses(cycle)[1], HYDROGEN.lhv_j_per_kg,
                                        charge.exergy_factor(SEA_LEVEL))
