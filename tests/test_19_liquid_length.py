"""Liquid-length scaling law of Siebers (1999, SAE 1999-01-0528).

The fuel below is a synthetic single-component fuel with Clausius-Clapeyron vapour
pressure and constant heat capacity and heat of vaporization. Its numbers are of the
order of a C16 alkane but are not property data; the tests check the structure of the
law and the trends Siebers reports, not absolute liquid lengths.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from combusta.exceptions import PhysicalBoundsError
from combusta.spray import (
    SIEBERS_B,
    SIEBERS_B_THEORETICAL,
    FuelVaporizationProperties,
    dimensionless_liquid_length,
    fuel_ambient_flow_ratio,
    liquid_length_from_b,
    siebers_liquid_length,
    siebers_saturation_state,
    siebers_spreading_angle_deg,
)
from combusta.thermo.nasa_polynomials import DRY_AIR

R_U = 8.314462618
M_F, T_BOIL, P_REF, H_VAP, CP_L = 0.226, 560.0, 101_325.0, 2.3e5, 2.4e3


def _toy_fuel(name: str = "toy-C16", t_boil: float = T_BOIL) -> FuelVaporizationProperties:
    return FuelVaporizationProperties(
        name=name,
        molar_mass_kg_per_mol=M_F,
        saturation_pressure_pa=lambda t: P_REF * math.exp(-H_VAP * M_F / R_U * (1.0 / t - 1.0 / t_boil)),
        liquid_enthalpy_j_per_kg=lambda t: CP_L * (t - 298.15),
        vapor_enthalpy_j_per_kg=lambda t: CP_L * (t - 298.15) + H_VAP,
    )


GEOMETRY = dict(nozzle_diameter_m=246e-6, rho_fuel_kg_m3=700.0, spreading_angle_deg=14.0, ca=0.86)


class TestDimensionlessLaw:
    @pytest.mark.parametrize("x_tilde", [0.05, 0.5, 2.0, 10.0])
    def test_eq17_from_mass_and_momentum_balances(self, x_tilde: float) -> None:
        """Eqs. 14-16: m_f U_f = (m_f + m_a) U, m_a = rho_a A U  ->  r^2 + r = 4 x~^2, r = m_a/m_f."""
        r = (-1.0 + math.sqrt(1.0 + 16.0 * x_tilde**2)) / 2.0
        assert r * (r + 1.0) == pytest.approx(4.0 * x_tilde**2, rel=1e-12)
        assert float(fuel_ambient_flow_ratio(x_tilde)) == pytest.approx(1.0 / r, rel=1e-12)

    @pytest.mark.parametrize("big_b", [0.1, 0.35, 1.2, 5.0])
    def test_theoretical_b_inverts_eq17(self, big_b: float) -> None:
        """With b = 0.25, L~ is the distance at which m_f/m_a has fallen to B."""
        l_tilde = float(dimensionless_liquid_length(big_b, SIEBERS_B_THEORETICAL))
        assert float(fuel_ambient_flow_ratio(l_tilde)) == pytest.approx(big_b, rel=1e-12)

    def test_range_described_by_heywood(self) -> None:
        """Heywood (2018, Ch. 10): B of about 0.2 to 1.7 gives L/x+ of about 5 to 1."""
        assert 4.0 < float(dimensionless_liquid_length(0.2)) < 5.5
        assert 0.6 < float(dimensionless_liquid_length(1.7)) < 1.2

    def test_dimensional_form_eq18b(self) -> None:
        res = liquid_length_from_b(0.5, rho_ambient_kg_m3=14.8, **GEOMETRY)
        expected = (SIEBERS_B / 0.66 * math.sqrt(700.0 / 14.8) * math.sqrt(0.86) * 246e-6
                    / math.tan(math.radians(7.0)) * math.sqrt((2.0 / 0.5 + 1.0) ** 2 - 1.0))
        assert res.liquid_length_m == pytest.approx(expected, rel=1e-13)
        assert res.liquid_length_m == pytest.approx(res.x_plus_m * res.dimensionless_liquid_length, rel=1e-14)
        doubled = liquid_length_from_b(0.5, rho_ambient_kg_m3=14.8, **{**GEOMETRY, "nozzle_diameter_m": 492e-6})
        assert doubled.liquid_length_m == pytest.approx(2.0 * res.liquid_length_m, rel=1e-13)


class TestSpreadingAngle:
    def test_eq_a2(self) -> None:
        theta = siebers_spreading_angle_deg(7.0, 700.0)
        expected = 0.26 * (0.01**0.19 - 0.0043 * 10.0)
        assert math.tan(math.radians(theta / 2.0)) == pytest.approx(expected, rel=1e-13)
        scaled = siebers_spreading_angle_deg(7.0, 700.0, c=0.276)
        assert math.tan(math.radians(scaled / 2.0)) == pytest.approx(expected * 0.276 / 0.26, rel=1e-13)

    def test_angle_grows_with_density_ratio(self) -> None:
        angles = [siebers_spreading_angle_deg(r * 700.0, 700.0) for r in (0.005, 0.01, 0.03, 0.1)]
        assert all(b > a for a, b in zip(angles, angles[1:]))

    def test_rejects_invalid(self) -> None:
        with pytest.raises(PhysicalBoundsError):
            siebers_spreading_angle_deg(800.0, 700.0)
        with pytest.raises(PhysicalBoundsError):
            siebers_spreading_angle_deg(1e-6, 700.0)  # second term dominates: no angle


class TestSaturationState:
    def test_both_sides_of_eq8_agree(self) -> None:
        fuel = _toy_fuel()
        state = siebers_saturation_state(ambient_temperature_k=1000.0, ambient_pressure_pa=4.3e6,
                                         fuel_temperature_k=438.0, fuel=fuel)
        t_s, p_s = state.saturation_temperature_k, state.fuel_partial_pressure_pa
        assert 438.0 * 0.5 < t_s < 1000.0 and 0.0 < p_s < 4.3e6
        b_eos = p_s * M_F / ((4.3e6 - p_s) * DRY_AIR.molar_mass_kg_per_mol)
        h = lambda t: float(DRY_AIR.enthalpy(np.array([t]))[0])  # noqa: E731
        b_energy = (h(1000.0) - h(t_s)) / (fuel.vapor_enthalpy_j_per_kg(t_s) - fuel.liquid_enthalpy_j_per_kg(438.0))
        assert state.b_ratio == pytest.approx(b_eos, rel=1e-12)
        assert state.b_ratio == pytest.approx(b_energy, rel=1e-8)

    def test_trends_reported_by_siebers(self) -> None:
        """Liquid length falls with ambient temperature and density (Siebers, 1999, Figs. 5-7)."""
        fuel = _toy_fuel()

        def length(t_a: float, rho_a: float) -> float:
            p_a = rho_a * DRY_AIR.specific_gas_constant * t_a
            return siebers_liquid_length(ambient_temperature_k=t_a, ambient_pressure_pa=p_a, fuel_temperature_k=438.0,
                                         fuel=fuel, rho_ambient_kg_m3=rho_a, **GEOMETRY).liquid_length_m

        by_temperature = [length(t, 14.8) for t in (700.0, 850.0, 1000.0, 1300.0)]
        by_density = [length(1000.0, r) for r in (7.3, 14.8, 30.2, 59.0)]
        assert all(b < a for a, b in zip(by_temperature, by_temperature[1:]))
        assert all(b < a for a, b in zip(by_density, by_density[1:]))

    def test_less_volatile_fuel_penetrates_further(self) -> None:
        args = dict(ambient_temperature_k=1000.0, ambient_pressure_pa=4.3e6, fuel_temperature_k=438.0,
                    rho_ambient_kg_m3=14.8, **GEOMETRY)
        volatile = siebers_liquid_length(fuel=_toy_fuel("light", 500.0), **args)
        heavy = siebers_liquid_length(fuel=_toy_fuel("heavy", 600.0), **args)
        assert heavy.liquid_length_m > volatile.liquid_length_m
        assert volatile.saturation is not None and volatile.saturation.b_ratio > 0.0

    def test_fuel_boiling_below_ambient_temperature(self) -> None:
        """At low pressure the vapour pressure reaches P_a below T_a; T_s stays below T_boil(P_a)."""
        fuel = _toy_fuel()
        state = siebers_saturation_state(ambient_temperature_k=900.0, ambient_pressure_pa=2.0e5,
                                         fuel_temperature_k=300.0, fuel=fuel)
        assert state.fuel_partial_pressure_pa < 2.0e5

    def test_rejects_cold_ambient(self) -> None:
        with pytest.raises(PhysicalBoundsError):
            siebers_saturation_state(ambient_temperature_k=400.0, ambient_pressure_pa=4e6,
                                     fuel_temperature_k=438.0, fuel=_toy_fuel())
