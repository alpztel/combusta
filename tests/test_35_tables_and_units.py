"""Constant tables and displayed units against exact definitions and NIST data.

A sample of deliberate errors (one constant changed by 2 %, or one operator swapped) showed
that several table entries and unit factors could be wrong without a failing test. Here
every entry is compared with its definition (BIPM SI brochure) or with the NIST Chemistry
WebBook (molar masses, enthalpies of formation), written out independently of the package.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from combusta import (
    HYDROGEN,
    ISO_OCTANE,
    METHANE,
    PressureMeasurementUncertainty,
    SliderCrankGeometry,
    compare_cases,
    compute_imep,
    manufactured_cycle,
    pressure_measurement_uncertainty,
)
from combusta import constants
from combusta.emissions import SPECIES_MOLAR_MASS, UNBURNED_SPECIES_LHV
from combusta.io.forte_summary import _TO_SI

PI = 3.141592653589793
UNIT_TABLES = {
    "PRESSURE_TO_PA": {"pa": 1.0, "kpa": 1e3, "mpa": 1e6, "bar": 1e5, "mbar": 100.0, "atm": 101325.0,
                       "dyne/cm^2": 0.1, "dyne/cm2": 0.1, "dyn/cm^2": 0.1, "dyn/cm2": 0.1},
    "VOLUME_TO_M3": {"m^3": 1.0, "m3": 1.0, "cm^3": 1e-6, "cm3": 1e-6, "cc": 1e-6, "ml": 1e-6, "mm^3": 1e-9,
                     "mm3": 1e-9, "l": 1e-3, "liter": 1e-3},
    "LENGTH_TO_M": {"m": 1.0, "cm": 1e-2, "mm": 1e-3, "um": 1e-6, "micron": 1e-6, "microns": 1e-6, "ft": 0.3048},
    "MASS_TO_KG": {"kg": 1.0, "g": 1e-3, "mg": 1e-6, "ug": 1e-9},
    "TIME_TO_S": {"s": 1.0, "sec": 1.0, "ms": 1e-3, "msec": 1e-3, "us": 1e-6, "usec": 1e-6},
    "ANGLE_TO_DEG": {"deg": 1.0, "ca": 1.0, "cad": 1.0, "degca": 1.0, "atdc": 1.0, "degatdc": 1.0, "rad": 180.0 / PI},
    "HEAT_RATE_TO_J_PER_DEG": {"j/deg": 1.0, "j/ca": 1.0, "j/cad": 1.0, "j/degca": 1.0, "kj/deg": 1e3, "kj/ca": 1e3,
                               "kj/cad": 1e3, "mj/deg": 1e-3, "mj/ca": 1e-3, "mj/cad": 1e-3, "erg/deg": 1e-7,
                               "erg/ca": 1e-7, "j/rad": PI / 180.0},
}
# Tokens whose meaning depends on the case of a letter.
CASE_SENSITIVE = {("PRESSURE_TO_PA", "mPa"): 1e-3}


@pytest.mark.unit
class TestUnitTables:
    @pytest.mark.parametrize("table", list(UNIT_TABLES))
    def test_every_token_has_its_exact_factor(self, table: str) -> None:
        for token, factor in getattr(constants, table).items():
            expected = CASE_SENSITIVE.get((table, token), UNIT_TABLES[table].get(token.lower()))
            assert expected is not None, f"{table}[{token!r}] is not covered by this test"
            assert factor == pytest.approx(expected, rel=1e-14), token

    def test_temperature_scales(self) -> None:
        for token, (scale, shift) in constants.TEMP_TO_K.items():
            kelvin = token.lower() in ("k", "kelvin")
            assert (scale, shift) == (1.0, 0.0 if kelvin else 273.15), token


@pytest.mark.unit
class TestSpeciesData:
    # NIST Chemistry WebBook, g/mol
    MOLAR_MASS = {"NO": 30.0061, "NO2": 46.0055, "NOx": 46.0055, "N2O": 44.0128, "NH3": 17.0305, "CO": 28.0101,
                  "CO2": 44.0095, "H2": 2.01588, "H2O": 18.0153, "CH4": 16.0425, "O2": 31.9988}
    # NIST Chemistry WebBook, gas phase, kJ/mol
    H_FORMATION = {"CO": -110.53, "CO2": -393.51, "H2O": -241.83, "CH4": -74.87, "H2": 0.0}

    def test_molar_masses(self) -> None:
        assert set(SPECIES_MOLAR_MASS) == set(self.MOLAR_MASS)
        for species, grams in self.MOLAR_MASS.items():
            assert SPECIES_MOLAR_MASS[species] * 1e3 == pytest.approx(grams, rel=2e-4), species

    def test_heating_values_follow_from_the_enthalpies_of_formation(self) -> None:
        h, w = self.H_FORMATION, self.MOLAR_MASS
        expected = {"H2": (h["H2"] - h["H2O"]) / w["H2"], "CO": (h["CO"] - h["CO2"]) / w["CO"],
                    "CH4": (h["CH4"] - h["CO2"] - 2.0 * h["H2O"]) / w["CH4"]}
        assert set(UNBURNED_SPECIES_LHV) == set(expected)
        for species, mj_per_kg in expected.items():
            assert UNBURNED_SPECIES_LHV[species] * 1e-6 == pytest.approx(mj_per_kg, rel=2e-3), species
        assert HYDROGEN.lhv_j_per_kg == UNBURNED_SPECIES_LHV["H2"]
        assert METHANE.lhv_j_per_kg == UNBURNED_SPECIES_LHV["CH4"]
        # Iso-octane vapour, NIST: -224.0 kJ/mol; the liquid value is 0.7 % lower.
        vapour = (-224.0 - 8.0 * h["CO2"] - 9.0 * h["H2O"]) / 114.2285
        assert ISO_OCTANE.lhv_j_per_kg * 1e-6 == pytest.approx(vapour, rel=1e-2)


@pytest.fixture(scope="module")
def case():
    geometry = SliderCrankGeometry(bore_m=0.086, stroke_m=0.086, conrod_m=0.145, compression_ratio=12.0)
    cycle = manufactured_cycle("a", geometry, HYDROGEN, lambda_air=2.0, rpm=2000.0, wall_heat_loss_j=60.0)
    return replace(cycle.case, emissions_kg_per_cycle={"NOx": 2.0e-8})


@pytest.mark.unit
class TestDisplayedValues:
    # Display value of 1 SI unit, from the unit names of the report.
    DISPLAY = {"MPa": 1e-6, "bar": 1e-5, "bar/deg": 1e-5, "kW": 1e-3, "%": 100.0, "J": 1.0, "deg": 1.0,
               "deg ATDC": 1.0, "g/kWh": 1e3 * 3.6e6, "g/kg fuel": 1e3}

    def test_comparison_table_converts_every_unit(self, case) -> None:
        table = compare_cases([case, replace(case, name="b")]).to_dataframe()
        assert {"is_NOx", "ei_NOx", "p_max", "isfc_gross", "indicated_power_gross"} <= set(table["metric"])
        factor = table["display_unit"].map(self.DISPLAY)
        assert factor.notna().all(), "a display unit is not covered by this test"
        np.testing.assert_allclose(table["value_display"].to_numpy(float), (table["value_si"] * factor).to_numpy(float),
                                   rtol=1e-12)

    def test_specific_emission_and_index_from_their_definitions(self, case) -> None:
        comparison = compare_cases([case, replace(case, name="b")])

        def displayed(key: str) -> float:
            row = comparison.row(key)
            return row.baseline_value * row.si_to_display

        work_kwh = comparison.row("imep_gross").baseline_value * case.geometry.displaced_volume_m3 / 3.6e6
        assert displayed("is_NOx") == pytest.approx(2.0e-5 / work_kwh, rel=1e-9)
        fuel_kg = case.operating_point.fuel_mass_per_cycle_kg
        assert displayed("ei_NOx") == pytest.approx(2.0e-5 / fuel_kg, rel=1e-12)


@pytest.mark.unit
def test_imep_of_a_rectangular_diagram_without_a_displaced_volume() -> None:
    """Constant pressures give IMEP = p_expansion - p_compression with V_d = V_max - V_min."""
    theta = np.arange(-180.0, 180.5, 0.5)
    volume = 1.0e-4 + 2.0e-4 * (1.0 - np.cos(np.radians(theta)))
    pressure = np.where(theta < 0.0, 1.0e5, 6.0e5)
    dv = 2.0e-4 * np.sin(np.radians(theta)) * PI / 180.0
    r = compute_imep(theta, pressure, volume, dv_dtheta_m3_per_deg=dv)
    assert r.imep_gross_pa == pytest.approx(5.0e5, rel=1e-4)


@pytest.mark.strict_audit
def test_standard_error_of_the_monte_carlo_standard_deviation(case) -> None:
    """For normal samples it is s / sqrt(2 (M - 1)), here with M = 9."""
    r = pressure_measurement_uncertainty(case, PressureMeasurementUncertainty(pegging_offset_pa=1.0e3), n_samples=9, seed=1)
    m = r.metrics["p_max"]
    assert m.mc_std_se == pytest.approx(m.mc_std / 4.0, rel=1e-12)


@pytest.mark.unit
def test_units_of_the_forte_engine_summary() -> None:
    expected = {"MPa": 1e6, "kPa": 1e3, "bar": 1e5, "Pa": 1.0, "kJ": 1e3, "J": 1.0, "kW": 1e3, "W": 1.0, "g": 1e-3,
                "kg": 1.0, "cm3": 1e-6, "cm": 1e-2, "mm": 1e-3, "m": 1.0, "K": 1.0, "deg": 1.0, "": 1.0}
    assert dict(_TO_SI) == pytest.approx(expected, rel=1e-14)
