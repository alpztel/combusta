"""Verification of fuel blends, recirculated and residual gas, and intake humidity.

The composition is checked against element balances and mass-weighted values, the water of humid
air against the chemical balance of 40 CFR 1065.655, and the analysis against manufactured cycles
with known burned gas in the charge. The manufactured cycles use the same gas models as the
analysis, so they verify the algorithm; the models themselves rest on the composition tests.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import trapezoid

from combusta import (
    AIR_MOLE_FRACTIONS,
    DIESEL_SURROGATE,
    HYDROGEN,
    ISO_OCTANE,
    METHANE,
    CaseFileError,
    DeadStateConditions,
    EngineCase,
    Fuel,
    OperatingPoint,
    PhysicalBoundsError,
    PreChamberGeometry,
    ReactingCharge,
    SliderCrankGeometry,
    analyze_case_pre_chamber,
    blend_fuels,
    compute_cycle_metrics,
    compute_exergy_cycle_budget,
    compute_reacting_exergy_rates,
    element_moles,
    exhaust_composition,
    load_case,
    make_product_mixture,
    make_reactant_mixture,
    manufactured_cycle,
    manufactured_pre_chamber_cycle,
    mole_fraction_from_species_mass,
    product_moles,
    reactant_moles,
    species_mass_from_mole_fraction,
    write_case_directory,
    write_comparison_report,
    write_matched_report,
    write_pre_chamber_case_directory,
    write_validation_report,
)
from combusta.report import estimate_case_pressure_offset
from combusta.thermo.fuels import AIR_MOLAR_MASS_KG_PER_MOL
from combusta.thermo.nasa_polynomials import SPECIES_DB

GEOM = SliderCrankGeometry(bore_m=0.086, stroke_m=0.086, conrod_m=0.145, compression_ratio=12.0)
ETHANOL = Fuel(name="ethanol", carbon_atoms=2.0, hydrogen_atoms=6.0, oxygen_atoms=1.0, lhv_j_per_kg=26.8e6)
METHANOL = Fuel(name="methanol", carbon_atoms=1.0, hydrogen_atoms=4.0, oxygen_atoms=1.0, lhv_j_per_kg=19.9e6)
HYTHANE = blend_fuels([(HYDROGEN, 0.2), (METHANE, 0.8)], "mole")
E10 = blend_fuels([(ISO_OCTANE, 0.9), (ETHANOL, 0.1)], "mass")
METHANOL_PILOT = blend_fuels([(METHANOL, 0.95), (DIESEL_SURROGATE, 0.05)], "energy")
HYDROGEN_PILOT = blend_fuels([(HYDROGEN, 0.9), (DIESEL_SURROGATE, 0.1)], "energy")
FUELS = [HYDROGEN, METHANE, ISO_OCTANE, HYTHANE, E10, METHANOL_PILOT, HYDROGEN_PILOT]


def mass(moles: dict[str, float]) -> float:
    return sum(n * SPECIES_DB[sp].molar_mass_kg_per_mol for sp, n in moles.items())


def species_entropy(species: str, t: float, partial_pressure_pa: float) -> float:
    """Molar entropy below 1000 K from the NASA polynomial of one species [J/(mol K)]."""
    a = SPECIES_DB[species].low_coeffs
    s = a[0] * np.log(t) + a[1] * t + a[2] / 2.0 * t**2 + a[3] / 3.0 * t**3 + a[4] / 4.0 * t**4 + a[6]
    return 8.314462618 * (s - np.log(partial_pressure_pa / 101325.0))


@pytest.mark.unit
class TestBlends:
    def test_hydrogen_in_methane_by_hand(self) -> None:
        """20 vol-% hydrogen in methane is 3.05 % by mass and 7.0 % by energy."""
        w = 0.2 * 2.01588 / (0.2 * 2.01588 + 0.8 * 16.04246)
        assert w == pytest.approx(0.0305, abs=1e-4)
        assert HYTHANE.lhv_j_per_kg == pytest.approx(w * 119.96e6 + (1.0 - w) * 50.03e6, rel=1e-5)
        assert (HYTHANE.carbon_atoms, HYTHANE.hydrogen_atoms) == pytest.approx((0.8, 0.2 * 2.0 + 0.8 * 4.0))
        energy = w * 119.96 / (w * 119.96 + (1.0 - w) * 50.03)
        assert energy == pytest.approx(0.070, abs=5e-4)
        for share, basis in ((w, "mass"), (energy, "energy")):
            other = blend_fuels([(HYDROGEN, share), (METHANE, 1.0 - share)], basis)
            assert other.hydrogen_atoms == pytest.approx(HYTHANE.hydrogen_atoms, rel=1e-5)
            assert other.lhv_j_per_kg == pytest.approx(HYTHANE.lhv_j_per_kg, rel=1e-5)

    @pytest.mark.parametrize("parts", [((HYDROGEN, 0.03), (METHANE, 0.97)), ((ISO_OCTANE, 0.85), (ETHANOL, 0.15)),
                                       ((METHANOL, 0.7), (ETHANOL, 0.2), (DIESEL_SURROGATE, 0.1))])
    def test_heating_value_and_air_demand_are_mass_weighted(self, parts) -> None:
        blend = blend_fuels(parts, "mass")
        assert blend.lhv_j_per_kg == pytest.approx(sum(y * f.lhv_j_per_kg for f, y in parts), rel=1e-12)
        assert blend.stoichiometric_afr == pytest.approx(sum(y * f.stoichiometric_afr for f, y in parts), rel=1e-12)

    def test_energy_shares(self) -> None:
        masses = np.array([0.95 / METHANOL.lhv_j_per_kg, 0.05 / DIESEL_SURROGATE.lhv_j_per_kg])
        same = blend_fuels([(METHANOL, masses[0] / masses.sum()), (DIESEL_SURROGATE, masses[1] / masses.sum())], "mass")
        assert METHANOL_PILOT.lhv_j_per_kg == pytest.approx(1.0 / masses.sum(), rel=1e-12)
        assert METHANOL_PILOT.oxygen_atoms == pytest.approx(same.oxygen_atoms, rel=1e-12)

    def test_blend_of_a_blend(self) -> None:
        nested = blend_fuels([(E10, 0.5), (ETHANOL, 0.5)], "mass")
        flat = blend_fuels([(ISO_OCTANE, 0.45), (ETHANOL, 0.55)], "mass")
        assert [f.name for f, _ in nested.components] == ["iso-octane", "ethanol"]
        assert [x for _, x in nested.components] == pytest.approx([x for _, x in flat.components], rel=1e-12)
        assert nested.lhv_j_per_kg == pytest.approx(flat.lhv_j_per_kg, rel=1e-12)

    def test_only_the_gaseous_part_is_in_the_unburned_charge(self) -> None:
        x = dict(HYDROGEN_PILOT.components)[HYDROGEN]
        moles = reactant_moles(HYDROGEN_PILOT, 2.0)
        assert moles["H2"] == pytest.approx(x) and 0.99 < x < 1.0
        assert not HYDROGEN_PILOT.is_gaseous and HYTHANE.is_gaseous and not E10.is_gaseous
        assert "H2" not in reactant_moles(HYDROGEN_PILOT, 2.0, include_fuel_vapor=False)
        with pytest.raises(PhysicalBoundsError, match="vapor_species"):
            reactant_moles(HYDROGEN_PILOT, 2.0, include_fuel_vapor=True)

    @pytest.mark.parametrize("shares", [(0.5, 0.4), (1.0, 0.0), (1.2, -0.2), (90.0, 10.0)])
    def test_shares_must_add_up(self, shares) -> None:
        with pytest.raises(PhysicalBoundsError, match="add up to 1"):
            blend_fuels(list(zip((HYDROGEN, METHANE), shares)), "mass")

    def test_invalid_blends(self) -> None:
        with pytest.raises(ValueError, match="basis"):
            blend_fuels([(HYDROGEN, 0.5), (METHANE, 0.5)], "volume")  # pyrefly: ignore[bad-argument-type]
        with pytest.raises(ValueError, match="two components"):
            blend_fuels([(HYDROGEN, 1.0)], "mass")
        with pytest.raises(ValueError, match="components"):
            replace(HYTHANE, vapor_species="CH4")
        with pytest.raises(PhysicalBoundsError, match="add up to 1"):
            replace(HYTHANE, components=((HYDROGEN, 0.5),))


@pytest.mark.unit
class TestChargeComposition:
    @pytest.mark.parametrize("fuel", FUELS, ids=lambda f: f.name)
    @pytest.mark.parametrize(("lam", "y", "humidity"), [(1.0, 0.0, 0.01), (1.0, 0.25, 0.0), (2.2, 0.4, 0.02)])
    def test_burning_the_charge_gives_the_burned_gas(self, fuel: Fuel, lam: float, y: float, humidity: float) -> None:
        """Element balance: fuel, humid air, and burned gas turn into burned gas of the same composition."""
        charge = reactant_moles(fuel, lam, include_fuel_vapor=False, burned_gas_mass_fraction=y, humidity_kg_per_kg=humidity)
        before = element_moles({**charge, "FUEL": 1.0}, fuel)
        products = product_moles(fuel, lam, humidity_kg_per_kg=humidity)
        after = element_moles({sp: n / (1.0 - y) for sp, n in products.items()})
        assert after == pytest.approx(before, rel=1e-12, abs=1e-12)

    @pytest.mark.parametrize("fuel", FUELS, ids=lambda f: f.name)
    def test_mass_fraction_of_the_burned_gas(self, fuel: Fuel) -> None:
        """The fraction refers to the whole charge, including fuel that is not in the unburned gas."""
        lam, y = 1.5, 0.3
        fresh = reactant_moles(fuel, lam, include_fuel_vapor=False)
        diluted = reactant_moles(fuel, lam, include_fuel_vapor=False, burned_gas_mass_fraction=y)
        added = mass(diluted) - mass(fresh)
        assert added / (mass(diluted) + fuel.molar_mass_kg_per_mol) == pytest.approx(y, rel=1e-4)
        assert mass(fresh) == pytest.approx(lam * fuel.stoichiometric_afr * fuel.molar_mass_kg_per_mol, rel=1e-12)

    def test_stoichiometric_hydrogen_by_hand(self) -> None:
        """One mole H2, half a mole O2 with 3.774 times as much inert gas, and a fifth of the charge burned gas."""
        inert = 0.5 * (1.0 - 0.20946) / 0.20946
        moles = reactant_moles(HYDROGEN, 1.0, burned_gas_mass_fraction=0.2)
        assert moles["H2"] == 1.0 and moles["O2"] == pytest.approx(0.5)
        assert moles["H2O"] == pytest.approx(0.25)
        assert moles["N2"] + moles["AR"] + moles["CO2"] == pytest.approx(1.25 * inert)

    def test_rich_hydrogen_recirculates_its_excess_fuel(self) -> None:
        moles = reactant_moles(HYDROGEN, 0.8, burned_gas_mass_fraction=0.5)
        assert moles["H2"] == pytest.approx(1.2) and moles["H2O"] == pytest.approx(0.8)
        humid = {"humidity_kg_per_kg": 0.02}
        after = element_moles(product_moles(HYDROGEN, 0.8, **humid))
        assert after == pytest.approx(element_moles(reactant_moles(HYDROGEN, 0.8, **humid)), rel=1e-12, abs=1e-12)

    @pytest.mark.parametrize(("fuel", "lam"), [(DIESEL_SURROGATE, 1.8), (METHANE, 1.0), (E10, 1.3), (METHANOL, 2.0)])
    def test_exhaust_water_follows_the_cfr_chemical_balance(self, fuel: Fuel, lam: float) -> None:
        """40 CFR 1065.655, Eqs. 1065.655-2 and -5, without THC, H2, and dilution."""
        humidity = 0.012
        water = humidity * 28.96559 / 18.01528  # mol per mol of dry air
        dry_air = lam * fuel.stoich_o2_moles / 0.20946
        alpha = fuel.hydrogen_atoms / fuel.carbon_atoms
        dry_exhaust = fuel.carbon_atoms + dry_air * (1.0 - 0.20946) + (lam - 1.0) * fuel.stoich_o2_moles
        x_dry = 0.5 * alpha * fuel.carbon_atoms / dry_exhaust + water * dry_air / dry_exhaust
        exhaust = exhaust_composition(fuel, lam, 1.0e-5, humidity_kg_per_kg=humidity)
        assert exhaust.water_mole_fraction == pytest.approx(x_dry / (1.0 + x_dry), rel=1e-4)
        air = lam * fuel.stoichiometric_afr * 1.0e-5
        assert exhaust.total_moles * exhaust.mean_molar_mass_kg_per_mol == pytest.approx(
            1.0e-5 + air * (1.0 + humidity), rel=1e-4)

    def test_humidity_in_the_emission_conversion(self) -> None:
        kw = {"fuel": DIESEL_SURROGATE, "lambda_air": 1.8, "fuel_mass_kg": 3.0e-5}
        dry_air = exhaust_composition(DIESEL_SURROGATE, 1.8, 3.0e-5)
        humid = exhaust_composition(DIESEL_SURROGATE, 1.8, 3.0e-5, humidity_kg_per_kg=0.012)
        # On a dry basis the mass follows from the dry exhaust, which the water does not change.
        for basis, ratio in (("dry", 1.0), ("wet", humid.total_moles / dry_air.total_moles)):
            m = species_mass_from_mole_fraction(4e-4, "NOx", basis=basis, humidity_kg_per_kg=0.012, **kw)
            assert m == pytest.approx(ratio * species_mass_from_mole_fraction(4e-4, "NOx", basis=basis, **kw), rel=1e-12)
            assert mole_fraction_from_species_mass(m, "NOx", basis=basis, humidity_kg_per_kg=0.012, **kw) == pytest.approx(4e-4)
        assert 1.01 < humid.total_moles / dry_air.total_moles < 1.02

    @pytest.mark.parametrize("fraction", [-0.1, 1.0, float("nan")])
    def test_burned_gas_out_of_range(self, fraction: float) -> None:
        with pytest.raises(PhysicalBoundsError, match="burned-gas mass fraction"):
            reactant_moles(HYDROGEN, 2.0, burned_gas_mass_fraction=fraction)

    def test_humidity_in_g_per_kg_is_rejected(self) -> None:
        with pytest.raises(PhysicalBoundsError, match="10 g/kg is 0.010"):
            make_product_mixture(HYDROGEN, 2.0, humidity_kg_per_kg=10.0)


@pytest.mark.unit
class TestOperatingPoint:
    def test_fractions_combine_as_masses(self) -> None:
        """Air 80, fuel 5, recirculated gas 15, and residual gas 25 parts by mass."""
        op = OperatingPoint(rpm=2000.0, fuel=HYDROGEN, lambda_air=80.0 / 5.0 / HYDROGEN.stoichiometric_afr,
                            fuel_mass_per_cycle_kg=5.0e-6, egr_mass_fraction=0.15, residual_mass_fraction=0.2)
        assert op.burned_gas_mass_fraction == pytest.approx(40.0 / 125.0)
        assert op.trapped_mass_from_flows() == pytest.approx(125.0e-6)

    def test_fraction_without_the_fuel_is_converted_as_documented(self) -> None:
        """docs/case-file.md: air 80, fuel 5, and recirculated gas 15 parts by mass."""
        e, air_fuel_ratio = 15.0 / 95.0, 80.0 / 5.0
        assert e / (1.0 + (1.0 - e) / air_fuel_ratio) == pytest.approx(0.15)

    def test_humid_air_adds_to_the_trapped_mass(self) -> None:
        op = OperatingPoint(rpm=2000.0, fuel=METHANE, lambda_air=1.0, fuel_mass_per_cycle_kg=1.0e-5,
                            residual_mass_fraction=0.0, intake_humidity_kg_per_kg=0.02)
        assert op.trapped_mass_from_flows() == pytest.approx(1.0e-5 * (1.0 + 1.02 * METHANE.stoichiometric_afr))

    def test_missing_inputs(self) -> None:
        op = OperatingPoint(rpm=2000.0, fuel=METHANE, lambda_air=1.0, fuel_mass_per_cycle_kg=1.0e-5)
        with pytest.raises(ValueError, match="residual_mass_fraction"):
            op.trapped_mass_from_flows()
        with pytest.raises(ValueError, match="egr_mass_fraction needs lambda_air"):
            OperatingPoint(rpm=2000.0, fuel=METHANE, egr_mass_fraction=0.1)

    @pytest.mark.parametrize("values", [{"egr_mass_fraction": 1.0}, {"residual_mass_fraction": -0.01},
                                        {"egr_mass_fraction": 15.0}, {"intake_humidity_kg_per_kg": 8.0}])
    def test_out_of_range(self, values) -> None:
        with pytest.raises(PhysicalBoundsError, match=next(iter(values))):
            OperatingPoint(rpm=2000.0, fuel=METHANE, lambda_air=1.0, **values)


    def test_temperature_uses_the_gas_constant_of_the_charge(self) -> None:
        """T = pV/(mR) before combustion equals the temperature of the forward integration."""
        cycle = manufactured_cycle("c", GEOM, HYDROGEN, lambda_air=1.2, rpm=2000.0, egr_mass_fraction=0.3, resolution_deg=1.0)
        exact, before = cycle.case.trace.temperature_k, cycle.case.trace.crank_angle_deg < -20.0
        assert exact is not None
        np.testing.assert_allclose(without_temperature(cycle.case).temperature_k()[before], exact[before], rtol=1e-9)


def without_temperature(case: EngineCase, **operating_point) -> EngineCase:
    return replace(case, trace=replace(case.trace, temperature_k=None),
                   operating_point=replace(case.operating_point, **operating_point))


@pytest.mark.strict_audit
class TestManufacturedCycles:
    @pytest.mark.parametrize("fuel", FUELS, ids=lambda f: f.name)
    def test_heat_release_is_recovered(self, fuel: Fuel) -> None:
        cycle = manufactured_cycle("c", GEOM, fuel, lambda_air=1.2, rpm=2000.0, egr_mass_fraction=0.2,
                                   residual_mass_fraction=0.05, intake_humidity_kg_per_kg=0.01)
        op = cycle.case.operating_point
        assert op.trapped_mass_kg == pytest.approx(op.trapped_mass_from_flows(), rel=1e-12)
        for case in (cycle.case, without_temperature(cycle.case)):
            m = compute_cycle_metrics(case)
            assert m["q_gross"] == pytest.approx(cycle.total_heat_release_j, rel=2e-4)
            assert m["q_gross"] == pytest.approx(op.fuel_energy_per_cycle_j, rel=2e-4)

    @pytest.mark.parametrize(("fuel", "lam", "change"), [
        (HYDROGEN, 2.0, -0.021), (HYDROGEN, 1.2, -0.032), (ISO_OCTANE, 1.0, -0.026), (METHANE, 1.0, 0.004)])
    def test_neglecting_the_recirculated_gas(self, fuel: Fuel, lam: float, change: float) -> None:
        """30 % recirculated gas that the case does not state, with the right trapped mass (table in theory.md)."""
        cycle = manufactured_cycle("c", GEOM, fuel, lambda_air=lam, rpm=2000.0, egr_mass_fraction=0.3)
        stated = compute_cycle_metrics(without_temperature(cycle.case))
        neglected = compute_cycle_metrics(without_temperature(cycle.case, egr_mass_fraction=None))
        assert neglected["q_gross"] / stated["q_gross"] - 1.0 == pytest.approx(change, abs=6e-4)
        assert abs(neglected["ca50"] - stated["ca50"]) < 0.17

    def test_exergy_balance_closes(self) -> None:
        lam, charge_state = 1.3, {"burned_gas_mass_fraction": 0.3, "humidity_kg_per_kg": 0.01}
        charge = ReactingCharge.from_fuel(HYTHANE, lam, **charge_state)
        fresh = ReactingCharge.from_fuel(HYTHANE, lam, humidity_kg_per_kg=0.01)
        assert charge.heat_of_combustion_j_per_kg == pytest.approx(0.7 * fresh.heat_of_combustion_j_per_kg, rel=1e-5)
        moles, t, p = reactant_moles(HYTHANE, lam, **charge_state), 900.0, 3.0e6
        entropy = sum(n * species_entropy(sp, t, n / sum(moles.values()) * p) for sp, n in moles.items() if n > 0.0)
        assert float(charge.unburned_entropy(t, p)) == pytest.approx(entropy / mass(moles), rel=1e-10)
        fuel_fraction = 0.7 / (1.0 + lam * HYTHANE.stoichiometric_afr * 1.01)
        cycle = manufactured_cycle(
            "c", GEOM, HYTHANE, lambda_air=lam, rpm=2000.0, wall_heat_loss_j=60.0, egr_mass_fraction=0.3,
            intake_humidity_kg_per_kg=0.01,
            combustion_efficiency=min(1.0, charge.heat_of_combustion_j_per_kg / (fuel_fraction * HYTHANE.lhv_j_per_kg)))
        trace, kin, op = cycle.case.trace, cycle.case.kinematics(), cycle.case.operating_point
        assert trace.temperature_k is not None and trace.wall_heat_loss_j_per_deg is not None
        assert op.trapped_mass_kg is not None and op.fuel_mass_per_cycle_kg is not None
        dead = DeadStateConditions.from_altitude(0.0)
        rates = compute_reacting_exergy_rates(
            trace.crank_angle_deg, trace.pressure_pa, trace.temperature_k, kin.volume_m3, kin.dv_dtheta_m3_per_deg,
            cycle.gross_heat_release_j_per_deg, trace.wall_heat_loss_j_per_deg, dead, op.trapped_mass_kg, 450.0, charge=charge)
        budget = compute_exergy_cycle_budget(rates, op.fuel_mass_per_cycle_kg, HYTHANE.lhv_j_per_kg, charge.exergy_factor(dead))
        assert budget.closure_error_j < 4.0e-4 * budget.e_released_j

    def test_liquid_part_has_no_exergy_model(self) -> None:
        with pytest.raises(PhysicalBoundsError, match="vapor_species"):
            ReactingCharge.from_fuel(HYDROGEN_PILOT, 2.0)

    def test_pre_chamber_with_residual_gas(self, tmp_path: Path) -> None:
        y = 0.1
        chamber = PreChamberGeometry(volume_m3=1.0e-6, orifice_count=6, orifice_diameter_m=1.2e-3, discharge_coefficient=0.7)
        cycle = manufactured_pre_chamber_cycle(
            GEOM, chamber, HYDROGEN, lambda_air=2.0, rpm=2000.0, composition="burned_unburned", pc_energy_fraction=0.01,
            combustion_efficiency=0.9, burned_gas_mass_fraction=y)
        path = write_pre_chamber_case_directory(cycle, GEOM, chamber, tmp_path / "pc", name="pc", fuel_key="hydrogen", lambda_air=2.0)
        text = path.read_text(encoding="utf-8")
        errors, offsets = [], []
        for stated in (f"residual_mass_fraction = {y}\n", ""):
            path.write_text(text.replace("trapped_mass_kg", stated + "trapped_mass_kg"), encoding="utf-8")
            loaded = load_case(path)
            result = analyze_case_pre_chamber(loaded)
            offsets.append(estimate_case_pressure_offset(loaded, (-120.0, -30.0)).offset_pa)
            errors.append([float(trapezoid(rate, cycle.crank_angle_deg)) / total - 1.0 for rate, total in (
                (result.dq_pc_gross_j_per_deg, cycle.q_pc_total_j), (result.dq_mc_gross_j_per_deg, cycle.q_mc_total_j))])
        assert abs(errors[0][0]) < 2e-3 and abs(errors[0][1]) < 1e-3
        assert abs(errors[1][1]) > 2e-3 and abs(errors[1][1]) > 5.0 * abs(errors[0][1])
        # Both pressures are exact, so the offset is zero up to the approximation of the estimate.
        assert abs(offsets[0]) < 20.0 and abs(offsets[0] - offsets[1]) > 0.01


CASE = """
name = "bench"
source = "test_bench"
[geometry]
bore_m = 0.086
stroke_m = 0.086
conrod_m = 0.145
compression_ratio = 12.0
[operating_point]
rpm = 2000.0
fuel = {fuel}
{operating_point}
[trace]
file = "trace.csv"
format = "csv"
"""


def write_text_case(folder: Path, fuel: str, operating_point: str, extra: str = "") -> Path:
    """The case file as a user writes it, next to the trace of a manufactured cycle."""
    cycle = manufactured_cycle("c", GEOM, HYTHANE, lambda_air=1.4, rpm=2000.0, egr_mass_fraction=0.15, residual_mass_fraction=0.04)
    write_case_directory(cycle.case, folder, trace_format="csv")
    path = folder / "case.toml"
    path.write_text(CASE.format(fuel=fuel, operating_point=operating_point) + extra, encoding="utf-8")
    return path


HYTHANE_TOML = '{ basis = "mole", components = [{ fuel = "hydrogen", share = 0.2 }, { fuel = "methane", share = 0.8 }] }'


class TestCaseFiles:
    def test_examples_of_the_documentation(self, tmp_path: Path) -> None:
        text = (Path(__file__).parent.parent / "docs" / "case-file.md").read_text(encoding="utf-8")
        blocks = {title: text.split(f"#### {title}")[1].split("```toml")[1].split("```")[0]
                  for title in ("Fuel blends", "Recirculated gas, residual gas, and humidity")}
        fuel = blocks["Fuel blends"].replace("[operating_point.fuel]", "")
        path = write_text_case(tmp_path, '"methane"', "")
        body = path.read_text(encoding="utf-8").replace('fuel = "methane"\n', "").replace(
            "[operating_point]\n", blocks["Recirculated gas, residual gas, and humidity"])
        path.write_text(f"{body}\n[operating_point.fuel]{fuel}", encoding="utf-8")
        op = load_case(path).case.operating_point
        assert op.fuel.name == "hydrogen with diesel pilot" and "H2" in op.fuel.vapor_moles
        air = 1.4 * op.fuel.stoichiometric_afr * 1.010
        assert op.trapped_mass_kg == pytest.approx(1.2e-5 * (1.0 + air) / (0.85 * 0.96), rel=1e-12)

    def test_blend_and_trapped_mass_from_flows(self, tmp_path: Path) -> None:
        cycle = manufactured_cycle("c", GEOM, HYTHANE, lambda_air=1.4, rpm=2000.0, egr_mass_fraction=0.15, residual_mass_fraction=0.04)
        fuel_mass = cycle.case.operating_point.fuel_mass_per_cycle_kg
        path = write_text_case(tmp_path, HYTHANE_TOML, f"""lambda_air = 1.4
fuel_mass_per_cycle_kg = {fuel_mass!r}
trapped_mass_kg = "from_flows"
egr_mass_fraction = 0.15
residual_mass_fraction = 0.04""")
        loaded = load_case(path).case
        assert loaded.operating_point.fuel == HYTHANE
        assert loaded.operating_point.trapped_mass_kg == pytest.approx(cycle.case.operating_point.trapped_mass_kg, rel=1e-12)
        assert "from fuel mass" in loaded.metadata["trapped_mass"]
        m = compute_cycle_metrics(loaded)
        assert any("15 % recirculated gas, 4 % residual gas" in n for n in m.notes)
        assert not any("residual gas is stated" in n for n in m.notes)

    @pytest.mark.parametrize("fuel", FUELS, ids=lambda f: f.name)
    def test_written_case_returns_the_same_charge(self, fuel: Fuel, tmp_path: Path) -> None:
        cycle = manufactured_cycle("c", GEOM, fuel, lambda_air=1.4, rpm=2000.0, egr_mass_fraction=0.15,
                                   residual_mass_fraction=0.04, intake_humidity_kg_per_kg=0.01, resolution_deg=1.0)
        op, original = load_case(write_case_directory(cycle.case, tmp_path)).case.operating_point, cycle.case.operating_point
        assert replace(op, fuel=fuel) == original
        assert op.fuel.name == fuel.name and op.fuel.lhv_j_per_kg == pytest.approx(fuel.lhv_j_per_kg, rel=1e-12)
        assert op.unburned_mixture().molar_mass_kg_per_mol == pytest.approx(original.unburned_mixture().molar_mass_kg_per_mol, rel=1e-12)

    def test_humidity_reaches_the_emissions(self, tmp_path: Path) -> None:
        op = "lambda_air = 1.4\nfuel_mass_per_cycle_kg = 1.0e-5\nintake_humidity_kg_per_kg = 0.015"
        path = write_text_case(tmp_path, '"methane"', op, '[emissions_ppm]\nbasis = "wet"\nNO = 500.0\n')
        path.write_text(path.read_text(encoding="utf-8").replace("intake_humidity", "trapped_mass_kg = 4.0e-4\nintake_humidity"), encoding="utf-8")
        expected = species_mass_from_mole_fraction(5e-4, "NO", fuel=METHANE, lambda_air=1.4, fuel_mass_kg=1e-5, humidity_kg_per_kg=0.015)
        assert load_case(path).case.emissions_kg_per_cycle["NO"] == pytest.approx(expected, rel=1e-12)

    @pytest.mark.parametrize(("fuel", "operating_point", "message"), [
        ('{ components = [{ fuel = "hydrogen", share = 1.0 }] }', "", "needs 'basis'"),
        ('{ basis = "volume", components = [{ fuel = "hydrogen", share = 0.5 }, { fuel = "methane", share = 0.5 }] }', "", "basis must be"),
        ('{ basis = "mass", components = [{ fuel = "hydrogen", share = 20 }, { fuel = "methane", share = 80 }] }', "", "add up to 1"),
        ('{ basis = "mass", components = [{ fuel = "hydrogen" }, { fuel = "methane", share = 0.8 }] }', "", "entry 1: needs exactly"),
        ('{ basis = "mass", components = [{ fuel = "petrol", share = 0.2 }, { fuel = "methane", share = 0.8 }] }', "", "unknown fuel 'petrol'"),
        ('{ basis = "mass", lhv_j_per_kg = 5e7, components = [] }', "", "unknown key"),
        ('{ basis = "mass", components = "hydrogen" }', "", "must be a list"),
        ('{ basis = "mass", name = 3, components = [] }', "", "'name' must be"),
        ('"hydrogen"', 'lambda_air = 2.0\ntrapped_mass_kg = "from_flows"\nfuel_mass_per_cycle_kg = 1e-5', "residual_mass_fraction"),
        ('"hydrogen"', 'lambda_air = 2.0\ntrapped_mass_kg = "flows"', "must be a number"),
        ('"hydrogen"', "egr_mass_fraction = 0.1", "needs lambda_air"),
    ])
    def test_errors_name_the_cause(self, fuel: str, operating_point: str, message: str, tmp_path: Path) -> None:
        with pytest.raises(CaseFileError, match=message):
            load_case(write_text_case(tmp_path, fuel, operating_point))

    def test_reports_name_the_charge(self, tmp_path: Path) -> None:
        paths = []
        for name, egr in (("a", None), ("b", 0.2)):
            cycle = manufactured_cycle(name, GEOM, HYDROGEN, lambda_air=2.0, rpm=2000.0, egr_mass_fraction=egr, resolution_deg=1.0)
            paths.append(write_case_directory(cycle.case, tmp_path / name))
        text = write_comparison_report(paths, tmp_path / "compare", figure=False).markdown
        assert "20 % recirculated gas" in text and "No residual gas is stated" in text
        paths[1].write_text(paths[1].read_text(encoding="utf-8").replace('"synthetic"', '"test_bench"'), encoding="utf-8")
        validation = write_validation_report(paths[0], paths[1], tmp_path / "validate").markdown
        assert "recirculated and residual gas (0 and 20 %)" in validation

    def test_matched_report_names_different_dilution(self, tmp_path: Path) -> None:
        paths = []
        for name, egr in (("a", None), ("b", 0.2)):
            for start in (-20.0, -10.0):
                cycle = manufactured_cycle(f"{name}{start:g}", GEOM, HYDROGEN, lambda_air=2.0, rpm=2000.0, egr_mass_fraction=egr,
                                           combustion_start_deg=start, resolution_deg=1.0)
                paths.append(write_case_directory(cycle.case, tmp_path / cycle.case.name, configuration=name))
        report = write_matched_report(paths, tmp_path / "matched", ca50_deg=5.0, figure=False)
        assert any("differ in recirculated and residual gas (0 to 0.2)" in w for w in report.warnings)


def test_dry_charge_without_burned_gas_is_unchanged() -> None:
    """The gas models of 0.6.0: air as in AIR_MOLE_FRACTIONS and premixed gaseous fuel."""
    air = 2.0 * 0.5 / AIR_MOLE_FRACTIONS["O2"]
    molar_mass = (air * AIR_MOLAR_MASS_KG_PER_MOL + SPECIES_DB["H2"].molar_mass_kg_per_mol) / (air + 1.0)
    assert make_reactant_mixture(HYDROGEN, 2.0).molar_mass_kg_per_mol == pytest.approx(molar_mass, rel=1e-14)
