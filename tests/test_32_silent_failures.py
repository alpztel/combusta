"""Inputs that used to give a wrong or incomplete result without saying so (audit of 0.5.0).

Each test states the behavior a user relies on: an input is either honored, or rejected
or reported by name.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import warnings

import numpy as np
import pytest

from combusta import (
    HYDROGEN,
    SliderCrankGeometry,
    WallHeatTransfer,
    analyze_cycles,
    analyze_pre_chamber,
    compute_cycle_metrics,
    compute_exergy_cycle_budget,
    compute_exergy_rates,
    compute_fuel_chemical_exergy,
    compute_gci,
    compute_knock_metrics,
    load_case,
    make_product_mixture,
    make_reactant_mixture,
    manufactured_cycle,
    manufactured_pre_chamber_cycle,
    write_case_directory,
)
from combusta.exceptions import CaseFileError, PhysicalBoundsError
from combusta.exergy.dead_state import HYDROGEN_EXERGY_FACTOR, DeadStateConditions
from combusta.multicycle import MultiCycleTrace
from combusta.plotting import plot_gci_convergence
from combusta.prechamber import PreChamberGeometry
from combusta.report import write_comparison_report, write_pre_chamber_report

GEOM = SliderCrankGeometry(bore_m=0.086, stroke_m=0.086, conrod_m=0.145, compression_ratio=12.0)
PC = PreChamberGeometry(volume_m3=1.0e-6, orifice_count=6, orifice_diameter_m=1.2e-3, discharge_coefficient=0.7)


@pytest.fixture(scope="module")
def cycle():
    return manufactured_cycle("h2", GEOM, HYDROGEN, lambda_air=2.0, rpm=2000.0, wall_heat_loss_j=60.0)


@pytest.fixture(scope="module")
def without_wall_loss(cycle):
    return replace(cycle.case, trace=replace(cycle.case.trace, wall_heat_loss_j_per_deg=None))


@pytest.fixture(scope="module")
def pc_cycle():
    return manufactured_pre_chamber_cycle(GEOM, PC, HYDROGEN, lambda_air=2.0, rpm=2000.0)


@pytest.mark.unit
class TestManufacturedCycleWithPinOffset:
    @pytest.mark.parametrize("offset_m", [1.0e-3, 1.5e-3, -1.5e-3, 1.57e-3, 5.0e-3])
    def test_heat_release_is_recovered(self, offset_m: float) -> None:
        """The solver's own first step left the gas-property range near BDC for some offsets."""
        c = manufactured_cycle("offset", replace(GEOM, pin_offset_m=offset_m), HYDROGEN, lambda_air=2.0, rpm=2000.0)
        assert compute_cycle_metrics(c.case)["q_gross"] == pytest.approx(c.total_heat_release_j, rel=2e-4)

    @pytest.mark.parametrize("composition, share, efficiency", [("frozen", None, 1.0), ("burned_unburned", 0.01, 0.9)])
    def test_pre_chamber_cycle_integrates(self, composition, share, efficiency) -> None:
        c = manufactured_pre_chamber_cycle(
            replace(GEOM, pin_offset_m=1.5e-3), PC, HYDROGEN, lambda_air=2.0, rpm=2000.0,
            composition=composition, pc_energy_fraction=share, combustion_efficiency=efficiency)
        assert float(c.main_chamber_pressure_pa.max()) > 4.0e6


@pytest.mark.unit
class TestScalars:
    def test_scalar_must_not_replace_a_computed_metric(self, cycle) -> None:
        with pytest.raises(ValueError, match="p_max"):
            compute_cycle_metrics(replace(cycle.case, scalars={"p_max": 1.0}))

    def test_scalar_may_supply_a_metric_that_was_not_computed(self, cycle) -> None:
        m = compute_cycle_metrics(replace(cycle.case, scalars={"combustion_efficiency": 0.98, "nox_ppm_evo": 118.0}))
        assert m["combustion_efficiency"] == 0.98 and m["nox_ppm_evo"] == 118.0
        assert any("combustion_efficiency" in note for note in m.notes)


@pytest.mark.unit
class TestMissingWallHeatLoss:
    def test_metrics_say_that_the_loss_is_missing(self, cycle, without_wall_loss) -> None:
        assert not any("wall heat" in n.lower() for n in compute_cycle_metrics(cycle.case).notes)
        assert any("wall heat" in n.lower() for n in compute_cycle_metrics(without_wall_loss).notes)

    def test_comparison_report_warns(self, cycle, without_wall_loss, tmp_path: Path) -> None:
        a = write_case_directory(cycle.case, tmp_path / "a")
        b = write_case_directory(replace(without_wall_loss, name="no loss"), tmp_path / "b")
        report = write_comparison_report([a, b], tmp_path / "out", figure=False)
        hits = [w for w in report.warnings if "wall heat" in w.lower()]
        assert len(hits) == 1 and hits[0].startswith("no loss:")

    def test_multi_cycle_table_states_the_assumption(self, cycle) -> None:
        tr = cycle.case.trace
        result = analyze_cycles(cycle.case, MultiCycleTrace(
            crank_angle_deg=tr.crank_angle_deg, pressure_pa=np.vstack([tr.pressure_pa, 1.01 * tr.pressure_pa])))
        assert "wall heat" in result.to_markdown().lower()


@pytest.mark.unit
class TestFuelExergy:
    @pytest.mark.parametrize("name", ["ammonia", "hydrogenn", "methane"])
    def test_unknown_fuel_name_is_rejected(self, name: str) -> None:
        with pytest.raises(ValueError, match=name):
            compute_fuel_chemical_exergy(45.0e6, fuel_type=name)

    @pytest.mark.parametrize("name", ["jet-a1", "jp-8", "JP8"])
    def test_case_file_fuel_aliases_are_accepted(self, name: str) -> None:
        assert compute_fuel_chemical_exergy(43.2e6, fuel_type=name).phi_factor == 1.066

    def test_budget_warns_when_the_balance_does_not_close(self, cycle) -> None:
        """Dry air as the gas model of a burning hydrogen charge leaves about 5 % of the fuel exergy open."""
        tr, op = cycle.case.trace, cycle.case.operating_point
        kin = GEOM.evaluate(tr.crank_angle_deg)

        def budget(**gas):
            rates = compute_exergy_rates(
                tr.crank_angle_deg, tr.pressure_pa, tr.temperature_k, kin.volume_m3, kin.dv_dtheta_m3_per_deg,
                cycle.gross_heat_release_j_per_deg, tr.wall_heat_loss_j_per_deg,
                DeadStateConditions.from_altitude(0.0), op.trapped_mass_kg, 450.0, HYDROGEN_EXERGY_FACTOR, **gas)
            return compute_exergy_cycle_budget(rates, op.fuel_mass_per_cycle_kg, HYDROGEN.lhv_j_per_kg,
                                               HYDROGEN_EXERGY_FACTOR)

        with pytest.warns(UserWarning, match="does not close"):
            budget()


@pytest.mark.unit
class TestCaseFiles:
    def test_written_case_keeps_geometry_scalars_and_emissions(self, cycle, tmp_path: Path) -> None:
        geometry = replace(GEOM, pin_offset_m=1.57e-3, crown_area_multiplier=1.2)
        case = replace(cycle.case, geometry=geometry, scalars={"nox_ppm_evo": 118.0},
                       emissions_kg_per_cycle={"NOx": 2.1e-8})
        loaded = load_case(write_case_directory(case, tmp_path / "case")).case
        assert loaded.geometry == geometry
        assert dict(loaded.scalars) == {"nox_ppm_evo": 118.0}
        assert dict(loaded.emissions_kg_per_cycle) == {"NOx": 2.1e-8}

    def test_misspelled_uncertainty_key_is_rejected(self, cycle, tmp_path: Path) -> None:
        path = write_case_directory(cycle.case, tmp_path / "case", uncertainty={"pmax": 3.0e4})
        with pytest.raises(CaseFileError, match="pmax"):
            load_case(path)

    def test_uncertainties_of_scalars_and_emissions_are_accepted(self, cycle, tmp_path: Path) -> None:
        case = replace(cycle.case, scalars={"nox_ppm_evo": 118.0}, emissions_kg_per_cycle={"NOx": 2.1e-8})
        given = {"p_max": 5.0e4, "nox_ppm_evo": 5.0, "is_NOx": 1.0e-12, "ei_NOx": 1.0e-5}
        path = write_case_directory(case, tmp_path / "case", uncertainty=given)
        assert dict(load_case(path).uncertainties) == given


@pytest.mark.unit
class TestGridConvergence:
    def test_plotted_curve_uses_the_order_of_the_gci(self) -> None:
        """With the order of the extrapolation, the curve passes through the fine and medium solutions."""
        phi = 10.0 + 2.0 * np.array([1.0, 1.5, 2.25]) ** 3.5
        gci = compute_gci(*phi, h1=1.0, h2=1.5, h3=2.25, formal_order=2.0)
        assert gci.order_limited
        curve = plot_gci_convergence(gci, metric_unit="").axes[0].get_lines()[0]
        x, y = np.asarray(curve.get_xdata(), dtype=float), np.asarray(curve.get_ydata(), dtype=float)
        np.testing.assert_allclose(np.interp([1.0, 1.5], x, y), phi[:2], rtol=1e-4)
        assert "2.00" in str(curve.get_label())

    def test_identical_solutions_warn(self) -> None:
        with pytest.warns(UserWarning, match="identical"):
            compute_gci(1.0, 1.0, 1.0, r21=1.5, r32=1.5)


@pytest.mark.unit
def test_knock_method_is_never_replaced(cycle) -> None:
    """A trace that is too coarse for the band-pass filter gave Eng's estimate from the pressure-rise rate instead."""
    tr = cycle.case.trace
    gas = make_product_mixture(cycle.case.operating_point.fuel, cycle.case.operating_point.lambda_air)
    theta, p, t = tr.crank_angle_deg, tr.pressure_pa, tr.temperature_k
    with pytest.raises(ValueError, match="holds no frequencies above"):
        compute_knock_metrics(theta, p, t, 2000.0, mixture=gas, band_hz=(4e3, 2e4))
    with pytest.raises(ValueError, match="not both"):
        compute_knock_metrics(theta, p, t, 2000.0, mixture=gas)
    with pytest.raises(ValueError, match="not both"):
        compute_knock_metrics(theta, p, t, 2000.0, mixture=gas, band_hz=(1e3, 2e3), use_prr_correlation=True)
    estimate = compute_knock_metrics(theta, p, t, 2000.0, mixture=gas, use_prr_correlation=True)
    assert estimate.method == "pressure_rise_correlation" and estimate.knock_pressure_pa is None
    fine = np.arange(-60.0, 60.0, 0.1)
    p, t = np.interp(fine, theta, p), np.interp(fine, theta, t)
    measured = compute_knock_metrics(fine, p, t, 2000.0, mixture=gas, band_hz=(4e3, 2e4))
    assert measured.method == "bandpass" and measured.knock_pressure_pa is not None
    with pytest.raises(ValueError, match="uneven"):
        compute_knock_metrics(fine + 0.02 * np.sin(fine), p, t, 2000.0, mixture=gas, band_hz=(4e3, 2e4))


class TestOrificeModelPressureOffset:
    """Without zone temperatures the mass exchange follows the small difference of two pressure traces."""

    def test_failure_names_the_pressure_offset(self, pc_cycle) -> None:
        unburned = make_reactant_mixture(HYDROGEN, 2.0)
        with pytest.raises(PhysicalBoundsError, match="offset between the two pressure traces"):
            analyze_pre_chamber(
                pc_cycle.crank_angle_deg, pc_cycle.pre_chamber_pressure_pa + 5000.0,
                pc_cycle.main_chamber_pressure_pa, pc_cycle.main_chamber_volume_m3, PC, rpm=2000.0,
                mixture_pc=unburned, mixture_mc=unburned, trapped_mass_kg=pc_cycle.trapped_mass_kg,
                main_chamber_dv_dtheta_m3_per_deg=pc_cycle.main_chamber_dv_dtheta_m3_per_deg)

    @pytest.mark.parametrize("with_temperatures", [True, False])
    def test_report_states_the_sensitivity_only_for_the_orifice_model(
            self, cycle, pc_cycle, tmp_path: Path, with_temperatures: bool) -> None:
        c = pc_cycle
        temperature = c.main_chamber_temperature_k if with_temperatures else None
        op = replace(cycle.case.operating_point, trapped_mass_kg=c.trapped_mass_kg, wall_temperature_k=450.0)
        case = replace(cycle.case, operating_point=op, wall_heat_transfer=WallHeatTransfer("hohenberg"), trace=replace(
            cycle.case.trace, crank_angle_deg=c.crank_angle_deg, pressure_pa=c.main_chamber_pressure_pa,
            volume_m3=c.main_chamber_volume_m3, temperature_k=temperature, wall_heat_loss_j_per_deg=None))
        path = write_case_directory(case, tmp_path / "case")
        header, columns = ["Crank Angle [deg]", "Pressure [Pa]"], [c.crank_angle_deg, c.pre_chamber_pressure_pa]
        if with_temperatures:
            header.append("Temperature [K]")
            columns.append(c.pre_chamber_temperature_k)
        np.savetxt(path.parent / "pc.csv", np.column_stack(columns), delimiter=",", header=",".join(header),
                   comments="")
        with path.open("a", encoding="utf-8") as handle:
            handle.write("\n[pre_chamber]\nvolume_m3 = 1.0e-6\norifice_count = 6\norifice_diameter_m = 1.2e-3\n"
                         'discharge_coefficient = 0.7\nfile = "pc.csv"\n')
        report = write_pre_chamber_report(path, tmp_path / "out", figure=False, variable_composition=False)
        assert ("offset between the two pressure traces" in report.markdown) is not with_temperatures
        # The correlation of the case covers the main chamber only.
        assert "No wall heat-loss data for the pre-chamber" in report.markdown
        assert "Main chamber: Wall heat loss from the Hohenberg correlation" in report.markdown


@pytest.mark.unit
def test_consistent_gas_model_closes_without_warning() -> None:
    """A frozen charge whose heat release is defined with the same gas model closes to discretization error."""
    air = make_product_mixture(HYDROGEN, 50.0)
    theta = np.arange(-120.0, 120.01, 0.25)
    kin = GEOM.evaluate(theta)
    mass, t0 = 5.0e-4, 500.0
    pressure = mass * air.specific_gas_constant * t0 / kin.volume_m3
    # Isothermal charge: dQ = p dV, positive during expansion.
    dq = pressure * kin.dv_dtheta_m3_per_deg
    rates = compute_exergy_rates(theta, pressure, np.full_like(theta, t0), kin.volume_m3, kin.dv_dtheta_m3_per_deg,
                                 dq, np.zeros_like(theta), DeadStateConditions.from_altitude(0.0), mass, 450.0, 1.0,
                                 gas_mixture=air)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        compute_exergy_cycle_budget(rates, 1.0e-5, 1.2e8, 1.0)


@pytest.mark.unit
@pytest.mark.parametrize("name", ["synthetic_slow_burn", "synthetic_fast_burn"])
def test_committed_example_cases_release_their_fuel_energy(name: str) -> None:
    """The example traces have to come from the current forward model (examples/make_example_cases.py)."""
    case = load_case(Path(__file__).resolve().parents[1] / "examples" / "cases" / name).case
    assert compute_cycle_metrics(case)["heat_release_fraction"] == pytest.approx(1.0, abs=1e-3)
