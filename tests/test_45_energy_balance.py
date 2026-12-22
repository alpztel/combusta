"""Energy balances: measured engines, a motored cycle, and the residual of CFD averages.

The measured data are excerpts of two open data sets (CC BY 4.0, see
``data/open_engines/README.md``). Other references: Pipitone and Beccari (2007), Broekaert (2018).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from combusta import (
    DIESEL_SURROGATE,
    HYDROGEN,
    ISO_OCTANE,
    CycleTrace,
    EngineCase,
    Fuel,
    OperatingPoint,
    PreChamberGeometry,
    SliderCrankGeometry,
    WallHeatTransfer,
    closed_cycle_energy_residual,
    compute_cycle_metrics,
    estimate_pressure_offset,
    make_product_mixture,
    make_reactant_mixture,
    manufactured_cycle,
    verify_tdc_phasing,
)

DATA = Path(__file__).parent / "data" / "open_engines" / "rwth_energy"
ETHANOL = Fuel(name="ethanol", carbon_atoms=2.0, hydrogen_atoms=6.0, oxygen_atoms=1.0, lhv_j_per_kg=26.8e6)
METHANOL = Fuel(name="methanol", carbon_atoms=1.0, hydrogen_atoms=4.0, oxygen_atoms=1.0, lhv_j_per_kg=19.9e6)
# Combustion loss over the energy of the published HC (doi:10.5281/zenodo.10911963, 1.88 to 1.97 at lambda 1.6 to 1.8).
ETHANOL_LOSS_TO_HC = 1.92
POINTS = ("ethanol_6", "ethanol_15", "methanol_12")


@pytest.fixture(scope="module")
def measured() -> tuple[pd.DataFrame, pd.DataFrame]:
    return pd.read_csv(DATA / "pressure.csv"), pd.read_csv(DATA / "published.csv").set_index("point")


def _engine(ratio: float) -> SliderCrankGeometry:
    return SliderCrankGeometry(bore_m=0.075, stroke_m=0.1132, conrod_m=0.220, compression_ratio=ratio)


def _analyze(data, point: str, model: WallHeatTransfer | None) -> tuple[dict[str, float], pd.Series, float]:
    """Metrics, published row, and combustion efficiency (from the HC emission where only that is known)."""
    traces, published = data
    row = published.loc[point]
    fuel = METHANOL if point.startswith("methanol") else ETHANOL
    mass = row["fuel_kg_per_h"] / 6.0e4  # 2000 rev/min, four-stroke
    air = row["air_kg_per_h"] / 6.0e4 if np.isfinite(row["air_kg_per_h"]) else row["lambda_exhaust"] * fuel.stoichiometric_afr * mass
    case = EngineCase(
        name=point, source="test_bench", geometry=_engine(row["compression_ratio"]), wall_heat_transfer=model,
        operating_point=OperatingPoint(rpm=2000.0, fuel=fuel, lambda_air=row["lambda_exhaust"], fuel_mass_per_cycle_kg=mass,
                                       trapped_mass_kg=1.03 * (mass + air), wall_temperature_k=450.0),
        trace=CycleTrace(traces["Crank Angle [deg]"].to_numpy(), traces[f"{point} main [bar]"].to_numpy() * 1e5))
    values = dict(compute_cycle_metrics(case, combustion_window_deg=(-25.0, 100.0)).values)
    efficiency = (row["combustion_efficiency_pct"] / 100.0 if np.isfinite(row["combustion_efficiency_pct"])
                  else 1.0 - ETHANOL_LOSS_TO_HC * row["hc_g_per_kwh"] / 3.6e9 * fuel.lhv_j_per_kg * row["net_efficiency_pct"] / 100.0)
    return values, row, efficiency


@pytest.mark.strict_audit
class TestMeasuredEnergyBalance:
    """RWTH single-cylinder engine; fuel, air, and emissions were measured together with the pressure."""

    def test_flows_agree_with_the_exhaust_gas(self, measured) -> None:
        for point in ("ethanol_6", "ethanol_15"):
            row = measured[1].loc[point]
            from_flows = row["air_kg_per_h"] / (row["fuel_kg_per_h"] * ETHANOL.stoichiometric_afr)
            assert from_flows == pytest.approx(row["lambda_exhaust"], rel=0.02)

    @pytest.mark.parametrize("point", POINTS)
    def test_net_efficiency(self, measured, point: str) -> None:
        values, row, _ = _analyze(measured, point, None)
        work = values["imep_net"] * _engine(row["compression_ratio"]).displaced_volume_m3
        fuel_energy = row["fuel_kg_per_h"] / 6.0e4 * row["lhv_mj_per_kg"] * 1e6
        assert 100.0 * work / fuel_energy == pytest.approx(row["net_efficiency_pct"], abs=0.5)

    @pytest.mark.parametrize(("point", "tolerance"), [("ethanol_6", 0.075), ("ethanol_15", 0.035), ("methanol_12", 0.05)])
    def test_heat_release_and_fuel_energy(self, measured, point: str, tolerance: float) -> None:
        """Without a wall loss 14 to 20 % are missing; the uncalibrated correlation supplies most of it."""
        without, _, efficiency = _analyze(measured, point, None)
        loss, _, _ = _analyze(measured, point, WallHeatTransfer("hohenberg"))
        assert 0.12 < efficiency - without["heat_release_fraction"] < 0.24
        assert 0.0 < efficiency - loss["heat_release_fraction"] < tolerance

    def test_second_engine_and_load(self) -> None:
        """TNO heavy-duty diesel engine, 2.8 to 14.9 bar: the uncalibrated correlation misses 490 to 590 J at every load."""
        folder = DATA.parent / "tno_diesel"
        traces, published = pd.read_csv(folder / "pressure.csv"), pd.read_csv(folder / "published.csv")
        geometry = SliderCrankGeometry(bore_m=0.170, stroke_m=0.180, conrod_m=0.3397, compression_ratio=14.0)
        missing = []
        for _, row in published.iterrows():
            case = EngineCase(
                name=f"{row['torque_nm']:.0f} Nm", source="test_bench", geometry=geometry, wall_heat_transfer=WallHeatTransfer("hohenberg"),
                operating_point=OperatingPoint(
                    rpm=row["rpm"], fuel=DIESEL_SURROGATE, lambda_air=row["lambda_air"], fuel_mass_per_cycle_kg=row["fuel_kg_per_cycle"],
                    trapped_mass_kg=1.03 * (row["fuel_kg_per_cycle"] + row["air_kg_per_cycle"]), wall_temperature_k=450.0,
                    intake_valve_closing_deg=-140.0, exhaust_valve_opening_deg=130.0),
                trace=CycleTrace(traces["Crank Angle [deg]"].to_numpy(), traces[f"{row['torque_nm']:.0f} Nm [bar]"].to_numpy() * 1e5))
            released = compute_cycle_metrics(case, combustion_window_deg=(-25.0, 125.0)).values["q_gross"]
            missing.append(row["combustion_efficiency"] * row["fuel_kg_per_cycle"] * 42.7e6 - released)
        assert all(430.0 < m < 650.0 for m in missing)
        assert missing[0] / (published["fuel_kg_per_cycle"].iloc[0] * 42.7e6) > 0.15
        assert missing[-1] / (published["fuel_kg_per_cycle"].iloc[-1] * 42.7e6) < 0.05

    def test_orifice_model_during_compression(self, measured) -> None:
        """One discharge coefficient describes the pressure difference of up to 4.4 bar."""
        traces, published = measured
        theta = traces["Crank Angle [deg]"].to_numpy()
        main, pre = (traces[f"methanol_12 {name} [bar]"].to_numpy() * 1e5 for name in ("main", "pre-chamber"))
        chamber = PreChamberGeometry(volume_m3=1.08e-6, orifice_count=6, orifice_diameter_m=0.85e-3, discharge_coefficient=0.7)
        volume = _engine(17.6).evaluate(theta).volume_m3 - chamber.volume_m3
        found = [estimate_pressure_offset(theta, pre, main, volume, chamber, rpm=2000.0, trapped_mass_kg=1.31e-3,
                                          mixture=make_reactant_mixture(METHANOL, 2.9022), window_deg=(start, -30.0))
                 for start in (-150.0, -120.0, -100.0, -80.0, -60.0)]
        coefficients = [f.effective_discharge_coefficient for f in found]
        assert np.ptp(coefficients) < 0.01 and 0.53 < np.mean(coefficients) < 0.57
        assert max(f.residual_rms_pa for f in found) < 3.0e3


class TestMotoredCycle:
    """``combustion_efficiency = 0``: compression and expansion of the unburned charge."""

    def test_adiabatic_cycle_is_reversible(self) -> None:
        cycle = manufactured_cycle("motored", _engine(12.0), ISO_OCTANE, lambda_air=1.0, rpm=1500.0, combustion_efficiency=0.0)
        pressure = cycle.case.trace.pressure_pa
        np.testing.assert_allclose(pressure, pressure[::-1], rtol=1e-6)
        assert cycle.total_heat_release_j == 0.0
        assert not np.any(cycle.mass_fraction_burned) and not np.any(cycle.gross_heat_release_j_per_deg)

    @pytest.mark.strict_audit
    def test_loss_angle_against_a_tdc_sensor(self) -> None:
        """Pipitone and Beccari (2007), Table 4, 0.5 bar: capacitive sensor, +-0.1 deg. Blow-by is not modelled."""
        geometry = SliderCrankGeometry(bore_m=0.0708, stroke_m=0.0789, conrod_m=3.27 * 0.0789 / 2.0, compression_ratio=9.8)
        for rpm, reference in ((1500.0, 0.79), (2000.0, 0.73), (2500.0, 0.73), (3000.0, 0.74)):
            cycle = manufactured_cycle(
                "motored", geometry, ISO_OCTANE, lambda_air=1.0e3, rpm=rpm, p_ivc_pa=0.5e5, t_ivc_k=320.0,
                combustion_efficiency=0.0, wall_heat_transfer=WallHeatTransfer("hohenberg"), wall_temperature_k=370.0,
                theta_range_deg=(-150.0, 130.0))
            angle = verify_tdc_phasing(cycle.case.trace.crank_angle_deg, cycle.case.trace.pressure_pa,
                                       tolerance_deg=2.0).loss_angle_deg
            assert reference - 0.25 < angle < reference, rpm

    @pytest.mark.strict_audit
    def test_heat_flux_against_an_independent_evaluation(self) -> None:
        """Broekaert (2018), Table 4.4: motored CFR engine, peak 34 W/cm2 measured, Hohenberg 17 % lower."""
        geometry = SliderCrankGeometry(bore_m=0.08306, stroke_m=0.1142, conrod_m=0.254, compression_ratio=10.0)
        cycle = manufactured_cycle("motored", geometry, ISO_OCTANE, lambda_air=1.0e3, rpm=900.0, p_ivc_pa=1.0e5, t_ivc_k=373.0,
                                   combustion_efficiency=0.0, wall_heat_transfer=WallHeatTransfer("hohenberg"),
                                   wall_temperature_k=400.0, theta_range_deg=(-150.0, 130.0))
        trace = cycle.case.trace
        assert trace.wall_heat_loss_j_per_deg is not None
        flux = trace.wall_heat_loss_j_per_deg * 6.0 * 900.0 / geometry.evaluate(trace.crank_angle_deg).wall_area_m2
        assert flux.max() / 1e4 == pytest.approx(0.83 * 34.0, rel=0.12)


class TestEnergyResidual:
    """Closed-cycle balance of cylinder averages."""

    @pytest.fixture(scope="class")
    @classmethod
    def averages(cls) -> dict[str, np.ndarray]:
        """Averages as a CFD solver writes them, from a cycle that conserves energy."""
        cycle = manufactured_cycle("h2", _engine(11.0), HYDROGEN, lambda_air=2.0, rpm=1500.0, resolution_deg=0.1,
                                   wall_heat_transfer=WallHeatTransfer("hohenberg"), wall_temperature_k=400.0)
        trace, burned = cycle.case.trace, cycle.mass_fraction_burned
        gas_u, gas_b = make_reactant_mixture(HYDROGEN, 2.0), make_product_mixture(HYDROGEN, 2.0)
        assert trace.temperature_k is not None and trace.volume_m3 is not None and trace.wall_heat_loss_j_per_deg is not None
        t = trace.temperature_k
        return {"crank_angle_deg": trace.crank_angle_deg, "pressure_pa": trace.pressure_pa, "volume_m3": trace.volume_m3,
                "mass_kg": np.full_like(t, float(cycle.case.operating_point.trapped_mass_kg or 0.0)),
                "specific_enthalpy_j_per_kg": (1.0 - burned) * gas_u.enthalpy(t) + burned * gas_b.enthalpy(t),
                "wall_heat_loss_j_per_deg": trace.wall_heat_loss_j_per_deg}

    def test_conserving_cycle_closes(self, averages) -> None:
        result = closed_cycle_energy_residual(**averages)
        assert np.max(np.abs(result.residual_j)) < 0.05
        assert result.wall_heat_loss_j[-1] > 50.0 and result.work_j[-1] > 100.0
        np.testing.assert_allclose(result.internal_energy_change_j, -result.work_j - result.wall_heat_loss_j, atol=0.05)
        assert result.internal_energy_change_j[0] == 0.0

    def test_loss_is_found_where_it_occurs(self, averages) -> None:
        """Energy that disappears between 10 and 40 deg."""
        theta = averages["crank_angle_deg"]
        lost = 80.0 * np.clip((theta - 10.0) / 30.0, 0.0, 1.0)
        changed = {**averages, "specific_enthalpy_j_per_kg": averages["specific_enthalpy_j_per_kg"] - lost / averages["mass_kg"]}
        result = closed_cycle_energy_residual(**changed)
        assert result.change(-180.0, 10.0) == pytest.approx(0.0, abs=0.1)
        assert result.change(10.0, 40.0) == pytest.approx(-80.0, abs=0.1)
        assert result.change(40.0, 180.0) == pytest.approx(0.0, abs=0.1)

    def test_invalid_input(self, averages) -> None:
        with pytest.raises(ValueError, match="same length"):
            closed_cycle_energy_residual(**{**averages, "mass_kg": averages["mass_kg"][:-1]})
        with pytest.raises(ValueError, match="strictly increasing"):
            closed_cycle_energy_residual(**{**averages, "crank_angle_deg": averages["crank_angle_deg"][::-1]})
        result = closed_cycle_energy_residual(**averages)
        with pytest.raises(ValueError, match="inside the trace"):
            result.change(-200.0, 10.0)

    def test_mass_change_is_refused(self, averages) -> None:
        """Mass that crosses the boundary carries enthalpy; the balance would be wrong without saying so."""
        with pytest.raises(ValueError, match="mass changes by 2 %"):
            closed_cycle_energy_residual(**{**averages, "mass_kg": averages["mass_kg"] * np.linspace(1.0, 0.98, averages["mass_kg"].size)})
