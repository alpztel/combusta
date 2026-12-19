"""Pre-chamber analysis with burned/unburned composition in both volumes (issue #13).

Verification by a manufactured two-volume cycle whose gas is a mixture of unburned
hydrogen-air charge and its products, with burned gas carried by the jet:

* the forward model conserves mass and absolute (formation-inclusive) energy, and its
  burned mass times the heat of combustion equals the prescribed heat release;
* the frozen-composition analysis reproduces the expected bias (several per cent);
* the burned/unburned analysis removes it for all three mass sources, recovers the
  burned fractions, and does not credit the main chamber with burned gas from the jet.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import cumulative_trapezoid, trapezoid

from combusta import (
    HYDROGEN,
    PhysicalBoundsError,
    SliderCrankGeometry,
    analyze_pre_chamber,
    make_product_mixture,
    make_reactant_mixture,
    manufactured_pre_chamber_cycle,
    pre_chamber_metrics,
)
from combusta.prechamber import PreChamberGeometry
from combusta.thermo.heat_release import REFERENCE_TEMPERATURE_K

GEOM = SliderCrankGeometry(bore_m=0.086, stroke_m=0.086, conrod_m=0.145, compression_ratio=12.0)
PC = PreChamberGeometry(volume_m3=1.0e-6, orifice_count=6, orifice_diameter_m=1.2e-3, discharge_coefficient=0.7)
UNBURNED = make_reactant_mixture(HYDROGEN, 2.0)
BURNED = make_product_mixture(HYDROGEN, 2.0)
MC_START_DEG = -8.0
# A volume can only burn the charge it holds: the pre-chamber loses charge through the
# jet while it burns, so its share lies well below V_pc / (V_pc + V_c) = 0.0215.


def _heat_of_combustion() -> float:
    t0 = np.array([REFERENCE_TEMPERATURE_K])
    return float((UNBURNED.enthalpy(t0) - BURNED.enthalpy(t0))[0])


@pytest.fixture(scope="module")
def cycle():
    return manufactured_pre_chamber_cycle(
        GEOM, PC, HYDROGEN, lambda_air=2.0, rpm=2000.0, composition="burned_unburned",
        pc_energy_fraction=0.01, combustion_efficiency=0.9, mc_start_deg=MC_START_DEG,
    )


def _sources(cycle) -> dict[str, dict]:
    return {
        "masses": dict(pre_chamber_mass_kg=cycle.pre_chamber_mass_kg,
                       main_chamber_mass_kg=cycle.main_chamber_mass_kg),
        "temperatures": dict(pre_chamber_temperature_k=cycle.pre_chamber_temperature_k,
                             main_chamber_temperature_k=cycle.main_chamber_temperature_k),
        "orifice": dict(trapped_mass_kg=cycle.trapped_mass_kg),
    }


def _analyze(cycle, source: str, burned=BURNED, **kw):
    return analyze_pre_chamber(
        cycle.crank_angle_deg, cycle.pre_chamber_pressure_pa, cycle.main_chamber_pressure_pa,
        cycle.main_chamber_volume_m3, PC, rpm=cycle.rpm, mixture_pc=UNBURNED, mixture_mc=UNBURNED,
        burned_mixture=burned, main_chamber_dv_dtheta_m3_per_deg=cycle.main_chamber_dv_dtheta_m3_per_deg,
        **_sources(cycle)[source], **kw,
    )


@pytest.fixture(scope="module")
def orifice_result(cycle):
    # The orifice source re-integrates the zone masses in every iteration (a few seconds).
    return _analyze(cycle, "orifice")


@pytest.mark.strict_audit
class TestForwardModel:
    def test_conserves_mass_and_absolute_energy(self, cycle) -> None:
        np.testing.assert_allclose(cycle.pre_chamber_mass_kg + cycle.main_chamber_mass_kg,
                                   cycle.trapped_mass_kg, rtol=1e-12)

        def energy(m, y, t):
            return m * ((1.0 - y) * UNBURNED.internal_energy(t) + y * BURNED.internal_energy(t))

        e = (energy(cycle.pre_chamber_mass_kg, cycle.pre_chamber_burned_fraction, cycle.pre_chamber_temperature_k)
             + energy(cycle.main_chamber_mass_kg, cycle.main_chamber_burned_fraction,
                      cycle.main_chamber_temperature_k))
        work = cumulative_trapezoid(cycle.main_chamber_pressure_pa * cycle.main_chamber_dv_dtheta_m3_per_deg,
                                    cycle.crank_angle_deg, initial=0)
        # Adiabatic with absolute energies: combustion converts energy, it does not add any.
        q_total = cycle.q_pc_total_j + cycle.q_mc_total_j
        assert float(np.max(np.abs(e + work - e[0]))) < 2e-5 * q_total

    def test_burned_mass_matches_prescribed_heat_release(self, cycle) -> None:
        y_pc, y_mc = cycle.pre_chamber_burned_fraction, cycle.main_chamber_burned_fraction
        assert float(min(y_pc.min(), y_mc.min())) >= 0.0 and float(max(y_pc.max(), y_mc.max())) <= 1.0
        burned = cycle.pre_chamber_mass_kg[-1] * y_pc[-1] + cycle.main_chamber_mass_kg[-1] * y_mc[-1]
        # Both sides are integrated by the ODE solver, whose global error is not bounded by
        # its local rtol (1e-10); 5e-8 has been seen on CI, hence 1e-6.
        assert burned * _heat_of_combustion() == pytest.approx(cycle.q_pc_total_j + cycle.q_mc_total_j, rel=1e-6)

    def test_jet_carries_burned_gas_before_main_ignition(self, cycle) -> None:
        before = cycle.crank_angle_deg <= MC_START_DEG
        assert float(cycle.main_chamber_burned_fraction[before][-1]) > 1e-3

    def test_rejects_burning_more_than_the_pre_chamber_holds(self) -> None:
        with pytest.raises(PhysicalBoundsError, match="burns more than a volume contains"):
            manufactured_pre_chamber_cycle(GEOM, PC, HYDROGEN, lambda_air=2.0, rpm=2000.0,
                                           composition="burned_unburned")

    def test_argument_validation(self) -> None:
        with pytest.raises(ValueError, match="composition must be"):
            manufactured_pre_chamber_cycle(GEOM, PC, HYDROGEN, lambda_air=2.0, rpm=2000.0,
                                           composition="mixed")  # type: ignore[arg-type]
        with pytest.raises(PhysicalBoundsError, match="combustion_efficiency"):
            manufactured_pre_chamber_cycle(GEOM, PC, HYDROGEN, lambda_air=2.0, rpm=2000.0,
                                           combustion_efficiency=1.2)


@pytest.mark.strict_audit
class TestBiasReproducedAndRemoved:
    @pytest.mark.parametrize("source", ["masses", "temperatures", "orifice"])
    def test_frozen_composition_is_biased(self, cycle, source) -> None:
        m = pre_chamber_metrics(_analyze(cycle, source, burned=None), rpm=cycle.rpm)
        # Hydrogen at lambda = 2: the frozen model misses the change of R and c_v.
        assert abs(m.q_mc_gross_j / cycle.q_mc_total_j - 1.0) > 0.03
        assert abs(m.q_pc_gross_j / cycle.q_pc_total_j - 1.0) > 0.01

    @pytest.mark.parametrize("source", ["masses", "temperatures"])
    def test_composition_recovers_heat_release_from_traces(self, cycle, source) -> None:
        result = _analyze(cycle, source)
        m = pre_chamber_metrics(result, rpm=cycle.rpm)
        assert m.q_pc_gross_j == pytest.approx(cycle.q_pc_total_j, rel=2e-4)
        assert m.q_mc_gross_j == pytest.approx(cycle.q_mc_total_j, rel=1e-5)
        assert 1 <= result.property_iterations < 50
        assert result.pre_chamber_burned_fraction is not None and result.main_chamber_burned_fraction is not None
        np.testing.assert_allclose(result.pre_chamber_burned_fraction, cycle.pre_chamber_burned_fraction, atol=1e-3)
        np.testing.assert_allclose(result.main_chamber_burned_fraction, cycle.main_chamber_burned_fraction,
                                   atol=2e-4)

    def test_composition_recovers_heat_release_with_orifice_model(self, cycle, orifice_result) -> None:
        m = pre_chamber_metrics(orifice_result, rpm=cycle.rpm)
        assert orifice_result.mass_source == "orifice"
        # The orifice mass is integrated from spline-interpolated pressures (see test_14).
        assert m.q_pc_gross_j == pytest.approx(cycle.q_pc_total_j, rel=2e-3)
        assert m.q_mc_gross_j == pytest.approx(cycle.q_mc_total_j, rel=5e-5)
        np.testing.assert_allclose(orifice_result.pre_chamber_mass_kg, cycle.pre_chamber_mass_kg, rtol=1e-3)

    def test_timing_matches_the_prescribed_burns(self, cycle) -> None:
        m = pre_chamber_metrics(_analyze(cycle, "masses"), rpm=cycle.rpm)
        theta = cycle.crank_angle_deg
        for dq, ca50 in ((cycle.dq_pc_j_per_deg, m.pc_ca50_deg), (cycle.dq_mc_j_per_deg, m.mc_ca50_deg)):
            cum = cumulative_trapezoid(dq, theta, initial=0)
            assert ca50 == pytest.approx(float(np.interp(0.5, cum / cum[-1], theta)), abs=0.05)

    def test_jet_burned_gas_is_not_heat_release_of_the_main_chamber(self, cycle) -> None:
        result = _analyze(cycle, "masses")
        theta = cycle.crank_angle_deg
        before = theta <= MC_START_DEG
        q_mc_before = float(trapezoid(result.dq_mc_gross_j_per_deg[before], theta[before]))
        assert abs(q_mc_before) < 1e-3 * cycle.q_pc_total_j
        # Without the inflow term the main chamber would be credited with this energy.
        y_mc = result.main_chamber_burned_fraction
        y_pc = result.pre_chamber_burned_fraction
        assert y_mc is not None and y_pc is not None
        x = result.transfer_rate_kg_per_deg
        inflow_term = _heat_of_combustion() * np.where(x > 0.0, (y_pc - y_mc) * x, 0.0)
        assert float(trapezoid(inflow_term[before], theta[before])) > 0.1 * cycle.q_pc_total_j

    def test_apparent_is_gross_minus_wall_loss(self, cycle) -> None:
        wall = np.full_like(cycle.crank_angle_deg, 0.0)
        result = _analyze(cycle, "masses", wall_heat_loss_mc_j_per_deg=wall)
        np.testing.assert_array_equal(result.dq_mc_apparent_j_per_deg, result.dq_mc_gross_j_per_deg)


class TestValidation:
    def test_frozen_result_has_no_burned_fractions(self, cycle) -> None:
        result = _analyze(cycle, "masses", burned=None)
        assert result.pre_chamber_burned_fraction is None
        assert result.main_chamber_burned_fraction is None
        assert result.property_iterations == 0

    def test_requires_one_charge_for_both_volumes(self, cycle) -> None:
        with pytest.raises(ValueError, match="one unburned charge"):
            analyze_pre_chamber(
                cycle.crank_angle_deg, cycle.pre_chamber_pressure_pa, cycle.main_chamber_pressure_pa,
                cycle.main_chamber_volume_m3, PC, rpm=cycle.rpm, mixture_pc=make_reactant_mixture(HYDROGEN, 1.0),
                mixture_mc=UNBURNED, burned_mixture=BURNED, trapped_mass_kg=cycle.trapped_mass_kg,
            )

    def test_iteration_settings(self, cycle) -> None:
        with pytest.raises(ValueError, match="max_property_iterations"):
            _analyze(cycle, "masses", max_property_iterations=0)
        with pytest.raises(PhysicalBoundsError, match="did not converge"):
            _analyze(cycle, "masses", max_property_iterations=1)


@pytest.mark.strict_audit
class TestCaseFile:
    def test_report_uses_composition_by_default(self, cycle, tmp_path) -> None:
        from combusta import write_pre_chamber_case_directory, write_pre_chamber_report

        path = write_pre_chamber_case_directory(
            cycle, GEOM, PC, tmp_path / "pc", name="synthetic_pc_burned", fuel_key="hydrogen",
            lambda_air=2.0, include_temperatures=True,
        )
        report = write_pre_chamber_report(path, tmp_path / "out", figure=False)
        assert report.result.main_chamber_burned_fraction is not None
        # The CSV round trip rounds the traces, hence the looser tolerance than above.
        assert report.metrics.q_pc_gross_j == pytest.approx(cycle.q_pc_total_j, rel=2e-3)
        assert report.metrics.q_mc_gross_j == pytest.approx(cycle.q_mc_total_j, rel=1e-3)
        assert "burned mass fraction" in report.markdown

        frozen = write_pre_chamber_report(path, tmp_path / "frozen", figure=False, variable_composition=False)
        assert abs(frozen.metrics.q_mc_gross_j / cycle.q_mc_total_j - 1.0) > 0.03
        assert "frozen unburned-charge gas model" in frozen.markdown
