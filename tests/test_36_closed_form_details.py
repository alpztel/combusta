"""Closed-form checks of details that a second sample of deliberate errors left undetected.

Each test covers a quantity that appears in a report but was only checked loosely: jet
timing, apparent heat release, windowed pegging, the default swept volume of the Woschni
model, the validation summary, the speed of sound, and the entropy constants of the gases.
"""

from __future__ import annotations

import math
import re

import numpy as np
import pytest

from combusta import (
    HYDROGEN,
    MultiCycleTrace,
    SliderCrankGeometry,
    analyze_pre_chamber,
    compute_isa_conditions,
    compute_woschni_heat_transfer,
    make_reactant_mixture,
    peg_to_reference_pressure,
    pre_chamber_metrics,
    validate,
)
from combusta.prechamber import PreChamberGeometry
from combusta.thermo.nasa_polynomials import SPECIES_DB

GEOM = SliderCrankGeometry(bore_m=0.086, stroke_m=0.086, conrod_m=0.145, compression_ratio=12.0)


@pytest.fixture(scope="module")
def two_volumes():
    """Two volumes with a prescribed pressure difference 1e5 cos(pi (theta - 1.3) / 20) Pa near TDC."""
    theta = np.arange(-60.0, 60.01, 0.5)
    v_mc = GEOM.evaluate(theta).volume_m3
    p_mc = 1.0e5 * (GEOM.evaluate(np.array([-180.0])).volume_m3[0] / v_mc) ** 1.35
    dp = 1.0e5 * np.cos(math.pi * (theta - 1.3) / 20.0)
    ones = np.ones_like(theta)
    result = analyze_pre_chamber(
        theta, p_mc + dp, p_mc, v_mc,
        PreChamberGeometry(volume_m3=1.0e-6, orifice_count=6, orifice_diameter_m=1.2e-3, discharge_coefficient=0.7),
        rpm=2000.0, mixture_pc=make_reactant_mixture(HYDROGEN, 2.0), mixture_mc=make_reactant_mixture(HYDROGEN, 2.0),
        pre_chamber_temperature_k=900.0 * ones, main_chamber_temperature_k=800.0 * ones,
        wall_heat_loss_pc_j_per_deg=0.3 * ones, wall_heat_loss_mc_j_per_deg=2.0 * ones)
    return result


@pytest.mark.unit
class TestPreChamberDetails:
    def test_jet_starts_and_ends_at_the_zero_crossings(self, two_volumes) -> None:
        """The cosine crosses zero at 1.3 -+ 10 deg, between two samples."""
        m = pre_chamber_metrics(two_volumes, rpm=2000.0, window_deg=(-15.0, 15.0))
        assert (m.jet_start_deg, m.jet_end_deg) == pytest.approx((-8.7, 11.3), abs=1e-3)
        assert (m.theta_dp_max_deg, m.dp_max_pa) == pytest.approx((1.5, 1.0e5), rel=1e-3)

    def test_apparent_is_gross_minus_wall_loss(self, two_volumes) -> None:
        r = two_volumes
        np.testing.assert_allclose(r.dq_pc_gross_j_per_deg - r.dq_pc_apparent_j_per_deg, 0.3, rtol=1e-9)
        np.testing.assert_allclose(r.dq_mc_gross_j_per_deg - r.dq_mc_apparent_j_per_deg, 2.0, rtol=1e-9)


@pytest.mark.unit
def test_pegging_window_is_centred_on_the_reference_angle() -> None:
    """For p = a + b theta the window mean is the pressure at the reference angle."""
    theta = np.arange(-180.0, 181.0, 1.0)
    trace = MultiCycleTrace(theta, np.vstack([3.0e5 + 100.0 * theta, 4.0e5 + 200.0 * theta]))
    pegged = peg_to_reference_pressure(trace, 1.0e5, reference_angle_deg=-170.0, window_deg=5.0)
    np.testing.assert_allclose(pegged.offsets_pa, [1.0e5 - 2.83e5, 1.0e5 - 3.66e5], rtol=1e-12)


@pytest.mark.unit
def test_woschni_uses_the_swept_volume_by_default() -> None:
    bore, stroke = 0.086, 0.09
    state = dict(pressure_pa=np.array([5.0e6]), temperature_k=np.array([1800.0]), wall_area_m2=np.array([0.015]),
                 bore_m=bore, stroke_m=stroke, rpm=2000.0, wall_temp_k=450.0, motored_pressure_pa=np.array([3.0e6]),
                 p_ref_pa=1.0e5, v_ref_m3=5.0e-4, t_ref_k=330.0)
    explicit = compute_woschni_heat_transfer(**state, displaced_volume_m3=math.pi * bore**2 * stroke / 4.0)
    np.testing.assert_allclose(compute_woschni_heat_transfer(**state).hc_w_m2k, explicit.hc_w_m2k, rtol=1e-12)


@pytest.mark.unit
@pytest.mark.parametrize("simulated", [10.5, 14.0])
def test_validation_summary_states_the_expanded_uncertainty(simulated: float) -> None:
    """u_val = sqrt(0.3^2 + 0.4^2) = 0.5; with k = 2 the band is 1.0."""
    text = validate(simulated, 10.0, u_num=0.3, u_d=0.4, coverage_factor=2.0).summary()
    assert 1.0 in [float(x) for x in re.findall(r"\d+(?:\.\d+)?(?:e[+-]?\d+)?", text)], text


@pytest.mark.unit
def test_speed_of_sound_of_the_standard_atmosphere() -> None:
    """ISO 2533: 340.294 m/s at sea level and 295.069 m/s at 11 km."""
    isa = compute_isa_conditions(np.array([0.0, 11_000.0]))
    np.testing.assert_allclose(isa.speed_of_sound_m_s, [340.294, 295.069], rtol=2e-5)


@pytest.mark.unit
def test_entropy_constants_of_the_species() -> None:
    """Standard entropies at 298.15 K [J/(mol K)], NIST-JANAF, and continuity at 1000 K."""
    reference = {"N2": 191.609, "O2": 205.147, "AR": 154.845, "CO2": 213.795, "H2O": 188.834, "H2": 130.680, "CH4": 186.251}

    def entropy(c: tuple[float, ...], t: float) -> float:
        return 8.314462618 * (c[0] * math.log(t) + c[1] * t + c[2] * t**2 / 2 + c[3] * t**3 / 3 + c[4] * t**4 / 4 + c[6])

    # NIST-JANAF has no methanol; its heat capacity and enthalpy are checked in test_58.
    assert set(SPECIES_DB) - set(reference) == {"CH3OH"}
    for name, gas in SPECIES_DB.items():
        if name in reference:
            assert entropy(gas.low_coeffs, 298.15) == pytest.approx(reference[name], rel=1e-3), name
        assert entropy(gas.low_coeffs, 1000.0) == pytest.approx(entropy(gas.high_coeffs, 1000.0), rel=2e-4), name
