"""Variable-profile steady fuel jet (Pickett et al., 2011, SAE 2011-01-0686).

Checks are independent of the closed forms where possible: profile averages by
numerical quadrature, the penetration by quadrature of the penetration-rate equation
(Appendix B, Eq. B2), and the uniform-profile limit against Naber and Siebers (1996).
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.integrate import quad, trapezoid

from combusta.spray import (
    naber_siebers_penetration,
    profile_momentum_factor,
    steady_jet_mixing,
    variable_profile_penetration,
    variable_profile_time,
)
from combusta.exceptions import PhysicalBoundsError

# Spray-A-like conditions (illustrative inputs, not a validation data set).
JET = dict(nozzle_diameter_m=0.090e-3, rho_fuel_kg_m3=699.0, rho_ambient_kg_m3=22.8,
           spreading_angle_deg=21.5, ca=0.98)


def _profile_averages(alpha: float) -> tuple[float, float]:
    f = lambda xi: (1.0 - xi**alpha) ** 2  # noqa: E731
    mean_f = quad(lambda xi: 2.0 * f(xi) * xi, 0.0, 1.0, epsabs=1e-14)[0]
    mean_f2 = quad(lambda xi: 2.0 * f(xi) ** 2 * xi, 0.0, 1.0, epsabs=1e-14)[0]
    return mean_f, mean_f2


class TestProfileFactor:
    @pytest.mark.parametrize("alpha", [0.7, 1.0, 1.5, 3.0, 20.0])
    def test_beta_is_momentum_shape_factor_of_the_profile(self, alpha: float) -> None:
        mean_f, mean_f2 = _profile_averages(alpha)
        assert profile_momentum_factor(alpha) == pytest.approx(mean_f2 / mean_f**2, rel=1e-9)

    def test_fully_developed_and_uniform_limits(self) -> None:
        assert profile_momentum_factor(1.5) == pytest.approx(105.0 / 52.0, rel=1e-15)
        assert profile_momentum_factor(1.0e6) == pytest.approx(1.0, abs=1e-5)

    @pytest.mark.parametrize("alpha", [0.0, -1.0, math.inf])
    def test_rejects_invalid_alpha(self, alpha: float) -> None:
        with pytest.raises(PhysicalBoundsError):
            profile_momentum_factor(alpha)


class TestSteadyJetMixing:
    def test_cross_section_average_of_local_profile_equals_mean(self) -> None:
        """Eq. A8 is the area average of Eq. 1: integrate the local field numerically."""
        x = 0.03
        mix0 = steady_jet_mixing(x, **JET)
        radius = float(mix0.jet_radius_m)
        r = np.linspace(0.0, radius, 20001)
        local = steady_jet_mixing(np.full_like(r, x), r, **JET).volume_fraction
        mean = trapezoid(2.0 * local * r, r) / radius**2
        assert mean == pytest.approx(float(mix0.mean_volume_fraction), rel=1e-6)

    def test_matches_dimensionless_form_a7(self) -> None:
        """Eq. A6 equals Eq. A7, chi = 2 / ((rho~ - 1)(sqrt(1 + 16 beta x~^2) - 1)), x~ = x'/x+ (a = m = 1)."""
        x = np.linspace(0.0, 0.08, 9)
        mix = steady_jet_mixing(x, **JET)
        rho_t = JET["rho_fuel_kg_m3"] / JET["rho_ambient_kg_m3"]
        tan_half = math.tan(math.radians(JET["spreading_angle_deg"] / 2.0))
        x_plus = math.sqrt(rho_t) * (rho_t - 1.0) / rho_t * math.sqrt(JET["ca"]) * JET["nozzle_diameter_m"] / tan_half
        x_t = (x + mix.virtual_origin_m) / x_plus
        a7 = 2.0 / ((rho_t - 1.0) * (np.sqrt(1.0 + 16.0 * mix.beta * x_t**2) - 1.0))
        np.testing.assert_allclose(mix.mean_volume_fraction, a7, rtol=1e-12)

    def test_uniform_profile_is_pure_fuel_at_the_nozzle(self) -> None:
        mix = steady_jet_mixing(0.0, **{**JET, "spreading_angle_deg": 15.0}, alpha=1.0e8)
        assert float(mix.mean_volume_fraction) == pytest.approx(1.0, rel=1e-6)

    def test_far_field_decays_as_one_over_distance(self) -> None:
        x = np.array([1.0, 2.0, 4.0])
        mix = steady_jet_mixing(x, **JET)
        product = mix.mean_volume_fraction * (x + mix.virtual_origin_m)
        density_ratio = JET["rho_ambient_kg_m3"] / JET["rho_fuel_kg_m3"]
        tan_half = math.tan(math.radians(JET["spreading_angle_deg"] / 2.0))
        limit = 2.0 * density_ratio / (4.0 * math.sqrt(mix.beta * density_ratio) * tan_half
                                       / (math.sqrt(JET["ca"]) * JET["nozzle_diameter_m"]))
        deviation = product / limit - 1.0
        assert np.all(np.abs(deviation) < 1e-3)
        np.testing.assert_allclose(deviation[1:] / deviation[:-1], 0.5, rtol=0.01)  # O(1/x') approach

    def test_mixture_fraction_consistency_and_edges(self) -> None:
        r = np.array([0.0, 1.0e-3, 1.0e-2])
        mix = steady_jet_mixing(0.04, r, **JET)
        fa = mix.fuel_ambient_ratio
        np.testing.assert_allclose(mix.mixture_fraction, fa / (fa + 1.0), rtol=1e-12)
        assert mix.mixture_fraction[0] > mix.mixture_fraction[1] > 0.0
        assert mix.mixture_fraction[2] == 0.0  # outside the jet edge
        np.testing.assert_allclose(mix.equivalence_ratio(0.0667), fa / 0.0667)

    def test_centerline_mixture_fraction_decreases_downstream(self) -> None:
        z = steady_jet_mixing(np.linspace(0.02, 0.06, 5), **JET).mixture_fraction
        assert np.all(np.diff(z) < 0.0)

    @pytest.mark.parametrize(
        "change",
        [{"nozzle_diameter_m": 0.0}, {"ca": 1.5}, {"spreading_angle_deg": 180.0},
         {"rho_ambient_kg_m3": 800.0}],
    )
    def test_rejects_invalid_inputs(self, change: dict[str, float]) -> None:
        with pytest.raises(PhysicalBoundsError):
            steady_jet_mixing(0.01, **{**JET, **change})
        with pytest.raises(PhysicalBoundsError):
            steady_jet_mixing(-0.01, **JET)


class TestVariableProfilePenetration:
    def test_inverts_eq_12(self) -> None:
        pen = variable_profile_penetration(np.linspace(0.0, 3.0e-3, 31), delta_p_pa=150.0e6, cv=0.9, **JET)
        np.testing.assert_allclose(variable_profile_time(pen.s_tilde, pen.beta), pen.t_tilde, rtol=1e-12, atol=1e-15)
        assert pen.penetration_m[0] == 0.0
        assert np.all(np.diff(pen.penetration_m) > 0.0)

    def test_matches_quadrature_of_penetration_rate_b2(self) -> None:
        """t(x') = int_0^x' (C1 + sqrt(C1^2 + C2 x^2)) / (2 beta u0) dx, constant beta."""
        dp, cv = 150.0e6, 0.9
        t_eval = np.array([0.2e-3, 1.0e-3, 2.5e-3])
        pen = variable_profile_penetration(t_eval, delta_p_pa=dp, cv=cv, **JET)
        rho_f, rho_a = JET["rho_fuel_kg_m3"], JET["rho_ambient_kg_m3"]
        tan_half = math.tan(math.radians(JET["spreading_angle_deg"] / 2.0))
        x0 = math.sqrt(JET["ca"]) * JET["nozzle_diameter_m"] / (2.0 * tan_half)
        c1 = 1.0 - rho_a / rho_f
        c2 = 4.0 * pen.beta * rho_a / (x0**2 * rho_f)
        u0 = cv * math.sqrt(2.0 * dp / rho_f)
        for s, t in zip(pen.penetration_m, t_eval):
            t_quad = quad(lambda x: (c1 + math.sqrt(c1**2 + c2 * x**2)) / (2.0 * pen.beta * u0), 0.0, s,
                          epsabs=1e-16, epsrel=1e-12)[0]
            assert t_quad == pytest.approx(t, rel=1e-9)

    def test_uniform_profile_reduces_to_naber_siebers(self) -> None:
        """beta = 1 gives Naber and Siebers (1996) Eq. 8 in dimensionless form."""
        ns = naber_siebers_penetration(np.linspace(0.0, 3.0e-3, 13), delta_p_pa=150.0e6,
                                       rho_liquid_kg_m3=699.0, rho_gas_kg_m3=22.8,
                                       nozzle_diameter_m=0.09e-3, spray_angle_deg=21.5)
        np.testing.assert_allclose(variable_profile_time(ns.s_tilde, 1.0), ns.t_tilde, rtol=1e-10, atol=1e-15)

    def test_wider_angle_penetrates_slower(self) -> None:
        t = np.array([2.0e-3])
        narrow = variable_profile_penetration(t, delta_p_pa=150.0e6, **{**JET, "spreading_angle_deg": 18.7})
        wide = variable_profile_penetration(t, delta_p_pa=150.0e6, **JET)
        assert narrow.penetration_m[0] > wide.penetration_m[0]

    def test_rejects_invalid_inputs(self) -> None:
        with pytest.raises(PhysicalBoundsError):
            variable_profile_penetration([1e-3], delta_p_pa=0.0, **JET)
        with pytest.raises(PhysicalBoundsError):
            variable_profile_penetration([-1e-3], delta_p_pa=1e8, **JET)
