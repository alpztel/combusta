"""Numerical errors of transient computations (Eça et al., 2019; Roache, 2009).

Checks with manufactured data:

- the fit of Eq. 4 recovers phi_0, both error constants, and both orders (also orders
  that are not on the scan grid) from runs on arbitrary grids and time steps; with fixed
  orders three runs suffice; runs that do not separate space and time are rejected;
- the independent-refinement errors of a shared run add up to its discretization
  error (Eq. 10), and the fit reproduces them;
- the iterative error of Eq. 3 is recovered for both forms of H, and the selection
  picks the generating form;
- two-solution error terms carry the factor of safety 3 (Roache, 2009, Sec. 5.9).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from combusta import (
    TWO_GRID_SAFETY_FACTOR,
    PhysicalBoundsError,
    iterative_error_estimate,
    space_time_error_terms,
    space_time_least_squares,
)

PHI0, AX, AT = 5.0, 0.4, 0.07
H1, DT1 = 0.01, 1.0e-4


def f(h, dt, px: float = 2.0, pt: float = 1.0):
    return PHI0 + AX * (np.asarray(h) / H1) ** px + AT * (np.asarray(dt) / DT1) ** pt


RUNS = np.array([(1.0, 1.0), (1.5, 1.0), (2.25, 1.0), (1.0, 2.0), (1.0, 4.0), (1.5, 2.0), (2.25, 4.0)])
H = H1 * RUNS[:, 0]
DT = DT1 * RUNS[:, 1]


@pytest.mark.unit
class TestSpaceTimeFit:
    @pytest.mark.parametrize(("px", "pt"), [(2.0, 1.0), (1.73, 1.21), (1.0, 2.0)])
    def test_recovers_orders_and_constants(self, px: float, pt: float) -> None:
        fit = space_time_least_squares(f(H, DT, px, pt), H, DT)
        assert fit.spatial_order == pytest.approx(px, abs=1e-5)
        assert fit.temporal_order == pytest.approx(pt, abs=1e-5)
        assert fit.phi0 == pytest.approx(PHI0, abs=1e-8)
        assert fit.alpha_x == pytest.approx(AX, rel=1e-5) and fit.alpha_t == pytest.approx(AT, rel=1e-5)
        assert fit.fitted_orders == (True, True) and not fit.order_at_bound

    def test_five_runs_exactly_determined(self) -> None:
        fit = space_time_least_squares(f(H[:5], DT[:5]), H[:5], DT[:5])
        assert math.isnan(fit.sigma)
        assert fit.phi0 == pytest.approx(PHI0, abs=1e-8)

    def test_fixed_orders_with_three_runs(self) -> None:
        idx = [0, 1, 3]
        fit = space_time_least_squares(f(H[idx], DT[idx]), H[idx], DT[idx], spatial_order=2.0, temporal_order=1.0)
        assert (fit.phi0, fit.alpha_x, fit.alpha_t) == pytest.approx((PHI0, AX, AT), rel=1e-12)
        np.testing.assert_allclose(fit.value(H, DT), f(H, DT), rtol=1e-12)

    def test_independent_refinement_errors_add(self) -> None:
        # Eq. 10: grid study at tau_1 and time study at h_1 share the run (h_1, tau_1).
        e = space_time_error_terms(float(f(H1, DT1)), float(f(1.5 * H1, DT1)), float(f(H1, 2.0 * DT1)),
                                   space_ratio=1.5, time_ratio=2.0,
                                   spatial_order=2.0, temporal_order=1.0)
        assert e.spatial_error + e.temporal_error == pytest.approx(float(f(H1, DT1)) - PHI0, rel=1e-12)
        fit = space_time_least_squares(f(H, DT), H, DT)
        assert float(fit.spatial_error(H1)[()]) == pytest.approx(e.spatial_error, rel=1e-5)
        assert float(fit.temporal_error(DT1)[()]) == pytest.approx(e.temporal_error, rel=1e-5)

    def test_requires_two_grids_and_two_time_steps(self) -> None:
        with pytest.raises(PhysicalBoundsError, match="two cell sizes"):
            space_time_least_squares([1.0, 1.1, 1.2, 1.3, 1.4], [1, 2, 3, 4, 5], [1.0] * 5)
        with pytest.raises(PhysicalBoundsError, match="5 runs"):
            space_time_least_squares(f(H[:4], DT[:4]), H[:4], DT[:4])
        with pytest.raises(PhysicalBoundsError, match="rank"):
            # Space and time refined together at a fixed ratio cannot be separated.
            space_time_least_squares([1.0, 1.2, 1.5], [1.0, 2.0, 4.0], [1.0, 2.0, 4.0],
                                     spatial_order=1.0, temporal_order=1.0)


@pytest.mark.unit
class TestTwoGridSafetyFactor:
    def test_uncertainties(self) -> None:
        e = space_time_error_terms(1.0, 1.1, 1.05, space_ratio=2.0, time_ratio=2.0, spatial_order=2.0,
                                   temporal_order=1.0)
        assert TWO_GRID_SAFETY_FACTOR == 3.0 and e.safety_factor == 3.0
        assert e.spatial_uncertainty == pytest.approx(3.0 * 0.1 / 3.0)
        assert e.temporal_uncertainty == pytest.approx(3.0 * 0.05)


@pytest.mark.unit
class TestIterativeError:
    EPS = np.array([1e-10, 1e-9, 1e-8, 1e-7, 1e-6])

    def test_power_form(self) -> None:
        fit = iterative_error_estimate(2.0 + 0.3 * self.EPS**0.8, self.EPS)
        assert fit.model == "power"
        assert (fit.phi0, fit.alpha, fit.beta) == pytest.approx((2.0, 0.3, 0.8), rel=1e-6)
        # The error estimate at the data and at a criterion between two of them.
        np.testing.assert_allclose(fit.errors, 0.3 * self.EPS**0.8, rtol=1e-4)
        assert fit.error(3e-8) == pytest.approx(0.3 * 3e-8**0.8, rel=1e-4)

    def test_exponential_form(self) -> None:
        phi = 2.0 + 0.5 * np.exp(-0.05 / self.EPS**0.2)
        fit = iterative_error_estimate(phi, self.EPS)
        assert fit.model == "exponential" and fit.p_it == pytest.approx(0.2)
        assert (fit.phi0, fit.alpha, fit.beta) == pytest.approx((2.0, 0.5, 0.05), rel=1e-6)
        np.testing.assert_allclose(fit.errors, phi - 2.0, atol=1e-9)

    def test_order_and_validation(self) -> None:
        perm = [3, 0, 4, 1, 2]
        a = iterative_error_estimate(2.0 + 0.3 * self.EPS**0.8, self.EPS)
        b = iterative_error_estimate((2.0 + 0.3 * self.EPS**0.8)[perm], self.EPS[perm])
        assert a.phi0 == pytest.approx(b.phi0, rel=1e-12)
        with pytest.raises(PhysicalBoundsError, match="At least 4"):
            iterative_error_estimate([1.0, 1.1, 1.2], [1e-8, 1e-7, 1e-6])
        with pytest.raises(PhysicalBoundsError, match="does not change"):
            iterative_error_estimate([1.0] * 4, [1e-9, 1e-8, 1e-7, 1e-6])
