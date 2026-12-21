"""Least-squares numerical uncertainty from four or more grids (Eça & Hoekstra, 2014).

Checks:

- the fits of Appendix B against independent least-squares solutions (numpy.polyfit)
  and the standard deviations against their definitions;
- exact power laws recover phi_0, alpha, and p, in any unit of the cell size;
- the estimator selection of Appendix A for observed orders in range, above 2, below
  0.5, and for anomalous (divergent) data;
- for monotonic data without scatter the procedure reduces to the GCI with Fs = 1.25
  (Section 3), checked against compute_gci;
- Eqs. 20 and 21 for both branches of sigma against Delta_phi;
- manufactured second-order series with added scatter: the interval phi_1 +/- U covers
  the exact solution in at least 95 % of the samples, the coverage the procedure aims at.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from combusta import PhysicalBoundsError, compute_gci, least_squares_uncertainty
from combusta.vv import grid_weights, numerical_uncertainty_from_least_squares
from combusta.vv.least_squares import _fit_fixed, _fit_observed

H = np.array([1.0, 1.15, 1.3, 1.5, 1.75, 2.0]) * 0.01


def _weightings(h: np.ndarray):
    n = h.size
    return ((False, np.ones(n), np.ones(n)), (True, grid_weights(h), n * grid_weights(h)))


@pytest.mark.unit
class TestFits:
    def test_weights(self) -> None:
        w = grid_weights(H)
        assert w.sum() == pytest.approx(1.0)
        np.testing.assert_allclose(w * H, w[0] * H[0])

    @pytest.mark.parametrize("weighted", [False, True])
    def test_fixed_order_fits_against_polyfit(self, weighted: bool) -> None:
        rng = np.random.default_rng(4)
        phi = 2.0 + 30.0 * H**2 + 1.0e-3 * rng.standard_normal(H.size)
        _, w, nw = _weightings(H)[int(weighted)]
        x = H / H[0]
        for estimator, deg, columns in (("second", 1, H**2), ("first", 1, H), ("first_second", 2, H)):
            fit = _fit_fixed(estimator, x, H[0], phi, w, nw, weighted)
            ref = np.polyfit(columns, phi, deg, w=np.sqrt(w))
            fitted = np.polyval(ref, columns)
            assert fit.phi0 == pytest.approx(ref[-1], rel=1e-10)
            np.testing.assert_allclose(fit.value(H), fitted, rtol=1e-10)
            n_params = deg + 1
            sigma = math.sqrt(float(np.sum(nw * (phi - fitted) ** 2)) / (H.size - n_params))
            assert fit.sigma == pytest.approx(sigma, rel=1e-8)

    @pytest.mark.parametrize("p", [0.8, 1.5, 1.9, 2.6])
    @pytest.mark.parametrize("scale", [1.0, 1.0e-3])
    def test_observed_order_recovers_exact_power_law(self, p: float, scale: float) -> None:
        h = H * scale
        alpha = 0.7 / scale**p
        phi = 3.0 + alpha * h**p
        for weighted, w, nw in _weightings(h):
            fit = _fit_observed(h / h[0], h[0], phi, w, nw, weighted)
            assert fit.order == pytest.approx(p, abs=1e-5)
            assert fit.phi0 == pytest.approx(3.0, abs=1e-6)
            assert fit.coefficients[0] == pytest.approx(alpha, rel=1e-4)
            assert fit.sigma < 1e-7

    def test_observed_fit_is_a_minimum(self) -> None:
        rng = np.random.default_rng(5)
        phi = 1.0 + 20.0 * H**1.3 + 2.0e-3 * rng.standard_normal(H.size)
        for weighted, w, nw in _weightings(H):
            fit = _fit_observed(H / H[0], H[0], phi, w, nw, weighted)

            def s(p: float) -> float:
                cols = np.column_stack([np.ones_like(H), H**p])
                coef = np.linalg.lstsq(cols * np.sqrt(w)[:, None], phi * np.sqrt(w), rcond=None)[0]
                return float(np.sum(w * (phi - cols @ coef) ** 2))

            assert s(fit.order) <= min(s(fit.order - 1e-3), s(fit.order + 1e-3))


@pytest.mark.unit
class TestProcedure:
    def test_reduces_to_gci_without_scatter(self) -> None:
        phi = 1.0 + 50.0 * H**1.5
        res = least_squares_uncertainty(phi, H)
        assert res.selected.estimator == "observed" and res.safety_factor == 1.25 and res.reliable
        gci = compute_gci(phi[0], phi[1], phi[2], h1=H[0], h2=H[1], h3=H[2], warn_below_threshold=False)
        assert res.uncertainty_fine == pytest.approx(gci.gci_fine_21 * abs(phi[0]), rel=1e-6)
        assert res.uncertainty_fine == pytest.approx(1.25 * (phi[0] - 1.0), rel=1e-6)

    def test_order_above_two_uses_fixed_orders(self) -> None:
        res = least_squares_uncertainty(1.0 + 50.0 * H**3, H)
        assert res.observed_order == pytest.approx(3.0, abs=1e-5)
        assert {(f.estimator, f.weighted) for f in res.candidate_fits} == {
            ("first", False), ("first", True), ("second", False), ("second", True)}
        assert res.selected.estimator == "second" and res.safety_factor == 3.0

    def test_order_below_half_uses_six_fits(self) -> None:
        res = least_squares_uncertainty(1.0 + 5.0 * H**0.3, H)
        assert res.observed_order == pytest.approx(0.3, abs=1e-5)
        assert len(res.candidate_fits) == 6 and res.safety_factor == 3.0
        assert res.phi_fine - res.uncertainty_fine <= 1.0

    def test_divergent_data_are_anomalous(self) -> None:
        res = least_squares_uncertainty(1.0 + 1.0e-3 / H, H)
        assert res.behaviour == "anomalous" and math.isnan(res.observed_order)
        assert all(f.order < 0.0 for f in res.observed_fits)
        assert len(res.candidate_fits) == 6 and res.safety_factor == 3.0

    @pytest.mark.parametrize("noise", [1.0e-4, 5.0e-2])
    def test_uncertainty_equations(self, noise: float) -> None:
        rng = np.random.default_rng(11)
        phi = 1.0 + 30.0 * H**2 + noise * rng.standard_normal(H.size)
        res = least_squares_uncertainty(phi, H)
        sigma, delta = res.selected.sigma, res.data_range
        assert delta == pytest.approx((phi.max() - phi.min()) / (H.size - 1))
        dev = np.abs(res.phi - res.selected.value(res.h))
        if sigma < delta:
            expected = res.safety_factor * res.error_estimate + sigma + dev
        else:
            expected = 3.0 * sigma / delta * (res.error_estimate + sigma + dev)
        np.testing.assert_allclose(res.uncertainty, expected, rtol=1e-12)
        assert (sigma < delta) == (noise < 1.0e-3)

    def test_input_order_does_not_matter(self) -> None:
        rng = np.random.default_rng(2)
        phi = 1.0 + 30.0 * H**2 + 1.0e-3 * rng.standard_normal(H.size)
        perm = rng.permutation(H.size)
        a, b = least_squares_uncertainty(phi, H), least_squares_uncertainty(phi[perm], H[perm])
        np.testing.assert_allclose(a.uncertainty, b.uncertainty, rtol=1e-12)

    @pytest.mark.parametrize("noise", [0.003, 0.01, 0.03])
    def test_coverage_with_scatter(self, noise: float) -> None:
        rng = np.random.default_rng(7)
        h = np.array([1.0, 1.15, 1.3, 1.5, 1.75, 2.0])
        covered = 0
        n = 300
        for _ in range(n):
            phi = 1.0 + 0.1 * h**2 + noise * rng.standard_normal(h.size)
            res = least_squares_uncertainty(phi, h)
            covered += abs(res.phi_fine - 1.0) <= res.uncertainty_fine
        assert covered / n >= 0.95

    def test_validation(self) -> None:
        with pytest.raises(PhysicalBoundsError, match="at least 4"):
            least_squares_uncertainty([1.0, 1.1, 1.2], [1.0, 2.0, 3.0])
        with pytest.raises(PhysicalBoundsError, match="distinct"):
            least_squares_uncertainty([1.0, 1.1, 1.2, 1.3], [1.0, 2.0, 2.0, 3.0])
        with pytest.raises(PhysicalBoundsError, match="identical"):
            least_squares_uncertainty([1.0] * 4, [1.0, 2.0, 3.0, 4.0])
        with pytest.raises(PhysicalBoundsError):
            least_squares_uncertainty([1.0, 1.1, 1.2, 1.3], [0.0, 2.0, 3.0, 4.0])

    def test_standard_uncertainty_for_validation(self) -> None:
        res = least_squares_uncertainty(1.0 + 50.0 * H**1.5, H)
        assert numerical_uncertainty_from_least_squares(res, coverage_factor=2.0) == pytest.approx(
            res.uncertainty_fine / 2.0)
        with pytest.raises(PhysicalBoundsError):
            numerical_uncertainty_from_least_squares(res, coverage_factor=0.0)


@pytest.mark.strict_audit
def test_reported_standard_deviations_follow_appendix_b() -> None:
    """sigma^2 = sum(n w_i (phi_i - fit_i)^2) / (n - parameters), with w_i = 1/n or h_i^-1 / sum(h_j^-1)."""
    h = np.array([1.0, 1.3, 1.7, 2.1, 2.8, 3.5])
    phi = 5.0 + 0.2 * h**1.5 + 0.02 * np.array([1.0, -1.0, 0.5, 1.0, -0.7, 0.4])
    result = least_squares_uncertainty(phi, h)
    assert {f.weighted for f in result.observed_fits} == {True, False}
    for fit in result.observed_fits:
        w = (1.0 / h) / float(np.sum(1.0 / h)) if fit.weighted else np.full(h.size, 1.0 / h.size)
        variance = float(np.sum(h.size * w * (phi - fit.value(h)) ** 2)) / (h.size - 3)
        assert fit.sigma == pytest.approx(math.sqrt(variance), rel=1e-9)
