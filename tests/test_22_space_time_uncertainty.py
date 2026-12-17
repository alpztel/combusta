"""Spatial and temporal discretization uncertainty (Oberkampf & Roy, 2010; Roy, 2005).

A manufactured solution f(h, dt) = f_exact + g_x h^2 + g_t dt (second order in space,
first order in time) checks:

- a grid study at a fixed time step recovers p = 2 and extrapolates to
  f_exact + g_t dt, because the constant temporal term cancels (Oberkampf & Roy,
  Eqs. 5.33 and 8.88); a time-step study on a fixed grid recovers q = 1 and extrapolates
  to f_exact + g_x h^2 (Celik et al., 2006: dt treated as another mesh parameter);
- three solutions give both error terms and f_exact exactly (Eqs. 8.87-8.92);
- r_t = r_x^(p/q) reproduces Table 5.3 of Oberkampf & Roy and reduces both terms by the
  same factor;
- the linear sum (Eq. 13.24; NIST IR 8298, Eq. 14) is never smaller than the
  root-sum-square (Eq. 13.25) and equals it when only one contribution is non-zero.
"""

from __future__ import annotations

import math

import pytest

from combusta import (
    PhysicalBoundsError,
    combine_numerical_uncertainties,
    compute_gci,
    least_squares_uncertainty,
    matched_time_refinement_ratio,
    space_time_error_terms,
)

F_EXACT, GX, GT = 10.0, 3.0e3, 2.0e2


def f(h: float, dt: float) -> float:
    return F_EXACT + GX * h**2 + GT * dt


H = (0.01, 0.015, 0.0225, 0.03375)
DT = (1.0e-4, 2.0e-4, 4.0e-4, 8.0e-4)


@pytest.mark.unit
class TestSeparateStudies:
    def test_grid_study_at_fixed_time_step(self) -> None:
        dt = DT[1]
        g = compute_gci(f(H[0], dt), f(H[1], dt), f(H[2], dt), h1=H[0], h2=H[1], h3=H[2])
        assert g.apparent_order_p == pytest.approx(2.0, abs=1e-8)
        assert g.phi_ext_21 == pytest.approx(F_EXACT + GT * dt, rel=1e-10)

    def test_time_step_study_on_fixed_grid(self) -> None:
        h = H[1]
        g = compute_gci(f(h, DT[0]), f(h, DT[1]), f(h, DT[2]), h1=DT[0], h2=DT[1], h3=DT[2])
        assert g.apparent_order_p == pytest.approx(1.0, abs=1e-8)
        assert g.phi_ext_21 == pytest.approx(F_EXACT + GX * h**2, rel=1e-10)
        res = least_squares_uncertainty([f(h, dt) for dt in DT], DT)
        assert res.observed_order == pytest.approx(1.0, abs=1e-5)
        assert res.selected.phi0 == pytest.approx(F_EXACT + GX * h**2, rel=1e-8)

    def test_separate_uncertainties_bound_the_combined_error(self) -> None:
        h, dt = H[0], DT[0]
        u_s = compute_gci(f(h, dt), f(H[1], dt), f(H[2], dt), h1=H[0], h2=H[1], h3=H[2]).gci_fine_21 * f(h, dt)
        u_t = compute_gci(f(h, dt), f(h, DT[1]), f(h, DT[2]), h1=DT[0], h2=DT[1], h3=DT[2]).gci_fine_21 * f(h, dt)
        total = combine_numerical_uncertainties(spatial=u_s, temporal=u_t).total
        assert abs(f(h, dt) - F_EXACT) <= total
        assert total == pytest.approx(1.25 * (GX * h**2 + GT * dt), rel=1e-8)


@pytest.mark.unit
class TestErrorTerms:
    def test_three_solutions_give_both_terms(self) -> None:
        h, dt, rx, rt = 0.01, 1.0e-4, 1.5, 2.0
        res = space_time_error_terms(f(h, dt), f(rx * h, dt), f(h, rt * dt), space_ratio=rx, time_ratio=rt,
                                     spatial_order=2.0, temporal_order=1.0)
        assert res.spatial_error == pytest.approx(GX * h**2, rel=1e-10)
        assert res.temporal_error == pytest.approx(GT * dt, rel=1e-10)
        assert res.phi_estimate == pytest.approx(F_EXACT, rel=1e-12)
        assert res.dominant == "spatial"

    def test_validation(self) -> None:
        with pytest.raises(PhysicalBoundsError):
            space_time_error_terms(1.0, 1.1, 1.2, space_ratio=1.0, time_ratio=2.0, spatial_order=2.0, temporal_order=1.0)
        with pytest.raises(PhysicalBoundsError):
            space_time_error_terms(1.0, 1.1, 1.2, space_ratio=2.0, time_ratio=2.0, spatial_order=0.0, temporal_order=1.0)


@pytest.mark.unit
class TestMatchedRefinement:
    @pytest.mark.parametrize(("p", "q", "rt"), [
        (1, 1, 2.0), (1, 2, math.sqrt(2.0)), (2, 1, 4.0), (2, 2, 2.0), (3, 1, 8.0), (3, 2, math.sqrt(8.0)),
    ])
    def test_table_5_3(self, p: int, q: int, rt: float) -> None:
        assert matched_time_refinement_ratio(2.0, p, q) == pytest.approx(rt, rel=1e-12)

    def test_both_terms_fall_by_the_same_factor(self) -> None:
        rx = 1.5
        rt = matched_time_refinement_ratio(rx, 2.0, 1.0)
        h, dt = 0.02, 3.0e-4
        ratio = (f(rx * h, rt * dt) - F_EXACT) / (f(h, dt) - F_EXACT)
        assert ratio == pytest.approx(rx**2, rel=1e-12)


@pytest.mark.unit
class TestCombination:
    def test_sum_and_rss(self) -> None:
        s = combine_numerical_uncertainties(spatial=3.0, temporal=-4.0, iterative=0.5)
        r = combine_numerical_uncertainties(spatial=3.0, temporal=-4.0, iterative=0.5, method="rss")
        assert s.total == pytest.approx(7.5) and s.method == "sum" and s.dominant == "temporal"
        assert r.total == pytest.approx(math.sqrt(9.0 + 16.0 + 0.25))
        assert r.total <= s.total

    def test_single_contribution(self) -> None:
        for method in ("sum", "rss"):
            assert combine_numerical_uncertainties(spatial=2.0, method=method).total == pytest.approx(2.0)

    def test_validation(self) -> None:
        with pytest.raises(PhysicalBoundsError):
            combine_numerical_uncertainties(spatial=math.nan)
        with pytest.raises(ValueError, match="method"):
            combine_numerical_uncertainties(spatial=1.0, method="max")  # type: ignore[arg-type]
