"""Multi-cycle analysis (issue #12): pegging, cycle statistics, and misfire classification.

Pegging follows Randolph (1990), da Silva et al. (2019), and Zhang & Shen (2017); see
:mod:`combusta.multicycle`.

Verification with synthetic cycle sets of known variance: manufactured cycles whose
start of combustion is drawn from a normal distribution, so that the CA50 of every
cycle is known in closed form (Wiebe function); known pegging offsets; exactly
polytropic compressions; and AR(1) sequences of known lag-1 autocorrelation.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from combusta import (
    HYDROGEN,
    MultiCycleTrace,
    SliderCrankGeometry,
    analyze_cycles,
    cov_convergence,
    cycle_statistics,
    manufactured_cycle,
    peg_polytropic,
    peg_to_mean_pressure,
    peg_to_reference_pressure,
)
from combusta.synthetic import WIEBE_EFFICIENCY_A

GEOM = SliderCrankGeometry(bore_m=0.086, stroke_m=0.086, conrod_m=0.145, compression_ratio=12.0)
N_BURNING = 20
START_MEAN_DEG, START_STD_DEG, DURATION_DEG, FORM_FACTOR = -12.0, 2.0, 40.0, 2.0
P_IVC = 1.0e5


def wiebe_ca50(start_deg: float) -> float:
    """CA50 of the normalized Wiebe function used by manufactured_cycle."""
    a, m = WIEBE_EFFICIENCY_A, FORM_FACTOR
    u50 = (-math.log(1.0 - 0.5 * (1.0 - math.exp(-a))) / a) ** (1.0 / (m + 1.0))
    return start_deg + DURATION_DEG * u50


@pytest.fixture(scope="module")
def cycle_set():
    rng = np.random.default_rng(12)
    starts = START_MEAN_DEG + START_STD_DEG * rng.standard_normal(N_BURNING)
    cycles = [
        manufactured_cycle(f"c{i}", GEOM, HYDROGEN, lambda_air=2.0, rpm=2000.0, p_ivc_pa=P_IVC,
                           combustion_start_deg=float(s), combustion_duration_deg=DURATION_DEG,
                           wiebe_form_factor=FORM_FACTOR)
        for i, s in enumerate(starts)
    ]
    # Two misfires (almost no heat release) and one partial burn, at known positions.
    special = {
        5: manufactured_cycle("misfire", GEOM, HYDROGEN, lambda_air=2.0, rpm=2000.0, p_ivc_pa=P_IVC,
                              combustion_efficiency=1e-3),
        11: manufactured_cycle("partial", GEOM, HYDROGEN, lambda_air=2.0, rpm=2000.0, p_ivc_pa=P_IVC,
                               combustion_start_deg=START_MEAN_DEG, combustion_duration_deg=DURATION_DEG,
                               combustion_efficiency=0.5),
        17: manufactured_cycle("misfire2", GEOM, HYDROGEN, lambda_air=2.0, rpm=2000.0, p_ivc_pa=P_IVC,
                               combustion_efficiency=1e-3),
    }
    for index in sorted(special):
        cycles.insert(index, special[index])
    theta = cycles[0].case.trace.crank_angle_deg
    pressure = np.vstack([c.case.trace.pressure_pa for c in cycles])
    return {"case": cycles[0].case, "trace": MultiCycleTrace(theta, pressure), "starts": starts,
            "special": special, "cycles": cycles}


@pytest.fixture(scope="module")
def burning_result(cycle_set):
    burning = [i for i in range(cycle_set["trace"].n_cycles) if i not in cycle_set["special"]]
    trace = MultiCycleTrace(cycle_set["trace"].crank_angle_deg, cycle_set["trace"].pressure_pa[burning])
    return analyze_cycles(cycle_set["case"], trace)


class TestTrace:
    def test_validation_and_mean(self) -> None:
        theta = np.linspace(-180.0, 180.0, 11)
        p = np.vstack([np.full(11, 1e5), np.full(11, 3e5)])
        trace = MultiCycleTrace(theta, p, cycle_numbers=(7, 8))
        assert trace.n_cycles == 2 and trace.cycle_numbers == (7, 8)
        np.testing.assert_allclose(trace.mean_pressure(), 2e5)
        with pytest.raises(ValueError, match="at least two cycles"):
            MultiCycleTrace(theta, p[:1])
        with pytest.raises(ValueError, match="shape"):
            MultiCycleTrace(theta, p[:, :5])
        with pytest.raises(ValueError, match="unique"):
            MultiCycleTrace(theta, p, cycle_numbers=(1, 1))


@pytest.mark.strict_audit
class TestPegging:
    def test_reference_pressure_recovers_known_offsets(self, cycle_set) -> None:
        trace = cycle_set["trace"]
        offsets = np.linspace(-0.4e5, 0.6e5, trace.n_cycles)
        shifted = trace.with_offsets(offsets)
        # The manufactured cycles start at p_ivc at -180 deg ATDC (inlet BDC of the grid).
        pegged = peg_to_reference_pressure(shifted, P_IVC, reference_angle_deg=-180.0)
        np.testing.assert_allclose(pegged.offsets_pa, -offsets, atol=1e-6)
        np.testing.assert_allclose(pegged.trace.pressure_pa, trace.pressure_pa, atol=1e-6)
        # A window average gives the same offsets for a noise-free trace up to the curvature
        # of p(theta) near bottom dead centre.
        windowed = peg_to_reference_pressure(shifted, P_IVC, reference_angle_deg=-178.0, window_deg=2.0)
        assert float(np.max(np.abs(windowed.offsets_pa + offsets))) < 5e-3 * P_IVC

    def test_polytropic_recovers_offsets_of_an_exact_polytrope(self) -> None:
        theta = np.arange(-180.0, -29.5, 0.5)
        volume = GEOM.evaluate(theta).volume_m3
        n_exp = 1.33
        clean = np.vstack([c * volume ** (-n_exp) for c in (1.0, 1.2, 0.9)]) * (P_IVC / volume[0] ** (-n_exp))
        offsets = np.array([3e4, -2e4, 5e3])
        trace = MultiCycleTrace(theta, clean + offsets[:, None])
        fit = peg_polytropic(trace, volume, polytropic_exponent=n_exp, window_deg=(-100.0, -40.0))
        np.testing.assert_allclose(fit.offsets_pa, -offsets, rtol=1e-9, atol=1e-6)
        # Two samples give the two-point relation.
        two = peg_polytropic(trace, volume, polytropic_exponent=n_exp, window_deg=(-100.0, -99.5))
        np.testing.assert_allclose(two.offsets_pa, -offsets, rtol=1e-9, atol=1e-6)

    def test_mean_pressure_window_recovers_known_offsets(self, cycle_set) -> None:
        trace = cycle_set["trace"]
        window = (-170.0, -120.0)
        mask = (trace.crank_angle_deg >= window[0]) & (trace.crank_angle_deg <= window[1])
        reference = trace.pressure_pa[:, mask].mean(axis=1)
        offsets = np.linspace(2e4, -3e4, trace.n_cycles)
        pegged = peg_to_mean_pressure(trace.with_offsets(offsets), reference, window_deg=window)
        np.testing.assert_allclose(pegged.offsets_pa, -offsets, atol=1e-6)

    def test_pressure_residuals_give_the_smaller_scatter_under_noise(self) -> None:
        # Additive pressure noise: least squares on pressure residuals (da Silva et al., 2019,
        # Eq. 5) is the best linear unbiased estimate; fitting p V^n against V^n weights the
        # noise by V^n and scatters more.
        rng = np.random.default_rng(7)
        theta = np.arange(-91.0, -48.9, 3.0)  # 15 samples, 91 to 49 deg BTDC
        volume = GEOM.evaluate(theta).volume_m3
        n_exp, true_offset, sigma = 1.32, 4.0e4, 2.0e3
        clean = P_IVC * (volume / volume[0]) ** (-n_exp) * 1.3
        noisy = clean - true_offset + sigma * rng.standard_normal((400, theta.size))
        trace = MultiCycleTrace(theta, noisy)
        new = peg_polytropic(trace, volume, polytropic_exponent=n_exp, window_deg=(-92.0, -48.0)).offsets_pa
        x = volume**n_exp
        xc = x - x.mean()
        y = noisy * x
        old = -((y - y.mean(axis=1, keepdims=True)) @ xc) / float(xc @ xc)
        assert abs(new.mean() - true_offset) < 4.0 * new.std(ddof=1) / math.sqrt(new.size)
        assert new.std(ddof=1) < old.std(ddof=1)

    def test_variable_exponent_is_recovered_and_more_sensitive_to_noise(self) -> None:
        theta = np.arange(-120.0, -39.5, 1.0)
        volume = GEOM.evaluate(theta).volume_m3
        offsets = np.array([3e4, -2e4, 1e4])
        exponents = np.array([1.30, 1.33, 1.36])
        clean = np.vstack([P_IVC * 1.2 * (volume / volume[0]) ** (-n) for n in exponents])
        trace = MultiCycleTrace(theta, clean + offsets[:, None])
        fit = peg_polytropic(trace, volume, polytropic_exponent=None, window_deg=(-120.0, -40.0))
        assert fit.polytropic_exponents is not None
        np.testing.assert_allclose(fit.polytropic_exponents, exponents, atol=1e-5)
        np.testing.assert_allclose(fit.offsets_pa, -offsets, atol=20.0)
        # With noise, estimating the exponent scatters the offset more than fixing it at the
        # true value (Randolph, 1990; da Silva et al., 2019).
        rng = np.random.default_rng(11)
        noisy = MultiCycleTrace(theta, clean[1] + offsets[1] + 1.5e3 * rng.standard_normal((60, theta.size)))
        free = peg_polytropic(noisy, volume, polytropic_exponent=None, window_deg=(-120.0, -40.0)).offsets_pa
        fixed = peg_polytropic(noisy, volume, polytropic_exponent=1.33, window_deg=(-120.0, -40.0)).offsets_pa
        assert free.std(ddof=1) > 3.0 * fixed.std(ddof=1)

    def test_polytropic_result_depends_on_the_exponent(self, cycle_set) -> None:
        trace = cycle_set["trace"]
        volume = GEOM.evaluate(trace.crank_angle_deg).volume_m3
        a = peg_polytropic(trace, volume, polytropic_exponent=1.33, window_deg=(-100.0, -40.0)).offsets_pa
        b = peg_polytropic(trace, volume, polytropic_exponent=1.36, window_deg=(-100.0, -40.0)).offsets_pa
        # The pegged level is not determined by the data alone: 1.33 instead of 1.36 shifts it
        # by about 7.5 kPa, 7.5 % of the intake pressure (docs/theory.md, Section 15).
        assert float(np.min(np.abs(a - b))) > 0.05 * P_IVC

    def test_argument_checks(self, cycle_set) -> None:
        trace = cycle_set["trace"]
        volume = GEOM.evaluate(trace.crank_angle_deg).volume_m3
        with pytest.raises(ValueError, match="outside the trace"):
            peg_to_reference_pressure(trace, P_IVC, reference_angle_deg=-400.0)
        with pytest.raises(Exception, match="polytropic_exponent"):
            peg_polytropic(trace, volume, polytropic_exponent=1.0, window_deg=(-100.0, -40.0))
        with pytest.raises(ValueError, match="fewer than 2 samples"):
            peg_polytropic(trace, volume, polytropic_exponent=1.3, window_deg=(-100.0, -100.1))
        with pytest.raises(ValueError, match="fewer than 3 samples"):
            peg_polytropic(trace, volume, polytropic_exponent=None, window_deg=(-100.0, -99.5))
        with pytest.raises(ValueError, match="exponent_bounds"):
            peg_polytropic(trace, volume, polytropic_exponent=None, window_deg=(-100.0, -40.0),
                           exponent_bounds=(1.4, 1.2))


@pytest.mark.unit
class TestCycleStatistics:
    def test_definitions(self) -> None:
        x = np.array([8.0e5, 8.4e5, 7.6e5, 8.2e5, 7.8e5])
        st = cycle_statistics("imep_gross", x)
        assert st.n == 5 and st.mean == pytest.approx(x.mean())
        assert st.std == pytest.approx(np.std(x, ddof=1))
        assert st.cov == pytest.approx(np.std(x, ddof=1) / x.mean())
        assert st.lnv == pytest.approx(7.6e5 / x.mean())
        assert st.percentiles[50.0] == pytest.approx(8.0e5)
        assert st.u_mean_type_a == pytest.approx(np.std(x, ddof=1) / math.sqrt(5))
        u_b = 0.03e5
        assert st.standard_uncertainty(u_b) == pytest.approx(math.hypot(st.u_mean_type_a, u_b))
        # COV and LNV are defined for IMEP only.
        other = cycle_statistics("ca50", x)
        assert math.isnan(other.cov) and math.isnan(other.lnv)

    def test_lag1_autocorrelation_of_ar1_sequences(self) -> None:
        rng = np.random.default_rng(3)
        n, rho = 20000, 0.6
        e = rng.standard_normal(n)
        x = np.empty(n)
        x[0] = e[0]
        for i in range(1, n):
            x[i] = rho * x[i - 1] + math.sqrt(1.0 - rho**2) * e[i]
        assert cycle_statistics("ca50", x).lag1_autocorrelation == pytest.approx(rho, abs=0.02)
        assert abs(cycle_statistics("ca50", e).lag1_autocorrelation) < 0.02

    def test_cov_convergence(self) -> None:
        rng = np.random.default_rng(5)
        x = 8.0e5 * (1.0 + 0.02 * rng.standard_normal(1000))
        conv = cov_convergence(x)
        assert conv.n_cycles[0] == 2 and conv.n_cycles[-1] == 1000
        assert conv.cov[-1] == pytest.approx(np.std(x, ddof=1) / x.mean(), rel=1e-9)
        assert conv.cov[48] == pytest.approx(np.std(x[:50], ddof=1) / x[:50].mean(), rel=1e-9)
        settle = conv.cycles_to_settle
        assert settle is not None
        # Brute force: from `settle` on the COV stays within 3 % of the final value, not before.
        inside = np.abs(conv.cov / conv.cov[-1] - 1.0) <= 0.03
        k = settle - 2
        assert bool(np.all(inside[k:])) and not bool(inside[k - 1])
        with pytest.raises(ValueError, match="three finite"):
            cov_convergence([1.0, math.nan, 2.0, 3.0])

    def test_non_finite_values_are_skipped(self) -> None:
        st = cycle_statistics("ca50", [1.0, math.nan, 3.0, 5.0])
        assert st.n == 3 and st.mean == pytest.approx(3.0)
        assert math.isnan(st.lag1_autocorrelation)  # the sequence is broken by the gap
        with pytest.raises(ValueError, match="at least two"):
            cycle_statistics("ca50", [1.0, math.nan])


@pytest.mark.strict_audit
class TestAnalyzeCycles:
    def test_ca50_distribution_matches_the_known_inputs(self, cycle_set, burning_result) -> None:
        known = np.array([wiebe_ca50(float(s)) for s in cycle_set["starts"]])
        np.testing.assert_allclose(burning_result.values["ca50"], known, atol=0.05)
        st = burning_result.statistics["ca50"]
        assert st.mean == pytest.approx(known.mean(), abs=0.05)
        assert st.std == pytest.approx(np.std(known, ddof=1), rel=0.01)

    def test_mean_cycle(self, burning_result) -> None:
        # Gross IMEP is linear in pressure: the mean cycle has the mean IMEP.
        imep = burning_result.statistics["imep_gross"]
        assert burning_result.mean_cycle.values["imep_gross"] == pytest.approx(imep.mean, rel=1e-9)
        # The peak of the mean is at most the mean of the peaks.
        assert burning_result.mean_cycle.values["p_max"] <= burning_result.statistics["p_max"].mean

    def test_cov_and_lnv_of_imep(self, burning_result) -> None:
        imep = burning_result.values["imep_gross"]
        st = burning_result.statistics["imep_gross"]
        assert st.cov == pytest.approx(np.std(imep, ddof=1) / imep.mean())
        assert st.lnv == pytest.approx(imep.min() / imep.mean())
        assert 0.0 < st.cov < 0.05 and 0.9 < st.lnv < 1.0

    def test_misfire_and_partial_burn_classification(self, cycle_set) -> None:
        result = analyze_cycles(cycle_set["case"], cycle_set["trace"], misfire_fraction=0.1,
                                partial_burn_fraction=0.7)
        assert result.classification is not None
        assert [i for i, c in enumerate(result.classification) if c == "misfire"] == [5, 17]
        assert [i for i, c in enumerate(result.classification) if c == "partial_burn"] == [11]
        assert result.count("normal") == N_BURNING
        text = result.to_markdown()
        assert "2 misfire" in text and "1 partial burn" in text and "| Gross IMEP |" in text

    def test_classification_arguments(self, cycle_set, burning_result) -> None:
        with pytest.raises(ValueError, match="both"):
            analyze_cycles(cycle_set["case"], cycle_set["trace"], misfire_fraction=0.1)
        with pytest.raises(ValueError, match="misfire_fraction < partial_burn_fraction"):
            analyze_cycles(cycle_set["case"], cycle_set["trace"], misfire_fraction=0.5, partial_burn_fraction=0.2)
        with pytest.raises(ValueError, match="No classification"):
            burning_result.count("misfire")
