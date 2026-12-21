"""Reader and geometry fixes found on the first real ANSYS Forte exports.

The tests use small synthetic tables written in the layout of Forte 2024 R2 exports
(header names, units in parentheses, Fortran ``E`` number format); no solver output is
stored in the repository.
"""

from __future__ import annotations

import dataclasses
import functools
from io import StringIO
import math

import numpy as np
import pytest

from scipy.integrate import solve_ivp

from combusta import (
    HYDROGEN,
    METHANE,
    ColumnSpec,
    SliderCrankGeometry,
    compute_heat_release,
    make_product_mixture,
    make_reactant_mixture,
    manufactured_cycle,
    parse_thermo_csv,
)
from combusta.synthetic import WIEBE_EFFICIENCY_A, _ScalarNasa, _ScalarSliderCrank, _wiebe
from combusta.thermo.heat_release import REFERENCE_TEMPERATURE_K, composition_change_factor


def _fortran(x: float) -> str:
    """Format like Forte: leading zero mantissa, ``E`` exponent, right-aligned."""
    if x == 0.0:
        return f"{'0.0000000000000E+000':>26}"
    exp = math.floor(math.log10(abs(x))) + 1
    mant = x / 10.0**exp
    return f"{mant:>16.13f}E{exp:+04d}".rjust(26)


THERMO_HEADER = (
    "Crank angle (deg), Cyclic crank angle (deg), Time (ms), Pressure (MPa), Temperature (K), "
    "Wall heat transfer rate (J/deg), Accumulated wall heat transfer (J), "
    "In-cylinder mass (g), In-cylinder volume (cm3)"
)


def _forte_thermo_text(theta: np.ndarray, p_mpa: np.ndarray, v_cm3: np.ndarray) -> str:
    rows = []
    for th, p, v in zip(theta, p_mpa, v_cm3):
        values = [th, th + 720.0, (th + 144.0) / 9.0, p, 320.0, 0.1, 0.0, 0.534, v]
        rows.append(",".join(_fortran(x) for x in values))
    return THERMO_HEADER + "\n" + "\n".join(rows) + "\n"


class TestForteThermoHeaders:
    def test_fortran_formatting_helper(self) -> None:
        assert float(_fortran(-144.0)) == -144.0
        assert float(_fortran(0.101325)) == pytest.approx(0.101325)

    def test_in_cylinder_volume_and_mass_are_recognized(self) -> None:
        theta = np.linspace(-144.0, 134.0, 50)
        v = np.linspace(579.0, 554.0, 50)
        data = parse_thermo_csv(StringIO(_forte_thermo_text(theta, np.full(50, 0.1), v)))
        np.testing.assert_allclose(data.volume_m3, v * 1.0e-6)
        assert data.trapped_mass_kg is not None
        np.testing.assert_allclose(data.trapped_mass_kg, 0.534e-3)
        assert data.source_units is not None
        assert data.source_units["volume"] == "cm3"
        assert data.source_units["trapped_mass"] == "g"

    @pytest.mark.parametrize(
        "header", ["In-cylinder volume (cm3)", "In-cylinder volume", "in_cylinder_volume"]
    )
    def test_column_spec_accepts_header_with_or_without_unit(self, header: str) -> None:
        theta = np.linspace(-144.0, 134.0, 20)
        v = np.linspace(579.0, 554.0, 20)
        text = _forte_thermo_text(theta, np.full(20, 0.1), v)
        data = parse_thermo_csv(StringIO(text), columns={"volume": ColumnSpec(header)})
        np.testing.assert_allclose(data.volume_m3, v * 1.0e-6)

    def test_column_spec_unit_in_header_conflicting_with_explicit_unit(self) -> None:
        """An explicit unit overrides the unit written in the mapped header."""
        theta = np.linspace(-144.0, 134.0, 20)
        v = np.linspace(579.0, 554.0, 20)
        text = _forte_thermo_text(theta, np.full(20, 0.1), v)
        data = parse_thermo_csv(
            StringIO(text), columns={"volume": ColumnSpec("In-cylinder volume (cm3)", unit="mm3")}
        )
        np.testing.assert_allclose(data.volume_m3, v * 1.0e-9)


class TestCrankAngleReferenceWithPinOffset:
    """Crank angle is measured from TDC (minimum volume), as in engine solvers."""

    GEOM = SliderCrankGeometry(
        bore_m=0.092, stroke_m=0.085, conrod_m=0.16667, compression_ratio=11.0, pin_offset_m=0.00157
    )

    def test_offset_of_tdc_from_crank_vertical(self) -> None:
        a = 0.5 * self.GEOM.stroke_m
        expected = math.degrees(math.asin(self.GEOM.pin_offset_m / (self.GEOM.conrod_m + a)))
        assert self.GEOM.tdc_crank_offset_deg == pytest.approx(expected, rel=1e-14)
        assert SliderCrankGeometry(0.09, 0.09, 0.15, 10.0).tdc_crank_offset_deg == 0.0

    def test_minimum_volume_at_zero_crank_angle(self) -> None:
        theta = np.linspace(-5.0, 5.0, 100001)
        state = self.GEOM.evaluate(theta)
        assert abs(theta[np.argmin(state.volume_m3)]) < 2.0e-4
        tdc = self.GEOM.evaluate(np.array([0.0]))
        assert tdc.volume_m3[0] == pytest.approx(self.GEOM.clearance_volume_m3, rel=1e-12)
        assert abs(tdc.dv_dtheta_m3_per_deg[0]) < 1.0e-15

    def test_compression_ratio_and_swept_volume_preserved(self) -> None:
        theta = np.linspace(-360.0, 360.0, 720001)
        v = self.GEOM.evaluate(theta).volume_m3
        assert v.max() / v.min() == pytest.approx(self.GEOM.compression_ratio, rel=1e-9)
        assert v.max() - v.min() == pytest.approx(self.GEOM.displaced_volume_m3, rel=1e-9)

    def test_bdc_is_not_at_180_deg_with_offset(self) -> None:
        """With an offset, compression and expansion strokes differ in length (Heywood, 2018)."""
        theta = np.linspace(0.0, 360.0, 360001)
        v = self.GEOM.evaluate(theta).volume_m3
        theta_bdc = theta[np.argmax(v)]
        a = 0.5 * self.GEOM.stroke_m
        e, l_rod = self.GEOM.pin_offset_m, self.GEOM.conrod_m
        expected = 180.0 + math.degrees(math.asin(e / (l_rod - a)) - math.asin(e / (l_rod + a)))
        assert theta_bdc == pytest.approx(expected, abs=2.0e-3)

    def test_scalar_helper_matches_vectorized_kinematics(self) -> None:
        scalar = _ScalarSliderCrank(self.GEOM)
        theta = np.linspace(-180.0, 180.0, 37)
        state = self.GEOM.evaluate(theta)
        for th, v, dv in zip(theta, state.volume_m3, state.dv_dtheta_m3_per_deg):
            vs, dvs = scalar(float(th))
            assert vs == pytest.approx(v, rel=1e-13)
            assert dvs == pytest.approx(dv, rel=1e-10, abs=1e-18)


@functools.lru_cache(maxsize=None)
def _energy_conserving_cycle(fuel, lam: float, wall_loss_j: float = 0.0):  # noqa: ANN001, ANN202
    """Forward model in temperature, independent of the factor's closed form.

    Integrates $m[c_v(T, x_b)\\,dT + (u_b(T) - u_u(T))\\,dx_b] = -p\\,dV - dQ_{ht}$ with
    absolute NASA internal energies and $p = m R(x_b) T / V$. The prescribed chemical
    heat release is $m \\Delta h_c\\,dx_b$, so its total is $m \\Delta h_c$.
    """
    geom = SliderCrankGeometry(bore_m=0.086, stroke_m=0.086, conrod_m=0.145, compression_ratio=12.0)
    unburned, burned = make_reactant_mixture(fuel, lam), make_product_mixture(fuel, lam)
    gu, gb = _ScalarNasa(unburned), _ScalarNasa(burned)
    crank = _ScalarSliderCrank(geom)
    theta = np.linspace(-150.0, 120.0, 5401)
    v0 = crank(float(theta[0]))[0]
    m = 1.0e5 * v0 / (unburned.specific_gas_constant * 330.0)
    start, dur = -15.0, 45.0
    r_u, r_b = unburned.specific_gas_constant, burned.specific_gas_constant

    def xb(th: float) -> float:
        u = min(max((th - start) / dur, 0.0), 1.0)
        return (1.0 - math.exp(-WIEBE_EFFICIENCY_A * u**3)) / (1.0 - math.exp(-WIEBE_EFFICIENCY_A))

    def dxb(th: float) -> float:
        u = (th - start) / dur
        if not 0.0 < u < 1.0:
            return 0.0
        a = WIEBE_EFFICIENCY_A
        return 3.0 * a / dur * u**2 * math.exp(-a * u**3) / (1.0 - math.exp(-a))

    def dqw(th: float) -> float:
        return wall_loss_j / (25.0 * math.sqrt(2.0 * math.pi)) * math.exp(-0.5 * ((th - start - 10.0) / 25.0) ** 2)

    def rhs(th: float, y: np.ndarray) -> list[float]:
        t = float(y[0])
        v, dv = crank(th)
        x = xb(th)
        r = (1 - x) * r_u + x * r_b
        cv = (1 - x) * (gu.cp(t) - r_u) + x * (gb.cp(t) - r_b)
        du = (gb.enthalpy(t) - r_b * t) - (gu.enthalpy(t) - r_u * t)
        p = m * r * t / v
        return [(-p * dv - dqw(th) - m * du * dxb(th)) / (m * cv)]

    sol = solve_ivp(rhs, (theta[0], theta[-1]), [330.0], t_eval=theta, rtol=1e-11, atol=1e-8, max_step=0.5)
    assert sol.success
    t = sol.y[0]
    kin = geom.evaluate(theta)
    x_arr = _wiebe(theta, start, dur, 2.0)
    p = m * ((1 - x_arr) * r_u + x_arr * r_b) * t / kin.volume_m3
    dh = gu.enthalpy(REFERENCE_TEMPERATURE_K) - gb.enthalpy(REFERENCE_TEMPERATURE_K)
    dq_w = np.array([dqw(float(th)) for th in theta])
    return theta, p, kin, t, unburned, burned, m * dh, x_arr, dq_w


class TestCompositionChangeHeatRelease:
    """Energy-consistent single-zone heat release (gas constant and sensible energy change)."""

    @pytest.mark.parametrize("wall_loss_j", [0.0, 150.0])
    def test_recovers_chemical_heat_release_of_energy_conserving_cycle(self, wall_loss_j: float) -> None:
        theta, p, kin, t, unburned, burned, q_true, x_true, dq_w = _energy_conserving_cycle(
            HYDROGEN, 2.0, wall_loss_j
        )
        kwargs = dict(
            temperature_k=t, dv_dtheta_m3_per_deg=kin.dv_dtheta_m3_per_deg, dq_ht_j_per_deg=dq_w,
            mixture=unburned, burned_mixture=burned, combustion_window_deg=(-20.0, 35.0),
        )
        corrected = compute_heat_release(theta, p, kin.volume_m3, **kwargs)
        classical = compute_heat_release(theta, p, kin.volume_m3, composition_change=False, **kwargs)
        assert corrected.cumulative_gross_j[-1] == pytest.approx(q_true, rel=2.0e-4)
        assert corrected.mass_fraction_burned is not None
        assert np.max(np.abs(corrected.mass_fraction_burned - x_true)) < 1.0e-3
        # The classical rate misses the mole reduction of hydrogen combustion.
        bias = classical.cumulative_gross_j[-1] / q_true - 1.0
        assert -0.10 < bias < -0.07

    def test_bias_is_small_for_methane(self) -> None:
        """Methane combustion conserves moles (CH4 + 2 O2 -> CO2 + 2 H2O): f stays near 1."""
        theta, p, kin, t, unburned, burned, q_true, _, _ = _energy_conserving_cycle(METHANE, 1.0)
        kwargs = dict(
            temperature_k=t, dv_dtheta_m3_per_deg=kin.dv_dtheta_m3_per_deg,
            mixture=unburned, burned_mixture=burned, combustion_window_deg=(-20.0, 35.0),
        )
        corrected = compute_heat_release(theta, p, kin.volume_m3, **kwargs)
        classical = compute_heat_release(theta, p, kin.volume_m3, composition_change=False, **kwargs)
        assert corrected.cumulative_gross_j[-1] == pytest.approx(q_true, rel=5.0e-4)
        assert abs(classical.cumulative_gross_j[-1] / q_true - 1.0) < 0.03

    def test_factor_is_one_for_gases_differing_only_in_formation_enthalpy(self) -> None:
        """Equal c_v(T) and R: the classical rate is exact and f = 1."""
        air = make_reactant_mixture(HYDROGEN, 2.0)
        shift = -5000.0  # a6 shift of the "burned" gas [K]: a constant heat of reaction
        burned = dataclasses.replace(
            air,
            low_coeffs=(*air.low_coeffs[:5], air.low_coeffs[5] + shift, air.low_coeffs[6]),
            high_coeffs=(*air.high_coeffs[:5], air.high_coeffs[5] + shift, air.high_coeffs[6]),
        )
        f = composition_change_factor(np.array([400.0, 1500.0, 2500.0]), np.array([0.0, 0.5, 1.0]), air, burned)
        np.testing.assert_allclose(f, 1.0, rtol=1.0e-12)

    def test_factor_does_not_depend_on_dilution(self) -> None:
        """Heat of reaction and the D term both scale with the fuel fraction."""
        t, x = np.array([900.0, 1800.0]), np.array([0.5, 0.5])
        f2 = composition_change_factor(t, x, make_reactant_mixture(HYDROGEN, 2.0), make_product_mixture(HYDROGEN, 2.0))
        f3 = composition_change_factor(t, x, make_reactant_mixture(HYDROGEN, 3.0), make_product_mixture(HYDROGEN, 3.0))
        np.testing.assert_allclose(f2, f3, rtol=0.02)
        assert np.all((f2 > 1.03) & (f2 < 1.12))

    def test_synthetic_cycle_is_energy_conserving(self) -> None:
        """manufactured_cycle and the T-state forward model give the same pressure."""
        geom = SliderCrankGeometry(bore_m=0.086, stroke_m=0.086, conrod_m=0.145, compression_ratio=12.0)
        theta, p_ref, *_ = _energy_conserving_cycle(HYDROGEN, 2.0)
        unburned = make_reactant_mixture(HYDROGEN, 2.0)
        burned = make_product_mixture(HYDROGEN, 2.0)
        m = 1.0e5 * float(geom.evaluate(np.array([-150.0])).volume_m3[0]) / (unburned.specific_gas_constant * 330.0)
        dh = float((unburned.enthalpy(np.array([REFERENCE_TEMPERATURE_K])) - burned.enthalpy(np.array([REFERENCE_TEMPERATURE_K])))[0])
        m_fuel = m / (1.0 + 2.0 * HYDROGEN.stoichiometric_afr)
        eta = m * dh / (m_fuel * HYDROGEN.lhv_j_per_kg)
        assert 0.98 < eta <= 1.0
        cyc = manufactured_cycle(
            "x", geom, HYDROGEN, lambda_air=2.0, rpm=1500.0, t_ivc_k=330.0,
            combustion_start_deg=-15.0, combustion_duration_deg=45.0, combustion_efficiency=eta,
            theta_range_deg=(-150.0, 120.0), resolution_deg=0.05,
        )
        np.testing.assert_allclose(cyc.case.trace.pressure_pa, p_ref, rtol=2.0e-6)


SUMMARY_TEXT = """Cylinder Index,                  1
Engine Bore [cm],            8.00000
Gross Indicated Work [kJ],            0.30000
IMEP [MPa],            0.50000
Fuel Mass per Engine Cycle [g],  1.00000E-002
Gross ISFC per kW-h [g], 120.00000
Max Pressure [MPa],            5.00000
Total Chemical Heat Release [J],          900.00000
Total Wall Heat Transfer Loss [J],          150.00000
CA ATDC @ 10% Heat Release [deg],          714.50000
CA ATDC @ 50% Heat Release [deg],            9.25000
UHC @ EVO in ppm C1-UHC, 0.00000E+000
"""


class TestEngineSummary:
    def test_values_units_and_si(self) -> None:
        from combusta import parse_engine_summary

        s = parse_engine_summary(StringIO(SUMMARY_TEXT))
        assert s.value("Cylinder Index") == 1.0
        assert s.units["Engine Bore"] == "cm"
        assert s.si("Engine Bore") == pytest.approx(0.08)
        assert s.imep_pa == pytest.approx(5.0e5)
        assert s.p_max_pa == pytest.approx(5.0e6)
        assert s.gross_indicated_work_j == pytest.approx(300.0)
        assert s.fuel_mass_kg == pytest.approx(1.0e-5)
        assert s.chemical_heat_release_j == 900.0
        assert s.wall_heat_loss_j == 150.0
        assert s.units["UHC @ EVO in ppm C1-UHC"] == ""

    def test_burn_angles_are_mapped_to_atdc(self) -> None:
        from combusta import parse_engine_summary

        s = parse_engine_summary(StringIO(SUMMARY_TEXT))
        assert s.burn_angle_deg(10) == pytest.approx(-5.5)
        assert s.burn_angle_deg(50) == pytest.approx(9.25)

    def test_ratio_units_have_no_si_conversion(self) -> None:
        from combusta import parse_engine_summary

        s = parse_engine_summary(StringIO(SUMMARY_TEXT))
        with pytest.raises(ValueError, match="No SI conversion"):
            s.si("Gross ISFC per kW-h")
        with pytest.raises(KeyError, match="not in engine summary"):
            s.value("Brake Torque")

    @pytest.mark.parametrize(
        ("text", "message"),
        [("IMEP [MPa] 0.5\n", "not a 'label"), ("IMEP [MPa], abc\n", "not a number"),
         ("IMEP [MPa], 1\nIMEP [MPa], 2\n", "appears twice"), ("\n\n", "no values")],
    )
    def test_malformed_files_are_rejected(self, text: str, message: str) -> None:
        from combusta import ForteParseError, parse_engine_summary

        with pytest.raises(ForteParseError, match=message):
            parse_engine_summary(StringIO(text))
