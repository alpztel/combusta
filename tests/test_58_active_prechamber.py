"""Separately fuelled (active) pre-chamber: forward cycles with a different mixture in each volume.

The forward model below shares no equation with the analysis: it integrates the absolute internal
energy and the species masses of both volumes and finds the temperature from the energy, whereas
the analysis inverts the pressure form of the First Law with the composition term D.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.integrate import solve_ivp, trapezoid

from combusta import (
    HYDROGEN,
    ISO_OCTANE,
    METHANE,
    Fuel,
    PreChamberFuelling,
    PreChamberGeometry,
    SliderCrankGeometry,
    analyze_fuelled_pre_chamber,
    analyze_pre_chamber,
    estimate_pressure_offset,
    main_charge_lambda,
    make_product_mixture,
    make_reactant_mixture,
    manufactured_pre_chamber_cycle,
)
from combusta.casefile import CaseFileError, load_case
from combusta.exceptions import PhysicalBoundsError
from combusta.prechamber_fuelling import fuel_gases
from combusta.report import analyze_case_pre_chamber, estimate_case_pressure_offset, write_pre_chamber_report
from combusta.synthetic import _ScalarSliderCrank
from combusta.thermo.fuels import reactant_moles
from combusta.thermo.nasa_polynomials import SPECIES_DB, _ScalarNasa

ENGINE = SliderCrankGeometry(bore_m=0.075, stroke_m=0.1132, conrod_m=0.220, compression_ratio=17.6)
CHAMBER = PreChamberGeometry(volume_m3=1.08e-6, orifice_count=6, orifice_diameter_m=0.85e-3, discharge_coefficient=0.55)
METHANOL = Fuel(name="methanol", carbon_atoms=1.0, hydrogen_atoms=4.0, oxygen_atoms=1.0, lhv_j_per_kg=19.9e6, vapor_species="CH3OH")
RPM = 2000.0
T0 = 298.15


@dataclass(frozen=True)
class Forward:
    theta: np.ndarray
    p_pc: np.ndarray
    p_mc: np.ndarray
    v_mc: np.ndarray
    dv_mc: np.ndarray
    masses_pc: np.ndarray  # unburned charge, its products, unburned injected fuel, its products
    masses_mc: np.ndarray
    t_pc: np.ndarray
    t_mc: np.ndarray
    energy: np.ndarray  # absolute internal energy of both volumes
    work: np.ndarray
    q_pc: np.ndarray  # heat-release rates
    q_mc: np.ndarray
    wall_pc: np.ndarray
    wall_mc: np.ndarray
    trapped: float
    main_fuel: Fuel
    main_lambda: float
    fuelling: PreChamberFuelling


def forward(main_fuel: Fuel, lam: float, fuelling: PreChamberFuelling, *, q_pc: float, q_mc: float, p0: float = 1.6e5, t0: float = 340.0,
            wall_pc: float | np.ndarray = 0.0, wall_mc: float | np.ndarray = 0.0, start_pc: float = -18.0, resolution: float = 0.25) -> Forward:
    """Integrate U and four masses per volume; ``wall_*`` are heat losses [J] spread over -60 to 60 deg, or rates [J/deg] on the grid."""
    gases = [_ScalarNasa(g) for g in (make_reactant_mixture(main_fuel, lam), make_product_mixture(main_fuel, lam),
                                      *fuel_gases(fuelling.fuel, fuelling.latent_heat_j_per_kg))]
    dh = [gases[0].enthalpy(T0) - gases[1].enthalpy(T0), gases[2].enthalpy(T0) - gases[3].enthalpy(T0)]
    crank, v_pc = _ScalarSliderCrank(ENGINE), CHAMBER.volume_m3
    h_in = gases[2].enthalpy(fuelling.fuel_temperature_k) - fuelling.latent_heat_j_per_kg
    span = fuelling.duration_deg

    def wiebe(th: float, start: float, dur: float, total: float) -> float:
        u = (th - start) / dur
        return total * 6.908 * 3.0 / dur * u * u * math.exp(-6.908 * u**3) / (1.0 - math.exp(-6.908)) if 0.0 < u < 1.0 else 0.0

    theta = np.arange(-140.0, 120.0 + 1e-9, resolution)

    def loss(th: float, total: float | np.ndarray) -> float:
        if isinstance(total, np.ndarray):
            return float(np.interp(th, theta, total))
        return total * (1.0 + math.cos(math.pi * th / 60.0)) / 120.0 if abs(th) < 60.0 else 0.0

    guess = [t0, t0]

    def state(i: int, u_abs: float, m: list[float], v: float) -> tuple[float, float, float, float]:
        """Temperature by Newton iteration on U = sum m_j u_j(T); pressure, R, and mass."""
        t, total = guess[i], sum(m)
        mr = sum(mj * g.r for mj, g in zip(m, gases))
        for _ in range(30):
            f = sum(mj * g.internal_energy(t) for mj, g in zip(m, gases)) - u_abs
            change = f / (sum(mj * g.cp(t) for mj, g in zip(m, gases)) - mr)
            t -= change
            if abs(change) < 1e-10 * t:
                break
        guess[i] = t
        return t, mr * t / v, mr / total, total

    def flow(th: float, y) -> tuple:
        v, dv = crank(th)
        m = [list(map(float, y[2:6])), list(map(float, y[6:10]))]
        zones = state(0, float(y[0]), m[0], v_pc), state(1, float(y[1]), m[1], v)
        i = 0 if zones[0][1] >= zones[1][1] else 1
        t, p, r, total = zones[i]
        frac = [mj / total for mj in m[i]]
        cp = sum(f * g.cp(t) for f, g in zip(frac, gases))
        g_ = cp / (cp - r)
        ratio = max(zones[1 - i][1] / p, (2.0 / (g_ + 1.0)) ** (g_ / (g_ - 1.0)))
        x = CHAMBER.discharge_coefficient * CHAMBER.flow_area_m2 * p / math.sqrt(r * t) * math.sqrt(
            max(2.0 * g_ / (g_ - 1.0) * (ratio ** (2.0 / g_) - ratio ** ((g_ + 1.0) / g_)), 0.0)) / (6.0 * RPM)
        return zones, m, (x if i == 0 else -x), frac, sum(f * g.enthalpy(t) for f, g in zip(frac, gases)), dv

    def rhs(th: float, y, inject: float) -> list[float]:
        zones, m, x, frac, h, dv = flow(th, y)
        du = [-x * h + inject * h_in - loss(th, wall_pc), x * h - zones[1][1] * dv - loss(th, wall_mc)]
        rates = []
        for k, (sign, burn) in enumerate(((-1.0, wiebe(th, start_pc, 16.0, q_pc)), (1.0, wiebe(th, -9.0, 32.0, q_mc)))):
            unburned = max(m[k][0] + m[k][2], 1e-30)
            share = m[k][2] / unburned
            burned = burn / ((1.0 - share) * dh[0] + share * dh[1])
            inj = inject if k == 0 else 0.0
            rates += [sign * x * frac[0] - (1.0 - share) * burned, sign * x * frac[1] + (1.0 - share) * burned,
                      sign * x * frac[2] + inj - share * burned, sign * x * frac[3] + share * burned]
        return du + rates

    v0 = crank(-140.0)[0]
    m0 = [p0 * v / (gases[0].r * t0) for v in (v_pc, v0)]
    u0 = gases[0].internal_energy(t0)
    y = np.array([m0[0] * u0, m0[1] * u0, m0[0], 0.0, 0.0, 0.0, m0[1], 0.0, 0.0, 0.0])
    columns = []
    for a, b, inject in ((-140.0, fuelling.start_deg, 0.0), (fuelling.start_deg, fuelling.end_deg, fuelling.mass_kg / span),
                         (fuelling.end_deg, 120.0, 0.0)):
        inside = theta[(theta >= a) & ((theta < b) | (b == 120.0))]
        sol = solve_ivp(rhs, (a, b), y, args=(inject,), t_eval=np.unique(np.r_[inside, b]), rtol=1e-8,
                        atol=[1e-7, 1e-6] + [1e-14] * 8, max_step=1.0, first_step=1e-3)
        assert sol.success
        y = sol.y[:, -1]
        columns.append(sol.y[:, :inside.size])
    s = np.concatenate(columns, axis=1)
    assert float(s[2:].min()) > -1e-10, "the prescribed heat release exceeds the fuel of a volume"
    v = np.array([crank(th) for th in theta])
    pc, mc = (np.array([state(k, s[k, i], list(s[2 + 4 * k:6 + 4 * k, i]), v_pc if k == 0 else v[i, 0]) for i in range(theta.size)])
              for k in (0, 1))
    return Forward(theta, pc[:, 1], mc[:, 1], v[:, 0], v[:, 1], s[2:6], s[6:10], pc[:, 0], mc[:, 0], s[0] + s[1],
                   np.concatenate([[0.0], np.cumsum(0.5 * (mc[1:, 1] * v[1:, 1] + mc[:-1, 1] * v[:-1, 1]) * resolution)]),
                   np.array([wiebe(th, start_pc, 16.0, q_pc) for th in theta]), np.array([wiebe(th, -9.0, 32.0, q_mc) for th in theta]),
                   np.array([loss(th, wall_pc) for th in theta]), np.array([loss(th, wall_mc) for th in theta]),
                   sum(m0) + fuelling.mass_kg, main_fuel, lam, fuelling)


def analyze(c: Forward, source: str, *, fuelling: PreChamberFuelling | None = None, **changes) -> Any:
    inputs = {
        "masses": {"pre_chamber_mass_kg": c.masses_pc.sum(axis=0), "main_chamber_mass_kg": c.masses_mc.sum(axis=0)},
        "temperatures": {"pre_chamber_temperature_k": c.t_pc, "main_chamber_temperature_k": c.t_mc},
        "orifice": {"trapped_mass_kg": c.trapped},
    }[source]
    settings: dict[str, Any] = {"rpm": RPM, "main_unburned": make_reactant_mixture(c.main_fuel, c.main_lambda),
                "main_burned": make_product_mixture(c.main_fuel, c.main_lambda), "main_fuel": c.main_fuel, "main_lambda_air": c.main_lambda,
                "main_chamber_dv_dtheta_m3_per_deg": c.dv_mc, "wall_heat_loss_pc_j_per_deg": c.wall_pc,
                "wall_heat_loss_mc_j_per_deg": c.wall_mc, **inputs, **changes}
    return analyze_fuelled_pre_chamber(c.theta, c.p_pc, c.p_mc, c.v_mc, CHAMBER, fuelling or c.fuelling, **settings)


WET_METHANOL = PreChamberFuelling(METHANOL, 1.2e-6, -120.0, 60.0, 363.0, 1.1e6)
CASES = {
    "methanol in methanol": (METHANOL, 2.95, WET_METHANOL, 30.0, 750.0),
    "hydrogen in methane": (METHANE, 2.2, PreChamberFuelling(HYDROGEN, 0.15e-6, -100.0, 50.0, 330.0), 25.0, 850.0),
    "iso-octane in methanol": (METHANOL, 2.95, PreChamberFuelling(ISO_OCTANE, 0.5e-6, -120.0, 60.0, 363.0, 3.0e5), 25.0, 750.0),
}


@pytest.fixture(scope="module", params=CASES)
def cycle(request) -> Forward:
    fuel, lam, fuelling, q_pc, q_mc = CASES[request.param]
    return forward(fuel, lam, fuelling, q_pc=q_pc, q_mc=q_mc, wall_pc=4.0, wall_mc=60.0)


@pytest.fixture(scope="module")
def methanol_cycle() -> Forward:
    return forward(METHANOL, 2.95, WET_METHANOL, q_pc=30.0, q_mc=750.0)


def lambda_from_oxygen(main_fuel: Fuel, lam: float, main_charge_kg: float, extra: Fuel, extra_kg: float) -> float:
    """Oxygen in the charge divided by the oxygen that its fuel atoms need."""
    def demand(fuel: Fuel) -> float:
        return fuel.carbon_atoms + fuel.hydrogen_atoms / 4.0 - fuel.oxygen_atoms / 2.0

    moles = reactant_moles(main_fuel, lam)  # per mole of the gaseous main fuel
    n_main = main_charge_kg / sum(n * SPECIES_DB[sp].molar_mass_kg_per_mol for sp, n in moles.items())
    n_extra = extra_kg / extra.molar_mass_kg_per_mol
    return n_main * moles["O2"] / (n_main * demand(main_fuel) + n_extra * demand(extra))


def total(theta: np.ndarray, rate: np.ndarray) -> float:
    return float(trapezoid(rate, theta))


@pytest.mark.strict_audit
class TestForwardModel:
    """The reference itself conserves mass and energy."""

    def test_mass_and_energy(self, cycle: Forward) -> None:
        f = cycle.fuelling
        vapour = fuel_gases(f.fuel, f.latent_heat_j_per_kg)[0]
        brought = f.mass_kg * (float(vapour.enthalpy(f.fuel_temperature_k)) - f.latent_heat_j_per_kg)
        change = cycle.energy[-1] - cycle.energy[0]
        assert change == pytest.approx(brought - cycle.work[-1] - 64.0, abs=0.01)
        assert cycle.masses_pc[:, -1].sum() + cycle.masses_mc[:, -1].sum() == pytest.approx(cycle.trapped, rel=1e-9)


@pytest.mark.strict_audit
class TestRecovery:
    @pytest.mark.parametrize("source", ["masses", "temperatures", "orifice"])
    def test_heat_release_and_composition(self, cycle: Forward, source: str) -> None:
        """Both heat releases, the burned and fuel fractions, and the air-excess ratio of both volumes."""
        r = analyze(cycle, source)
        assert r.mass_source == ("orifice" if source == "orifice" else "trace")
        assert total(cycle.theta, r.dq_pc_gross_j_per_deg) == pytest.approx(total(cycle.theta, cycle.q_pc), rel=2e-3)
        assert total(cycle.theta, r.dq_mc_gross_j_per_deg) == pytest.approx(total(cycle.theta, cycle.q_mc), rel=5e-4)
        for masses, burned, fuel in ((cycle.masses_pc, r.pre_chamber_burned_fraction, r.pre_chamber_fuel_fraction),
                                     (cycle.masses_mc, r.main_chamber_burned_fraction, r.main_chamber_fuel_fraction)):
            y = masses / masses.sum(axis=0)
            np.testing.assert_allclose(burned, y[1] + y[3], atol=2e-3)
            np.testing.assert_allclose(fuel, y[2] + y[3], atol=1e-3)
        np.testing.assert_allclose(r.pre_chamber_mass_kg, cycle.masses_pc.sum(axis=0), rtol=3e-3)
        if source == "orifice":  # the injected mass, and nothing else, is added to both volumes
            np.testing.assert_allclose(r.pre_chamber_mass_kg + r.main_chamber_mass_kg - cycle.trapped + cycle.fuelling.mass_kg,
                                       cycle.fuelling.injected_mass_kg(cycle.theta), rtol=1e-6, atol=1e-13)

    def test_air_excess_ratio_of_each_volume(self, cycle: Forward) -> None:
        """Before, during, and after combustion; the pre-chamber is rich after the injection and lean at ignition."""
        r = analyze(cycle, "masses")
        for angle in (-130.0, -60.0, -18.0, 0.0, 100.0):
            i = int(np.searchsorted(cycle.theta, angle))
            for masses, found in ((cycle.masses_pc, r.pre_chamber_lambda), (cycle.masses_mc, r.main_chamber_lambda)):
                m = masses[:, i]
                expected = lambda_from_oxygen(cycle.main_fuel, cycle.main_lambda, m[0] + m[1], cycle.fuelling.fuel, m[2] + m[3])
                assert found[i] == pytest.approx(expected, rel=3e-3)
        assert float(np.min(r.pre_chamber_lambda)) < 1.0 < r.pre_chamber_lambda[int(np.searchsorted(cycle.theta, -18.0))] < 1.5

    def test_air_excess_ratio_with_humid_air(self, methanol_cycle: Forward) -> None:
        """Water in the air leaves less fuel and air per mass of charge, so the injected fuel weighs more."""
        c, omega = methanol_cycle, 0.02
        r = analyze(c, "masses", humidity_kg_per_kg=omega)
        z, afr = r.pre_chamber_fuel_fraction, METHANOL.stoichiometric_afr
        air = (1.0 - z) * 2.95 * afr / (1.0 + 2.95 * afr * (1.0 + omega))
        np.testing.assert_allclose(r.pre_chamber_lambda, air / (air / 2.95 + z * afr), rtol=1e-9)

    def test_finer_grid_converges(self) -> None:
        """The error of the pre-chamber heat release falls with the crank-angle step."""
        errors = []
        for step in (0.5, 0.125):
            c = forward(METHANOL, 2.95, WET_METHANOL, q_pc=30.0, q_mc=750.0, resolution=step)
            errors.append(abs(total(c.theta, analyze(c, "masses").dq_pc_gross_j_per_deg) / 30.0 - 1.0))
        assert errors[1] < 0.5 * errors[0]


@pytest.mark.strict_audit
class TestLimits:
    def test_equal_charges_give_the_two_volume_analysis(self) -> None:
        """A vanishing injection returns the result of analyze_pre_chamber."""
        fuelling = PreChamberFuelling(HYDROGEN, 1e-13, -60.0, 30.0, 330.0)
        mixture, burned = make_reactant_mixture(HYDROGEN, 2.0), make_product_mixture(HYDROGEN, 2.0)
        c = manufactured_pre_chamber_cycle(ENGINE, CHAMBER, HYDROGEN, lambda_air=2.0, rpm=RPM, pc_energy_fraction=0.02,
                                           composition="burned_unburned", combustion_efficiency=0.9)
        args = (c.crank_angle_deg, c.pre_chamber_pressure_pa, c.main_chamber_pressure_pa, c.main_chamber_volume_m3, CHAMBER)
        masses = {"pre_chamber_mass_kg": c.pre_chamber_mass_kg, "main_chamber_mass_kg": c.main_chamber_mass_kg}
        old = analyze_pre_chamber(*args, rpm=RPM, mixture_pc=mixture, mixture_mc=mixture, burned_mixture=burned, **masses)
        new = analyze_fuelled_pre_chamber(*args, fuelling, rpm=RPM, main_unburned=mixture, main_burned=burned, main_fuel=HYDROGEN,
                                          main_lambda_air=2.0, **masses)
        for name in ("dq_pc_gross_j_per_deg", "dq_mc_gross_j_per_deg", "pre_chamber_burned_fraction", "main_chamber_burned_fraction"):
            a, b = getattr(old, name), getattr(new, name)
            np.testing.assert_allclose(b, a, atol=2e-3 * float(np.max(np.abs(a))))
        assert new.pre_chamber_lambda is not None
        np.testing.assert_allclose(new.pre_chamber_lambda, 2.0, rtol=1e-5)

    def test_products_of_a_lean_mixture_are_linear(self) -> None:
        """Main products plus fuel products equal the products of the joint mixture (oxygen of the fuel products is negative)."""
        for fuel in (METHANOL, HYDROGEN, ISO_OCTANE):
            _, products = fuel_gases(fuel)
            lean, richer = make_product_mixture(fuel, 3.0), make_product_mixture(fuel, 1.2)
            afr = fuel.stoichiometric_afr
            added = (3.0 / 1.2 - 1.0) / (1.0 + 3.0 * afr)  # fuel per mass of the lean charge
            for t in (400.0, 1500.0, 2600.0):
                mixed = (float(lean.enthalpy(t)) + added * float(products.enthalpy(t))) / (1.0 + added)
                assert mixed == pytest.approx(float(richer.enthalpy(t)), abs=0.5)
            r = (lean.specific_gas_constant + added * products.specific_gas_constant) / (1.0 + added)
            assert r == pytest.approx(richer.specific_gas_constant, rel=1e-9)

    def test_heat_of_combustion_of_the_fuel(self) -> None:
        """Known species give the heating value from formation enthalpies; other fuels take the stated one."""
        for fuel in (METHANOL, HYDROGEN, METHANE):
            vapour, products = fuel_gases(fuel, 1.0e6)
            assert float(vapour.enthalpy(T0) - products.enthalpy(T0)) == pytest.approx(fuel.lhv_j_per_kg, rel=0.07)
        vapour, products = fuel_gases(ISO_OCTANE, 3.0e5)
        assert float(vapour.enthalpy(T0) - products.enthalpy(T0)) == pytest.approx(ISO_OCTANE.lhv_j_per_kg + 3.0e5, rel=1e-9)
        assert float(vapour.cp(600.0)) == pytest.approx(1051.0, rel=0.01)  # air at 600 K

    def test_methanol_vapour(self) -> None:
        """NIST Chemistry WebBook, 298.15 K: heat capacity 44.06 J/(mol K) and enthalpy of formation -201.5 kJ/mol (Rossini, 1932)."""
        gas = SPECIES_DB["CH3OH"]
        w = gas.molar_mass_kg_per_mol
        assert float(gas.cp(T0)) * w == pytest.approx(44.06, rel=1e-3)
        assert float(gas.enthalpy(T0)) * w == pytest.approx(-201.5e3, rel=4e-3)

    def test_lambda_of_the_main_charge(self) -> None:
        """Round trip from chosen masses, with humid air and residual gas."""
        air, main, extra, omega, y = 1.2e-3, 0.06e-3, 0.8e-6, 0.012, 0.05
        overall = air / (main * METHANOL.stoichiometric_afr + extra * ISO_OCTANE.stoichiometric_afr)
        trapped = (air * (1.0 + omega) + main + extra) / (1.0 - y)
        found = main_charge_lambda(overall, trapped, METHANOL, PreChamberFuelling(ISO_OCTANE, extra, -100.0, 20.0, 350.0),
                                   burned_gas_mass_fraction=y, humidity_kg_per_kg=omega)
        assert found == pytest.approx(air / (main * METHANOL.stoichiometric_afr), rel=1e-12)
        with pytest.raises(PhysicalBoundsError, match="pre-chamber alone"):
            main_charge_lambda(2.0, 1e-5, METHANOL, PreChamberFuelling(ISO_OCTANE, 5e-6, -100.0, 20.0, 350.0))


@pytest.mark.strict_audit
class TestEffectOfTheComposition:
    def test_one_charge_for_both_volumes_is_wrong(self, methanol_cycle: Forward) -> None:
        """Ignoring the injection lowers the pre-chamber heat release by 2.4 % and reads the injection as a heat loss of 1.1 J."""
        c = methanol_cycle
        lam = 2.90
        mixture, burned = make_reactant_mixture(METHANOL, lam), make_product_mixture(METHANOL, lam)
        old = analyze_pre_chamber(c.theta, c.p_pc, c.p_mc, c.v_mc, CHAMBER, rpm=RPM, mixture_pc=mixture, mixture_mc=mixture,
                                  burned_mixture=burned, trapped_mass_kg=c.trapped)
        before = c.theta < -18.0
        new = analyze(c, "orifice")
        error = [abs(total(c.theta, r.dq_pc_gross_j_per_deg) / 30.0 - 1.0) for r in (old, new)]
        spurious = [abs(total(c.theta[before], r.dq_pc_gross_j_per_deg[before])) for r in (old, new)]
        assert error[1] < 2e-3 and error[0] > 0.02
        assert spurious[1] < 0.05 and spurious[0] > 0.5

    def test_specific_heat_of_air_for_an_unknown_vapour(self, methanol_cycle: Forward) -> None:
        """Methanol without its species data: the simplification changes the pre-chamber heat release by 2 %."""
        nameless = replace(METHANOL, vapor_species=None, lhv_j_per_kg=19.9e6)
        r = analyze(methanol_cycle, "orifice", fuelling=replace(WET_METHANOL, fuel=nameless))
        assert total(methanol_cycle.theta, r.dq_pc_gross_j_per_deg) == pytest.approx(30.0, rel=0.03)


class TestRejectedInputs:
    @pytest.mark.parametrize(("changes", "error", "text"), [
        ({"mass_kg": 0.0}, PhysicalBoundsError, "mass injected"),
        ({"duration_deg": 0.0}, PhysicalBoundsError, "duration_deg"),
        ({"start_deg": math.nan}, PhysicalBoundsError, "start_deg"),
        ({"fuel_temperature_k": 100.0}, PhysicalBoundsError, "fuel_temperature_k"),
        ({"latent_heat_j_per_kg": -1.0}, PhysicalBoundsError, "latent_heat"),
    ])
    def test_fuelling(self, changes, error, text) -> None:
        with pytest.raises(error, match=text):
            replace(WET_METHANOL, **changes)

    @pytest.mark.parametrize(("changes", "error", "text"), [
        ({"main_lambda_air": 0.9}, PhysicalBoundsError, "lean or stoichiometric"),
        ({"rpm": 0.0}, PhysicalBoundsError, "rpm"),
        ({"trapped_mass_kg": None}, ValueError, "trapped_mass_kg"),
        ({"trapped_mass_kg": 1e-6}, PhysicalBoundsError, "larger than the injected"),
        ({"fuelling": replace(WET_METHANOL, start_deg=-150.0)}, ValueError, "inside the trace"),
        ({"fuelling": replace(WET_METHANOL, start_deg=100.0)}, ValueError, "inside the trace"),
        ({"max_property_iterations": 1}, PhysicalBoundsError, "did not converge"),
        ({"property_tolerance": 0.0}, ValueError, "property_tolerance"),
    ])
    def test_analysis(self, methanol_cycle: Forward, changes, error, text) -> None:
        with pytest.raises(error, match=text):
            analyze(methanol_cycle, "orifice", **changes)

    def test_rich_combustion(self) -> None:
        """Four times the fuel: the pre-chamber is rich at ignition, which complete-combustion products cannot describe."""
        rich = replace(WET_METHANOL, mass_kg=4.8e-6, latent_heat_j_per_kg=0.0)
        c = forward(METHANOL, 2.95, rich, q_pc=30.0, q_mc=750.0)
        with pytest.raises(PhysicalBoundsError, match=r"burns while its mixture is rich \(lambda = 0\.\d+ at -1\d(\.\d+)? deg"):
            analyze(c, "masses")


def write_case(directory: Path, c: Forward, *, temperatures: bool = False, offset_pa: float = 0.0, **changes: str) -> Path:
    """Case directory of a forward cycle; ``changes`` replace or remove (empty) lines of the injection table."""
    directory.mkdir(parents=True, exist_ok=True)
    columns = [c.theta, c.p_mc * 1e-5, c.v_mc * 1e6, (c.p_pc + offset_pa) * 1e-5, c.t_mc, c.t_pc]
    header = "Crank Angle [deg],Pressure [bar],Volume [cm^3],PC Pressure [bar],Temperature [K],PC Temperature [K]"
    size = 6 if temperatures else 4
    rows = [",".join(f"{v:.12g}" for v in row[:size]) for row in np.column_stack(columns)]
    (directory / "trace.csv").write_text("\n".join([",".join(header.split(",")[:size]), *rows]) + "\n", encoding="utf-8")
    f = c.fuelling
    kg = f.mass_kg
    main = (c.trapped - kg) / (1.0 + c.main_lambda * METHANOL.stoichiometric_afr)
    overall = c.main_lambda * main * METHANOL.stoichiometric_afr / (main * METHANOL.stoichiometric_afr + kg * f.fuel.stoichiometric_afr)
    methanol = ('{ name = "methanol", carbon_atoms = 1.0, hydrogen_atoms = 4.0, oxygen_atoms = 1.0, lhv_j_per_kg = 19.9e6, '
                'vapor_species = "CH3OH" }')
    injection = {"fuel": methanol, "mass_kg": repr(kg), "start_deg": repr(f.start_deg), "duration_deg": repr(f.duration_deg),
                 "fuel_temperature_k": repr(f.fuel_temperature_k), "latent_heat_j_per_kg": repr(f.latent_heat_j_per_kg)}
    operating = {"rpm": repr(RPM), "fuel": methanol, "lambda_air": repr(overall), "ignition_timing_deg": "-18.0",
                 "trapped_mass_kg": repr(c.trapped)}
    for key, value in changes.items():
        (operating if key in operating and key not in injection else injection)[key] = value
    if temperatures:
        del operating["trapped_mass_kg"]
    lines = ['name = "active"', 'source = "synthetic"', "[geometry]", "bore_m = 0.075", "stroke_m = 0.1132", "conrod_m = 0.220",
             "compression_ratio = 17.6", "[operating_point]", *(f"{k} = {v}" for k, v in operating.items() if v),
             "[trace]", 'file = "trace.csv"', 'format = "csv"', "[trace.columns]", 'pressure = "Pressure"',
             *(['temperature = "Temperature"'] if temperatures else []), "[pre_chamber]", "volume_m3 = 1.08e-6",
             "orifice_count = 6", "orifice_diameter_m = 0.85e-3", "discharge_coefficient = 0.55", "[pre_chamber.columns]",
             'pressure = "PC Pressure"', *(['temperature = "PC Temperature"'] if temperatures else []),
             "[pre_chamber.injection]", *(f"{k} = {v}" for k, v in injection.items() if v)]
    (directory / "case.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return directory


class TestCaseFile:
    @pytest.mark.parametrize("temperatures", [False, True])
    def test_report(self, tmp_path: Path, methanol_cycle: Forward, temperatures: bool) -> None:
        """The case file with the overall air-excess ratio returns the heat release and states the mixture."""
        c = methanol_cycle
        report = write_pre_chamber_report(write_case(tmp_path / "case", c, temperatures=temperatures), tmp_path / "out",
                                          window_deg=(-40.0, 90.0), figure=False)
        assert report.metrics.q_pc_gross_j == pytest.approx(30.0, rel=3e-3)
        assert report.metrics.q_mc_gross_j == pytest.approx(750.0, rel=1e-3)
        i = int(np.searchsorted(c.theta, -18.0))
        assert report.result.pre_chamber_lambda is not None and report.result.main_chamber_lambda is not None
        assert report.result.pre_chamber_lambda[i] == pytest.approx(1.274, abs=0.01)
        assert "## Fuel of the pre-chamber" in report.markdown and "1.2 mg of methanol" in report.markdown
        assert "| λ of the main charge | 2.950 |" in report.markdown
        assert "at the ignition timing (-18 deg ATDC)" in report.markdown
        if not temperatures:  # the case file states the exact trapped mass
            assert report.result.main_chamber_lambda[0] == pytest.approx(2.95, rel=2e-6)

    def test_diluted_and_humid_charge(self, tmp_path: Path, methanol_cycle: Forward) -> None:
        """Residual gas and humidity enter the air-excess ratio of the main charge."""
        c = methanol_cycle
        case = write_case(tmp_path, c)
        text = (case / "case.toml").read_text(encoding="utf-8")
        (case / "case.toml").write_text(text.replace(
            "[trace]\n", "residual_mass_fraction = 0.2\nintake_humidity_kg_per_kg = 0.02\n[trace]\n"), encoding="utf-8")
        loaded = load_case(case)
        overall, result = loaded.case.operating_point.lambda_air, analyze_case_pre_chamber(loaded)
        assert overall is not None and result.main_chamber_lambda is not None
        expected = main_charge_lambda(overall, c.trapped, METHANOL, WET_METHANOL,
                                      burned_gas_mass_fraction=0.2, humidity_kg_per_kg=0.02)
        assert result.main_chamber_lambda[0] == pytest.approx(expected, rel=1e-6)

    def test_offset_window_ends_before_the_injection(self, tmp_path: Path, methanol_cycle: Forward) -> None:
        """A window before the injection finds the offset; one after it is far off and therefore refused."""
        c = methanol_cycle
        loaded = load_case(write_case(tmp_path, c, offset_pa=3000.0))
        assert estimate_case_pressure_offset(loaded, (-139.0, -120.0)).offset_pa == pytest.approx(3000.0, abs=150.0)
        with pytest.raises(ValueError, match="must end before the injection"):
            estimate_case_pressure_offset(loaded, (-55.0, -25.0))
        after = estimate_pressure_offset(c.theta, c.p_pc, c.p_mc, c.v_mc, CHAMBER, rpm=RPM, trapped_mass_kg=c.trapped,
                                         mixture=make_reactant_mixture(METHANOL, 2.95), window_deg=(-55.0, -25.0))
        assert abs(after.offset_pa) > 2000.0

    @pytest.mark.parametrize(("changes", "text"), [
        ({"mass_kg": ""}, "missing key.*mass_kg"),
        ({"fuel": ""}, "missing key.*fuel"),
        ({"mass_kg": "-1.0"}, "mass injected"),
        ({"mass_kg": '"much"'}, "must be a number"),
        ({"end_deg": "-60.0"}, "unknown key"),
        ({"start_deg": "-150.0"}, "inside the trace"),
        ({"lambda_air": ""}, "needs operating_point.lambda_air"),
    ])
    def test_rejected(self, tmp_path: Path, methanol_cycle: Forward, changes, text) -> None:
        with pytest.raises(CaseFileError, match=text):
            load_case(write_case(tmp_path, methanol_cycle, **changes))

    def test_trapped_mass_from_flows(self, tmp_path: Path, methanol_cycle: Forward) -> None:
        """One fuel for both volumes is counted as one mass; two fuels need a stated trapped mass."""
        flows = {"trapped_mass_kg": '"from_flows"', "fuel_mass_per_cycle_kg": "6.0e-5", "residual_mass_fraction": "0.0"}
        case = write_case(tmp_path / "one", methanol_cycle)
        text = (case / "case.toml").read_text(encoding="utf-8")
        line = f"trapped_mass_kg = {methanol_cycle.trapped!r}"
        assert line in text
        text = text.replace(line, "\n".join(f"{k} = {v}" for k, v in flows.items()))
        (case / "case.toml").write_text(text, encoding="utf-8")
        assert load_case(case).case.operating_point.trapped_mass_kg == pytest.approx(6.0e-5 * (1.0 + 2.8691 * METHANOL.stoichiometric_afr), rel=1e-2)
        head, tail = text.split("[pre_chamber.injection]")
        (case / "case.toml").write_text(head + "[pre_chamber.injection]" + tail.replace(tail.split("\n")[1], 'fuel = "hydrogen"'), encoding="utf-8")
        with pytest.raises(CaseFileError, match="one fuel for both volumes"):
            load_case(case)

    def test_frozen_composition_is_refused(self, tmp_path: Path, methanol_cycle: Forward) -> None:
        with pytest.raises(ValueError, match="variable_composition=True"):
            analyze_case_pre_chamber(load_case(write_case(tmp_path, methanol_cycle)), variable_composition=False)


@pytest.mark.strict_audit
class TestMeasuredPreChamber:
    """RWTH engine with a methanol jet, Burkardt et al. (2025), doi:10.17632/vhkfgzmp4n.1 (mean of 200 cycles, every 0.5 deg)."""

    def test_heat_release_and_fuel_energy(self) -> None:
        """With one charge the pre-chamber would release more than its fuel energy at ignition; with its own fuel about 70 %."""
        traces = np.genfromtxt(Path(__file__).parent / "data/open_engines/rwth_energy/pressure.csv", delimiter=",", names=True,
                               deletechars="", replace_space=" ")
        theta = traces["Crank Angle [deg]"]
        part = (theta >= -180.0) & (theta <= 130.0)
        theta, main, pre = theta[part], *(1e5 * traces[f"methanol_12 {n} [bar]"][part] for n in ("main", "pre-chamber"))
        volume, mass, lam = ENGINE.evaluate(theta).volume_m3 - CHAMBER.volume_m3, 1.31e-3, 2.9022
        fuelling = PreChamberFuelling(METHANOL, 1.1716e-6, -138.0183, 78.0183, 363.0, 1.1e6)
        main_lambda = main_charge_lambda(lam, mass, METHANOL, fuelling)
        i, j = (int(np.searchsorted(theta, a)) for a in (-19.0, -5.0))
        ratio = []
        for value, own in ((main_lambda, True), (lam, False)):
            unburned, burned = make_reactant_mixture(METHANOL, value), make_product_mixture(METHANOL, value)
            if own:
                r = analyze_fuelled_pre_chamber(theta, pre, main, volume, CHAMBER, fuelling, rpm=RPM, main_unburned=unburned,
                                                main_burned=burned, main_fuel=METHANOL, main_lambda_air=value, trapped_mass_kg=mass)
                assert r.pre_chamber_lambda is not None and r.pre_chamber_fuel_fraction is not None
                assert 1.45 < r.pre_chamber_lambda[i] < 1.75  # 1.71 was calculated by the authors
                extra = float(r.pre_chamber_fuel_fraction[i])
            else:
                r = analyze_pre_chamber(theta, pre, main, volume, CHAMBER, rpm=RPM, mixture_pc=unburned, mixture_mc=unburned,
                                        burned_mixture=burned, trapped_mass_kg=mass)
                extra = 0.0
            fuel = r.pre_chamber_mass_kg[i] * ((1.0 - extra) / (1.0 + value * METHANOL.stoichiometric_afr) + extra)
            ratio.append(total(theta[:j + 1], r.dq_pc_gross_j_per_deg[:j + 1]) / (fuel * METHANOL.lhv_j_per_kg))
        assert 0.6 < ratio[0] < 0.8 and ratio[1] > 1.1
