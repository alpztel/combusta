"""Five more measured engines, pegging of a single trace, and a heat release that contradicts the fuel energy.

The data are excerpts of open data sets (CC BY 4.0, see ``data/open_engines/README.md``).
"""

from __future__ import annotations

from dataclasses import replace
import importlib.util
from pathlib import Path
import shutil
from types import ModuleType

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import trapezoid

from combusta import (
    HYDROGEN,
    ISO_OCTANE,
    METHANE,
    CycleTrace,
    EngineCase,
    Fuel,
    MultiCycleTrace,
    OperatingPoint,
    PeggingSettings,
    SliderCrankGeometry,
    blend_fuels,
    compute_cycle_metrics,
    compute_imep,
    estimate_compression,
    load_case,
    manufactured_cycle,
    peg_polytropic,
    peg_single_trace,
    verify_tdc_phasing,
    write_comparison_report,
)
from combusta.compare import PLAUSIBLE_RELEASED_FRACTION
from combusta.exceptions import CaseFileError, PhysicalBoundsError, TDCPhaseError
from combusta.io.trace_csv import parse_trace_csv

DATA = Path(__file__).parent / "data" / "open_engines"
DIESEL = SliderCrankGeometry(bore_m=0.106, stroke_m=0.127, conrod_m=0.203, compression_ratio=17.0)
FUEL_NOTE = "of the fuel energy"


@pytest.fixture(scope="module")
def data() -> tuple[pd.DataFrame, pd.DataFrame]:
    folder = DATA / "colorado_diesel"
    return pd.read_csv(folder / "pressure.csv"), pd.read_csv(folder / "published.csv").set_index("load_pct")


@pytest.fixture(scope="module")
def trace() -> tuple[np.ndarray, np.ndarray]:
    table = pd.read_csv(DATA / "mishra_motored" / "pressure.csv")
    return table["Crank Angle [deg]"].to_numpy(), table["Pressure [kPa]"].to_numpy() * 1e3


def _example(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / "examples" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def marine() -> ModuleType:
    return _example("marine_gas_engine")


@pytest.fixture(scope="module")
def gas_engine(marine) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    points, traces = pd.read_csv(marine.EXCERPT / "points.csv", index_col="point"), pd.read_csv(marine.EXCERPT / "pressure.csv", index_col=0)
    return points, traces, marine.balance_table(points, traces).set_index("point")


@pytest.fixture(scope="module")
def case() -> EngineCase:
    geometry = SliderCrankGeometry(bore_m=0.085, stroke_m=0.09, conrod_m=0.15, compression_ratio=12.0)
    return manufactured_cycle("exact", geometry, HYDROGEN, lambda_air=2.0, rpm=1500.0).case


def _imep(theta: np.ndarray, pressure: np.ndarray, geometry: SliderCrankGeometry) -> tuple[float, float]:
    result = compute_imep(theta, pressure, geometry.evaluate(theta).volume_m3, displaced_volume_m3=geometry.displaced_volume_m3)
    return result.imep_gross_pa, result.imep_net_pa


@pytest.mark.strict_audit
class TestMarineGasEngine:
    """Kiouranakis et al. (2025, 2026): lean natural gas, 26 points at 1500 rev/min in four sweeps."""

    def test_published_excess_air_and_combustion_efficiency(self, gas_engine) -> None:
        """Both follow from the exhaust gas and the composition of the gas; the efficiencies are from the text of the article."""
        table = gas_engine[2]
        assert len(table) == 26
        assert table["lambda"].to_numpy() == pytest.approx(table["published lambda"].to_numpy(), abs=0.02)
        published = {"ST_26": 97.14, "ST_17": 97.62, "Tac_125": 97.1, "Tac_90": 97.56, "Lambda_120": 100.0 - 6.57, "Lambda_85": 100.0 - 1.30}
        for point, value in published.items():
            assert table.loc[point, "combustion efficiency [%]"] == pytest.approx(value, abs=0.5)

    def test_oxygen_and_carbon_dioxide_agree(self, marine, gas_engine) -> None:
        """λ from O2 predicts the CO2 of the dry exhaust gas, which is measured separately.

        Both formulas hold for complete combustion, so the two leanest points, with 5 and 6 % of the fuel unburned, are left out.
        """
        points = gas_engine[0][(gas_engine[2]["combustion efficiency [%]"] > 96.0).to_numpy()]
        assert len(points) == 24
        lam = points["O2 [%]"].map(lambda o2: marine.excess_air(o2 / 100.0))
        dry = marine.CO2_YIELD + marine.GAS["N2"] + (lam * (1.0 + marine.N2_PER_O2) - 1.0) * marine.O2_DEMAND
        assert (100.0 * marine.CO2_YIELD / dry).to_numpy() == pytest.approx(points["CO2 [%]"].to_numpy(), abs=0.12)

    def test_energy_balance(self, gas_engine) -> None:
        """Closes within the standard uncertainty at every point; the factor needed falls with load, as the published one does."""
        table = gas_engine[2]
        assert (table["not explained [%]"].abs() < table["standard uncertainty [%]"]).all()
        assert np.sqrt((table["not explained [%]"] ** 2).mean()) < 1.3
        for column in ("wall-loss factor that closes", "published Woschni factor"):
            assert table.loc[["Load_100", "Load_200", "Load_300", "Load_400", "Load_432"], column].is_monotonic_decreasing

    def test_error_of_the_gas_flow_changes_the_charge(self, marine, gas_engine) -> None:
        """The charge mass is proportional to the gas flow: 3 % more gas is 3 % more fuel energy and 3 % more charge."""
        points, traces, _ = gas_engine
        theta, pressure = traces.index.to_numpy(dtype=np.float64), traces["Load_200"].to_numpy(dtype=np.float64) * 1e5
        nominal, more, heavier = (marine.balance(points.loc["Load_200"], theta, pressure, None, **v)["released"]
                                  for v in ({}, {"fuel": 1.03}, {"mass": 1.03}))
        assert heavier < 0.998 * nominal
        assert more == pytest.approx(heavier / 1.03, rel=1e-9)

    def test_flows_disagree(self, gas_engine) -> None:
        """The air meter reads more air than gas flow and exhaust gas give; the documentation states this caveat."""
        assert gas_engine[2]["measured air / air from gas flow and O2"].between(1.04, 1.15).all()

    def test_published_pressure_level_needs_the_wrong_rod(self, marine, gas_engine) -> None:
        """Repeating the published pegging changes nothing with the rod of 816 mm, but does with the corrected 380 mm."""
        table = marine.rod_table(*gas_engine[:2])
        assert table["offset [kPa], 816 mm"].abs().max() < 1.1
        assert table["offset [kPa], 380 mm"].min() > 5.0
        assert (table["gross IMEP [bar], 816 mm"] / table["gross IMEP [bar], 380 mm"]).between(0.95, 0.96).all()


def _independent_release(row: pd.Series, theta: np.ndarray, pressure: np.ndarray, geometry: SliderCrankGeometry) -> tuple[float, float]:
    """Heat release and Hohenberg loss between spark and 110 deg ATDC as fractions of the fuel energy.

    First Law between two states with the internal energies of the gas species, without the gas model of Combusta.
    Shomate coefficients: NIST Chemistry WebBook, valid in the range of the two states (795 to 1125 K).
    """
    shomate = {"N2": (19.50583, 19.88705, -8.598535, 1.369784, 0.527601, -4.935202, 0.0),
               "O2": (30.03235, 8.772972, -3.988133, 0.788313, -0.741599, -11.32468, 0.0),
               "H2": (33.066178, -11.363417, 11.432816, -2.772874, -0.158558, -9.980797, 0.0),
               "H2O": (30.092, 6.832514, 6.793435, -2.53448, 0.082139, -250.881, -241.8264)}
    gas = 8.314462618

    def internal_energy(moles: dict[str, float], temperature: float) -> float:
        t, total = temperature / 1000.0, 0.0
        for name, n in moles.items():
            a, b, c, d, e, f, h = shomate[name]
            total += n * (1000.0 * (a * t + b * t**2 / 2 + c * t**3 / 3 + d * t**4 / 4 - e / t + f - h) - gas * temperature)
        return total

    cycles = row["speed [rpm]"] * 30.0
    fuel, air = row["fuel flow [kg/h]"] / cycles / 2.016e-3, row["air flow [kg/h]"] / cycles / 28.85e-3
    fresh = {"H2": fuel, "O2": air / 4.773, "N2": air * 3.773 / 4.773, "H2O": 0.0}
    burned = {"H2": 0.0, "O2": fresh["O2"] - fuel / 2.0, "N2": fresh["N2"], "H2O": fuel}
    before = {k: fresh[k] + 0.03 * burned[k] for k in fresh}  # 3 % residual gas
    after = {k: 1.03 * burned[k] for k in fresh}
    volume = geometry.evaluate(theta).volume_m3
    first, last = np.searchsorted(theta, [-row["spark timing [deg BTDC]"], 110.0])
    part = slice(first, last + 1)
    p, v = pressure[part], volume[part]
    moles = np.interp(theta[part], [row["CA10 [deg]"], row["CA90 [deg]"]], [sum(before.values()), sum(after.values())])
    temperature = p * v / (moles * gas)
    area = 4.0 * v / geometry.bore_m + 2.0 * np.pi / 4.0 * geometry.bore_m**2
    film = 130.0 * v**-0.06 * (p / 1e5) ** 0.8 * temperature**-0.4 * (2.0 * geometry.stroke_m * row["speed [rpm]"] / 60.0 + 1.4) ** 0.8
    loss = trapezoid(film * area * (temperature - row["wall temperature [degC]"] - 273.15), theta[part]) / (6.0 * row["speed [rpm]"])
    change = internal_energy(after, temperature[-1]) - internal_energy(before, temperature[0]) + trapezoid(p, v)
    energy = fuel * 241826.0
    return float(change / energy), float(loss / energy)


@pytest.fixture(scope="module")
def hydrogen_engine() -> tuple[ModuleType, pd.DataFrame, pd.DataFrame]:
    module = _example("hydrogen_engine")
    return module, pd.read_csv(module.EXCERPT / "points.csv", index_col="point"), pd.read_csv(module.EXCERPT / "pressure.csv", index_col=0)


@pytest.mark.strict_audit
class TestHeavyDutyHydrogenEngine:
    """Panesar (2026): direct injection of hydrogen, 1800 rev/min; two points with pressure, six with flows."""

    def test_published_imep(self, hydrogen_engine) -> None:
        module, points, traces = hydrogen_engine
        table = module.balance_table(points, traces)
        assert table["gross IMEP [bar]"].to_numpy() == pytest.approx(table["published IMEP [bar]"].to_numpy(), rel=0.005)

    def test_more_heat_than_the_fuel_contains(self, hydrogen_engine) -> None:
        """The documentation states that the balance does not close; an independent First Law gives the same."""
        module, points, traces = hydrogen_engine
        table = module.balance_table(points, traces).set_index("point")
        assert table["heat release, Hohenberg [%]"].between(108.0, 112.0).all()
        for name in traces:
            released, loss = _independent_release(points.loc[name], traces.index.to_numpy(), traces[name].to_numpy() * 1e5, module.GEOMETRY)
            assert 100.0 * released == pytest.approx(table.loc[name, "heat release, no wall loss [%]"], abs=1.0)
            assert 100.0 * (released + loss) == pytest.approx(table.loc[name, "heat release, Hohenberg [%]"], abs=1.0)

    def test_flows_and_exhaust_gas_disagree(self, hydrogen_engine) -> None:
        module, points, _ = hydrogen_engine
        table = module.flow_table(points)
        assert table["fuel flow that would agree / measured"].between(1.04, 1.16).all()
        # λ = 2: 0.5 mol O2 is left per mol of hydrogen in 4.773 - 0.5 mol of dry exhaust gas.
        assert module.excess_air(0.5 / 4.273) == pytest.approx(2.0, rel=1e-9)

    def test_gas_without_species_is_named(self, hydrogen_engine) -> None:
        """Hydrogen defined by hand without its gas species loses several percent of the heat release; the notes say so."""
        module, points, traces = hydrogen_engine
        name = traces.columns[0]
        row, theta, pressure = points.loc[name], traces.index.to_numpy(), traces[name].to_numpy() * 1e5
        bare = Fuel("own hydrogen", 0.0, 2.0, HYDROGEN.lhv_j_per_kg)
        fuel, air = row["fuel flow [kg/h]"], row["air flow [kg/h]"]
        cases = [EngineCase(name="H2", source="test_bench", geometry=module.GEOMETRY, trace=CycleTrace(theta, pressure), operating_point=OperatingPoint(
            rpm=1800.0, fuel=f, lambda_air=3.0, trapped_mass_kg=(fuel + air) / 54000.0, fuel_mass_per_cycle_kg=fuel / 54000.0)) for f in (HYDROGEN, bare)]
        known, unknown = (compute_cycle_metrics(case, combustion_window_deg=(-11.5, 110.0)) for case in cases)
        assert 0.03 < known.values["heat_release_fraction"] - unknown.values["heat_release_fraction"] < 0.05
        assert not any("vapor_species" in note for note in known.notes)
        assert any("No vapor_species is set for own hydrogen" in note for note in unknown.notes)
        assert ISO_OCTANE.gases_without_species == METHANE.gases_without_species == ()
        assert blend_fuels([(METHANE, 0.9), (Fuel("ethane", 2.0, 6.0, 47.5e6), 0.1)], "mole").gases_without_species == ("ethane",)


@pytest.mark.strict_audit
class TestSixCylinderDiesel:
    """Wan Mansor et al. (2020), 1800 rev/min, 12 to 100 % load; mean of three tests and six cylinders."""

    def test_published_imep_is_proportional(self, data) -> None:
        """The published IMEP is 2.3 to 2.7 % lower at every load, although the load changes by a factor of 5.6."""
        traces, published = data
        theta = traces["Crank Angle [deg]"].to_numpy()
        ratio = [_imep(theta, traces[f"{load} % [kPa]"].to_numpy(), DIESEL)[0] / row["imep_kpa"] for load, row in published.iterrows()]
        assert 1.022 < min(ratio) and max(ratio) < 1.028

    def test_energy_balance_at_every_load(self, data) -> None:
        """Fuel flow and λ were measured apart from the pressure; the uncalibrated correlation leaves 3 to 6 % open."""
        traces, published = data
        full = load_case(DATA / "colorado_diesel").case
        settings = PeggingSettings("polytropic", window_deg=(-100.0, -30.0), polytropic_exponent=1.35)
        open_fraction, bare = [], []
        for load, row in published.iterrows():
            fuel = row["fuel_kg_per_h"] / 6.0 / 54000.0
            op = full.operating_point
            pegged = peg_single_trace(traces["Crank Angle [deg]"], traces[f"{load} % [kPa]"] * 1e3, settings, DIESEL)
            case = replace(full, trace=pegged.trace, operating_point=replace(
                op, lambda_air=row["lambda_air"], fuel_mass_per_cycle_kg=fuel, ignition_timing_deg=row["injection_deg_atdc"],
                trapped_mass_kg=1.03 * fuel * (1.0 + row["lambda_air"] * op.fuel.stoichiometric_afr)))
            metrics = compute_cycle_metrics(case, combustion_window_deg=(row["injection_deg_atdc"], 125.0))
            assert not any(FUEL_NOTE in note for note in metrics.notes)
            open_fraction.append(row["combustion_efficiency"] - metrics.values["heat_release_fraction"])
            no_loss = compute_cycle_metrics(replace(case, wall_heat_transfer=None), combustion_window_deg=(row["injection_deg_atdc"], 125.0))
            bare.append(row["combustion_efficiency"] - no_loss.values["heat_release_fraction"])
        assert all(0.025 < f < 0.065 for f in open_fraction)
        assert all(0.10 < f < 0.19 for f in bare)

    def test_case_file_with_pegging(self, tmp_path: Path) -> None:
        """A published mean trace without a reference level can be pegged in the case file."""
        loaded = load_case(DATA / "colorado_diesel")
        assert loaded.pegging is None  # no single cycles
        assert float(loaded.case.metadata["pegging_offset_pa"]) == pytest.approx(183.7e3, abs=200.0)
        folder = shutil.copytree(DATA / "colorado_diesel", tmp_path / "high load")
        text = (folder / "case.toml").read_text(encoding="utf-8")
        (folder / "case.toml").write_text(text.replace("full load", "75 % load").replace("100 % [kPa]", "75 % [kPa]"), encoding="utf-8")
        report = write_comparison_report([DATA / "colorado_diesel", folder], tmp_path / "report", figure=False)
        assert "Six-cylinder diesel, full load: the pressure level was set by pegging (polytropic" in report.markdown
        assert "offset +183.7 kPa" in report.markdown


@pytest.mark.strict_audit
class TestPreChamberEngine:
    """Santos et al. (2019), 2250 rev/min. Rod and stroke are not stated; 137 and 81.4 mm reproduce the published IMEP."""

    GEOMETRY = SliderCrankGeometry(bore_m=0.079, stroke_m=0.0814, conrod_m=0.137, compression_ratio=11.0)

    def _difference(self, point: str) -> tuple[float, float]:
        folder = DATA / "ufmg_prechamber"
        traces, published = pd.read_csv(folder / "pressure.csv"), pd.read_csv(folder / "published.csv").set_index("point")
        gross, net = _imep(traces["Crank Angle [deg]"].to_numpy(), traces[f"{point} [bar]"].to_numpy(), self.GEOMETRY)
        stated = published[["imep_compression_expansion_bar", "imep_net_bar"]].to_numpy(dtype=float)[published.index.get_loc(point)]
        return gross - float(stated[0]), net - float(stated[1])

    @pytest.mark.parametrize("point", ["Original 7 bar 1", "Homogeneous 5 bar 1", "Stratified 4 bar 1"])
    def test_imep(self, point: str) -> None:
        assert self._difference(point) == pytest.approx((0.003, 0.003), abs=5e-4)

    def test_published_values_of_another_trace(self) -> None:
        """At three of the 27 points, all at 5 bar without pre-chamber, table and trace do not belong together."""
        gross, net = self._difference("Original 5 bar 2")
        assert gross == pytest.approx(0.233, abs=0.002) and net == pytest.approx(0.071, abs=0.002)


@pytest.mark.strict_audit
class TestMotoredDiesel:
    """Mishra (2019), mean of ten motored cycles, 1500 rev/min, stated compression ratio 16."""

    GEOMETRY = SliderCrankGeometry(bore_m=0.102, stroke_m=0.116, conrod_m=0.230, compression_ratio=16.0)

    def test_peak_after_tdc_is_rejected(self, trace) -> None:
        """Heat loss and blow-by move the peak of a motored cycle before TDC, never after it."""
        with pytest.raises(TDCPhaseError):
            verify_tdc_phasing(*trace)
        with pytest.warns(UserWarning):
            result = verify_tdc_phasing(*trace, raise_on_error=False)
        assert result.theta_pmax_deg == pytest.approx(0.84, abs=0.05)

    def test_estimated_ratio_lies_below_the_stated_one(self, trace) -> None:
        """5 to 13 % below, as the bias of the polytropic model predicts (docs/theory.md, Section 16)."""
        theta, pressure = trace
        ratios = [estimate_compression(theta, pressure, self.GEOMETRY, window_deg=w).compression_ratio
                  for w in ((-100.0, -30.0), (-100.0, -15.0), (-80.0, -20.0))]
        assert 13.8 < min(ratios) and max(ratios) < 15.4


class TestPeggingOfOneTrace:
    """`peg_single_trace` against the pegging of single cycles, on manufactured cycles."""

    @pytest.mark.parametrize("settings", [
        PeggingSettings("reference_pressure", reference_pressure_pa=1.0e5, reference_angle_deg=-120.0),
        PeggingSettings("mean_pressure", reference_pressure_pa=1.3e5, window_deg=(-120.0, -90.0)),
        PeggingSettings("polytropic", window_deg=(-100.0, -40.0), polytropic_exponent=1.36),
    ])
    def test_mean_trace_equals_mean_of_pegged_cycles(self, case, settings: PeggingSettings) -> None:
        theta = case.trace.crank_angle_deg
        cycles = np.vstack([f * case.trace.pressure_pa - o for f, o in ((0.97, 3.0e5), (1.0, 1.0e5), (1.02, -2.0e4))])
        volume = case.geometry.evaluate(theta).volume_m3
        expected = settings.apply(MultiCycleTrace(theta, cycles), volume)
        single = peg_single_trace(theta, cycles.mean(axis=0), settings, case.geometry)
        np.testing.assert_allclose(single.trace.pressure_pa, expected.trace.mean_pressure(), rtol=1e-10)
        assert single.offset_pa == pytest.approx(expected.offsets_pa.mean(), rel=1e-10)
        assert single.polytropic_exponent == settings.polytropic_exponent

    def test_estimated_exponent(self, case) -> None:
        theta, pressure = case.trace.crank_angle_deg, case.trace.pressure_pa - 2.0e5
        settings = PeggingSettings("polytropic", window_deg=(-100.0, -40.0), polytropic_exponent="estimate")
        both = peg_polytropic(MultiCycleTrace(theta, np.vstack([pressure, pressure])), case.geometry.evaluate(theta).volume_m3,
                              window_deg=(-100.0, -40.0), polytropic_exponent=None)
        single = peg_single_trace(theta, pressure, settings, case.geometry)
        assert both.polytropic_exponents is not None
        assert single.polytropic_exponent == both.polytropic_exponents[0]
        assert single.offset_pa == both.offsets_pa[0]

    def test_wrong_input(self, case) -> None:
        theta, pressure = case.trace.crank_angle_deg, case.trace.pressure_pa
        with pytest.raises(PhysicalBoundsError, match="pegged pressure"):
            peg_single_trace(theta, pressure - 9.0e5, PeggingSettings("none"), case.geometry)
        with pytest.raises(ValueError, match="one-dimensional"):
            peg_single_trace(theta, np.vstack([pressure, pressure]), PeggingSettings("none"), case.geometry)

    def test_message_for_a_pressure_without_reference(self, case) -> None:
        with pytest.raises(PhysicalBoundsError, match=r"strictly positive; the smallest value is -.* peg_single_trace"):
            CycleTrace(case.trace.crank_angle_deg, case.trace.pressure_pa - 3.0e5)

    def test_case_file(self, tmp_path: Path) -> None:
        """A negative pressure is read if [pegging] is given, and rejected with a hint otherwise."""
        folder = shutil.copytree(DATA / "colorado_diesel", tmp_path / "case")
        table = pd.read_csv(folder / "pressure.csv")
        table["100 % [kPa]"] -= 60.0
        table.to_csv(folder / "pressure.csv", index=False)
        case = load_case(folder).case
        reference = load_case(DATA / "colorado_diesel").case
        np.testing.assert_allclose(case.trace.pressure_pa, reference.trace.pressure_pa, rtol=1e-6)
        text = (folder / "case.toml").read_text(encoding="utf-8")
        (folder / "case.toml").write_text(text.split("\n[pegging]")[0], encoding="utf-8")
        with pytest.raises(PhysicalBoundsError, match=r"\[pegging\]"):
            load_case(folder)
        (folder / "case.toml").write_text(text.replace('format = "csv"', 'format = "forte_thermo"'), encoding="utf-8")
        with pytest.raises(CaseFileError, match=r"\[pegging\] needs trace format"):
            load_case(folder)

    def test_reader_keeps_the_check(self, tmp_path: Path) -> None:
        path = tmp_path / "trace.csv"
        path.write_text("Crank Angle [deg],Pressure [bar]\n" + "\n".join(f"{i},{i - 2}" for i in range(6)), encoding="utf-8")
        with pytest.raises(PhysicalBoundsError):
            parse_trace_csv(path)
        assert parse_trace_csv(path, absolute_pressure=False).pressure_pa[0] == -2.0e5


class TestHeatReleaseAgainstFuelEnergy:
    """The note about a heat release that does not fit the fuel mass, on a manufactured cycle that closes exactly."""

    @staticmethod
    def _notes(case: EngineCase, factor: float) -> list[str]:
        op = case.operating_point
        assert op.fuel_mass_per_cycle_kg is not None
        # The trapped mass stays, so only the fuel energy of the balance changes.
        changed = replace(case, operating_point=replace(op, fuel_mass_per_cycle_kg=op.fuel_mass_per_cycle_kg * factor))
        return [n for n in compute_cycle_metrics(changed).notes if FUEL_NOTE in n]

    def test_limits(self, case) -> None:
        low, high = PLAUSIBLE_RELEASED_FRACTION
        assert self._notes(case, 1.0) == []
        assert self._notes(case, 1.0 / (high - 0.01)) == []
        assert "more than the fuel contains" in self._notes(case, 1.0 / (high + 0.01))[0]
        assert self._notes(case, 1.0 / (low + 0.01)) == []

    def test_missing_heat_is_only_reported_with_a_wall_loss(self, case) -> None:
        low = 1.0 / (PLAUSIBLE_RELEASED_FRACTION[0] - 0.05)
        no_loss = replace(case, trace=replace(case.trace, wall_heat_loss_j_per_deg=None))
        assert self._notes(no_loss, low) == []
        loss = replace(case, trace=replace(case.trace, wall_heat_loss_j_per_deg=np.zeros_like(case.trace.pressure_pa)))
        assert "although a wall heat loss is included" in self._notes(loss, low)[0]
