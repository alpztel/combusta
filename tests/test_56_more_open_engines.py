"""Three more measured engines, pegging of a single trace, and a heat release that contradicts the fuel energy.

The data are excerpts of open data sets (CC BY 4.0, see ``data/open_engines/README.md``).
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import pytest

from combusta import (
    HYDROGEN,
    CycleTrace,
    EngineCase,
    MultiCycleTrace,
    PeggingSettings,
    SliderCrankGeometry,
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


@pytest.fixture(scope="module")
def case() -> EngineCase:
    geometry = SliderCrankGeometry(bore_m=0.085, stroke_m=0.09, conrod_m=0.15, compression_ratio=12.0)
    return manufactured_cycle("exact", geometry, HYDROGEN, lambda_air=2.0, rpm=1500.0).case


def _imep(theta: np.ndarray, pressure: np.ndarray, geometry: SliderCrankGeometry) -> tuple[float, float]:
    result = compute_imep(theta, pressure, geometry.evaluate(theta).volume_m3, displaced_volume_m3=geometry.displaced_volume_m3)
    return result.imep_gross_pa, result.imep_net_pa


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
