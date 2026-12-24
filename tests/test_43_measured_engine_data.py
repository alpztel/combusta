"""Excerpts of measured engine data against their published evaluations (issue #11).

The data are excerpts of three open data sets (CC BY 4.0, see ``data/open_engines/README.md``);
``examples/open_engine_data.py`` makes the comparison on the complete sets. The published values
come from the same pressure traces, so these tests check the analysis, not the measurement.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from combusta import (
    HYDROGEN,
    CycleTrace,
    EngineCase,
    OperatingPoint,
    SliderCrankGeometry,
    WallHeatTransfer,
    analyze_cycles,
    compute_cycle_metrics,
    cycle_statistics,
    load_case,
    write_multicycle_report,
)

DATA = Path(__file__).parent / "data" / "open_engines"


@pytest.fixture(scope="module")
def hydrogen() -> tuple[pd.DataFrame, pd.DataFrame]:
    folder = DATA / "rwth_hydrogen"
    return pd.read_csv(folder / "pressure.csv"), pd.read_csv(folder / "published.csv").set_index("MP")


def _hydrogen_metrics(data, model: WallHeatTransfer | None = None) -> dict[int, tuple[dict[str, float], pd.Series]]:
    traces, published = data
    out = {}
    for mp, row in published.iterrows():
        per_hour = row["Speed_mean_rpm"] / 2.0 * 60.0
        fuel, air = row["H2_mass_flow_mean_kg_h"] / per_hour, row["Air_mass_flow_mean_kg_h"] / per_hour
        case = EngineCase(
            name=f"MP{mp}", source="test_bench", wall_heat_transfer=model,
            geometry=SliderCrankGeometry(bore_m=0.0719, stroke_m=0.082, conrod_m=0.137, compression_ratio=11.4),
            operating_point=OperatingPoint(
                rpm=row["Speed_mean_rpm"], fuel=HYDROGEN, lambda_air=row["Lambda_Spindt_mean_ratio"],
                trapped_mass_kg=air + fuel, fuel_mass_per_cycle_kg=fuel, wall_temperature_k=450.0,
                intake_valve_closing_deg=-140.0, exhaust_valve_opening_deg=130.0),
            trace=CycleTrace(traces["Crank Angle [deg]"].to_numpy(), traces[f"MP{mp} [bar]"].to_numpy() * 1e5))
        window = (-row["Spark_advance_mean_degBTDC"] - 2.0, 100.0)
        out[int(str(mp))] = dict(compute_cycle_metrics(case, combustion_window_deg=window).values), row
    return out


@pytest.mark.strict_audit
class TestHydrogenEngine:
    """RWTH Aachen, hydrogen port injection, 5 to 12 bar, lambda 1.0 to 2.4; mean cycles."""

    def test_imep(self, hydrogen) -> None:
        for mp, (values, row) in _hydrogen_metrics(hydrogen).items():
            assert values["imep_gross"] / 1e5 == pytest.approx(row["IMEP_gross_mean_bar"], rel=2e-3), mp
            assert values["imep_net"] / 1e5 == pytest.approx(row["IMEP_net_mean_bar"], rel=2e-3), mp

    def test_angles(self, hydrogen) -> None:
        """The published CA50 lies between the results without and with a wall heat-loss correlation."""
        without, loss = (_hydrogen_metrics(hydrogen, m) for m in (None, WallHeatTransfer("hohenberg")))
        for mp, (values, row) in without.items():
            assert values["theta_p_max"] == pytest.approx(row["CA_peak_of_mean_pressure_mean_degCA_aTDC"], abs=0.1), mp
            assert values["ca10"] == pytest.approx(row["POST_CA10_mean_degCA_aTDC"], abs=0.3), mp
            assert values["ca50"] < row["POST_CA50_mean_degCA_aTDC"] < loss[mp][0]["ca50"], mp
            assert loss[mp][0]["ca50"] - values["ca50"] < 2.5, mp


@pytest.mark.strict_audit
class TestOpticalEngine:
    """AVL 5402, methane: motored and fired single cycles in one recording."""

    @pytest.fixture(scope="class")
    @classmethod
    def result(cls):
        loaded = load_case(DATA / "avl_optical")
        assert loaded.pegging is not None
        published = pd.read_csv(DATA / "avl_optical" / "published.csv")
        assert tuple(published["cycle"]) == loaded.pegging.trace.cycle_numbers
        return (analyze_cycles(loaded.case, loaded.pegging.trace, misfire_fraction=0.1, partial_burn_fraction=0.7,
                               combustion_window_deg=(-30.0, 90.0)), published["imep_net_bar"].to_numpy())

    def test_net_imep_of_every_cycle(self, result) -> None:
        analysis, published = result
        np.testing.assert_allclose(analysis.values["imep_net"] / 1e5, published, atol=0.01)

    def test_cov_of_the_fired_cycles(self, result) -> None:
        analysis, published = result
        fired = published > 0.0
        own = cycle_statistics("imep_net", analysis.values["imep_net"][fired]).cov
        assert own == pytest.approx(cycle_statistics("imep_net", published[fired]).cov, abs=5e-4)

    def test_change_from_motored_to_fired_is_not_scatter(self, result, tmp_path) -> None:
        """The six motored and ten fired cycles hold little more information than two operating points."""
        analysis, published = result
        mixed = analysis.statistics["imep_net"]
        assert mixed.n_effective < 5.0 and mixed.u_mean > 2.0 * mixed.u_mean_type_a
        fired = cycle_statistics("imep_net", analysis.values["imep_net"][published > 0.0])
        assert fired.u_mean == pytest.approx(fired.u_mean_type_a, rel=0.2)
        report = write_multicycle_report(DATA / "avl_optical", tmp_path, figure=False, combustion_window_deg=(-30.0, 90.0))
        assert any("effective cycles" in w and "Net IMEP" in w for w in report.warnings)
        # The excerpt holds cycles 1 to 6 and 92 to 101.
        assert any("not stationary" in w and "bar from cycle 92 on" in w for w in report.warnings)

    def test_motored_cycles_are_misfires(self, result) -> None:
        analysis, published = result
        assert [c == "misfire" for c in analysis.classification] == list(published < 0.0)
        assert np.array_equal(np.isfinite(analysis.values["ca50"]), published > 0.0)


@pytest.mark.strict_audit
class TestDualFuelEngine:
    """CNR Naples, diesel and natural gas: early pilot injection with strong pressure oscillations."""

    def test_every_cycle_burns(self, tmp_path) -> None:
        report = write_multicycle_report(DATA / "cnr_dual_fuel", tmp_path, figure=False,
                                         combustion_window_deg=(-57.0, 90.0))
        assert report.result.statistics["ca50"].n == 14
        assert -15.0 < report.result.statistics["ca50"].mean < 10.0

    def test_maximum_pressure_rise(self) -> None:
        """The published value is the plain difference of neighbouring samples."""
        loaded = load_case(DATA / "cnr_dual_fuel")
        assert loaded.pegging is not None
        trace = loaded.pegging.trace
        published = pd.read_csv(DATA / "cnr_dual_fuel" / "published.csv")["max_pressure_rise_bar_per_deg"].to_numpy()
        plain = np.max(np.diff(trace.pressure_pa, axis=1) / np.diff(trace.crank_angle_deg), axis=1) / 1e5
        np.testing.assert_allclose(plain, published, atol=0.02)
        # The fourth-order derivative of Combusta is lower for steep, coarsely sampled oscillations.
        own = analyze_cycles(loaded.case, trace, combustion_window_deg=(-57.0, 90.0)).values["max_prr"].mean() / 1e5
        assert 0.85 * published.mean() < own <= published.mean()
