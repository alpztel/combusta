"""Wall heat loss of both volumes in the pre-chamber analysis (issue #79).

Verification by manufactured two-volume cycles that lose heat in both volumes: the forward
model conserves mass and absolute energy, the analysis returns both heat releases, and the
same analysis without the loss is too low by it. The reports are checked from the case file.
"""

from __future__ import annotations

from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import cumulative_trapezoid, trapezoid

from combusta import (
    HYDROGEN,
    PhysicalBoundsError,
    PreChamberResult,
    PreChamberWallLoss,
    SliderCrankGeometry,
    WallHeatTransfer,
    analyze_pre_chamber,
    make_product_mixture,
    make_reactant_mixture,
    manufactured_pre_chamber_cycle,
    pre_chamber_metrics,
    solve_wall_losses,
)
from combusta.casefile import CaseFileError, load_case
from combusta.prechamber import PreChamberGeometry
from combusta.report import analyze_case_pre_chamber, write_pre_chamber_report
from combusta.synthetic import ManufacturedPreChamberCycle, write_pre_chamber_case_directory
from tests import test_58_active_prechamber as active

GEOM = SliderCrankGeometry(bore_m=0.086, stroke_m=0.086, conrod_m=0.145, compression_ratio=12.0)
PC = PreChamberGeometry(volume_m3=1.0e-6, orifice_count=6, orifice_diameter_m=1.2e-3, discharge_coefficient=0.7)
UNBURNED, BURNED = make_reactant_mixture(HYDROGEN, 2.0), make_product_mixture(HYDROGEN, 2.0)
WOSCHNI, HOHENBERG = WallHeatTransfer("woschni", motored_exponent=1.36), WallHeatTransfer("hohenberg", multiplier=1.2)
T_WALL = 430.0
PC_LOSS = PreChamberWallLoss(0.2, 550.0)
RPM = 2000.0
CYCLES: dict[str, dict[str, Any]] = {
    "frozen, Woschni": {"wall_heat_transfer": WOSCHNI},
    "burned gas, Woschni": {"wall_heat_transfer": WOSCHNI, "composition": "burned_unburned",
                            "pc_energy_fraction": 0.01, "combustion_efficiency": 0.95},
    "burned gas, Hohenberg": {"wall_heat_transfer": HOHENBERG, "composition": "burned_unburned",
                              "pc_energy_fraction": 0.01, "combustion_efficiency": 0.95},
}


def _manufacture(**settings: Any) -> ManufacturedPreChamberCycle:
    values: dict[str, Any] = {"wall_temperature_k": T_WALL, "pre_chamber_wall_loss": PC_LOSS, **settings}
    return manufactured_pre_chamber_cycle(GEOM, PC, HYDROGEN, lambda_air=2.0, rpm=RPM, **values)


@pytest.fixture(scope="module", params=CYCLES, ids=list(CYCLES))
def lossy(request: pytest.FixtureRequest) -> tuple[ManufacturedPreChamberCycle, WallHeatTransfer]:
    return _manufacture(**CYCLES[request.param]), CYCLES[request.param]["wall_heat_transfer"]


@pytest.fixture(scope="module")
def cycle() -> ManufacturedPreChamberCycle:
    return _manufacture(**CYCLES["burned gas, Woschni"])


def _analyze(cycle: ManufacturedPreChamberCycle, source: str, loss_pc: np.ndarray | None = None,
             loss_mc: np.ndarray | None = None) -> PreChamberResult:
    masses: dict[str, Any] = {
        "masses": {"pre_chamber_mass_kg": cycle.pre_chamber_mass_kg, "main_chamber_mass_kg": cycle.main_chamber_mass_kg},
        "temperatures": {"pre_chamber_temperature_k": cycle.pre_chamber_temperature_k,
                         "main_chamber_temperature_k": cycle.main_chamber_temperature_k},
        "orifice": {"trapped_mass_kg": cycle.trapped_mass_kg},
    }[source]
    return analyze_pre_chamber(
        cycle.crank_angle_deg, cycle.pre_chamber_pressure_pa, cycle.main_chamber_pressure_pa, cycle.main_chamber_volume_m3, PC,
        rpm=RPM, mixture_pc=UNBURNED, mixture_mc=UNBURNED,
        burned_mixture=None if cycle.pre_chamber_burned_fraction is None else BURNED,
        main_chamber_dv_dtheta_m3_per_deg=cycle.main_chamber_dv_dtheta_m3_per_deg,
        wall_heat_loss_pc_j_per_deg=loss_pc, wall_heat_loss_mc_j_per_deg=loss_mc, **masses)


def _solve(cycle: ManufacturedPreChamberCycle, source: str, model: WallHeatTransfer,
           pre: PreChamberWallLoss = PC_LOSS) -> PreChamberResult:
    def main(result: PreChamberResult) -> np.ndarray:
        return model.loss_rate(cycle.crank_angle_deg, cycle.main_chamber_pressure_pa, cycle.main_chamber_volume_m3,
                               result.main_chamber_temperature_k, geometry=GEOM, rpm=RPM, wall_temperature_k=T_WALL)

    return solve_wall_losses(partial(_analyze, cycle, source), main_chamber=main,
                             pre_chamber=partial(pre.loss_rate, pressure_pa=cycle.pre_chamber_pressure_pa))


def _ca50(theta: np.ndarray, dq: np.ndarray) -> float:
    cumulative = cumulative_trapezoid(dq, theta, initial=0)
    return float(np.interp(0.5, cumulative / cumulative[-1], theta))


@pytest.mark.strict_audit
class TestManufacturedCycles:
    def test_forward_model_conserves_mass_and_energy(self, lossy: tuple[ManufacturedPreChamberCycle, WallHeatTransfer]) -> None:
        """Internal energy, work, both wall losses, and (frozen gas only) the added heat balance; mass is constant."""
        c = lossy[0]
        theta, loss_pc, loss_mc = c.crank_angle_deg, c.pre_chamber_wall_loss_j_per_deg, c.main_chamber_wall_loss_j_per_deg
        assert loss_pc is not None and loss_mc is not None
        np.testing.assert_allclose(c.pre_chamber_mass_kg + c.main_chamber_mass_kg, c.trapped_mass_kg, rtol=1e-12)
        energy = np.zeros_like(theta)
        for m, y, t in ((c.pre_chamber_mass_kg, c.pre_chamber_burned_fraction, c.pre_chamber_temperature_k),
                        (c.main_chamber_mass_kg, c.main_chamber_burned_fraction, c.main_chamber_temperature_k)):
            y = np.zeros_like(theta) if y is None else y
            energy = energy + m * ((1.0 - y) * UNBURNED.internal_energy(t) + y * BURNED.internal_energy(t))
        added = c.dq_pc_j_per_deg + c.dq_mc_j_per_deg if c.pre_chamber_burned_fraction is None else 0.0
        flows = cumulative_trapezoid(c.main_chamber_pressure_pa * c.main_chamber_dv_dtheta_m3_per_deg + loss_pc + loss_mc - added,
                                     theta, initial=0)
        # The added heat of the frozen cycle stops at 0.1 % of its peak rate, which costs the trapezoidal rule half a step.
        limit = 3e-5 if c.pre_chamber_burned_fraction is not None else 1e-4
        assert np.max(np.abs(energy + flows - energy[0])) < limit * (c.q_pc_total_j + c.q_mc_total_j)

    def test_loss_of_the_pre_chamber_has_the_stated_size(self, lossy: tuple[ManufacturedPreChamberCycle, WallHeatTransfer]) -> None:
        c = lossy[0]
        inside = (c.crank_angle_deg >= -40.0) & (c.crank_angle_deg <= 90.0)
        loss = c.pre_chamber_wall_loss_j_per_deg
        assert loss is not None
        assert trapezoid(loss[inside], c.crank_angle_deg[inside]) == pytest.approx(0.2 * c.q_pc_total_j, rel=1e-3)

    @pytest.mark.parametrize("source", ["masses", "temperatures", "orifice"])
    def test_both_heat_releases_are_recovered(self, lossy: tuple[ManufacturedPreChamberCycle, WallHeatTransfer], source: str) -> None:
        c, model = lossy
        result = _solve(c, source, model)
        m = pre_chamber_metrics(result, rpm=RPM)
        assert m.q_pc_gross_j == pytest.approx(c.q_pc_total_j, rel=2e-3 if source == "orifice" else 2e-4)
        assert m.q_mc_gross_j == pytest.approx(c.q_mc_total_j, rel=5e-5)
        assert m.pc_ca50_deg == pytest.approx(_ca50(c.crank_angle_deg, c.dq_pc_j_per_deg), abs=0.05)
        assert m.mc_ca50_deg == pytest.approx(_ca50(c.crank_angle_deg, c.dq_mc_j_per_deg), abs=0.05)
        assert m.q_pc_wall_j == pytest.approx(0.2 * m.q_pc_gross_j, rel=1e-4)
        for solved, true in ((result.dq_pc_gross_j_per_deg - result.dq_pc_apparent_j_per_deg, c.pre_chamber_wall_loss_j_per_deg),
                             (result.dq_mc_gross_j_per_deg - result.dq_mc_apparent_j_per_deg, c.main_chamber_wall_loss_j_per_deg)):
            assert true is not None
            np.testing.assert_allclose(solved, true, atol=5e-3 * float(np.max(true)))

    def test_size_of_the_effect(self, lossy: tuple[ManufacturedPreChamberCycle, WallHeatTransfer]) -> None:
        """Without the loss both heat releases are too low by it, and both CA50 too early by 0.5 to 1.1 deg."""
        c = lossy[0]
        without = pre_chamber_metrics(_analyze(c, "temperatures"), rpm=RPM)
        assert without.q_pc_gross_j / c.q_pc_total_j == pytest.approx(0.8, abs=0.015)
        assert 0.80 < without.q_mc_gross_j / c.q_mc_total_j < 0.84
        for found, dq in ((without.pc_ca50_deg, c.dq_pc_j_per_deg), (without.mc_ca50_deg, c.dq_mc_j_per_deg)):
            assert 0.5 < _ca50(c.crank_angle_deg, dq) - found < 1.1

    def test_course_of_the_loss_matters_for_the_timing_only(self, cycle: ManufacturedPreChamberCycle) -> None:
        """A wall 200 K colder than in the cycle leaves the heat release unchanged and moves CA50 by less than 0.1 deg."""
        right, wrong = (pre_chamber_metrics(_solve(cycle, "masses", WOSCHNI, PreChamberWallLoss(0.2, t)), rpm=RPM)
                        for t in (550.0, 350.0))
        assert wrong.q_pc_gross_j == pytest.approx(right.q_pc_gross_j, rel=2e-3)
        assert 0.0 < abs(wrong.pc_ca50_deg - right.pc_ca50_deg) < 0.1


class TestWallLossModel:
    def test_fraction_by_hand(self, cycle: ManufacturedPreChamberCycle) -> None:
        """Frozen gas: gross = apparent + loss, so the loss is x / (1 - x) times the apparent heat release."""
        result = _analyze(replace(cycle, pre_chamber_burned_fraction=None), "masses")
        theta, p = cycle.crank_angle_deg, cycle.pre_chamber_pressure_pa
        inside = (theta >= -40.0) & (theta <= 90.0)
        loss = PreChamberWallLoss(0.25, 500.0).loss_rate(result, p)
        apparent = trapezoid(result.dq_pc_apparent_j_per_deg[inside], theta[inside])
        assert trapezoid(loss[inside], theta[inside]) == pytest.approx(apparent / 3.0, rel=1e-12)
        t = result.pre_chamber_temperature_k
        i, j = np.searchsorted(theta, (-5.0, 40.0))
        assert loss[i] / loss[j] == pytest.approx((p[i] / p[j]) ** 0.8 * (t[i] / t[j]) ** -0.53 * (t[i] - 500.0) / (t[j] - 500.0))

    def test_no_loss_without_heat_release(self, cycle: ManufacturedPreChamberCycle) -> None:
        result = _analyze(cycle, "masses")
        idle = replace(result, dq_pc_apparent_j_per_deg=np.full_like(result.dq_pc_apparent_j_per_deg, -1e-6))
        assert not np.any(PC_LOSS.loss_rate(idle, cycle.pre_chamber_pressure_pa))

    def test_bad_input(self, cycle: ManufacturedPreChamberCycle) -> None:
        for fraction, t_wall in ((-0.1, 500.0), (0.95, 500.0), (float("nan"), 500.0), (0.2, 0.0), (0.2, float("inf"))):
            with pytest.raises(PhysicalBoundsError):
                PreChamberWallLoss(fraction, t_wall)
        with pytest.raises(ValueError, match="start < end"):
            PreChamberWallLoss(0.2, 500.0, (10.0, 10.0))
        result = _analyze(cycle, "masses")
        with pytest.raises(PhysicalBoundsError, match="colder"):
            PreChamberWallLoss(0.2, 5000.0).loss_rate(result, cycle.pre_chamber_pressure_pa)
        with pytest.raises(ValueError, match="does not overlap"):
            PreChamberWallLoss(0.2, 500.0, (400.0, 500.0)).loss_rate(result, cycle.pre_chamber_pressure_pa)
        with pytest.raises(ValueError, match="belong together"):
            _manufacture(wall_heat_transfer=None)
        with pytest.raises(ValueError, match="first crank angle"):
            _manufacture(wall_heat_transfer=replace(WOSCHNI, reference_angle_deg=-120.0))

    def test_no_convergence_is_reported(self, cycle: ManufacturedPreChamberCycle) -> None:
        sign = [1.0]

        def alternating(result: PreChamberResult) -> np.ndarray:
            sign[0] = -sign[0]
            return np.full_like(result.crank_angle_deg, sign[0])

        with pytest.raises(PhysicalBoundsError, match="did not converge"):
            solve_wall_losses(partial(_analyze, cycle, "masses"), main_chamber=alternating)


@pytest.fixture(scope="module")
def case_dir(cycle: ManufacturedPreChamberCycle, tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("lossy")
    write_pre_chamber_case_directory(cycle, GEOM, PC, path, name="lossy", fuel_key="hydrogen", lambda_air=2.0,
                                     wall_heat_transfer=WOSCHNI, wall_temperature_k=T_WALL, pre_chamber_wall_loss=PC_LOSS)
    return path


def _edited(case_dir: Path, out: Path, *changes: tuple[str, str]) -> Path:
    """A copy of the case with the given text replaced."""
    text = (case_dir / "case.toml").read_text(encoding="utf-8")
    for old, new in changes:
        assert old in text
        text = text.replace(old, new)
    out.mkdir(exist_ok=True)
    for name in ("thermo.csv", "prechamber.csv"):
        (out / name).write_bytes((case_dir / name).read_bytes())
    (out / "case.toml").write_text(text, encoding="utf-8")
    return out


FRACTION = "wall_heat_loss_fraction = 0.2\nwall_temperature_k = 550.0\n"


class TestCaseFileAndReport:
    def test_case_file_gives_the_heat_release_of_the_cycle(self, cycle: ManufacturedPreChamberCycle, case_dir: Path) -> None:
        m = pre_chamber_metrics(analyze_case_pre_chamber(load_case(case_dir)), rpm=RPM)
        assert m.q_pc_gross_j == pytest.approx(cycle.q_pc_total_j, rel=1e-3)
        assert m.q_mc_gross_j == pytest.approx(cycle.q_mc_total_j, rel=1e-4)

    def test_report_shows_both_values(self, cycle: ManufacturedPreChamberCycle, case_dir: Path, tmp_path: Path) -> None:
        report = write_pre_chamber_report(case_dir, tmp_path, figure=False, offset_uncertainty_pa=100.0)
        without = report.metrics_without_wall_loss
        assert without is not None
        assert without["q_mc_gross_j"] < 0.85 * report.metrics.q_mc_gross_j
        assert without["q_pc_wall_j"] == without["q_mc_wall_j"] == 0.0
        # The jet times follow from the two pressures alone.
        assert (without["jet_start_deg"], without["jet_end_deg"]) == (report.metrics.jet_start_deg, report.metrics.jet_end_deg)
        assert "| Metric | Unit | Value | Without wall heat loss | Change for ±100 Pa |\n|---|---|---|---|---|" in report.markdown
        assert "Main chamber: Wall heat loss from the Woschni correlation, multiplier 1" in report.markdown
        assert "stated as 20 % of the pre-chamber heat release, wall temperature 550 K" in report.markdown
        assert "- All checks passed." in report.markdown
        table = pd.read_csv(report.metrics_path).set_index("metric")
        assert table.loc["q_mc_gross_j", "no_wall_loss_si"] == pytest.approx(without["q_mc_gross_j"])

    def test_fraction_refers_to_the_analysis_window(self, case_dir: Path, tmp_path: Path) -> None:
        report = write_pre_chamber_report(case_dir, tmp_path, figure=False, window_deg=(-30.0, 40.0))
        assert report.metrics.q_pc_wall_j == pytest.approx(0.2 * report.metrics.q_pc_gross_j, rel=1e-3)

    def test_missing_losses_are_named(self, case_dir: Path, tmp_path: Path) -> None:
        only_main = _edited(case_dir, tmp_path / "main", (FRACTION, ""))
        report = write_pre_chamber_report(only_main, tmp_path / "out", figure=False)
        assert "No wall heat-loss data for the pre-chamber:" in report.markdown
        assert "wall_heat_loss_fraction" in report.markdown
        assert "- Pre-chamber: not stated, taken as zero." in report.markdown
        assert report.metrics.q_pc_wall_j == 0.0 and report.metrics.q_mc_wall_j > 0.0
        table = '[wall_heat_transfer]\nmodel = "woschni"\nmultiplier = 1.0\nmotored_exponent = 1.36\nswirl_velocity_m_s = 0.0\n'
        neither = _edited(only_main, tmp_path / "none", (table, ""))
        report = write_pre_chamber_report(neither, tmp_path / "out2", figure=False)
        assert "No wall heat-loss data for the main chamber and the pre-chamber" in report.markdown
        assert report.metrics_without_wall_loss is None and "Without wall heat loss" not in report.markdown

    def test_traced_loss_has_priority(self, cycle: ManufacturedPreChamberCycle, case_dir: Path) -> None:
        loaded = load_case(case_dir)
        assert loaded.pre_chamber is not None
        theta, given = cycle.crank_angle_deg, np.full_like(cycle.crank_angle_deg, 0.5)
        traced = replace(loaded, case=replace(loaded.case, trace=replace(loaded.case.trace, wall_heat_loss_j_per_deg=given)),
                         pre_chamber=replace(loaded.pre_chamber, wall_heat_loss_j_per_deg=0.01 * given))
        result = analyze_case_pre_chamber(traced)
        np.testing.assert_allclose(result.dq_mc_gross_j_per_deg - result.dq_mc_apparent_j_per_deg, given)
        np.testing.assert_allclose(result.dq_pc_gross_j_per_deg - result.dq_pc_apparent_j_per_deg, 0.01 * given, atol=1e-12)
        assert theta.size == result.crank_angle_deg.size

    def test_wall_temperature_of_the_cylinder_is_the_default(self, case_dir: Path, tmp_path: Path) -> None:
        loaded = load_case(_edited(case_dir, tmp_path / "a", ("wall_temperature_k = 550.0\n", "")))
        assert loaded.pre_chamber is not None and loaded.pre_chamber.wall_temperature_k == T_WALL

    @pytest.mark.parametrize(("changes", "message"), [
        ((("wall_heat_loss_fraction = 0.2\n", ""),), "used only with"),
        ((("= 0.2\n", "= 1.5\n"),), "must lie in"),
        ((("= 0.2\n", '= "a fifth"\n'),), "wall_heat_loss_fraction"),
    ])
    def test_bad_case_files(self, case_dir: Path, tmp_path: Path, changes: tuple[tuple[str, str], ...], message: str) -> None:
        with pytest.raises(CaseFileError, match=message):
            load_case(_edited(case_dir, tmp_path / "bad", *changes))

    def test_column_and_fraction_exclude_each_other(self, case_dir: Path, tmp_path: Path) -> None:
        path = _edited(case_dir, tmp_path / "both", (
            'temperature = "PC Temperature"', 'temperature = "PC Temperature"\nwall_heat_loss = "PC Loss"'))
        signals = pd.read_csv(path / "prechamber.csv")
        signals["PC Loss [J/deg]"] = 0.01
        signals.to_csv(path / "prechamber.csv", index=False)
        with pytest.raises(CaseFileError, match="not both"):
            load_case(path)

    def test_fraction_needs_a_wall_temperature(self, case_dir: Path, tmp_path: Path) -> None:
        text = (case_dir / "case.toml").read_text(encoding="utf-8")
        start, end = text.index("[wall_heat_transfer]"), text.index("[trace]")
        path = _edited(case_dir, tmp_path / "bad", (text[start:end], ""), ("wall_temperature_k = 550.0\n", ""),
                       (f"wall_temperature_k = {T_WALL!r}\n", ""))
        with pytest.raises(CaseFileError, match="needs 'wall_temperature_k'"):
            load_case(path)


LOSS_TABLES = """[pre_chamber]
wall_heat_loss_fraction = 0.2
wall_temperature_k = 550.0
"""


@pytest.fixture(scope="module")
def fuelled() -> active.Forward:
    """Methanol injected into the pre-chamber; 20 % of its heat release and the Woschni loss of the cylinder leave the gas."""
    c = active.forward(active.METHANOL, 2.95, active.WET_METHANOL, q_pc=30.0, q_mc=750.0)
    for _ in range(6):  # the losses depend on the temperatures of the cycle
        course = c.p_pc**0.8 * c.t_pc**-0.53 * (c.t_pc - 550.0)
        inside = (c.theta >= -40.0) & (c.theta <= 90.0)
        wall_mc = WOSCHNI.loss_rate(c.theta, c.p_mc, c.v_mc, c.t_mc, geometry=active.ENGINE, rpm=active.RPM, wall_temperature_k=T_WALL)
        c = active.forward(active.METHANOL, 2.95, active.WET_METHANOL, q_pc=30.0, q_mc=750.0,
                           wall_pc=course * 0.2 * 30.0 / trapezoid(course[inside], c.theta[inside]), wall_mc=wall_mc)
    return c


@pytest.mark.strict_audit
class TestPreChamberWithItsOwnFuel:
    """Losses that depend on the result, with a different mixture in each volume (issue #80)."""

    @pytest.mark.parametrize("temperatures", [False, True])
    def test_both_heat_releases_are_recovered(self, fuelled: active.Forward, tmp_path: Path, temperatures: bool) -> None:
        case = active.write_case(tmp_path / "case", fuelled, temperatures=temperatures)
        text = (case / "case.toml").read_text(encoding="utf-8")
        text = text.replace("[pre_chamber]\n", LOSS_TABLES).replace(
            "[trace]\n", f'wall_temperature_k = {T_WALL}\n[wall_heat_transfer]\nmodel = "woschni"\nmotored_exponent = 1.36\n[trace]\n')
        (case / "case.toml").write_text(text, encoding="utf-8")
        report = write_pre_chamber_report(case, tmp_path / "out", figure=False)
        m, without = report.metrics, report.metrics_without_wall_loss
        assert without is not None
        inside = (fuelled.theta >= -40.0) & (fuelled.theta <= 90.0)
        assert m.q_pc_gross_j == pytest.approx(30.0, rel=1e-3)
        assert m.q_mc_gross_j == pytest.approx(750.0, rel=1e-4)
        assert m.q_pc_wall_j == pytest.approx(6.0, rel=1e-3)
        assert m.q_mc_wall_j == pytest.approx(trapezoid(fuelled.wall_mc[inside], fuelled.theta[inside]), rel=1e-4)
        assert m.pc_ca50_deg == pytest.approx(_ca50(fuelled.theta, fuelled.q_pc), abs=0.01)
        assert m.mc_ca50_deg == pytest.approx(_ca50(fuelled.theta, fuelled.q_mc), abs=0.01)
        assert without["q_pc_gross_j"] == pytest.approx(24.0, rel=0.03)
        assert without["q_mc_gross_j"] == pytest.approx(750.0 - m.q_mc_wall_j, rel=0.01)
        assert "## Fuel of the pre-chamber" in report.markdown and "stated as 20 %" in report.markdown
