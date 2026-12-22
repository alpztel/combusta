"""Offset between the pre-chamber and main-chamber pressure traces (issue #49).

During compression the pressure rise of the rigid pre-chamber fixes its inflow, and the
orifice model gives the pressure difference that drives it. The measured difference minus
this one is the offset. The reference is a manufactured two-volume cycle with a known
offset and discharge coefficient.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import trapezoid

from combusta import (
    HYDROGEN,
    CycleTrace,
    EngineCase,
    OperatingPoint,
    SliderCrankGeometry,
    analyze_pre_chamber,
    estimate_pressure_offset,
    load_case,
    make_product_mixture,
    make_reactant_mixture,
    manufactured_pre_chamber_cycle,
    write_case_directory,
)
from combusta.cli import main
from combusta.exceptions import CaseFileError, PhysicalBoundsError
from combusta.prechamber import PreChamberGeometry
from combusta.report import write_pre_chamber_report

GEOM = SliderCrankGeometry(bore_m=0.086, stroke_m=0.086, conrod_m=0.145, compression_ratio=12.0)
PC = PreChamberGeometry(volume_m3=1.0e-6, orifice_count=6, orifice_diameter_m=1.2e-3, discharge_coefficient=0.7)
UNBURNED = make_reactant_mixture(HYDROGEN, 2.0)
WINDOW = (-160.0, -30.0)


@pytest.fixture(scope="module")
def cycle():
    return manufactured_pre_chamber_cycle(GEOM, PC, HYDROGEN, lambda_air=2.0, rpm=2000.0,
                                          composition="burned_unburned", pc_energy_fraction=0.01,
                                          combustion_efficiency=0.9)


def _estimate(c, *, offset=0.0, noise=0.0, geometry=PC, window=WINDOW, seed=0):
    rng = np.random.default_rng(seed)
    n = c.crank_angle_deg.size
    return estimate_pressure_offset(
        c.crank_angle_deg, c.pre_chamber_pressure_pa + offset + noise * rng.normal(size=n),
        c.main_chamber_pressure_pa + noise * rng.normal(size=n), c.main_chamber_volume_m3, geometry,
        rpm=c.rpm, mixture=UNBURNED, trapped_mass_kg=c.trapped_mass_kg, window_deg=window)


@pytest.mark.strict_audit
class TestEstimate:
    @pytest.mark.parametrize("offset", [-5000.0, -500.0, 0.0, 200.0, 20000.0])
    def test_known_offset_is_recovered(self, cycle, offset: float) -> None:
        e = _estimate(cycle, offset=offset)
        assert e.offset_pa == pytest.approx(offset, abs=20.0)
        assert e.effective_discharge_coefficient == pytest.approx(0.7, rel=0.005)

    @pytest.mark.parametrize("diameter", [0.6e-3, 0.85e-3, 1.2e-3])
    def test_narrow_orifices(self, diameter: float) -> None:
        """The pressure difference reaches several bar; the pre-chamber pressure then rises more slowly."""
        narrow = replace(PC, orifice_diameter_m=diameter)
        c = manufactured_pre_chamber_cycle(GEOM, narrow, HYDROGEN, lambda_air=2.0, rpm=2000.0,
                                           composition="burned_unburned", pc_energy_fraction=0.01, combustion_efficiency=0.9)
        for start in (-140.0, -90.0):
            e = _estimate(c, offset=2000.0, geometry=narrow, window=(start, -30.0))
            assert e.effective_discharge_coefficient == pytest.approx(0.7, rel=0.01)
            assert e.offset_pa == pytest.approx(2000.0, abs=0.01 * float(np.max(c.main_chamber_pressure_pa - c.pre_chamber_pressure_pa)))

    def test_estimate_does_not_depend_on_the_declared_discharge_coefficient(self, cycle) -> None:
        wrong = _estimate(cycle, offset=1000.0, geometry=replace(PC, discharge_coefficient=0.5))
        assert wrong.offset_pa == pytest.approx(1000.0, abs=25.0)
        assert wrong.effective_discharge_coefficient == pytest.approx(0.7, rel=0.005)

    def test_standard_uncertainty_describes_the_scatter_from_noise(self, cycle) -> None:
        runs = [_estimate(cycle, offset=3000.0, noise=2000.0, seed=i) for i in range(150)]
        errors = np.array([r.offset_pa for r in runs]) - 3000.0
        u = float(np.mean([r.standard_uncertainty_pa for r in runs]))
        assert abs(float(errors.mean())) < 4.0 * u / np.sqrt(len(runs)) + 20.0
        assert float(errors.std(ddof=1)) == pytest.approx(u, rel=0.25)

    def test_corrected_traces_return_the_prescribed_heat_release(self, cycle) -> None:
        """5 kPa made the orifice integration fail; after the correction the usual accuracy is back."""
        c, measured = cycle, cycle.pre_chamber_pressure_pa + 5000.0
        corrected = measured - _estimate(c, offset=5000.0).offset_pa
        r = analyze_pre_chamber(
            c.crank_angle_deg, corrected, c.main_chamber_pressure_pa, c.main_chamber_volume_m3, PC, rpm=c.rpm,
            mixture_pc=UNBURNED, mixture_mc=UNBURNED, burned_mixture=make_product_mixture(HYDROGEN, 2.0),
            trapped_mass_kg=c.trapped_mass_kg, main_chamber_dv_dtheta_m3_per_deg=c.main_chamber_dv_dtheta_m3_per_deg)
        assert trapezoid(r.dq_pc_gross_j_per_deg, c.crank_angle_deg) == pytest.approx(c.q_pc_total_j, rel=0.03)
        assert trapezoid(r.dq_mc_gross_j_per_deg, c.crank_angle_deg) == pytest.approx(c.q_mc_total_j, rel=0.005)

    @pytest.mark.parametrize("window, message", [
        ((-30.0, -160.0), "increasing"),
        ((-200.0, -30.0), "inside the trace"),
        ((-40.0, 20.0), "compression"),
        ((-40.0, -39.5), "samples"),
    ])
    def test_invalid_windows(self, cycle, window, message: str) -> None:
        with pytest.raises(ValueError, match=message):
            _estimate(cycle, window=window)

    def test_traces_that_contradict_the_orifice_model_are_rejected(self, cycle) -> None:
        c = cycle
        with pytest.raises(PhysicalBoundsError, match="does not follow"):
            estimate_pressure_offset(c.crank_angle_deg, c.main_chamber_pressure_pa, c.pre_chamber_pressure_pa,
                                     c.main_chamber_volume_m3, PC, rpm=c.rpm, mixture=UNBURNED,
                                     trapped_mass_kg=c.trapped_mass_kg, window_deg=WINDOW)


@pytest.fixture(scope="module")
def case_path(cycle, tmp_path_factory) -> Path:
    """Case file without zone temperatures whose pre-chamber trace is 1500 Pa too high."""
    c, root = cycle, tmp_path_factory.mktemp("pc")
    case = EngineCase(
        name="offset", geometry=GEOM, source="synthetic",
        operating_point=OperatingPoint(rpm=c.rpm, fuel=HYDROGEN, lambda_air=2.0, trapped_mass_kg=c.trapped_mass_kg),
        trace=CycleTrace(crank_angle_deg=c.crank_angle_deg, pressure_pa=c.main_chamber_pressure_pa,
                         volume_m3=c.main_chamber_volume_m3))
    path = write_case_directory(case, root / "case")
    np.savetxt(path.parent / "pc.csv", np.column_stack([c.crank_angle_deg, c.pre_chamber_pressure_pa + 1500.0]),
               delimiter=",", header="Crank Angle [deg],Pressure [Pa]", comments="", fmt="%.12g")
    with path.open("a", encoding="utf-8") as handle:
        handle.write("\n[pre_chamber]\nvolume_m3 = 1.0e-6\norifice_count = 6\norifice_diameter_m = 1.2e-3\n"
                     'discharge_coefficient = 0.7\nfile = "pc.csv"\n')
    return path


def _with_keys(case_path: Path, extra: str) -> Path:
    target = case_path.with_name(f"case_{abs(hash(extra))}.toml")
    target.write_text(case_path.read_text(encoding="utf-8") + extra, encoding="utf-8")
    return target


class TestReport:
    def test_offset_from_the_case_file_is_removed_and_reported(self, cycle, case_path, tmp_path: Path) -> None:
        path = _with_keys(case_path, "reference_window_deg = [-160.0, -30.0]\npressure_offset_uncertainty_pa = 100.0\n")
        report = write_pre_chamber_report(path, tmp_path / "out", figure=False)
        assert report.pressure_offset is not None
        assert report.pressure_offset.offset_pa == pytest.approx(1500.0, abs=20.0)
        assert report.metrics.q_pc_gross_j == pytest.approx(cycle.q_pc_total_j, rel=0.03)
        assert "removed" in report.markdown and "-160 to -30 deg" in report.markdown
        # The pre-chamber reacts strongly to 100 Pa, the main chamber hardly.
        assert report.offset_sensitivity is not None
        assert 0.03 < report.offset_sensitivity["q_pc_gross_j"] / cycle.q_pc_total_j < 0.4
        assert report.offset_sensitivity["q_mc_gross_j"] / cycle.q_mc_total_j < 0.01
        assert "Change for ±100 Pa" in report.markdown

    def test_nothing_is_corrected_without_a_window(self, case_path, tmp_path: Path) -> None:
        """The offset stays in the trace; here it is large enough to stop the orifice integration."""
        loaded = load_case(case_path)
        assert loaded.pre_chamber is not None and loaded.pre_chamber.reference_window_deg is None
        with pytest.raises(PhysicalBoundsError, match="offset between the two pressure traces"):
            write_pre_chamber_report(case_path, tmp_path / "out", figure=False)

    def test_command_line(self, case_path, tmp_path: Path, capsys) -> None:
        code = main(["prechamber", str(case_path), "--out", str(tmp_path / "cli"), "--no-figure",
                     "--reference-window", "-160", "-30", "--offset-uncertainty", "50"])
        out = capsys.readouterr().out
        assert code == 0 and "Change for ±50 Pa" in out and "Pressure offset" in out

    @pytest.mark.parametrize("extra, message", [
        ("reference_window_deg = [-160.0]\n", "reference_window_deg"),
        ('reference_window_deg = "early"\n', "reference_window_deg"),
        ("pressure_offset_uncertainty_pa = -1.0\n", "pressure_offset_uncertainty_pa"),
    ])
    def test_invalid_keys(self, case_path, extra: str, message: str) -> None:
        with pytest.raises(CaseFileError, match=message):
            load_case(_with_keys(case_path, extra))
