"""A trapped mass from the flows follows every change of the fuel mass, lambda, and the charge.

An uncertainty is wrong if a changed input leaves a value behind that was computed from it. The
expected effects of a wrong fuel mass and a wrong lambda therefore come from outside: from a first-law
model with the gas properties of Cantera that shares no code with Combusta
(``data/trapped_mass_from_flows/reference.py``). Every change of an input is also compared with a case
file that states the changed value from the start. Two tests go through all fields of the operating
point, so a field that is added later cannot be forgotten without notice.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import fields, replace
import math
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd
import pytest

from combusta import (
    HYDROGEN,
    METHANE,
    AnalysisInputUncertainty,
    EngineCase,
    OperatingPoint,
    PressureMeasurementUncertainty,
    SliderCrankGeometry,
    WallHeatTransfer,
    compute_cycle_metrics,
    load_case,
    manufactured_cycle,
    measurement_contributions,
    perturb_input,
    pressure_measurement_uncertainty,
    write_case_directory,
)
from combusta.calibration import CalibrationUncertainty, calibrate_wall_heat_transfer
from combusta.case import DirectInjection
from combusta.cli import main
from combusta.report import _operating_point_checks, _validation_checks

DATA = Path(__file__).parent / "data" / "trapped_mass_from_flows"
EXPECTED = pd.read_csv(DATA / "expected.csv", index_col="cycle")
FUEL_KEYS = {"hydrogen": "hydrogen", "methane": "methane"}
GEOM = SliderCrankGeometry(bore_m=0.086, stroke_m=0.086, conrod_m=0.145, compression_ratio=12.0)
CHANGES = {"fuel_mass_per_cycle_kg": 1.01, "lambda_air": 1.03, "egr_mass_fraction": 1.1, "residual_mass_fraction": 0.9,
           "intake_humidity_kg_per_kg": 1.2}
"""Inputs of the trapped mass, with the factor by which the tests change them."""


def write_case(folder: Path, cycle: str, **changed: float) -> Path:
    """Case file of a reference cycle; ``changed`` holds the factors on stated values."""
    folder.mkdir(parents=True, exist_ok=True)
    trace, row = pd.read_csv(DATA / "cycles.csv"), EXPECTED.loc[cycle]
    trace[["crank_angle [deg]", f"{cycle} [Pa]"]].to_csv(folder / "trace.csv", index=False, header=["crank_angle [deg]", "pressure [Pa]"])
    values: dict[str, Any] = {"lambda_air": row["lambda_air"], "fuel_mass_per_cycle_kg": row["fuel_mass_kg"], "egr_mass_fraction": 0.0,
              "residual_mass_fraction": row["residual_mass_fraction"], "intake_humidity_kg_per_kg": row["humidity"]}
    stated = "\n".join(f"{k} = {float(v) * changed.get(k, 1.0)!r}" for k, v in values.items())
    (folder / "case.toml").write_text(f"""name = "{cycle}"
source = "synthetic"

[geometry]
bore_m = 0.086
stroke_m = 0.086
conrod_m = 0.145
compression_ratio = 12.0

[operating_point]
rpm = 1500.0
fuel = "{FUEL_KEYS[cycle]}"
{stated}
trapped_mass_kg = "from_flows"
wall_temperature_k = 430.0

[wall_heat_transfer]
model = "hohenberg"
multiplier = 1.3

[scalars]
combustion_efficiency = 1.0

[trace]
file = "trace.csv"
format = "csv"
""", encoding="utf-8")
    return folder


@pytest.fixture(scope="module", params=list(EXPECTED.index))
def cycle(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> tuple[str, Path, EngineCase]:
    folder = write_case(tmp_path_factory.mktemp("cycle"), request.param)
    return request.param, folder, load_case(folder).case


def stated_mass(case: EngineCase) -> EngineCase:
    """The same case with its trapped mass as a number."""
    return replace(case, operating_point=replace(case.operating_point, trapped_mass_flow_ratio=None))


@pytest.mark.strict_audit
class TestAgainstCantera:
    """Heat release, wall loss, and wall factor of a trace that is analysed with wrong inputs.

    If the energy balance does not close, the heat release depends on how the composition follows it:
    here within 10 % of its change with lambda for hydrogen, 1 % for methane. A trapped mass that
    keeps its value is far outside: the change has another sign or a tenth of the size.
    """

    def test_the_right_inputs(self, cycle: tuple[str, Path, EngineCase]) -> None:
        name, _, case = cycle
        assert case.operating_point.trapped_mass_kg == pytest.approx(EXPECTED["trapped_mass_kg"][name], rel=1e-3)
        assert calibrate_wall_heat_transfer(case).multiplier == pytest.approx(1.3, abs=0.005)

    def test_error_of_the_fuel_mass_in_a_calibration(self, cycle: tuple[str, Path, EngineCase]) -> None:
        name, _, case = cycle
        inputs = CalibrationUncertainty(fuel_mass_relative=0.01)
        result = calibrate_wall_heat_transfer(case, uncertainty=inputs)
        assert result.standard_uncertainty == pytest.approx(EXPECTED["factor_per_1pct_fuel"][name], rel=0.02)
        assert any("follows the fuel mass" in note for note in result.notes)
        kept = calibrate_wall_heat_transfer(stated_mass(case), uncertainty=inputs)
        assert kept.standard_uncertainty == pytest.approx(EXPECTED["factor_per_1pct_fuel_mass_kept"][name], rel=0.10)
        assert kept.standard_uncertainty < 0.8 * result.standard_uncertainty
        assert not any("follows the fuel mass" in note for note in kept.notes)

    def test_error_of_lambda_in_the_heat_release(self, cycle: tuple[str, Path, EngineCase]) -> None:
        name, _, case = cycle
        nominal = compute_cycle_metrics(case).values
        budget = measurement_contributions(case, analysis_inputs=AnalysisInputUncertainty(lambda_air_relative=0.03))
        heat, loss = (budget.values[k]["lambda_air"] / nominal[k] for k in ("q_gross", "wall_heat_loss"))
        assert heat == pytest.approx(EXPECTED["q_gross_per_3pct_lambda"][name], rel=0.10)
        assert loss == pytest.approx(EXPECTED["wall_loss_per_3pct_lambda"][name], rel=0.01)
        assert any("changes with it" in note for note in budget.notes)
        kept = measurement_contributions(stated_mass(case), analysis_inputs=AnalysisInputUncertainty(lambda_air_relative=0.03))
        assert kept.values["wall_heat_loss"]["lambda_air"] / nominal["wall_heat_loss"] == pytest.approx(
            EXPECTED["wall_loss_per_3pct_lambda_mass_kept"][name], rel=0.01)
        assert abs(kept.values["q_gross"]["lambda_air"] / nominal["q_gross"]) < 0.003


class TestAgainstTheCaseFile:
    """Changing an input gives what a case file with the changed value gives."""

    @pytest.mark.parametrize("name", CHANGES)
    def test_every_input_of_the_trapped_mass(self, name: str, tmp_path: Path) -> None:
        case = load_case(write_case(tmp_path / "a", "methane")).case
        op = replace(case.operating_point, trapped_mass_flow_ratio=None, egr_mass_fraction=0.2)
        op = replace(op, trapped_mass_kg=op.trapped_mass_from_flows(), trapped_mass_flow_ratio=1.0)
        path = write_case_directory(replace(case, operating_point=op), tmp_path / "b", trace_format="csv")
        text, old = path.read_text(encoding="utf-8"), getattr(op, name)
        assert 'trapped_mass_kg = "from_flows"' in text
        changed, count = re.subn(rf"^{name} = .*$", f"{name} = {old * CHANGES[name]!r}", text, flags=re.MULTILINE)
        assert count == 1
        path.write_text(changed, encoding="utf-8")
        expected = load_case(path).case.operating_point
        assert op.with_inputs(**{name: old * CHANGES[name]}) == expected
        assert expected.trapped_mass_kg != pytest.approx(op.trapped_mass_kg, rel=1e-4)

    def test_calibration(self, cycle: tuple[str, Path, EngineCase], tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        """The contribution of the fuel mass is that of two calibrations with other case files."""
        name, folder, _ = cycle
        plus, minus = (calibrate_wall_heat_transfer(load_case(write_case(tmp_path / str(f), name, fuel_mass_per_cycle_kg=f)).case).multiplier
                       for f in (1.01, 0.99))
        assert main(["calibrate", str(folder), "--fuel-mass-uncertainty", "0.01", "--out", str(tmp_path / "out")]) == 0
        stated = re.search(r"; standard uncertainty ([0-9.]+)", capsys.readouterr().out)
        assert stated is not None
        assert float(stated[1]) == pytest.approx((plus - minus) / 2.0, rel=0.03)  # printed with two digits

    def test_measurement(self, cycle: tuple[str, Path, EngineCase], tmp_path: Path) -> None:
        name, _, case = cycle
        plus, minus = (compute_cycle_metrics(load_case(write_case(tmp_path / str(f), name, lambda_air=f)).case).values for f in (1.02, 0.98))
        budget = measurement_contributions(case, analysis_inputs=AnalysisInputUncertainty(lambda_air_relative=0.02)).values
        for key in ("q_gross", "wall_heat_loss", "ca10", "ca50", "ca90", "burn_duration_10_90", "heat_release_fraction"):
            assert budget[key]["lambda_air"] == pytest.approx((plus[key] - minus[key]) / 2.0, rel=1e-6, abs=1e-9)

    def test_monte_carlo(self, cycle: tuple[str, Path, EngineCase]) -> None:
        """Errors of both inputs at once: the trapped mass deviates by both."""
        _, _, case = cycle
        both = AnalysisInputUncertainty(trapped_mass_relative=0.02, lambda_air_relative=0.02)
        result = pressure_measurement_uncertainty(case, PressureMeasurementUncertainty(), n_samples=100, metrics=("wall_heat_loss",),
                                                  analysis_inputs=both).metrics["wall_heat_loss"]
        assert result.mc_std == pytest.approx(result.u_linear, rel=4.0 / math.sqrt(200))


def flow_point(**changes: Any) -> OperatingPoint:
    op = OperatingPoint(rpm=1500.0, fuel=METHANE, lambda_air=1.4, fuel_mass_per_cycle_kg=2.0e-5, egr_mass_fraction=0.1,
                        residual_mass_fraction=0.05, intake_humidity_kg_per_kg=0.01, wall_temperature_k=430.0)
    op = replace(op, **changes)
    return replace(op, trapped_mass_kg=op.trapped_mass_from_flows(), trapped_mass_flow_ratio=1.0)


class TestOperatingPoint:
    @pytest.mark.parametrize("name", CHANGES)
    def test_an_outdated_mass_is_refused(self, name: str) -> None:
        """``replace`` changes an input and would keep the mass that was computed from its old value."""
        op = flow_point()
        with pytest.raises(ValueError, match="with_inputs"):
            replace(op, **{name: getattr(op, name) * CHANGES[name]})

    def test_other_inconsistent_values_are_refused(self) -> None:
        op = flow_point()
        refused: list[dict[str, Any]] = [{"fuel": HYDROGEN}, {"trapped_mass_kg": 1.01 * (op.trapped_mass_kg or 0.0)}, {"trapped_mass_kg": None}]
        for changes in refused:
            with pytest.raises(ValueError, match="with_inputs"):
                replace(op, **changes)
        with pytest.raises(ValueError):
            OperatingPoint(rpm=1500.0, fuel=METHANE, lambda_air=1.4, trapped_mass_kg=1e-3, trapped_mass_flow_ratio=1.0)

    def test_mass_by_hand(self) -> None:
        """2 % more fuel is 2 % more of everything; lambda acts on the air only."""
        op = flow_point()
        assert op.trapped_mass_kg is not None
        assert op.with_inputs(fuel_mass_per_cycle_kg=2.04e-5).trapped_mass_kg == pytest.approx(1.02 * op.trapped_mass_kg, rel=1e-12)
        air = METHANE.stoichiometric_afr * 1.01
        assert op.with_inputs(lambda_air=1.5).trapped_mass_kg == pytest.approx(2.0e-5 * (1.0 + 1.5 * air) / (0.9 * 0.95), rel=1e-12)

    def test_an_error_of_the_mass_itself_stays(self) -> None:
        op = flow_point()
        assert op.trapped_mass_kg is not None
        high = op.with_inputs(trapped_mass_kg=1.05 * op.trapped_mass_kg)
        assert high.trapped_mass_flow_ratio == pytest.approx(1.05)
        one, other = high.with_inputs(lambda_air=1.5), op.with_inputs(lambda_air=1.5)
        assert other.trapped_mass_kg is not None
        assert one.trapped_mass_kg == pytest.approx(1.05 * other.trapped_mass_kg, rel=1e-12)
        assert op.with_inputs(trapped_mass_kg=None).trapped_mass_flow_ratio is None

    def test_a_stated_mass_depends_on_nothing(self) -> None:
        op = replace(flow_point(), trapped_mass_flow_ratio=None)
        assert op.with_inputs(lambda_air=1.5) == replace(op, lambda_air=1.5)

    def test_every_field_is_classified(self) -> None:
        """A new field either changes the trapped mass (then it belongs in ``CHANGES``) or is listed here."""
        independent = {"rpm", "ignition_timing_deg", "intake_pressure_pa", "intake_temperature_k", "wall_temperature_k",
                       "intake_valve_closing_deg", "exhaust_valve_opening_deg", "direct_injection"}
        special = {"fuel", "trapped_mass_kg", "trapped_mass_flow_ratio"}
        assert {f.name for f in fields(OperatingPoint)} == set(CHANGES) | independent | special

    def test_injected_fuel_follows(self) -> None:
        """The injected mass is the stated fuel mass, also after a change of the inputs."""
        op = replace(flow_point(), direct_injection=DirectInjection(300.0, start_deg=-60.0, duration_deg=20.0))
        for changed in (op, op.with_inputs(lambda_air=1.6), op.with_inputs(fuel_mass_per_cycle_kg=2.2e-5)):
            injection = changed.fuel_injection(np.array([-90.0, 0.0]))
            assert injection is not None
            assert injection.total_mass_kg == pytest.approx(changed.fuel_mass_per_cycle_kg, rel=1e-12)

    def test_case_file_key_is_not_offered(self, tmp_path: Path) -> None:
        path = write_case(tmp_path, "hydrogen") / "case.toml"
        path.write_text(path.read_text(encoding="utf-8").replace('trapped_mass_kg = "from_flows"', "trapped_mass_flow_ratio = 1.0"), encoding="utf-8")
        with pytest.raises(ValueError, match="trapped_mass_flow_ratio"):
            load_case(path)

    def test_perturbation_of_the_wall_does_not_touch_the_mass(self, cycle: tuple[str, Path, EngineCase]) -> None:
        _, _, case = cycle
        changed = perturb_input(case, "wall_temperature", 20.0).operating_point
        assert changed.trapped_mass_kg == case.operating_point.trapped_mass_kg and changed.wall_temperature_k == 450.0


def test_injected_mass_follows_the_trapped_mass_with_a_traced_temperature() -> None:
    """A traced temperature removes the trapped mass from the gas state, not from the injected fuel."""
    cycle = manufactured_cycle("di", GEOM, HYDROGEN, lambda_air=2.0, rpm=1500.0, wall_heat_transfer=WallHeatTransfer("hohenberg"),
                               wall_temperature_k=430.0, resolution_deg=1.0).case
    case = replace(cycle, wall_heat_transfer=WallHeatTransfer("hohenberg"), scalars={"combustion_efficiency": 0.95},
                   trace=replace(cycle.trace, wall_heat_loss_j_per_deg=None),
                   operating_point=replace(cycle.operating_point, wall_temperature_k=430.0))
    inputs = CalibrationUncertainty(trapped_mass_relative=0.03)
    assert "trapped_mass" not in calibrate_wall_heat_transfer(case, uncertainty=inputs).points[0].contributions
    injected = replace(case, operating_point=replace(case.operating_point, direct_injection=DirectInjection(300.0, start_deg=-39.0, duration_deg=10.0)))
    contribution = calibrate_wall_heat_transfer(injected, uncertainty=inputs).points[0].contributions["trapped_mass"]
    mass = injected.operating_point.trapped_mass_kg
    assert mass is not None
    plus, minus = (calibrate_wall_heat_transfer(replace(injected, operating_point=replace(injected.operating_point, trapped_mass_kg=mass * f))).multiplier
                   for f in (1.03, 0.97))
    assert contribution == pytest.approx((plus - minus) / 2.0, rel=0.02) and abs(contribution) > 1e-3


INJECTION = DirectInjection(300.0, start_deg=-60.0, duration_deg=20.0)
DIFFERENT: Mapping[str, tuple[Any, Any]] = {
    "rpm": (1500.0, 1800.0), "fuel": (METHANE, HYDROGEN), "lambda_air": (1.4, 1.6), "fuel_mass_per_cycle_kg": (2.0e-5, 2.2e-5),
    "egr_mass_fraction": (None, 0.2), "residual_mass_fraction": (None, 0.1), "intake_humidity_kg_per_kg": (None, 0.01),
    "direct_injection": (None, INJECTION)}
"""Values of two cases that belong to different conditions."""


class TestDifferentConditions:
    """``matched`` and ``validate`` name what differs between the cases."""

    def loaded(self, folder: Path, **values: Any) -> Any:
        base: dict[str, Any] = {"rpm": 1500.0, "fuel": METHANE, "lambda_air": 1.4, "fuel_mass_per_cycle_kg": 2.0e-5, "trapped_mass_kg": 5.0e-4}
        case = manufactured_cycle(folder.name, GEOM, METHANE, lambda_air=1.4, rpm=1500.0, resolution_deg=2.0).case
        op = OperatingPoint(**(base | values))
        return load_case(write_case_directory(replace(case, operating_point=op), folder))

    @pytest.mark.parametrize("name", DIFFERENT)
    def test_every_condition(self, name: str, tmp_path: Path) -> None:
        a, b = (self.loaded(tmp_path / case, **({} if value is None else {name: value})) for case, value in zip("ab", DIFFERENT[name]))
        assert _operating_point_checks([a, a]) == []
        assert any("differ in" in w for w in _operating_point_checks([a, b]))
        assert any("The cases differ in" in w for w in _validation_checks(a, b))

    def test_every_field_is_classified(self) -> None:
        """A new field is compared, or stands here with its reason."""
        not_compared = {
            "trapped_mass_kg", "trapped_mass_flow_ratio",  # follow from the compared inputs
            "ignition_timing_deg",  # swept
            "intake_pressure_pa", "intake_temperature_k", "wall_temperature_k", "intake_valve_closing_deg",
            "exhaust_valve_opening_deg"}  # may belong to the configuration
        assert {f.name for f in fields(OperatingPoint)} == set(DIFFERENT) | not_compared

    def test_injection_timing_belongs_to_the_sweep(self, tmp_path: Path) -> None:
        early = self.loaded(tmp_path / "a", direct_injection=INJECTION)
        late = self.loaded(tmp_path / "b", direct_injection=replace(INJECTION, start_deg=-50.0))
        longer = self.loaded(tmp_path / "c", direct_injection=replace(INJECTION, duration_deg=30.0))
        assert _operating_point_checks([early, late]) == []
        assert "duration" in _operating_point_checks([early, longer])[0]

    def test_small_difference_of_the_humidity(self, tmp_path: Path) -> None:
        a, b = (self.loaded(tmp_path / name, intake_humidity_kg_per_kg=x) for name, x in (("a", 0.0100), ("b", 0.0105)))
        assert _operating_point_checks([a, b]) == []
