"""CONVERGE cylinder averages (issue #16): a published output file and tables in the same layout.

``data/converge`` holds an excerpt of an MIT-licensed simulation of a hydrogen engine.
"""

from __future__ import annotations

from dataclasses import replace
from io import StringIO
from pathlib import Path

import numpy as np
import pytest

from combusta import (
    HYDROGEN,
    SliderCrankGeometry,
    WallHeatTransfer,
    compute_cycle_metrics,
    inspect_columns,
    load_case,
    manufactured_cycle,
    parse_converge_thermo,
)
from combusta.cli import main
from combusta.exceptions import CaseFileError, ForteParseError, PhysicalBoundsError, UnitDetectionError

REAL = Path(__file__).parent / "data" / "converge" / "thermo_region0.out"
GEOMETRY = SliderCrankGeometry(bore_m=0.0773, stroke_m=0.0776, conrod_m=0.1265, compression_ratio=10.5)
NAMES = ("Crank", "Pressure", "Max_Pres", "Mean_Temp", "Volume", "Mass", "Integrated_HR", "HR_Rate")
UNITS = ("(DEG)", "(MPa)", "(MPa)", "(K)", "(m^3)", "(kg)", "(J)", "(J/time)")


@pytest.fixture(scope="module")
def cycle():
    return manufactured_cycle("h2", GEOMETRY, HYDROGEN, lambda_air=2.0, rpm=2000.0, resolution_deg=0.5,
                              theta_range_deg=(-150.0, 130.0), wall_heat_transfer=WallHeatTransfer("hohenberg"),
                              wall_temperature_k=420.0)


def _table(cycle, *, shifts=(0.0,), names=NAMES, units=UNITS) -> str:
    """The cycle in the layout of version 3, repeated at every shift [deg]."""
    trace, case = cycle.case.trace, cycle.case
    theta = trace.crank_angle_deg
    heat = np.concatenate([[0.0], np.cumsum((cycle.gross_heat_release_j_per_deg[1:] + cycle.gross_heat_release_j_per_deg[:-1]) / 2.0
                                            * np.diff(theta))])
    lines = ["# CONVERGE Release 3.0.22/  Jun 11 2021       Run Date:Thu Jul  1 04:23:27 2021",
             "# column " + " ".join(str(i + 1) for i in range(len(names))), "# " + " ".join(names), "# " + " ".join(units), "#"]
    for k, shift in enumerate(shifts):
        for i in range(theta.size):
            row = (theta[i] + shift, trace.pressure_pa[i] / 1e6, trace.pressure_pa[i] / 1e6, trace.temperature_k[i], trace.volume_m3[i],
                   case.operating_point.trapped_mass_kg, heat[i] + k * heat[-1], cycle.gross_heat_release_j_per_deg[i])
            lines.append(" ".join(f"{v:.10e}" for v in row))
    return "\n".join(lines) + "\n"


class TestPublishedFile:
    """CONVERGE 4.0.3, two engine cycles, 2000 rev/min; every 16th row."""

    def test_cycles(self) -> None:
        first, second = (parse_converge_thermo(REAL, cycle=k) for k in (0, 1))
        raw = np.loadtxt(REAL)
        for data, centre in ((first, 0.0), (second, 720.0)):
            rows = np.abs(raw[:, 0] - centre) <= 200.0
            np.testing.assert_allclose(data.crank_angle_deg, raw[rows, 0] - centre, atol=1e-9)
            np.testing.assert_allclose(data.pressure_pa, raw[rows, 1] * 1e6, rtol=1e-12)
            np.testing.assert_array_equal(data.volume_m3, raw[rows, 7])
            np.testing.assert_array_equal(data.temperature_k, raw[rows, 4])
            np.testing.assert_array_equal(data.mass_kg, raw[rows, 8])
            assert data.accumulated_heat_release_j[0] == 0.0
            assert 700.0 < data.accumulated_heat_release_j[-1] < 850.0
            assert abs(data.crank_angle_deg[np.argmin(data.volume_m3)]) < 2.0
        assert first.source_units["pressure"] == "MPa"

    def test_a_cycle_must_be_selected(self) -> None:
        with pytest.raises(ForteParseError, match=r"-19\d.* to 9\d\d.* deg with 2 firing TDCs.*cycle = 0 or 1"):
            parse_converge_thermo(REAL)
        with pytest.raises(ForteParseError, match="no firing TDC at 1440 deg"):
            parse_converge_thermo(REAL, cycle=2)

    def test_columns_are_listed(self, capsys) -> None:
        matched = {f: c.header for c in inspect_columns(REAL) for f in c.matched_fields}
        assert matched == {"crank_angle": "Crank", "pressure": "Pressure", "volume": "Volume", "temperature": "Mean_Temp",
                           "trapped_mass": "Mass", "accumulated_heat_release": "Integrated_HR"}
        assert main(["inspect", str(REAL)]) == 0
        assert "Integrated_HR" in capsys.readouterr().out


class TestLayout:
    @pytest.mark.strict_audit
    def test_values(self, cycle) -> None:
        data = parse_converge_thermo(StringIO(_table(cycle)))
        trace = cycle.case.trace
        np.testing.assert_allclose(data.pressure_pa, trace.pressure_pa, rtol=1e-9)
        np.testing.assert_allclose(data.volume_m3, trace.volume_m3, rtol=1e-9)
        np.testing.assert_allclose(data.temperature_k, trace.temperature_k, rtol=1e-9)
        assert data.accumulated_heat_release_j[-1] == pytest.approx(cycle.total_heat_release_j, rel=1e-3)

    def test_accumulated_heat_release_starts_at_zero_in_every_cycle(self, cycle) -> None:
        text = _table(cycle, shifts=(0.0, 720.0))
        first, second = (parse_converge_thermo(StringIO(text), cycle=k) for k in (0, 1))
        np.testing.assert_allclose(second.accumulated_heat_release_j, first.accumulated_heat_release_j, atol=1e-6)
        np.testing.assert_allclose(second.crank_angle_deg, first.crank_angle_deg, atol=1e-6)

    def test_single_later_cycle_needs_no_selection(self, cycle) -> None:
        data = parse_converge_thermo(StringIO(_table(cycle, shifts=(1440.0,))))
        assert data.crank_angle_deg[0] == pytest.approx(-150.0)

    def test_limits_of_a_cycle(self) -> None:
        """A cycle holds the rows from -360 deg up to, but not including, +360 deg around its firing TDC."""
        rows = "\n".join(f"{angle} 1.0 1.0 500 1e-4 1e-4 0 0" for angle in range(-1100, 1101, 10))
        text = "\n".join(["# CONVERGE 4.0.3", "# " + " ".join(NAMES), "# " + " ".join(UNITS), rows])
        for cycle in (-1, 0, 1):
            theta = parse_converge_thermo(StringIO(text), cycle=cycle).crank_angle_deg
            assert (theta[0], theta[-1], theta.size) == (-360.0, 350.0, 72)
        with pytest.raises(ForteParseError, match="3 firing TDCs"):
            parse_converge_thermo(StringIO(text))

    def test_run_over_time(self, cycle) -> None:
        names, units = ("Time", *NAMES[1:]), ("(seconds)", *UNITS[1:])
        with pytest.raises(ForteParseError, match="'Time', not 'Crank'"):
            parse_converge_thermo(StringIO(_table(cycle, names=names, units=units)))

    def test_missing_column_and_unknown_unit(self, cycle) -> None:
        with pytest.raises(ForteParseError, match="volume"):
            parse_converge_thermo(StringIO(_table(cycle, names=tuple("Density" if n == "Volume" else n for n in NAMES))))
        with pytest.raises(UnitDetectionError, match="pressure"):
            parse_converge_thermo(StringIO(_table(cycle, units=("(DEG)", "(furlong)", *UNITS[2:]))))

    def test_damaged_files(self, cycle) -> None:
        text = _table(cycle)
        rows = text.splitlines()
        head, body = rows[:5], rows[5:]
        for broken, message in (("\n".join(head), "no data rows"), ("\n".join(body), "no header line"),
                                ("\n".join([*head, *body, body[-1] + " 1.0"]), "CONVERGE output"),
                                ("\n".join([*head, *(" ".join(b.split()[:-1]) for b in body)]), "8 column names but 7"),
                                ("\n".join([*head, *body, body[5]]), "increase from row to row"),
                                (text.replace(body[3].split()[1], "nan", 1), "NaN or infinite")):
            with pytest.raises(ForteParseError, match=message):
                parse_converge_thermo(StringIO(broken))
        with pytest.raises(PhysicalBoundsError, match="pressure must be > 0"):
            parse_converge_thermo(StringIO(text.replace(" " + body[3].split()[1], " -1.0", 1)))
        with pytest.raises(ForteParseError, match="0 firing TDCs.*None can be analyzed"):
            parse_converge_thermo(StringIO(_table(cycle, shifts=(200.0,))))


class TestCaseFile:
    TOML = """name = "converge"
source = "cfd"

[geometry]
bore_m = 0.0773
stroke_m = 0.0776
conrod_m = 0.1265
compression_ratio = 10.5

[operating_point]
rpm = 2000.0
fuel = "hydrogen"
lambda_air = 2.0
trapped_mass_kg = {mass}

[trace]
file = "thermo_region0.out"
format = "{fmt}"
{extra}
"""

    def _write(self, folder: Path, cycle, *, fmt: str = "converge_thermo", extra: str = "cycle = 1") -> Path:
        (folder / "thermo_region0.out").write_text(_table(cycle, shifts=(0.0, 720.0)), encoding="utf-8")
        text = self.TOML.format(mass=cycle.case.operating_point.trapped_mass_kg, fmt=fmt, extra=extra)
        (folder / "case.toml").write_text(text, encoding="utf-8")
        return folder

    @pytest.mark.strict_audit
    def test_analysis(self, cycle, tmp_path: Path) -> None:
        loaded = load_case(self._write(tmp_path, cycle))
        values = compute_cycle_metrics(loaded.case).values
        # The file has no wall heat loss, so the reference is the same cycle without it.
        reference = replace(cycle.case, trace=replace(cycle.case.trace, wall_heat_loss_j_per_deg=None))
        expected = compute_cycle_metrics(reference).values
        for key in ("imep_gross", "p_max", "ca50", "q_gross"):
            assert values[key] == pytest.approx(expected[key], rel=1e-5), key
        assert loaded.case.trace.wall_heat_loss_j_per_deg is None
        assert loaded.case.metadata["cycle"] == "1" and loaded.case.metadata["trace_format"] == "converge_thermo"

    @pytest.mark.parametrize(("fmt", "extra", "message"), [
        ("converge_thermo", "cycle = 1.5", "must be an integer"),
        ("converge_thermo", "cycle = true", "must be an integer"),
        ("csv", "cycle = 1", "needs format"),
        ("converge_thermo", "cycle = 1\nwall_heat_loss_sign = 1.0", "wall_heat_loss_sign"),
        ("converge_thermo", 'cycle = 1\ncolumns = { pressure = "Max_Pres" }', "columns"),
    ])
    def test_invalid_settings(self, cycle, tmp_path: Path, fmt: str, extra: str, message: str) -> None:
        with pytest.raises(CaseFileError, match=message):
            load_case(self._write(tmp_path, cycle, fmt=fmt, extra=extra))
