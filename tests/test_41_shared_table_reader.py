"""One table reader for all formats (issue #56), and the removal of deprecated names (issue #55).

The error messages were recorded with the separate readers of 0.5.0 and must not change.
"""

from __future__ import annotations

import inspect
from io import StringIO

import numpy as np
import pytest

import combusta
from combusta import (
    CombustaError,
    ForteParseError,
    UnitDetectionError,
    hardenberg_hase_delay,
    load_ecn_spray_data,
    parse_cycles_csv,
    parse_spray_csv,
    parse_trace_csv,
)

TRACE = "Crank Angle [deg],Pressure [bar]\n"
ECN = "Time [ms],Vapor Penetration [mm]\n"


@pytest.mark.unit
class TestMessages:
    @pytest.mark.parametrize("text, message", [
        (TRACE, "CSV contains insufficient header/data rows."),
        ("CA,P\ndeg,bar\n", "CSV contains header and unit rows but zero numeric rows."),
        (TRACE + "0,1\n1,x\n", "Non-numeric entries detected in data block: "),
        (TRACE + "0,1,2\n1,1,2\n", "Column count mismatch: 2 headers vs 3 data columns."),
        (TRACE + "0,1\n1,nan\n", "Column 'pressure' contains NaN or infinite values."),
    ])
    def test_comma_separated_tables(self, text: str, message: str) -> None:
        for reader in (parse_trace_csv, parse_cycles_csv, parse_spray_csv):
            with pytest.raises(ForteParseError) as error:
                reader(StringIO(text))
            assert str(error.value).startswith(message), reader.__name__

    @pytest.mark.parametrize("text, message", [
        (ECN, "ECN dataset contains insufficient header/data rows."),
        ("Time S\n[ms] [mm]\n", "ECN dataset contains header and unit rows but zero numeric rows."),
        (ECN + "0,1\n1,x\n", "Non-numeric entries in ECN data table: "),
        (ECN + "0,1,2\n1,1,2\n", "ECN column count mismatch: 2 headers vs 3 columns."),
        (ECN + "0,1\n1,nan\n", "ECN column 'vapor_penetration' contains NaN or infinite values."),
        ("Weight [ms],S [mm]\n0,1\n", "Required ECN 'time' column not found. Checked aliases: ('time', 't', "),
    ])
    def test_ecn_tables(self, text: str, message: str) -> None:
        with pytest.raises(ForteParseError) as error:
            load_ecn_spray_data(StringIO(text))
        assert str(error.value).startswith(message)

    def test_units(self) -> None:
        with pytest.raises(UnitDetectionError, match=r"^Column 'pressure' \(pressure\) has missing or invalid unit 'x'\. "
                                                     r"Expected one of \["):
            parse_trace_csv(StringIO("CA [deg],Pressure [x]\n0,1\n"))
        with pytest.raises(UnitDetectionError, match=r"^ECN column 's' \(vapor_penetration\) has missing/invalid unit ''\. "
                                                     r"Expected one of \["):
            load_ecn_spray_data(StringIO("Time [ms],S\n0,1\n"))


@pytest.mark.unit
class TestEcnLayouts:
    @pytest.mark.parametrize("text", [
        "# Spray A\n% 900 K\nTime [ms],Vapor Penetration [mm]\n0.0,0.0\n0.5,20.0\n",
        "Time  S\n[ms]  [mm]\n  0.0   0.0\n  0.5   20.0\n",
        "Time,S\n(ms),(mm)\n0.0, 0.0\n0.5, 20.0\n",
    ])
    def test_delimiters_comments_and_unit_rows(self, text: str) -> None:
        data = load_ecn_spray_data(StringIO(text))
        assert data.vapor_penetration_m is not None
        np.testing.assert_allclose(data.time_s, [0.0, 5.0e-4])
        np.testing.assert_allclose(data.vapor_penetration_m, [0.0, 0.02])

    def test_percent_lines_are_comments_in_ecn_files_only(self) -> None:
        with pytest.raises(ForteParseError):
            parse_trace_csv(StringIO("% note\n" + TRACE + "0,1\n1,1\n"))

    def test_an_empty_cell_in_the_first_row_is_an_error(self) -> None:
        """The row was taken for a unit row and dropped without a message."""
        with pytest.raises(ForteParseError, match="'liquid_penetration' contains NaN"):
            load_ecn_spray_data(StringIO("Time [ms],Liquid Penetration [mm],S [mm]\n0.1,,3\n0.2,1,4\n0.3,1,5\n"))

    def test_a_repeated_header_does_not_replace_the_first_column(self) -> None:
        data = load_ecn_spray_data(StringIO("Time [ms],S [mm],S [mm]\n0.1,1,7\n0.2,2,8\n"))
        assert data.vapor_penetration_m is not None
        np.testing.assert_allclose(data.vapor_penetration_m, [0.001, 0.002])


@pytest.mark.unit
def test_public_import_paths_are_kept() -> None:
    from combusta.io import ColumnMap, ColumnSpec, forte_parser

    assert combusta.ColumnSpec is ColumnSpec is forte_parser.ColumnSpec
    assert forte_parser.ColumnMap is ColumnMap


@pytest.mark.unit
class TestRemovedNames:
    def test_pressure_coupling(self) -> None:
        assert "pressure_coupling" not in inspect.signature(hardenberg_hase_delay).parameters

    def test_old_exception_name(self) -> None:
        assert not hasattr(combusta, "ValidationAssistantError") and "ValidationAssistantError" not in combusta.__all__
        assert issubclass(ForteParseError, CombustaError)
