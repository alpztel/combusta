"""Exhaust emissions given as mole fractions (ppm) in case files (issue #23).

Checks:

- round trip ppm -> mass -> ppm on wet and dry basis for hydrogen and iso-octane;
- a dry-basis value gives (1 - x_H2O) times the mass of the same wet-basis value;
- the [emissions_ppm] table of a case file gives the same masses as
  species_mass_from_mole_fraction, the same emission index as a mass input, and the
  report shows the unit each species was given in;
- invalid tables are rejected with the reason.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Literal

import pytest

from combusta import (
    HYDROGEN,
    CaseFileError,
    SliderCrankGeometry,
    exhaust_composition,
    load_case,
    manufactured_cycle,
    mole_fraction_from_species_mass,
    species_mass_from_mole_fraction,
    write_case_directory,
)
from combusta.thermo.fuels import ISO_OCTANE

GEOM = SliderCrankGeometry(bore_m=0.086, stroke_m=0.086, conrod_m=0.145, compression_ratio=12.0)


@pytest.mark.unit
class TestConversion:
    @pytest.mark.parametrize(("fuel", "lam"), [(HYDROGEN, 2.0), (ISO_OCTANE, 1.0)])
    @pytest.mark.parametrize("basis", ["wet", "dry"])
    @pytest.mark.parametrize("species", ["NOx", "CO", "H2", "NH3"])
    def test_round_trip(self, fuel, lam: float, basis: Literal["wet", "dry"], species: str) -> None:
        mass = species_mass_from_mole_fraction(350.0e-6, species, fuel=fuel, lambda_air=lam, fuel_mass_kg=2.0e-5,
                                               basis=basis)
        x = mole_fraction_from_species_mass(mass, species, fuel=fuel, lambda_air=lam, fuel_mass_kg=2.0e-5, basis=basis)
        assert x == pytest.approx(350.0e-6, rel=1e-12)

    def test_dry_basis_factor(self) -> None:
        kw = {"fuel": HYDROGEN, "lambda_air": 2.0, "fuel_mass_kg": 8.0e-6}
        wet = species_mass_from_mole_fraction(500.0e-6, "NOx", basis="wet", **kw)
        dry = species_mass_from_mole_fraction(500.0e-6, "NOx", basis="dry", **kw)
        x_h2o = exhaust_composition(HYDROGEN, 2.0, 8.0e-6).water_mole_fraction
        assert dry == pytest.approx(wet * (1.0 - x_h2o), rel=1e-12)

    def test_validation(self) -> None:
        with pytest.raises(KeyError):
            mole_fraction_from_species_mass(1e-8, "XYZ", fuel=HYDROGEN, lambda_air=2.0, fuel_mass_kg=8.0e-6)
        bad_basis: str = "moist"
        with pytest.raises(ValueError, match="basis"):
            mole_fraction_from_species_mass(1e-8, "NO", fuel=HYDROGEN, lambda_air=2.0, fuel_mass_kg=8.0e-6,
                                            basis=bad_basis)  # type: ignore[arg-type]


@pytest.fixture(scope="module")
def h2_case():
    case = manufactured_cycle("h2", GEOM, HYDROGEN, lambda_air=2.0, rpm=2000.0).case
    assert case.operating_point.fuel_mass_per_cycle_kg is not None
    return case


def write(case, tmp_path, table: str):
    path = write_case_directory(case, tmp_path / case.name, trace_format="csv", fuel_key="hydrogen")
    path.write_text(path.read_text(encoding="utf-8") + "\n" + table, encoding="utf-8")
    return path


@pytest.mark.unit
class TestCaseFile:
    def test_ppm_table(self, h2_case, tmp_path) -> None:
        path = write(h2_case, tmp_path, '[emissions_ppm]\nbasis = "dry"\nNOx = 412.0\nH2 = 1500.0\n')
        loaded = load_case(path)
        op = h2_case.operating_point
        for species, ppm in (("NOx", 412.0), ("H2", 1500.0)):
            expected = species_mass_from_mole_fraction(ppm * 1e-6, species, fuel=op.fuel, lambda_air=op.lambda_air,
                                                       fuel_mass_kg=op.fuel_mass_per_cycle_kg, basis="dry")
            assert loaded.case.emissions_kg_per_cycle[species] == pytest.approx(expected, rel=1e-12)
        assert loaded.case.metadata["emission_source:NOx"] == "412 ppm (dry)"

    def test_same_metrics_as_mass_input(self, h2_case, tmp_path) -> None:
        from combusta import compute_cycle_metrics

        a = load_case(write(h2_case, tmp_path / "a", '[emissions_ppm]\nbasis = "wet"\nNOx = 300.0\n')).case
        mass = a.emissions_kg_per_cycle["NOx"]
        b = load_case(write(h2_case, tmp_path / "b", f"[emissions_kg_per_cycle]\nNOx = {mass!r}\n")).case
        ma, mb = compute_cycle_metrics(a).values, compute_cycle_metrics(b).values
        assert ma["ei_NOx"] == pytest.approx(mb["ei_NOx"], rel=1e-12)
        assert ma["is_NOx"] == pytest.approx(mb["is_NOx"], rel=1e-12)

    def test_report_shows_source_units(self, h2_case, tmp_path) -> None:
        from combusta import write_comparison_report

        p1 = write(h2_case, tmp_path / "a", '[emissions_ppm]\nbasis = "dry"\nNOx = 412.0\n')
        other = replace(h2_case, name="h2b")
        p2 = write(other, tmp_path / "b", "[emissions_kg_per_cycle]\nNOx = 2.0e-8\n")
        report = write_comparison_report([p1, p2], tmp_path / "out", figure=False)
        text = report.report_path.read_text(encoding="utf-8")
        assert "| h2 | NOx | 412 ppm (dry) |" in text and "| h2b | NOx | 2e-08 kg per cycle |" in text

    @pytest.mark.parametrize(("table", "message"), [
        ("[emissions_ppm]\nNOx = 400.0\n", "basis"),
        ('[emissions_ppm]\nbasis = "dry"\nXYZ = 400.0\n', "unknown species"),
        ('[emissions_ppm]\nbasis = "dry"\nNOx = -1.0\n', "NOx"),
        ('[emissions_kg_per_cycle]\nNOx = 1e-8\n[emissions_ppm]\nbasis = "dry"\nNOx = 400.0\n', "also given"),
    ])
    def test_rejected(self, h2_case, tmp_path, table: str, message: str) -> None:
        with pytest.raises(CaseFileError, match=message):
            load_case(write(h2_case, tmp_path, table))

    def test_needs_fuel_mass(self, h2_case, tmp_path) -> None:
        op = replace(h2_case.operating_point, fuel_mass_per_cycle_kg=None)
        path = write(replace(h2_case, operating_point=op), tmp_path, '[emissions_ppm]\nbasis = "wet"\nNOx = 400.0\n')
        with pytest.raises(CaseFileError, match="fuel_mass_per_cycle_kg"):
            load_case(path)
