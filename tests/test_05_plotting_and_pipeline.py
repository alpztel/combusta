"""Comprehensive unit and strict audit tests for plotting/ and end-to-end pipeline."""

from __future__ import annotations

import importlib
import os
from pathlib import Path
import subprocess
import sys

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest

from combusta import load_case
from combusta.plotting import (
    AltitudeSprayPlotCase,
    plot_altitude_spray_comparison,
    plot_gci_convergence,
    plot_pv_log_diagram,
    plot_thermo_diagnostics,
)
from combusta.spray import (
    hiroyasu_arai_penetration,
    naber_siebers_penetration,
)
from combusta.thermo import (
    SliderCrankGeometry,
    compute_heat_release,
    extract_burn_fractions,
)
from combusta.vv import compute_gci

matplotlib.use("Agg")


def png_size(path: Path) -> tuple[int, int]:
    """Width and height in pixels from the PNG header, which must be valid."""
    head = path.read_bytes()[:24]
    assert head[:8] == b"\x89PNG\r\n\x1a\n" and head[12:16] == b"IHDR", path
    return int.from_bytes(head[16:20], "big"), int.from_bytes(head[20:24], "big")


@pytest.mark.unit
class TestUnitPlottingAndPipeline:
    """Unit tests for headless 300-DPI publication visualizers."""

    def test_publication_plots_render_300dpi_png(self, tmp_path: Path) -> None:
        """Verify all four SAE/IEEE plotting routines export non-empty 300-DPI PNGs."""
        geom = SliderCrankGeometry(
            bore_m=0.085,
            stroke_m=0.090,
            conrod_m=0.155,
            compression_ratio=16.5,
        )
        theta = np.linspace(-180.0, 180.0, 721, dtype=np.float64)
        kin = geom.evaluate(theta)

        p_mot = 1.8e5 * ((float(kin.volume_m3[0]) / kin.volume_m3) ** 1.35)
        comb_bump = 3.2e6 * np.exp(-0.5 * ((theta - 12.0) / 14.0) ** 2) * (theta > -10.0)
        pressure_pa = p_mot + comb_bump

        hrr = compute_heat_release(
            theta,
            pressure_pa,
            kin.volume_m3,
            dv_dtheta_m3_per_deg=kin.dv_dtheta_m3_per_deg,
            gamma=1.35,
            dq_ht_j_per_deg=np.full_like(theta, 1.5),
        )
        burn = extract_burn_fractions(theta, hrr.dq_net_j_per_deg, start_deg=-10.0, end_deg=55.0)

        p1 = tmp_path / "thermo.png"
        p2 = tmp_path / "pv_log.png"
        p3 = tmp_path / "spray.png"
        p4 = tmp_path / "gci.png"

        plot_thermo_diagnostics(theta, pressure_pa, hrr, burn, save_path=p1, dpi=300)
        plot_pv_log_diagram(kin.volume_m3, pressure_pa, theta, save_path=p2, dpi=300)

        t_s = np.linspace(1.0e-6, 0.8e-3, 120, dtype=np.float64)
        ha = hiroyasu_arai_penetration(
            t_s,
            delta_p_pa=100.0e6,
            rho_liquid_kg_m3=810.0,
            rho_gas_kg_m3=14.0,
            nozzle_diameter_m=90.0e-6,
        )
        ns = naber_siebers_penetration(
            t_s,
            delta_p_pa=100.0e6,
            rho_liquid_kg_m3=810.0,
            rho_gas_kg_m3=14.0,
            nozzle_diameter_m=90.0e-6,
            spray_angle_deg=19.0,
        )
        case = AltitudeSprayPlotCase(
            label="15,000 ft",
            rho_gas_kg_m3=14.0,
            time_s=t_s,
            hiroyasu_penetration_m=ha.penetration_m,
            siebers_penetration_m=ns.penetration_m,
            cfd_time_s=t_s[::12],
            cfd_penetration_m=ha.penetration_m[::12],
            impingement_time_s=0.68e-3,
        )
        plot_altitude_spray_comparison([case], wall_distance_m=0.038, save_path=p3, dpi=300)

        gci = compute_gci(10.0 + 2.5 * 1.0, 10.0 + 2.5 * 2.25, 10.0 + 2.5 * 5.0625, r21=1.5, r32=1.5)
        plot_gci_convergence(gci, save_path=p4, dpi=300)

        for png_file in (p1, p2, p3, p4):
            assert min(png_size(png_file)) > 1_400  # at least 4.7 in at 300 dpi
            assert png_file.stat().st_size > 15_000
        assert plt.get_fignums() == []  # the figures are not registered with pyplot


@pytest.mark.strict_audit
def test_altitude_demo_reproduces_the_documented_table_and_figures(tmp_path: Path) -> None:
    """The example runs as a script; its summary has the numbers of the documented table."""
    root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [sys.executable, str(root / "examples" / "altitude_sweep_demo.py"), "--out", str(tmp_path)],
        env={**os.environ, "MPLBACKEND": "Agg"}, capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, f"altitude_sweep_demo.py failed:\n{proc.stderr}"
    for name in ("thermo_diagnostics", "pv_log_diagram", "altitude_spray_comparison", "gci_convergence"):
        assert min(png_size(tmp_path / f"{name}.png")) > 1_400, name

    def rows(text: str) -> dict[str, list[str]]:
        cells = [[c.strip() for c in line.strip("|").split("|")] for line in text.splitlines() if line.startswith("|")]
        return {c[0].split(" (")[0]: c[1:] for c in cells if c[0].startswith(("Sea level", "15,000", "30,000"))}

    printed, documented = rows(proc.stdout), rows((root / "docs" / "altitude-example.md").read_text(encoding="utf-8"))
    assert set(printed) == set(documented) and len(printed) == 3
    for altitude, cells in documented.items():
        shown = printed[altitude]
        # The page leaves out the tip arrival and the closure error, which it states in the text.
        assert [c.replace("\u2212", "-") for c in cells] == shown[:8] + shown[9:10], altitude
        assert float(shown[10]) < 0.01


@pytest.mark.strict_audit
def test_committed_example_cases_come_from_the_generator(tmp_path: Path, monkeypatch) -> None:
    """Stale traces in ``examples/cases`` once showed 110 % heat release for the current model."""
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root))
    module = importlib.import_module("examples.make_example_cases")
    monkeypatch.setattr(module, "OUT", tmp_path)
    module.main()
    for name in ("synthetic_slow_burn", "synthetic_fast_burn"):
        new, old = load_case(tmp_path / name), load_case(root / "examples" / "cases" / name)
        assert new.case.geometry == old.case.geometry
        for key in ("rpm", "lambda_air", "fuel_mass_per_cycle_kg", "trapped_mass_kg"):
            # The last digit depends on the NumPy version.
            assert getattr(new.case.operating_point, key) == pytest.approx(getattr(old.case.operating_point, key), rel=1e-12)
        np.testing.assert_allclose(new.case.trace.pressure_pa, old.case.trace.pressure_pa, rtol=1e-7)
