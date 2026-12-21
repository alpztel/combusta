"""Write the report figures shown in the README and on the documentation site.

Usage::

    python examples/make_readme_figures.py

All three figures come from manufactured cycles through the ordinary report functions, so
they show what ``combusta compare``, ``matched``, and ``prechamber`` produce. They are not
engineering results. Output goes to ``assets/`` (tracked).
"""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from combusta import (  # noqa: E402
    HYDROGEN,
    analyze_pre_chamber,
    make_product_mixture,
    make_reactant_mixture,
    manufactured_pre_chamber_cycle,
    pre_chamber_metrics,
)
from combusta.plotting import plot_pre_chamber  # noqa: E402
from combusta.prechamber import PreChamberGeometry  # noqa: E402
from combusta.report import FIGURE_FILE, SWEEP_FIGURE_FILE, write_comparison_report, write_matched_report  # noqa: E402
from examples.matched_sweep_demo import GEOMETRY, write_sweeps  # noqa: E402

ASSETS = ROOT / "assets"
CASES = Path(__file__).resolve().parent / "cases"
RPM = 2000.0


def pre_chamber_figure(path: Path) -> None:
    """Two-volume analysis of a manufactured cycle, from its zone temperatures."""
    geometry = PreChamberGeometry(volume_m3=1.0e-6, orifice_count=6, orifice_diameter_m=1.2e-3,
                                  discharge_coefficient=0.7)
    unburned = make_reactant_mixture(HYDROGEN, 2.0)
    cycle = manufactured_pre_chamber_cycle(GEOMETRY, geometry, HYDROGEN, lambda_air=2.0, rpm=RPM,
                                           composition="burned_unburned", pc_energy_fraction=0.01,
                                           combustion_efficiency=0.9)
    result = analyze_pre_chamber(
        cycle.crank_angle_deg, cycle.pre_chamber_pressure_pa, cycle.main_chamber_pressure_pa,
        cycle.main_chamber_volume_m3, geometry, rpm=RPM, mixture_pc=unburned, mixture_mc=unburned,
        burned_mixture=make_product_mixture(HYDROGEN, 2.0),
        pre_chamber_temperature_k=cycle.pre_chamber_temperature_k,
        main_chamber_temperature_k=cycle.main_chamber_temperature_k,
        main_chamber_dv_dtheta_m3_per_deg=cycle.main_chamber_dv_dtheta_m3_per_deg,
    )
    metrics = pre_chamber_metrics(result, rpm=RPM)
    plot_pre_chamber(
        result.crank_angle_deg, cycle.pre_chamber_pressure_pa, cycle.main_chamber_pressure_pa,
        result.transfer_rate_kg_per_deg * 6.0 * RPM, result.dq_pc_gross_j_per_deg, result.dq_mc_gross_j_per_deg,
        jet_window_deg=(metrics.jet_start_deg, metrics.jet_end_deg), theta_limits_deg=(-40.0, 50.0),
        title="Synthetic pre-chamber cycle", save_path=path, dpi=200,
    )


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        write_comparison_report([CASES / "synthetic_slow_burn", CASES / "synthetic_fast_burn"], work / "compare")
        write_matched_report(write_sweeps(work / "sweeps"), work / "matched", ca50_deg=8.0)
        (ASSETS / "case_comparison.png").write_bytes((work / "compare" / FIGURE_FILE).read_bytes())
        (ASSETS / "matched_sweep.png").write_bytes((work / "matched" / SWEEP_FIGURE_FILE).read_bytes())
    pre_chamber_figure(ASSETS / "prechamber_analysis.png")
    print(f"wrote case_comparison.png, matched_sweep.png, and prechamber_analysis.png to {ASSETS}")


if __name__ == "__main__":
    main()
