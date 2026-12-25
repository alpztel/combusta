"""Command-line interface: ``combusta inspect``, ``compare``, ``matched``, ``prechamber``, ``measurement``, ``validate``,
``validate-sweep``, ``multicycle``, ``calibrate``, ``grid``.

``combusta inspect FILE`` lists the columns of a CSV export, their units, and the
canonical fields they are matched to; use it on the first file of a new format and
put the result into ``[trace.columns]`` of the case file.

``combusta compare CASE CASE [...]`` loads case files, compares them, and writes a
Markdown report, a metrics CSV, a LaTeX table (``table.tex``), and an overlay figure
(see :mod:`combusta.report`). ``--figure-format pdf|svg`` writes vector figures for
``compare``, ``matched``, and ``prechamber``.

``combusta matched CASE ... (--ca50 DEG | --mbt)`` groups case files by their
``configuration`` key into spark-timing sweeps and compares the configurations at
matched CA50 or at their own MBT timing (see :mod:`combusta.sweep`).

``combusta prechamber CASE`` runs the two-volume pre-chamber analysis of a case file
with a ``[pre_chamber]`` table (see :mod:`combusta.prechamber`).

``combusta measurement CASE`` propagates pressure-measurement errors (TDC phasing,
pegging offset, gain, noise, optionally thermal shock) and the uncertainty
of compression ratio, wall heat loss, wall temperature, trapped mass, and air-excess ratio into the cycle metrics (see
:mod:`combusta.measurement`).

``combusta validate SIMULATION EXPERIMENT`` compares a simulation with an experiment following
ASME V&V 20: comparison error, validation uncertainty with the origin of every part, and the
metrics for which information is missing (see :mod:`combusta.case_validation`).

``combusta validate-sweep --simulations CASE ... --experiments CASE ...`` does this at several operating
points, matched by the ``validation_point`` key of the case files, and gives the mean and the slope of the
comparison error over the varied quantity (see :mod:`combusta.validation_sweep`).

``combusta multicycle CASE`` analyzes a recording of many cycles: pegging as stated in the case
file, statistics, misfire classification, and convergence of the COV (see :mod:`combusta.multicycle`),
on request also knock statistics (see :mod:`combusta.knock`).

``combusta grid RUN RUN RUN [...]`` evaluates a grid or time-step study: runs of one operating
point with a ``[discretization]`` table. It reports the convergence of every metric and writes
the ``[uncertainty]`` table of the finest run (see :mod:`combusta.grid_study`).

``combusta calibrate CASE [...]`` fits the factor on the wall heat-transfer correlation to the
fuel energy of the cases and writes a ``[wall_heat_transfer]`` table (see :mod:`combusta.calibration`).
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import glob
from pathlib import Path
import sys

from combusta.calibration import CALIBRATION_SOURCES, CalibrationUncertainty
from combusta.exceptions import CombustaError
from combusta.measurement import ALL_SOURCE_LABELS
from combusta.validation_sweep import SWEEP_QUANTITIES


def _inspect(args: argparse.Namespace) -> int:
    from combusta.io.forte_parser import DYNAMIC_FIELDS, SPRAY_FIELDS, THERMO_FIELDS, inspect_columns
    from combusta.io.trace_csv import TRACE_FIELDS

    tables = {"thermo": THERMO_FIELDS, "spray": SPRAY_FIELDS, "dynamic": DYNAMIC_FIELDS, "trace": TRACE_FIELDS}
    fields = None if args.kind == "all" else tables[args.kind]
    infos = inspect_columns(args.file, fields)
    width = max(len(i.header) for i in infos)
    print(f"{len(infos)} columns in {args.file}\n")
    print(f"{'header':<{width}}  {'name':<24} {'unit':<10} matched field(s)")
    for info in infos:
        matched = ", ".join(info.matched_fields) or "-"
        print(f"{info.header:<{width}}  {info.name:<24} {info.unit or '-':<10} {matched}")
    print("\nUnmatched or unit-less columns can be mapped in case.toml, e.g.\n"
          "[trace.columns]\npressure = { column = \"<header>\", unit = \"MPa\" }")
    return 0


def _compare(args: argparse.Namespace) -> int:
    from combusta.report import write_comparison_report

    baseline: int | str = args.baseline if args.baseline is not None else 0
    report = write_comparison_report(
        args.cases,
        args.out,
        baseline=baseline,
        figure=not args.no_figure,
        combustion_window_deg=(float(args.combustion_window[0]), float(args.combustion_window[1])),
        gross_window_deg=(float(args.gross_window[0]), float(args.gross_window[1])),
        revolutions_per_cycle=int(args.revolutions),
        figure_format=args.figure_format,
        measurement=args.measurement,
        shared_errors=tuple(args.shared_errors),
        coverage_factor=args.coverage_factor,
        noise_samples=args.noise_samples,
    )
    print(report.comparison.to_markdown())
    if report.warnings:
        print("\nData checks:")
        for w in report.warnings:
            print(f"  - {w}")
    print(f"\nWrote {report.report_path}, {report.metrics_path}, {report.table_path}"
          + ("" if args.no_figure else f", {report.figure_path}"))
    return 0


def _matched(args: argparse.Namespace) -> int:
    from combusta.report import write_matched_report

    baseline: int | str = args.baseline if args.baseline is not None else 0
    report = write_matched_report(
        args.cases,
        args.out,
        ca50_deg=args.ca50,
        at_mbt=args.mbt,
        baseline=baseline,
        fit_points=args.fit_points,
        figure=not args.no_figure,
        combustion_window_deg=(float(args.combustion_window[0]), float(args.combustion_window[1])),
        gross_window_deg=(float(args.gross_window[0]), float(args.gross_window[1])),
        revolutions_per_cycle=int(args.revolutions),
        figure_format=args.figure_format,
        measurement=args.measurement,
        shared_errors=tuple(args.shared_errors),
        coverage_factor=args.coverage_factor,
        noise_samples=args.noise_samples,
    )
    print(report.comparison.to_markdown())
    if report.warnings:
        print("\nData checks:")
        for w in report.warnings:
            print(f"  - {w}")
    print(f"\nWrote {report.report_path}, {report.metrics_path}, {report.table_path}"
          + ("" if args.no_figure else f", {report.figure_path}"))
    return 0


def _prechamber(args: argparse.Namespace) -> int:
    from combusta.report import write_pre_chamber_report

    report = write_pre_chamber_report(
        args.case, args.out,
        window_deg=(float(args.window[0]), float(args.window[1])),
        figure=not args.no_figure,
        figure_format=args.figure_format,
        reference_window_deg=None if args.reference_window is None else (
            float(args.reference_window[0]), float(args.reference_window[1])),
        offset_uncertainty_pa=args.offset_uncertainty,
    )
    print(report.markdown)
    print(f"\nWrote {report.report_path}, {report.metrics_path}"
          + ("" if args.no_figure else f", {report.figure_path}"))
    return 0


def _measurement(args: argparse.Namespace) -> int:
    from combusta.input_uncertainty import AnalysisInputUncertainty
    from combusta.measurement import PressureMeasurementUncertainty
    from combusta.report import write_measurement_report

    from combusta.thermal_shock import THERMAL_SHOCK_CORRELATIONS

    given: dict[str, object] = {
        k: v for k, v in (("tdc_offset_deg", args.tdc), ("pegging_offset_pa", args.offset),
                          ("gain_relative", args.gain), ("noise_pa", args.noise)) if v is not None}
    if args.thermal_shock is not None:
        given["thermal_shock"] = THERMAL_SHOCK_CORRELATIONS[args.thermal_shock]
    inputs = PressureMeasurementUncertainty(**given) if given else None  # type: ignore[arg-type]
    stated = {
        "compression_ratio": args.compression_ratio_uncertainty,
        "wall_heat_loss_relative": args.wall_heat_loss_uncertainty,
        "wall_temperature_k": args.wall_temperature_uncertainty,
        "trapped_mass_relative": args.trapped_mass_uncertainty,
        "lambda_air_relative": args.lambda_uncertainty,
    }
    analysis_inputs = AnalysisInputUncertainty(**stated) if any(v is not None for v in stated.values()) else None
    report = write_measurement_report(
        args.case, args.out, inputs=inputs, analysis_inputs=analysis_inputs, n_samples=args.samples, seed=args.seed,
        savgol_window=args.savgol,
        combustion_window_deg=(float(args.combustion_window[0]), float(args.combustion_window[1])),
        gross_window_deg=(float(args.gross_window[0]), float(args.gross_window[1])),
        revolutions_per_cycle=int(args.revolutions),
    )
    print(report.result.to_markdown())
    print(f"\nWrote {report.report_path}, {report.metrics_path}")
    return 0


def _validate(args: argparse.Namespace) -> int:
    from combusta.report import write_validation_report

    report = write_validation_report(
        args.simulation, args.experiment, args.out,
        coverage_factor=args.coverage_factor,
        numerical_coverage_factor=args.numerical_coverage_factor,
        combustion_window_deg=(float(args.combustion_window[0]), float(args.combustion_window[1])),
        gross_window_deg=(float(args.gross_window[0]), float(args.gross_window[1])),
        revolutions_per_cycle=int(args.revolutions),
    )
    print(report.validation.to_markdown())
    if report.validation.incomplete:
        print("\nNot enough information:\n")
        print(report.validation.incomplete_markdown())
    if report.warnings:
        print("\nData checks:")
        for w in report.warnings:
            print(f"  - {w}")
    print(f"\nWrote {report.report_path}, {report.metrics_path}")
    return 0


def _validate_sweep(args: argparse.Namespace) -> int:
    from combusta.report import write_validation_sweep_report

    report = write_validation_sweep_report(
        args.simulations, args.experiments, args.out,
        over=args.over, independent_errors=args.independent_errors,
        coverage_factor=args.coverage_factor, numerical_coverage_factor=args.numerical_coverage_factor,
        figure=not args.no_figure, figure_format=args.figure_format,
        combustion_window_deg=(float(args.combustion_window[0]), float(args.combustion_window[1])),
        gross_window_deg=(float(args.gross_window[0]), float(args.gross_window[1])),
        revolutions_per_cycle=int(args.revolutions),
    )
    print(report.sweep.to_markdown())
    if report.warnings:
        print("\nData checks:")
        for w in report.warnings:
            print(f"  - {w}")
    written = [p for p in (report.report_path, report.metrics_path, report.trends_path, report.figure_path) if p is not None]
    print("\nWrote " + ", ".join(map(str, written)))
    return 0


def _multicycle(args: argparse.Namespace) -> int:
    from combusta.report import write_multicycle_report

    band = None if args.knock_band is None else (float(args.knock_band[0]), float(args.knock_band[1]))
    report = write_multicycle_report(
        args.case, args.out,
        misfire_fraction=args.misfire_fraction, partial_burn_fraction=args.partial_burn_fraction,
        cov_tolerance=args.cov_tolerance,
        knock_band_hz="auto" if args.knock_band_auto else band, knock_threshold_pa=args.knock_threshold,
        figure=not args.no_figure, figure_format=args.figure_format,
        combustion_window_deg=(float(args.combustion_window[0]), float(args.combustion_window[1])),
        gross_window_deg=(float(args.gross_window[0]), float(args.gross_window[1])),
        revolutions_per_cycle=int(args.revolutions),
    )
    print(report.result.to_markdown())
    if report.knock is not None:
        print(f"\nKnock:\n\n{report.knock.to_markdown()}")
    if report.warnings:
        print("\nData checks:")
        for w in report.warnings:
            print(f"  - {w}")
    print(f"\nWrote {report.report_path}, {report.statistics_path}, {report.cycles_path}"
          + ("" if args.no_figure else f", {report.figure_path}"))
    return 0


def _calibrate(args: argparse.Namespace) -> int:
    from combusta.report import write_calibration_report

    report = write_calibration_report(
        args.cases, args.out,
        uncertainty=CalibrationUncertainty(
            fuel_mass_relative=args.fuel_mass_uncertainty, trapped_mass_relative=args.trapped_mass_uncertainty,
            combustion_efficiency=args.combustion_efficiency_uncertainty, wall_temperature_k=args.wall_temperature_uncertainty),
        shared_errors=() if args.independent_errors else tuple(CALIBRATION_SOURCES),
        accept_implausible=args.accept_implausible,
        combustion_window_deg=(float(args.combustion_window[0]), float(args.combustion_window[1])),
        gross_window_deg=(float(args.gross_window[0]), float(args.gross_window[1])),
    )
    result = report.calibration
    print(result.to_markdown())
    print(f"\nFactor {result.multiplier:.3f}: {result.origin}")
    if result.warnings:
        print("\nFindings:")
        for w in result.warnings:
            print(f"  - {w}")
    written = [str(p) for p in (report.report_path, report.points_path, report.table_path) if p is not None]
    print(f"\nWrote {', '.join(written)}")
    if report.table_path is None:
        print("The factor is implausible, so no [wall_heat_transfer] table was written (--accept-implausible writes it).")
    return 0


def _grid(args: argparse.Namespace) -> int:
    from combusta.report import write_grid_report

    report = write_grid_report(
        args.cases, args.out,
        formal_order=args.formal_order, formal_time_order=args.formal_time_order,
        figure=not args.no_figure, figure_format=args.figure_format,
        combustion_window_deg=(float(args.combustion_window[0]), float(args.combustion_window[1])),
        gross_window_deg=(float(args.gross_window[0]), float(args.gross_window[1])),
        revolutions_per_cycle=int(args.revolutions),
    )
    print(report.study.to_markdown() if report.study.results else "No metric could be evaluated.")
    for title, entries in (("Findings", report.study.findings), ("Data checks", report.warnings)):
        if entries:
            print(f"\n{title}:")
            for entry in entries:
                print(f"  - {entry}")
    written = [p for p in (report.report_path, report.data_path, report.table_path, report.figure_path) if p is not None]
    print("\nWrote " + ", ".join(map(str, written)))
    if report.table_path is None:
        print("No metric has an uncertainty, so no [uncertainty] table was written.")
    return 0


def _add_analysis_options(p: argparse.ArgumentParser) -> None:
    p.add_argument("--baseline", help="Baseline name (default: the first).")
    p.add_argument("--combustion-window", nargs=2, type=float, default=(-40.0, 90.0),
                   metavar=("START", "END"), help="Burn-fraction window [deg ATDC].")
    p.add_argument("--gross-window", nargs=2, type=float, default=(-180.0, 180.0),
                   metavar=("START", "END"), help="Gross indicated work window [deg ATDC].")
    p.add_argument("--revolutions", type=int, choices=(1, 2), default=2,
                   help="Crank revolutions per cycle (2 = four-stroke).")
    p.add_argument("--no-figure", action="store_true", help="Do not write the figure.")
    _add_figure_format(p)


def _add_measurement_options(p: argparse.ArgumentParser) -> None:
    p.add_argument("--measurement", action="store_true",
                   help="Include the [measurement] and [input_uncertainty] tables of the cases in the "
                        "significance test.")
    p.add_argument("--shared-errors", nargs="+", default=[], metavar="SOURCE",
                   choices=("tdc", "offset", "gain", "thermal_shock", "compression_ratio", "wall_heat_loss",
                            "wall_temperature", "trapped_mass", "lambda_air"),
                   help="Errors common to all cases or configurations: tdc, offset, gain, thermal_shock, "
                        "compression_ratio, wall_heat_loss, wall_temperature, trapped_mass, lambda_air.")
    p.add_argument("--coverage-factor", type=float, default=2.0, metavar="K",
                   help="Factor from standard to expanded measurement uncertainty (default 2).")
    p.add_argument("--noise-samples", type=int, default=200, metavar="M",
                   help="Monte Carlo trials for the noise of each case (default 200).")


def _add_figure_format(p: argparse.ArgumentParser) -> None:
    p.add_argument("--figure-format", choices=("png", "pdf", "svg"), default="png",
                   help="Figure file format (pdf and svg are vector formats; default png).")


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser of the ``combusta`` command."""
    from combusta import __version__

    parser = argparse.ArgumentParser(prog="combusta", description="Combusta engine case analysis.")
    parser.add_argument("--version", action="version", version=f"combusta {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_inspect = sub.add_parser("inspect", help="List the columns of a CSV export and their matches.")
    p_inspect.add_argument("file", type=Path)
    p_inspect.add_argument("--kind", choices=("all", "thermo", "spray", "dynamic", "trace"), default="all",
                           help="Field table to match against (default: all).")
    p_inspect.set_defaults(func=_inspect)

    p_compare = sub.add_parser("compare", help="Compare engine cases defined in case.toml files.")
    p_compare.add_argument("cases", nargs="+", type=Path, help="case.toml files or directories containing one.")
    p_compare.add_argument("--out", type=Path, default=Path("combusta_report"), help="Output directory.")
    _add_analysis_options(p_compare)
    _add_measurement_options(p_compare)
    p_compare.set_defaults(func=_compare)

    p_matched = sub.add_parser(
        "matched",
        help="Compare configurations (spark-timing sweeps) at matched CA50 or at MBT timing.",
    )
    p_matched.add_argument("cases", nargs="+", type=Path,
                           help="case.toml files or directories; grouped by their 'configuration' key.")
    mode = p_matched.add_mutually_exclusive_group(required=True)
    mode.add_argument("--ca50", type=float, metavar="DEG", help="Compare at this CA50 [deg ATDC].")
    mode.add_argument("--mbt", action="store_true", help="Compare each configuration at its MBT timing.")
    p_matched.add_argument("--fit-points", type=int, default=5,
                           help="Sweep points around the IMEP maximum used for the MBT fit (default 5).")
    p_matched.add_argument("--out", type=Path, default=Path("combusta_matched"), help="Output directory.")
    _add_analysis_options(p_matched)
    _add_measurement_options(p_matched)
    p_matched.set_defaults(func=_matched)

    p_pc = sub.add_parser("prechamber", help="Two-volume analysis of a case with a [pre_chamber] table.")
    p_pc.add_argument("case", type=Path, help="case.toml or a directory containing one.")
    p_pc.add_argument("--out", type=Path, default=Path("combusta_prechamber"), help="Output directory.")
    p_pc.add_argument("--window", nargs=2, type=float, default=(-40.0, 90.0), metavar=("START", "END"),
                      help="Analysis window [deg ATDC].")
    p_pc.add_argument("--no-figure", action="store_true", help="Do not write the figure.")
    p_pc.add_argument("--reference-window", nargs=2, type=float, metavar=("START", "END"),
                      help="Compression window [deg ATDC] from which the offset between the two pressure "
                           "traces is estimated and removed.")
    p_pc.add_argument("--offset-uncertainty", type=float, metavar="PA",
                      help="Report the change of the results for this offset uncertainty [Pa].")
    _add_figure_format(p_pc)
    p_pc.set_defaults(func=_prechamber)

    p_m = sub.add_parser("measurement", help="Uncertainty of cycle metrics from errors of the pressure and of the "
                                             "other analysis inputs.")
    p_m.add_argument("case", type=Path, help="case.toml or a directory containing one.")
    p_m.add_argument("--tdc", type=float, help="Standard uncertainty of TDC phasing [deg].")
    p_m.add_argument("--offset", type=float, help="Standard uncertainty of the pegging offset [Pa].")
    p_m.add_argument("--gain", type=float, help="Relative standard uncertainty of the transducer gain [-].")
    p_m.add_argument("--noise", type=float, help="Standard deviation of sample noise [Pa].")
    p_m.add_argument("--thermal-shock", choices=("rai1999_kistler_6123", "rai1999_kistler_6125a"),
                     help="Gross-IMEP thermal-shock correlation of the transducer (Rai et al., 1999).")
    p_m.add_argument("--compression-ratio-uncertainty", type=float, metavar="U",
                     help="Standard uncertainty of the compression ratio [-].")
    p_m.add_argument("--wall-heat-loss-uncertainty", type=float, metavar="U",
                     help="Relative standard uncertainty of the wall heat loss [-] (0.3 = 30 %%).")
    p_m.add_argument("--wall-temperature-uncertainty", type=float, metavar="K",
                     help="Standard uncertainty of the wall temperature [K].")
    p_m.add_argument("--trapped-mass-uncertainty", type=float, metavar="U",
                     help="Relative standard uncertainty of the trapped mass [-]; for a mass from the flows, without the part from lambda.")
    p_m.add_argument("--lambda-uncertainty", type=float, metavar="U",
                     help="Relative standard uncertainty of the air-excess ratio [-].")
    p_m.add_argument("--samples", type=int, default=500, help="Monte Carlo trials (0 = linear only).")
    p_m.add_argument("--seed", type=int, default=0, help="Random seed.")
    p_m.add_argument("--savgol", type=int, metavar="WINDOW",
                     help="Apply a zero-phase cubic Savitzky-Golay filter of this odd window to every trace.")
    p_m.add_argument("--out", type=Path, default=Path("combusta_measurement"), help="Output directory.")
    p_m.add_argument("--combustion-window", nargs=2, type=float, default=(-40.0, 90.0), metavar=("START", "END"))
    p_m.add_argument("--gross-window", nargs=2, type=float, default=(-180.0, 180.0), metavar=("START", "END"))
    p_m.add_argument("--revolutions", type=int, choices=(1, 2), default=2)
    p_m.set_defaults(func=_measurement)

    p_v = sub.add_parser("validate", help="Validate a simulation against an experiment (ASME V&V 20).")
    p_v.add_argument("simulation", type=Path, help="case.toml of the simulation or its directory.")
    p_v.add_argument("experiment", type=Path, help="case.toml of the experiment or its directory.")
    p_v.add_argument("--out", type=Path, default=Path("combusta_validation"), help="Output directory.")
    p_v.add_argument("--coverage-factor", type=float, default=2.0, metavar="K",
                     help="Factor k of the model-error interval E +/- k u_val (default 2).")
    p_v.add_argument("--numerical-coverage-factor", type=float, default=1.15, metavar="K",
                     help="Factor from the expanded numerical uncertainty to the standard one (default 1.15).")
    p_v.add_argument("--combustion-window", nargs=2, type=float, default=(-40.0, 90.0), metavar=("START", "END"))
    p_v.add_argument("--gross-window", nargs=2, type=float, default=(-180.0, 180.0), metavar=("START", "END"))
    p_v.add_argument("--revolutions", type=int, choices=(1, 2), default=2)
    p_v.set_defaults(func=_validate)

    p_s = sub.add_parser("validate-sweep", help="Validate a simulation at several operating points.")
    p_s.add_argument("--simulations", nargs="+", type=Path, required=True, metavar="CASE",
                     help="case.toml files or directories of the simulation, each with a validation_point.")
    p_s.add_argument("--experiments", nargs="+", type=Path, required=True, metavar="CASE",
                     help="case.toml files or directories of the experiment with the same validation_point keys.")
    p_s.add_argument("--over", choices=(*SWEEP_QUANTITIES, "imep_gross"), metavar="QUANTITY",
                     help="Varied quantity (default: the only input that differs between the experiments): "
                          f"{', '.join([*SWEEP_QUANTITIES, 'imep_gross'])}.")
    p_s.add_argument("--independent-errors", nargs="+", default=[], choices=tuple(ALL_SOURCE_LABELS), metavar="SOURCE",
                     help="Errors of the experiment that differ from point to point (default: all are common to all "
                          f"points): {', '.join(ALL_SOURCE_LABELS)}.")
    p_s.add_argument("--out", type=Path, default=Path("combusta_validation_sweep"), help="Output directory.")
    p_s.add_argument("--coverage-factor", type=float, default=2.0, metavar="K",
                     help="Factor k of the model-error interval E +/- k u_val (default 2).")
    p_s.add_argument("--numerical-coverage-factor", type=float, default=1.15, metavar="K",
                     help="Factor from the expanded numerical uncertainty to the standard one (default 1.15).")
    p_s.add_argument("--combustion-window", nargs=2, type=float, default=(-40.0, 90.0), metavar=("START", "END"))
    p_s.add_argument("--gross-window", nargs=2, type=float, default=(-180.0, 180.0), metavar=("START", "END"))
    p_s.add_argument("--revolutions", type=int, choices=(1, 2), default=2)
    p_s.add_argument("--no-figure", action="store_true", help="Do not write the figure.")
    _add_figure_format(p_s)
    p_s.set_defaults(func=_validate_sweep)

    p_c = sub.add_parser("multicycle", help="Statistics of a recording with many cycles.")
    p_c.add_argument("case", type=Path, help="case.toml with trace format csv_cycles, or its directory.")
    p_c.add_argument("--out", type=Path, default=Path("combusta_multicycle"), help="Output directory.")
    p_c.add_argument("--misfire-fraction", type=float, metavar="F",
                     help="Misfire below this fraction of the median gross heat release (no default).")
    p_c.add_argument("--partial-burn-fraction", type=float, metavar="F",
                     help="Partial burn below this fraction of the median gross heat release (no default).")
    p_c.add_argument("--cov-tolerance", type=float, default=0.03, metavar="T",
                     help="Relative band for the convergence of the COV of IMEP (default 0.03).")
    knock = p_c.add_mutually_exclusive_group()
    knock.add_argument("--knock-band", nargs=2, type=float, metavar=("LOW", "HIGH"),
                       help="Add knock statistics (MAPO) of the oscillation in this frequency band [Hz].")
    knock.add_argument("--knock-band-auto", action="store_true",
                       help="The same in a band derived from the bore and the gas temperature.")
    p_c.add_argument("--knock-threshold", type=float, metavar="PA",
                     help="MAPO above which a cycle counts as knocking [Pa] (no default).")
    p_c.add_argument("--combustion-window", nargs=2, type=float, default=(-40.0, 90.0), metavar=("START", "END"))
    p_c.add_argument("--gross-window", nargs=2, type=float, default=(-180.0, 180.0), metavar=("START", "END"))
    p_c.add_argument("--revolutions", type=int, choices=(1, 2), default=2)
    p_c.add_argument("--no-figure", action="store_true", help="Do not write the figure.")
    _add_figure_format(p_c)
    p_c.set_defaults(func=_multicycle)

    p_k = sub.add_parser("calibrate", allow_abbrev=False,  # --wall-temperature must not mean its uncertainty
                         help="Fit the wall heat loss to the fuel energy of one or more cases.")
    p_k.add_argument("cases", nargs="+", type=Path,
                     help="case.toml files or directories with a [wall_heat_transfer] table; points of one engine.")
    p_k.add_argument("--out", type=Path, default=Path("combusta_calibration"), help="Output directory.")
    p_k.add_argument("--fuel-mass-uncertainty", type=float, default=0.0, metavar="U",
                     help="Relative standard uncertainty of the fuel mass [-].")
    p_k.add_argument("--trapped-mass-uncertainty", type=float, default=0.0, metavar="U",
                     help="Relative standard uncertainty of the trapped mass [-]; for a mass from the flows, without the part from the fuel mass.")
    p_k.add_argument("--combustion-efficiency-uncertainty", type=float, default=0.0, metavar="U",
                     help="Absolute standard uncertainty of the combustion efficiency [-].")
    p_k.add_argument("--wall-temperature-uncertainty", type=float, default=0.0, metavar="K",
                     help="Standard uncertainty of the wall temperature [K].")
    p_k.add_argument("--independent-errors", action="store_true",
                     help="Treat all input errors as independent between the points (default: common to all points).")
    p_k.add_argument("--accept-implausible", action="store_true", help="Write the table even if the factor is implausible.")
    p_k.add_argument("--combustion-window", nargs=2, type=float, default=(-40.0, 90.0), metavar=("START", "END"))
    p_k.add_argument("--gross-window", nargs=2, type=float, default=(-180.0, 180.0), metavar=("START", "END"))
    p_k.set_defaults(func=_calibrate)

    p_g = sub.add_parser("grid", help="Numerical uncertainty from runs with different grids or time steps.")
    p_g.add_argument("cases", nargs="+", type=Path,
                     help="Three or more case.toml files or directories, each with a [discretization] table.")
    p_g.add_argument("--out", type=Path, default=Path("combusta_grid"), help="Output directory.")
    p_g.add_argument("--formal-order", type=float, default=2.0, metavar="P",
                     help="Formal order of the solver in space; a three-run GCI uses no higher order (default 2).")
    p_g.add_argument("--formal-time-order", type=float, default=2.0, metavar="P",
                     help="Formal order of the solver in time (default 2; 1 for a first-order scheme).")
    p_g.add_argument("--combustion-window", nargs=2, type=float, default=(-40.0, 90.0), metavar=("START", "END"))
    p_g.add_argument("--gross-window", nargs=2, type=float, default=(-180.0, 180.0), metavar=("START", "END"))
    p_g.add_argument("--revolutions", type=int, choices=(1, 2), default=2)
    p_g.add_argument("--no-figure", action="store_true", help="Do not write the figure.")
    _add_figure_format(p_g)
    p_g.set_defaults(func=_grid)
    return parser


def expand_case_patterns(paths: Sequence[Path]) -> list[Path]:
    """Expand wildcard patterns (``*``, ``?``, ``[...]``) that the shell left unexpanded.

    POSIX shells expand ``sweeps/*/*`` before the command runs; PowerShell and ``cmd``
    pass the pattern on unchanged. A path that exists is kept as it is; a pattern is
    replaced by its matches in sorted order.

    Raises
    ------
    FileNotFoundError
        A pattern that matches nothing.
    """
    out: list[Path] = []
    for path in paths:
        text = str(path)
        if path.exists() or not any(ch in text for ch in "*?["):
            out.append(path)
            continue
        matches = sorted(glob.glob(text))
        if not matches:
            raise FileNotFoundError(f"No case matches the pattern '{text}'.")
        out.extend(Path(m) for m in matches)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point of the ``combusta`` command; returns the process exit code."""
    for stream in (sys.stdout, sys.stderr):
        # Tables contain non-ASCII symbols (Δ, λ); legacy Windows consoles default to cp1252.
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(errors="replace")
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "command", None) in ("compare", "matched", "calibrate", "grid"):
        try:
            args.cases = expand_case_patterns(args.cases)
        except FileNotFoundError as exc:
            parser.error(str(exc))
    if getattr(args, "command", None) == "validate-sweep":
        try:
            args.simulations, args.experiments = map(expand_case_patterns, (args.simulations, args.experiments))
        except FileNotFoundError as exc:
            parser.error(str(exc))
        if min(len(args.simulations), len(args.experiments)) < 2:
            parser.error("validate-sweep needs at least two simulations and two experiments.")
    if getattr(args, "command", None) == "compare" and len(args.cases) < 2:
        parser.error("compare needs at least two cases.")
    if getattr(args, "command", None) == "matched" and len(args.cases) < 4:
        parser.error("matched needs at least two configurations with two cases each.")
    if getattr(args, "command", None) == "grid" and len(args.cases) < 3:
        parser.error("grid needs at least three runs.")
    try:
        return int(args.func(args))
    except (CombustaError, ValueError, KeyError, OSError) as exc:
        print(f"combusta: error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
