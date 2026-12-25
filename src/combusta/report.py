"""Comparison reports from case files.

:func:`write_comparison_report` loads several ``case.toml`` files, compares them with
:func:`combusta.compare.compare_cases`, and writes

- ``report.md``: provenance (Combusta version, case files, trace SHA-256 digests),
  data checks, the comparison table, analysis notes, and the figure,
- ``metrics.csv``: one row per metric and case in SI and display units,
- ``pressure_heat_release.png`` (or ``.pdf`` / ``.svg``): pressure and gross heat-release overlay,
- ``table.tex``: the comparison table as a LaTeX ``table`` (booktabs).

The report states what it does not know: missing uncertainties are reported as such,
and synthetic cases carry a banner.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from functools import partial
import math
from pathlib import Path
from typing import Final, Literal, TypeAlias

import numpy as np

from combusta.calibration import (
    CALIBRATION_SOURCES,
    CalibrationUncertainty,
    WallHeatTransferCalibration,
    calibrate_wall_heat_transfer,
)
from combusta.case import DirectInjection
from combusta.casefile import LoadedCase, load_case
from combusta.case_validation import CaseValidation, validate_cases
from combusta.compare import METRIC_SPECS, MISSING_WALL_LOSS_NOTE, CaseComparison, compare_cases
from combusta.grid_study import (
    ADAPTIVE_MESH_NOTE,
    ADAPTIVE_TIME_STEP_NOTE,
    DEFAULT_FORMAL_ORDER,
    GridStudy,
    grid_study,
)
from combusta.plotting.publication_plots import (
    CaseOverlayTrace,
    SweepPlotSeries,
    plot_case_overlay,
    plot_cycles,
    plot_grid_study,
    plot_validation_sweep,
    plot_pre_chamber,
    plot_sweep_overview,
)
from combusta.input_uncertainty import INPUT_SOURCE_LABELS, AnalysisInputUncertainty, unstated_inputs
from combusta.measurement import (
    ALL_SOURCE_LABELS,
    FloatArray,
    MeasurementContributions,
    MeasurementUncertaintyResult,
    NoiseFilter,
    PressureMeasurementUncertainty,
    measurement_contributions,
    pressure_measurement_uncertainty,
)
from combusta.knock import KnockStatistics, analyze_knock
from combusta.multicycle import (
    DEFAULT_EXPONENT_BOUNDS,
    CovConvergence,
    MultiCycleResult,
    analyze_cycles,
    cov_convergence,
    sequence_notes,
)
from combusta.validation_sweep import (
    ValidationPoint,
    ValidationSweep,
    point_value,
    validation_sweep,
    varied_quantity,
)
from combusta.prechamber import (
    PRE_CHAMBER_WINDOW_DEG,
    PreChamberMetrics,
    PreChamberResult,
    PreChamberWallLoss,
    PressureOffsetEstimate,
    WallLossModel,
    analyze_pre_chamber,
    estimate_discharge_coefficient,
    estimate_pressure_offset,
    pre_chamber_metrics,
    solve_wall_losses,
)
from combusta.prechamber_fuelling import analyze_fuelled_pre_chamber, main_charge_lambda
from combusta.signal.filtering import savgol_zero_phase
from combusta.sweep import MatchedComparison, Sweep, build_sweep, compare_matched
from combusta.thermo.nasa_polynomials import NASAGasMixture
from combusta.vv.validation import DEFAULT_GCI_COVERAGE_FACTOR, DEFAULT_VALIDATION_COVERAGE_FACTOR

VOLUME_CONSISTENCY_WARNING: Final[float] = 0.01
"""Relative traced-vs-geometric volume deviation above which the report warns [-]."""

OPERATING_POINT_SPREAD_WARNING: Final[float] = 0.01
"""Relative spread of speed, lambda, or fuel mass above which a matched report warns [-]."""

HUMIDITY_DIFFERENCE_WARNING: Final[float] = 1.0e-3
"""Difference of the intake humidity above which cases count as different [kg / kg dry air] (heuristic)."""

REPORT_FILE: Final[str] = "report.md"
METRICS_FILE: Final[str] = "metrics.csv"
FIGURE_FILE: Final[str] = "pressure_heat_release.png"
MATCHED_REPORT_FILE: Final[str] = "matched_report.md"
MATCHED_METRICS_FILE: Final[str] = "matched_metrics.csv"
SWEEP_FIGURE_FILE: Final[str] = "sweep_overview.png"
LATEX_TABLE_FILE: Final[str] = "table.tex"
FIGURE_FORMATS: Final[tuple[str, ...]] = ("png", "pdf", "svg")
"""Figure formats of the reports; PDF and SVG are vector formats for theses and papers."""
FigureFormat: TypeAlias = Literal["png", "pdf", "svg"]


def figure_file_name(default_name: str, figure_format: str) -> str:
    """``default_name`` (a ``.png`` file name constant) with the suffix of ``figure_format``."""
    if figure_format not in FIGURE_FORMATS:
        raise ValueError(f"figure_format must be one of {FIGURE_FORMATS}, got {figure_format!r}.")
    return str(Path(default_name).with_suffix("." + figure_format))


def _figure_markdown(caption: str, name: str) -> str:
    """Markdown image for PNG and SVG; a link for PDF, which Markdown viewers do not show inline."""
    return f"[{caption} (PDF)]({name})" if name.endswith(".pdf") else f"![{caption}]({name})"


@dataclass(frozen=True, slots=True)
class ComparisonReport:
    """Result of :func:`write_comparison_report`.

    Attributes
    ----------
    comparison : CaseComparison
        The comparison that was reported.
    cases : tuple[LoadedCase, ...]
        Loaded cases in table order.
    markdown : str
        Report text.
    report_path, metrics_path, figure_path : Path
        Written files.
    warnings : tuple[str, ...]
        Data checks that failed or could not be made.
    """

    comparison: CaseComparison
    cases: tuple[LoadedCase, ...]
    markdown: str
    report_path: Path
    metrics_path: Path
    figure_path: Path
    warnings: tuple[str, ...]
    table_path: Path


def _display_path(path: Path) -> str:
    """Path relative to the working directory when possible (keeps reports portable)."""
    try:
        return path.relative_to(Path.cwd()).as_posix()
    except ValueError:
        return str(path)


def _data_checks(
    loaded: Sequence[LoadedCase], reported_keys: set[str], *, measurement: bool = False,
    significance_test: bool = True,
) -> list[str]:
    """Input gaps of the cases; ``measurement`` tells whether measurement errors are included.
    Reports without a significance test make their own statement about unused uncertainties."""
    warnings: list[str] = []
    for item in loaded:
        case = item.case
        if case.trace.volume_m3 is not None:
            err = case.volume_consistency_error()
            if err > VOLUME_CONSISTENCY_WARNING:
                warnings.append(
                    f"{case.name}: traced volume deviates from the declared geometry by up to "
                    f"{100 * err:.2f} % (check compression ratio, connecting rod, crank-angle offset)."
                )
        if case.operating_point.fuel_mass_per_cycle_kg is None:
            warnings.append(f"{case.name}: no fuel mass per cycle; efficiency and ISFC are not computed.")
        if case.operating_point.lambda_air is None:
            warnings.append(f"{case.name}: no lambda_air; dry-air properties with frozen composition are used.")
        if case.trace.wall_heat_loss_j_per_deg is None:
            model, t_wall = case.wall_heat_transfer, case.operating_point.wall_temperature_k
            note = MISSING_WALL_LOSS_NOTE if model is None or t_wall is None else model.describe(t_wall)
            warnings.append(f"{case.name}: {note[0].lower()}{note[1:]}")
    for item in loaded:
        if item.pegging is None and "pegging" in item.case.metadata:
            warnings.append(f"{item.case.name}: the pressure level was set by pegging ({item.case.metadata['pegging']}); offset "
                            f"{float(item.case.metadata['pegging_offset_pa']) / 1e3:+.1f} kPa.")
        unknown = sorted(set(item.uncertainties) - reported_keys)
        if unknown:
            warnings.append(
                f"{item.case.name}: [uncertainty] keys {unknown} match no reported metric and were ignored."
            )
    if not significance_test:
        return warnings
    warnings += [f"{item.case.name}: the values are those of the mean of {item.pegging.trace.n_cycles} cycles. Peak "
                 "pressure and burn angles differ from the means of the single cycles, and the scatter is not part of "
                 "the significance test." for item in loaded if item.pegging is not None]
    scatter = [item.case.name for item in loaded if item.experiment is not None]
    if scatter:
        warnings.append(f"The [experiment] uncertainty of {', '.join(scatter)} is not part of the significance "
                        "test; only 'combusta validate' uses it.")
    for table, unused in (
        ("measurement", [item.case.name for item in loaded if item.measurement is not None]),
        ("input_uncertainty", [item.case.name for item in loaded if item.input_uncertainty is not None]),
    ):
        if unused and not measurement:
            warnings.append(f"The [{table}] uncertainty of {', '.join(unused)} is not part of the significance "
                            "test; add --measurement to include it.")
    if not measurement and not any(item.uncertainties for item in loaded):
        warnings.append(
            "No numerical uncertainties given: differences cannot be tested for significance."
        )
    return warnings


def _provenance_table(loaded: Sequence[LoadedCase]) -> list[str]:
    lines = [
        "| Case | Source | Fuel | λ | Speed [rpm] | Trace file | SHA-256 |",
        "|---|---|---|---|---|---|---|",
    ]
    for item in loaded:
        case, op = item.case, item.case.operating_point
        lam = "–" if op.lambda_air is None else f"{op.lambda_air:g}"
        lines.append(
            f"| {case.name} | {case.source} | {op.fuel.name} | {lam} | {op.rpm:g} | "
            f"`{item.trace_file.name}` ({case.metadata.get('trace_format', '')}) | `{item.trace_sha256[:16]}` |"
        )
    return lines


def _emission_inputs_table(loaded: Sequence[LoadedCase]) -> list[str]:
    """Exhaust species of every case with the unit in which the case file gave them (empty if none)."""
    rows = [(item.case.name, key.removeprefix("emission_source:"), text)
            for item in loaded for key, text in item.case.metadata.items() if key.startswith("emission_source:")]
    if not rows:
        return []
    lines = ["", "Exhaust emissions as given in the case files (ppm values are converted to mass per cycle "
             "with the complete-combustion exhaust amount at the global λ):", "",
             "| Case | Species | Input |", "|---|---|---|"]
    lines += [f"| {case} | {species} | {text} |" for case, species, text in rows]
    return lines


def _difference_uncertainty_table(comparison: CaseComparison | MatchedComparison) -> list[str]:
    """The parts of the uncertainty and U of every tested difference."""
    timing = comparison.timing_uncertainties if isinstance(comparison, MatchedComparison) else ()
    names, base = comparison.case_names, comparison.baseline_index
    others = [i for i in range(len(names)) if i != base]
    header = ["Metric", "Unit"]
    for n in names:
        header += [f"{n}: numerical", f"{n}: measurement"] + ([f"{n}: MBT timing"] if any(timing) else [])
    header += [f"U_Δ {names[i]}" for i in others]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for r in comparison.rows:
        if all(u is None for u in r.delta_uncertainties):
            continue
        columns: list[Sequence[float | None]] = [r.numerical_uncertainties, r.measurement_uncertainties]
        if any(timing):
            columns.append([t.get(r.key) for t in timing])
        parts = [u for case in zip(*columns) for u in case]
        cells = ["–" if u is None else f"{u * r.si_to_display:.3g}"
                 for u in [*parts, *(r.delta_uncertainties[i] for i in others)]]
        lines.append("| " + " | ".join([r.label, r.display_unit, *cells]) + " |")
    return lines


def _load_contributions(
    loaded: Sequence[LoadedCase], noise_samples: int, settings: Mapping[str, object]
) -> dict[str, MeasurementContributions]:
    """Errors of the cases with a ``[measurement]`` or ``[input_uncertainty]`` table, by case name."""
    contributions = {
        item.case.name: measurement_contributions(
            item.case, item.measurement, analysis_inputs=item.input_uncertainty, noise_samples=noise_samples,
            **settings)  # type: ignore[arg-type]
        for item in loaded if item.measurement is not None or item.input_uncertainty is not None
    }
    if not contributions:
        raise ValueError("No case has a [measurement] or [input_uncertainty] table; there is no measurement "
                         "uncertainty to include.")
    return contributions


def _measurement_section(
    comparison: CaseComparison | MatchedComparison, contributions: Mapping[str, MeasurementContributions]
) -> list[str]:
    """Report section on the combined uncertainty of the differences."""
    shared = [ALL_SOURCE_LABELS[s] for s in comparison.shared_errors]
    k = comparison.coverage_factor
    matched = isinstance(comparison, MatchedComparison)
    unit = "configurations" if matched else "cases"
    matching = [
        "",
        "Within a configuration every error except noise is taken as one error of all its cases. The measurement part "
        "contains the shift of the matched point: "
        + ("an error that changes CA50 changes the point at which the cases are matched." if comparison.mode == "ca50"
           else "the MBT timing is fitted again to the disturbed IMEP. The scatter that noise adds to the fit is in "
                "the MBT-timing part, if the fit has more than three points."),
    ] if isinstance(comparison, MatchedComparison) else []
    lines = [
        "## Uncertainty of the differences", "",
        f"Numerical uncertainties as declared; measurement uncertainties from the [measurement] and "
        f"[input_uncertainty] tables, expanded with k = {k:g}. " + ("The parts" if matched else "Both") + " are combined in quadrature.",
        (f"Treated as one error common to all measured {unit}: " + ", ".join(shared) + "." if shared
         else f"All measurement errors are treated as independent between the {unit}.") + " Noise is always independent.",
        *matching, "", *_difference_uncertainty_table(comparison), "",
    ]
    # The cases of a sweep usually have the same notes: list them once.
    groups: dict[object, list[str]] = {}
    for name, c in contributions.items():
        groups.setdefault(c.notes if matched else name, []).append(name)
    for names in groups.values():
        notes = contributions[names[0]].notes
        if notes:
            lines += [f"**{', '.join(names)}**", "", *(f"- {n}" for n in notes), ""]
    return lines


def render_report(
    loaded: Sequence[LoadedCase],
    comparison: CaseComparison,
    *,
    warnings: Sequence[str],
    figure_name: str | None,
    analysis_settings: Mapping[str, object],
    generated_utc: datetime | None = None,
    contributions: Mapping[str, MeasurementContributions] | None = None,
) -> str:
    """Render the Markdown text of a comparison report."""
    from combusta import __version__

    stamp = (generated_utc or datetime.now(timezone.utc)).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "# Engine case comparison",
        "",
        f"Generated by Combusta {__version__} on {stamp}.",
        "",
    ]
    if comparison.contains_synthetic:
        lines += [
            "> [!WARNING]",
            "> This comparison contains **synthetic verification data**. The numbers are not engineering results.",
            "",
        ]
    lines += ["## Cases", ""] + _provenance_table(loaded) + _emission_inputs_table(loaded) + [""]
    lines += ["Case files:", ""] + [f"- `{item.case.name}`: `{_display_path(item.case_file)}`" for item in loaded] + [""]

    lines += ["## Data checks", ""]
    lines += [f"- {w}" for w in warnings] if warnings else ["- All checks passed."]
    lines += [""]

    lines += ["## Results", "", comparison.to_markdown(), ""]
    if contributions:
        lines += _measurement_section(comparison, contributions)

    lines += ["## Analysis settings", ""]
    lines += [f"- `{key}` = `{value}`" for key, value in analysis_settings.items()]
    lines += [""]
    lines += ["## Analysis notes", ""]
    for metrics in comparison.metrics:
        lines.append(f"**{metrics.case_name}**")
        lines.append("")
        lines += [f"- {note}" for note in metrics.notes] or ["- none"]
        lines.append("")

    if figure_name:
        lines += ["## Figure", "", _figure_markdown("Pressure and gross heat-release rate", figure_name), ""]
    return "\n".join(lines)


def write_comparison_report(
    case_paths: Sequence[str | Path],
    out_dir: str | Path,
    *,
    baseline: int | str = 0,
    figure: bool = True,
    combustion_window_deg: tuple[float, float] = (-40.0, 90.0),
    gross_window_deg: tuple[float, float] = (-180.0, 180.0),
    revolutions_per_cycle: int = 2,
    variable_composition: bool = True,
    figure_format: FigureFormat = "png",
    measurement: bool = False,
    shared_errors: Collection[str] = (),
    coverage_factor: float = 2.0,
    noise_samples: int = 200,
) -> ComparisonReport:
    """Load case files, compare them, and write the report files to ``out_dir``.

    Parameters
    ----------
    case_paths : Sequence[str | Path]
        Two or more ``case.toml`` files or directories containing one.
    out_dir : str | Path
        Output directory (created if needed).
    baseline : int | str, default=0
        Baseline case index or name.
    figure : bool, default=True
        Write the pressure / heat-release overlay figure.
    combustion_window_deg, gross_window_deg, revolutions_per_cycle, variable_composition
        Analysis settings forwarded to :func:`combusta.compare.compute_cycle_metrics`.
    figure_format : {"png", "pdf", "svg"}, default="png"
        Figure file format; PDF and SVG are vector formats.
    measurement : bool, default=False
        Include the ``[measurement]`` and ``[input_uncertainty]`` tables of the cases in the
        significance test.
    shared_errors, coverage_factor
        See :func:`combusta.compare.compare_cases`; used with ``measurement``.
    noise_samples : int, default=200
        Monte Carlo trials for the noise of each case.
    """
    figure_name = figure_file_name(FIGURE_FILE, figure_format)
    if shared_errors and not measurement:
        raise ValueError("shared_errors needs measurement=True.")
    settings: dict[str, object] = {
        "combustion_window_deg": combustion_window_deg,
        "gross_window_deg": gross_window_deg,
        "revolutions_per_cycle": revolutions_per_cycle,
        "variable_composition": variable_composition,
    }
    loaded = tuple(load_case(p) for p in case_paths)
    contributions: dict[str, MeasurementContributions] = {}
    if measurement:
        contributions = _load_contributions(loaded, noise_samples, settings)
    comparison = compare_cases(
        [item.case for item in loaded],
        baseline=baseline,
        uncertainties={item.case.name: dict(item.uncertainties) for item in loaded if item.uncertainties},
        measurement=contributions,
        shared_errors=shared_errors,
        coverage_factor=coverage_factor,
        combustion_window_deg=combustion_window_deg,
        gross_window_deg=gross_window_deg,
        revolutions_per_cycle=revolutions_per_cycle,
        variable_composition=variable_composition,
    )
    warnings = _data_checks(loaded, {row.key for row in comparison.rows}, measurement=measurement)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    figure_path = out / figure_name
    if figure:
        overlay = [
            CaseOverlayTrace(
                label=m.case_name,
                theta_deg=item.case.trace.crank_angle_deg,
                pressure_pa=item.case.trace.pressure_pa,
                hrr_result=m.heat_release,
                ca50_deg=float(m.values.get("ca50", math.nan)),
            )
            for item, m in zip(loaded, comparison.metrics)
        ]
        plot_case_overlay(overlay, theta_limits_deg=combustion_window_deg, save_path=figure_path)

    settings = {"baseline": comparison.case_names[comparison.baseline_index], **settings}
    markdown = render_report(
        loaded,
        comparison,
        warnings=warnings,
        figure_name=figure_name if figure else None,
        analysis_settings=settings,
        contributions=contributions,
    )
    report_path = out / REPORT_FILE
    report_path.write_text(markdown + "\n", encoding="utf-8")
    metrics_path = out / METRICS_FILE
    comparison.to_dataframe().to_csv(metrics_path, index=False)
    table_path = out / LATEX_TABLE_FILE
    table_path.write_text(comparison.to_latex() + "\n", encoding="utf-8")

    return ComparisonReport(
        comparison=comparison,
        cases=loaded,
        markdown=markdown,
        report_path=report_path,
        metrics_path=metrics_path,
        figure_path=figure_path,
        warnings=tuple(warnings),
        table_path=table_path,
    )


@dataclass(frozen=True, slots=True)
class MatchedReport:
    """Result of :func:`write_matched_report`.

    Attributes
    ----------
    comparison : MatchedComparison
        The matched comparison.
    sweeps : tuple[Sweep, ...]
        Sweeps per configuration.
    cases : tuple[LoadedCase, ...]
        All loaded cases.
    markdown : str
        Report text.
    report_path, metrics_path, figure_path : Path
        Written files.
    warnings : tuple[str, ...]
        Data checks that failed.
    table_path : Path
        LaTeX comparison table (``table.tex``).
    """

    comparison: MatchedComparison
    sweeps: tuple[Sweep, ...]
    cases: tuple[LoadedCase, ...]
    markdown: str
    report_path: Path
    metrics_path: Path
    figure_path: Path
    warnings: tuple[str, ...]
    table_path: Path


def _injection_without_timing(injection: DirectInjection | None) -> tuple[object, ...] | None:
    """What describes an injection apart from its start, which a timing sweep changes."""
    if injection is None:
        return None
    start, end = injection.window_deg
    angles = () if injection.crank_angle_deg is None else tuple(round(float(x) - start, 6) for x in injection.crank_angle_deg)
    rates = () if injection.relative_rate is None else tuple(injection.relative_rate)
    return injection.fuel_share, injection.fuel_temperature_k, round(end - start, 6), angles, rates


def _operating_point_checks(loaded: Sequence[LoadedCase]) -> list[str]:
    """Differences between the cases of a matched comparison that do not belong to the timing sweep."""
    warnings = []
    points = [item.case.operating_point for item in loaded]
    consequence = "so part of the differences may not be due to the configuration."
    if any(op.fuel != points[0].fuel for op in points):
        warnings.append(f"Cases differ in the fuel ({', '.join(sorted({op.fuel.name for op in points}))}), {consequence}")
    injected = [op.direct_injection is not None for op in points]
    if any(injected) and not all(injected):
        names = ", ".join(item.case.name for item, direct in zip(loaded, injected) if not direct)
        warnings.append(f"Cases differ in direct injection: {names} without [operating_point.direct_injection] count as premixed, "
                        "and an injection inside the combustion window would be read as heat release there.")
    elif len({_injection_without_timing(op.direct_injection) for op in points}) > 1:
        warnings.append(f"Cases differ in duration, rate, fuel share, or gas temperature of the direct injection, {consequence}")
    humidity = [1e3 * (op.intake_humidity_kg_per_kg or 0.0) for op in points]
    if max(humidity) - min(humidity) > 1e3 * HUMIDITY_DIFFERENCE_WARNING:
        warnings.append(f"Cases differ in intake humidity ({min(humidity):.3g} to {max(humidity):.3g} g per kg dry air; dry if it is "
                        f"not stated), {consequence}")
    for label, getter in (
        ("speed", lambda op: op.rpm),
        ("lambda", lambda op: op.lambda_air),
        ("fuel mass per cycle", lambda op: op.fuel_mass_per_cycle_kg),
        ("recirculated and residual gas", lambda op: op.burned_gas_mass_fraction),
    ):
        vals = [getter(op) for op in points]
        if any(v is None for v in vals):
            continue
        lo, hi = min(vals), max(vals)
        if hi > 0.0 and (hi - lo) / hi > OPERATING_POINT_SPREAD_WARNING:
            warnings.append(
                f"Cases differ in {label} ({lo:.4g} to {hi:.4g}); a matched comparison assumes equal "
                "speed, lambda, and fuel mass, so part of the differences is not due to the configuration."
            )
    return warnings


def write_matched_report(
    case_paths: Sequence[str | Path],
    out_dir: str | Path,
    *,
    ca50_deg: float | None = None,
    at_mbt: bool = False,
    baseline: int | str = 0,
    fit_points: int = 5,
    figure: bool = True,
    combustion_window_deg: tuple[float, float] = (-40.0, 90.0),
    gross_window_deg: tuple[float, float] = (-180.0, 180.0),
    revolutions_per_cycle: int = 2,
    figure_format: FigureFormat = "png",
    measurement: bool = False,
    shared_errors: Collection[str] = (),
    coverage_factor: float = 2.0,
    noise_samples: int = 200,
) -> MatchedReport:
    """Group case files by ``configuration``, compare at matched CA50 or MBT, write a report.

    Every case file must set ``configuration``; each configuration needs at least two
    cases (a spark-timing sweep). Writes ``matched_report.md``, ``matched_metrics.csv``,
    ``table.tex``, and ``sweep_overview.png`` (or ``.pdf`` / ``.svg``, see
    ``figure_format``) to ``out_dir``.

    ``measurement`` includes the ``[measurement]`` and ``[input_uncertainty]`` tables in the
    significance test; a configuration needs them in all of its cases or in none. ``shared_errors`` and
    ``coverage_factor`` are those of :func:`combusta.sweep.compare_matched`,
    ``noise_samples`` the Monte Carlo trials for the noise of each case.
    """
    if shared_errors and not measurement:
        raise ValueError("shared_errors needs measurement=True.")
    figure_name = figure_file_name(SWEEP_FIGURE_FILE, figure_format)
    loaded = tuple(load_case(p) for p in case_paths)
    missing = [item.case.name for item in loaded if item.configuration is None]
    if missing:
        raise ValueError(f"Cases without 'configuration' in their case file: {missing}.")
    groups: dict[str, list[LoadedCase]] = {}
    for item in loaded:
        assert item.configuration is not None
        groups.setdefault(item.configuration, []).append(item)
    kwargs: dict[str, object] = {
        "combustion_window_deg": combustion_window_deg,
        "gross_window_deg": gross_window_deg,
        "revolutions_per_cycle": revolutions_per_cycle,
    }
    contributions = _load_contributions(loaded, noise_samples, kwargs) if measurement else {}
    sweeps = tuple(
        build_sweep(
            name,
            [item.case for item in items],
            uncertainties={item.case.name: dict(item.uncertainties) for item in items if item.uncertainties},
            measurement={item.case.name: contributions[item.case.name] for item in items
                         if item.case.name in contributions},
            **kwargs,
        )
        for name, items in groups.items()
    )
    comparison = compare_matched(sweeps, ca50_deg=ca50_deg, at_mbt=at_mbt, baseline=baseline,
                                 fit_points=fit_points, shared_errors=shared_errors, coverage_factor=coverage_factor)

    reported = {row.key for row in comparison.rows}
    warnings = _data_checks(loaded, reported, measurement=measurement) + _operating_point_checks(loaded)
    warnings += [f"{p.sweep_name}: {note}" for p in comparison.points for note in p.notes]

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    figure_path = out / figure_name
    if figure:
        series = []
        for sweep, mbt in zip(sweeps, comparison.mbt):
            fit_range = None
            if mbt is not None:
                fitted = [sweep.values("ignition_timing")[sweep.case_names.index(n)] for n in mbt.fit_case_names]
                fit_range = (float(min(fitted)), float(max(fitted)))
            series.append(SweepPlotSeries(
                label=sweep.name,
                ignition_timing_deg=sweep.values("ignition_timing"),
                imep_pa=sweep.values("imep_gross"),
                ca50_deg=sweep.values("ca50"),
                efficiency=sweep.values("eta_indicated_gross"),
                mbt_deg=math.nan if mbt is None else mbt.theta_mbt_deg,
                mbt_coefficients=None if mbt is None else mbt.coefficients,
                fit_range_deg=fit_range,
            ))
        plot_sweep_overview(series, ca50_target_deg=ca50_deg, save_path=figure_path)

    from combusta import __version__

    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = ["# Matched engine configuration comparison", "",
             f"Generated by Combusta {__version__} on {stamp}.", ""]
    if comparison.contains_synthetic:
        lines += ["> [!WARNING]",
                  "> This comparison contains **synthetic verification data**. The numbers are not engineering results.",
                  ""]
    lines += ["## Sweeps", ""]
    for sweep in sweeps:
        timings = ", ".join(f"{t:g}" for t in sorted(sweep.values("ignition_timing")) if math.isfinite(t))
        lines.append(f"- **{sweep.name}**: {len(sweep.case_names)} cases"
                     + (f"; spark timings {timings} deg ATDC" if timings else ""))
    lines += ["", "## Cases", ""] + _provenance_table(loaded) + _emission_inputs_table(loaded) + [""]
    lines += ["## Data checks", ""] + ([f"- {w}" for w in warnings] or ["- All checks passed."]) + [""]
    lines += ["## Results", "", comparison.to_markdown(), ""]
    lines += ["Values are interpolated with a monotone cubic (PCHIP) between the bracketing cases; "
              "numerical uncertainties are interpolated linearly between them. "
              + ("The MBT timing uncertainty is propagated into every metric through the slope of its "
                 "interpolant (95 % expanded with Student's t for the fit's residual degrees of freedom) and "
                 "combined in quadrature with the numerical uncertainty. " if at_mbt else "")
              + "`interpolation_spread_si` in the CSV file shows how much linear and cubic interpolation "
              "differ; large values mean the sweep is too coarse.", ""]
    if contributions:
        lines += _measurement_section(comparison, contributions)
    lines += ["## Analysis settings", ""]
    settings = {"mode": comparison.mode, "ca50_deg": ca50_deg, "fit_points": fit_points,
                "baseline": comparison.case_names[comparison.baseline_index], **kwargs}
    lines += [f"- `{k}` = `{v}`" for k, v in settings.items()] + [""]
    if figure:
        lines += ["## Figure", "", _figure_markdown("Sweep overview", figure_name), ""]
    markdown = "\n".join(lines)
    report_path = out / MATCHED_REPORT_FILE
    report_path.write_text(markdown + "\n", encoding="utf-8")
    metrics_path = out / MATCHED_METRICS_FILE
    comparison.to_dataframe().to_csv(metrics_path, index=False)
    table_path = out / LATEX_TABLE_FILE
    table_path.write_text(comparison.to_latex() + "\n", encoding="utf-8")
    return MatchedReport(
        comparison=comparison, sweeps=sweeps, cases=loaded, markdown=markdown,
        report_path=report_path, metrics_path=metrics_path, figure_path=figure_path,
        warnings=tuple(warnings), table_path=table_path,
    )


PRE_CHAMBER_REPORT_FILE: Final[str] = "prechamber_report.md"
PRE_CHAMBER_METRICS_FILE: Final[str] = "prechamber_metrics.csv"
PRE_CHAMBER_FIGURE_FILE: Final[str] = "prechamber.png"

_PRE_CHAMBER_DISPLAY: Final[tuple[tuple[str, str, str, float], ...]] = (
    ("dp_max_pa", "Peak pressure difference p_pc - p_mc", "bar", 1e-5),
    ("theta_dp_max_deg", "Crank angle of peak pressure difference", "deg ATDC", 1.0),
    ("dp_min_pa", "Most negative pressure difference (flow into the pre-chamber)", "bar", 1e-5),
    ("theta_dp_min_deg", "Crank angle of most negative pressure difference", "deg ATDC", 1.0),
    ("jet_start_deg", "Jet start (Δp > 0)", "deg ATDC", 1.0),
    ("jet_end_deg", "Jet end", "deg ATDC", 1.0),
    ("jet_mass_kg", "Mass leaving the pre-chamber during the jet", "mg", 1e6),
    ("jet_mass_fraction", "Jet mass / pre-chamber mass at jet start", "%", 100.0),
    ("peak_jet_rate_kg_per_s", "Peak jet mass flow", "g/s", 1e3),
    ("choked_fraction", "Share of the jet interval with choked flow", "%", 100.0),
    ("q_pc_gross_j", "Pre-chamber gross heat release", "J", 1.0),
    ("q_mc_gross_j", "Main-chamber gross heat release", "J", 1.0),
    ("pc_energy_share", "Pre-chamber share of the heat release", "%", 100.0),
    ("pc_ca50_deg", "Pre-chamber CA50", "deg ATDC", 1.0),
    ("mc_ca10_deg", "Main-chamber CA10", "deg ATDC", 1.0),
    ("mc_ca50_deg", "Main-chamber CA50", "deg ATDC", 1.0),
    ("mc_ca90_deg", "Main-chamber CA90", "deg ATDC", 1.0),
    ("q_pc_wall_j", "Pre-chamber wall heat loss", "J", 1.0),
    ("q_mc_wall_j", "Main-chamber wall heat loss", "J", 1.0),
)


def estimate_case_pressure_offset(loaded: LoadedCase, window_deg: tuple[float, float]) -> PressureOffsetEstimate:
    """:func:`~combusta.prechamber.estimate_pressure_offset` for a case file with a ``[pre_chamber]`` table.

    The trapped mass is ``operating_point.trapped_mass_kg`` or, without it, the mass of both
    volumes from the temperatures at the first crank angle. With an injection into the
    pre-chamber, the window must end before it: the fuel changes the pressure without a flow
    through the orifices.
    """
    pc, case, op = loaded.pre_chamber, loaded.case, loaded.case.operating_point
    if pc is None:
        raise ValueError(f"{case.name}: the case file has no [pre_chamber] table.")
    if op.lambda_air is None:
        raise ValueError(f"{case.name}: lambda_air is required for the pre-chamber gas model.")
    if op.direct_injection is not None:
        raise ValueError(f"{case.name}: the two-volume analysis has no direct injection into the main chamber.")
    if pc.injection is not None and window_deg[1] > pc.injection.start_deg:
        raise ValueError(f"{case.name}: the window of the pressure offset must end before the injection into the pre-chamber "
                         f"starts at {pc.injection.start_deg:g} deg, got {window_deg[1]:g} deg.")
    volume, mass = case.volume_m3(), _mass_before_injection(loaded)
    if mass is None:
        raise ValueError(f"{case.name}: the offset estimate needs trapped_mass_kg or both temperatures.")
    mixture = _main_charge(loaded, mass)[1]
    return estimate_pressure_offset(
        case.trace.crank_angle_deg, pc.pressure_pa, case.trace.pressure_pa, volume, pc.geometry,
        rpm=op.rpm, mixture=mixture, trapped_mass_kg=mass, window_deg=window_deg,
    )


def _mass_before_injection(loaded: LoadedCase) -> float | None:
    """Gas in both volumes without the fuel injected into the pre-chamber [kg]; ``None`` if the case does not fix it."""
    pc, case, op = loaded.pre_chamber, loaded.case, loaded.case.operating_point
    assert pc is not None
    if op.trapped_mass_kg is not None:
        return op.trapped_mass_kg - (0.0 if pc.injection is None else pc.injection.mass_kg)
    if pc.temperature_k is None or case.trace.temperature_k is None:
        return None
    return float(case.trace.pressure_pa[0] * case.volume_m3()[0] / case.trace.temperature_k[0]
                 + pc.pressure_pa[0] * pc.geometry.volume_m3 / pc.temperature_k[0]) / op.unburned_mixture().specific_gas_constant


def _main_charge(loaded: LoadedCase, mass_kg: float | None) -> tuple[float, NASAGasMixture, NASAGasMixture]:
    """Air-excess ratio, unburned gas, and products of the charge that both volumes hold before an injection."""
    pc, op = loaded.pre_chamber, loaded.case.operating_point
    assert pc is not None and op.lambda_air is not None
    if pc.injection is not None:
        if mass_kg is None:
            raise ValueError(f"{loaded.case.name}: an injection into the pre-chamber needs trapped_mass_kg or both temperatures.")
        # The trapped mass is that of both volumes and all fuel; it does not follow the lambda of the main charge.
        op = replace(op, trapped_mass_flow_ratio=None, lambda_air=main_charge_lambda(
            op.lambda_air, mass_kg + pc.injection.mass_kg, op.fuel, pc.injection,
            burned_gas_mass_fraction=op.burned_gas_mass_fraction, humidity_kg_per_kg=op.intake_humidity_kg_per_kg or 0.0))
    assert op.lambda_air is not None
    return op.lambda_air, op.unburned_mixture(), op.burned_mixture()


def _shift_pre_chamber(loaded: LoadedCase, shift_pa: float) -> LoadedCase:
    """The case with ``shift_pa`` added to its pre-chamber pressure."""
    pc = loaded.pre_chamber
    assert pc is not None
    return replace(loaded, pre_chamber=replace(pc, pressure_pa=pc.pressure_pa + shift_pa))


def _without_wall_loss(loaded: LoadedCase) -> LoadedCase:
    """The pre-chamber case with adiabatic walls."""
    pc, case = loaded.pre_chamber, loaded.case
    assert pc is not None
    return replace(
        loaded,
        case=replace(case, wall_heat_transfer=None, trace=replace(case.trace, wall_heat_loss_j_per_deg=None)),
        pre_chamber=replace(pc, wall_heat_loss_j_per_deg=None, wall_heat_loss_fraction=None, wall_temperature_k=None),
    )


def _wall_loss_models(loaded: LoadedCase, window_deg: tuple[float, float]) -> tuple[WallLossModel | None, WallLossModel | None]:
    """Wall-loss models of the pre-chamber and of the main chamber; ``None`` with a traced loss or without data."""
    pc, case, op = loaded.pre_chamber, loaded.case, loaded.case.operating_point
    assert pc is not None
    pre: WallLossModel | None = None
    main: WallLossModel | None = None
    if pc.wall_heat_loss_j_per_deg is None and pc.wall_heat_loss_fraction is not None and pc.wall_temperature_k is not None:
        pre = partial(PreChamberWallLoss(pc.wall_heat_loss_fraction, pc.wall_temperature_k, window_deg).loss_rate,
                      pressure_pa=pc.pressure_pa)
    correlation, t_wall = case.wall_heat_transfer, op.wall_temperature_k
    if case.trace.wall_heat_loss_j_per_deg is None and correlation is not None and t_wall is not None:
        loss = partial(correlation.loss_rate, case.trace.crank_angle_deg, case.trace.pressure_pa, case.volume_m3(),
                       geometry=case.geometry, rpm=op.rpm, wall_temperature_k=t_wall)

        def main_loss(result: PreChamberResult) -> FloatArray:
            return loss(result.main_chamber_temperature_k)

        main = main_loss
    return pre, main


def analyze_case_pre_chamber(
    loaded: LoadedCase, *, variable_composition: bool = True, window_deg: tuple[float, float] = PRE_CHAMBER_WINDOW_DEG,
) -> PreChamberResult:
    """Two-volume analysis of a case file with a ``[pre_chamber]`` table.

    The case trace is the main chamber. Zone masses come from the two temperature
    traces when both exist, otherwise from the orifice model with the case's
    ``trapped_mass_kg`` (total mass of both volumes). Both volumes share the charge of
    the case's fuel and λ; with ``variable_composition`` (default) each volume tracks
    its burned mass fraction and burned gas carried by the jet, as the single-zone
    analysis does, otherwise both keep the frozen unburned-charge model. With a
    ``[pre_chamber.injection]`` table, each volume has its own mixture
    (:func:`~combusta.prechamber_fuelling.analyze_fuelled_pre_chamber`), and λ of the
    operating point is that of the whole engine with the fuel of both volumes. The pressure
    traces are used as given; :func:`write_pre_chamber_report` removes an offset.

    Wall heat loss: traced losses have priority. Otherwise the main chamber uses the
    ``[wall_heat_transfer]`` correlation of the case at its zone temperature, and the
    pre-chamber the stated fraction of its heat release over ``window_deg``
    (:class:`~combusta.prechamber.PreChamberWallLoss`). Without either the loss is zero.
    """
    pc = loaded.pre_chamber
    if pc is None:
        raise ValueError(f"{loaded.case.name}: the case file has no [pre_chamber] table.")
    case, op = loaded.case, loaded.case.operating_point
    if op.lambda_air is None:
        raise ValueError(f"{case.name}: lambda_air is required for the pre-chamber gas model.")
    if op.direct_injection is not None:
        raise ValueError(f"{case.name}: the two-volume analysis has no direct injection into the main chamber.")
    kinematics = case.kinematics()
    temperatures = pc.temperature_k is not None and case.trace.temperature_k is not None
    dv_dtheta = kinematics.dv_dtheta_m3_per_deg if case.trace.volume_m3 is None else None
    analyze: Callable[..., PreChamberResult]
    if pc.injection is not None:
        if not variable_composition:
            raise ValueError(f"{case.name}: an injection into the pre-chamber needs variable_composition=True.")
        main_lambda, unburned, products = _main_charge(loaded, _mass_before_injection(loaded))
        analyze = partial(
            analyze_fuelled_pre_chamber, fuelling=pc.injection, main_unburned=unburned, main_burned=products, main_fuel=op.fuel,
            main_lambda_air=main_lambda, humidity_kg_per_kg=op.intake_humidity_kg_per_kg or 0.0)
    else:
        mixture = op.unburned_mixture()
        analyze = partial(analyze_pre_chamber, mixture_pc=mixture, mixture_mc=mixture,
                          burned_mixture=op.burned_mixture() if variable_composition else None)
    traced_pc, traced_mc = pc.wall_heat_loss_j_per_deg, case.trace.wall_heat_loss_j_per_deg

    def with_losses(loss_pc: FloatArray | None, loss_mc: FloatArray | None) -> PreChamberResult:
        return analyze(
            case.trace.crank_angle_deg, pc.pressure_pa, case.trace.pressure_pa, case.volume_m3(), pc.geometry,
            rpm=op.rpm,
            pre_chamber_temperature_k=pc.temperature_k if temperatures else None,
            main_chamber_temperature_k=case.trace.temperature_k if temperatures else None,
            trapped_mass_kg=None if temperatures else op.trapped_mass_kg,
            wall_heat_loss_pc_j_per_deg=traced_pc if loss_pc is None else loss_pc,
            wall_heat_loss_mc_j_per_deg=traced_mc if loss_mc is None else loss_mc,
            main_chamber_dv_dtheta_m3_per_deg=dv_dtheta,
        )

    pre, main = _wall_loss_models(loaded, window_deg)
    return solve_wall_losses(with_losses, pre_chamber=pre, main_chamber=main)


@dataclass(frozen=True, slots=True)
class PreChamberReport:
    """Result of :func:`write_pre_chamber_report`.

    Attributes
    ----------
    case : LoadedCase
        The analyzed case.
    result : PreChamberResult
        Crank-angle-resolved two-volume analysis.
    metrics : PreChamberMetrics
        Scalar metrics.
    discharge_coefficient_estimate : float | None
        $C_D$ fitted to the traced mass transfer (``None`` with the orifice model).
    markdown : str
        Report text.
    report_path, metrics_path, figure_path : Path
        Written files.
    pressure_offset : PressureOffsetEstimate | None
        Offset that was removed from the pre-chamber pressure, if a window was given.
    offset_sensitivity : Mapping[str, float] | None
        Half the change of every metric between the analyses with the offset uncertainty
        added and subtracted [SI]; ``nan`` where one of them has no value.
    metrics_without_wall_loss : Mapping[str, float] | None
        The metrics without wall heat loss [SI]; ``None`` if the case states no loss.
    """

    case: LoadedCase
    result: PreChamberResult
    metrics: PreChamberMetrics
    discharge_coefficient_estimate: float | None
    markdown: str
    report_path: Path
    metrics_path: Path
    figure_path: Path
    pressure_offset: PressureOffsetEstimate | None = None
    offset_sensitivity: Mapping[str, float] | None = None
    metrics_without_wall_loss: Mapping[str, float] | None = None


def _injection_lines(loaded: LoadedCase, result: PreChamberResult, jet_start_deg: float) -> list[str]:
    """Report section on the fuel of the pre-chamber; empty without an injection."""
    pc, op = loaded.pre_chamber, loaded.case.operating_point
    if pc is None or pc.injection is None or result.pre_chamber_lambda is None or result.pre_chamber_fuel_fraction is None:
        return []
    fuel, main_lambda = pc.injection, _main_charge(loaded, _mass_before_injection(loaded))[0]
    theta = result.crank_angle_deg
    rows = [("Injected fuel energy", f"{fuel.mass_kg * fuel.fuel.lhv_j_per_kg:.4g} J"),
            ("λ of the whole engine (stated)", f"{op.lambda_air:.3f}"),
            ("λ of the main charge", f"{main_lambda:.3f}"),
            ("λ in the pre-chamber at the end of the injection", f"{np.interp(fuel.end_deg, theta, result.pre_chamber_lambda):.3f}")]
    for name, angle in (("the ignition timing", op.ignition_timing_deg), ("jet start", jet_start_deg)):
        if angle is not None and math.isfinite(angle) and theta[0] <= angle <= theta[-1]:
            rows.append((f"λ in the pre-chamber at {name} ({angle:.4g} deg ATDC)", f"{np.interp(angle, theta, result.pre_chamber_lambda):.3f}"))
    return ["## Fuel of the pre-chamber", "",
            f"{fuel.mass_kg * 1e6:.4g} mg of {fuel.fuel.name} are injected from {fuel.start_deg:g} to {fuel.end_deg:g} deg ATDC at "
            f"{fuel.fuel_temperature_k:g} K" + (f", latent heat {fuel.latent_heat_j_per_kg / 1e3:g} kJ/kg." if fuel.latent_heat_j_per_kg else "."), "",
            "| Quantity | Value |", "|---|---|", *(f"| {name} | {value} |" for name, value in rows), "",
            "λ is that of the uniformly mixed volume. A richer cloud near the spark plug is not resolved.", ""]


def _pre_chamber_checks(loaded: LoadedCase, result: PreChamberResult, referenced: bool) -> list[str]:
    """Input gaps that affect a two-volume analysis."""
    pc = loaded.pre_chamber
    assert pc is not None
    checks = []
    if result.mass_source == "orifice" and not referenced:
        checks.append(
            "The mass exchange is computed from the small pressure difference across the orifices. An "
            "offset between the two pressure traces of a few hundred pascals changes the pre-chamber heat "
            "release by tens of percent. Give a compression window (reference_window_deg) to estimate and "
            "remove the offset, or export the temperatures of both volumes."
        )
    case = loaded.case
    missing = [name for name, known in (
        ("main chamber", case.trace.wall_heat_loss_j_per_deg is not None or case.wall_heat_transfer is not None),
        ("pre-chamber", pc.wall_heat_loss_j_per_deg is not None or pc.wall_heat_loss_fraction is not None)) if not known]
    if missing:
        checks.append(f"No wall heat-loss data for the {' and the '.join(missing)}: the loss is taken as zero, "
                      "so the gross heat release there is too low by the actual loss.")
    if "pre-chamber" in missing:
        checks.append("A loss of 20 % of the pre-chamber heat release would raise this heat release by about 25 %. The "
                      "correlations for the cylinder do not describe a pre-chamber; state its loss with wall_heat_loss_fraction "
                      "in [pre_chamber] or as a column.")
    if case.trace.wall_heat_loss_j_per_deg is not None and case.wall_heat_transfer is not None:
        checks.append("The wall heat loss of the main chamber comes from the trace; the [wall_heat_transfer] table is not used.")
    return checks


def _describe_pre_chamber_losses(loaded: LoadedCase) -> list[str]:
    """Where the wall heat loss of each volume comes from, one list item per volume."""
    pc, case = loaded.pre_chamber, loaded.case
    assert pc is not None
    if case.trace.wall_heat_loss_j_per_deg is not None:
        main = "from the trace."
    elif case.wall_heat_transfer is not None and case.operating_point.wall_temperature_k is not None:
        main = f"{case.wall_heat_transfer.describe(case.operating_point.wall_temperature_k)} It is evaluated at the main-chamber temperature."
    else:
        main = "not stated, taken as zero."
    if pc.wall_heat_loss_j_per_deg is not None:
        pre = "from the trace."
    elif pc.wall_heat_loss_fraction is not None:
        pre = (f"stated as {100.0 * pc.wall_heat_loss_fraction:g} % of the pre-chamber heat release, wall temperature "
               f"{pc.wall_temperature_k:g} K. This is an input, not a result; only its course follows the gas pressure and temperature.")
    else:
        pre = "not stated, taken as zero."
    return [f"- Main chamber: {main}", f"- Pre-chamber: {pre}"]


def write_pre_chamber_report(
    case_path: str | Path,
    out_dir: str | Path,
    *,
    window_deg: tuple[float, float] = PRE_CHAMBER_WINDOW_DEG,
    figure: bool = True,
    variable_composition: bool = True,
    figure_format: FigureFormat = "png",
    reference_window_deg: tuple[float, float] | None = None,
    offset_uncertainty_pa: float | None = None,
) -> PreChamberReport:
    """Analyze a pre-chamber case file and write ``prechamber_report.md``, metrics CSV, and figure.

    ``variable_composition`` is passed to :func:`analyze_case_pre_chamber`;
    ``figure_format`` is ``"png"``, ``"pdf"``, or ``"svg"``.

    With ``reference_window_deg``, the offset between the two pressure traces is estimated
    over this part of the compression stroke and removed from the pre-chamber pressure.
    With ``offset_uncertainty_pa`` > 0, the analysis is repeated with this offset added and
    subtracted, and the report gives the change of every metric. Both default to the
    values of the ``[pre_chamber]`` table.

    If the case has a wall heat loss in either volume, the analysis is repeated without it,
    and the report gives both values of every metric.
    """
    figure_name = figure_file_name(PRE_CHAMBER_FIGURE_FILE, figure_format)
    loaded = load_case(case_path)
    if loaded.pre_chamber is not None:
        reference_window_deg = reference_window_deg or loaded.pre_chamber.reference_window_deg
        if offset_uncertainty_pa is None:
            offset_uncertainty_pa = loaded.pre_chamber.pressure_offset_uncertainty_pa
    offset = None
    if reference_window_deg is not None:
        offset = estimate_case_pressure_offset(loaded, reference_window_deg)
        loaded = _shift_pre_chamber(loaded, -offset.offset_pa)
    rpm = loaded.case.operating_point.rpm

    def analyze(case: LoadedCase) -> tuple[PreChamberResult, PreChamberMetrics]:
        res = analyze_case_pre_chamber(case, variable_composition=variable_composition, window_deg=window_deg)
        return res, pre_chamber_metrics(res, rpm=rpm, window_deg=window_deg)

    result, metrics = analyze(loaded)
    sensitivity: dict[str, float] | None = None
    if offset_uncertainty_pa:
        high, low = (analyze(_shift_pre_chamber(loaded, s * offset_uncertainty_pa))[1].as_dict() for s in (1.0, -1.0))
        sensitivity = {k: 0.5 * abs(high[k] - low[k]) for k in high}
    pc = loaded.pre_chamber
    assert pc is not None
    has_loss = any(v is not None for v in (pc.wall_heat_loss_j_per_deg, pc.wall_heat_loss_fraction,
                                           loaded.case.trace.wall_heat_loss_j_per_deg, loaded.case.wall_heat_transfer))
    adiabatic = analyze(_without_wall_loss(loaded))[1].as_dict() if has_loss else None
    cd_fit = estimate_discharge_coefficient(result) if result.mass_source == "trace" else None

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    figure_path = out / figure_name
    if figure:
        plot_pre_chamber(
            result.crank_angle_deg, pc.pressure_pa, loaded.case.trace.pressure_pa,
            result.transfer_rate_kg_per_deg * 6.0 * rpm,
            result.dq_pc_gross_j_per_deg, result.dq_mc_gross_j_per_deg,
            jet_window_deg=(metrics.jet_start_deg, metrics.jet_end_deg),
            theta_limits_deg=window_deg, title=loaded.case.name, save_path=figure_path,
        )

    from combusta import __version__

    values = metrics.as_dict()
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    geo = pc.geometry
    lines = ["# Pre-chamber analysis", "", f"Generated by Combusta {__version__} on {stamp}.", ""]
    if loaded.case.is_synthetic:
        lines += ["> [!WARNING]",
                  "> This case contains **synthetic verification data**. The numbers are not engineering results.", ""]
    lines += ["## Case", "", *_provenance_table([loaded]), "",
              f"- Pre-chamber signals: `{pc.file.name}` (SHA-256 `{pc.sha256[:16]}`)",
              f"- Pre-chamber volume {geo.volume_m3 * 1e6:.4g} cm³; {geo.orifice_count} orifices of "
              f"{geo.orifice_diameter_m * 1e3:.4g} mm (total area {geo.flow_area_m2 * 1e6:.4g} mm²); "
              f"C_D = {geo.discharge_coefficient:g}",
              f"- Mass exchange from: **{'zone temperature traces' if result.mass_source == 'trace' else 'orifice model with the trapped mass'}**",
              ""]
    lines += ["## Data checks", "",
              *([f"- {c}" for c in _pre_chamber_checks(loaded, result, offset is not None)] or ["- All checks passed."]), ""]
    if offset is not None:
        lines += ["## Pressure offset", "",
                  f"Pressure offset of the pre-chamber trace, estimated over {offset.window_deg[0]:g} to "
                  f"{offset.window_deg[1]:g} deg ATDC and removed: **{offset.offset_pa:.0f} Pa** (standard uncertainty "
                  f"from noise {offset.standard_uncertainty_pa:.2g} Pa, residual {offset.residual_rms_pa:.2g} Pa rms). "
                  f"The compression stroke corresponds to C_D = {offset.effective_discharge_coefficient:.3f} "
                  f"(case file: {geo.discharge_coefficient:g}); the analysis uses the value of the case file.", ""]
    if adiabatic is not None:
        lines += ["## Wall heat loss", "", *_describe_pre_chamber_losses(loaded), "",
                  "The results below are given with and without this loss. The pressure difference and the times at which the "
                  "jet starts and ends come from the two pressures alone, so they do not depend on it.", ""]
    header = "| Metric | Unit | Value |"
    if adiabatic is not None:
        header += " Without wall heat loss |"
    if sensitivity is not None:
        header += f" Change for ±{offset_uncertainty_pa:g} Pa |"
    lines += ["## Results", "", header, "|---|---|---|" + "---|" * sum(v is not None for v in (adiabatic, sensitivity))]

    def shown(value: float, factor: float) -> str:
        return "–" if not math.isfinite(value) else f"{value * factor:.4g}"

    for key, label, unit, factor in _PRE_CHAMBER_DISPLAY:
        change = "" if adiabatic is None else f" {shown(adiabatic[key], factor)} |"
        change += "" if sensitivity is None else f" ±{shown(sensitivity[key], factor)} |"
        lines.append(f"| {label} | {unit} | {shown(values[key], factor)} |{change}")
    lines.append("")
    lines += _injection_lines(loaded, result, metrics.jet_start_deg)
    if cd_fit is not None:
        lines += [f"Effective discharge coefficient fitted to the traced mass transfer: **{cd_fit:.3f}** "
                  f"(case file: {geo.discharge_coefficient:g}). A large difference means the orifice model "
                  "with the declared C_D does not reproduce the exported mass exchange.", ""]
    lines += ["## Assumptions", "",
              "- The case trace describes the main chamber only; the pre-chamber volume is not part of it.",
              *(["- Each volume is one zone of uniform state: a mixture of unburned charge and "
                 "complete-combustion products with its own burned mass fraction, which changes by "
                 "combustion and by the burned gas the flow carries. The gross heat release is the chemical "
                 "heat release at 298.15 K; burned gas brought in by the jet is not counted as heat release "
                 "of the receiving volume. Residual gas at the start of the trace counts as unburned charge."]
                if result.pre_chamber_burned_fraction is not None else
                ["- Each volume is one zone of uniform state with the frozen unburned-charge gas model; gas "
                 "entering a volume takes on that volume's gas model. With hydrogen this biases the absolute "
                 "heat release; timing quantities are less sensitive."]),
              *(["- The fuel of the pre-chamber enters at a constant rate, evaporates at once, and mixes with the whole "
                 "volume. Both fuels burn in the proportion in which the unburned gas holds them."]
                if pc.injection is not None else []),
              "- Orifice flow is quasi-steady and isentropic with a constant discharge coefficient.", ""]
    if figure:
        lines += ["## Figure", "", _figure_markdown("Pre-chamber analysis", figure_name), ""]
    markdown = "\n".join(lines)
    report_path = out / PRE_CHAMBER_REPORT_FILE
    report_path.write_text(markdown + "\n", encoding="utf-8")
    metrics_path = out / PRE_CHAMBER_METRICS_FILE
    import pandas as pd

    pd.DataFrame([{"metric": k, "label": label, "value_si": values[k], "display_unit": unit,
                   "value_display": values[k] * f,
                   **({} if adiabatic is None else {"no_wall_loss_si": adiabatic[k]}),
                   **({} if sensitivity is None else {"offset_change_si": sensitivity[k]})}
                  for k, label, unit, f in _PRE_CHAMBER_DISPLAY]
                 ).to_csv(metrics_path, index=False)
    return PreChamberReport(
        case=loaded, result=result, metrics=metrics, discharge_coefficient_estimate=cd_fit,
        markdown=markdown, report_path=report_path, metrics_path=metrics_path, figure_path=figure_path,
        pressure_offset=offset, offset_sensitivity=sensitivity, metrics_without_wall_loss=adiabatic,
    )


MEASUREMENT_REPORT_FILE: Final[str] = "measurement_uncertainty.md"
MEASUREMENT_METRICS_FILE: Final[str] = "measurement_uncertainty.csv"


@dataclass(frozen=True, slots=True)
class MeasurementReport:
    """Result of :func:`write_measurement_report`.

    Attributes
    ----------
    case : LoadedCase
        The analyzed case.
    result : MeasurementUncertaintyResult
        Uncertainty budget.
    markdown : str
        Report text.
    report_path, metrics_path : Path
        Written files.
    """

    case: LoadedCase
    result: MeasurementUncertaintyResult
    markdown: str
    report_path: Path
    metrics_path: Path


def write_measurement_report(
    case_path: str | Path,
    out_dir: str | Path,
    *,
    inputs: PressureMeasurementUncertainty | None = None,
    analysis_inputs: AnalysisInputUncertainty | None = None,
    n_samples: int = 500,
    seed: int | None = 0,
    savgol_window: int | None = None,
    combustion_window_deg: tuple[float, float] = (-40.0, 90.0),
    gross_window_deg: tuple[float, float] = (-180.0, 180.0),
    revolutions_per_cycle: int = 2,
) -> MeasurementReport:
    """Propagate errors of the pressure and of the other analysis inputs for a case file and write the budget.

    ``inputs`` overrides the case file's ``[measurement]`` table, and ``analysis_inputs`` its
    ``[input_uncertainty]`` table. ``savgol_window``
    applies a zero-phase Savitzky-Golay filter (cubic) of that odd window length to
    every trace, as in the processing of real data.
    """
    loaded = load_case(case_path)
    meas = inputs or loaded.measurement
    stated = analysis_inputs or loaded.input_uncertainty
    if meas is None and stated is None:
        raise ValueError(f"{loaded.case.name}: no measurement uncertainties given ([measurement], [input_uncertainty], or "
                         "options).")
    noise_filter: NoiseFilter | None = None
    if savgol_window is not None:
        window = savgol_window

        def noise_filter(theta: FloatArray, p: FloatArray) -> FloatArray:  # noqa: ARG001
            return savgol_zero_phase(p, window, 3)

    result = pressure_measurement_uncertainty(
        loaded.case, meas or PressureMeasurementUncertainty(), n_samples=n_samples, seed=seed, noise_filter=noise_filter,
        analysis_inputs=stated,
        combustion_window_deg=combustion_window_deg, gross_window_deg=gross_window_deg,
        revolutions_per_cycle=revolutions_per_cycle,
    )

    from combusta import __version__

    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = ["# Uncertainty of the cycle metrics", "", f"Generated by Combusta {__version__} on {stamp}.", ""]
    if loaded.case.is_synthetic:
        lines += ["> [!WARNING]",
                  "> This case contains **synthetic verification data**. The numbers are not engineering results.", ""]
    lines += ["## Case", "", *_provenance_table([loaded]), ""]
    lines += ["## Inputs (standard uncertainties, normal, independent)", ""]
    if meas is None:
        lines += ["- Pressure measurement: not given"]
    else:
        lines += [f"- TDC phasing: {meas.tdc_offset_deg:g} deg",
                  f"- Pegging offset: {meas.pegging_offset_pa * 1e-5:g} bar",
                  f"- Transducer gain: {meas.gain_relative * 100:g} %",
                  f"- Sample noise: {meas.noise_pa * 1e-5:g} bar"
                  + (f" (filtered with a {savgol_window}-point zero-phase Savitzky-Golay filter)" if savgol_window else ""),
                  "- Thermal shock: " + (f"{meas.thermal_shock.name}, residual rectangular between "
                                         f"{meas.thermal_shock.residual_low * 100:+g} % and "
                                         f"{meas.thermal_shock.residual_high * 100:+g} % of gross IMEP"
                                         if meas.thermal_shock else "not given")]
    for source, u in ({} if stated is None else stated.stated()).items():
        amount = {"compression_ratio": f"{u:g}", "wall_temperature": f"{u:g} K"}.get(source, f"{u * 100:g} %")
        lines += [f"- {INPUT_SOURCE_LABELS[source]}: {amount}"]
    lines += [""]
    lines += ["## Uncertainty budget", "", result.to_markdown(), ""]
    if result.corrections:
        lines += ["The thermal-shock correction is the estimated systematic error of the measured gross-work "
                  "metrics; add it to the nominal value. It is not included in the uncertainty.", ""]
    lines += ["Contribution columns are |c_i u_i| from central differences (linear propagation, JCGM 100:2008). "
              "The Monte Carlo column combines all sources including noise; its ± value is the standard error "
              "of the standard deviation. The number of trials is far below what JCGM 101:2008 recommends for "
              "coverage intervals, so none are reported.", ""]
    if result.notes:
        lines += ["## Notes", ""] + [f"- {n}" for n in result.notes] + [""]
    lines += ["## Not included", "",
              ("- Thermal shock of the transducer (an intra-cycle, load-dependent error)."
               if meas is None or meas.thermal_shock is None else
               "- Thermal shock in metrics other than gross work (net IMEP, heat release, burn angles, "
               "peak pressure): the correlation describes gross IMEP only."),
              *([f"- Analysis inputs without a stated uncertainty, taken as exact: {', '.join(missing).lower()} "
                 "([input_uncertainty])."] if (missing := unstated_inputs(loaded.case, stated)) else []),
              "- Crank-angle encoder resolution and errors of bore, stroke, and connecting rod.",
              "- Cycle-to-cycle variation: combine with the Type A uncertainty of the cycle mean "
              "(`combusta.vv.experimental_uncertainty`).", ""]
    markdown = "\n".join(lines)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    report_path = out / MEASUREMENT_REPORT_FILE
    report_path.write_text(markdown + "\n", encoding="utf-8")
    metrics_path = out / MEASUREMENT_METRICS_FILE
    result.to_dataframe().to_csv(metrics_path, index=False)
    return MeasurementReport(case=loaded, result=result, markdown=markdown, report_path=report_path,
                             metrics_path=metrics_path)


VALIDATION_REPORT_FILE: Final[str] = "validation_report.md"
VALIDATION_METRICS_FILE: Final[str] = "validation.csv"

IGNITION_TIMING_TOLERANCE_DEG: Final[float] = 0.1
"""Difference in spark timing above which a validation report warns [deg] (a Combusta heuristic)."""


@dataclass(frozen=True, slots=True)
class ValidationReport:
    """Result of :func:`write_validation_report`.

    Attributes
    ----------
    validation : CaseValidation
        Comparison error and validation uncertainty per metric.
    simulation, experiment : LoadedCase
        The loaded cases.
    markdown : str
        Report text.
    report_path, metrics_path : Path
        Written files.
    warnings : tuple[str, ...]
        Data checks that failed.
    """

    validation: CaseValidation
    simulation: LoadedCase
    experiment: LoadedCase
    markdown: str
    report_path: Path
    metrics_path: Path
    warnings: tuple[str, ...]


def _wall_loss_origin(loaded: LoadedCase) -> str:
    case = loaded.case
    if case.trace.wall_heat_loss_j_per_deg is not None:
        return "the trace"
    model = case.wall_heat_transfer
    if model is None or case.operating_point.wall_temperature_k is None:
        return "no data (taken as zero)"
    return f"the {model.model.capitalize()} correlation"


def _validation_checks(simulation: LoadedCase, experiment: LoadedCase) -> list[str]:
    """Differences between the two cases that enter E, and uncertainty tables of the wrong case."""
    checks = []
    s, d = simulation.case, experiment.case
    pairs = [
        ("speed", s.operating_point.rpm, d.operating_point.rpm, "rpm", 1.0),
        ("lambda", s.operating_point.lambda_air, d.operating_point.lambda_air, "", 1.0),
        ("fuel mass per cycle", s.operating_point.fuel_mass_per_cycle_kg,
         d.operating_point.fuel_mass_per_cycle_kg, "mg", 1.0e6),
        ("recirculated and residual gas", s.operating_point.burned_gas_mass_fraction,
         d.operating_point.burned_gas_mass_fraction, "%", 100.0),
        ("trapped mass", s.operating_point.trapped_mass_kg, d.operating_point.trapped_mass_kg, "mg", 1.0e6),
        ("intake pressure", s.operating_point.intake_pressure_pa, d.operating_point.intake_pressure_pa, "bar", 1.0e-5),
        ("intake temperature", s.operating_point.intake_temperature_k, d.operating_point.intake_temperature_k, "K", 1.0),
        ("bore", s.geometry.bore_m, d.geometry.bore_m, "mm", 1.0e3),
        ("stroke", s.geometry.stroke_m, d.geometry.stroke_m, "mm", 1.0e3),
        ("connecting rod", s.geometry.conrod_m, d.geometry.conrod_m, "mm", 1.0e3),
        ("compression ratio", s.geometry.compression_ratio, d.geometry.compression_ratio, "", 1.0),
    ]
    differences = [
        f"{label} ({a * f:.4g} and {b * f:.4g}{' ' + unit if unit else ''})" for label, a, b, unit, f in pairs
        if a is not None and b is not None and abs(a - b) > OPERATING_POINT_SPREAD_WARNING * max(abs(a), abs(b))
    ]
    timing = s.operating_point.ignition_timing_deg, d.operating_point.ignition_timing_deg
    if timing[0] is not None and timing[1] is not None and abs(timing[0] - timing[1]) > IGNITION_TIMING_TOLERANCE_DEG:
        differences.append(f"spark timing ({timing[0]:g} and {timing[1]:g} deg ATDC)")
    if s.operating_point.direct_injection != d.operating_point.direct_injection:
        differences.append("direct injection ([operating_point.direct_injection])")
    humidity = [1e3 * (op.intake_humidity_kg_per_kg or 0.0) for op in (s.operating_point, d.operating_point)]
    if abs(humidity[0] - humidity[1]) > 1e3 * HUMIDITY_DIFFERENCE_WARNING:
        differences.append(f"intake humidity ({humidity[0]:.3g} and {humidity[1]:.3g} g per kg dry air)")
    if s.operating_point.fuel != d.operating_point.fuel:
        differences.append(f"fuel ({s.operating_point.fuel.name} and {d.operating_point.fuel.name})")
    if differences:
        checks.append(f"The cases differ in {', '.join(differences)}. S and D must describe the same conditions; "
                      "part of E is due to these differences.")
    origins = _wall_loss_origin(simulation), _wall_loss_origin(experiment)
    if origins[0] != origins[1]:
        checks.append(f"The wall heat loss comes from {origins[0]} for {s.name} and from {origins[1]} for {d.name}. "
                      "This difference enters E of the gross heat release and the burn angles.")
    if experiment.uncertainties:
        checks.append(f"{d.name}: the [uncertainty] table holds numerical uncertainties and is not used for the "
                      "experiment; use [measurement] and [experiment].")
    if simulation.pegging is not None:
        checks.append(f"{s.name}: S is evaluated from the mean of {simulation.pegging.trace.n_cycles} cycles.")
    for name, table in (("measurement", simulation.measurement), ("input_uncertainty", simulation.input_uncertainty),
                        ("experiment", simulation.experiment)):
        if table is not None:
            checks.append(f"{s.name}: the [{name}] table is not used for the simulation.")
    return checks


def _validate_pair(
    simulation: LoadedCase, experiment: LoadedCase, *, coverage_factor: float, numerical_coverage_factor: float,
    combustion_window_deg: tuple[float, float], gross_window_deg: tuple[float, float], revolutions_per_cycle: int,
    variable_composition: bool,
) -> tuple[CaseValidation, list[str]]:
    """Validation of one simulation with the uncertainties of both case files, and the data checks."""
    recorded = None if experiment.pegging is None else analyze_cycles(
        experiment.case, experiment.pegging.trace,
        combustion_window_deg=combustion_window_deg, gross_window_deg=gross_window_deg,
        revolutions_per_cycle=revolutions_per_cycle, variable_composition=variable_composition)
    result = validate_cases(
        simulation.case, experiment.case,
        cycles=recorded,
        numerical_uncertainties=simulation.uncertainties,
        measurement=experiment.measurement,
        analysis_inputs=experiment.input_uncertainty,
        experiment_uncertainty=experiment.experiment,
        coverage_factor=coverage_factor,
        numerical_coverage_factor=numerical_coverage_factor,
        combustion_window_deg=combustion_window_deg,
        gross_window_deg=gross_window_deg,
        revolutions_per_cycle=revolutions_per_cycle,
        variable_composition=variable_composition,
    )
    reported = {m.key for m in (*result.metrics, *result.incomplete)}
    warnings = _data_checks((simulation, replace(experiment, uncertainties={})), reported, significance_test=False)
    return result, warnings + _validation_checks(simulation, experiment)


def write_validation_report(
    simulation_path: str | Path,
    experiment_path: str | Path,
    out_dir: str | Path,
    *,
    coverage_factor: float = DEFAULT_VALIDATION_COVERAGE_FACTOR,
    numerical_coverage_factor: float = DEFAULT_GCI_COVERAGE_FACTOR,
    combustion_window_deg: tuple[float, float] = (-40.0, 90.0),
    gross_window_deg: tuple[float, float] = (-180.0, 180.0),
    revolutions_per_cycle: int = 2,
    variable_composition: bool = True,
) -> ValidationReport:
    """Validate a simulation case file against an experiment case file and write the report.

    The numerical uncertainty comes from ``[uncertainty]`` of the simulation, the
    experimental uncertainty from ``[measurement]``, ``[input_uncertainty]``, and ``[experiment]`` of the experiment;
    see :func:`combusta.case_validation.validate_cases`. Writes ``validation_report.md``
    and ``validation.csv`` to ``out_dir``.
    """
    from combusta import __version__

    simulation, experiment = load_case(simulation_path), load_case(experiment_path)
    loaded = (simulation, experiment)
    result, warnings = _validate_pair(
        simulation, experiment, coverage_factor=coverage_factor, numerical_coverage_factor=numerical_coverage_factor,
        combustion_window_deg=combustion_window_deg, gross_window_deg=gross_window_deg,
        revolutions_per_cycle=revolutions_per_cycle, variable_composition=variable_composition)

    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = ["# Validation of a simulation against an experiment", "",
             f"Generated by Combusta {__version__} on {stamp}. Method: ASME V&V 20-2009.", ""]
    if result.contains_synthetic:
        lines += ["> [!WARNING]",
                  "> This validation contains **synthetic verification data**. The numbers are not engineering results.",
                  ""]
    lines += ["## Cases", "", f"- Simulation: **{simulation.case.name}** (`{_display_path(simulation.case_file)}`)",
              f"- Experiment: **{experiment.case.name}** (`{_display_path(experiment.case_file)}`)", "",
              *_provenance_table(loaded), *_emission_inputs_table(loaded), ""]
    lines += ["## Data checks", "", *([f"- {w}" for w in warnings] or ["- All checks passed."]), ""]
    lines += ["## Results", "", result.to_markdown(), ""]
    if result.metrics:
        lines += ["## Origin of the validation uncertainty", "",
                  "Standard uncertainties; u_val is their root-sum-square.", "", result.contributions_markdown(), ""]
    if result.incomplete:
        lines += ["## Not enough information", "",
                  "No verdict is given for these metrics: without the missing part u_val would be too small, and an "
                  "error could be taken for a model error that does not exist. State a negligible part as 0.", "",
                  result.incomplete_markdown(), ""]
    lines += ["## Assumptions", "",
              "- u_input = 0: the uncertainty of the simulation inputs (boundary conditions, fuel properties, wall "
              "temperatures) is not evaluated. The interval of the model error therefore also contains the effect of "
              "input errors.",
              f"- The numerical uncertainties of the case file are expanded values and were divided by "
              f"{numerical_coverage_factor:g} to obtain standard uncertainties.",
              "- All parts of u_val are independent. "
              + ("The cycle-to-cycle part assumes independent cycles." if experiment.pegging is None else
                 "The cycle-to-cycle part is corrected for the correlation of the recorded cycles (Bayley & "
                 "Hammersley, 1946); a standard deviation stated in the case file is taken as that of independent "
                 "cycles."),
              ("- D is evaluated from the trace of the case file. If that is an average over cycles, its peak pressure, "
               "pressure-rise rate, and burn angles differ from the mean of the single-cycle values."
               if experiment.pegging is None else
               f"- D is the mean of the single-cycle values of {experiment.pegging.trace.n_cycles} cycles for every "
               "metric that depends on the pressure; the scatter comes from the same cycles. ISFC and specific emissions "
               "follow from the mean work."),
              *(f"- {n}" for n in result.notes), ""]
    settings = {"coverage_factor": coverage_factor, "numerical_coverage_factor": numerical_coverage_factor,
                "combustion_window_deg": combustion_window_deg, "gross_window_deg": gross_window_deg,
                "revolutions_per_cycle": revolutions_per_cycle, "variable_composition": variable_composition}
    lines += ["## Analysis settings", "", *(f"- `{k}` = `{v}`" for k, v in settings.items()), ""]
    lines += ["## Analysis notes", ""]
    for metrics in (result.simulation, result.experiment):
        lines += [f"**{metrics.case_name}**", "", *(f"- {note}" for note in metrics.notes), ""]
    markdown = "\n".join(lines)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    report_path = out / VALIDATION_REPORT_FILE
    report_path.write_text(markdown + "\n", encoding="utf-8")
    metrics_path = out / VALIDATION_METRICS_FILE
    result.to_dataframe().to_csv(metrics_path, index=False)
    return ValidationReport(validation=result, simulation=simulation, experiment=experiment, markdown=markdown,
                            report_path=report_path, metrics_path=metrics_path, warnings=tuple(warnings))


VALIDATION_SWEEP_REPORT_FILE: Final[str] = "validation_sweep_report.md"
VALIDATION_SWEEP_METRICS_FILE: Final[str] = "validation_sweep.csv"
VALIDATION_SWEEP_TRENDS_FILE: Final[str] = "validation_trends.csv"
VALIDATION_SWEEP_FIGURE_FILE: Final[str] = "validation_sweep.png"


@dataclass(frozen=True, slots=True)
class ValidationSweepReport:
    """Result of :func:`write_validation_sweep_report`.

    Attributes
    ----------
    sweep : ValidationSweep
        Validation of every point, and mean and slope of the comparison error.
    pairs : Mapping[str, tuple[LoadedCase, LoadedCase]]
        Simulation and experiment of every operating point.
    markdown : str
        Report text.
    report_path, metrics_path, trends_path : Path
        Written report, table of all points, and table of means and slopes.
    figure_path : Path | None
        Written figure; ``None`` without a figure or a metric with a verdict.
    warnings : tuple[str, ...]
        Data checks that failed, with the name of the operating point.
    """

    sweep: ValidationSweep
    pairs: Mapping[str, tuple[LoadedCase, LoadedCase]]
    markdown: str
    report_path: Path
    metrics_path: Path
    trends_path: Path
    figure_path: Path | None
    warnings: tuple[str, ...]


def _match_points(
    simulations: Sequence[LoadedCase], experiments: Sequence[LoadedCase],
) -> dict[str, tuple[LoadedCase, LoadedCase]]:
    """Pairs of cases with the same ``validation_point``; nothing is left out or matched by order."""
    sides: list[dict[str, LoadedCase]] = []
    for role, cases in (("simulations", simulations), ("experiments", experiments)):
        side: dict[str, LoadedCase] = {}
        for item in cases:
            if item.validation_point is None:
                raise ValueError(f"No validation_point in {_display_path(item.case_file)}; it names the operating point by "
                                 "which simulation and experiment are matched.")
            if item.validation_point in side:
                raise ValueError(f"Two {role} have the validation_point '{item.validation_point}': "
                                 f"{side[item.validation_point].case.name} and {item.case.name}.")
            side[item.validation_point] = item
        sides.append(side)
    s, d = sides
    if set(s) != set(d):
        alone = [f"'{k}' has no experiment" for k in s if k not in d] + [f"'{k}' has no simulation" for k in d if k not in s]
        raise ValueError(f"The operating points do not match: {', '.join(alone)}.")
    return {k: (s[k], d[k]) for k in s}


def write_validation_sweep_report(
    simulation_paths: Sequence[str | Path],
    experiment_paths: Sequence[str | Path],
    out_dir: str | Path,
    *,
    over: str | None = None,
    independent_errors: Collection[str] = (),
    coverage_factor: float = DEFAULT_VALIDATION_COVERAGE_FACTOR,
    numerical_coverage_factor: float = DEFAULT_GCI_COVERAGE_FACTOR,
    figure: bool = True,
    figure_format: FigureFormat = "png",
    combustion_window_deg: tuple[float, float] = (-40.0, 90.0),
    gross_window_deg: tuple[float, float] = (-180.0, 180.0),
    revolutions_per_cycle: int = 2,
    variable_composition: bool = True,
) -> ValidationSweepReport:
    """Validate a simulation at several operating points and write the report.

    A simulation and an experiment belong together if their case files have the same ``validation_point``. Every
    pair is validated as by :func:`write_validation_report`; :func:`combusta.validation_sweep.validation_sweep`
    describes the mean and the slope of the errors. Writes ``validation_sweep_report.md``, ``validation_sweep.csv``
    (one row per point and metric), ``validation_trends.csv``, and ``validation_sweep.png`` (or ``.pdf`` / ``.svg``).

    Parameters
    ----------
    simulation_paths, experiment_paths : Sequence[str | Path]
        Case files or their directories, in any order.
    out_dir : str | Path
        Output directory.
    over : str | None
        Varied quantity (:data:`combusta.validation_sweep.SWEEP_QUANTITIES` or ``"imep_gross"``); by default the
        only input that differs between the experiments.
    independent_errors : Collection[str]
        Error sources of the experiment that differ from point to point.
    """
    from combusta import __version__

    figure_name = figure_file_name(VALIDATION_SWEEP_FIGURE_FILE, figure_format)
    pairs = _match_points([load_case(p) for p in simulation_paths], [load_case(p) for p in experiment_paths])
    quantity = varied_quantity([d.case for _, d in pairs.values()]) if over is None else over
    points, warnings = [], []
    for name, (simulation, experiment) in pairs.items():
        result, checks = _validate_pair(
            simulation, experiment, coverage_factor=coverage_factor, numerical_coverage_factor=numerical_coverage_factor,
            combustion_window_deg=combustion_window_deg, gross_window_deg=gross_window_deg,
            revolutions_per_cycle=revolutions_per_cycle, variable_composition=variable_composition)
        points.append(ValidationPoint(name, point_value(quantity, experiment.case, result), result))
        warnings += [f"{name}: {check}" for check in checks]
    sweep = validation_sweep(points, quantity=quantity, independent_errors=independent_errors)
    pairs = {p.name: pairs[p.name] for p in sweep.points}

    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = ["# Validation of a simulation at several operating points", "",
             f"Generated by Combusta {__version__} on {stamp}. Method: ASME V&V 20-2009, applied to every point.", ""]
    if any(p.validation.contains_synthetic for p in sweep.points):
        lines += ["> [!WARNING]",
                  "> This validation contains **synthetic verification data**. The numbers are not engineering results.",
                  ""]
    axis = sweep.axis
    unit = "" if axis.unit == "-" else f" [{axis.unit}]"
    lines += ["## Operating points", "", f"| Point | {axis.label}{unit} | Simulation | Experiment |", "|---|---|---|---|",
              *(f"| {p.name} | {p.value * axis.si_to_display:.4g} | {pairs[p.name][0].case.name} "
                f"(`{_display_path(pairs[p.name][0].case_file)}`) | {pairs[p.name][1].case.name} "
                f"(`{_display_path(pairs[p.name][1].case_file)}`) |" for p in sweep.points), "",
              *_provenance_table([item for pair in pairs.values() for item in pair]), ""]
    lines += ["## Data checks", "", *([f"- {w}" for w in warnings] or ["- All checks passed."]), ""]
    lines += ["## Mean and trend of the error", "", sweep.to_markdown(), ""]
    figure_path = None
    if figure and sweep.metrics:
        figure_path = Path(out_dir) / figure_name
        lines += [_figure_markdown("Comparison error and interval of the model error over the varied quantity", figure_name), ""]
    lines += ["## Results per metric", ""]
    for m in sweep.metrics:
        lines += [f"### {m.label}" + (f" [{m.display_unit}]" if m.display_unit else ""), "", sweep.metric_markdown(m.key), ""]
    lines += ["\"Model error resolved\" means \\|E\\| > k·u_val with k = " + f"{coverage_factor:g}. \"Within the uncertainty\" does "
              "not show that the model is correct, only that its error cannot be told apart from the uncertainty. "
              f"`{VALIDATION_SWEEP_METRICS_FILE}` lists the parts of u_val at every point.", ""]
    missing: dict[tuple[str, tuple[str, ...]], list[str]] = {}
    for p in sweep.points:
        for i in p.validation.incomplete:
            missing.setdefault((i.label, i.missing), []).append(p.name)
    if missing:
        lines += ["## Not enough information", "",
                  "No verdict is given here: without the missing part u_val would be too small. State a negligible part as 0.",
                  "", "| Metric | Points | Missing |", "|---|---|---|",
                  *(f"| {label} | {'all' if len(names) == len(sweep.points) else ', '.join(names)} | {'; '.join(parts)} |"
                    for (label, parts), names in missing.items()), ""]
    notes: dict[str, list[str]] = {}
    for p in sweep.points:
        for note in p.validation.notes:
            notes.setdefault(note, []).append(p.name)
    lines += ["## Assumptions", "",
              "- u_input = 0: the uncertainty of the simulation inputs is not evaluated. The interval of the model error "
              "therefore also contains the effect of input errors.",
              f"- The numerical uncertainties of the case files are expanded values and were divided by "
              f"{numerical_coverage_factor:g} to obtain standard uncertainties.",
              "- At each point, all parts of u_val are independent of each other.",
              "- D is the mean of the single-cycle values where the experiment is a recording of many cycles, and otherwise "
              "the value of the trace in the case file.",
              *(f"- {note}" + ("" if len(names) == len(sweep.points) else f" (point {', '.join(names)})")
                for note, names in notes.items()), ""]
    settings = {"over": quantity, "independent_errors": sweep.independent_errors, "coverage_factor": coverage_factor,
                "numerical_coverage_factor": numerical_coverage_factor, "combustion_window_deg": combustion_window_deg,
                "gross_window_deg": gross_window_deg, "revolutions_per_cycle": revolutions_per_cycle,
                "variable_composition": variable_composition}
    lines += ["## Analysis settings", "", *(f"- `{k}` = `{v}`" for k, v in settings.items()), ""]
    lines += ["## Analysis notes", ""]
    for p in sweep.points:
        for metrics in (p.validation.simulation, p.validation.experiment):
            lines += [f"**{p.name}, {metrics.case_name}**", "", *(f"- {note}" for note in metrics.notes), ""]
    markdown = "\n".join(lines)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    report_path, metrics_path, trends_path = (
        out / name for name in (VALIDATION_SWEEP_REPORT_FILE, VALIDATION_SWEEP_METRICS_FILE, VALIDATION_SWEEP_TRENDS_FILE))
    report_path.write_text(markdown + "\n", encoding="utf-8")
    sweep.to_dataframe().to_csv(metrics_path, index=False)
    sweep.trends_dataframe().to_csv(trends_path, index=False)
    if figure_path is not None:
        plot_validation_sweep(sweep, save_path=figure_path)
    return ValidationSweepReport(sweep=sweep, pairs=pairs, markdown=markdown, report_path=report_path,
                                 metrics_path=metrics_path, trends_path=trends_path, figure_path=figure_path,
                                 warnings=tuple(warnings))


MULTICYCLE_REPORT_FILE: Final[str] = "multicycle_report.md"
MULTICYCLE_STATISTICS_FILE: Final[str] = "multicycle_statistics.csv"
MULTICYCLE_CYCLES_FILE: Final[str] = "multicycle_cycles.csv"
MULTICYCLE_FIGURE_FILE: Final[str] = "multicycle.png"


@dataclass(frozen=True, slots=True)
class MultiCycleReport:
    """Result of :func:`write_multicycle_report`.

    Attributes
    ----------
    case : LoadedCase
        The loaded recording; ``case.pegging`` holds the pegged cycles.
    result : MultiCycleResult
        Metrics per cycle and their statistics.
    convergence : CovConvergence | None
        Convergence of the COV of gross IMEP (``None`` if it is not defined).
    markdown : str
        Report text.
    report_path, statistics_path, cycles_path, figure_path : Path
        Written files.
    warnings : tuple[str, ...]
        Data checks that failed.
    knock : KnockStatistics | None
        Knock statistics, if a band was given.
    """

    case: LoadedCase
    result: MultiCycleResult
    convergence: CovConvergence | None
    markdown: str
    report_path: Path
    statistics_path: Path
    cycles_path: Path
    figure_path: Path
    warnings: tuple[str, ...]
    knock: KnockStatistics | None = None


def _multicycle_checks(loaded: LoadedCase, result: MultiCycleResult) -> list[str]:
    """Properties of a recording that limit its statistics."""
    checks = []
    if "ignored_columns" in loaded.case.metadata:
        checks.append(f"Columns that were not used: {loaded.case.metadata['ignored_columns']}.")
    exponents = None if loaded.pegging is None else loaded.pegging.polytropic_exponents
    if exponents is not None:
        low, high = DEFAULT_EXPONENT_BOUNDS
        at_bound = int(sum(min(n - low, high - n) < 1.0e-3 for n in exponents))
        if at_bound:
            checks.append(f"The estimated polytropic exponent of {at_bound} cycles lies at a limit of the search interval "
                          f"[{low:g}, {high:g}]; the window is not polytropic or too noisy, or "
                          "the compression ratio is wrong.")
    return checks + sequence_notes({k: st for k, st in result.statistics.items() if k in METRIC_SPECS},
                                   result.cycle_numbers)


def write_multicycle_report(
    case_path: str | Path,
    out_dir: str | Path,
    *,
    misfire_fraction: float | None = None,
    partial_burn_fraction: float | None = None,
    cov_tolerance: float = 0.03,
    knock_band_hz: tuple[float, float] | Literal["auto"] | None = None,
    knock_threshold_pa: float | None = None,
    figure: bool = True,
    figure_format: FigureFormat = "png",
    combustion_window_deg: tuple[float, float] = (-40.0, 90.0),
    gross_window_deg: tuple[float, float] = (-180.0, 180.0),
    revolutions_per_cycle: int = 2,
    variable_composition: bool = True,
) -> MultiCycleReport:
    """Analyze the cycles of a case file with trace format ``"csv_cycles"`` and write the report.

    The cycles are pegged as the ``[pegging]`` table of the case file states. Both thresholds of
    :func:`combusta.multicycle.analyze_cycles` are needed for a classification and have no
    default. ``cov_tolerance`` is the band of :func:`combusta.multicycle.cov_convergence`.
    With ``knock_band_hz`` the report also contains the knock statistics of :func:`combusta.knock.analyze_knock` in
    the combustion window; ``knock_threshold_pa`` is the MAPO above which a cycle counts as knocking.
    Writes ``multicycle_report.md``, ``multicycle_statistics.csv`` (one row per metric),
    ``multicycle_cycles.csv`` (one row per cycle), and ``multicycle.png`` (or ``.pdf`` / ``.svg``).
    """
    from combusta import __version__

    figure_name = figure_file_name(MULTICYCLE_FIGURE_FILE, figure_format)
    if knock_threshold_pa is not None and knock_band_hz is None:
        raise ValueError("A knock threshold needs a knock band: give its limits or \"auto\".")
    loaded = load_case(case_path)
    if loaded.pegging is None:
        raise ValueError(f"{loaded.case.name}: the case holds one cycle; a multi-cycle analysis needs trace format "
                         "\"csv_cycles\".")
    trace, offsets, exponents = loaded.pegging.trace, loaded.pegging.offsets_pa, loaded.pegging.polytropic_exponents
    result = analyze_cycles(
        loaded.case, trace, misfire_fraction=misfire_fraction, partial_burn_fraction=partial_burn_fraction,
        combustion_window_deg=combustion_window_deg, gross_window_deg=gross_window_deg,
        revolutions_per_cycle=revolutions_per_cycle, variable_composition=variable_composition)
    imep = result.values["imep_gross"]
    defined = trace.n_cycles >= 3 and result.statistics["imep_gross"].mean > 0.0 and result.statistics["imep_gross"].std > 0.0
    convergence = cov_convergence(imep, tolerance=cov_tolerance) if defined else None
    warnings = _data_checks([loaded], set(result.values), significance_test=False) + _multicycle_checks(loaded, result)
    knock = None
    if knock_band_hz is not None:
        knock = analyze_knock(loaded.case, trace, band_hz=knock_band_hz, threshold_pa=knock_threshold_pa,
                              window_deg=combustion_window_deg)
        warnings += [f"Knock: {note}" for note in knock.notes]

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    figure_path = out / figure_name
    if figure:
        plot_cycles(trace.crank_angle_deg, trace.pressure_pa, imep, cycle_numbers=trace.cycle_numbers,
                    classification=result.classification,
                    convergence=None if convergence is None else (convergence.n_cycles.astype(float), convergence.cov, cov_tolerance),
                    theta_limits_deg=combustion_window_deg, title=loaded.case.name, save_path=figure_path)

    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = ["# Multi-cycle analysis", "", f"Generated by Combusta {__version__} on {stamp}.", ""]
    if loaded.case.is_synthetic:
        lines += ["> [!WARNING]",
                  "> This case contains **synthetic verification data**. The numbers are not engineering results.", ""]
    lines += ["## Case", "", *_provenance_table([loaded]), "",
              f"{trace.n_cycles} cycles, numbers {trace.cycle_numbers[0]} to {trace.cycle_numbers[-1]}, "
              f"{trace.crank_angle_deg.size} samples from {trace.crank_angle_deg[0]:g} to {trace.crank_angle_deg[-1]:g} "
              "deg ATDC.", ""]
    lines += ["## Data checks", "", *([f"- {w}" for w in warnings] or ["- All checks passed."]), ""]
    lines += ["## Pegging", "", f"Method: `{loaded.case.metadata['pegging']}`.", ""]
    if loaded.pegging.method == "none":
        lines += ["The recorded pressures were taken as absolute.", ""]
    else:
        lines += [f"Offsets added to the cycles: {offsets.min() * 1e-5:.4g} to {offsets.max() * 1e-5:.4g} bar, mean "
                  f"{offsets.mean() * 1e-5:.4g} bar, standard deviation {offsets.std(ddof=1) * 1e-5:.3g} bar."
                  + ("" if exponents is None else f" Estimated exponents: {exponents.min():.3f} to {exponents.max():.3f}."), ""]
    lines += ["## Statistics", "", result.to_markdown(), ""]
    lines += ["## Classification", ""]
    if result.classification is None:
        lines += ["Not classified: both thresholds, `--misfire-fraction` and `--partial-burn-fraction`, are needed.", ""]
    else:
        for name, cycle_class in (("Misfire", "misfire"), ("Partial burn", "partial_burn")):
            numbers = result.cycles_in(cycle_class)  # type: ignore[arg-type]
            lines.append(f"- {name}: " + (f"cycles {', '.join(map(str, numbers))}." if numbers else "none."))
        lines += ["", "Abnormal cycles are part of the statistics above.", ""]
    if knock is not None:
        lines += ["## Knock", "", knock.to_markdown(), ""]
    lines += ["## Convergence of the COV of gross IMEP", ""]
    if convergence is None:
        lines += ["Not evaluated: it needs at least three cycles, a positive mean IMEP, and a scatter.", ""]
    else:
        lines += [(f"The COV stays within {cov_tolerance * 100:g} % of its final value from {convergence.cycles_to_settle} "
                   "cycles on." if convergence.cycles_to_settle is not None else
                   f"The COV does not stay within {cov_tolerance * 100:g} % of its final value before the last cycle: the "
                   "record is too short.")
                  + " This compares the record with itself; it does not show that the record is long enough in absolute "
                  "terms (da Silva et al., 2019).", ""]
    settings = {"misfire_fraction": misfire_fraction, "partial_burn_fraction": partial_burn_fraction,
                "cov_tolerance": cov_tolerance, "combustion_window_deg": combustion_window_deg,
                "gross_window_deg": gross_window_deg, "revolutions_per_cycle": revolutions_per_cycle,
                "variable_composition": variable_composition}
    if knock is not None:
        settings |= {"knock_band_hz": knock_band_hz, "knock_threshold_pa": knock_threshold_pa}
    lines += ["## Analysis settings", "", *(f"- `{k}` = `{v}`" for k, v in settings.items()), ""]
    lines += ["## Analysis notes", "", *(f"- {n}" for n in result.mean_cycle.notes), ""]
    if figure:
        lines += ["## Figure", "", _figure_markdown("Cycles, gross IMEP per cycle, and convergence of its COV", figure_name), ""]
    markdown = "\n".join(lines)
    report_path, statistics_path, cycles_path = (
        out / name for name in (MULTICYCLE_REPORT_FILE, MULTICYCLE_STATISTICS_FILE, MULTICYCLE_CYCLES_FILE))
    report_path.write_text(markdown + "\n", encoding="utf-8")
    result.statistics_dataframe().to_csv(statistics_path, index=False)
    table = result.cycles_dataframe()
    table.insert(1, "pegging_offset_pa", offsets)
    if knock is not None:
        table["mapo_pa"] = knock.mapo_pa
        if knock.ringing_intensity_w_m2 is not None:
            table["ringing_intensity_w_m2"] = knock.ringing_intensity_w_m2
    table.to_csv(cycles_path, index=False)
    return MultiCycleReport(case=loaded, result=result, convergence=convergence, markdown=markdown,
                            report_path=report_path, statistics_path=statistics_path, cycles_path=cycles_path,
                            figure_path=figure_path, warnings=tuple(warnings), knock=knock)


CALIBRATION_REPORT_FILE: Final[str] = "calibration_report.md"
CALIBRATION_POINTS_FILE: Final[str] = "calibration.csv"
CALIBRATION_TABLE_FILE: Final[str] = "wall_heat_transfer.toml"


@dataclass(frozen=True, slots=True)
class CalibrationReport:
    """Result of :func:`write_calibration_report`.

    Attributes
    ----------
    cases : tuple[LoadedCase, ...]
        Loaded cases.
    calibration : WallHeatTransferCalibration
        The fit.
    markdown : str
        Report text.
    report_path, points_path : Path
        Written report and table of the points.
    table_path : Path | None
        Written ``[wall_heat_transfer]`` table; ``None`` if the factor is implausible.
    """

    cases: tuple[LoadedCase, ...]
    calibration: WallHeatTransferCalibration
    markdown: str
    report_path: Path
    points_path: Path
    table_path: Path | None


def _case_uncertainty(item: LoadedCase, common: CalibrationUncertainty) -> CalibrationUncertainty:
    """``common`` with the values that the case file states itself."""
    stated = {} if item.input_uncertainty is None else item.input_uncertainty.stated()
    return replace(common, pressure=item.measurement or common.pressure,
                   trapped_mass_relative=stated.get("trapped_mass", common.trapped_mass_relative),
                   wall_temperature_k=stated.get("wall_temperature", common.wall_temperature_k))


def write_calibration_report(
    case_paths: Sequence[str | Path],
    out_dir: str | Path,
    *,
    uncertainty: CalibrationUncertainty | None = None,
    shared_errors: Collection[str] = tuple(CALIBRATION_SOURCES),
    accept_implausible: bool = False,
    combustion_window_deg: tuple[float, float] = (-40.0, 90.0),
    gross_window_deg: tuple[float, float] = (-180.0, 180.0),
) -> CalibrationReport:
    """Calibrate the wall heat-transfer correlation of case files and write its table.

    The correlation comes from the ``[wall_heat_transfer]`` tables. ``uncertainty`` holds the
    standard uncertainties for all cases; the ``[measurement]`` table of a case, if it has
    one, replaces the pressure part, and its ``[input_uncertainty]`` table the trapped mass and
    the wall temperature as far as it states them. The factor is written to ``wall_heat_transfer.toml`` with its origin; the case files are not changed. An
    implausible factor is reported but not written unless ``accept_implausible`` is set; a
    table of an earlier run in ``out_dir`` is then removed.
    """
    loaded = tuple(load_case(p) for p in case_paths)
    common = uncertainty or CalibrationUncertainty()
    inputs = [_case_uncertainty(item, common) for item in loaded]
    result = calibrate_wall_heat_transfer(
        [item.case for item in loaded], uncertainty=inputs, shared_errors=shared_errors,
        combustion_window_deg=combustion_window_deg, gross_window_deg=gross_window_deg)
    applied = result.is_plausible or accept_implausible

    from combusta import __version__
    from combusta.synthetic import wall_heat_transfer_table

    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = ["# Calibration of the wall heat loss", "", f"Generated by Combusta {__version__} on {stamp}.", ""]
    if any(item.case.is_synthetic for item in loaded):
        lines += ["> [!WARNING]",
                  "> The cases contain **synthetic verification data**. The factor is not an engineering result.", ""]
    model = result.wall_heat_transfer(accept_implausible=True)
    u = f"{result.standard_uncertainty:.3f}" if math.isfinite(result.standard_uncertainty) else "not stated"
    lines += ["## Result", "", f"- Correlation: {model.model.capitalize()}",
              f"- Factor: {result.multiplier:.3f}", f"- Standard uncertainty from the stated inputs: {u}"]
    if math.isfinite(result.scatter):
        lines += [f"- Standard deviation of the single factors: {result.scatter:.3f}"]
    lines += [f"- Origin: {result.origin}", ""]
    if not applied:
        lines += ["**The factor is implausible and was not written as a table.**", ""]
    if result.warnings:
        lines += ["## Findings", ""] + [f"- {w}" for w in result.warnings] + [""]
    lines += ["## Cases", "", *_provenance_table(loaded), "", "## Energy balance", "", result.to_markdown(), "",
              "The factor of a point closes its own balance; the residual is what stays open with the common factor "
              "(positive: energy is missing). Its uncertainty leaves out the part of the common errors that the fit absorbs. "
              "Percentages refer to the fuel energy.", ""]
    stated = [s for s in CALIBRATION_SOURCES if any(s in p.contributions for p in result.points)]
    if stated:
        lines += ["## Uncertainty of the factors", "",
                  "| Case | " + " | ".join(CALIBRATION_SOURCES[s] for s in stated) + " |", "|" + "---|" * (len(stated) + 1)]
        for p in result.points:
            cells = [f"{p.contributions[s]:+.3f}" if s in p.contributions else "–" for s in stated]
            lines.append(f"| {p.case_name} | " + " | ".join(cells) + " |")
        shared = ", ".join(CALIBRATION_SOURCES[s] for s in stated if s in result.shared_errors) or "none"
        lines += ["", "Change of the factor per standard uncertainty of each input (linear propagation, JCGM 100:2008). "
                  f"Treated as one error common to all points: {shared}.", ""]
    lines += ["## Notes", ""] + [f"- {n}" for n in result.notes]
    lines += [f"- Combustion window {combustion_window_deg[0]:g} to {combustion_window_deg[1]:g} deg ATDC, gross window "
              f"{gross_window_deg[0]:g} to {gross_window_deg[1]:g} deg ATDC. Use the same windows with this factor.", ""]
    markdown = "\n".join(lines)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    report_path, points_path, table_path = (
        out / name for name in (CALIBRATION_REPORT_FILE, CALIBRATION_POINTS_FILE, CALIBRATION_TABLE_FILE))
    report_path.write_text(markdown + "\n", encoding="utf-8")
    result.to_dataframe().to_csv(points_path, index=False)
    if applied:
        table_path.write_text("\n".join(wall_heat_transfer_table(model)) + "\n", encoding="utf-8", newline="\n")
    else:
        table_path.unlink(missing_ok=True)
    return CalibrationReport(cases=loaded, calibration=result, markdown=markdown, report_path=report_path,
                             points_path=points_path, table_path=table_path if applied else None)


GRID_REPORT_FILE: Final[str] = "grid_report.md"
GRID_DATA_FILE: Final[str] = "grid_study.csv"
GRID_FIGURE_FILE: Final[str] = "grid_study.png"
GRID_TABLE_FILE: Final[str] = "uncertainty.toml"


@dataclass(frozen=True, slots=True)
class GridStudyReport:
    """Result of :func:`write_grid_report`.

    Attributes
    ----------
    cases : tuple[LoadedCase, ...]
        Loaded runs in the order given.
    study : GridStudy
        Convergence and uncertainty of every metric.
    markdown : str
        Report text.
    report_path, data_path : Path
        Written report and table of all values.
    table_path : Path | None
        Written ``[uncertainty]`` table; ``None`` if no metric has an uncertainty.
    figure_path : Path | None
        Written figure; ``None`` without a figure or an evaluated metric.
    warnings : tuple[str, ...]
        Data checks that failed.
    """

    cases: tuple[LoadedCase, ...]
    study: GridStudy
    markdown: str
    report_path: Path
    data_path: Path
    table_path: Path | None
    figure_path: Path | None
    warnings: tuple[str, ...]


def _grid_runs_table(study: GridStudy) -> list[str]:
    """Discretization of every run, its size relative to the finest run, and the study it belongs to."""
    lines = ["| Run | Cell size [m] | Cells | Time step [s] | Used for |", "|---|---|---|---|---|"]
    for i, (name, d) in enumerate(zip(study.case_names, study.discretizations)):
        uses = [f"{s.label} (relative size {s.size[s.indices.index(i)]:.4g})" for s in study.series if i in s.indices]
        cells = ["–" if v is None else f"{v:.6g}" for v in (d.cell_size_m, d.cell_count, d.time_step_s)]
        lines.append("| " + " | ".join([name, *cells, ", ".join(uses) or "not used"]) + " |")
    return lines


def write_grid_report(
    case_paths: Sequence[str | Path],
    out_dir: str | Path,
    *,
    formal_order: float = DEFAULT_FORMAL_ORDER,
    formal_time_order: float = DEFAULT_FORMAL_ORDER,
    figure: bool = True,
    figure_format: FigureFormat = "png",
    combustion_window_deg: tuple[float, float] = (-40.0, 90.0),
    gross_window_deg: tuple[float, float] = (-180.0, 180.0),
    revolutions_per_cycle: int = 2,
    variable_composition: bool = True,
) -> GridStudyReport:
    """Evaluate a grid or time-step study from case files and write the report.

    Every case file needs a ``[discretization]`` table. Writes ``grid_report.md``,
    ``grid_study.csv`` (one row per metric, study, and run), ``grid_study.png`` (or ``.pdf`` /
    ``.svg``), and ``uncertainty.toml``, the ``[uncertainty]`` table for the case file of the
    finest run. The case files are not changed. If no metric has an uncertainty, no table is
    written and one of an earlier run in ``out_dir`` is removed. The method and the formal
    orders are described in :func:`combusta.grid_study.grid_study`.
    """
    from combusta import __version__
    from combusta.synthetic import uncertainty_table

    figure_name = figure_file_name(GRID_FIGURE_FILE, figure_format)
    loaded = tuple(load_case(p) for p in case_paths)
    stated = [item.discretization for item in loaded if item.discretization is not None]
    if len(stated) < len(loaded):
        missing = [item.case.name for item in loaded if item.discretization is None]
        raise ValueError(f"No [discretization] table in the case file of {', '.join(missing)}; it states the cell size or "
                         "cell count, and the time step.")
    study = grid_study(
        [item.case for item in loaded], stated, formal_order=formal_order, formal_time_order=formal_time_order,
        combustion_window_deg=combustion_window_deg, gross_window_deg=gross_window_deg,
        revolutions_per_cycle=revolutions_per_cycle, variable_composition=variable_composition)
    # Uncertainties already in the case files are what this study replaces, so they are not checked.
    warnings = _data_checks([replace(item, uncertainties={}) for item in loaded], set(), significance_test=False)
    warnings += study.warnings

    axes = {s.axis for s in study.series}
    timed = study.discretizations[0].time_step_s is not None
    if axes == {"space", "time"}:
        scope = ("Two studies share the finest run. U is the sum of the uncertainties from the cell size and from the time "
                 "step, because they cannot be assumed independent (Oberkampf & Roy, 2010, Eq. 13.24).")
    elif axes == {"space_time"}:
        scope = "Cell size and time step were refined together. U covers both errors but does not separate them."
    elif axes == {"space"}:
        scope = ("U covers the error of the cell size only. " + (
            "All runs use the same time step" if timed else "The case files state no time step")
            + ", so the time-step error is not part of it.")
    else:
        scope = ("U covers the error of the time step only. " + (
            "All runs use the same grid" if study.discretizations[0].relative_cell_size is not None
            else "The case files state no cell size") + ", so the error of the cell size is not part of it.")

    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = ["# Grid and time-step study", "", f"Generated by Combusta {__version__} on {stamp}.", ""]
    if study.contains_synthetic:
        lines += ["> [!WARNING]",
                  "> The runs contain **synthetic verification data**. The numbers are not engineering results.", ""]
    lines += ["## Runs", "", *_grid_runs_table(study), "", f"Finest run: **{study.finest_case}**. {scope}", "",
              *_provenance_table(loaded), ""]
    lines += ["## Data checks", "", *([f"- {w}" for w in warnings] or ["- All checks passed."]), ""]
    lines += ["## Results", "", *(f"- {s.label[0].upper()}{s.label[1:]}: {len(s.indices)} runs, {s.method}." for s in study.series),
              "", study.to_markdown() if study.results else "No metric could be evaluated.", "",
              "U is the expanded numerical uncertainty of the finest run (95 % coverage intended).", ""]
    lines += ["## Findings", "", *([f"- {f}" for f in study.findings] or ["- None: every evaluated metric converges as expected."]), ""]
    if study.not_evaluated:
        lines += ["## Not evaluated", "", *(f"- `{k}`: {reason}." for k, reason in study.not_evaluated.items()), ""]
    values = study.uncertainties
    table = [f"# Numerical uncertainty of the run {' '.join(study.finest_case.split())}, SI units; combusta grid {__version__}, "
             f"{' and '.join(s.label for s in study.series)}", *uncertainty_table(values)]
    lines += ["## Table for the case file", ""]
    if values:
        lines += [f"For the case file of **{study.finest_case}**, replacing an existing `[uncertainty]` table. The values do not "
                  "apply to a coarser run. For another configuration they are an assumption; each configuration needs its own "
                  "study.", "", "```toml", *table, "```", ""]
    else:
        lines += ["No metric has an uncertainty, so no table was written.", ""]
    lines += ["## Limits", "", *([f"- {ADAPTIVE_MESH_NOTE}"] if axes != {"time"} else []),
              *([f"- {ADAPTIVE_TIME_STEP_NOTE}"] if axes != {"space"} else []),
              "- The iterative error is not part of U; it must be small compared with the differences between the runs.", ""]
    settings = {"formal_order": formal_order, "formal_time_order": formal_time_order,
                "combustion_window_deg": combustion_window_deg, "gross_window_deg": gross_window_deg,
                "revolutions_per_cycle": revolutions_per_cycle, "variable_composition": variable_composition}
    lines += ["## Analysis settings", "", *(f"- `{k}` = `{v}`" for k, v in settings.items()), ""]
    lines += ["## Analysis notes", "", f"**{study.finest_case}**", "",
              *(f"- {n}" for n in study.cycle_metrics[study.finest_index].notes), ""]

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    figure_path = out / figure_name if figure and study.results else None
    if figure_path is not None:
        plot_grid_study(study, save_path=figure_path)
        lines += ["## Figure", "", _figure_markdown("Metrics over the relative size, with the fitted error and U", figure_name), ""]
    markdown = "\n".join(lines)
    report_path, data_path, table_path = (out / name for name in (GRID_REPORT_FILE, GRID_DATA_FILE, GRID_TABLE_FILE))
    report_path.write_text(markdown + "\n", encoding="utf-8")
    study.to_dataframe().to_csv(data_path, index=False)
    if values:
        table_path.write_text("\n".join(table) + "\n", encoding="utf-8", newline="\n")
    else:
        table_path.unlink(missing_ok=True)
    return GridStudyReport(cases=loaded, study=study, markdown=markdown, report_path=report_path, data_path=data_path,
                           table_path=table_path if values else None, figure_path=figure_path, warnings=tuple(warnings))
