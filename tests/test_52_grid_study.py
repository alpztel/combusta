"""Grid and time-step studies of whole cases (issue #85).

Reference: manufactured runs whose metrics follow phi = phi_0 + g_x h^p + g_t dt^q exactly. The GCI
of such data is 1.25 g h^p (Celik et al., 2008), the least-squares uncertainty equals it without
scatter (Eça & Hoekstra, 2014), and the uncertainties of a grid and a time-step study add
(Oberkampf & Roy, 2010, Eq. 13.24). Convergence conditions: Stern et al. (2006), Eq. 19.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
import math
from pathlib import Path
import warnings

import pytest

from combusta import (
    HYDROGEN,
    Discretization,
    EngineCase,
    GridStudy,
    SliderCrankGeometry,
    compare_cases,
    compute_cycle_metrics,
    compute_gci,
    grid_study,
    least_squares_uncertainty,
    load_case,
    manufactured_cycle,
    refinement_series,
    uncertainty_from_gci,
    write_case_directory,
    write_grid_report,
)
from combusta.cli import main
from combusta.exceptions import CaseFileError, PhysicalBoundsError
from combusta.grid_study import ADAPTIVE_MESH_NOTE, ADAPTIVE_TIME_STEP_NOTE

GEOM = SliderCrankGeometry(bore_m=0.086, stroke_m=0.086, conrod_m=0.145, compression_ratio=12.0)
EXACT = manufactured_cycle("exact", GEOM, HYDROGEN, lambda_air=2.0, rpm=2000.0, wall_heat_loss_j=40.0).case
VALUES = compute_cycle_metrics(EXACT).values
LINEAR = ("p_max", "max_prr", "imep_gross", "imep_net", "indicated_power_gross", "eta_indicated_gross")
"""Metrics proportional to the pressure: a relative pressure error is their relative error."""
UNEQUAL = (1.0, 2.0, 2.6)  # refinement ratios 2 and 1.3


def _run(name: str, error: float = 0.0, **scalars: float) -> EngineCase:
    """The exact cycle with all pressures too high by the relative ``error``."""
    trace = replace(EXACT.trace, pressure_pa=EXACT.trace.pressure_pa * (1.0 + error))
    return replace(EXACT, name=name, trace=trace, scalars=scalars)


def _study(points: Sequence[tuple[float, float]], error: Callable[[float, float], float], **kwargs: float) -> GridStudy:
    """Study of runs at relative (cell size, time step) with a given pressure error."""
    runs = [_run(f"run {i}", error(h, t)) for i, (h, t) in enumerate(points)]
    return grid_study(runs, [Discretization(cell_size_m=1e-3 * h, time_step_s=1e-6 * t) for h, t in points], **kwargs)


def _scalar_study(values: Sequence[float], sizes: Sequence[float] = (1.0, 2.0, 4.0)) -> GridStudy:
    runs = [_run(f"run {i}", x=v) for i, v in enumerate(values)]
    return grid_study(runs, [Discretization(cell_size_m=h) for h in sizes])


@pytest.mark.strict_audit
class TestKnownPowerLaws:
    @pytest.mark.parametrize("order", [0.8, 1.0, 1.5, 2.0])
    @pytest.mark.parametrize("sizes", [UNEQUAL, (1.0, 1.4, 2.8), (1.0, 1.3, 1.9, 2.5), (1.0, 1.5, 2.0, 3.0, 4.0)], ids=str)
    def test_order_limit_and_uncertainty_of_a_grid_study(self, order: float, sizes: tuple[float, ...]) -> None:
        study = _study([(h, 1.0) for h in sizes], lambda h, _: -0.01 * h**order)
        for key in LINEAR:
            result, exact = study[key], VALUES[key]
            (estimate,) = result.estimates
            assert estimate.convergence == "monotonic"
            assert estimate.order == pytest.approx(order, abs=1e-4)
            assert estimate.extrapolated == pytest.approx(exact, rel=1e-6)
            assert result.uncertainty == pytest.approx(1.25 * 0.01 * exact, rel=1e-3)
        assert study.uncertainties["p_max"] == study["p_max"].uncertainty

    def test_cell_counts_and_order_of_the_runs(self) -> None:
        sizes = (2.6, 1.0, 2.0)
        runs = [_run(f"h{h}", 0.01 * h**2) for h in sizes]
        study = grid_study(runs, [Discretization(cell_count=2.0e6 / h**3) for h in sizes])
        assert study.finest_case == "h1.0" and study.series[0].indices == (1, 2, 0)
        assert study.series[0].size == pytest.approx([1.0, 2.0, 2.6])
        assert study["imep_gross"].uncertainty == pytest.approx(0.0125 * VALUES["imep_gross"], rel=1e-5)
        assert study["imep_gross"].value == pytest.approx(1.01 * VALUES["imep_gross"], rel=1e-9)

    def test_time_step_study(self) -> None:
        study = _study([(1.0, 1.0), (1.0, 2.0), (1.0, 4.0)], lambda _, t: 0.004 * t)
        assert [s.axis for s in study.series] == ["time"]
        assert study["p_max"].estimates[0].order == pytest.approx(1.0, abs=1e-6)
        assert study["p_max"].uncertainty == pytest.approx(1.25 * 0.004 * VALUES["p_max"], rel=1e-5)

    def test_grid_and_time_step_study_with_a_shared_run(self) -> None:
        points = [(2.0, 1.0), (1.0, 1.0), (1.0, 2.0), (3.0, 1.0), (1.0, 3.0), (1.0, 4.0), (2.0, 2.0)]
        study = _study(points, lambda h, t: 0.01 * h**2 + 0.004 * t)
        assert [s.axis for s in study.series] == ["space", "time"]
        assert [len(s.indices) for s in study.series] == [3, 4]  # GCI in space, least squares in time
        space, time = study["p_max"].estimates
        assert (space.order, time.order) == pytest.approx((2.0, 1.0), abs=1e-4)
        assert space.gci is not None and time.least_squares is not None
        assert space.extrapolated == pytest.approx(1.004 * VALUES["p_max"], rel=1e-6)  # keeps the time-step error
        assert study["p_max"].uncertainty == pytest.approx(1.25 * 0.014 * VALUES["p_max"], rel=1e-4)
        assert any("Not used" in w and "run 6" in w for w in study.warnings)

    def test_cell_size_and_time_step_refined_together(self) -> None:
        """With dt ~ h^2, p = 2, and q = 1 both terms fall as h^2, so one study covers their sum."""
        study = _study([(1.0, 1.0), (1.5, 2.25), (2.0, 4.0)], lambda h, t: 0.01 * h**2 + 0.004 * t, formal_time_order=1.0)
        (series,) = study.series
        assert series.axis == "space_time" and series.formal_order == pytest.approx(2.0)
        assert study["p_max"].estimates[0].order == pytest.approx(2.0, abs=1e-5)
        assert study["p_max"].uncertainty == pytest.approx(1.25 * 0.014 * VALUES["p_max"], rel=1e-5)

    def test_formal_order_limits_the_gci(self) -> None:
        def error(h: float, _: float) -> float:
            return 0.001 * h**3

        points = [(1.0, 1.0), (2.0, 1.0), (4.0, 1.0)]
        limited, free = _study(points, error)["p_max"], _study(points, error, formal_order=4.0)["p_max"]
        assert limited.estimates[0].order == pytest.approx(3.0, abs=1e-6)
        assert limited.uncertainty == pytest.approx(1.25 * 0.007 / 3.0 * VALUES["p_max"], rel=1e-6)
        assert free.uncertainty == pytest.approx(1.25 * 0.001 * VALUES["p_max"], rel=1e-6)
        assert "exceeds the formal order" in limited.estimates[0].remarks[0] and free.estimates[0].remarks == ()

    def test_fitted_curve_passes_through_the_runs(self) -> None:
        for sizes in (UNEQUAL, (1.0, 1.5, 2.0, 3.0)):
            estimate = _study([(h, 1.0) for h in sizes], lambda h, _: 0.01 * h**1.5)["p_max"].estimates[0]
            curve = estimate.fitted([0.0, *sizes])
            assert curve is not None
            assert curve == pytest.approx([estimate.extrapolated, *estimate.values], rel=1e-6)


@pytest.mark.strict_audit
class TestUnequalRefinementRatios:
    """The sign of the order decides on divergence; |R| < 1 does so for equal ratios only."""

    @pytest.mark.parametrize("h", [UNEQUAL, (1.0, 1.3, 2.6), (1.0, 2.0, 4.0)], ids=str)
    @pytest.mark.parametrize("order", [-2.0, -1.0, -0.3, 0.2, 1.0, 2.0])
    def test_regime_of_exact_power_laws(self, h: tuple[float, float, float], order: float) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            gci = compute_gci(*(10.0 + x**order for x in h), h1=h[0], h2=h[1], h3=h[2])
        if order < 0.0:
            assert gci.convergence_regime == "DIVERGENT"
            with pytest.raises(PhysicalBoundsError, match="Divergent"):
                uncertainty_from_gci(gci)
        else:
            assert gci.convergence_regime == "MONOTONIC"
            assert gci.apparent_order_p == pytest.approx(order, abs=1e-9)
            assert uncertainty_from_gci(gci) == pytest.approx(1.25, rel=1e-9)


@pytest.mark.strict_audit
class TestNoUncertainty:
    @pytest.mark.parametrize(("values", "convergence", "remark"), [
        ((10.0, 11.0, 11.5), "divergent", "moves away from a limit"),
        ((10.0, 14.0, 13.0), "divergent", "amplitude does not decrease"),
        ((10.0, 10.0, 11.0), "undefined", "no order exists"),
        ((10.0, 11.0, 11.0), "undefined", "no order exists"),
        ((10.0, 11.0, 12.0), "undefined", "no order exists"),
    ])
    def test_triplets_without_an_estimate(self, values: tuple[float, ...], convergence: str, remark: str) -> None:
        study = _scalar_study(values)
        assert study["x"].estimates[0].convergence == convergence
        assert study["x"].uncertainty is None and "x" not in study.uncertainties
        (finding,) = [f for f in study.findings if f.startswith("x")]
        assert remark in finding and f"runs from {min(values):g} to {max(values):g}" in finding

    @pytest.mark.parametrize("sizes", [UNEQUAL, (1.0, 1.3, 2.6), (1.0, 2.0, 4.0)], ids=str)
    @pytest.mark.parametrize("order", [-2.0, -1.0, -0.3, 0.3, 1.0, 2.0])
    def test_exact_oscillating_power_laws(self, sizes: tuple[float, ...], order: float) -> None:
        estimate = _scalar_study([10.0 + (-1) ** i * h**order for i, h in enumerate(sizes)], sizes)["x"].estimates[0]
        assert estimate.convergence == ("oscillatory" if order > 0.0 else "divergent")
        if order > 0.0:
            assert estimate.order == pytest.approx(order, abs=1e-9)
            ratio = sizes[1] ** order  # the difference of two runs is 1 + ratio, the error of the finest run is 1
            assert estimate.uncertainty == pytest.approx(1.25 * (ratio + 1.0) / (ratio - 1.0), rel=1e-9)
            assert math.isnan(estimate.extrapolated) and estimate.fitted(sizes) is None

    def test_damped_oscillation_is_reported_with_its_gci(self) -> None:
        study = _scalar_study((10.0, 11.0, 7.0))
        assert study["x"].estimates[0].convergence == "oscillatory"
        assert study["x"].uncertainty == pytest.approx(1.25 * 1.0 / 3.0)  # r = 2, |eps32/eps21| = 4, p = 2
        assert any(f.startswith("x") and "oscillates" in f for f in study.findings)

    def test_four_runs_without_a_trend(self) -> None:
        values, sizes = (10.0, 11.0, 9.5, 10.6), (1.0, 1.5, 2.0, 3.0)
        study = _scalar_study(values, sizes)
        assert study["x"].uncertainty == pytest.approx(least_squares_uncertainty(values, sizes).uncertainty_fine)
        (finding,) = [f for f in study.findings if f.startswith("x")]
        assert "does not change in one direction" in finding and "safety factor 3" in finding

    def test_identical_metrics_get_no_uncertainty_of_zero(self) -> None:
        study = _scalar_study((10.0, 10.0, 10.0))
        assert study.results == () and study.uncertainties == {}
        assert "identical in all runs" in study.not_evaluated["x"]
        with pytest.raises(KeyError, match="identical in all runs"):
            study["x"]

    def test_metric_independent_of_the_time_step(self) -> None:
        study = _study([(1.0, 1.0), (2.0, 1.0), (4.0, 1.0), (1.0, 2.0), (1.0, 4.0)], lambda h, _: 0.01 * h)
        assert [e.convergence for e in study["p_max"].estimates] == ["monotonic", "identical"]
        assert study["p_max"].uncertainty == pytest.approx(0.0125 * VALUES["p_max"], rel=1e-6)

    def test_one_study_without_an_estimate_leaves_no_partial_uncertainty(self) -> None:
        points = [(1.0, 1.0), (2.0, 1.0), (4.0, 1.0), (1.0, 2.0), (1.0, 4.0)]
        study = _study(points, lambda h, t: 0.01 * h - 0.01 / t)  # the time-step error grows under refinement
        assert [e.uncertainty is None for e in study["p_max"].estimates] == [False, True]
        assert study["p_max"].uncertainty is None

    def test_metric_missing_in_one_run(self) -> None:
        runs = [_run("a", 0.01, x=1.0), _run("b", 0.02, x=2.0), _run("c", 0.04)]
        study = grid_study(runs, [Discretization(cell_size_m=h) for h in (1.0, 2.0, 4.0)])
        assert study.not_evaluated["x"] == "not available for c"


class TestRejectedRuns:
    @pytest.mark.parametrize(("points", "message"), [
        ([(1, 1), (2, 1)], "at least 3 runs"),
        ([(1, 1), (2, 1), (2, 1)], "same cell size and time step"),
        ([(1, 1), (2, 1), (4, 1), (1, 2)], "time step has 2 levels"),
        ([(1, 1), (2, 1), (4, 1), (2, 2)], "form no study"),
        ([(1, 4), (2, 2), (4, 1)], "form no study"),
        ([(1, 1), (2, 1.2), (3, 6)], "form no study"),
        ([(1, 1), (1.0005, 2), (1.001, 4)], "cell sizes of the runs differ by less than 5 %"),
        ([(1, 1), (2, 1.001), (4, 1.002)], "time steps of the runs differ by less than 5 %"),
    ])
    def test_combinations_that_form_no_study(self, points: list[tuple[float, float]], message: str) -> None:
        with pytest.raises(ValueError, match=message):
            refinement_series([Discretization(cell_size_m=h, time_step_s=t) for h, t in points])

    def test_mixed_descriptions(self) -> None:
        with pytest.raises(ValueError, match="cell_size_m is given for 2 of 3 runs"):
            refinement_series([Discretization(cell_size_m=1.0), Discretization(cell_size_m=2.0), Discretization(cell_count=9.0)])

    @pytest.mark.parametrize("values", [{}, {"cell_size_m": 1.0, "cell_count": 1.0}, {"cell_size_m": 0.0},
                                        {"time_step_s": math.nan}])
    def test_discretization_bounds(self, values: dict[str, float]) -> None:
        with pytest.raises(PhysicalBoundsError):
            Discretization(**values)

    def test_different_problems(self) -> None:
        d = [Discretization(cell_size_m=h) for h in (1.0, 2.0, 4.0)]
        a, b, c = (_run(n, e) for n, e in (("a", 0.01), ("b", 0.02), ("c", 0.04)))
        with pytest.raises(ValueError, match="differ in rpm"):
            grid_study([a, b, replace(c, operating_point=replace(c.operating_point, rpm=1500.0))], d)
        with pytest.raises(ValueError, match="differ in trace wall_heat_loss"):
            grid_study([a, b, replace(c, trace=replace(c.trace, wall_heat_loss_j_per_deg=None))], d)
        with pytest.raises(ValueError, match="no discretization error"):
            grid_study([a, b, replace(c, source="test_bench")], d)
        with pytest.raises(ValueError, match="unique"):
            grid_study([a, b, replace(c, name="a")], d)
        with pytest.raises(PhysicalBoundsError, match="formal_order"):
            grid_study([a, b, c], d, formal_order=0.0)

    def test_quantities_that_may_differ_are_reported(self) -> None:
        a, b, c = (_run(n, e) for n, e in (("a", 0.01), ("b", 0.02), ("c", 0.04)))
        mass = c.operating_point.fuel_mass_per_cycle_kg
        assert mass is not None
        t = c.trace
        coarse = replace(t, **{k: getattr(t, k)[::2] for k in ("crank_angle_deg", "pressure_pa", "volume_m3", "temperature_k",
                                                               "wall_heat_loss_j_per_deg")})
        c = replace(c, trace=coarse, operating_point=replace(c.operating_point, fuel_mass_per_cycle_kg=1.01 * mass))
        found = " ".join(grid_study([a, b, c], [Discretization(cell_size_m=h) for h in (1.0, 1.2, 2.0)]).warnings)
        assert "fuel_mass_per_cycle_kg" in found and "crank-angle steps (0.5 to 1 deg)" in found
        assert "Refinement ratio of the cell size 1.2" in found


def _write_runs(root: Path, sizes: Sequence[float] = UNEQUAL, time_step: float | None = 1e-6, **scalars: float) -> list[Path]:
    paths = []
    for i, h in enumerate(sizes):
        case = _run(f"run {i}", 0.01 * h**2, **{k: v + 0.1 * h for k, v in scalars.items()})
        write_case_directory(case, root / f"run{i}", discretization=Discretization(cell_count=2.0e6 / h**3, time_step_s=time_step))
        paths.append(root / f"run{i}")
    return paths


class TestCommandLine:
    @pytest.mark.parametrize("sizes", [UNEQUAL, (1.0, 1.5, 2.0, 3.0)], ids=str)
    def test_written_table_gives_the_comparison_of_the_python_functions(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str], sizes: tuple[float, ...]
    ) -> None:
        paths = _write_runs(tmp_path, sizes)
        assert main(["grid", *map(str, paths), "--out", str(tmp_path / "out")]) == 0
        assert "Peak cylinder pressure" in capsys.readouterr().out
        case_file = paths[0] / "case.toml"
        table = (tmp_path / "out" / "uncertainty.toml").read_text(encoding="utf-8")
        case_file.write_text(case_file.read_text(encoding="utf-8") + "\n" + table, encoding="utf-8")
        loaded = load_case(case_file)

        metrics = [compute_cycle_metrics(load_case(p).case) for p in paths]
        expected = {}
        for key in LINEAR:
            phi = [m[key] for m in metrics]
            expected[key] = (uncertainty_from_gci(compute_gci(*phi, h1=1.0, h2=2.0, h3=2.6, formal_order=2.0))
                             if len(sizes) == 3 else least_squares_uncertainty(phi, sizes).uncertainty_fine)
        for key, u in expected.items():
            assert loaded.uncertainties[key] == pytest.approx(u, rel=1e-9)

        other = _run("other", 0.03)
        by_table = compare_cases([loaded.case, other], uncertainties={n: loaded.uncertainties for n in ("run 0", "other")})
        by_functions = compare_cases([loaded.case, other], uncertainties={n: expected for n in ("run 0", "other")})
        for key in LINEAR:
            a, b = by_table.row(key), by_functions.row(key)
            assert a.significant == b.significant and a.significant[1] is not None
            assert a.delta_uncertainties[1] == pytest.approx(b.delta_uncertainties[1], rel=1e-9)

    def test_report(self, tmp_path: Path) -> None:
        _write_runs(tmp_path)
        report = write_grid_report(sorted(tmp_path.glob("run*")), tmp_path / "out", figure_format="svg")
        text = report.markdown
        assert ADAPTIVE_MESH_NOTE in text and ADAPTIVE_TIME_STEP_NOTE not in text
        assert "synthetic verification data" in text and "so the time-step error is not part of it" in text
        assert "GCI (Celik et al., 2008)" in text and "| Peak cylinder pressure | MPa |" in text
        assert report.figure_path is not None and report.figure_path.stat().st_size > 10_000
        assert "error model, cell size" in report.figure_path.read_text(encoding="utf-8")
        data = report.data_path.read_text(encoding="utf-8").splitlines()
        assert len(data) == 1 + 3 * len(report.study.results)

    def test_report_of_a_combined_study(self, tmp_path: Path) -> None:
        for i, (h, t) in enumerate([(1, 1), (2, 1), (4, 1), (1, 2), (1, 4)]):
            write_case_directory(_run(f"r{i}", 0.01 * h**2 + 0.004 * t), tmp_path / f"r{i}",
                                 discretization=Discretization(cell_size_m=1e-3 * h, time_step_s=1e-6 * t))
        report = write_grid_report([tmp_path / f"r{i}" for i in range(5)], tmp_path / "out")
        assert ADAPTIVE_MESH_NOTE in report.markdown and ADAPTIVE_TIME_STEP_NOTE in report.markdown
        assert "U (cell size)" in report.markdown and "U (time step)" in report.markdown
        assert "cell size (relative size 1), time step (relative size 1)" in report.markdown

    def test_no_table_without_an_uncertainty(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        for i, h in enumerate((1.0, 2.0, 4.0)):
            write_case_directory(_run(f"r{i}"), tmp_path / f"r{i}", discretization=Discretization(cell_size_m=h))
        out = tmp_path / "out"
        out.mkdir()
        (out / "uncertainty.toml").write_text("[uncertainty]\np_max = 1.0\n", encoding="utf-8")
        assert main(["grid", str(tmp_path / "r*"), "--out", str(out)]) == 0
        assert not (out / "uncertainty.toml").exists() and not (out / "grid_study.png").exists()
        assert "no [uncertainty] table was written" in capsys.readouterr().out

    def test_rejected_input(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        paths = _write_runs(tmp_path)
        with pytest.raises(SystemExit):
            main(["grid", *map(str, paths[:2])])
        write_case_directory(_run("bare"), tmp_path / "bare")
        assert main(["grid", *map(str, paths), str(tmp_path / "bare"), "--out", str(tmp_path / "out")]) == 1
        assert "No [discretization] table in the case file of bare" in capsys.readouterr().err

    def test_case_file_table(self, tmp_path: Path) -> None:
        d = Discretization(cell_size_m=7.5e-4, time_step_s=2.5e-6)
        path = write_case_directory(_run("a"), tmp_path / "a", discretization=d)
        assert load_case(path).discretization == d
        text = path.read_text(encoding="utf-8")
        for wrong in ("cell_count = 5.0", "cells = 5.0"):
            path.write_text(text.replace("[discretization]", f"[discretization]\n{wrong}"), encoding="utf-8")
            with pytest.raises(CaseFileError, match="discretization"):
                load_case(path)

    def test_table_with_a_key_that_needs_quotes(self, tmp_path: Path) -> None:
        paths = _write_runs(tmp_path, **{"T max [K]": 2000.0})
        report = write_grid_report(paths, tmp_path / "out", figure=False)
        assert report.table_path is not None and report.figure_path is None
        case_file = paths[0] / "case.toml"
        case_file.write_text(case_file.read_text(encoding="utf-8") + "\n" + report.table_path.read_text(encoding="utf-8"),
                             encoding="utf-8")
        assert load_case(case_file).uncertainties == pytest.approx(report.study.uncertainties, rel=1e-15)
        assert load_case(case_file).uncertainties["T max [K]"] == pytest.approx(0.125, rel=1e-3)
