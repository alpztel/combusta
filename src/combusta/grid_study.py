"""Grid and time-step studies of whole engine cases, metric by metric.

:func:`grid_study` takes runs of one operating point that differ in cell size, time step, or
both, evaluates the cycle metrics of every run with
:func:`combusta.compare.compute_cycle_metrics`, and estimates the numerical uncertainty $U$ of
every metric of the finest run. Three runs are evaluated with the Grid Convergence Index
(:func:`combusta.vv.gci.compute_gci`; Celik et al., 2008), four or more with the least-squares
procedure (:func:`combusta.vv.least_squares.least_squares_uncertainty`; Eça & Hoekstra, 2014).

**Which runs belong together** follows from the discretizations:

- *Only the cell size varies* (a grid study) or *only the time step varies* (a time-step study,
  the same analysis with $\\Delta t$ in place of $h$; Celik et al., 2006).
- *Two studies that share the finest run*: the runs with the smallest time step form the grid
  study, the runs on the finest grid the time-step study. Their errors for the shared run add
  (Eça et al., 2019, Eq. 10), and so do the uncertainties,
  $U = |U_S| + |U_T|$ (Oberkampf & Roy, 2010, Eq. 13.24;
  :func:`combusta.vv.space_time.combine_numerical_uncertainties`).
- *Cell size and time step refined together*, $\\Delta t \\propto h^k$, for example at a constant
  Courant number: with $f = \\tilde f + g_x h^p + g_t \\Delta t^q$ the error is a power series of
  $h$ alone, so one study in $h$ covers both terms but cannot separate them.

Other combinations are rejected. :func:`combusta.vv.space_time.space_time_least_squares` fits
them, but Eça et al. (2019) give no uncertainty for that fit.

**When no uncertainty is given.** A triplet that moves away from a limit under refinement,
monotonically or with a growing oscillation, allows no estimate (Stern et al., 2006, Eq. 19). A
metric that is identical in all runs shows no error either; it may be an input, or be rounded.

The GCI and the least-squares procedure assume geometrically similar grids characterized by one
cell size. Adaptive mesh refinement does not provide that by itself.

References
----------
- Celik, I. B., Ghia, U., Roache, P. J., Freitas, C. J., Coleman, H., & Raad, P. E. (2008).
  *Journal of Fluids Engineering*, 130(7), 078001.
- Eça, L., & Hoekstra, M. (2014). *Journal of Computational Physics*, 262, 104-130.
- Eça, L., Vaz, G., Toxopeus, S. L., & Hoekstra, M. (2019). *Journal of Verification, Validation
  and Uncertainty Quantification*, 4(2), 021001.
- Oberkampf, W. L., & Roy, C. J. (2010). *Verification and Validation in Scientific Computing*.
- Stern, F., Wilson, R., & Shao, J. (2006). *International Journal for Numerical Methods in
  Fluids*, 50(11), 1335-1355.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
import math
from typing import Final, Literal, TypeAlias
import warnings

import numpy as np
from numpy.typing import ArrayLike, NDArray

from combusta.case import EngineCase
from combusta.compare import METRIC_SPECS, CycleMetrics, compute_cycle_metrics, metric_spec, uncertainty_from_gci
from combusta.exceptions import PhysicalBoundsError
from combusta.vv.gci import ASME_MIN_REFINEMENT_RATIO, GCIResult, compute_gci
from combusta.vv.least_squares import (
    MIN_GRIDS,
    ORDER_RANGE,
    LeastSquaresUncertaintyResult,
    least_squares_uncertainty,
)
from combusta.vv.space_time import combine_numerical_uncertainties

FloatArray: TypeAlias = NDArray[np.float64]
RefinementAxis: TypeAlias = Literal["space", "time", "space_time"]
Convergence: TypeAlias = Literal["monotonic", "oscillatory", "divergent", "anomalous", "identical", "undefined"]

MIN_RUNS: Final[int] = 3
"""Smallest number of runs of a study."""

DEFAULT_FORMAL_ORDER: Final[float] = 2.0
"""Highest order used by the three-run GCI: most engine codes are of second order at most."""

SAME_LEVEL_TOLERANCE: Final[float] = 1.0e-6
"""Relative difference up to which two cell sizes or time steps are the same level."""

JOINT_REFINEMENT_TOLERANCE: Final[float] = 0.05
"""Largest relative deviation of the time steps from a power law of the cell size for runs that
count as refined together (heuristic; cell counts hit a refinement ratio only approximately)."""

ORDER_EXCESS: Final[float] = 1.05
"""Ratio of observed to formal order above which the reader is told; 2.1 for a formal order of 2, as in
footnote 4 of Eça & Hoekstra (2014). The limit itself applies to every higher order."""

IDENTICAL_TOLERANCE: Final[float] = 1.0e-6
"""Relative spread below which a metric counts as identical in all runs (heuristic). The heat release
of manufactured cycles with the same fuel energy differs by up to 6e-7 through the analysis itself."""

AXIS_LABELS: Final[Mapping[RefinementAxis, str]] = {
    "space": "cell size", "time": "time step", "space_time": "cell size and time step together",
}

ADAPTIVE_MESH_NOTE: Final[str] = (
    "Adaptive mesh refinement is not a systematic refinement. Both procedures assume geometrically similar grids "
    "characterized by one cell size. If the runs used adaptive refinement, keep its criteria and all embeddings "
    "proportional to the base cell size, and interpret these uncertainties with care."
)
ADAPTIVE_TIME_STEP_NOTE: Final[str] = (
    "A time-step study needs an explicitly controlled time step. Scaling the limits of an adaptive, CFL-limited time "
    "step is not by itself a systematic refinement (Oberkampf & Roy, 2010, Sec. 5.5.3; Roache, 2009, Sec. 8.11)."
)

_INPUT_METRICS: Final[frozenset[str]] = frozenset({"ignition_timing"})
_MASS_FIELDS: Final[tuple[str, ...]] = ("fuel_mass_per_cycle_kg", "trapped_mass_kg")


@dataclass(frozen=True, slots=True)
class Discretization:
    """Cell size and time step of one run.

    Parameters
    ----------
    cell_size_m : float | None
        Representative cell size $h$ [m], for example the base cell size of the mesh.
    cell_count : float | None
        Number of cells $N$ instead of the cell size; $h \\propto N^{-1/3}$, so the mesh must
        be three-dimensional.
    time_step_s : float | None
        Time step $\\Delta t$ [s].
    """

    cell_size_m: float | None = None
    cell_count: float | None = None
    time_step_s: float | None = None

    def __post_init__(self) -> None:
        given = {f.name: getattr(self, f.name) for f in fields(self) if getattr(self, f.name) is not None}
        if not given:
            raise PhysicalBoundsError("A discretization needs cell_size_m, cell_count, or time_step_s.")
        if self.cell_size_m is not None and self.cell_count is not None:
            raise PhysicalBoundsError("Give cell_size_m or cell_count, not both.")
        for name, value in given.items():
            if not (math.isfinite(value) and value > 0.0):
                raise PhysicalBoundsError(f"{name} must be finite and > 0, got {value}.")

    @property
    def relative_cell_size(self) -> float | None:
        """$h$ [m], or $N^{-1/3}$ if the cell count is given; only ratios have a meaning."""
        if self.cell_count is not None:
            return float(self.cell_count ** (-1.0 / 3.0))
        return self.cell_size_m


@dataclass(frozen=True, slots=True)
class RefinementSeries:
    """Runs that belong to one study, from the finest to the coarsest.

    Attributes
    ----------
    axis : {"space", "time", "space_time"}
        What is refined.
    indices : tuple[int, ...]
        Positions of the runs in the list of cases.
    size : NDArray[np.float64]
        Cell size (time step for ``"time"``) relative to the finest run.
    formal_order : float
        Upper limit of the order in a three-run GCI, with respect to ``size``.
    """

    axis: RefinementAxis
    indices: tuple[int, ...]
    size: FloatArray
    formal_order: float

    @property
    def label(self) -> str:
        """What is refined, in words."""
        return AXIS_LABELS[self.axis]

    @property
    def method(self) -> str:
        """Procedure for this number of runs."""
        return "GCI (Celik et al., 2008)" if len(self.indices) < MIN_GRIDS else "least squares (Eça & Hoekstra, 2014)"


@dataclass(frozen=True, slots=True)
class RefinementEstimate:
    """Convergence of one metric in one series.

    Attributes
    ----------
    axis : {"space", "time", "space_time"}
        What is refined.
    size, values : NDArray[np.float64]
        Relative sizes and metric values [SI] from the finest to the coarsest run.
    convergence : {"monotonic", "oscillatory", "divergent", "anomalous", "identical", "undefined"}
        ``"anomalous"`` is the term of Eça & Hoekstra (2014) for data without a fit of positive
        order. A triplet with a growing oscillation is ``"divergent"``; ``"undefined"`` is a
        triplet for which no order exists, for example because two runs agree exactly.
    order : float
        Observed order; ``nan`` if there is none.
    extrapolated : float
        Estimate for a vanishing size [SI]; ``nan`` for triplets that diverge or oscillate. For the
        latter the Richardson formula moves away from the limit instead of towards it.
    uncertainty : float | None
        Expanded uncertainty $U$ of the finest run [SI]; ``None`` if none can be given.
    remarks : tuple[str, ...]
        What a reader should know about this estimate.
    gci, least_squares
        Result of the underlying procedure.
    """

    axis: RefinementAxis
    size: FloatArray
    values: FloatArray
    convergence: Convergence
    order: float
    extrapolated: float
    uncertainty: float | None
    remarks: tuple[str, ...] = ()
    gci: GCIResult | None = None
    least_squares: LeastSquaresUncertaintyResult | None = None

    def fitted(self, size: ArrayLike) -> FloatArray | None:
        """Error model of the estimate at ``size``; ``None`` for triplets without monotonic convergence."""
        x = np.asarray(size, dtype=np.float64)
        if self.least_squares is not None:
            return self.least_squares.selected.value(x)
        if self.gci is None or self.convergence != "monotonic":
            return None
        fine = self.gci.phi1
        return np.asarray(self.extrapolated + (fine - self.extrapolated) * x**self.gci.order_used_p, dtype=np.float64)


@dataclass(frozen=True, slots=True)
class MetricGridResult:
    """Numerical uncertainty of one metric of the finest run.

    Attributes
    ----------
    key, label, display_unit, si_to_display
        Metric and its display unit.
    value : float
        Value of the finest run [SI].
    estimates : tuple[RefinementEstimate, ...]
        One estimate per series.
    uncertainty : float | None
        $U$, the sum over the series [SI]; ``None`` if one of them gives no estimate.
    """

    key: str
    label: str
    display_unit: str
    si_to_display: float
    value: float
    estimates: tuple[RefinementEstimate, ...]
    uncertainty: float | None


@dataclass(frozen=True, slots=True)
class GridStudy:
    """Result of :func:`grid_study`.

    Attributes
    ----------
    case_names : tuple[str, ...]
        Runs in the order given.
    discretizations : tuple[Discretization, ...]
        Their cell sizes and time steps.
    finest_index : int
        Run to which the uncertainties belong.
    series : tuple[RefinementSeries, ...]
        One study, or a grid and a time-step study that share the finest run.
    cycle_metrics : tuple[CycleMetrics, ...]
        Metrics of every run.
    results : tuple[MetricGridResult, ...]
        One entry per evaluated metric.
    not_evaluated : Mapping[str, str]
        Metric key and the reason why it has no entry in ``results``.
    warnings : tuple[str, ...]
        Findings about the runs.
    contains_synthetic : bool
        A run is a synthetic verification case.
    """

    case_names: tuple[str, ...]
    discretizations: tuple[Discretization, ...]
    finest_index: int
    series: tuple[RefinementSeries, ...]
    cycle_metrics: tuple[CycleMetrics, ...]
    results: tuple[MetricGridResult, ...]
    not_evaluated: Mapping[str, str]
    warnings: tuple[str, ...]
    contains_synthetic: bool

    @property
    def finest_case(self) -> str:
        """Name of the finest run."""
        return self.case_names[self.finest_index]

    @property
    def uncertainties(self) -> dict[str, float]:
        """$U$ [SI] per metric key: the ``[uncertainty]`` table of the finest run."""
        return {r.key: r.uncertainty for r in self.results if r.uncertainty is not None}

    @property
    def findings(self) -> tuple[str, ...]:
        """Remarks on the convergence of the single metrics."""
        out = []
        for r in self.results:
            for s, e in zip(self.series, r.estimates):
                if not e.remarks:
                    continue
                spread = "" if e.uncertainty is not None else (
                    f" (runs from {e.values.min() * r.si_to_display:.6g} to {e.values.max() * r.si_to_display:.6g} "
                    f"{r.display_unit}".rstrip() + ")")
                out.append(f"{r.label}{f' ({s.label})' if len(self.series) > 1 else ''}: {'; '.join(e.remarks)}{spread}.")
        return tuple(out)

    def __getitem__(self, key: str) -> MetricGridResult:
        for r in self.results:
            if r.key == key:
                return r
        raise KeyError(f"Metric '{key}' was not evaluated: {self.not_evaluated.get(key, 'unknown metric')}.")

    def to_markdown(self, *, digits: int = 5) -> str:
        """Table of value, order, convergence, and uncertainty in display units."""
        several = len(self.series) > 1
        header = ["Metric", "Unit", self.finest_case]
        for s in self.series:
            tag = f" ({s.label})" if several else ""
            header += [f"Order{tag}", f"Convergence{tag}", f"Extrapolated{tag}"] + ([f"U{tag}"] if several else [])
        lines = ["| " + " | ".join([*header, "U", "U [%]"]) + " |", "|" + "---|" * (len(header) + 2)]
        for r in self.results:
            k = r.si_to_display
            cells = [r.label, r.display_unit or "–", f"{r.value * k:.{digits}g}"]
            for e in r.estimates:
                cells += [_number(e.order, 3), e.convergence, _number(e.extrapolated * k, digits)]
                if several:
                    cells.append(_number(e.uncertainty, 3, k))
            relative = None if r.uncertainty is None or r.value == 0.0 or r.display_unit.startswith("deg") else (
                r.uncertainty / abs(r.value))
            cells += [_number(r.uncertainty, 3, k), _number(relative, 3, 100.0)]
            lines.append("| " + " | ".join(cells) + " |")
        return "\n".join(lines)

    def to_dataframe(self):  # noqa: ANN201 - pandas imported at call time
        """Tidy ``pandas.DataFrame``: one row per metric, series, and run."""
        import pandas as pd

        records = []
        for r in self.results:
            for s, e in zip(self.series, r.estimates):
                for i, size, value in zip(s.indices, e.size, e.values):
                    records.append({
                        "metric": r.key, "label": r.label, "refinement": s.axis, "case": self.case_names[i],
                        "relative_size": size, "value_si": value, "observed_order": e.order,
                        "convergence": e.convergence, "extrapolated_si": e.extrapolated,
                        "series_uncertainty_si": e.uncertainty, "uncertainty_si": r.uncertainty,
                        "value_display": value * r.si_to_display, "display_unit": r.display_unit,
                    })
        return pd.DataFrame.from_records(records)


def _number(value: float | None, digits: int, factor: float = 1.0) -> str:
    return "–" if value is None or not math.isfinite(value) else f"{value * factor:.{digits}g}"


def _same(a: FloatArray, b: float) -> NDArray[np.bool_]:
    return np.abs(a - b) <= SAME_LEVEL_TOLERANCE * b


def _levels(discretizations: Sequence[Discretization]) -> tuple[FloatArray | None, FloatArray | None]:
    """Cell sizes and time steps of all runs; ``None`` for a quantity that no run states."""
    n = len(discretizations)
    for names, what in ((("cell_size_m",), "cell_size_m"), (("cell_count",), "cell_count"), (("time_step_s",), "time_step_s")):
        stated = sum(getattr(d, names[0]) is not None for d in discretizations)
        if 0 < stated < n:
            raise ValueError(f"{what} is given for {stated} of {n} runs; state the same quantities for every run.")
    h = [d.relative_cell_size for d in discretizations]
    t = [d.time_step_s for d in discretizations]
    return (None if h[0] is None else np.array(h, dtype=np.float64),
            None if t[0] is None else np.array(t, dtype=np.float64))


def _series(axis: RefinementAxis, indices: NDArray[np.intp], size: FloatArray, formal_order: float) -> RefinementSeries:
    order = indices[np.argsort(size[indices], kind="stable")]
    sizes = size[order] / size[order[0]]
    if order.size < MIN_RUNS:
        raise ValueError(f"The {AXIS_LABELS[axis]} has {order.size} levels; a study needs at least {MIN_RUNS}.")
    return RefinementSeries(axis=axis, indices=tuple(int(i) for i in order), size=sizes, formal_order=formal_order)


def refinement_series(
    discretizations: Sequence[Discretization],
    *,
    formal_order: float = DEFAULT_FORMAL_ORDER,
    formal_time_order: float = DEFAULT_FORMAL_ORDER,
) -> tuple[RefinementSeries, ...]:
    """Find the studies that the runs form (see the module description).

    Raises
    ------
    ValueError
        Fewer than three runs or levels, repeated runs, runs that state different quantities,
        or a combination of cell sizes and time steps that forms no study.
    """
    if len(discretizations) < MIN_RUNS:
        raise ValueError(f"A grid or time-step study needs at least {MIN_RUNS} runs, got {len(discretizations)}.")
    for name, value in (("formal_order", formal_order), ("formal_time_order", formal_time_order)):
        if not (math.isfinite(value) and value > 0.0):
            raise PhysicalBoundsError(f"{name} must be finite and > 0, got {value}.")
    h, t = _levels(discretizations)
    n = len(discretizations)
    for i in range(n):
        twins = np.ones(n, dtype=bool)
        for level in (h, t):
            if level is not None:
                twins &= _same(level, float(level[i]))
        if np.count_nonzero(twins) > 1:
            raise ValueError("Two runs have the same cell size and time step.")
    everything = np.arange(n)
    h_varies = h is not None and not bool(np.all(_same(h, float(h.min()))))
    t_varies = t is not None and not bool(np.all(_same(t, float(t.min()))))
    if h is not None and not t_varies:
        return (_series("space", everything, h, formal_order),)
    if t is not None and not h_varies:
        return (_series("time", everything, t, formal_time_order),)
    assert h is not None and t is not None  # both vary

    on_fine_grid = np.flatnonzero(_same(h, float(h.min())))
    at_small_step = np.flatnonzero(_same(t, float(t.min())))
    if on_fine_grid.size > 1 and at_small_step.size > 1 and np.intersect1d(on_fine_grid, at_small_step).size == 1:
        return (_series("space", at_small_step, h, formal_order), _series("time", on_fine_grid, t, formal_time_order))
    for level, what in ((h, "cell sizes"), (t, "time steps")):
        if float(level.max() / level.min()) < 1.0 + JOINT_REFINEMENT_TOLERANCE:
            raise ValueError(f"The {what} of the runs differ by less than {100 * JOINT_REFINEMENT_TOLERANCE:g} %, which is no "
                             "refinement. Give runs on the same level the same value, also if adaptive refinement changed "
                             "their cell counts slightly.")
    slope, offset = np.polyfit(np.log(h), np.log(t), 1)
    deviation = float(np.max(np.abs(np.expm1(np.log(t) - slope * np.log(h) - offset))))
    if slope > 0.0 and deviation <= JOINT_REFINEMENT_TOLERANCE:
        # The temporal term is of order q * slope in the cell size; the smaller order dominates.
        joint = _series("space_time", everything, h, min(formal_order, formal_time_order * float(slope)))
        if np.all(np.diff(h[list(joint.indices)]) > SAME_LEVEL_TOLERANCE * h.max()):
            return (joint,)
    raise ValueError(
        "Cell size and time step both vary, but the runs form no study. Use at least three cell sizes at the smallest "
        "time step and at least three time steps on the finest grid, or refine both together with one relation "
        "between them. Runs on the same grid need the same cell size or cell count. combusta.space_time_least_squares fits other combinations, without an uncertainty.")


def _check_runs(cases: Sequence[EngineCase]) -> list[str]:
    """Reject runs of different problems; return warnings for quantities that the solver may change."""
    first = cases[0]
    if len({c.name for c in cases}) != len(cases):
        raise ValueError("Case names must be unique.")
    for case in cases:
        if case.source == "test_bench":
            raise ValueError(f"{case.name}: a measurement has no discretization error.")
        differing = [f.name for f in fields(first.operating_point) if f.name not in (*_MASS_FIELDS, "trapped_mass_flow_ratio")
                     and getattr(case.operating_point, f.name) != getattr(first.operating_point, f.name)]
        if case.geometry != first.geometry:
            differing.append("geometry")
        if case.wall_heat_transfer != first.wall_heat_transfer:
            differing.append("wall_heat_transfer")
        for name in ("volume_m3", "temperature_k", "wall_heat_loss_j_per_deg"):
            if (getattr(case.trace, name) is None) != (getattr(first.trace, name) is None):
                differing.append(f"trace {name}")
        if differing:
            raise ValueError(f"{case.name} and {first.name} differ in {', '.join(differing)}; all runs of a study must "
                             "describe the same operating point with the same signals.")
    found = []
    for name in _MASS_FIELDS:
        masses = [getattr(c.operating_point, name) for c in cases]
        if any(m is None for m in masses):
            if not all(m is None for m in masses):
                raise ValueError(f"{name} is given for some runs only.")
        elif max(masses) - min(masses) > SAME_LEVEL_TOLERANCE * max(masses):
            found.append(f"The runs differ in {name} ({min(masses):.5g} to {max(masses):.5g}); this difference is part "
                         "of the differences between their metrics.")
    steps = [float(np.median(np.diff(c.trace.crank_angle_deg))) for c in cases]
    if max(steps) - min(steps) > 0.01 * max(steps):
        found.append(f"The traces have different crank-angle steps ({min(steps):.3g} to {max(steps):.3g} deg). Peak "
                     "pressure, pressure-rise rate, and burn angles also depend on this output interval, which is not "
                     "part of the discretization.")
    return found


def _estimate(series: RefinementSeries, values: FloatArray) -> RefinementEstimate:
    """Convergence and uncertainty of one metric; ``values`` from the finest to the coarsest run."""
    nan = math.nan
    x = series.size
    if float(np.ptp(values)) <= IDENTICAL_TOLERANCE * float(np.max(np.abs(values))):
        return RefinementEstimate(series.axis, x, values, "identical", nan, float(values[0]), 0.0)
    remarks: list[str] = []
    if values.size >= MIN_GRIDS:
        fit = least_squares_uncertainty(values, x)
        if fit.behaviour == "anomalous":
            remarks.append("no fit has a positive order; the safety factor 3 applies")
        elif not fit.reliable:
            remarks.append(f"observed order {fit.observed_order:.2g} or scatter outside the reliable range; the safety "
                           "factor 3 applies")
        steps = np.diff(values)
        if not (np.all(steps > 0.0) or np.all(steps < 0.0)):
            remarks.append("the metric does not change in one direction under refinement")
        if fit.selected.sigma >= fit.data_range:
            remarks.append("the scatter is as large as the differences between the runs")
        return RefinementEstimate(series.axis, x, values, fit.behaviour, fit.observed_order, fit.selected.phi0,
                                  fit.uncertainty_fine, tuple(remarks), least_squares=fit)
    phi1, phi2, phi3 = (float(v) for v in values)
    if (phi2 - phi1) * (phi3 - phi2) < 0.0 and abs(phi2 - phi1) >= abs(phi3 - phi2):
        return RefinementEstimate(series.axis, x, values, "divergent", nan, nan, None, (
            "the metric oscillates under refinement and the amplitude does not decrease; no uncertainty can be given",))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # reported as convergence and remarks
            gci = compute_gci(phi1, phi2, phi3, h1=float(x[0]), h2=float(x[1]), h3=float(x[2]),
                              formal_order=series.formal_order, warn_below_threshold=False)
    except PhysicalBoundsError:
        # One difference is zero, or both are equal at equal refinement ratios.
        return RefinementEstimate(series.axis, x, values, "undefined", nan, nan, None, (
            "two of the three runs agree exactly, or the differences do not change with refinement; no order exists and "
            "no uncertainty can be given",))
    if gci.convergence_regime == "DIVERGENT":
        return RefinementEstimate(series.axis, x, values, "divergent", nan, nan, None, (
            "the metric moves away from a limit under refinement; no uncertainty can be given",), gci=gci)
    if gci.convergence_regime == "OSCILLATORY":
        remarks.append("the metric oscillates under refinement; the runs are not in the asymptotic range, so read U with care")
    if gci.apparent_order_p > ORDER_EXCESS * gci.order_used_p:
        remarks.append(f"the observed order {gci.apparent_order_p:.2f} exceeds the formal order; U uses {gci.order_used_p:.3g}")
    elif gci.apparent_order_p < ORDER_RANGE[0]:
        remarks.append(f"the observed order {gci.apparent_order_p:.2g} is low; the runs are probably not in the "
                       "asymptotic range")
    try:
        uncertainty: float | None = uncertainty_from_gci(gci)
    except PhysicalBoundsError:
        uncertainty = None
        remarks.append("the value of the finest run is zero, so the relative GCI is not defined")
    monotonic = gci.convergence_regime == "MONOTONIC"
    return RefinementEstimate(series.axis, x, values, "monotonic" if monotonic else "oscillatory", gci.apparent_order_p,
                              gci.phi_ext_21 if monotonic else nan, uncertainty, tuple(remarks), gci=gci)


def grid_study(
    cases: Sequence[EngineCase],
    discretizations: Sequence[Discretization],
    *,
    formal_order: float = DEFAULT_FORMAL_ORDER,
    formal_time_order: float = DEFAULT_FORMAL_ORDER,
    **metric_kwargs: object,
) -> GridStudy:
    """Numerical uncertainty of every cycle metric from runs with different grids or time steps.

    Parameters
    ----------
    cases : Sequence[EngineCase]
        Three or more runs of the same operating point, in any order.
    discretizations : Sequence[Discretization]
        Cell size and time step of every run.
    formal_order, formal_time_order : float, default=2
        Formal order of the solver in space and time. A three-run GCI does not use a higher
        order, which would make the uncertainty too small (Roache, 1998). The least-squares
        procedure has its own limits and does not use them.
    **metric_kwargs
        Forwarded to :func:`combusta.compare.compute_cycle_metrics`.

    Returns
    -------
    GridStudy
        ``uncertainties`` holds the absolute values for the finest run, ready for
        :func:`combusta.compare.compare_cases`.
    """
    if len(cases) != len(discretizations):
        raise ValueError("Give one discretization per case.")
    series = refinement_series(discretizations, formal_order=formal_order, formal_time_order=formal_time_order)
    found = _check_runs(cases)
    used = {i for s in series for i in s.indices}
    unused = [c.name for i, c in enumerate(cases) if i not in used]
    if unused:
        found.append(f"Not used, because neither on the finest grid nor at the smallest time step: {', '.join(unused)}.")
    for s in series:
        ratios = s.size[1:] / s.size[:-1]
        if len(s.indices) < MIN_GRIDS and float(ratios.min()) < ASME_MIN_REFINEMENT_RATIO:
            found.append(f"Refinement ratio of the {s.label} {ratios.min():.3g}, below the {ASME_MIN_REFINEMENT_RATIO:g} "
                         "recommended by Celik et al. (2008): small errors of other origin change the observed order "
                         "strongly.")

    metrics = tuple(compute_cycle_metrics(c, **metric_kwargs) for c in cases)  # type: ignore[arg-type]
    names = tuple(c.name for c in cases)
    finest = series[0].indices[0]
    known = list(METRIC_SPECS)
    keys = sorted({k for m in metrics for k in m.values}, key=lambda k: (known.index(k) if k in METRIC_SPECS else len(known), k))
    results, skipped = [], {}
    for key in keys:
        if key in _INPUT_METRICS:
            continue
        values = np.array([m.values.get(key, math.nan) for m in metrics], dtype=np.float64)
        missing = [names[i] for i in sorted(used) if not math.isfinite(values[i])]
        if len(missing) == len(used):
            continue
        if missing:
            skipped[key] = f"not available for {', '.join(missing)}"
            continue
        estimates = tuple(_estimate(s, values[list(s.indices)]) for s in series)
        if all(e.convergence == "identical" for e in estimates):
            skipped[key] = "identical in all runs, so it shows no discretization error (an input, or a rounded value)"
            continue
        parts = [e.uncertainty for e in estimates]
        total = None if any(p is None for p in parts) else combine_numerical_uncertainties(
            spatial=parts[0] or 0.0, temporal=(parts[1] or 0.0) if len(parts) > 1 else 0.0).total
        spec = metric_spec(key)
        results.append(MetricGridResult(key=key, label=spec.label, display_unit=spec.display_unit,
                                        si_to_display=spec.si_to_display, value=float(values[finest]),
                                        estimates=estimates, uncertainty=total))
    return GridStudy(case_names=names, discretizations=tuple(discretizations), finest_index=finest, series=series,
                     cycle_metrics=metrics, results=tuple(results), not_evaluated=skipped, warnings=tuple(found),
                     contains_synthetic=any(c.is_synthetic for c in cases))
