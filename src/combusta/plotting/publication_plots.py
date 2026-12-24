"""SAE / IEEE publication-grade diagnostic figures (300 DPI, STIX LaTeX mathtext).

Provides headless-safe Matplotlib visualizers for 0D/1D ICE thermodynamic cycle
diagnostics, log-P vs. log-(V/V_max) polytropic index verification, high-altitude
Aero-Diesel spray tip penetration & wall-impingement risk, and ASME V&V 20-2009
three-grid Richardson extrapolation / GCI uncertainty reporting.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from pathlib import Path
import textwrap
from typing import Any, Final, TypeAlias

import matplotlib
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from numpy.typing import NDArray

from combusta.grid_study import GridStudy, RefinementAxis
from combusta.thermo.heat_release import BurnFractionMetrics, HeatReleaseResult
from combusta.validation_sweep import ValidationSweep
from combusta.vv.gci import GCIResult

# Ensure headless compatibility when pyplot is not used interactively
matplotlib.rcParams["svg.fonttype"] = "none"
# Embed TrueType (Type 42) instead of Type 3 fonts in PDF figures: text stays text.
matplotlib.rcParams["pdf.fonttype"] = 42

FloatArray: TypeAlias = NDArray[np.float64]

_SAE_IEEE_RCPARAMS: Final[dict[str, Any]] = {
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif", "Times New Roman"],
    "mathtext.fontset": "stix",
    "font.size": 10.0,
    "axes.labelsize": 10.5,
    "axes.titlesize": 11.0,
    "axes.linewidth": 0.9,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.major.size": 4.2,
    "ytick.major.size": 4.2,
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
    "legend.fontsize": 8.6,
    "legend.framealpha": 0.92,
    "legend.edgecolor": "#CCCCCC",
    "figure.dpi": 300,
    "savefig.dpi": 300,
}

_PALETTE: Final[tuple[str, ...]] = (
    "#004488",  # Deep Navy (Sea Level / Primary)
    "#DDAA33",  # Ochre Gold (Mid Altitude)
    "#BB5566",  # Crimson Rose (High Altitude)
    "#117733",  # Forest Green
    "#882255",  # Wine Purple
)


@dataclass(frozen=True, slots=True)
class ThermoOverlayTrace:
    """Optional secondary thermodynamic cycle trace for multi-altitude overlays.

    Attributes
    ----------
    label : str
        Legend label (e.g., ``"15,000 ft (4,572 m)"``).
    theta_deg : NDArray[np.float64]
        Crank angle array $\\theta$ [deg].
    pressure_pa : NDArray[np.float64]
        In-cylinder pressure $P(\\theta)$ [Pa].
    hrr_result : HeatReleaseResult
        Apparent net/gross heat release rate object.
    burn_metrics : BurnFractionMetrics
        Extracted MFB profile and CA10/CA50/CA90 angles.
    """

    label: str
    theta_deg: FloatArray
    pressure_pa: FloatArray
    hrr_result: HeatReleaseResult
    burn_metrics: BurnFractionMetrics


@dataclass(frozen=True, slots=True)
class AltitudeSprayPlotCase:
    """Container for a single altitude/density spray comparison curve set.

    Attributes
    ----------
    label : str
        Scenario label (e.g., ``"Sea Level (0 ft)"``).
    rho_gas_kg_m3 : float
        In-cylinder ambient gas density $\\rho_g$ [$\\text{kg/m}^3$].
    time_s : NDArray[np.float64]
        Continuous time array $t$ [s] for analytical correlations.
    hiroyasu_penetration_m : NDArray[np.float64]
        Hiroyasu & Arai (1990) spray tip penetration $S_{\\text{HA}}(t)$ [m].
    siebers_penetration_m : NDArray[np.float64]
        Naber & Siebers (1996) penetration $S_{\\text{NS}}(t)$ [m].
    cfd_time_s : NDArray[np.float64] | None, optional
        Discrete CFD sample timestamps $t_{\\text{CFD}}$ [s].
    cfd_penetration_m : NDArray[np.float64] | None, optional
        Discrete CFD spray tip penetration $S_{\\text{CFD}}$ [m].
    impingement_time_s : float | None, optional
        Detected wall-impingement onset time $t_{\\text{imp}}$ [s], if reached.
    """

    label: str
    rho_gas_kg_m3: float
    time_s: FloatArray
    hiroyasu_penetration_m: FloatArray
    siebers_penetration_m: FloatArray
    cfd_time_s: FloatArray | None = None
    cfd_penetration_m: FloatArray | None = None
    impingement_time_s: float | None = None


def _finalize_and_save(
    fig: Figure,
    save_path: str | Path | None,
    dpi: int,
) -> Figure:
    """Attach an Agg canvas and optionally export the figure; the format follows the suffix.

    PDF and SVG files carry no creation date, so the same figure gives the same file.
    """
    FigureCanvasAgg(fig)
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        suffix = out.suffix.lower()
        metadata = {"CreationDate": None} if suffix == ".pdf" else {"Date": None} if suffix == ".svg" else None
        with matplotlib.rc_context({"svg.hashsalt": "combusta"} if suffix == ".svg" else {}):
            fig.savefig(out, dpi=dpi, bbox_inches="tight", facecolor="white", metadata=metadata)
    return fig


def plot_thermo_diagnostics(
    theta_deg: FloatArray,
    pressure_pa: FloatArray,
    hrr_result: HeatReleaseResult,
    burn_metrics: BurnFractionMetrics,
    *,
    primary_label: str = "Sea Level (0 ft)",
    overlay_traces: Sequence[ThermoOverlayTrace] | None = None,
    theta_limits_deg: tuple[float, float] = (-40.0, 80.0),
    title: str | None = None,
    save_path: str | Path | None = None,
    dpi: int = 300,
) -> Figure:
    """Generate a 3-panel SAE/IEEE thermodynamic diagnostic chart ($P$, AHRR, MFB).

    Parameters
    ----------
    theta_deg : NDArray[np.float64]
        Crank angle array $\\theta$ [deg ATDC].
    pressure_pa : NDArray[np.float64]
        In-cylinder pressure $P(\\theta)$ [Pa].
    hrr_result : HeatReleaseResult
        First-Law apparent net and gross heat release rate result.
    burn_metrics : BurnFractionMetrics
        Cumulative Mass Fraction Burned (MFB) and CA10/CA50/CA90 timings.
    primary_label : str, default="Sea Level (0 ft)"
        Legend label for the primary cycle trace.
    overlay_traces : Sequence[ThermoOverlayTrace] | None, optional
        Additional altitude/operating-point traces to overlay for comparison.
    theta_limits_deg : tuple[float, float], default=(-40.0, 80.0)
        Horizontal crank-angle zoom window [deg ATDC].
    title : str | None, optional
        Optional figure title above the top panel.
    save_path : str | Path | None, optional
        Output PNG/PDF file path (saved at ``dpi`` when provided).
    dpi : int, default=300
        Export resolution in dots per inch.

    Returns
    -------
    matplotlib.figure.Figure
        Rendered 3-subplot diagnostic figure.
    """
    with matplotlib.rc_context(_SAE_IEEE_RCPARAMS):
        fig = Figure(figsize=(7.6, 8.4), dpi=dpi, constrained_layout=True)
        ax_p = fig.add_subplot(3, 1, 1)
        ax_q = fig.add_subplot(3, 1, 2, sharex=ax_p)
        ax_mfb = fig.add_subplot(3, 1, 3, sharex=ax_p)

        # Panel (a): Cylinder Pressure [MPa]
        p_mpa = np.asarray(pressure_pa, dtype=np.float64) * 1.0e-6
        ax_p.plot(
            theta_deg,
            p_mpa,
            color=_PALETTE[0],
            lw=2.0,
            label=f"{primary_label} ($P_{{\\max}}={ float(np.max(p_mpa)):.2f}$ MPa)",
        )

        # Panel (b): Net & Gross Heat Release Rate [J/deg]
        ax_q.plot(
            hrr_result.crank_angle_deg,
            hrr_result.dq_net_j_per_deg,
            color=_PALETTE[0],
            lw=1.9,
            label=f"{primary_label} — Net $dQ_n/d\\theta$",
        )
        if np.any(np.abs(hrr_result.dq_ht_j_per_deg) > 0.0):
            ax_q.plot(
                hrr_result.crank_angle_deg,
                hrr_result.dq_gross_j_per_deg,
                color=_PALETTE[0],
                lw=1.35,
                ls="--",
                alpha=0.85,
                label=f"{primary_label} — Gross $dQ_{{ch}}/d\\theta$",
            )
            ax_q.fill_between(
                hrr_result.crank_angle_deg,
                hrr_result.dq_net_j_per_deg,
                hrr_result.dq_gross_j_per_deg,
                color=_PALETTE[0],
                alpha=0.10,
            )

        # Panel (c): Mass Fraction Burned [%] + CA10 / CA50 / CA90 vertical markers
        ax_mfb.plot(
            burn_metrics.crank_angle_deg,
            burn_metrics.mfb * 100.0,
            color=_PALETTE[0],
            lw=2.0,
            label=(
                f"{primary_label} "
                f"(CA50$={burn_metrics.ca50_deg:.1f}^\\circ$)"
            ),
        )

        # Optional multi-altitude overlays
        if overlay_traces is not None:
            for idx, tr in enumerate(overlay_traces):
                col = _PALETTE[(idx + 1) % len(_PALETTE)]
                ls_trace = "-." if idx % 2 == 0 else ":"
                tr_p_mpa = np.asarray(tr.pressure_pa, dtype=np.float64) * 1.0e-6
                ax_p.plot(
                    tr.theta_deg,
                    tr_p_mpa,
                    color=col,
                    lw=1.8,
                    ls=ls_trace,
                    label=f"{tr.label} ($P_{{\\max}}={float(np.max(tr_p_mpa)):.2f}$ MPa)",
                )
                ax_q.plot(
                    tr.hrr_result.crank_angle_deg,
                    tr.hrr_result.dq_net_j_per_deg,
                    color=col,
                    lw=1.7,
                    ls=ls_trace,
                    label=f"{tr.label} — Net $dQ_n/d\\theta$",
                )
                ax_mfb.plot(
                    tr.burn_metrics.crank_angle_deg,
                    tr.burn_metrics.mfb * 100.0,
                    color=col,
                    lw=1.8,
                    ls=ls_trace,
                    label=f"{tr.label} (CA50$={tr.burn_metrics.ca50_deg:.1f}^\\circ$)",
                )

        # CA10, CA50, CA90 markers for primary reference trace
        ca_markers = (
            ("CA10", burn_metrics.ca10_deg, 10.0),
            ("CA50", burn_metrics.ca50_deg, 50.0),
            ("CA90", burn_metrics.ca90_deg, 90.0),
        )
        for tag, ca_val, pct_val in ca_markers:
            ax_mfb.axvline(ca_val, color="#444444", lw=0.95, ls="--", alpha=0.75)
            ax_mfb.axhline(pct_val, color="#888888", lw=0.65, ls=":", alpha=0.55)
            ax_mfb.scatter([ca_val], [pct_val], color=_PALETTE[0], s=26, zorder=5)
            ax_mfb.annotate(
                f"{tag}\n${ca_val:.1f}^\\circ$",
                xy=(ca_val, pct_val),
                xytext=(5.0, -14.0 if tag == "CA90" else 6.0),
                textcoords="offset points",
                fontsize=8.2,
                color="#222222",
                bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": "#CCCCCC", "alpha": 0.88},
            )

        for ax in (ax_p, ax_q, ax_mfb):
            ax.axvline(0.0, color="#666666", lw=0.8, ls=":", alpha=0.7)
            ax.grid(True, which="major", ls="--", lw=0.55, alpha=0.30)
            ax.set_xlim(theta_limits_deg)

        ax_q.axhline(0.0, color="#555555", lw=0.75, alpha=0.7)

        ax_p.set_ylabel(r"Cylinder Pressure, $P$ [MPa]")
        ax_q.set_ylabel(r"Heat Release Rate, $dQ/d\theta$ [J/deg]")
        ax_mfb.set_ylabel(r"Mass Fraction Burned, $\mathrm{MFB}$ [%]")
        ax_mfb.set_xlabel(r"Crank Angle, $\theta$ [deg ATDC]")
        ax_mfb.set_ylim(-4.0, 108.0)

        if title is not None:
            ax_p.set_title(title, pad=8.0, fontweight="bold")
        else:
            ax_p.set_title(
                r"0D/1D First-Law Thermodynamic Cycle Diagnostics ($P$, AHRR, MFB)",
                pad=8.0,
            )

        ax_p.legend(loc="upper right")
        ax_q.legend(loc="upper right")
        ax_mfb.legend(loc="lower right")

        ax_p.tick_params(labelbottom=False)
        ax_q.tick_params(labelbottom=False)

        return _finalize_and_save(fig, save_path, dpi)


def plot_pv_log_diagram(
    volume_m3: FloatArray,
    pressure_pa: FloatArray,
    theta_deg: FloatArray,
    *,
    comp_window_deg: tuple[float, float] = (-135.0, -25.0),
    exp_window_deg: tuple[float, float] = (35.0, 135.0),
    primary_label: str = "Sea Level (0 ft)",
    overlay_loops: Sequence[tuple[str, FloatArray, FloatArray]] | None = None,
    title: str | None = None,
    save_path: str | Path | None = None,
    dpi: int = 300,
) -> Figure:
    """Plot $\\log_{10}(P) - \\log_{10}(V / V_{\\max})$ diagram with polytropic slope fits.

    Extracts compression ($\\kappa_{\\text{comp}}$) and expansion ($\\kappa_{\\text{exp}}$)
    polytropic exponents via linear least-squares regression of $\\ln P$ against
    $\\ln(V / V_{\\max})$ over the user-specified crank-angle windows.

    Parameters
    ----------
    volume_m3 : NDArray[np.float64]
        Instantaneous cylinder volume $V(\\theta)$ [$\\text{m}^3$].
    pressure_pa : NDArray[np.float64]
        In-cylinder pressure $P(\\theta)$ [Pa].
    theta_deg : NDArray[np.float64]
        Crank angle array $\\theta$ [deg ATDC].
    comp_window_deg : tuple[float, float], default=(-135.0, -25.0)
        Compression polytropic regression interval [deg ATDC].
    exp_window_deg : tuple[float, float], default=(35.0, 135.0)
        Expansion polytropic regression interval [deg ATDC].
    primary_label : str, default="Sea Level (0 ft)"
        Label for the primary indicator loop.
    overlay_loops : Sequence[tuple[str, NDArray[np.float64], NDArray[np.float64]]] | None, optional
        Optional ``(label, volume_m3, pressure_pa)`` tuples for multi-altitude comparison.
    title : str | None, optional
        Custom plot title.
    save_path : str | Path | None, optional
        Output PNG/PDF path.
    dpi : int, default=300
        Export resolution in dots per inch.

    Returns
    -------
    matplotlib.figure.Figure
        Rendered $\\log P - \\log(V/V_{\\max})$ figure.
    """
    v_arr = np.asarray(volume_m3, dtype=np.float64)
    p_mpa = np.asarray(pressure_pa, dtype=np.float64) * 1.0e-6
    th_arr = np.asarray(theta_deg, dtype=np.float64)

    v_max = float(np.max(v_arr))
    v_norm = v_arr / v_max
    log_v = np.log10(v_norm)
    log_p = np.log10(p_mpa)

    comp_mask = (th_arr >= comp_window_deg[0]) & (th_arr <= comp_window_deg[1])
    exp_mask = (th_arr >= exp_window_deg[0]) & (th_arr <= exp_window_deg[1])

    comp_slope, comp_intercept = np.polyfit(log_v[comp_mask], log_p[comp_mask], 1)
    exp_slope, exp_intercept = np.polyfit(log_v[exp_mask], log_p[exp_mask], 1)
    kappa_comp = float(-comp_slope)
    kappa_exp = float(-exp_slope)

    with matplotlib.rc_context(_SAE_IEEE_RCPARAMS):
        fig = Figure(figsize=(7.0, 5.4), dpi=dpi, constrained_layout=True)
        ax = fig.add_subplot(1, 1, 1)

        ax.plot(
            log_v,
            log_p,
            color=_PALETTE[0],
            lw=2.0,
            label=primary_label,
        )

        if overlay_loops is not None:
            for idx, (lbl, v_ov, p_ov) in enumerate(overlay_loops):
                col = _PALETTE[(idx + 1) % len(_PALETTE)]
                ls_ov = "-." if idx % 2 == 0 else ":"
                v_ov_norm = np.asarray(v_ov, dtype=np.float64) / float(np.max(v_ov))
                p_ov_mpa = np.asarray(p_ov, dtype=np.float64) * 1.0e-6
                ax.plot(
                    np.log10(v_ov_norm),
                    np.log10(p_ov_mpa),
                    color=col,
                    lw=1.7,
                    ls=ls_ov,
                    label=lbl,
                )

        # Plot fitted polytropic tangent lines (offset slightly only in linewidth/style)
        lv_comp = np.linspace(float(np.min(log_v[comp_mask])), float(np.max(log_v[comp_mask])), 64)
        lv_exp = np.linspace(float(np.min(log_v[exp_mask])), float(np.max(log_v[exp_mask])), 64)

        ax.plot(
            lv_comp,
            comp_slope * lv_comp + comp_intercept,
            color="#117733",
            lw=2.1,
            ls="--",
            label=rf"Compression Fit: $\kappa_{{\mathrm{{comp}}}} = {kappa_comp:.3f}$",
        )
        ax.plot(
            lv_exp,
            exp_slope * lv_exp + exp_intercept,
            color="#882255",
            lw=2.1,
            ls="--",
            label=rf"Expansion Fit: $\kappa_{{\mathrm{{exp}}}} = {kappa_exp:.3f}$",
        )

        # Highlight TDC point (theta closest to 0 deg)
        tdc_idx = int(np.argmin(np.abs(th_arr)))
        ax.scatter(
            [float(log_v[tdc_idx])],
            [float(log_p[tdc_idx])],
            color="#BB5566",
            s=36,
            zorder=6,
            label=r"TDC ($\theta = 0^\circ$)",
        )

        ax.grid(True, which="major", ls="--", lw=0.55, alpha=0.32)
        ax.set_xlabel(r"Normalized Log Volume, $\log_{10}(V / V_{\max})$ [-]")
        ax.set_ylabel(r"Log Cylinder Pressure, $\log_{10}(P / 1\ \mathrm{MPa})$ [-]")
        ax.set_title(
            title
            if title is not None
            else r"Logarithmic $P-V$ Diagram & Polytropic Exponent Verification",
            pad=8.0,
        )
        ax.legend(loc="lower left")

        return _finalize_and_save(fig, save_path, dpi)


def plot_altitude_spray_comparison(
    cases: Sequence[AltitudeSprayPlotCase],
    *,
    wall_distance_m: float,
    title: str | None = None,
    save_path: str | Path | None = None,
    dpi: int = 300,
) -> Figure:
    """Plot Aero-Diesel spray penetration vs. time across altitudes with wall limit $L_{\\text{wall}}$.

    Parameters
    ----------
    cases : Sequence[AltitudeSprayPlotCase]
        Ordered altitude scenarios containing Hiroyasu-Arai (1990), Naber & Siebers (1996),
        and optional CFD spray penetration samples.
    wall_distance_m : float
        Piston bowl / cylinder liner radial clearance $L_{\\text{wall}}$ [m].
    title : str | None, optional
        Custom figure title.
    save_path : str | Path | None, optional
        Output PNG/PDF file path.
    dpi : int, default=300
        Export resolution in dots per inch.

    Returns
    -------
    matplotlib.figure.Figure
        Rendered spray penetration comparison figure.
    """
    wall_mm = wall_distance_m * 1.0e3
    markers: tuple[str, ...] = ("o", "s", "^", "D", "v")

    with matplotlib.rc_context(_SAE_IEEE_RCPARAMS):
        fig = Figure(figsize=(7.6, 5.4), dpi=dpi, constrained_layout=True)
        ax = fig.add_subplot(1, 1, 1)

        max_s_mm = wall_mm * 1.12
        max_t_ms = 0.0

        for idx, case in enumerate(cases):
            col = _PALETTE[idx % len(_PALETTE)]
            mk = markers[idx % len(markers)]
            t_ms = np.asarray(case.time_s, dtype=np.float64) * 1.0e3
            s_ha_mm = np.asarray(case.hiroyasu_penetration_m, dtype=np.float64) * 1.0e3
            s_ns_mm = np.asarray(case.siebers_penetration_m, dtype=np.float64) * 1.0e3

            max_t_ms = max(max_t_ms, float(np.max(t_ms)))
            max_s_mm = max(max_s_mm, float(np.max(s_ha_mm)), float(np.max(s_ns_mm)))

            ax.plot(
                t_ms,
                s_ha_mm,
                color=col,
                lw=2.0,
                ls="-",
                label=(
                    rf"{case.label} ($\rho_g={case.rho_gas_kg_m3:.1f}\ \mathrm{{kg/m^3}}$)"
                    r" — Hiroyasu-Arai"
                ),
            )
            ax.plot(
                t_ms,
                s_ns_mm,
                color=col,
                lw=1.45,
                ls="--",
                alpha=0.82,
                label=f"{case.label} — Naber & Siebers (1996)",
            )

            if case.cfd_time_s is not None and case.cfd_penetration_m is not None:
                cfd_t_ms = np.asarray(case.cfd_time_s, dtype=np.float64) * 1.0e3
                cfd_s_mm = np.asarray(case.cfd_penetration_m, dtype=np.float64) * 1.0e3
                max_s_mm = max(max_s_mm, float(np.max(cfd_s_mm)))
                ax.scatter(
                    cfd_t_ms,
                    cfd_s_mm,
                    color=col,
                    marker=mk,
                    s=28,
                    facecolors="white",
                    linewidths=1.35,
                    zorder=5,
                    label=f"{case.label} — CFD samples",
                )

            if case.impingement_time_s is not None:
                t_imp_ms = case.impingement_time_s * 1.0e3
                ax.scatter([t_imp_ms], [wall_mm], color=col, marker="X", s=64, zorder=7)
                ax.annotate(
                    rf"$t_{{\mathrm{{imp}}}}={t_imp_ms:.2f}$ ms",
                    xy=(t_imp_ms, wall_mm),
                    xytext=(-18.0, 9.0 + 11.0 * (idx % 2)),
                    textcoords="offset points",
                    fontsize=8.2,
                    color=col,
                    fontweight="bold",
                    bbox={
                        "boxstyle": "round,pad=0.18",
                        "fc": "white",
                        "ec": col,
                        "alpha": 0.90,
                    },
                )

        # Piston bowl / cylinder wall boundary line and hazard shading
        y_top = max_s_mm * 1.08
        ax.axhline(
            wall_mm,
            color="#AA1122",
            lw=1.75,
            ls="-.",
            zorder=4,
            label=rf"Piston Bowl Wall Limit, $L_{{\mathrm{{wall}}}} = {wall_mm:.1f}$ mm",
        )
        ax.axhspan(wall_mm, y_top, color="#BB5566", alpha=0.09, zorder=1)

        ax.set_xlim(0.0, max_t_ms * 1.02)
        ax.set_ylim(0.0, y_top)
        ax.grid(True, which="major", ls="--", lw=0.55, alpha=0.30)
        ax.set_xlabel(r"Time After Start of Injection, $t$ [ms]")
        ax.set_ylabel(r"Spray Tip Penetration, $S(t)$ [mm]")
        ax.set_title(
            title
            if title is not None
            else r"High-Altitude Aero-Diesel Spray Scaling & Wall Impingement Assessment",
            pad=8.0,
        )
        ax.legend(loc="lower right", ncol=1, fontsize=7.9)

        return _finalize_and_save(fig, save_path, dpi)


def plot_gci_convergence(
    gci_result: GCIResult,
    *,
    metric_name: str = r"Peak Cylinder Pressure, $P_{\max}$",
    metric_unit: str = "MPa",
    scale_factor: float = 1.0,
    title: str | None = None,
    save_path: str | Path | None = None,
    dpi: int = 300,
) -> Figure:
    """Plot ASME V&V 20-2009 three-grid convergence, $\\phi_{\\text{ext}}^{21}$, and GCI bar.

    Parameters
    ----------
    gci_result : GCIResult
        Output of :func:`combusta.vv.gci.compute_gci`.
    metric_name : str, default="Peak Cylinder Pressure, $P_{\\max}$"
        Quantity-of-interest axis label.
    metric_unit : str, default="MPa"
        Display engineering unit string.
    scale_factor : float, default=1.0
        Optional display multiplier (e.g. ``1e-6`` to display ``Pa`` in ``MPa``).
    title : str | None, optional
        Custom figure title.
    save_path : str | Path | None, optional
        Output PNG/PDF file path.
    dpi : int, default=300
        Export resolution in dots per inch.

    Returns
    -------
    matplotlib.figure.Figure
        Rendered ASME V&V 20-2009 grid convergence figure.
    """
    h_norm = np.array(
        [1.0, gci_result.r21, gci_result.r21 * gci_result.r32],
        dtype=np.float64,
    )
    phi_vals = (
        np.array([gci_result.phi1, gci_result.phi2, gci_result.phi3], dtype=np.float64)
        * scale_factor
    )
    phi_ext = gci_result.phi_ext_21 * scale_factor
    u_fine = gci_result.gci_fine_21 * abs(phi_vals[0])
    u_med = gci_result.gci_32 * abs(phi_vals[1])

    h_curve = np.linspace(0.0, float(h_norm[2]) * 1.04, 256, dtype=np.float64)
    # The order of the extrapolation and the GCI, so that the curve passes through phi_1 and
    # phi_2; without a finite order (identical solutions) the curve is a constant.
    order = gci_result.order_used_p if math.isfinite(gci_result.order_used_p) else gci_result.apparent_order_p
    p_vis = order if math.isfinite(order) else 1.0
    order_note = f"$p = {order:.2f}$" + (", formal order" if gci_result.order_limited else "")
    phi_curve = phi_ext + (phi_vals[0] - phi_ext) * (h_curve**p_vis)

    unit_suffix = f" [{metric_unit}]" if metric_unit else ""

    with matplotlib.rc_context(_SAE_IEEE_RCPARAMS):
        fig = Figure(figsize=(7.0, 5.1), dpi=dpi, constrained_layout=True)
        ax = fig.add_subplot(1, 1, 1)

        # Continuous order-p Richardson fit curve
        ax.plot(
            h_curve,
            phi_curve,
            color="#555555",
            lw=1.45,
            ls="--",
            label=f"Richardson Curve ({order_note})",
        )

        # Extrapolated continuum asymptote & marker at h/h_1 -> 0
        ax.axhline(phi_ext, color="#117733", lw=1.1, ls=":", alpha=0.85)
        ax.scatter(
            [0.0],
            [phi_ext],
            color="#117733",
            marker="D",
            s=58,
            zorder=6,
            label=(
                rf"Richardson Continuum $\phi_{{\mathrm{{ext}}}}^{{21}} = {phi_ext:.4f}$"
                f" {metric_unit}".rstrip()
            ),
        )

        # Fine, Medium, Coarse discrete mesh solutions
        ax.plot(
            h_norm,
            phi_vals,
            color=_PALETTE[0],
            lw=1.2,
            alpha=0.55,
        )
        mesh_tags = (
            r"Fine Mesh ($h_1 / h_1 = 1.00$)",
            rf"Medium Mesh ($h_2 / h_1 = {h_norm[1]:.2f}$)",
            rf"Coarse Mesh ($h_3 / h_1 = {h_norm[2]:.2f}$)",
        )
        mesh_markers = ("o", "s", "^")
        for i in (0, 1, 2):
            ax.scatter(
                [float(h_norm[i])],
                [float(phi_vals[i])],
                color=_PALETTE[0],
                marker=mesh_markers[i],
                s=52,
                zorder=6,
                label=f"{mesh_tags[i]}: {phi_vals[i]:.4f} {metric_unit}".rstrip(),
            )

        # GCI_fine^21 discretization uncertainty error bar at h_1 / h_1 = 1.0
        ax.errorbar(
            [1.0],
            [float(phi_vals[0])],
            yerr=[u_fine],
            fmt="none",
            ecolor="#BB5566",
            elinewidth=2.1,
            capsize=6.0,
            capthick=1.8,
            zorder=7,
            label=(
                rf"$\pm\mathrm{{GCI}}_{{\mathrm{{fine}}}}^{{21}} = "
                rf"\pm {gci_result.gci_fine_21 * 100.0:.2f}\%$ "
                rf"($\pm {u_fine:.4f}$ {metric_unit})".rstrip()
            ),
        )
        ax.errorbar(
            [float(h_norm[1])],
            [float(phi_vals[1])],
            yerr=[u_med],
            fmt="none",
            ecolor="#DDAA33",
            elinewidth=1.5,
            capsize=4.5,
            capthick=1.4,
            zorder=5,
            alpha=0.85,
        )

        is_descending = phi_ext >= float(phi_vals[-1])
        box_x = 0.97 if is_descending else 0.03
        box_ha = "right" if is_descending else "left"
        legend_loc = "lower left" if is_descending else "lower right"

        summary_txt = (
            f"ASME V&V 20-2009 Summary\n"
            f"Regime: {gci_result.convergence_regime}\n"
            f"$r_{{21}} = {gci_result.r21:.3f},\\ r_{{32}} = {gci_result.r32:.3f}$\n"
            f"Apparent Order $p = {gci_result.apparent_order_p:.3f}$\n"
            f"$\\mathrm{{GCI}}_{{\\mathrm{{fine}}}}^{{21}} = {gci_result.gci_fine_21 * 100.0:.2f}\\%$\n"
            f"Asymptotic Ratio $= {gci_result.asymptotic_ratio:.3f}$"
        )
        ax.text(
            box_x,
            0.96,
            summary_txt,
            transform=ax.transAxes,
            va="top",
            ha=box_ha,
            fontsize=8.4,
            bbox={
                "boxstyle": "round,pad=0.35",
                "fc": "#FAFAFA",
                "ec": "#BBBBBB",
                "alpha": 0.93,
            },
        )

        ax.set_xlim(-0.12, float(h_norm[2]) * 1.08)
        ax.margins(y=0.10)
        ax.grid(True, which="major", ls="--", lw=0.55, alpha=0.30)
        ax.set_xlabel(r"Normalized Representative Grid Spacing, $h_i / h_1$ [-]")
        ax.set_ylabel(f"{metric_name}{unit_suffix}")
        ax.set_title(
            title
            if title is not None
            else r"ASME V&V 20-2009 Grid Convergence & Discretization Uncertainty",
            pad=8.0,
        )
        ax.legend(loc=legend_loc, fontsize=7.9)

        return _finalize_and_save(fig, save_path, dpi)


@dataclass(frozen=True, slots=True)
class CaseOverlayTrace:
    """One engine case for :func:`plot_case_overlay`.

    Attributes
    ----------
    label : str
        Legend label (case name).
    theta_deg : NDArray[np.float64]
        Crank angle $\theta$ [deg ATDC].
    pressure_pa : NDArray[np.float64]
        Cylinder pressure $P(\theta)$ [Pa].
    hrr_result : HeatReleaseResult
        Heat-release analysis of the case.
    ca50_deg : float
        CA50 [deg ATDC], ``nan`` if not available.
    """

    label: str
    theta_deg: FloatArray
    pressure_pa: FloatArray
    hrr_result: HeatReleaseResult
    ca50_deg: float = float("nan")


def plot_case_overlay(
    traces: Sequence[CaseOverlayTrace],
    *,
    theta_limits_deg: tuple[float, float] = (-40.0, 90.0),
    title: str | None = None,
    save_path: str | Path | None = None,
    dpi: int = 300,
) -> Figure:
    """Overlay cylinder pressure and gross heat-release rate of several cases.

    Parameters
    ----------
    traces : Sequence[CaseOverlayTrace]
        Cases to overlay (at most five distinct colors; further cases reuse them dashed).
    theta_limits_deg : tuple[float, float], default=(-40, 90)
        Crank-angle window [deg ATDC].
    title : str | None, optional
        Figure title.
    save_path : str | Path | None, optional
        Output file path.
    dpi : int, default=300
        Export resolution.

    Returns
    -------
    matplotlib.figure.Figure
        Two-panel figure: pressure [bar] and gross heat-release rate [J/deg]; CA50 is
        marked on the heat-release panel.
    """
    if not traces:
        raise ValueError("traces must contain at least one case.")
    with matplotlib.rc_context(_SAE_IEEE_RCPARAMS):
        fig = Figure(figsize=(7.6, 6.2), dpi=dpi, constrained_layout=True)
        ax_p = fig.add_subplot(2, 1, 1)
        ax_q = fig.add_subplot(2, 1, 2, sharex=ax_p)
        for i, tr in enumerate(traces):
            color = _PALETTE[i % len(_PALETTE)]
            style = "-" if i < len(_PALETTE) else "--"
            ax_p.plot(tr.theta_deg, np.asarray(tr.pressure_pa) * 1.0e-5, color=color, ls=style, lw=1.6,
                      label=tr.label)
            ax_q.plot(tr.hrr_result.crank_angle_deg, tr.hrr_result.dq_gross_j_per_deg, color=color,
                      ls=style, lw=1.6, label=tr.label)
            if np.isfinite(tr.ca50_deg):
                ax_q.axvline(tr.ca50_deg, color=color, ls=":", lw=1.0)
        ax_p.set_ylabel("Cylinder pressure $P$ [bar]")
        ax_q.set_ylabel("Gross heat-release rate [J/deg]")
        ax_q.set_xlabel(r"Crank angle $\theta$ [deg ATDC]")
        ax_q.set_xlim(*theta_limits_deg)
        ax_p.legend(loc="upper right")
        ax_q.text(0.99, 0.95, "dotted: CA50", transform=ax_q.transAxes, ha="right", va="top",
                  fontsize=8.0, color="#555555")
        if title:
            ax_p.set_title(title)
        for ax in (ax_p, ax_q):
            ax.grid(True, lw=0.4, alpha=0.5)
        return _finalize_and_save(fig, save_path, dpi)


@dataclass(frozen=True, slots=True)
class SweepPlotSeries:
    """One configuration's spark-timing sweep for :func:`plot_sweep_overview`.

    Attributes
    ----------
    label : str
        Configuration name.
    ignition_timing_deg : NDArray[np.float64]
        Spark timing per sweep point [deg ATDC] (``nan`` if unknown).
    imep_pa : NDArray[np.float64]
        Gross IMEP per sweep point [Pa].
    ca50_deg : NDArray[np.float64]
        CA50 per sweep point [deg ATDC].
    efficiency : NDArray[np.float64]
        Gross indicated efficiency per sweep point [-] (``nan`` if unknown).
    mbt_deg : float
        Fitted MBT timing [deg ATDC], ``nan`` if not fitted.
    mbt_coefficients : tuple[float, float, float] | None
        Quadratic fit $(a, b, c)$ of IMEP [Pa] vs spark timing [deg].
    fit_range_deg : tuple[float, float] | None
        Spark-timing range of the fit [deg ATDC].
    """

    label: str
    ignition_timing_deg: FloatArray
    imep_pa: FloatArray
    ca50_deg: FloatArray
    efficiency: FloatArray
    mbt_deg: float = float("nan")
    mbt_coefficients: tuple[float, float, float] | None = None
    fit_range_deg: tuple[float, float] | None = None


def plot_sweep_overview(
    series: Sequence[SweepPlotSeries],
    *,
    ca50_target_deg: float | None = None,
    save_path: str | Path | None = None,
    dpi: int = 300,
) -> Figure:
    """Spark-timing sweeps: IMEP vs spark timing (with MBT fit) and efficiency vs CA50.

    Parameters
    ----------
    series : Sequence[SweepPlotSeries]
        One entry per configuration.
    ca50_target_deg : float | None
        Matched CA50 [deg ATDC], drawn as a vertical line on the second panel.
    save_path : str | Path | None
        Output file path.
    dpi : int, default=300
        Export resolution.

    Returns
    -------
    matplotlib.figure.Figure
        Panel (a): gross IMEP [bar] against spark timing, quadratic MBT fit dashed and
        MBT timing dotted. Panel (b): gross indicated efficiency [%] against CA50, or
        gross IMEP when the fuel mass is unknown.
    """
    if not series:
        raise ValueError("series must contain at least one configuration.")
    use_eta = all(np.all(np.isfinite(s.efficiency)) for s in series)
    with matplotlib.rc_context(_SAE_IEEE_RCPARAMS):
        fig = Figure(figsize=(7.6, 6.2), dpi=dpi, constrained_layout=True)
        ax_t = fig.add_subplot(2, 1, 1)
        ax_c = fig.add_subplot(2, 1, 2)
        for i, s in enumerate(series):
            color = _PALETTE[i % len(_PALETTE)]
            timing = np.asarray(s.ignition_timing_deg, dtype=np.float64)
            if np.all(np.isfinite(timing)):
                order = np.argsort(timing)
                ax_t.plot(timing[order], np.asarray(s.imep_pa)[order] * 1.0e-5, "o-", color=color, lw=1.2,
                          ms=4.0, label=s.label)
                if s.mbt_coefficients is not None and s.fit_range_deg is not None:
                    a, b, c = s.mbt_coefficients
                    x = np.linspace(s.fit_range_deg[0], s.fit_range_deg[1], 100)
                    ax_t.plot(x, (a + b * x + c * x**2) * 1.0e-5, "--", color=color, lw=1.0)
                if np.isfinite(s.mbt_deg):
                    ax_t.axvline(s.mbt_deg, color=color, ls=":", lw=1.0)
            ca50 = np.asarray(s.ca50_deg, dtype=np.float64)
            y = np.asarray(s.efficiency if use_eta else s.imep_pa, dtype=np.float64)
            y = y * (100.0 if use_eta else 1.0e-5)
            order = np.argsort(ca50)
            ax_c.plot(ca50[order], y[order], "o-", color=color, lw=1.2, ms=4.0, label=s.label)
        if ca50_target_deg is not None:
            ax_c.axvline(ca50_target_deg, color="#555555", ls=":", lw=1.0)
        ax_t.set_xlabel("Spark timing [deg ATDC]")
        ax_t.set_ylabel("Gross IMEP [bar]")
        if any(s.mbt_coefficients is not None for s in series):
            ax_t.text(0.01, 0.04, "dashed: quadratic fit; dotted: MBT", transform=ax_t.transAxes, ha="left",
                      va="bottom", fontsize=8.0, color="#555555")
        ax_c.set_xlabel("CA50 [deg ATDC]")
        ax_c.set_ylabel("Gross indicated efficiency [%]" if use_eta else "Gross IMEP [bar]")
        for ax in (ax_t, ax_c):
            ax.grid(True, lw=0.4, alpha=0.5)
            ax.legend(loc="best")
        return _finalize_and_save(fig, save_path, dpi)


def plot_pre_chamber(
    theta_deg: FloatArray,
    pre_chamber_pressure_pa: FloatArray,
    main_chamber_pressure_pa: FloatArray,
    transfer_rate_kg_per_s: FloatArray,
    dq_pc_j_per_deg: FloatArray,
    dq_mc_j_per_deg: FloatArray,
    *,
    jet_window_deg: tuple[float, float] | None = None,
    theta_limits_deg: tuple[float, float] = (-40.0, 60.0),
    title: str | None = None,
    save_path: str | Path | None = None,
    dpi: int = 300,
) -> Figure:
    """Three-panel pre-chamber diagnostic: pressures, pressure difference and mass flow, heat release.

    Parameters
    ----------
    theta_deg : NDArray[np.float64]
        Crank angle [deg ATDC].
    pre_chamber_pressure_pa, main_chamber_pressure_pa : NDArray[np.float64]
        Zone pressures [Pa].
    transfer_rate_kg_per_s : NDArray[np.float64]
        Orifice mass flow, positive from pre-chamber to main chamber [kg/s].
    dq_pc_j_per_deg, dq_mc_j_per_deg : NDArray[np.float64]
        Gross heat-release rates of the zones [J/deg].
    jet_window_deg : tuple[float, float] | None
        Jet start and end [deg ATDC], shaded when given.
    theta_limits_deg : tuple[float, float], default=(-40, 60)
        Crank-angle window [deg ATDC].
    title : str | None
        Figure title.
    save_path : str | Path | None
        Output file path.
    dpi : int, default=300
        Export resolution.
    """
    with matplotlib.rc_context(_SAE_IEEE_RCPARAMS):
        fig = Figure(figsize=(7.6, 8.0), dpi=dpi, constrained_layout=True)
        ax_p = fig.add_subplot(3, 1, 1)
        ax_d = fig.add_subplot(3, 1, 2, sharex=ax_p)
        ax_q = fig.add_subplot(3, 1, 3, sharex=ax_p)
        ax_p.plot(theta_deg, np.asarray(pre_chamber_pressure_pa) * 1e-5, color=_PALETTE[2], lw=1.6, label="pre-chamber")
        ax_p.plot(theta_deg, np.asarray(main_chamber_pressure_pa) * 1e-5, color=_PALETTE[0], lw=1.6, label="main chamber")
        ax_p.set_ylabel("Pressure [bar]")
        ax_p.legend(loc="upper right")
        dp = (np.asarray(pre_chamber_pressure_pa) - np.asarray(main_chamber_pressure_pa)) * 1e-5
        ax_d.plot(theta_deg, dp, color=_PALETTE[2], lw=1.6, label=r"$\Delta p = p_{pc} - p_{mc}$")
        ax_d.axhline(0.0, color="#555555", lw=0.8)
        ax_d.set_ylabel(r"$\Delta p$ [bar]")
        ax_m = ax_d.twinx()
        ax_m.plot(theta_deg, np.asarray(transfer_rate_kg_per_s) * 1e3, color=_PALETTE[3], lw=1.2, ls="--",
                  label="orifice mass flow")
        ax_m.set_ylabel(r"Mass flow pc $\to$ mc [g/s]")
        # Align the zero lines of both axes.
        d_lo, d_hi = ax_d.get_ylim()
        m_lo, m_hi = ax_m.get_ylim()
        if d_hi > 0.0 and m_hi > 0.0:
            f = max(-d_lo / d_hi, -m_lo / m_hi, 0.0)
            ax_d.set_ylim(-f * d_hi, d_hi)
            ax_m.set_ylim(-f * m_hi, m_hi)
        lines = ax_d.get_lines()[:1] + ax_m.get_lines()
        ax_d.legend(lines, [str(ln.get_label()) for ln in lines], loc="upper right")
        ax_q.plot(theta_deg, dq_pc_j_per_deg, color=_PALETTE[2], lw=1.6, label="pre-chamber")
        ax_q.plot(theta_deg, dq_mc_j_per_deg, color=_PALETTE[0], lw=1.6, label="main chamber")
        ax_q.set_ylabel("Gross heat-release rate [J/deg]")
        ax_q.set_xlabel(r"Crank angle $\theta$ [deg ATDC]")
        ax_q.legend(loc="upper right")
        ax_q.set_xlim(*theta_limits_deg)
        if jet_window_deg is not None and all(np.isfinite(jet_window_deg)):
            for ax in (ax_p, ax_d, ax_q):
                ax.axvspan(jet_window_deg[0], jet_window_deg[1], color="#DDAA33", alpha=0.12, lw=0)
        if title:
            ax_p.set_title(title)
        for ax in (ax_p, ax_d, ax_q):
            ax.grid(True, lw=0.4, alpha=0.5)
        return _finalize_and_save(fig, save_path, dpi)


def plot_cycles(
    theta_deg: FloatArray,
    pressure_pa: FloatArray,
    imep_pa: FloatArray,
    *,
    cycle_numbers: Sequence[int] | None = None,
    classification: Sequence[str] | None = None,
    convergence: tuple[FloatArray, FloatArray, float] | None = None,
    theta_limits_deg: tuple[float, float] | None = None,
    title: str | None = None,
    save_path: str | Path | None = None,
    dpi: int = 300,
) -> Figure:
    """All cycles with their mean, gross IMEP per cycle, and the convergence of its COV.

    Parameters
    ----------
    theta_deg : NDArray[np.float64]
        Crank angle [deg ATDC], shape ``(n_theta,)``.
    pressure_pa : NDArray[np.float64]
        Pressure of every cycle [Pa], shape ``(n_cycles, n_theta)``.
    imep_pa : NDArray[np.float64]
        Gross IMEP of every cycle [Pa] in recording order.
    cycle_numbers : Sequence[int] | None
        Numbers of the cycles; 1, 2, ... if not given.
    classification : Sequence[str] | None
        ``"normal"``, ``"partial_burn"``, or ``"misfire"`` per cycle.
    convergence : tuple | None
        Number of cycles, COV of the first cycles [-], and relative tolerance.
    theta_limits_deg : tuple[float, float] | None
        Crank-angle range of the pressure panel.
    title, save_path, dpi
        Figure title, output file, and resolution.
    """
    p = np.asarray(pressure_pa, dtype=np.float64) * 1.0e-6
    if p.ndim != 2 or p.shape != (len(imep_pa), len(theta_deg)):
        raise ValueError("pressure_pa must have one row per cycle and one column per crank angle.")
    classes = np.array(["normal"] * p.shape[0] if classification is None else list(classification))
    # Ordinary cycles recede; the mean and the abnormal cycles carry the information.
    styles = (("normal", "single cycles", "#A6A6A6", "o"), ("partial_burn", "partial burn", _PALETTE[1], "^"),
              ("misfire", "misfire", _PALETTE[2], "X"))
    with matplotlib.rc_context(_SAE_IEEE_RCPARAMS):
        rows = 2 if convergence is None else 3
        fig = Figure(figsize=(7.6, 3.0 * rows), dpi=dpi, constrained_layout=True)
        ax_p, ax_i = fig.add_subplot(rows, 1, 1), fig.add_subplot(rows, 1, 2)
        number = np.arange(1, p.shape[0] + 1) if cycle_numbers is None else np.asarray(cycle_numbers)
        for name, label, color, marker in styles:
            index = np.flatnonzero(classes == name)
            if index.size == 0:
                continue
            # Vector files stay small: many cycles are embedded as one image.
            lines = ax_p.plot(theta_deg, p[index].T, color=color, lw=0.5 if name == "normal" else 1.0,
                              alpha=0.6 if name == "normal" else 1.0, zorder=1 if name == "normal" else 3, rasterized=True)
            lines[0].set_label(label)
            ax_i.plot(number[index], np.asarray(imep_pa)[index] * 1.0e-5, marker, color=color, ms=4.0 if name == "normal" else 6.0,
                      ls="none", label=label, zorder=2 if name == "normal" else 3)
        ax_p.plot(theta_deg, p.mean(axis=0), color=_PALETTE[0], lw=1.6, label="mean cycle", zorder=4)
        ax_i.axhline(float(np.mean(imep_pa)) * 1.0e-5, color=_PALETTE[0], lw=1.2, label="mean", zorder=1)
        ax_p.set_xlabel("Crank angle [deg ATDC]")
        ax_p.set_ylabel("Cylinder pressure [MPa]")
        if theta_limits_deg is not None:
            ax_p.set_xlim(max(theta_limits_deg[0], float(theta_deg[0])), min(theta_limits_deg[1], float(theta_deg[-1])))
        ax_i.set_xlabel("Cycle number")
        ax_i.set_ylabel("Gross IMEP [bar]")
        axes = [ax_p, ax_i]
        if convergence is not None:
            n, cov, tolerance = convergence
            ax_c = fig.add_subplot(rows, 1, 3)
            final = float(cov[-1]) * 100.0
            ax_c.axhspan(final * (1.0 - tolerance), final * (1.0 + tolerance), color="#DDDDDD", lw=0.0,
                         label=f"±{tolerance * 100:g} % of the final value")
            ax_c.plot(n, np.asarray(cov) * 100.0, color=_PALETTE[0], lw=1.4, label="COV of the first N cycles")
            ax_c.set_xlabel("Number of cycles N")
            ax_c.set_ylabel("COV of gross IMEP [%]")
            axes.append(ax_c)
        if title:
            ax_p.set_title(title)
        for ax in axes:
            ax.grid(True, lw=0.4, alpha=0.5)
            ax.legend(loc="best")
        return _finalize_and_save(fig, save_path, dpi)


_REFINEMENT_STYLES: Final[dict[RefinementAxis, tuple[str, str]]] = {
    "space": (_PALETTE[0], "o"), "time": (_PALETTE[2], "s"), "space_time": (_PALETTE[0], "o"),
}


def plot_grid_study(
    study: GridStudy,
    *,
    columns: int = 3,
    title: str | None = None,
    save_path: str | Path | None = None,
    dpi: int = 300,
) -> Figure:
    """Every metric of a grid or time-step study over the cell size or time step of its runs.

    Each panel shows the runs, the fitted error model with its value for a vanishing size (open
    marker), and $\\pm U$ at the finest run. Triplets that oscillate or diverge have no model
    curve; a metric without an uncertainty has no bar, and its title says so.

    Parameters
    ----------
    study : GridStudy
        Result of :func:`combusta.grid_study.grid_study` with at least one evaluated metric.
    columns : int, default=3
        Panels per row.
    title, save_path, dpi
        Figure title, output file, and resolution.
    """
    if not study.results:
        raise ValueError("The study has no evaluated metric to plot.")
    rows = math.ceil(len(study.results) / columns)
    largest = max(float(s.size[-1]) for s in study.series)
    with matplotlib.rc_context({**_SAE_IEEE_RCPARAMS, "axes.titlesize": 9.0, "axes.labelsize": 9.0,
                                "xtick.labelsize": 8.5, "ytick.labelsize": 8.5}):
        fig = Figure(figsize=(3.1 * columns, 2.35 * rows + 0.6), dpi=dpi, constrained_layout=True)
        handles: dict[str, Any] = {}
        for number, result in enumerate(study.results, start=1):
            ax = fig.add_subplot(rows, columns, number)
            k = result.si_to_display
            for series, estimate in zip(study.series, result.estimates):
                color, marker = _REFINEMENT_STYLES[series.axis]
                x = np.linspace(0.0, float(series.size[-1]), 101, dtype=np.float64)
                curve = estimate.fitted(x)
                if curve is not None:
                    handles[f"error model, {series.label}"], = ax.plot(x, curve * k, color=color, lw=1.2, ls="--", zorder=2)
                    ax.plot([0.0], [float(curve[0]) * k], marker, mfc="white", mec=color, ms=5.5, zorder=3, clip_on=False)
                handles[f"runs, {series.label}"], = ax.plot(series.size, estimate.values * k, marker, color=color, ms=5.5,
                                                            ls="none", zorder=4)
            if result.uncertainty is not None:
                handles["± U of the finest run"] = ax.errorbar(
                    [1.0], [result.value * k], yerr=[result.uncertainty * k], fmt="none", ecolor="#555555", elinewidth=1.3,
                    capsize=3.5, zorder=1)
            unit = f" [{result.display_unit}]".replace(" ", "\u00a0")[1:] if result.display_unit else ""
            missing = "" if result.uncertainty is not None else "\n(no uncertainty)"
            ax.set_title(textwrap.fill(f"{result.label} {unit}", 38) + missing)
            ax.set_xlim(-0.04 * largest, 1.05 * largest)
            ax.margins(y=0.12)
            ax.ticklabel_format(axis="y", useOffset=False)
            ax.grid(True, lw=0.4, alpha=0.5)
            if number > len(study.results) - columns:
                ax.set_xlabel("Size relative to the finest run [-]")
        fig.legend(list(handles.values()), list(handles), loc="outside lower center", ncols=min(len(handles), 3))
        if title:
            fig.suptitle(title, fontsize=11.0)
        return _finalize_and_save(fig, save_path, dpi)


def plot_validation_sweep(
    sweep: ValidationSweep,
    *,
    columns: int = 3,
    title: str | None = None,
    save_path: str | Path | None = None,
    dpi: int = 300,
) -> Figure:
    """Comparison error of every metric over the varied quantity, with the interval of the model error.

    The bars are $E \\pm k\\,u_{val}$. Filled markers show a resolved model error ($|E| > k\\,u_{val}$), open markers
    an error within the uncertainty. The dashed line is the least-squares line of $E$, where it is defined.

    Parameters
    ----------
    sweep : ValidationSweep
        Result of :func:`combusta.validation_sweep.validation_sweep` with at least one metric.
    columns : int, default=3
        Panels per row.
    title, save_path, dpi
        Figure title, output file, and resolution.
    """
    if not sweep.metrics:
        raise ValueError("The sweep has no metric with a verdict to plot.")
    columns = min(columns, len(sweep.metrics))
    rows = math.ceil(len(sweep.metrics) / columns)
    axis = sweep.axis
    values = np.array([p.value for p in sweep.points]) * axis.si_to_display
    margin = 0.08 * float(np.ptp(values)) or 0.5
    with matplotlib.rc_context({**_SAE_IEEE_RCPARAMS, "axes.titlesize": 9.0, "axes.labelsize": 9.0,
                                "xtick.labelsize": 8.5, "ytick.labelsize": 8.5}):
        fig = Figure(figsize=(max(3.1 * columns, 4.6), 2.35 * rows + 0.6), dpi=dpi, constrained_layout=True)
        handles: dict[str, Any] = {}
        for number, m in enumerate(sweep.metrics, start=1):
            ax = fig.add_subplot(rows, columns, number)
            f, x, error = m.si_to_display, m.x * axis.si_to_display, m.errors
            ax.axhline(0.0, color="#555555", lw=0.8, zorder=1)
            half = np.array([sweep.coverage_factor * float(p.result.u_val) for p in m.points])
            handles["interval of the model error"] = ax.errorbar(
                x, error * f, yerr=half * f, fmt="none", ecolor=_PALETTE[0], elinewidth=1.3, capsize=3.5, zorder=2)
            resolved = np.array(m.resolved)
            for chosen, face, label in ((resolved, _PALETTE[0], "E, model error resolved"), (~resolved, "white", "E, within the uncertainty")):
                if np.any(chosen):
                    handles[label], = ax.plot(x[chosen], error[chosen] * f, "o", ms=5.5, mfc=face, mec=_PALETTE[0], ls="none", zorder=4)
            if math.isfinite(m.slope):
                ends = np.array([m.x.min(), m.x.max()])
                handles["least-squares line of E"], = ax.plot(
                    ends * axis.si_to_display, (m.mean_error + m.slope * (ends - m.x.mean())) * f, color=_PALETTE[1], lw=1.2, ls="--", zorder=3)
            unit = f" [{m.display_unit}]".replace(" ", "\u00a0")[1:] if m.display_unit else ""
            ax.set_title(textwrap.fill(f"{m.label} {unit}", 38))
            ax.set_xlim(values.min() - margin, values.max() + margin)
            ax.margins(y=0.12)
            ax.grid(True, lw=0.4, alpha=0.5)
            if (number - 1) % columns == 0:
                ax.set_ylabel("E = S − D")
            if number > len(sweep.metrics) - columns:
                ax.set_xlabel(axis.label + ("" if axis.unit == "-" else f" [{axis.unit}]"))
        fig.legend(list(handles.values()), list(handles), loc="outside lower center", ncols=2)
        if title:
            fig.suptitle(title, fontsize=11.0)
        return _finalize_and_save(fig, save_path, dpi)
