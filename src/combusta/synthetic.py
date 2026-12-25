"""Manufactured engine cycles for exercising an analysis pipeline before real data exist.

:func:`manufactured_cycle` integrates the closed-cycle single-zone pressure equation

$$\\frac{dP}{d\\theta} = \\frac{(\\gamma - 1)\\left(\\frac{dQ_g}{d\\theta} -
  \\frac{dQ_w}{d\\theta}\\right) - \\gamma P \\frac{dV}{d\\theta}}{V}$$

forward in crank angle, with $\\gamma(T, x_b)$ from the unburned and complete-combustion
mixtures of the fuel (:func:`combusta.thermo.fuels.blend_burned_unburned`), a Wiebe
burn law $x_b(\\theta)$, and an optional prescribed wall heat loss. Because the heat
release that produced the pressure trace is known exactly, the inverse analysis of
:mod:`combusta.compare` must recover it; this is code verification by the method of
manufactured solutions (Roache, 1998), not a model of a real engine.

:func:`write_case_directory` writes such a case as ``case.toml`` plus a trace CSV so that
the file readers, case loader, and report can be tested end to end. Every case produced
here has ``source = "synthetic"``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields, replace
import math
from pathlib import Path
import re
from typing import Final, Literal, TypeAlias

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import solve_ivp, trapezoid
from scipy.optimize import root_scalar

from combusta.case import CycleTrace, EngineCase, OperatingPoint
from combusta.casefile import TRAPPED_MASS_FROM_FLOWS
from combusta.exceptions import PhysicalBoundsError
from combusta.grid_study import Discretization
from combusta.multicycle import MultiCycleTrace, PeggingSettings
from combusta.prechamber import PreChamberGeometry, PreChamberWallLoss, transfer_rate
from combusta.thermo.fuels import FUEL_LIBRARY, Fuel, make_product_mixture, make_reactant_mixture
from combusta.thermo.heat_release import REFERENCE_TEMPERATURE_K
from combusta.thermo.heat_transfer import WallHeatTransfer
from combusta.thermo.kinematics import SliderCrankGeometry
from combusta.thermo.nasa_polynomials import NASAGasMixture, _ScalarNasa

FloatArray = NDArray[np.float64]

WIEBE_EFFICIENCY_A: float = 6.908
"""Wiebe efficiency parameter $a = -\\ln(0.001)$: 99.9 % burned at the end of combustion."""


@dataclass(frozen=True, slots=True)
class ManufacturedCycle:
    """A manufactured cycle and the exact heat release that produced it.

    Attributes
    ----------
    case : EngineCase
        Synthetic case (``source = "synthetic"``) with pressure, volume, temperature,
        and wall heat-loss traces.
    gross_heat_release_j_per_deg : NDArray[np.float64]
        Prescribed gross heat-release rate $dQ_g/d\\theta$ [J/deg].
    mass_fraction_burned : NDArray[np.float64]
        Prescribed $x_b(\\theta)$ [-], normalized to reach 1 at the end of combustion.
    total_heat_release_j : float
        $\\int dQ_g$ [J] = fuel mass times LHV times ``combustion_efficiency``.
    """

    case: EngineCase
    gross_heat_release_j_per_deg: FloatArray
    mass_fraction_burned: FloatArray
    total_heat_release_j: float


def _wiebe(theta: FloatArray, start: float, duration: float, m: float) -> FloatArray:
    u = np.clip((theta - start) / duration, 0.0, 1.0)
    return (1.0 - np.exp(-WIEBE_EFFICIENCY_A * u ** (m + 1.0))) / (1.0 - math.exp(-WIEBE_EFFICIENCY_A))


def manufactured_cycle(
    name: str,
    geometry: SliderCrankGeometry,
    fuel: Fuel,
    *,
    lambda_air: float,
    rpm: float,
    p_ivc_pa: float = 1.0e5,
    t_ivc_k: float = 330.0,
    combustion_start_deg: float = -15.0,
    combustion_duration_deg: float = 45.0,
    wiebe_form_factor: float = 2.0,
    combustion_efficiency: float = 1.0,
    wall_heat_loss_j: float = 0.0,
    wall_heat_transfer: WallHeatTransfer | None = None,
    wall_temperature_k: float | None = None,
    theta_range_deg: tuple[float, float] = (-180.0, 180.0),
    resolution_deg: float = 0.5,
    ignition_timing_deg: float | None = None,
    egr_mass_fraction: float | None = None,
    residual_mass_fraction: float | None = None,
    intake_humidity_kg_per_kg: float | None = None,
) -> ManufacturedCycle:
    """Integrate a single-zone cycle with a prescribed Wiebe heat release.

    The charge conserves energy, $d(mu)/d\\theta = -p\\,dV/d\\theta - dQ_{ht}/d\\theta$, with
    absolute internal energies of unburned and burned gas: the prescribed chemical heat
    release converts unburned into burned gas, and the pressure follows from the change
    of the gas constant and of the sensible energy as well (see
    :func:`combusta.thermo.heat_release.composition_change_factor`). The burned-gas
    property blend follows the normalized Wiebe function.

    Parameters
    ----------
    name : str
        Case name.
    geometry : SliderCrankGeometry
        Cylinder geometry.
    fuel : Fuel
        Fuel; the charge is fuel and air at ``lambda_air`` and the burned gas stated below.
    lambda_air : float
        Air-excess ratio $\\lambda$ [-].
    rpm : float
        Engine speed [rev/min] (only stored; the closed cycle does not depend on it).
    p_ivc_pa, t_ivc_k : float
        Pressure [Pa] and temperature [K] at the first crank angle.
    combustion_start_deg, combustion_duration_deg : float
        Wiebe start [deg ATDC] and duration [deg].
    wiebe_form_factor : float, default=2.0
        Wiebe form factor $m$.
    combustion_efficiency : float, default=1.0
        Fraction of the fuel energy released as heat. With 0 the cycle is motored: the charge
        stays unburned. The loss angle of such a cycle with a wall heat-loss correlation is the
        ``expected_loss_angle_deg`` of :func:`combusta.verify_tdc_phasing`.
    wall_heat_loss_j : float, default=0.0
        Total wall heat loss [J], released as a Gaussian centred 10 deg after the
        combustion start with a 25 deg standard deviation (a prescribed shape, not a
        heat-transfer model).
    wall_heat_transfer : WallHeatTransfer | None, optional
        Instead of ``wall_heat_loss_j``: lose heat by this correlation, evaluated with the
        state of the forward integration. Needs ``wall_temperature_k``. The Woschni
        reference state is the start of the cycle.
    wall_temperature_k : float | None, optional
        Wall temperature [K], stored in the operating point.
    theta_range_deg : tuple[float, float], default=(-180, 180)
        Closed-cycle crank-angle range [deg ATDC].
    resolution_deg : float, default=0.5
        Output sample spacing [deg].
    ignition_timing_deg : float | None, optional
        Spark timing [deg ATDC] stored in the operating point. It does not drive the
        burn law, which is set by ``combustion_start_deg`` and ``combustion_duration_deg``;
        a synthetic spark sweep chooses both consistently (e.g. a fixed delay).
    egr_mass_fraction, residual_mass_fraction, intake_humidity_kg_per_kg : float | None, optional
        Recirculated gas, residual gas, and intake humidity as in
        :class:`~combusta.case.OperatingPoint`.
    """
    if not 0.0 <= combustion_efficiency <= 1.0:
        raise PhysicalBoundsError("combustion_efficiency must lie in [0, 1].")
    if combustion_duration_deg <= 0.0 or resolution_deg <= 0.0 or wall_heat_loss_j < 0.0:
        raise PhysicalBoundsError("Duration and resolution must be > 0 and wall heat loss >= 0.")
    if wall_heat_transfer is not None:
        if wall_heat_loss_j > 0.0 or wall_temperature_k is None:
            raise ValueError("wall_heat_transfer needs wall_temperature_k and excludes wall_heat_loss_j.")
        if wall_heat_transfer.reference_angle_deg not in (None, theta_range_deg[0]):
            raise ValueError("The reference state of a manufactured cycle is its first crank angle.")
    theta = np.arange(theta_range_deg[0], theta_range_deg[1] + 0.5 * resolution_deg, resolution_deg)
    kin = geometry.evaluate(theta)
    op = OperatingPoint(
        rpm=rpm,
        fuel=fuel,
        lambda_air=lambda_air,
        intake_pressure_pa=p_ivc_pa,
        intake_temperature_k=t_ivc_k,
        ignition_timing_deg=ignition_timing_deg,
        wall_temperature_k=wall_temperature_k,
        egr_mass_fraction=egr_mass_fraction,
        residual_mass_fraction=residual_mass_fraction,
        intake_humidity_kg_per_kg=intake_humidity_kg_per_kg,
    )
    unburned, burned = op.unburned_mixture(), op.burned_mixture()
    mass = p_ivc_pa * float(kin.volume_m3[0]) / (unburned.specific_gas_constant * t_ivc_k)
    fuel_mass = mass * (1.0 - op.burned_gas_mass_fraction) / (
        1.0 + lambda_air * fuel.stoichiometric_afr * (1.0 + (intake_humidity_kg_per_kg or 0.0)))
    q_total = combustion_efficiency * fuel_mass * fuel.lhv_j_per_kg

    a, m = WIEBE_EFFICIENCY_A, wiebe_form_factor
    start, dur = combustion_start_deg, combustion_duration_deg
    norm = 1.0 - math.exp(-a)
    w_mu, w_sigma = start + 10.0, 25.0
    w_scale = wall_heat_loss_j / (w_sigma * math.sqrt(2.0 * math.pi))

    def x_b(th: float) -> float:
        if q_total == 0.0:
            return 0.0
        u = min(max((th - start) / dur, 0.0), 1.0)
        return (1.0 - math.exp(-a * u ** (m + 1.0))) / norm

    def dq_g(th: float) -> float:
        u = (th - start) / dur
        if u <= 0.0 or u >= 1.0:
            return 0.0
        return q_total * a * (m + 1.0) / dur * u**m * math.exp(-a * u ** (m + 1.0)) / norm

    correlation = None
    if wall_heat_transfer is not None and wall_temperature_k is not None:
        correlation = _ScalarWallLoss(wall_heat_transfer, geometry, rpm=rpm, wall_temperature_k=wall_temperature_k,
                                      p_ref_pa=p_ivc_pa, v_ref_m3=float(kin.volume_m3[0]), t_ref_k=t_ivc_k)

    def dq_w(th: float, p: float, v: float, t: float) -> float:
        if correlation is not None:
            return correlation(p, v, t)
        return w_scale * math.exp(-0.5 * ((th - w_mu) / w_sigma) ** 2)

    r_u, r_b = unburned.specific_gas_constant, burned.specific_gas_constant
    # Plain-float evaluation of the same blend as blend_burned_unburned (cp and R mixed
    # linearly in x_b); see the note in manufactured_pre_chamber_cycle.
    gas_u, gas_b = _ScalarNasa(unburned), _ScalarNasa(burned)
    crank = _ScalarSliderCrank(geometry)
    dh_ref = gas_u.enthalpy(REFERENCE_TEMPERATURE_K) - gas_b.enthalpy(REFERENCE_TEMPERATURE_K)

    def rhs(th: float, y: FloatArray) -> list[float]:
        v, dv = crank(th)
        xb = x_b(th)
        r_mix = (1.0 - xb) * r_u + xb * r_b
        t = float(y[0]) * v / (mass * r_mix)
        cp = (1.0 - xb) * gas_u.cp(t) + xb * gas_b.cp(t)
        cv = cp - r_mix
        g = cp / cv
        # Energy-conserving charge: the prescribed chemical heat release dQ_ch changes
        # the composition, dx = dQ_ch / (m dh_ref); the pressure responds through
        # D = u_u - u_b + c_v T (R_b - R_u) / R (see composition_change_factor).
        d = (gas_u.enthalpy(t) - r_u * t) - (gas_b.enthalpy(t) - r_b * t) + cv * t * (r_b - r_u) / r_mix
        return [((g - 1.0) * (dq_g(th) * d / dh_ref - dq_w(th, float(y[0]), v, t)) - g * float(y[0]) * dv) / v]

    sol = solve_ivp(
        rhs, (float(theta[0]), float(theta[-1])), [p_ivc_pa], t_eval=theta,
        rtol=1e-10, atol=1e-6, max_step=ODE_MAX_STEP_DEG, first_step=ODE_FIRST_STEP_DEG,
    )
    if not sol.success:  # pragma: no cover - integration of a smooth problem
        raise RuntimeError(f"Forward integration failed: {sol.message}")
    pressure = np.asarray(sol.y[0], dtype=np.float64)
    xb_arr = _wiebe(theta, start, dur, m) if q_total > 0.0 else np.zeros_like(theta)
    r_arr = (1.0 - xb_arr) * r_u + xb_arr * r_b
    temperature = pressure * kin.volume_m3 / (mass * r_arr)
    dqg = np.array([dq_g(float(th)) for th in theta])
    dqw = np.array([dq_w(float(th), float(p), float(v), float(t))
                    for th, p, v, t in zip(theta, pressure, kin.volume_m3, temperature)])

    case = EngineCase(
        name=name,
        geometry=geometry,
        operating_point=replace(op, fuel_mass_per_cycle_kg=fuel_mass, trapped_mass_kg=mass),
        trace=CycleTrace(
            crank_angle_deg=theta,
            pressure_pa=pressure,
            volume_m3=kin.volume_m3,
            temperature_k=temperature,
            wall_heat_loss_j_per_deg=dqw,
        ),
        source="synthetic",
        metadata={
            "generator": "combusta.synthetic.manufactured_cycle",
            "wiebe": f"start={start:g} deg, duration={dur:g} deg, m={m:g}, a={a:g}",
        },
    )
    return ManufacturedCycle(case=case, gross_heat_release_j_per_deg=dqg,
                             mass_fraction_burned=xb_arr, total_heat_release_j=q_total)


def _toml_value(value: object) -> str:
    if isinstance(value, str):
        return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'
    if isinstance(value, float):
        return repr(value)
    return str(value)


def _fuel_toml(fuel: Fuel) -> str:
    """TOML value of a fuel: its library name, or an inline table with its fields or components."""
    if FUEL_LIBRARY.get(fuel.name) == fuel:
        return _toml_value(fuel.name)
    if fuel.components:
        parts = ", ".join(f"{{ fuel = {_fuel_toml(f)}, share = {x!r} }}" for f, x in fuel.components)
        return f'{{ name = {_toml_value(fuel.name)}, basis = "mole", components = [{parts}] }}'
    values = ((f.name, getattr(fuel, f.name)) for f in fields(fuel) if f.name != "components")
    return "{ " + ", ".join(f"{k} = {_toml_value(v)}" for k, v in values if v is not None) + " }"


def wall_heat_transfer_table(model: WallHeatTransfer) -> list[str]:
    """Lines of the ``[wall_heat_transfer]`` table of a case file."""
    settings = ((f.name, getattr(model, f.name)) for f in fields(model))
    return ["[wall_heat_transfer]"] + [f"{k} = {_toml_value(v)}" for k, v in settings if v is not None]


def uncertainty_table(uncertainty: Mapping[str, float]) -> list[str]:
    """Lines of the ``[uncertainty]`` table of a case file, with all digits."""
    return ["[uncertainty]"] + [f"{k if re.fullmatch('[A-Za-z0-9_-]+', k) else _toml_value(k)} = {float(v)!r}"
                                for k, v in uncertainty.items()]


def write_case_directory(
    case: EngineCase,
    directory: str | Path,
    *,
    trace_format: Literal["forte_thermo", "csv"] = "forte_thermo",
    fuel_key: str | None = None,
    wall_heat_loss_sign: float = 1.0,
    uncertainty: dict[str, float] | None = None,
    configuration: str | None = None,
    cycles: MultiCycleTrace | None = None,
    cycle_layout: Literal["columns", "rows"] = "columns",
    pegging: PeggingSettings | None = None,
    discretization: Discretization | None = None,
    validation_point: str | None = None,
) -> Path:
    """Write ``case.toml`` and a trace CSV for a case; return the case-file path.

    ``trace_format="forte_thermo"`` writes a ``thermo.csv`` with inline units (MPa,
    cm^3, K, J/deg); ``"csv"`` writes ``trace.csv`` with a unit row (bar, no volume or
    temperature), as a test-bench export would. The wall heat-loss column is written
    multiplied by ``wall_heat_loss_sign`` and the case file declares the same sign, so
    loading restores the Combusta convention.

    Geometry, operating point, scalars, and emissions are written completely, so loading
    returns the same values.

    Parameters
    ----------
    case : EngineCase
        Case to write. A fuel that is not in ``FUEL_LIBRARY`` is written as a table.
    directory : str | Path
        Target directory (created if needed).
    fuel_key : str | None
        Fuel name to write instead of the fuel of the case.
    configuration : str | None
        Configuration name for grouping sweep cases.
    cycles : MultiCycleTrace | None
        Write these cycles instead of the trace of ``case``, as ``cycles.csv`` [bar] in the
        format ``"csv_cycles"``; the volume, temperature, and wall heat loss are left out.
    cycle_layout : {"columns", "rows"}, default="columns"
        One pressure column per cycle, or a cycle-number column.
    pegging : PeggingSettings | None
        ``[pegging]`` table for ``cycles``; needed with them.
    discretization : Discretization | None
        ``[discretization]`` table.
    validation_point : str | None
        Operating point for ``combusta validate-sweep``.
    """
    if (cycles is None) != (pegging is None):
        raise ValueError("cycles and pegging must be given together.")
    if wall_heat_loss_sign not in (1.0, -1.0):
        raise ValueError("wall_heat_loss_sign must be +1.0 or -1.0.")
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    tr = case.trace
    trace_table: dict[str, object] = {"format": trace_format, "wall_heat_loss_sign": wall_heat_loss_sign}
    if cycles is not None:
        trace_table = {"format": "csv_cycles"}
        trace_name = "cycles.csv"
        theta, bar = cycles.crank_angle_deg, cycles.pressure_pa * 1e-5
        if cycle_layout == "columns":
            lines = [",".join(["Crank Angle [deg]", *(f"Cycle {n} [bar]" for n in cycles.cycle_numbers)])]
            data = [theta, *bar]
        elif cycle_layout == "rows":
            lines = ["Cycle,Crank Angle [deg],Pressure [bar]"]
            data = [np.repeat(cycles.cycle_numbers, theta.size), np.tile(theta, cycles.n_cycles), bar.ravel()]
        else:
            raise ValueError(f"Unknown cycle_layout {cycle_layout!r}.")
    elif trace_format == "forte_thermo":
        if tr.volume_m3 is None:
            raise ValueError("forte_thermo format needs a volume trace.")
        cols = ["Crank Angle [deg]", "Pressure [MPa]", "Volume [cm^3]"]
        data = [tr.crank_angle_deg, tr.pressure_pa * 1e-6, tr.volume_m3 * 1e6]
        if tr.temperature_k is not None:
            cols.append("Temperature [K]")
            data.append(tr.temperature_k)
        if tr.wall_heat_loss_j_per_deg is not None:
            cols.append("Wall Heat Loss [J/deg]")
            data.append(wall_heat_loss_sign * tr.wall_heat_loss_j_per_deg)
        trace_name = "thermo.csv"
        lines = [",".join(cols)]
    elif trace_format == "csv":
        cols = ["Crank Angle", "Cylinder Pressure"]
        units = ["deg", "bar"]
        data = [tr.crank_angle_deg, tr.pressure_pa * 1e-5]
        if tr.wall_heat_loss_j_per_deg is not None:
            cols.append("Wall Heat Loss")
            units.append("J/deg")
            data.append(wall_heat_loss_sign * tr.wall_heat_loss_j_per_deg)
        trace_name = "trace.csv"
        lines = [",".join(cols), ",".join(units)]
    else:
        raise ValueError(f"Unknown trace_format {trace_format!r}.")
    matrix = np.column_stack(data)
    lines += [",".join(f"{v:.12g}" for v in row) for row in matrix]
    (out / trace_name).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    geo, op = case.geometry, case.operating_point
    toml = [
        f"name = {_toml_value(case.name)}",
        f"source = {_toml_value(case.source)}",
        *([f"configuration = {_toml_value(configuration)}"] if configuration else []),
        *([f"validation_point = {_toml_value(validation_point)}"] if validation_point else []),
        "",
        "[geometry]",
        *(f"{f.name} = {float(getattr(geo, f.name))!r}" for f in fields(geo)),
        "",
        "[operating_point]",
        f"rpm = {float(op.rpm)!r}",
        f"fuel = {_toml_value(fuel_key) if fuel_key else _fuel_toml(op.fuel)}",
    ]
    for key in ("lambda_air", "fuel_mass_per_cycle_kg", "trapped_mass_kg", "ignition_timing_deg",
                "intake_pressure_pa", "intake_temperature_k", "wall_temperature_k", "intake_valve_closing_deg",
                "exhaust_valve_opening_deg", "egr_mass_fraction", "residual_mass_fraction",
                "intake_humidity_kg_per_kg"):
        value = getattr(op, key)
        if key == "trapped_mass_kg" and op.trapped_mass_flow_ratio == 1.0:
            toml.append(f'{key} = "{TRAPPED_MASS_FROM_FLOWS}"')
        elif value is not None:
            toml.append(f"{key} = {float(value)!r}")
    if op.direct_injection is not None:
        toml += ["", "[operating_point.direct_injection]"]
        toml += [f"{f.name} = {list(v) if isinstance(v, tuple) else repr(float(v))}" for f in fields(op.direct_injection)
                 if (v := getattr(op.direct_injection, f.name)) is not None]
    toml += [
        "",
        "[trace]",
        f"file = {_toml_value(trace_name)}",
        *(f"{k} = {_toml_value(v)}" for k, v in trace_table.items()),
    ]
    if pegging is not None:
        toml += ["", "[pegging]", f"method = {_toml_value(pegging.method)}"]
        toml += [f"{k} = {list(v) if isinstance(v, tuple) else _toml_value(v)}" for k, v in pegging.settings().items()]
    if case.wall_heat_transfer is not None:
        toml += ["", *wall_heat_transfer_table(case.wall_heat_transfer)]
    if case.scalars:
        toml += ["", "[scalars]"] + [f"{_toml_value(k)} = {float(v)!r}" for k, v in case.scalars.items()]
    if case.emissions_kg_per_cycle:
        toml += ["", "[emissions_kg_per_cycle]"]
        toml += [f"{_toml_value(k)} = {float(v)!r}" for k, v in case.emissions_kg_per_cycle.items()]
    if uncertainty:
        toml += ["", *uncertainty_table(uncertainty)]
    if discretization is not None:
        stated = ((f.name, getattr(discretization, f.name)) for f in fields(discretization))
        toml += ["", "[discretization]"] + [f"{k} = {float(v)!r}" for k, v in stated if v is not None]
    if case.metadata:
        toml += ["", "[metadata]"] + [f"{_toml_value(k)} = {_toml_value(v)}" for k, v in case.metadata.items()]
    path = out / "case.toml"
    path.write_text("\n".join(toml) + "\n", encoding="utf-8", newline="\n")
    return path


@dataclass(frozen=True, slots=True)
class ManufacturedPreChamberCycle:
    """A manufactured two-volume pre-chamber cycle with its exact heat release.

    All arrays share ``crank_angle_deg``. Heat-release rates are those prescribed in
    the forward integration [J/deg]; ``transfer_rate_kg_per_deg`` is the orifice mass
    transfer from pre-chamber to main chamber [kg/deg]. The burned mass fractions are
    ``None`` for a frozen-composition cycle, and the wall losses [J/deg] for an adiabatic volume.
    """

    crank_angle_deg: FloatArray
    pre_chamber_pressure_pa: FloatArray
    main_chamber_pressure_pa: FloatArray
    main_chamber_volume_m3: FloatArray
    main_chamber_dv_dtheta_m3_per_deg: FloatArray
    pre_chamber_mass_kg: FloatArray
    main_chamber_mass_kg: FloatArray
    pre_chamber_temperature_k: FloatArray
    main_chamber_temperature_k: FloatArray
    transfer_rate_kg_per_deg: FloatArray
    dq_pc_j_per_deg: FloatArray
    dq_mc_j_per_deg: FloatArray
    q_pc_total_j: float
    q_mc_total_j: float
    trapped_mass_kg: float
    rpm: float
    pre_chamber_burned_fraction: FloatArray | None = None
    main_chamber_burned_fraction: FloatArray | None = None
    pre_chamber_wall_loss_j_per_deg: FloatArray | None = None
    main_chamber_wall_loss_j_per_deg: FloatArray | None = None


ODE_FIRST_STEP_DEG: Final[float] = 0.01
"""First step of the forward integrations [deg].

SciPy estimates the first step from the size of the derivative, without regard to
``max_step``. Near BDC the pressure derivative almost vanishes, so with some pin
offsets the trial point of that estimate lay far ahead in the cycle and outside the
temperature range of the gas properties. The error control adapts the later steps.
"""

ODE_MAX_STEP_DEG: Final[float] = 1.0
"""Largest step of the forward integrations [deg].

It only keeps the integrator from stepping over the start of a heat release; the error
control sets the accuracy. Against rtol = 1e-12 references the pressures agree within 4e-9
(single zone) and 5e-8 (two volumes), as with the former limits of 0.1 and 0.05 deg, which
needed 2 to 8 times as many evaluations.
"""


PRE_CHAMBER_ODE_METHOD: Final = "RK45"
"""Integrator of the manufactured pre-chamber cycles.

The orifice flow grows with $\\sqrt{|\\Delta p|}$ near equal pressures, so the
right-hand side is not Lipschitz at $\\Delta p = 0$, and the pressures of the two
volumes stay close for most of the cycle. The implicit LSODA integrator then
occasionally collapses its step: a relative change of the initial pressure of 1e-12
raised its cost from about 2.4e4 to 2.5e6 right-hand-side evaluations (0.2 s to 20 s,
several minutes on CI). The explicit RK45 needs no Jacobian, costs at most about 3e4
evaluations under the same perturbations, and agrees with an rtol = 1e-12 DOP853
solution to 4e-8 in both pressures (LSODA: 1.7e-7).
"""


class _ScalarWallLoss:
    """Plain-float Woschni or Hohenberg loss rate [J/deg] (same formulas as WallHeatTransfer.loss_rate)."""

    def __init__(self, model: WallHeatTransfer, geometry: SliderCrankGeometry, *, rpm: float,
                 wall_temperature_k: float, p_ref_pa: float, v_ref_m3: float, t_ref_k: float) -> None:
        self.model, self.rpm, self.t_wall = model, rpm, wall_temperature_k
        self.bore = geometry.bore_m
        self.a_p = geometry.piston_area_m2
        self.crown = 2.0 * geometry.crown_area_multiplier * self.a_p
        self.v_d = geometry.displaced_volume_m3
        self.s_p = geometry.stroke_m * rpm / 30.0
        self.p_ref, self.v_ref, self.t_ref = p_ref_pa, v_ref_m3, t_ref_k

    def __call__(self, p: float, v: float, t: float) -> float:
        p_bar = p * 1.0e-5
        if self.model.motored_exponent is None:
            h = 130.0 * v**-0.06 * p_bar**0.8 * t**-0.4 * (self.s_p + 1.4) ** 0.8
        else:
            motored = self.p_ref * (self.v_ref / v) ** self.model.motored_exponent
            w = (2.28 * self.s_p + 0.308 * self.model.swirl_velocity_m_s
                 + 3.24e-3 * self.v_d * self.t_ref / (self.p_ref * self.v_ref) * max(p - motored, 0.0))
            h = 130.0 * self.bore**-0.2 * p_bar**0.8 * t**-0.53 * w**0.8
        area = self.crown + math.pi * self.bore * v / self.a_p
        return self.model.multiplier * h * area * (t - self.t_wall) / (6.0 * self.rpm)


_PreWallLoss: TypeAlias = Callable[[float, float], float]
"""Pre-chamber wall loss [J/deg] from pressure and temperature."""

_MainWallLoss: TypeAlias = Callable[[float, float, float], float]
"""Main-chamber wall loss [J/deg] from pressure, volume, and temperature."""


def _no_loss(p: float, v: float, t: float) -> float:  # noqa: ARG001
    """Adiabatic main chamber."""
    return 0.0


class _ScalarSliderCrank:
    """Plain-float offset slider-crank volume and dV/dtheta (same formulas as SliderCrankGeometry.evaluate)."""

    def __init__(self, geometry: SliderCrankGeometry) -> None:
        self.a = 0.5 * geometry.stroke_m
        self.l_rod = geometry.conrod_m
        self.e = geometry.pin_offset_m
        self.a_p = geometry.piston_area_m2
        self.v_c = geometry.clearance_volume_m3
        self.y_max = math.sqrt((self.l_rod + self.a) ** 2 - self.e**2)
        self.theta0_deg = geometry.tdc_crank_offset_deg

    def __call__(self, theta_deg: float) -> tuple[float, float]:
        th = math.radians(theta_deg + self.theta0_deg)
        sin_t, cos_t = math.sin(th), math.cos(th)
        lateral = self.a * sin_t - self.e
        rod = math.sqrt(self.l_rod**2 - lateral**2)
        s = self.y_max - self.a * cos_t - rod
        ds = self.a * sin_t + self.a * cos_t * lateral / rod
        return self.v_c + self.a_p * s, self.a_p * ds * (math.pi / 180.0)


def manufactured_pre_chamber_cycle(
    geometry: SliderCrankGeometry,
    pre_chamber: PreChamberGeometry,
    fuel: Fuel,
    *,
    lambda_air: float,
    rpm: float,
    p_ivc_pa: float = 1.0e5,
    t_ivc_k: float = 330.0,
    pc_energy_fraction: float | None = None,
    pc_start_deg: float = -18.0,
    pc_duration_deg: float = 15.0,
    mc_start_deg: float = -8.0,
    mc_duration_deg: float = 30.0,
    theta_range_deg: tuple[float, float] = (-180.0, 180.0),
    resolution_deg: float = 0.25,
    composition: Literal["frozen", "burned_unburned"] = "frozen",
    combustion_efficiency: float = 1.0,
    burned_gas_mass_fraction: float = 0.0,
    wall_heat_transfer: WallHeatTransfer | None = None,
    wall_temperature_k: float | None = None,
    pre_chamber_wall_loss: PreChamberWallLoss | None = None,
) -> ManufacturedPreChamberCycle:
    """Integrate a two-volume cycle with prescribed Wiebe heat release in each volume.

    The geometry describes the main chamber; the pre-chamber volume is added to it.
    With ``composition="frozen"`` both volumes use the unburned-charge gas model of
    ``fuel`` at ``lambda_air`` (the frozen model of
    :func:`combusta.prechamber.analyze_pre_chamber` without ``burned_mixture``). With
    ``"burned_unburned"`` each volume is a mixture of that charge and its
    complete-combustion products: the prescribed rate is the chemical heat release
    $dQ_{ch} = m\\,\\Delta h_c\\,d\\xi$, the burned mass of each volume changes by
    combustion and by the burned gas the flow carries, and the pressures follow from
    $m D\\,dy = L$ (see :mod:`combusta.prechamber`). The volumes exchange mass through
    the orifice model of :mod:`combusta.prechamber`. A fraction
    ``pc_energy_fraction`` of the fuel energy is released in the pre-chamber; by default
    the pre-chamber share of the charge at top dead centre for a uniform temperature,
    V_pc / (V_pc + V_c), with V_c the main-chamber clearance volume. The total heat
    release is ``combustion_efficiency`` times the fuel energy $m_f Q_{LHV}$. With
    burned/unburned composition a volume can only burn the unburned charge it holds:
    the pre-chamber loses charge through the jet while it burns, so its share must lie
    well below the default, and the efficiency below 1. The result is a manufactured
    solution for code verification, not a model of a real engine. Both volumes start with the
    share ``burned_gas_mass_fraction`` of recirculated and residual gas in their charge.

    ``wall_heat_transfer`` with ``wall_temperature_k`` adds the wall heat loss of the main chamber,
    with the start of the trace as reference state of the Woschni correlation, and
    ``pre_chamber_wall_loss`` that of the pre-chamber. The size of the latter is relative to a heat
    release that is prescribed here, so the cycle is integrated repeatedly until it fits.

    Raises
    ------
    PhysicalBoundsError
        With burned/unburned composition, when the prescribed heat release would burn
        more than a volume contains (burned fraction above 1).
    """
    if pc_energy_fraction is None:
        v_c = geometry.displaced_volume_m3 / (geometry.compression_ratio - 1.0)
        pc_energy_fraction = pre_chamber.volume_m3 / (pre_chamber.volume_m3 + v_c)
    if not 0.0 < pc_energy_fraction < 1.0:
        raise PhysicalBoundsError("pc_energy_fraction must lie in (0, 1).")
    if not 0.0 < combustion_efficiency <= 1.0:
        raise PhysicalBoundsError("combustion_efficiency must lie in (0, 1].")
    if (wall_heat_transfer is None) != (wall_temperature_k is None):
        raise ValueError("wall_heat_transfer and wall_temperature_k belong together.")
    if wall_heat_transfer is not None and wall_heat_transfer.reference_angle_deg not in (None, theta_range_deg[0]):
        raise ValueError("The reference state of a manufactured cycle is its first crank angle.")
    theta = np.arange(theta_range_deg[0], theta_range_deg[1] + 0.5 * resolution_deg, resolution_deg)
    kin = geometry.evaluate(theta)
    mix = make_reactant_mixture(fuel, lambda_air, burned_gas_mass_fraction=burned_gas_mass_fraction)
    r = mix.specific_gas_constant
    v_pc = pre_chamber.volume_m3
    m_total = p_ivc_pa * (float(kin.volume_m3[0]) + v_pc) / (r * t_ivc_k)
    m_pc0 = p_ivc_pa * v_pc / (r * t_ivc_k)
    fuel_mass = m_total * (1.0 - burned_gas_mass_fraction) / (1.0 + lambda_air * fuel.stoichiometric_afr)
    q_total = combustion_efficiency * fuel_mass * fuel.lhv_j_per_kg
    q_pc, q_mc = pc_energy_fraction * q_total, (1.0 - pc_energy_fraction) * q_total
    a = WIEBE_EFFICIENCY_A
    norm = 1.0 - math.exp(-a)

    def wiebe_rate(th: float, start: float, dur: float, total: float) -> float:
        u = (th - start) / dur
        if u <= 0.0 or u >= 1.0:
            return 0.0
        return total * a * 3.0 / dur * u**2 * math.exp(-a * u**3) / norm

    # The right-hand side is evaluated tens of thousands of times by the stiff integrator,
    # so it uses plain-float arithmetic: the NASA polynomials and the slider-crank volume
    # are evaluated directly instead of through the array-based APIs. The expressions are
    # the same as in combusta.thermo and combusta.prechamber; the inverse analysis uses
    # those vectorized implementations, so the test also cross-checks the two.
    gas = _ScalarNasa(mix)
    crank = _ScalarSliderCrank(geometry)
    area_cd = pre_chamber.discharge_coefficient * pre_chamber.flow_area_m2

    main_loss: _MainWallLoss = _no_loss
    if wall_heat_transfer is not None and wall_temperature_k is not None:
        main_loss = _ScalarWallLoss(wall_heat_transfer, geometry, rpm=rpm, wall_temperature_k=wall_temperature_k,
                                    p_ref_pa=p_ivc_pa, v_ref_m3=float(kin.volume_m3[0]), t_ref_k=t_ivc_k)
    burns = ((pc_start_deg, pc_duration_deg, q_pc), (mc_start_deg, mc_duration_deg, q_mc))
    if composition not in ("frozen", "burned_unburned"):
        raise ValueError('composition must be "frozen" or "burned_unburned".')

    def with_losses(cycle: ManufacturedPreChamberCycle, pc_loss: _PreWallLoss) -> ManufacturedPreChamberCycle:
        """The cycle with its wall losses on the crank-angle grid."""
        main = pre = None
        if wall_heat_transfer is not None:
            main = np.array([main_loss(float(p), float(v), float(t)) for p, v, t in zip(
                cycle.main_chamber_pressure_pa, cycle.main_chamber_volume_m3, cycle.main_chamber_temperature_k)])
        if pre_chamber_wall_loss is not None:
            pre = np.array([pc_loss(float(p), float(t)) for p, t in zip(
                cycle.pre_chamber_pressure_pa, cycle.pre_chamber_temperature_k)])
        return replace(cycle, main_chamber_wall_loss_j_per_deg=main, pre_chamber_wall_loss_j_per_deg=pre)

    def integrate(coefficient: float) -> ManufacturedPreChamberCycle:
        """The cycle with the pre-chamber loss ``coefficient * p**0.8 * T**-0.53 * (T - T_w)``."""
        t_wall_pc = 0.0 if pre_chamber_wall_loss is None else pre_chamber_wall_loss.wall_temperature_k

        def pc_loss(p: float, t: float) -> float:
            return coefficient * p**0.8 * t**-0.53 * (t - t_wall_pc)

        if composition == "burned_unburned":
            cycle = _blended_pre_chamber_cycle(
                theta, kin.volume_m3, kin.dv_dtheta_m3_per_deg, crank, pre_chamber,
                gas, _ScalarNasa(make_product_mixture(fuel, lambda_air)), rpm,
                p_ivc_pa, m_total, m_pc0, wiebe_rate, burns, pc_loss, main_loss)
        else:
            cycle = frozen_cycle(pc_loss)
        return with_losses(cycle, pc_loss)

    def rhs(th: float, y: FloatArray, pc_loss: _PreWallLoss) -> list[float]:
        p_pc, p_mc, m_pc = float(y[0]), float(y[1]), float(y[2])
        v_mc, dv = crank(th)
        t_pc = p_pc * v_pc / (m_pc * r)
        t_mc = p_mc * v_mc / ((m_total - m_pc) * r)
        if p_pc >= p_mc:
            p_up, p_dn, t_up, sign = p_pc, p_mc, t_pc, 1.0
        else:
            p_up, p_dn, t_up, sign = p_mc, p_pc, t_mc, -1.0
        g_up = gas.gamma(t_up)
        ratio = max(p_dn / p_up, (2.0 / (g_up + 1.0)) ** (g_up / (g_up - 1.0)))
        flow = ratio ** (1.0 / g_up) * math.sqrt(max(2.0 * g_up / (g_up - 1.0) * (1.0 - ratio ** ((g_up - 1.0) / g_up)), 0.0))
        x = sign * area_cd * p_up / math.sqrt(r * t_up) * flow / (6.0 * rpm)
        h_flow = gas.enthalpy(t_pc if x >= 0.0 else t_mc)
        g_pc, g_mc = gas.gamma(t_pc), gas.gamma(t_mc)
        b_pc = gas.enthalpy(t_pc) - r * t_pc - gas.cv(t_pc) * t_pc - h_flow
        b_mc = gas.enthalpy(t_mc) - r * t_mc - gas.cv(t_mc) * t_mc - h_flow
        dq_pc = wiebe_rate(th, pc_start_deg, pc_duration_deg, q_pc) - pc_loss(p_pc, t_pc)
        dq_mc = wiebe_rate(th, mc_start_deg, mc_duration_deg, q_mc) - main_loss(p_mc, v_mc, t_mc)
        dp_pc = (g_pc - 1.0) / v_pc * (dq_pc - b_pc * (-x))
        dp_mc = (g_mc - 1.0) / v_mc * (dq_mc - g_mc / (g_mc - 1.0) * p_mc * dv - b_mc * x)
        return [dp_pc, dp_mc, -x]

    def frozen_cycle(pc_loss: _PreWallLoss) -> ManufacturedPreChamberCycle:
        sol = solve_ivp(rhs, (float(theta[0]), float(theta[-1])), [p_ivc_pa, p_ivc_pa, m_pc0],
                        t_eval=theta, args=(pc_loss,), method=PRE_CHAMBER_ODE_METHOD, rtol=1e-10, atol=[1e-4, 1e-4, 1e-15],
                        max_step=ODE_MAX_STEP_DEG, first_step=ODE_FIRST_STEP_DEG)
        if not sol.success:  # pragma: no cover
            raise RuntimeError(f"Forward integration failed: {sol.message}")
        p_pc, p_mc, m_pc = (np.asarray(sol.y[i], dtype=np.float64) for i in range(3))
        m_mc = m_total - m_pc
        t_pc = p_pc * v_pc / (m_pc * r)
        t_mc = p_mc * kin.volume_m3 / (m_mc * r)
        x = transfer_rate(p_pc, t_pc, p_mc, t_mc, mixture_pc=mix, mixture_mc=mix, geometry=pre_chamber, rpm=rpm)
        dq_pc = np.array([wiebe_rate(float(t), pc_start_deg, pc_duration_deg, q_pc) for t in theta])
        dq_mc = np.array([wiebe_rate(float(t), mc_start_deg, mc_duration_deg, q_mc) for t in theta])
        return ManufacturedPreChamberCycle(
            crank_angle_deg=theta,
            pre_chamber_pressure_pa=p_pc,
            main_chamber_pressure_pa=p_mc,
            main_chamber_volume_m3=kin.volume_m3,
            main_chamber_dv_dtheta_m3_per_deg=kin.dv_dtheta_m3_per_deg,
            pre_chamber_mass_kg=m_pc,
            main_chamber_mass_kg=m_mc,
            pre_chamber_temperature_k=t_pc,
            main_chamber_temperature_k=t_mc,
            transfer_rate_kg_per_deg=x,
            dq_pc_j_per_deg=dq_pc,
            dq_mc_j_per_deg=dq_mc,
            q_pc_total_j=q_pc,
            q_mc_total_j=q_mc,
            trapped_mass_kg=m_total,
            rpm=rpm,
        )

    if pre_chamber_wall_loss is None or pre_chamber_wall_loss.fraction == 0.0:
        return integrate(0.0)
    window = (theta >= pre_chamber_wall_loss.window_deg[0]) & (theta <= pre_chamber_wall_loss.window_deg[1])
    target = pre_chamber_wall_loss.fraction * float(trapezoid(
        [wiebe_rate(float(th), pc_start_deg, pc_duration_deg, q_pc) for th in theta[window]], theta[window]))
    cycles: dict[float, ManufacturedPreChamberCycle] = {}

    def excess(log_coefficient: float) -> float:
        """Relative excess of the pre-chamber loss over the stated one."""
        cycle = cycles[log_coefficient] = integrate(math.exp(log_coefficient))
        assert cycle.pre_chamber_wall_loss_j_per_deg is not None
        return float(trapezoid(cycle.pre_chamber_wall_loss_j_per_deg[window], theta[window])) / target - 1.0

    adiabatic = integrate(0.0)
    p, t = adiabatic.pre_chamber_pressure_pa[window], adiabatic.pre_chamber_temperature_k[window]
    first = math.log(target / float(trapezoid(p**0.8 * t**-0.53 * (t - pre_chamber_wall_loss.wall_temperature_k), theta[window])))
    solution = root_scalar(excess, method="secant", x0=first, x1=first + 0.1, xtol=1e-7)
    if not solution.converged:
        raise PhysicalBoundsError("No cycle has the stated wall heat loss of the pre-chamber.")
    return cycles[float(solution.root)] if float(solution.root) in cycles else integrate(math.exp(solution.root))


def _blended_pre_chamber_cycle(
    theta: FloatArray,
    v_mc_arr: FloatArray,
    dv_mc_arr: FloatArray,
    crank: _ScalarSliderCrank,
    pre_chamber: PreChamberGeometry,
    gas_u: _ScalarNasa,
    gas_b: _ScalarNasa,
    rpm: float,
    p_ivc_pa: float,
    m_total: float,
    m_pc0: float,
    wiebe_rate: Callable[[float, float, float, float], float],
    burns: tuple[tuple[float, float, float], tuple[float, float, float]],
    pc_loss: _PreWallLoss,
    main_loss: _MainWallLoss,
) -> ManufacturedPreChamberCycle:
    """Forward two-volume cycle with burned/unburned composition (see manufactured_pre_chamber_cycle)."""
    r_u, r_b = gas_u.r, gas_b.r
    dh_c = gas_u.enthalpy(REFERENCE_TEMPERATURE_K) - gas_b.enthalpy(REFERENCE_TEMPERATURE_K)
    v_pc = pre_chamber.volume_m3
    area_cd = pre_chamber.discharge_coefficient * pre_chamber.flow_area_m2
    (pc_start, pc_dur, q_pc), (mc_start, mc_dur, q_mc) = burns

    def zone(p: float, v: float, m: float, y: float) -> tuple[float, float, float, float, float, float]:
        """Temperature, R, cv, gamma, u, and D of a zone."""
        r = (1.0 - y) * r_u + y * r_b
        t = p * v / (m * r)
        cp = (1.0 - y) * gas_u.cp(t) + y * gas_b.cp(t)
        cv = cp - r
        u_u, u_b = gas_u.internal_energy(t), gas_b.internal_energy(t)
        return t, r, cv, cp / cv, (1.0 - y) * u_u + y * u_b, u_u - u_b + cv * t * (r_b - r_u) / r

    def flow(state: FloatArray, th: float) -> tuple[float, float, float, tuple[float, ...], tuple[float, ...]]:
        """Transfer pc -> mc [kg/deg], enthalpy and burned fraction it carries, and both zone states."""
        p_pc, p_mc, m_pc, mb_pc, mb_mc = (float(v) for v in state)
        m_mc = m_total - m_pc
        if m_pc <= 0.0 or m_mc <= 0.0:
            raise PhysicalBoundsError("Forward integration produced a non-positive zone mass.")
        y_pc, y_mc = mb_pc / m_pc, mb_mc / m_mc
        zp = zone(p_pc, v_pc, m_pc, y_pc)
        zm = zone(p_mc, crank(th)[0], m_mc, y_mc)
        if p_pc >= p_mc:
            p_up, p_dn, z_up, y_up, sign = p_pc, p_mc, zp, y_pc, 1.0
        else:
            p_up, p_dn, z_up, y_up, sign = p_mc, p_pc, zm, y_mc, -1.0
        t_up, r_up, _, g_up, u_up, _ = z_up
        ratio = max(p_dn / p_up, (2.0 / (g_up + 1.0)) ** (g_up / (g_up - 1.0)))
        f = ratio ** (1.0 / g_up) * math.sqrt(max(2.0 * g_up / (g_up - 1.0) * (1.0 - ratio ** ((g_up - 1.0) / g_up)), 0.0))
        x = sign * area_cd * p_up / math.sqrt(r_up * t_up) * f / (6.0 * rpm)
        return x, u_up + r_up * t_up, y_up, (*zp, y_pc, m_pc), (*zm, y_mc, m_mc)

    def rhs(th: float, state: FloatArray) -> list[float]:
        x, h_f, y_f, zp, zm = flow(state, th)
        v_mc, dv = crank(th)
        dqc_pc = wiebe_rate(th, pc_start, pc_dur, q_pc)
        dqc_mc = wiebe_rate(th, mc_start, mc_dur, q_mc)
        dmb_pc = -x * y_f + dqc_pc / dh_c
        dmb_mc = x * y_f + dqc_mc / dh_c
        dp = []
        p_pc, p_mc = float(state[0]), float(state[1])
        for (t, _, cv, g, u, d, y, m), p, v, dv_k, dm, dmb, loss in (
            (zp, p_pc, v_pc, 0.0, -x, dmb_pc, pc_loss(p_pc, zp[0])),
            (zm, p_mc, v_mc, dv, x, dmb_mc, main_loss(p_mc, v_mc, zm[0])),
        ):
            dy = (dmb - y * dm) / m
            # L = m D dy (module docstring of combusta.prechamber), solved for dp.
            dp.append((g - 1.0) / v * (m * d * dy - loss - (u - cv * t - h_f) * dm - g / (g - 1.0) * p * dv_k))
        return [dp[0], dp[1], -x, dmb_pc, dmb_mc]

    sol = solve_ivp(rhs, (float(theta[0]), float(theta[-1])), [p_ivc_pa, p_ivc_pa, m_pc0, 0.0, 0.0],
                    t_eval=theta, method=PRE_CHAMBER_ODE_METHOD, rtol=1e-10,
                    atol=[1e-4, 1e-4, 1e-15, 1e-15, 1e-15], max_step=ODE_MAX_STEP_DEG, first_step=ODE_FIRST_STEP_DEG)
    if not sol.success:  # pragma: no cover
        raise RuntimeError(f"Forward integration failed: {sol.message}")
    p_pc, p_mc, m_pc, mb_pc, mb_mc = (np.asarray(sol.y[i], dtype=np.float64) for i in range(5))
    m_mc = m_total - m_pc
    y_pc, y_mc = mb_pc / m_pc, mb_mc / m_mc
    if float(max(y_pc.max(), y_mc.max())) > 1.0:
        raise PhysicalBoundsError(
            "The prescribed heat release burns more than a volume contains; lower it or pc_energy_fraction."
        )
    t_pc = p_pc * v_pc / (m_pc * ((1.0 - y_pc) * r_u + y_pc * r_b))
    t_mc = p_mc * v_mc_arr / (m_mc * ((1.0 - y_mc) * r_u + y_mc * r_b))
    x = np.array([flow(sol.y[:, i], float(th))[0] for i, th in enumerate(theta)])
    dq_pc = np.array([wiebe_rate(float(t), pc_start, pc_dur, q_pc) for t in theta])
    dq_mc = np.array([wiebe_rate(float(t), mc_start, mc_dur, q_mc) for t in theta])
    return ManufacturedPreChamberCycle(
        crank_angle_deg=theta,
        pre_chamber_pressure_pa=p_pc,
        main_chamber_pressure_pa=p_mc,
        main_chamber_volume_m3=v_mc_arr,
        main_chamber_dv_dtheta_m3_per_deg=dv_mc_arr,
        pre_chamber_mass_kg=m_pc,
        main_chamber_mass_kg=m_mc,
        pre_chamber_temperature_k=t_pc,
        main_chamber_temperature_k=t_mc,
        transfer_rate_kg_per_deg=x,
        dq_pc_j_per_deg=dq_pc,
        dq_mc_j_per_deg=dq_mc,
        q_pc_total_j=q_pc,
        q_mc_total_j=q_mc,
        trapped_mass_kg=m_total,
        rpm=rpm,
        pre_chamber_burned_fraction=y_pc,
        main_chamber_burned_fraction=y_mc,
    )


def write_pre_chamber_case_directory(
    cycle: ManufacturedPreChamberCycle,
    geometry: SliderCrankGeometry,
    pre_chamber: PreChamberGeometry,
    directory: str | Path,
    *,
    name: str,
    fuel_key: str,
    lambda_air: float,
    include_temperatures: bool = True,
    configuration: str | None = None,
    wall_heat_transfer: WallHeatTransfer | None = None,
    wall_temperature_k: float | None = None,
    pre_chamber_wall_loss: PreChamberWallLoss | None = None,
) -> Path:
    """Write a manufactured pre-chamber cycle as ``case.toml``, ``thermo.csv``, and ``prechamber.csv``.

    ``thermo.csv`` holds the main chamber (crank angle, pressure in MPa, volume in cm^3,
    and optionally temperature), ``prechamber.csv`` the pre-chamber (crank angle,
    pressure in bar, optionally temperature). Without temperatures the analysis uses
    the orifice model with the trapped mass written to the case file. The three wall
    settings are those of :func:`manufactured_pre_chamber_cycle`; the case file states them
    as models, not as traces.
    """
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    th = cycle.crank_angle_deg
    main_cols = ["Crank Angle [deg]", "Pressure [MPa]", "Volume [cm^3]"]
    main_data = [th, cycle.main_chamber_pressure_pa * 1e-6, cycle.main_chamber_volume_m3 * 1e6]
    pc_cols = ["Crank Angle [deg]", "PC Pressure [bar]"]
    pc_data = [th, cycle.pre_chamber_pressure_pa * 1e-5]
    if include_temperatures:
        main_cols.append("Temperature [K]")
        main_data.append(cycle.main_chamber_temperature_k)
        pc_cols.append("PC Temperature [K]")
        pc_data.append(cycle.pre_chamber_temperature_k)
    for fname, cols, data in (("thermo.csv", main_cols, main_data), ("prechamber.csv", pc_cols, pc_data)):
        rows = [",".join(cols)] + [",".join(f"{v:.12g}" for v in row) for row in np.column_stack(data)]
        (out / fname).write_text("\n".join(rows) + "\n", encoding="utf-8", newline="\n")

    toml = [
        f"name = {_toml_value(name)}",
        'source = "synthetic"',
        *([f"configuration = {_toml_value(configuration)}"] if configuration else []),
        "",
        "[geometry]",
        f"bore_m = {geometry.bore_m!r}",
        f"stroke_m = {geometry.stroke_m!r}",
        f"conrod_m = {geometry.conrod_m!r}",
        f"compression_ratio = {geometry.compression_ratio!r}",
        "",
        "[operating_point]",
        f"rpm = {float(cycle.rpm)!r}",
        f"fuel = {_toml_value(fuel_key)}",
        f"lambda_air = {float(lambda_air)!r}",
        f"trapped_mass_kg = {cycle.trapped_mass_kg!r}",
        *([] if wall_temperature_k is None else [f"wall_temperature_k = {float(wall_temperature_k)!r}"]),
        "",
        *([] if wall_heat_transfer is None else [*wall_heat_transfer_table(wall_heat_transfer), ""]),
        "[trace]",
        'file = "thermo.csv"',
        'format = "forte_thermo"',
        "",
        "[pre_chamber]",
        f"volume_m3 = {pre_chamber.volume_m3!r}",
        f"orifice_count = {pre_chamber.orifice_count}",
        f"orifice_diameter_m = {pre_chamber.orifice_diameter_m!r}",
        f"discharge_coefficient = {pre_chamber.discharge_coefficient!r}",
        'file = "prechamber.csv"',
        *([] if pre_chamber_wall_loss is None else [
            f"wall_heat_loss_fraction = {float(pre_chamber_wall_loss.fraction)!r}",
            f"wall_temperature_k = {float(pre_chamber_wall_loss.wall_temperature_k)!r}"]),
        "",
        "[pre_chamber.columns]",
        'pressure = "PC Pressure"',
        *(['temperature = "PC Temperature"'] if include_temperatures else []),
        "",
        "[metadata]",
        '"generator" = "combusta.synthetic.manufactured_pre_chamber_cycle"',
    ]
    path = out / "case.toml"
    path.write_text("\n".join(toml) + "\n", encoding="utf-8", newline="\n")
    return path
