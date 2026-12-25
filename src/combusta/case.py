"""Source-independent engine case model.

An :class:`EngineCase` bundles everything an analysis needs about one operating
point of one engine configuration: geometry, operating conditions, fuel, the
crank-angle-resolved trace, and scalar results such as end-of-cycle emissions.
Readers (ANSYS Forte, test-bench files, 1D models) only have to produce an
``EngineCase``; every analysis consumes it, so no analysis depends on a file format.

The ``source`` field records provenance. Cases marked ``"synthetic"`` come from
the analytical generators used for code verification and must never be reported
as engineering results.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
import math
from typing import Any, Final, Literal, TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

from combusta.exceptions import PhysicalBoundsError
from combusta.io.forte_parser import ForteThermoData
from combusta.thermo.fuels import MAX_HUMIDITY_KG_PER_KG, Fuel, make_fuel_gas, make_product_mixture, make_reactant_mixture
from combusta.thermo.heat_release import FuelInjection
from combusta.thermo.heat_transfer import WallHeatTransfer
from combusta.thermo.kinematics import KinematicsState, SliderCrankGeometry
from combusta.thermo.nasa_polynomials import GAS_TEMPERATURE_RANGE_K, NASAGasMixture

FloatArray: TypeAlias = NDArray[np.float64]
CaseSource: TypeAlias = Literal["cfd", "test_bench", "model_1d", "synthetic"]

_FLOW_MASS_TOLERANCE: Final[float] = 1e-9  # relative, for rounding only


def _optional_positive(value: float | None, name: str) -> None:
    if value is not None and (not np.isfinite(value) or value <= 0.0):
        raise PhysicalBoundsError(f"{name} must be finite and > 0 when provided, got {value}.")


@dataclass(frozen=True, slots=True)
class DirectInjection:
    """Injection of gaseous fuel into the closed cylinder.

    Give either ``start_deg`` and ``duration_deg`` for a constant rate, or a rate table.

    Parameters
    ----------
    fuel_temperature_k : float
        Temperature of the gas at rest before the injector [K]. Its enthalpy is that of the ideal
        gas, which contains the kinetic energy of the jet and the flow work.
    start_deg, duration_deg : float | None
        Start [deg ATDC] and duration [deg] of an injection with a constant mass flow.
    crank_angle_deg, relative_rate : ArrayLike | None
        Rate table: crank angles [deg ATDC] and the mass flow in any unit, linear in between and
        zero outside. It is scaled to the injected mass. Several injections fit into one table.
    fuel_share : float, default=1.0
        Injected part of the fuel mass [-]; the rest is premixed.
    """

    fuel_temperature_k: float
    start_deg: float | None = None
    duration_deg: float | None = None
    crank_angle_deg: tuple[float, ...] | None = None
    relative_rate: tuple[float, ...] | None = None
    fuel_share: float = 1.0

    def __post_init__(self) -> None:
        low, high = GAS_TEMPERATURE_RANGE_K
        if not (np.isfinite(self.fuel_temperature_k) and low <= self.fuel_temperature_k <= high):
            raise PhysicalBoundsError(f"fuel_temperature_k must lie in [{low:g}, {high:g}] K, got {self.fuel_temperature_k}.")
        if not (np.isfinite(self.fuel_share) and 0.0 < self.fuel_share <= 1.0):
            raise PhysicalBoundsError(f"fuel_share must lie in (0, 1], got {self.fuel_share}.")
        constant = (self.start_deg, self.duration_deg)
        table = (self.crank_angle_deg, self.relative_rate)
        if (None in constant) == (any(v is None for v in table)) or any(v is not None for v in (
                table if None not in constant else constant)):
            raise ValueError("Give either start_deg and duration_deg, or crank_angle_deg and relative_rate.")
        if self.start_deg is not None and self.duration_deg is not None:
            if not (np.isfinite(self.start_deg) and np.isfinite(self.duration_deg) and self.duration_deg > 0.0):
                raise PhysicalBoundsError("start_deg must be finite and duration_deg finite and > 0.")
            return
        assert self.crank_angle_deg is not None and self.relative_rate is not None
        angle, rate = (tuple(float(v) for v in values) for values in (self.crank_angle_deg, self.relative_rate))
        if len(angle) != len(rate) or len(angle) < 2 or not np.all(np.isfinite(angle)) or np.any(np.diff(angle) <= 0.0):
            raise ValueError("crank_angle_deg and relative_rate must have the same length of at least 2, with increasing crank angles.")
        if not np.all(np.isfinite(rate)) or min(rate) < 0.0 or max(rate) <= 0.0:
            raise PhysicalBoundsError("relative_rate must be finite and >= 0, and > 0 somewhere.")
        object.__setattr__(self, "crank_angle_deg", angle)
        object.__setattr__(self, "relative_rate", rate)

    @property
    def window_deg(self) -> tuple[float, float]:
        """First and last crank angle with a mass flow [deg ATDC]."""
        if self.start_deg is not None and self.duration_deg is not None:
            return self.start_deg, self.start_deg + self.duration_deg
        assert self.crank_angle_deg is not None and self.relative_rate is not None
        flowing = np.flatnonzero(np.asarray(self.relative_rate) > 0.0)
        return (self.crank_angle_deg[max(int(flowing[0]) - 1, 0)],
                self.crank_angle_deg[min(int(flowing[-1]) + 1, len(self.crank_angle_deg) - 1)])

    def injected_fraction(self, crank_angle_deg: ArrayLike) -> FloatArray:
        """Part of the injected mass that is in the cylinder at each crank angle, from 0 to 1 [-]."""
        theta = np.asarray(crank_angle_deg, dtype=np.float64)
        if self.start_deg is not None and self.duration_deg is not None:
            return np.asarray(np.clip((theta - self.start_deg) / self.duration_deg, 0.0, 1.0), dtype=np.float64)
        angle, rate = np.asarray(self.crank_angle_deg, dtype=np.float64), np.asarray(self.relative_rate, dtype=np.float64)
        steps = 0.5 * (rate[1:] + rate[:-1]) * np.diff(angle)
        total = np.concatenate(([0.0], np.cumsum(steps)))
        inside = np.clip(theta, angle[0], angle[-1])
        i = np.clip(np.searchsorted(angle, inside, side="right") - 1, 0, angle.size - 2)
        dx = inside - angle[i]
        slope = (rate[i + 1] - rate[i]) / (angle[i + 1] - angle[i])
        return np.asarray(np.clip((total[i] + dx * (rate[i] + 0.5 * slope * dx)) / total[-1], 0.0, 1.0), dtype=np.float64)

    def describe(self) -> str:
        """One phrase for notes and reports."""
        start, end = self.window_deg
        share = "" if self.fuel_share == 1.0 else f"{100.0 * self.fuel_share:.3g} % of the "
        return f"{share}fuel injected between {start:g} and {end:g} deg ATDC at {self.fuel_temperature_k:g} K"


@dataclass(frozen=True, slots=True)
class OperatingPoint:
    """Operating conditions of one engine case (strict SI units).

    Parameters
    ----------
    rpm : float
        Engine speed $N$ [rev/min].
    fuel : Fuel
        Fuel definition.
    lambda_air : float | None
        Global air-excess ratio $\\lambda$ of the fresh charge [-], with dry air. Recirculated
        gas does not count as air, so in steady operation this is also the exhaust-gas $\\lambda$.
    fuel_mass_per_cycle_kg : float | None
        Fuel mass delivered per cycle and cylinder $m_f$ [kg].
    trapped_mass_kg : float | None
        In-cylinder trapped mass at intake valve closing [kg].
    ignition_timing_deg : float | None
        Spark timing or start of injection [deg ATDC].
    intake_pressure_pa, intake_temperature_k : float | None
        Intake manifold state [Pa], [K].
    wall_temperature_k : float | None
        Representative combustion-chamber wall temperature [K]; required with a wall
        heat-transfer correlation.
    intake_valve_closing_deg, exhaust_valve_opening_deg : float | None
        Valve timings [deg ATDC, firing TDC = 0], for example -148 and 140. The heat release is
        evaluated between them only, because the cylinder is a closed system there.
    egr_mass_fraction : float | None
        Recirculated exhaust gas divided by the gas that enters the cylinder,
        $m_\\mathrm{EGR} / (m_\\mathrm{air} + m_f + m_\\mathrm{EGR})$ [-]. By mass and with the fuel,
        also if the fuel is injected directly; an EGR rate from CO2 is a mole fraction.
    residual_mass_fraction : float | None
        Residual gas of the previous cycle divided by the whole charge [-]. ``None`` means not
        stated; it is then taken as 0, except by :meth:`trapped_mass_from_flows`, which needs it.
    intake_humidity_kg_per_kg : float | None
        Water in the intake air [kg / kg dry air]; ``None`` is dry air.
    direct_injection : DirectInjection | None
        Injection of the gaseous fuel into the closed cylinder. ``None`` treats the charge as
        premixed; for liquid fuels, ``docs/theory.md``, Section 3, states what that costs.
        ``trapped_mass_kg`` includes the injected fuel in both cases.
    trapped_mass_flow_ratio : float | None
        Trapped mass divided by :meth:`trapped_mass_from_flows` [-], for a trapped mass that was
        computed from the flows (1 as computed). It then follows the fuel mass, $\\lambda$, and the
        composition: change those with :meth:`with_inputs`. A trapped mass that does not agree with
        them is refused, so ``dataclasses.replace`` cannot leave an outdated one behind. ``None``
        is a trapped mass that was stated, which depends on nothing else.
    """

    rpm: float
    fuel: Fuel
    lambda_air: float | None = None
    fuel_mass_per_cycle_kg: float | None = None
    trapped_mass_kg: float | None = None
    ignition_timing_deg: float | None = None
    intake_pressure_pa: float | None = None
    intake_temperature_k: float | None = None
    wall_temperature_k: float | None = None
    intake_valve_closing_deg: float | None = None
    exhaust_valve_opening_deg: float | None = None
    egr_mass_fraction: float | None = None
    residual_mass_fraction: float | None = None
    intake_humidity_kg_per_kg: float | None = None
    direct_injection: DirectInjection | None = None
    trapped_mass_flow_ratio: float | None = None

    def __post_init__(self) -> None:
        if not np.isfinite(self.rpm) or self.rpm <= 0.0:
            raise PhysicalBoundsError(f"Engine speed rpm must be finite and > 0, got {self.rpm}.")
        _optional_positive(self.lambda_air, "lambda_air")
        _optional_positive(self.fuel_mass_per_cycle_kg, "fuel_mass_per_cycle_kg")
        _optional_positive(self.trapped_mass_kg, "trapped_mass_kg")
        _optional_positive(self.intake_pressure_pa, "intake_pressure_pa")
        _optional_positive(self.intake_temperature_k, "intake_temperature_k")
        _optional_positive(self.wall_temperature_k, "wall_temperature_k")
        if self.ignition_timing_deg is not None and not np.isfinite(self.ignition_timing_deg):
            raise PhysicalBoundsError("ignition_timing_deg must be finite when provided.")
        ivc, evo = self.intake_valve_closing_deg, self.exhaust_valve_opening_deg
        if (ivc is not None and not -360.0 <= ivc < 0.0) or (evo is not None and not 0.0 < evo <= 360.0):
            raise PhysicalBoundsError(
                "The intake valve must close before and the exhaust valve open after firing TDC (0 deg), within 360 deg; "
                f"got {ivc} and {evo}.")
        for name, limit in (("egr_mass_fraction", 1.0), ("residual_mass_fraction", 1.0),
                            ("intake_humidity_kg_per_kg", MAX_HUMIDITY_KG_PER_KG)):
            value = getattr(self, name)
            if value is None:
                continue
            if not (np.isfinite(value) and 0.0 <= value < limit):
                raise PhysicalBoundsError(f"{name} must lie in [0, {limit:g}), got {value}.")
            if value > 0.0 and self.lambda_air is None:
                raise ValueError(f"{name} needs lambda_air: without it the composition of the charge is unknown.")
        if self.direct_injection is not None:
            if not self.fuel.is_gaseous:
                raise ValueError(
                    f"direct_injection needs a gaseous fuel with a vapor_species, not '{self.fuel.name}'. Leave it out for liquid "
                    "fuel: treating it as premixed changes the heat release by less than the wall heat loss is uncertain "
                    "(docs/theory.md, Section 3).")
            if self.lambda_air is None or self.trapped_mass_kg is None:
                raise ValueError("direct_injection needs lambda_air and trapped_mass_kg.")
        if self.trapped_mass_flow_ratio is not None:
            _optional_positive(self.trapped_mass_flow_ratio, "trapped_mass_flow_ratio")
            expected = self.trapped_mass_flow_ratio * self.trapped_mass_from_flows()
            if self.trapped_mass_kg is None or not math.isclose(self.trapped_mass_kg, expected, rel_tol=_FLOW_MASS_TOLERANCE):
                raise ValueError(
                    f"The trapped mass comes from the flows, which give {expected:.6g} kg, but trapped_mass_kg is "
                    f"{self.trapped_mass_kg}. Change the inputs with OperatingPoint.with_inputs, which computes it again.")

    def with_inputs(self, **changes: Any) -> OperatingPoint:
        """Copy with other values of some fields and with every value that follows from them.

        A trapped mass from the flows is computed again with the same ``trapped_mass_flow_ratio``.
        A new ``trapped_mass_kg`` of such a point changes that ratio, so that the mass still follows
        later changes of the flows. Without a ratio this is ``dataclasses.replace``.
        """
        if self.trapped_mass_flow_ratio is None or "trapped_mass_flow_ratio" in changes:
            return replace(self, **changes)
        changed = replace(self, trapped_mass_flow_ratio=None, **changes)
        if changed.trapped_mass_kg is None:
            return changed
        flows = changed.trapped_mass_from_flows()
        ratio = changed.trapped_mass_kg / flows if "trapped_mass_kg" in changes else self.trapped_mass_flow_ratio
        return replace(changed, trapped_mass_kg=ratio * flows, trapped_mass_flow_ratio=ratio)

    @property
    def burned_gas_mass_fraction(self) -> float:
        """Recirculated and residual gas divided by the whole charge [-]; parts that are not stated count as 0.

        $y = 1 - (1 - y_\\mathrm{EGR})(1 - y_\\mathrm{res})$, because the recirculated fraction refers to the
        gas that enters and the residual fraction to the whole charge.
        """
        return 1.0 - (1.0 - (self.egr_mass_fraction or 0.0)) * (1.0 - (self.residual_mass_fraction or 0.0))

    def _known_lambda(self) -> float:
        if self.lambda_air is None:
            raise ValueError("lambda_air is required for the composition of the charge.")
        return self.lambda_air

    def unburned_mixture(self) -> NASAGasMixture:
        """Gas model of the unburned charge: air, its water, gaseous fuel, recirculated and residual gas."""
        return make_reactant_mixture(
            self.fuel, self._known_lambda(), burned_gas_mass_fraction=self.burned_gas_mass_fraction,
            humidity_kg_per_kg=self.intake_humidity_kg_per_kg or 0.0)

    def burned_mixture(self) -> NASAGasMixture:
        """Gas model of the complete-combustion products of the charge."""
        return make_product_mixture(self.fuel, self._known_lambda(),
                                    humidity_kg_per_kg=self.intake_humidity_kg_per_kg or 0.0)

    def fuel_injection(self, crank_angle_deg: FloatArray) -> FuelInjection | None:
        """Injected fuel for :func:`~combusta.thermo.heat_release.compute_heat_release`; ``None`` without direct injection.

        The mass is the injected part of the fuel in the charge at ``lambda_air`` and
        ``trapped_mass_kg``, so that no fuel is left in the gas before the injection.
        """
        if self.direct_injection is None:
            return None
        assert self.trapped_mass_kg is not None
        air = self._known_lambda() * self.fuel.stoichiometric_afr * (1.0 + (self.intake_humidity_kg_per_kg or 0.0))
        total = self.direct_injection.fuel_share * self.trapped_mass_kg * (1.0 - self.burned_gas_mass_fraction) / (1.0 + air)
        gas = make_fuel_gas(self.fuel)
        return FuelInjection(fuel=gas, injected_mass_kg=total * self.direct_injection.injected_fraction(crank_angle_deg),
                             total_mass_kg=total, enthalpy_j_per_kg=float(gas.enthalpy(self.direct_injection.fuel_temperature_k)))

    def describe_charge(self) -> str:
        """Stated composition of the charge in one phrase, for notes and reports."""
        text = self.fuel.name if self.lambda_air is None else f"{self.fuel.name} at lambda={self.lambda_air:g}"
        parts = [f"{100.0 * value:.3g} % {label}" for value, label in (
            (self.egr_mass_fraction, "recirculated gas"), (self.residual_mass_fraction, "residual gas")) if value]
        if self.intake_humidity_kg_per_kg:
            parts.append(f"{1e3 * self.intake_humidity_kg_per_kg:.3g} g water per kg dry air")
        text = f"{text} with {', '.join(parts)}" if parts else text
        return text if self.direct_injection is None else f"{text}, {self.direct_injection.describe()}"

    def trapped_mass_from_flows(self) -> float:
        """Trapped mass from the fuel mass, $\\lambda$, and the recirculated and residual gas [kg].

        $$m = \\frac{m_f\\,[1 + \\lambda (A/F)_s (1 + \\omega)]}{(1 - y_\\mathrm{EGR})(1 - y_\\mathrm{res})}$$

        All fuel and fresh air are assumed to stay in the cylinder: scavenging losses must be
        taken out of $\\lambda$ first. The mass includes fuel that is injected after the intake
        valve closes, as the closed-system analysis does. ``residual_mass_fraction`` must be
        stated, if only as 0, because every engine without complete scavenging has residual gas.
        """
        if self.fuel_mass_per_cycle_kg is None or self.residual_mass_fraction is None:
            raise ValueError("The trapped mass from the flows needs lambda_air, fuel_mass_per_cycle_kg, and "
                             "residual_mass_fraction (0 if it is to be neglected).")
        air = self._known_lambda() * self.fuel.stoichiometric_afr * (1.0 + (self.intake_humidity_kg_per_kg or 0.0))
        return self.fuel_mass_per_cycle_kg * (1.0 + air) / (1.0 - self.burned_gas_mass_fraction)

    @property
    def fuel_energy_per_cycle_j(self) -> float:
        """Fuel chemical energy per cycle $m_f \\cdot \\mathrm{LHV}$ [J]."""
        if self.fuel_mass_per_cycle_kg is None:
            raise ValueError("fuel_mass_per_cycle_kg is required for the fuel energy.")
        return self.fuel_mass_per_cycle_kg * self.fuel.lhv_j_per_kg

    @property
    def equivalence_ratio(self) -> float:
        """Fuel-air equivalence ratio $\\phi = 1 / \\lambda$ [-]."""
        if self.lambda_air is None:
            raise ValueError("lambda_air is required for the equivalence ratio.")
        return 1.0 / self.lambda_air


@dataclass(frozen=True, slots=True)
class CycleTrace:
    """Crank-angle-resolved in-cylinder signals in strict SI units.

    Parameters
    ----------
    crank_angle_deg : ArrayLike
        Strictly increasing crank angle $\\theta$ [deg ATDC].
    pressure_pa : ArrayLike
        Cylinder pressure $P(\\theta)$ [Pa].
    volume_m3, temperature_k, wall_heat_loss_j_per_deg : ArrayLike | None
        Optional volume [m^3], mass-averaged temperature [K], and wall heat-loss rate
        [J/deg, positive = heat leaving the gas] on the same crank-angle grid.
    channels : Mapping[str, ArrayLike]
        Additional named signals on the same grid (e.g. ``"NO_ppm"``).
    """

    crank_angle_deg: FloatArray
    pressure_pa: FloatArray
    volume_m3: FloatArray | None = None
    temperature_k: FloatArray | None = None
    wall_heat_loss_j_per_deg: FloatArray | None = None
    channels: Mapping[str, FloatArray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        theta = np.asarray(self.crank_angle_deg, dtype=np.float64)
        if theta.ndim != 1 or theta.size < 5:
            raise ValueError("crank_angle_deg must be a 1D array with at least 5 samples.")
        if not np.all(np.isfinite(theta)) or np.any(np.diff(theta) <= 0.0):
            raise ValueError("crank_angle_deg must be finite and strictly increasing.")
        object.__setattr__(self, "crank_angle_deg", theta)

        def checked(values: ArrayLike, name: str, *, positive: bool) -> FloatArray:
            arr = np.asarray(values, dtype=np.float64)
            if arr.shape != theta.shape:
                raise ValueError(f"{name} must match crank_angle_deg shape {theta.shape}.")
            if not np.all(np.isfinite(arr)):
                raise PhysicalBoundsError(f"{name} contains non-finite values.")
            if positive and np.any(arr <= 0.0):
                low = int(np.argmin(arr))
                message = f"{name} must be strictly positive; the smallest value is {arr[low]:.4g} at {theta[low]:g} deg."
                if name == "pressure_pa":
                    message += (" An absolute pressure is needed. The signal of a piezoelectric transducer has no reference level: "
                                "peg it first, with peg_single_trace or the [pegging] table of a case file.")
                raise PhysicalBoundsError(message)
            return arr

        object.__setattr__(self, "pressure_pa", checked(self.pressure_pa, "pressure_pa", positive=True))
        if self.volume_m3 is not None:
            object.__setattr__(self, "volume_m3", checked(self.volume_m3, "volume_m3", positive=True))
        if self.temperature_k is not None:
            object.__setattr__(
                self, "temperature_k", checked(self.temperature_k, "temperature_k", positive=True)
            )
        if self.wall_heat_loss_j_per_deg is not None:
            object.__setattr__(
                self,
                "wall_heat_loss_j_per_deg",
                checked(self.wall_heat_loss_j_per_deg, "wall_heat_loss_j_per_deg", positive=False),
            )
        object.__setattr__(
            self,
            "channels",
            {key: checked(val, f"channel '{key}'", positive=False) for key, val in self.channels.items()},
        )


@dataclass(frozen=True, slots=True)
class EngineCase:
    """One engine configuration at one operating point, independent of data source.

    Parameters
    ----------
    name : str
        Case label used in comparisons and reports.
    geometry : SliderCrankGeometry
        Cylinder geometry.
    operating_point : OperatingPoint
        Speed, fuel, mixture, and boundary conditions.
    trace : CycleTrace
        Crank-angle-resolved signals.
    source : {"cfd", "test_bench", "model_1d", "synthetic"}
        Data provenance. ``"synthetic"`` marks verification fixtures only.
    scalars : Mapping[str, float]
        Scalar results not resolved in crank angle, compared as given.
    emissions_kg_per_cycle : Mapping[str, float]
        Exhaust species mass per cycle and cylinder [kg], e.g. ``{"NOx": ..., "H2": ...}``
        (NOx as NO2 equivalent). Converted to specific emissions, emission indices, and
        combustion efficiency by :func:`combusta.compare.compute_cycle_metrics`. Use
        :func:`combusta.emissions.species_mass_from_mole_fraction` for ppm values.
    metadata : Mapping[str, str]
        Free-form provenance (solver version, mesh, file path, ...).
    wall_heat_transfer : WallHeatTransfer | None
        Correlation for the wall heat loss, used when the trace has no wall heat loss. Needs
        ``operating_point.wall_temperature_k``.
    """

    name: str
    geometry: SliderCrankGeometry
    operating_point: OperatingPoint
    trace: CycleTrace
    source: CaseSource
    scalars: Mapping[str, float] = field(default_factory=dict)
    emissions_kg_per_cycle: Mapping[str, float] = field(default_factory=dict)
    metadata: Mapping[str, str] = field(default_factory=dict)
    wall_heat_transfer: WallHeatTransfer | None = None

    def __post_init__(self) -> None:
        if self.source not in ("cfd", "test_bench", "model_1d", "synthetic"):
            raise ValueError(f"Unknown case source '{self.source}'.")
        object.__setattr__(self, "scalars", {k: float(v) for k, v in self.scalars.items()})
        emissions = {k: float(v) for k, v in self.emissions_kg_per_cycle.items()}
        if any(not np.isfinite(v) or v < 0.0 for v in emissions.values()):
            raise PhysicalBoundsError("Emission masses must be finite and >= 0 kg.")
        object.__setattr__(self, "emissions_kg_per_cycle", emissions)
        object.__setattr__(self, "metadata", dict(self.metadata))
        if self.wall_heat_transfer is not None and self.operating_point.wall_temperature_k is None:
            raise ValueError("wall_heat_transfer needs operating_point.wall_temperature_k.")

    @property
    def is_synthetic(self) -> bool:
        """``True`` for analytical verification fixtures (never engineering results)."""
        return self.source == "synthetic"

    def kinematics(self) -> KinematicsState:
        """Slider-crank kinematics evaluated on the trace crank-angle grid."""
        return self.geometry.evaluate(self.trace.crank_angle_deg)

    def volume_m3(self) -> FloatArray:
        """Cylinder volume [m^3]: the traced volume if present, else from geometry."""
        if self.trace.volume_m3 is not None:
            return self.trace.volume_m3
        return self.kinematics().volume_m3

    def volume_consistency_error(self) -> float:
        """Maximum relative deviation between traced and geometric volume [-].

        A large value usually means a wrong compression ratio, connecting-rod length,
        or crank-angle offset between the data source and the declared geometry.
        """
        if self.trace.volume_m3 is None:
            raise ValueError("Trace has no volume; nothing to compare with the geometry.")
        v_geom = self.kinematics().volume_m3
        return float(np.max(np.abs(self.trace.volume_m3 - v_geom) / v_geom))

    def temperature_k(self) -> FloatArray:
        """Mass-averaged gas temperature [K].

        Uses the traced temperature when available; otherwise applies the ideal-gas law
        $T = P V / (m R_u)$ with the trapped mass and the unburned-charge gas constant, without
        the fuel that is still to be injected.
        """
        if self.trace.temperature_k is not None:
            return self.trace.temperature_k
        op = self.operating_point
        if op.trapped_mass_kg is None or op.lambda_air is None:
            raise ValueError(
                "Temperature needs a traced temperature or both trapped_mass_kg and lambda_air."
            )
        r_spec = op.unburned_mixture().specific_gas_constant
        injection = op.fuel_injection(self.trace.crank_angle_deg)
        missing = 0.0 if injection is None else injection.remaining_mass_kg * injection.fuel.specific_gas_constant
        return np.asarray(
            self.trace.pressure_pa * self.volume_m3() / (op.trapped_mass_kg * r_spec - missing),
            dtype=np.float64,
        )

    @classmethod
    def from_forte_thermo(
        cls,
        name: str,
        thermo: ForteThermoData,
        *,
        geometry: SliderCrankGeometry,
        operating_point: OperatingPoint,
        scalars: Mapping[str, float] | None = None,
        emissions_kg_per_cycle: Mapping[str, float] | None = None,
        metadata: Mapping[str, str] | None = None,
        wall_heat_loss_sign: float = 1.0,
    ) -> EngineCase:
        """Build a CFD case from a parsed ANSYS Forte ``thermo.csv``.

        ``wall_heat_loss_sign`` converts the exported wall heat-transfer column to the
        Combusta convention (positive = heat leaving the gas). Pass ``-1.0`` if the
        export reports heat loss as negative; check it on the first real case.
        """
        if wall_heat_loss_sign not in (1.0, -1.0):
            raise ValueError("wall_heat_loss_sign must be +1.0 or -1.0.")
        meta = dict(metadata or {})
        if thermo.source_units:
            meta.update({f"unit:{k}": v for k, v in thermo.source_units.items()})
        trace = CycleTrace(
            crank_angle_deg=thermo.crank_angle_deg,
            pressure_pa=thermo.pressure_pa,
            volume_m3=thermo.volume_m3,
            temperature_k=thermo.temperature_k,
            wall_heat_loss_j_per_deg=(
                None
                if thermo.wall_heat_loss_j_per_deg is None
                else wall_heat_loss_sign * thermo.wall_heat_loss_j_per_deg
            ),
        )
        meta["wall_heat_loss_sign"] = f"{wall_heat_loss_sign:+.0f}"
        return cls(
            name=name,
            geometry=geometry,
            operating_point=operating_point,
            trace=trace,
            source="cfd",
            scalars=dict(scalars or {}),
            emissions_kg_per_cycle=dict(emissions_kg_per_cycle or {}),
            metadata=meta,
        )
