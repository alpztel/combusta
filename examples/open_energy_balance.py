"""Energy balance and pre-chamber flow of measured engines with known fuel, air, and emissions.

    python examples/open_energy_balance.py --data DIR --download   # about 315 MB, checksums verified
    python examples/open_energy_balance.py --data DIR              # four CSV tables, the status of the data, and the figure

Three data sets of two engines (CC BY 4.0) are used; ``docs/validation.md`` cites them and
discusses the results. The heavy-duty set is a RAR archive (needs bsdtar on Linux and macOS).
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
import csv
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Literal

import numpy as np
from open_data import (  # pyrefly: ignore[missing-import]
    AUTOIGNITION,
    DATA_MISSING,
    HEAVY_DUTY,
    ORIENTATION,
    provide,
    write_status,
)
import pandas as pd
from scipy.integrate import cumulative_trapezoid, solve_ivp
from scipy.io import loadmat

from combusta import (
    DIESEL_SURROGATE,
    CalibrationPoint,
    CalibrationUncertainty,
    CycleTrace,
    EngineCase,
    Fuel,
    NASAGasMixture,
    OperatingPoint,
    PreChamberFuelling,
    PreChamberGeometry,
    PressureMeasurementUncertainty,
    SliderCrankGeometry,
    WallHeatTransfer,
    analyze_fuelled_pre_chamber,
    analyze_pre_chamber,
    blend_fuels,
    calibrate_wall_heat_transfer,
    compute_cycle_metrics,
    estimate_pressure_offset,
    main_charge_lambda,
    make_product_mixture,
    make_reactant_mixture,
    orifice_mass_flow,
)

DATA_SETS = (ORIENTATION, AUTOIGNITION, HEAVY_DUTY)
LOADS = (("Figure_5_n2000_IMEP6.csv", "Figure_6_n2000_IMEP6_indication.csv", 6),
         ("Figure_7_n2000_IMEP15.csv", "Figure_8_n2000_IMEP15_indication.csv", 15))
AUTOIGNITION_FILES = ("Figure_6_AFRvar_PCfueling.csv", "Figure_7_AFRvar_PCcombustion.csv", "Figure_9_AFRvar_MCoperation.csv")
CYCLES_PER_HOUR = 2000.0 / 2.0 * 60.0
ETHANOL = Fuel(name="ethanol", carbon_atoms=2.0, hydrogen_atoms=6.0, oxygen_atoms=1.0, lhv_j_per_kg=26.8e6)
METHANOL = Fuel(name="methanol", carbon_atoms=1.0, hydrogen_atoms=4.0, oxygen_atoms=1.0, lhv_j_per_kg=19.9e6)
DIETHOXYMETHANE_LHV = 30.3e6  # J/kg, about 1 % of the fuel mass
DIESEL_LHV, CO_LHV = 42.7e6, 10.1e6  # J/kg
# The combustion loss of the RWTH engine with ethanol is 1.88 to 1.97 times the energy of the published
# HC emission at lambda 1.6 to 1.8, since the HC value underrates ethanol and leaves out CO. The ratio
# follows from a third data set of this engine, which states both (doi:10.5281/zenodo.10911963).
ETHANOL_LOSS_TO_HC = 1.92
# Response of the flame ionization detector to methanol, from the evaluation scripts of the TNO data set.
METHANOL_FID_RESPONSE = 0.63
EXHAUST_MOLAR_MASS = 28.5  # kg/kmol, lean exhaust gas with water
CHAMBER = PreChamberGeometry(volume_m3=1.08e-6, orifice_count=6, orifice_diameter_m=0.85e-3, discharge_coefficient=0.7)
# Fuel injected into the pre-chamber. The data state neither its temperature (assumed) nor a pressure offset.
JET_FUEL_TEMPERATURE_K = 363.0
JET_DISCHARGE_COEFFICIENT, JET_OFFSETS_PA = 0.55, (-2.0e3, 0.0, 2.0e3)  # coefficient of the compression stroke; assumed offsets
PREMIXED_METHANOL = replace(METHANOL, vapor_species="CH3OH")  # the main charge holds its vapour
# Enthalpy of vaporization: 35.2 kJ/mol (Majer & Svoboda, 1985) and 35.7 kJ/mol (Mansson, 1969), NIST Chemistry WebBook.
JET_FUELS = {"Methanol": (PREMIXED_METHANOL, 1.10e6),
             "Diethoxymethane": (Fuel(name="diethoxymethane", carbon_atoms=5.0, hydrogen_atoms=12.0, oxygen_atoms=2.0,
                                      lhv_j_per_kg=DIETHOXYMETHANE_LHV), 3.4e5)}
# Standard uncertainties assumed for the balance; the data sets state none.
UNBURNED_UNCERTAINTY = 0.15  # relative uncertainty of the combustion loss
FUEL_UNCERTAINTY = 0.01  # relative uncertainty of the fuel flow
VARIATIONS = {"fuel flow 1 %": {"fuel": 1.0 + FUEL_UNCERTAINTY}, "trapped mass 5 %": {"mass": 1.05}, "pressure gain 1 %": {"gain": 1.01},
              "pressure level 50 mbar": {"level": 5.0e3}, "TDC 0.1 deg": {"tdc": 0.1}, "wall temperature 50 K": {"wall": 50.0}}
WINDOW = (-25.0, 125.0)  # deg ATDC, contains the combustion of all points


@dataclass(frozen=True)
class Point:
    """One operating point: mean main-chamber pressure and the published values."""

    name: str
    series: str
    theta: np.ndarray
    pressure: np.ndarray
    fuel: Fuel
    geometry: SliderCrankGeometry
    rpm: float
    fuel_energy: float
    fuel_mass: float
    air_mass: float
    lambda_air: float
    combustion_efficiency: float
    net_efficiency: float
    ca50: float
    # Values above that were computed with the measured fuel flow and therefore change with it: the air mass (from
    # λ of the exhaust gas), λ (from the two flows), the combustion efficiency (from the flow of the unburned
    # species, taken as measured without the fuel flow). No default, so that every data set has to state it.
    from_fuel_flow: tuple[Literal["air", "lambda", "efficiency"], ...]

    def with_fuel_flow(self, factor: float) -> Point:
        """The point as it would have been evaluated with ``factor`` times the measured fuel flow."""
        derived = self.from_fuel_flow
        return replace(
            self, fuel_energy=factor * self.fuel_energy, fuel_mass=factor * self.fuel_mass,
            air_mass=self.air_mass * (factor if "air" in derived else 1.0),
            lambda_air=self.lambda_air / (factor if "lambda" in derived else 1.0),
            combustion_efficiency=1.0 - (1.0 - self.combustion_efficiency) / (factor if "efficiency" in derived else 1.0))

    @property
    def group(self) -> str:
        """Load of an RWTH point, sweep of a TNO point."""
        return self.name.rsplit("," if self.series.startswith("RWTH") else " ", 1)[0]


def _table(path: Path, title: str) -> np.ndarray:
    """Numeric rows of the block whose title line contains ``title``."""
    rows = list(csv.reader(path.read_text(encoding="latin-1").splitlines()))
    start = next(i for i, r in enumerate(rows) if r and title in r[0])
    values = []
    for row in rows[start + 3:]:
        cells = [c for c in row if c.strip()]
        if not cells:
            break
        values.append([float(c) for c in cells])
    return np.array(values)


def _clean(theta: np.ndarray, *columns: np.ndarray) -> tuple[np.ndarray, ...]:
    """Rows with finite values and increasing crank angle; pressures in Pa."""
    ok = np.isfinite(theta) & np.all([np.isfinite(c) for c in columns], axis=0)
    ok[ok] = np.r_[True, np.diff(theta[ok]) > 1e-6]
    return (theta[ok], *(c[ok] * 1e5 for c in columns))


def orientation_points(root: Path) -> list[Point]:
    """Six traces with ethanol. Their intake pressure identifies the point with lambda = 1.7."""
    points = []
    for table, traces, load in LOADS:
        data = np.genfromtxt(root / ORIENTATION / traces, delimiter=",", skip_header=3, encoding="latin-1")
        for i, variant in enumerate(("6h08", "6h14", "6h20")):
            theta, pressure = _clean(data[:, 4 * i], data[:, 4 * i + 1])
            rows = _table(root / ORIENTATION / table, variant)
            intake = pressure[(theta > -300.0) & (theta < -200.0)].mean() / 100.0
            nearest = rows[np.argmin(np.abs(rows[:, 10] - intake))]
            row = rows[np.abs(rows[:, 0] - nearest[0]) < 0.01].mean(axis=0)
            fuel, air = (row[14] + row[15]) / CYCLES_PER_HOUR, row[13] / CYCLES_PER_HOUR
            points.append(Point(
                f"Ethanol, {load} bar, {variant}", "RWTH, ethanol", theta, pressure, ETHANOL, _geometry(16.4), 2000.0, fuel * ETHANOL.lhv_j_per_kg, fuel, air, row[0],
                1.0 - ETHANOL_LOSS_TO_HC * row[7] / 3.6e9 * ETHANOL.lhv_j_per_kg * row[1] / 100.0, row[1] / 100.0, row[2],
                from_fuel_flow=("efficiency",)))
    return points


def autoignition_points(root: Path) -> tuple[list[Point], dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, float]]]:
    """Two traces with both pressures; the published pressure difference identifies their point."""
    folder, points, chambers = root / AUTOIGNITION, [], {}
    for name, lhv in (("Methanol", METHANOL.lhv_j_per_kg), ("Diethoxymethane", DIETHOXYMETHANE_LHV)):
        data = np.genfromtxt(folder / f"Figure_8_PressureTraces_{name}.csv", delimiter=",", skip_header=3, encoding="latin-1")
        own = np.isfinite(data[:, 4])
        pre = np.interp(data[:, 0], data[own, 4], data[own, 5:205].mean(axis=1))
        theta, main, pre = _clean(data[:, 0], data[:, 1], pre)
        burning = np.abs(theta) < 40.0
        largest = float((pre - main)[burning].max()) / 1e5
        combustion, fuelling, operation = (_table(folder / AUTOIGNITION_FILES[k], name.lower()) for k in (1, 0, 2))
        i = int(np.argmin(np.abs(combustion[:, -2] - largest)))
        if abs(combustion[i, -2] - largest) > 1e-3:
            raise ValueError(f"{name}: no published point has the pressure difference {largest:.3f} bar.")
        lam, injected, share = combustion[i, 0], fuelling[i, 3] * 1e-6, fuelling[i, 4] / 100.0
        mass = injected / share
        energy = (mass - injected) * METHANOL.lhv_j_per_kg + injected * lhv
        points.append(Point(f"Methanol, 12 bar, {name.lower()} jet", "RWTH, methanol", theta, main, METHANOL, _geometry(17.6), 2000.0, energy, mass,
                            lam * METHANOL.stoichiometric_afr * mass, lam, operation[i, 7] / 100.0, operation[i, 6] / 100.0, operation[i, 3],
                            from_fuel_flow=("air",)))
        chambers[name] = theta, pre, main, 1.03 * mass * (1.0 + lam * METHANOL.stoichiometric_afr)
    return points, chambers


def heavy_duty_points(root: Path) -> list[Point]:
    """46 mean traces of the TNO engine: diesel load sweep, and methanol with a diesel pilot."""
    points = []
    geometry = SliderCrankGeometry(bore_m=0.170, stroke_m=0.180, conrod_m=0.3397, compression_ratio=14.0)
    # File name prefix and the column whose value the name states (lambda times 100).
    keys = {"Load": "DynoTorque", "lambda": "lambda_AF", "pexh": "PEXHMN1", "MEF": "methanol share"}
    for table in sorted((root / HEAVY_DUTY).glob("**/Out_cylinder_data/*.mat")):
        data = loadmat(table, squeeze_me=True, struct_as_record=False)["data"]
        rows = pd.DataFrame(np.asarray(data.data, dtype=float)[:, :len(data.colheaders)], columns=[str(c) for c in data.colheaders])
        rows["methanol share"] = 100.0 * rows["qm_Fuel_Methanol"] * METHANOL.lhv_j_per_kg / (
            rows["qm_Fuel_Methanol"] * METHANOL.lhv_j_per_kg + rows["qm_Fuel_Diesel"] * DIESEL_LHV)
        for trace in sorted((table.parent.parent / "In_cylinder_data").glob("*.mat")):
            prefix, number = trace.stem.split("_")
            stated = rows[keys[prefix]].to_numpy(dtype=float) * (100.0 if prefix == "lambda" else 1.0)
            values = rows.to_numpy(dtype=float)[int(np.argmin(np.abs(stated - float(number))))]
            row = {str(name): float(value) for name, value in zip(rows.columns, values)}
            methanol, diesel, air, rpm = (row[k] for k in ("qm_Fuel_Methanol", "qm_Fuel_Diesel", "qm_AirDry", "DynoSpeed"))
            energy, cycles = methanol * METHANOL.lhv_j_per_kg + diesel * DIESEL_LHV, rpm / 2.0 * 60.0
            signal = loadmat(trace, squeeze_me=True, struct_as_record=False)["CYL"].Pcorr
            theta = np.asarray(signal.axis, dtype=float)
            theta = theta - (360.0 if theta.min() > -1.0 else 0.0)
            part = np.abs(theta) <= 180.0  # the signal is not absolute during the gas exchange
            burns_methanol = methanol > 0.0
            stoichiometric = methanol * METHANOL.stoichiometric_afr + diesel * DIESEL_SURROGATE.stoichiometric_afr
            lost = row["qm_CO_3"] / 1e3 * CO_LHV
            if burns_methanol:  # the hydrocarbons are unburned methanol (32.04 kg/kmol)
                exhaust = (row["qm_AirWet"] + methanol + diesel) / EXHAUST_MOLAR_MASS
                lost += row["c_THC_3"] * 1e-6 / METHANOL_FID_RESPONSE * exhaust * 32.04 * METHANOL.lhv_j_per_kg
            else:
                lost += row["qm_THC_3"] / 1e3 * DIESEL_LHV
            fuel = blend_fuels([(METHANOL, methanol / (methanol + diesel)), (DIESEL_SURROGATE, diesel / (methanol + diesel))],
                               "mass", name="methanol with diesel pilot") if burns_methanol else DIESEL_SURROGATE
            points.append(Point(
                f"{table.stem} {trace.stem}", "TNO, methanol and diesel" if burns_methanol else "TNO, diesel", theta[part],
                np.asarray(signal.data, dtype=float)[part].mean(axis=1) * 1e5, fuel,
                geometry, rpm, energy / cycles, (methanol + diesel) / cycles, air / cycles, air / stoichiometric,
                1.0 - lost / energy, float("nan"), float("nan"), from_fuel_flow=("lambda", "efficiency")))
    return points


def _geometry(ratio: float) -> SliderCrankGeometry:
    return SliderCrankGeometry(bore_m=0.075, stroke_m=0.1132, conrod_m=0.220, compression_ratio=ratio)


def engine_case(point: Point, model: WallHeatTransfer | None, *, mass: float = 1.0, gain: float = 1.0,
                level: float = 0.0, tdc: float = 0.0, wall: float = 0.0) -> EngineCase:
    """Case of a point (residual gas 3 % of the fresh charge, wall 450 K)."""
    return EngineCase(
        name=point.name, source="test_bench", geometry=point.geometry, wall_heat_transfer=model,
        operating_point=OperatingPoint(rpm=point.rpm, fuel=point.fuel, lambda_air=point.lambda_air, intake_valve_closing_deg=-140.0,
                                       exhaust_valve_opening_deg=130.0, wall_temperature_k=450.0 + wall,
                                       # Mass with the measured fuel energy; the surrogate has its own heating value.
                                       fuel_mass_per_cycle_kg=point.fuel_energy / point.fuel.lhv_j_per_kg,
                                       residual_mass_fraction=0.03 / 1.03, trapped_mass_kg=1.03 * mass * (point.fuel_mass + point.air_mass)),
        trace=CycleTrace(point.theta + tdc, point.pressure * gain + level),
        scalars={"combustion_efficiency": point.combustion_efficiency})


def balance(point: Point, model: WallHeatTransfer | None, *, fuel: float = 1.0, **variation: float) -> dict[str, float]:
    """Heat release and wall loss as fractions of the fuel energy; ``fuel`` is an error of the fuel flow."""
    point = point.with_fuel_flow(fuel)
    case, energy = engine_case(point, model, **variation), point.fuel_energy
    values = compute_cycle_metrics(case, combustion_window_deg=WINDOW).values
    released = values["q_gross"] / energy
    return {"released": released, "not explained": point.combustion_efficiency - released,
            "wall": values["wall_heat_loss"] / energy, "ca50": values["ca50"], "imep": values["imep_gross"] / 1e5,
            "net": values["imep_net"] * case.geometry.displaced_volume_m3 / energy}


def energy_row(p: Point) -> dict[str, float | str]:
    """Energy balance of a point with the combined standard uncertainty of the assumptions."""
    model = WallHeatTransfer("hohenberg")
    without, loss = balance(p, None), balance(p, model)
    changes = [balance(p, model, **v)["not explained"] - loss["not explained"] for v in VARIATIONS.values()]
    changes.append(UNBURNED_UNCERTAINTY * (1.0 - p.combustion_efficiency))
    needed = (p.combustion_efficiency - without["released"]) / (loss["released"] - without["released"])
    published = np.isfinite(p.net_efficiency)
    return {
        "point": p.name, "series": p.series, "lambda": p.lambda_air, "gross IMEP [bar]": without["imep"],
        "net efficiency [%]": 100 * without["net"] if published else float("nan"), "published [%]": 100 * p.net_efficiency,
        "combustion efficiency [%]": 100 * p.combustion_efficiency, "heat release, no wall loss [%]": 100 * without["released"],
        "heat release, Hohenberg [%]": 100 * loss["released"], "wall loss [%]": 100 * loss["wall"],
        "not explained [%]": 100 * loss["not explained"],
        "standard uncertainty [%]": 100 * float(np.linalg.norm(changes)), "wall-loss factor that closes": needed,
        "CA50 [deg]": loss["ca50"], "published CA50 [deg]": p.ca50}


def calibration_point(p: Point) -> CalibrationPoint:
    """Factor of a single point with the effect of the same assumed uncertainties.

    An error of the fuel flow changes values that the case does not derive from the fuel mass, such as
    the combustion efficiency. The factor is therefore fitted again to the point with other fuel flows.
    """
    def fit(point: Point, uncertainty: CalibrationUncertainty | None = None) -> CalibrationPoint:
        return calibrate_wall_heat_transfer(engine_case(point, WallHeatTransfer("hohenberg")), uncertainty=uncertainty,
                                            combustion_window_deg=WINDOW).points[0]

    uncertainty = CalibrationUncertainty(
        trapped_mass_relative=0.05, wall_temperature_k=50.0, combustion_efficiency=UNBURNED_UNCERTAINTY * (1.0 - p.combustion_efficiency),
        pressure=PressureMeasurementUncertainty(tdc_offset_deg=0.1, pegging_offset_pa=5.0e3, gain_relative=0.01))
    more, less = (fit(p.with_fuel_flow(1.0 + sign * FUEL_UNCERTAINTY)).multiplier for sign in (1.0, -1.0))
    fitted = fit(p, uncertainty)
    return replace(fitted, contributions={"fuel_mass": (more - less) / 2.0, **fitted.contributions})


def left_out(points: list[Point]) -> list[tuple[str, Point, list[Point]]]:
    """Every prediction: what is left out of the fit, the predicted point, and the points of the fit."""
    jobs = []

    def add(name: str, engine: str, key: Callable[[Point], str]) -> None:
        part = [p for p in points if p.series.startswith(engine)]
        jobs.extend((name, p, [q for q in part if key(q) != key(p)]) for p in part)

    add("RWTH, ethanol: one point", "RWTH, ethanol", lambda p: p.name)
    add("RWTH, ethanol: one load", "RWTH, ethanol", lambda p: p.group)
    add("RWTH: one fuel", "RWTH", lambda p: p.series)
    add("TNO, diesel: one point", "TNO, diesel", lambda p: p.name)
    add("TNO, methanol and diesel: one point", "TNO, methanol", lambda p: p.name)
    add("TNO, methanol and diesel: one sweep", "TNO, methanol", lambda p: p.group)
    add("TNO: one fuel", "TNO", lambda p: p.series)
    return jobs


def prediction_data_sets(name: str) -> tuple[str, ...]:
    """Data sets that a prediction of :func:`left_out` needs."""
    if name.startswith("TNO"):
        return (HEAVY_DUTY,)
    return (ORIENTATION, AUTOIGNITION) if name == "RWTH: one fuel" else (ORIENTATION,)


def prediction_row(job: tuple[str, Point, list[Point]], fits: dict[str, CalibrationPoint]) -> dict[str, float | str]:
    """Energy residual of a point with the factor fitted to other points, and its uncertainty.

    The factor is the common one of ``calibrate_wall_heat_transfer``: the mean of the single
    factors, weighted with the squared sensitivities. The two uncertainties treat every input
    error as shared by all points or as independent from point to point.
    """
    name, point, others = job
    own, used = fits[point.name], [fits[q.name] for q in others]
    weights = np.array([f.sensitivity**2 for f in used])
    weights /= weights.sum()
    factor = float(weights @ [f.multiplier for f in used])
    residual, uncalibrated = (point.combustion_efficiency - balance(point, WallHeatTransfer("hohenberg", multiplier=m))["released"]
                              for m in (factor, 1.0))
    sources = {k: (c, weights * [f.contributions[k] for f in used]) for k, c in own.contributions.items()}
    shared = np.linalg.norm([c - np.sum(rest) for c, rest in sources.values()])
    independent = np.linalg.norm([np.hypot(c, np.linalg.norm(rest)) for c, rest in sources.values()])
    return {"left out": name, "point": point.name, "gross IMEP [bar]": own.imep_gross_pa / 1e5, "points in the fit": len(others),
            "factor of the fit": factor, "own factor": own.multiplier, "residual [%]": 100 * residual,
            "u, shared errors [%]": 100 * own.sensitivity * float(shared),
            "u, independent errors [%]": 100 * own.sensitivity * float(independent),
            "residual, uncalibrated [%]": 100 * uncalibrated}


def prediction_summary(table: pd.DataFrame) -> pd.DataFrame:
    """Range and root mean square of the predicted residuals."""
    rows = []
    for name, part in table.groupby("left out", sort=False):
        residual = part["residual [%]"]
        rows.append({
            "left out": name, "points": len(part), "lowest factor": part["factor of the fit"].min(),
            "highest factor": part["factor of the fit"].max(), "lowest [%]": residual.min(), "highest [%]": residual.max(),
            "rms [%]": np.sqrt((residual**2).mean()), "rms, uncalibrated [%]": np.sqrt((part["residual, uncalibrated [%]"]**2).mean()),
            **{f"beyond 2 u, {kind}": int((residual.abs() > 2.0 * part[f"u, {kind} errors [%]"]).sum()) for kind in ("shared", "independent")}})
    return pd.DataFrame(rows)


def orifice_table(chambers: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, float]]) -> pd.DataFrame:
    """Discharge coefficient and residual of the orifice model for different compression windows."""
    rows = []
    for name, (theta, pre, main, mass) in chambers.items():
        volume = _geometry(17.6).evaluate(theta).volume_m3 - CHAMBER.volume_m3
        for start in (-150.0, -120.0, -100.0, -80.0, -60.0):
            fit = estimate_pressure_offset(theta, pre, main, volume, CHAMBER, rpm=2000.0, trapped_mass_kg=mass,
                                           mixture=make_reactant_mixture(METHANOL, 2.9), window_deg=(start, -30.0))
            rows.append({"jet fuel": name, "window start [deg]": start, "discharge coefficient": fit.effective_discharge_coefficient,
                         "offset [mbar]": fit.offset_pa / 100.0, "residual [mbar]": fit.residual_rms_pa / 100.0,
                         "largest difference [mbar]": float(np.interp(-30.0, theta, main - pre)) / 100.0})
    return pd.DataFrame(rows)


def jet_fuel_row(job: tuple[str, float, bool], root: Path, chambers: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, float]],
                 lambdas: dict[str, float]) -> dict[str, float | str]:
    """Pre-chamber heat release with its own fuel (``fuelled``) or with one charge for both volumes."""
    name, offset, fuelled = job
    theta, pre, main, mass = chambers[name]
    part = (theta >= -180.0) & (theta <= 130.0)
    theta, pre, main = theta[part], pre[part] - offset, main[part]
    published = _table(root / AUTOIGNITION / "Figure_6_AFRvar_PCfueling.csv", name.lower())
    row = published[int(np.argmin(np.abs(published[:, 0] - lambdas[name])))]
    fuel, latent_heat = JET_FUELS[name]
    fuelling = PreChamberFuelling(fuel, row[3] * 1e-6, -row[1], row[1] - row[2], JET_FUEL_TEMPERATURE_K, latent_heat)
    chamber = replace(CHAMBER, discharge_coefficient=JET_DISCHARGE_COEFFICIENT)
    volume, residual = _geometry(17.6).evaluate(theta).volume_m3 - CHAMBER.volume_m3, 0.03 / 1.03
    lam = main_charge_lambda(lambdas[name], mass, PREMIXED_METHANOL, fuelling, burned_gas_mass_fraction=residual) if fuelled else lambdas[name]
    unburned, burned = make_reactant_mixture(PREMIXED_METHANOL, lam, burned_gas_mass_fraction=residual), make_product_mixture(PREMIXED_METHANOL, lam)
    if fuelled:
        result = analyze_fuelled_pre_chamber(theta, pre, main, volume, chamber, fuelling, rpm=2000.0, main_unburned=unburned,
                                             main_burned=burned, main_fuel=PREMIXED_METHANOL, main_lambda_air=lam, trapped_mass_kg=mass)
    else:
        result = analyze_pre_chamber(theta, pre, main, volume, chamber, rpm=2000.0, mixture_pc=unburned, mixture_mc=unburned,
                                     burned_mixture=burned, trapped_mass_kg=mass)
    released = cumulative_trapezoid(result.dq_pc_gross_j_per_deg, theta, initial=0)
    start = int(np.argmax(released > 0.1 * float(np.interp(-5.0, theta, released))))  # 10 % of the heat until 5 deg before TDC
    extra = 0.0 if result.pre_chamber_fuel_fraction is None else float(result.pre_chamber_fuel_fraction[start])
    heating_value = (1.0 - extra) * PREMIXED_METHANOL.lhv_j_per_kg / (1.0 + lam * PREMIXED_METHANOL.stoichiometric_afr) + extra * fuel.lhv_j_per_kg
    return {"jet fuel": name, "own fuel": "yes" if fuelled else "no", "offset [mbar]": offset / 100.0,
            "lambda, main charge": lam, "10 % burned [deg]": float(theta[start]),
            "lambda, pre-chamber": lam if result.pre_chamber_lambda is None else float(result.pre_chamber_lambda[start]),
            "lambda, pre-chamber at -19 deg": lam if result.pre_chamber_lambda is None else float(np.interp(-19.0, theta, result.pre_chamber_lambda)),
            "published lambda": row[5], "mass [mg]": 1e6 * float(result.pre_chamber_mass_kg[start]),
            "fuel energy [J]": heating_value * float(result.pre_chamber_mass_kg[start]),
            "released before -20 deg [J]": float(np.interp(-20.0, theta, released)),
            "released before -5 deg [J]": float(np.interp(-5.0, theta, released))}


def filled_pressure(theta: np.ndarray, main: np.ndarray, volume: np.ndarray, mass: float, gas: NASAGasMixture, cd: float) -> np.ndarray:
    """Pressure of the rigid, adiabatic pre-chamber that fills through the orifices [Pa]."""
    r, temperature = gas.specific_gas_constant, main * (volume + CHAMBER.volume_m3) / (mass * gas.specific_gas_constant)
    gamma = gas.gamma(temperature)

    def rate(angle: float, y: np.ndarray) -> list[float]:
        p, t, g = (float(np.interp(angle, theta, a)) for a in (main, temperature, gamma))
        flow = float(orifice_mass_flow(p, t, min(float(y[0]), p), gamma=g, r_specific=r, flow_area_m2=CHAMBER.flow_area_m2,
                                       discharge_coefficient=cd))
        return [g * r * t / CHAMBER.volume_m3 * flow / 12000.0]  # 12000 deg/s at 2000 rev/min

    return solve_ivp(rate, (theta[0], theta[-1]), [main[0]], t_eval=theta, method="LSODA", rtol=1e-7, atol=10.0, max_step=0.5).y[0]


def plot(table: pd.DataFrame, chambers: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, float]], path: Path) -> None:
    """Energy balance per point, and measured against modelled pressure difference."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(9.0, 3.9), constrained_layout=True)
    FigureCanvasAgg(fig)
    left, right = fig.subplots(1, 2, width_ratios=(1.2, 1.0))
    for (series, rows), color, marker in zip(table.groupby("series"), ("#004488", "#DDAA33", "#BB5566", "#777777"), "osD^"):
        left.plot(rows["gross IMEP [bar]"], rows["not explained [%]"], marker, color=color, ms=5.5, mec="white", mew=0.6,
                  label=f"{series} ({len(rows)})")
    limit = 2.0 * table["standard uncertainty [%]"].mean()
    left.axhspan(-limit, limit, color="#DDDDDD", alpha=0.6, lw=0, label="Expanded uncertainty (k = 2)")
    left.axhline(0.0, color="#555555", lw=0.8)
    left.set(xlim=(0.0, 17.0), ylim=(-8.0, 20.0), xlabel="Gross IMEP [bar]", ylabel="Fuel energy not explained [%]")
    left.grid(True, lw=0.4, alpha=0.5)
    left.legend(loc="upper right", fontsize=8)
    theta, pre, main, mass = chambers["Methanol"]
    volume, gas = _geometry(17.6).evaluate(theta).volume_m3 - CHAMBER.volume_m3, make_reactant_mixture(METHANOL, 2.9)
    fit = estimate_pressure_offset(theta, pre, main, volume, CHAMBER, rpm=2000.0, trapped_mass_kg=mass, mixture=gas, window_deg=(-100.0, -30.0))
    part = (theta >= -120.0) & (theta <= -20.0)
    model = filled_pressure(theta[part], main[part], volume[part], mass, gas, fit.effective_discharge_coefficient)
    right.plot(theta[part], (main - pre + fit.offset_pa)[part] / 1e5, color="#004488", lw=2.0, label="Measured, mean of 200 cycles")
    right.plot(theta[part], (main[part] - model) / 1e5, "--", color="#BB5566", lw=1.8,
               label=f"Orifice model, $C_D$ = {fit.effective_discharge_coefficient:.2f}")
    right.set(xlabel="Crank angle [deg ATDC]", ylabel="Main minus pre-chamber pressure [bar]")
    right.grid(True, lw=0.4, alpha=0.5)
    right.legend(loc="upper left", fontsize=8)
    fig.savefig(path, dpi=200)


def main() -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Energy balance and pre-chamber flow of measured engines.")
    parser.add_argument("--data", type=Path, required=True, help="Directory of the data sets.")
    parser.add_argument("--download", action="store_true", help="Download the data sets first (about 315 MB).")
    parser.add_argument("--out", type=Path, default=Path("open_energy_balance"), help="Output directory.")
    args = parser.parse_args()
    missing = provide(args.data, DATA_SETS, download=args.download)
    args.out.mkdir(parents=True, exist_ok=True)
    write_status(args.out / "data_sets.csv", DATA_SETS, missing)
    points, chambers = {}, {}
    if ORIENTATION not in missing:
        points[ORIENTATION] = orientation_points(args.data)
    if AUTOIGNITION not in missing:
        points[AUTOIGNITION], chambers = autoignition_points(args.data)
    if HEAVY_DUTY not in missing:
        points[HEAVY_DUTY] = heavy_duty_points(args.data)
    rows = [(name, point) for name, part in points.items() for point in part]
    if not rows:
        return DATA_MISSING
    jet = pd.DataFrame()
    with ProcessPoolExecutor() as pool:
        everything = [point for _, point in rows]
        table = pd.DataFrame(list(pool.map(energy_row, everything)))
        fits = dict(zip((p.name for p in everything), pool.map(calibration_point, everything)))
        jobs = [job for job in left_out(everything) if not missing.keys() & set(prediction_data_sets(job[0]))]
        prediction = pd.DataFrame(list(pool.map(partial(prediction_row, fits=fits), jobs)))
        if chambers:
            lambdas = {name: p.lambda_air for name, p in zip(chambers, points[AUTOIGNITION])}
            cases = [(name, offset, own) for name in chambers for own in (True, False) for offset in JET_OFFSETS_PA]
            jet = pd.DataFrame(list(pool.map(partial(jet_fuel_row, root=args.data, chambers=chambers, lambdas=lambdas), cases)))
    table.insert(0, "data_set", [name for name, _ in rows])
    table.to_csv(args.out / "energy.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", None):
        print(table.drop(columns=["data_set", "series"]).to_string(index=False, float_format="{:.3g}".format))
        if jobs:
            prediction.insert(0, "data_set", ["+".join(prediction_data_sets(name)) for name, *_ in jobs])
            prediction.to_csv(args.out / "prediction.csv", index=False)
            print(prediction_summary(prediction).to_string(index=False, float_format="{:.3g}".format))
    if chambers:
        orifice = orifice_table(chambers)
        orifice.insert(0, "data_set", AUTOIGNITION)
        orifice.to_csv(args.out / "orifice.csv", index=False)
        print(orifice.drop(columns="data_set").to_string(index=False, float_format="{:.3g}".format))
        jet.insert(0, "data_set", AUTOIGNITION)
        jet.to_csv(args.out / "jet_fuel.csv", index=False)
        print(jet.drop(columns="data_set").to_string(index=False, float_format="{:.3g}".format))
        plot(table, chambers, args.out / "open_energy_balance.png")
    return DATA_MISSING if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
