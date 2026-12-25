"""Four more open engine data sets: a six-cylinder diesel engine, a pre-chamber engine, and two
single-cylinder diesel engines.

    python examples/more_open_engines.py --data DIR --download   # about 15 MB, checksums verified
    python examples/more_open_engines.py --data DIR              # imep.csv, balance.csv, and motored.csv

``docs/validation.md`` cites the data sets and discusses the results. Three of them are published
under CC BY 4.0. The recordings of the University of Kansas are part of a GPL-3.0 repository; they are
downloaded and evaluated here, but no part of them is distributed with Combusta.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from open_data import DataFile, _provide  # pyrefly: ignore[missing-import]
from open_engine_data import read_xlsx  # pyrefly: ignore[missing-import]
import pandas as pd
from scipy.integrate import trapezoid

from combusta import (
    DIESEL_SURROGATE,
    CycleTrace,
    EngineCase,
    Fuel,
    OperatingPoint,
    PeggingSettings,
    SliderCrankGeometry,
    WallHeatTransfer,
    blend_fuels,
    compute_cycle_metrics,
    compute_imep,
    estimate_compression,
    peg_single_trace,
    verify_tdc_phasing,
)

DEERE, SIGMA, MOTORED, KANSAS = "pmc_PMC7711216", "mendeley_zkhcbbgnz8", "mendeley_zbvxn7dpc7", "github_depcik"
_PMC = "https://pmc-oa-opendata.s3.amazonaws.com/PMC7711216.1/"
_MENDELEY = "https://data.mendeley.com/public-files/datasets/"
_GITHUB = "https://raw.githubusercontent.com/depcik/heat-release/036d71c00581c7d82a8174386f4b54023409dae7/"
FILES = (
    DataFile(DEERE, "mmc1.xlsx", 1008113, "426d2ba2cdf4c30bf6691291f7ae7db33b1eee7ca1b79d15cdb4c6c4e37b037b", _PMC + "mmc1.xlsx"),
    DataFile(DEERE, "mmc2.xlsx", 4097073, "82cf4d385f38c2ff6fd0d6b0aeb527a081963ae4a43c8aeac2f65fabf317f20c", _PMC + "mmc2.xlsx"),
    DataFile(SIGMA, "Research Data.xlsx", 1535435, "17e6eb65c150da806e2160023886e29a12afc033073d9a9e4d17d841c90ab560",
             _MENDELEY + "zkhcbbgnz8/files/b3f3d348-9c1c-4dd7-8d92-e90b6d14070b/file_downloaded"),
    DataFile(MOTORED, "P.xlsx", 421301, "cee83ca3e324ddfd1819a4d0e9fa99284942ebf0c11612a5f10aa65687dd5e0f",
             _MENDELEY + "zbvxn7dpc7/files/81b625d5-4666-4cf9-8af1-b42e89222974/file_downloaded"),
    DataFile(KANSAS, "18.0NM_DME_ULSD_18ESRRaw.txt", 2018221, "bdf180f4fce17b5c6930f3b6f043b0a2ead9b0c553ffa1d22fa462f22fc61881", _GITHUB + "18.0NM_DME_ULSD_18ESRRaw.txt"),
    DataFile(KANSAS, "YanmarL100vMotoringv2014.txt", 1793526, "f0d17ef2953dbb34ecbcb3795d9ed671c4299f6a15706762a2277063198eaa5c", _GITHUB + "YanmarL100vMotoringv2014.txt"),
)
MENDELEY_FILES = {SIGMA: "Research Data.xlsx", MOTORED: "P.xlsx"}

DEERE_GEOMETRY = SliderCrankGeometry(bore_m=0.106, stroke_m=0.127, conrod_m=0.203, compression_ratio=17.0)
DEERE_LOADS = (12, 25, 50, 75, 100)  # %
DEERE_FUEL = dict(zip(DEERE_LOADS, (5.65, 8.97, 15.41, 21.91, 29.24)))  # kg/h, all six cylinders
DEERE_INJECTION = dict(zip(DEERE_LOADS, (-6.50, -6.00, -3.27, -3.08, -2.78)))  # deg ATDC
DEERE_LHV = 42.5e6  # J/kg, from the published BSFC and thermal efficiency
CO_LHV = 10.1e6  # J/kg
CYCLES_PER_HOUR = 1800.0 / 2.0 * 60.0
# Bore, stroke, and connecting rod are not part of the data set. The IMEP depends on the ratio of rod
# to stroke only; the compression ratio does not matter.
SIGMA_GEOMETRY = SliderCrankGeometry(bore_m=0.079, stroke_m=0.0814, conrod_m=0.137, compression_ratio=11.0)
MOTORED_GEOMETRY = SliderCrankGeometry(bore_m=0.102, stroke_m=0.116, conrod_m=0.230, compression_ratio=16.0)
KANSAS_GEOMETRY = SliderCrankGeometry(bore_m=0.086, stroke_m=0.075, conrod_m=0.118, compression_ratio=21.2)
DIMETHYL_ETHER = Fuel(name="dimethyl ether", carbon_atoms=2.0, hydrogen_atoms=6.0, oxygen_atoms=1.0, lhv_j_per_kg=28.4e6)
PEG_WINDOW, PEG_EXPONENT = (-100.0, -30.0), 1.35
# Standard uncertainties assumed for the balance; the data set states none.
VARIATIONS = {"fuel flow 2 %": {"fuel": 1.02}, "trapped mass 10 %": {"mass": 1.10}, "pressure gain 1 %": {"gain": 1.01},
              "polytropic exponent 0.02": {"exponent": 0.02}, "TDC 0.2 deg": {"tdc": 0.2}, "wall temperature 50 K": {"wall": 50.0}}


def provide(root: Path, *, download: bool) -> None:
    """Check the files, and if wanted fetch them from PubMed Central, Mendeley Data, and GitHub."""
    missing: dict[str, str] = {}
    for file in FILES:
        _provide(root, file, download, missing)
    if missing:
        raise SystemExit("\n".join(f"NOT AVAILABLE: {name}: {reason}" for name, reason in missing.items()))


def _numbers(rows: list[dict[int, object]], columns: int) -> np.ndarray:
    """Rows whose first cell is a number, with missing cells as nan."""
    return np.array([[float(v) if isinstance(v := row.get(i), float) else np.nan for i in range(columns)]
                     for row in rows if isinstance(row.get(0), float)])


# ---------------------------------------------------------------------------- six-cylinder diesel engine
@dataclass(frozen=True)
class Load:
    """One load of the six-cylinder engine: 18 traces (three tests, six cylinders) and their published IMEP."""

    percent: int
    theta: np.ndarray
    pressure: np.ndarray
    imep: np.ndarray
    lambda_air: float
    combustion_efficiency: float


def excess_air(o2: float, co2: float, fuel: Fuel = DIESEL_SURROGATE) -> float:
    """λ of a complete, lean combustion from the ratio of O2 to CO2 in the dry exhaust gas.

    A gain error that both analysers share cancels. Per carbon atom, the exhaust gas has one CO2 and
    (λ - 1)(1 + y/4 - z/2) O2.
    """
    per_carbon = 1.0 + fuel.hydrogen_atoms / fuel.carbon_atoms / 4.0 - fuel.oxygen_atoms / fuel.carbon_atoms / 2.0
    return 1.0 + o2 / co2 / per_carbon


def six_cylinder_loads(root: Path) -> list[Load]:
    """The 90 traces without test 3 at 25 % load, whose published values are the mean of tests 1 and 2."""
    results, traces = read_xlsx(root / DEERE / "mmc1.xlsx"), read_xlsx(root / DEERE / "mmc2.xlsx")
    table = results["PP IMEP MFB"]
    start = next(i for i, row in enumerate(table) if str(row.get(0)).startswith("Average IMEP"))
    imep = np.array([[float(row[c]) for c in range(1, 21)] for row in table[start + 1:start + 7]])  # kPa, columns: test 1, 2, 3, mean
    gas = {str(row.get(1)): [float(row[c]) for c in range(2, 7)] for row in results["Emission"] if row.get(0) in ("%", "ppmd")}
    loads = []
    for k, percent in enumerate(DEERE_LOADS):
        data = _numbers(traces[f"Load {percent}%"], 19)
        tests = (0, 1) if percent == 25 else (0, 1, 2)
        o2, co2, co, thc = (gas[name][k] for name in ("O2", "CO2", "CO", "THC"))
        # Carbon balance: moles of CO and unburned fuel (as CH1.92) per mole of CO2.
        unburned = (co * 1e-4 * 28.01 * CO_LHV + thc * 1e-4 * 13.94 * DEERE_LHV) / ((co2 + (co + thc) * 1e-4) * 13.94 * DEERE_LHV)
        loads.append(Load(percent, data[:, 0], np.hstack([data[:, 1 + 6 * t:7 + 6 * t] for t in tests]).T * 1e3,
                          np.concatenate([imep[:, 4 * k + t] for t in tests]) * 1e3, excess_air(o2, co2), 1.0 - unburned))
    return loads


def balance(load: Load, model: WallHeatTransfer | None, *, fuel: float = 1.0, mass: float = 1.0, gain: float = 1.0,
            exponent: float = 0.0, tdc: float = 0.0, wall: float = 0.0) -> dict[str, float]:
    """Heat release and wall loss of the mean cylinder as fractions of the fuel energy.

    The traces have no reference level, so the pressure level follows from a polytropic compression. The
    air mass follows from the fuel flow and λ of the exhaust gas, so an error of the fuel flow changes
    the trapped mass too; residual gas (3 %) and wall
    temperature (450 K) are assumed.
    """
    part = np.abs(load.theta) <= 180.0
    pegged = peg_single_trace(load.theta[part] + tdc, load.pressure[:, part].mean(axis=0) * gain,
                              PeggingSettings("polytropic", window_deg=PEG_WINDOW, polytropic_exponent=PEG_EXPONENT + exponent), DEERE_GEOMETRY)
    fuel_mass = fuel * DEERE_FUEL[load.percent] / 6.0 / CYCLES_PER_HOUR
    charge = 1.03 * fuel_mass * (1.0 + load.lambda_air * DIESEL_SURROGATE.stoichiometric_afr)
    start = DEERE_INJECTION[load.percent]
    case = EngineCase(
        name=f"{load.percent} % load", source="test_bench", geometry=DEERE_GEOMETRY, wall_heat_transfer=model,
        operating_point=OperatingPoint(rpm=1800.0, fuel=DIESEL_SURROGATE, lambda_air=load.lambda_air, trapped_mass_kg=charge * mass,
                                       residual_mass_fraction=0.03 / 1.03, wall_temperature_k=450.0 + wall, ignition_timing_deg=start,
                                       intake_valve_closing_deg=-140.0, exhaust_valve_opening_deg=130.0),
        trace=pegged.trace)
    values, energy = compute_cycle_metrics(case, combustion_window_deg=(start, 125.0)).values, fuel_mass * DEERE_LHV
    return {"released": values["q_gross"] / energy, "wall": values["wall_heat_loss"] / energy, "ca50": values["ca50"],
            "imep": values["imep_gross"] / 1e5, "offset": pegged.offset_pa / 1e3}


def balance_table(loads: list[Load]) -> pd.DataFrame:
    """Energy balance of every load with the combined standard uncertainty of the assumptions."""
    rows, model = [], WallHeatTransfer("hohenberg")
    for load in loads:
        without, loss = balance(load, None), balance(load, model)
        changes = [balance(load, model, **v)["released"] - loss["released"] for v in VARIATIONS.values()]
        rows.append({
            "load [%]": load.percent, "gross IMEP [bar]": loss["imep"], "lambda": load.lambda_air,
            "pressure offset [kPa]": loss["offset"], "combustion efficiency [%]": 100 * load.combustion_efficiency,
            "heat release, no wall loss [%]": 100 * without["released"], "heat release, Hohenberg [%]": 100 * loss["released"],
            "not explained [%]": 100 * (load.combustion_efficiency - loss["released"]),
            "standard uncertainty [%]": 100 * float(np.linalg.norm(changes)),
            "wall-loss factor that closes": (load.combustion_efficiency - without["released"]) / (loss["released"] - without["released"]),
            "sensitivity [%]": 100 * (loss["released"] - without["released"]), "CA50 [deg]": loss["ca50"]})
    table = pd.DataFrame(rows)
    # Leave one load out: the least-squares factor of the other four loads predicts the fifth.
    needed, sensitivity = (table[c].to_numpy(dtype=float) for c in ("wall-loss factor that closes", "sensitivity [%]"))
    residuals = []
    for i, load in enumerate(loads):
        others = np.arange(len(loads)) != i
        factor = float(np.average(needed[others], weights=sensitivity[others] ** 2))
        residuals.append(100 * (load.combustion_efficiency - balance(load, WallHeatTransfer("hohenberg", multiplier=factor))["released"]))
    table["residual with the factor of the other loads [%]"] = residuals
    return table


# ---------------------------------------------------------------------------- IMEP
def _imep(theta: np.ndarray, pressure: np.ndarray, geometry: SliderCrankGeometry) -> tuple[float, float]:
    """Gross and net IMEP [bar]."""
    result = compute_imep(theta, pressure, geometry.evaluate(theta).volume_m3, displaced_volume_m3=geometry.displaced_volume_m3)
    return result.imep_gross_pa / 1e5, result.imep_net_pa / 1e5


def pre_chamber_points(root: Path) -> list[tuple[str, np.ndarray, np.ndarray, float, float]]:
    """27 mean cycles with the published net IMEP and that of compression and expansion [bar]."""
    book = read_xlsx(root / SIGMA / MENDELEY_FILES[SIGMA])
    general, curves = book["Geral"], book["Curvas"]
    column = {str(name): i for row in general[:2] for i, name in reversed(row.items())}
    samples = _numbers(curves[5:], 6 * 27)  # after five header rows
    recorded = [row for row in general if isinstance(row.get(3), float)]  # with an engine speed; the others are means
    points, mode, load = [], "", 0.0
    for k, row in enumerate(recorded):
        mode, load = str(row.get(0) or mode), float(row.get(1) or load)
        points.append((f"{mode}, {load:g} bar, {k % 3 + 1}", samples[:, 6 * k], samples[:, 6 * k + 1] * 1e5,
                       float(row[column["IMP"]]), float(row[column["IMPH"]])))
    return points


def imep_table(root: Path, loads: list[Load]) -> pd.DataFrame:
    """Combusta against the published IMEP of 84 single-cylinder traces and 27 mean cycles."""
    rows = [{"engine": "six-cylinder diesel", "point": f"{load.percent} %, test {j // 6 + 1}, cylinder {j % 6 + 1}",
             "gross [bar]": _imep(load.theta, p, DEERE_GEOMETRY)[0], "published gross [bar]": published / 1e5,
             "net [bar]": float("nan"), "published net [bar]": float("nan")}
            for load in loads for j, (p, published) in enumerate(zip(load.pressure, load.imep))]
    for name, theta, pressure, net, gross in pre_chamber_points(root):
        own = _imep(theta, pressure, SIGMA_GEOMETRY)
        rows.append({"engine": "pre-chamber", "point": name, "gross [bar]": own[0], "published gross [bar]": gross,
                     "net [bar]": own[1], "published net [bar]": net})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------- motored traces
def _mean_trace(path: Path) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Mean of the 60 cycles of a text file of the Kansas data [deg ATDC, Pa]; doubled angles are dropped."""
    data = np.asarray(np.loadtxt(path), dtype=np.float64)
    data = data[np.r_[True, np.diff(data[:, 0]) > 0.0]]
    return data[:, 0], np.asarray(data[:, 1:].mean(axis=1) * 1e5, dtype=np.float64)


def motored_table(root: Path) -> pd.DataFrame:
    """Peak position and estimated compression ratio of the two motored recordings."""
    sheet = read_xlsx(root / MOTORED / MENDELEY_FILES[MOTORED])["Mot"]
    motored = np.array([value for row in sheet if isinstance(value := row.get(1), float)])
    traces = (("102 × 116 mm, 1500 rev/min", MOTORED_GEOMETRY, np.asarray(-144.5 + 0.25 * np.arange(motored.size), dtype=np.float64), motored),
              ("Yanmar, 1800 rev/min", KANSAS_GEOMETRY, *_mean_trace(root / KANSAS / "YanmarL100vMotoringv2014.txt")))
    rows = []
    for name, geometry, theta, pressure in traces:
        row: dict[str, float | str] = {"engine": name, "stated ratio": geometry.compression_ratio}
        row["peak [deg ATDC]"] = verify_tdc_phasing(theta, pressure, tolerance_deg=30.0).theta_pmax_deg
        for window in ((-100.0, -30.0), (-100.0, -15.0), (-80.0, -20.0)):
            row[f"ratio, {window[0]:g} to {window[1]:g}"] = estimate_compression(theta, pressure, geometry, window_deg=window).compression_ratio
        rows.append(row)
    return pd.DataFrame(rows)


def kansas_point(root: Path, shift: float) -> dict[str, float]:
    """The fired point of the Yanmar engine, with the crank angle shifted by ``shift`` degrees."""
    theta, pressure = _mean_trace(root / KANSAS / "18.0NM_DME_ULSD_18ESRRaw.txt")
    diesel, ether, air = (flow / 15.0 for flow in (0.193256e-3, 0.065004e-3, 5.814897e-3))  # kg per cycle, 1800 rev/min
    fuel = blend_fuels([(DIESEL_SURROGATE, diesel / (diesel + ether)), (DIMETHYL_ETHER, ether / (diesel + ether))], "mass")
    case = EngineCase(
        name="Yanmar", source="test_bench", geometry=KANSAS_GEOMETRY, wall_heat_transfer=WallHeatTransfer("hohenberg"),
        operating_point=OperatingPoint(
            rpm=1800.0, fuel=fuel, lambda_air=air / ((diesel + ether) * fuel.stoichiometric_afr), fuel_mass_per_cycle_kg=diesel + ether,
            trapped_mass_kg=1.03 * (diesel + ether + air), residual_mass_fraction=0.03 / 1.03, wall_temperature_k=400.0,
            intake_valve_closing_deg=-122.0, exhaust_valve_opening_deg=144.0, ignition_timing_deg=-9.6 + shift),
        trace=CycleTrace(theta + shift, pressure))
    metrics = compute_cycle_metrics(case, combustion_window_deg=(-9.6 + shift, 120.0))
    closed = (theta + shift >= -122.0) & (theta + shift <= 144.0)
    work = trapezoid(pressure[closed], KANSAS_GEOMETRY.evaluate(theta[closed] + shift).volume_m3)
    return {"shift [deg]": shift, "closed-cycle work [J]": float(work), "heat release / fuel energy [%]": 100 * metrics.values["heat_release_fraction"],
            "wall loss / fuel energy [%]": 100 * metrics.values["wall_heat_loss"] / case.operating_point.fuel_energy_per_cycle_j}


def main() -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Comparison with four more open engine data sets.")
    parser.add_argument("--data", type=Path, required=True, help="Directory of the data sets.")
    parser.add_argument("--download", action="store_true", help="Download the data sets first (about 15 MB).")
    parser.add_argument("--out", type=Path, default=Path("more_open_engines"), help="Output directory.")
    args = parser.parse_args()
    provide(args.data, download=args.download)
    loads = six_cylinder_loads(args.data)
    imep, energy, motored = imep_table(args.data, loads), balance_table(loads), motored_table(args.data)
    yanmar = pd.DataFrame([kansas_point(args.data, shift) for shift in (0.0, 0.4, 2.0)])
    args.out.mkdir(parents=True, exist_ok=True)
    for name, table in (("imep", imep), ("balance", energy), ("motored", motored), ("yanmar", yanmar)):
        table.to_csv(args.out / f"{name}.csv", index=False)
    imep["gross ratio"] = imep["gross [bar]"] / imep["published gross [bar]"]
    imep["net difference [bar]"] = imep["net [bar]"] - imep["published net [bar]"]
    with pd.option_context("display.width", 250, "display.max_columns", None, "display.max_rows", None):
        print(imep.groupby("engine")["gross ratio"].describe().to_string(float_format="{:.4f}".format))
        print(imep.loc[imep["engine"] == "pre-chamber", ["point", "net [bar]", "net difference [bar]"]].to_string(index=False, float_format="{:.3f}".format))
        for table in (energy, motored, yanmar):
            print(table.to_string(index=False, float_format="{:.4g}".format))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
