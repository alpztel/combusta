"""Energy balance of a heavy-duty hydrogen engine at two operating points.

Single-cylinder spark-ignition engine with direct injection of hydrogen, 131 mm bore, 1800 rev/min
(Panesar, 2026). The data set (CC BY 4.0, doi:10.6084/m9.figshare.33297486) holds the mean cylinder
pressure of two points and the flows, exhaust gas, and burn angles of six.

An excerpt is part of the repository, so the evaluation needs no download:

    python examples/hydrogen_engine.py

``--rebuild FILE`` repeats the excerpt from the published workbook. ``docs/validation.md`` discusses the
results.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
import pandas as pd

from combusta import (
    HYDROGEN,
    CycleTrace,
    EngineCase,
    OperatingPoint,
    PeggingSettings,
    SliderCrankGeometry,
    WallHeatTransfer,
    compute_cycle_metrics,
    estimate_compression,
    peg_single_trace,
)

EXCERPT = Path(__file__).resolve().parents[1] / "tests" / "data" / "open_engines" / "brighton_hydrogen"
COLUMNS = {
    "speed [rpm]": "DynoSpeed_Avg", "fuel flow [kg/h]": "gFuel_Avg", "air flow [kg/h]": "qNozzleMassFlowTotal_Avg", "O2 [%]": "DirectO2_Avg",
    "spark timing [deg BTDC]": "F2ECU_Spark_TimingBTDC_Avg", "wall temperature [degC]": "tHead_Near_Bore_Avg", "intake pressure [kPa]": "MAPAverageRTAvg_Avg",
    "gross IMEP [bar]": "Cyl1IMEPRT_Avg", "peak pressure [bar]": "Cyl1PeakRT_Avg", "CA10 [deg]": "Cyl1CA10RT_Avg", "CA50 [deg]": "Cyl1CA50RT_Avg",
    "CA90 [deg]": "Cyl1CA90RT_Avg", "heat release [J]": "Cyl1HRTOTRT_Avg",
}

# Bore, stroke, and compression ratio are published by Ricardo for this engine. The connecting rod is
# not stated; 258.7 mm reproduces the volume column of the workbook within 0.6 cm³ of 2.3 litres.
GEOMETRY = SliderCrankGeometry(bore_m=0.131, stroke_m=0.158, conrod_m=0.2587, compression_ratio=12.6)
IVC, EVO = -125.0, 150.0  # deg ATDC
WINDOW_END = 110.0  # deg ATDC, end of the evaluation
O2_IN_AIR = 1.0 / 4.773
RESIDUAL = 0.03  # assumed mass of residual gas per mass of fresh charge
# Unburned hydrogen is not part of the data. A later study of the authors on the engine reports 0.02 to
# 0.37 g/kWh (doi:10.2139/ssrn.6613168), which is 0.03 to 0.6 % of the fuel.
COMBUSTION_EFFICIENCY, COMBUSTION_UNCERTAINTY = 0.997, 0.003
# Standard uncertainties of the inputs; the data set states none, so all of them are assumed.
VARIATIONS = {"fuel flow 3 %": {"fuel": 1.03}, "trapped mass 10 %": {"mass": 1.10}, "pressure gain 1 %": {"gain": 1.01},
              "pressure level 150 mbar": {"level": 1.5e4}, "TDC 0.2 deg": {"tdc": 0.2}, "wall temperature 50 K": {"wall": 50.0}}


def rebuild(workbook: Path) -> None:
    """Write ``points.csv`` and ``pressure.csv`` from the published workbook."""
    from open_engine_data import read_xlsx  # pyrefly: ignore[missing-import]

    sheets = read_xlsx(workbook)
    table = next(rows for rows in sheets.values() if any("DynoSpeed_Avg" in row.values() for row in rows))
    header = next(row for row in table if "DynoSpeed_Avg" in row.values())
    column = {str(name): i for i, name in header.items()}
    named = {str(row[column["File Identification"]]): row for row in table if str(row.get(column["File Identification"])).startswith("ETR")}
    points = pd.DataFrame({new: {name: float(row[column[old]]) for name, row in named.items()} for new, old in COLUMNS.items()})
    points.round(4).to_csv(EXCERPT / "points.csv", index_label="point", lineterminator="\n")
    traces = {}
    for name in named:
        if name not in sheets:
            continue
        rows = sheets[name]
        first = next(i for i, row in enumerate(rows) if row.get(3) == "Pressure (bar)") + 1
        pressure = np.array([float(row[3]) for row in rows[first:first + 7200]])
        traces[name] = pressure[1800:5401:5]  # every 0.5 deg; sample 3600 is TDC
    index = pd.Index(np.arange(-180.0, 180.5, 0.5), name="deg ATDC")
    pd.DataFrame(traces, index=index).to_csv(EXCERPT / "pressure.csv", float_format="%.4f", lineterminator="\n")


def excess_air(o2: float) -> float:
    """λ from the volume share of O2 in the dry exhaust gas of completely burned hydrogen."""
    demand = 0.5  # mol O2 per mol H2; dry exhaust gas: λ·demand/x_O2 - demand
    return (demand - demand * o2) / (demand - demand * o2 / O2_IN_AIR)


def balance(row: pd.Series, theta: NDArray[np.float64], pressure: NDArray[np.float64], model: WallHeatTransfer | None, *,
            fuel: float = 1.0, mass: float = 1.0, gain: float = 1.0, level: float = 0.0, tdc: float = 0.0, wall: float = 0.0) -> dict[str, float]:
    """Heat release and wall loss of the mean cycle as fractions of the fuel energy."""
    cycles_per_hour, start = row["speed [rpm]"] / 2.0 * 60.0, -row["spark timing [deg BTDC]"]
    hydrogen, air = fuel * row["fuel flow [kg/h]"] / cycles_per_hour, row["air flow [kg/h]"] / cycles_per_hour
    case = EngineCase(
        name=str(row.name), source="test_bench", geometry=GEOMETRY, wall_heat_transfer=model,
        operating_point=OperatingPoint(
            rpm=row["speed [rpm]"], fuel=HYDROGEN, lambda_air=air / hydrogen / HYDROGEN.stoichiometric_afr,
            trapped_mass_kg=mass * (1.0 + RESIDUAL) * (hydrogen + air), fuel_mass_per_cycle_kg=hydrogen,
            residual_mass_fraction=RESIDUAL / (1.0 + RESIDUAL), wall_temperature_k=row["wall temperature [degC]"] + 273.15 + wall,
            ignition_timing_deg=start, intake_valve_closing_deg=IVC, exhaust_valve_opening_deg=EVO),
        trace=CycleTrace(theta + tdc, pressure * gain + level))
    values = compute_cycle_metrics(case, combustion_window_deg=(start, WINDOW_END)).values
    return {"released": values["heat_release_fraction"], "ca50": values["ca50"], "imep": values["imep_gross"] / 1e5}


def balance_table(points: pd.DataFrame, traces: pd.DataFrame) -> pd.DataFrame:
    """Energy balance with the combined standard uncertainty of the inputs."""
    theta, rows = traces.index.to_numpy(dtype=np.float64), []
    for name, row in points.iterrows():
        if name not in traces:
            continue
        pressure = traces[str(name)].to_numpy(dtype=np.float64) * 1e5
        without, loss = (balance(row, theta, pressure, model) for model in (None, WallHeatTransfer("hohenberg")))
        changes = [balance(row, theta, pressure, WallHeatTransfer("hohenberg"), **v)["released"] - loss["released"] for v in VARIATIONS.values()]
        level = peg_single_trace(theta, pressure, PeggingSettings("polytropic", window_deg=(-110.0, -30.0), polytropic_exponent=1.36), GEOMETRY)
        rows.append({
            "point": name, "gross IMEP [bar]": loss["imep"], "published IMEP [bar]": row["gross IMEP [bar]"],
            "heat release, no wall loss [%]": 100 * without["released"], "heat release, Hohenberg [%]": 100 * loss["released"],
            "not explained [%]": 100 * (COMBUSTION_EFFICIENCY - loss["released"]),
            "standard uncertainty [%]": 100 * float(np.linalg.norm([*changes, COMBUSTION_UNCERTAINTY])),
            "wall-loss factor that closes": (COMBUSTION_EFFICIENCY - without["released"]) / (loss["released"] - without["released"]),
            "CA50, no wall loss [deg]": without["ca50"], "CA50, Hohenberg [deg]": loss["ca50"], "published CA50 [deg]": row["CA50 [deg]"],
            "estimated compression ratio": estimate_compression(theta, pressure, GEOMETRY, window_deg=(-110.0, -30.0)).compression_ratio,
            "offset for an exponent of 1.36 [kPa]": float(level.trace.pressure_pa[0] - pressure[0]) / 1e3})
    return pd.DataFrame(rows)


def flow_table(points: pd.DataFrame) -> pd.DataFrame:
    """λ from the flows and from the exhaust gas, which was measured apart from them."""
    flows = points["air flow [kg/h]"] / points["fuel flow [kg/h]"] / HYDROGEN.stoichiometric_afr
    exhaust = points["O2 [%]"].map(lambda o2: excess_air(o2 / 100.0))
    fuel_energy = points["fuel flow [kg/h]"] / (points["speed [rpm]"] * 30.0) * HYDROGEN.lhv_j_per_kg  # J per cycle
    return pd.DataFrame({"gross IMEP [bar]": points["gross IMEP [bar]"], "lambda, flows": flows, "lambda, dry exhaust O2": exhaust,
                         "fuel flow that would agree / measured": flows / exhaust,
                         "published heat release / fuel energy [%]": 100 * points["heat release [J]"] / fuel_energy}).reset_index()


def main() -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Energy balance of a heavy-duty hydrogen engine.")
    parser.add_argument("--rebuild", type=Path, help="Repeat the excerpt from this published workbook (.xlsx).")
    parser.add_argument("--out", type=Path, help="Output directory for the tables.")
    args = parser.parse_args()
    if args.rebuild:
        rebuild(args.rebuild)
    points, traces = pd.read_csv(EXCERPT / "points.csv", index_col="point"), pd.read_csv(EXCERPT / "pressure.csv", index_col=0)
    with pd.option_context("display.width", 260, "display.max_columns", None):
        for name, table in {"energy": balance_table(points, traces), "flows": flow_table(points)}.items():
            print(table.to_string(index=False, float_format="{:.3f}".format), "\n")
            if args.out:
                args.out.mkdir(parents=True, exist_ok=True)
                table.to_csv(args.out / f"{name}.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
