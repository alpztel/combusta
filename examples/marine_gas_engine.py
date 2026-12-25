"""Energy balance of a marine lean-burn natural-gas engine at 26 operating points.

Eight-cylinder spark-ignition engine of 170 mm bore at 1500 rev/min (Kiouranakis et al.), with sweeps
of load, excess air, spark timing, and intake temperature. The data set (CC BY 4.0,
doi:10.4121/b652d737-e6cd-4f9b-91b9-8c400e6dc72b) holds the pressure of four cylinders over 600 cycles,
the gas flow, and the exhaust gas; the article (CC BY 4.0, doi:10.1016/j.applthermaleng.2025.127509)
gives λ, the combustion efficiency, and a wall-loss factor for every point.

The mean cycles are part of the repository, so the evaluation needs no download:

    python examples/marine_gas_engine.py

``--rebuild DIR`` repeats the excerpt from the original files. It reads 26 of the files, 2.4 GB in all,
directly out of the 47 GB archive and needs bsdtar. ``docs/validation.md`` discusses the results.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import time
import urllib.error
import urllib.request

import numpy as np
from numpy.typing import NDArray
import pandas as pd
from scipy.io import loadmat

from combusta import (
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
)

EXCERPT = Path(__file__).resolve().parents[1] / "tests" / "data" / "open_engines" / "tudelft_gas_engine"
ARCHIVE = "https://data.4tu.nl/file/b652d737-e6cd-4f9b-91b9-8c400e6dc72b/2ab6fa51-3816-4bde-ba54-08ef82d9e28a"
FOLDER = "Chapter 3/Experimental data/2024_03_13_CAT4/Processed_format"
# Position and packed size of the files in the archive [bytes].
TABLE = (1446852468, 41779)
MEMBERS = {
    "Load_100": (5184529378, 83955944), "Load_200": (5268485453, 91830056), "Load_300": (5360315640, 97525699),
    "Load_400": (5457841470, 101746097), "Load_432": (5559587698, 103023598), "Lambda_85": (4827825038, 88189038),
    "Lambda_90": (4916014208, 89066818), "Lambda_95": (5005081158, 89510302), "Lambda_98": (5094591592, 89937654),
    "Lambda_105": (4460124652, 90947763), "Lambda_110": (4551072549, 90898032), "Lambda_115": (4641970715, 92609394),
    "Lambda_120": (4734580243, 93244661), "ST_17": (5662611427, 92274031), "ST_18": (5754885586, 88954578),
    "ST_19": (5843840292, 88743954), "ST_22": (5932584374, 88712318), "ST_24": (6021296820, 88552686),
    "ST_26": (6109849634, 88414907), "Tac_90": (6657145251, 91115477), "Tac_95": (6748260857, 91160218),
    "Tac_105": (6198264669, 91518106), "Tac_110": (6289782905, 91615426), "Tac_115": (6381398461, 91795615),
    "Tac_120": (6473194206, 91803394), "Tac_125": (6564997730, 92147391),
}

# The data files state a connecting rod of 816 mm, more than four strokes. A later thesis on this engine
# found the length in use to be wrong and corrected it to 380 mm (Baan, TU Delft, 2025).
ROD, STATED_ROD = 0.380, 0.816  # m
IVC, EVO, SPEED = -122.0, 130.0, 1500.0  # the exhaust valve opens at 140 deg ATDC
CYLINDERS = 8
CYCLES_PER_HOUR = SPEED / 2.0 * 60.0
# Published composition of the gas [mol/mol]; the published values add up to 0.995.
GAS = {"CH4": 0.808, "C2H6": 0.0318, "C3H8": 0.0071, "N2": 0.131, "CO2": 0.0169}
GAS_LHV = 38.12e6  # J/kg, published
GAS_MOLAR_MASS = sum(GAS[k] * m for k, m in
                     (("CH4", 16.043e-3), ("C2H6", 30.07e-3), ("C3H8", 44.10e-3), ("N2", 28.013e-3), ("CO2", 44.01e-3))) / sum(GAS.values())
# The flow is stated in m³/h without a reference state. Normal cubic metres (0 °C, 1.01325 bar) are
# assumed, as in earlier work on the engine; at 25 °C the generator would need an efficiency above 1.
NORMAL_MOLAR_VOLUME = 22.414e-3  # m³/mol
CO_LHV, METHANE_LHV = 283.0e3, 802.3e3  # J/mol
O2_DEMAND = 2.0 * GAS["CH4"] + 3.5 * GAS["C2H6"] + 5.0 * GAS["C3H8"]  # mol per mol of gas
CO2_YIELD = GAS["CH4"] + 2.0 * GAS["C2H6"] + 3.0 * GAS["C3H8"] + GAS["CO2"]
WATER_YIELD = 2.0 * GAS["CH4"] + 3.0 * GAS["C2H6"] + 4.0 * GAS["C3H8"]
N2_PER_O2, AIR_MOLAR_MASS = 3.773, 28.96e-3
RESIDUAL = 0.05  # assumed mass of residual gas per mass of fresh charge
WINDOW_END = 125.0  # deg ATDC, end of the evaluation
# Standard uncertainties. The combustion efficiency is published with ±1.67 %; the rest is assumed.
COMBUSTION_UNCERTAINTY = 0.0167
VARIATIONS = {"fuel flow 3 %": {"fuel": 1.03}, "trapped mass 12 %": {"mass": 1.12}, "pressure gain 1 %": {"gain": 1.01},
              "pressure level 100 mbar": {"level": 1.0e4}, "TDC 0.2 deg": {"tdc": 0.2}, "wall temperature 50 K": {"wall": 50.0}}


def _hydrocarbons() -> Fuel:
    """The combustible part of the gas; its nitrogen (1 % of the charge) counts in the trapped mass only."""
    parts = ((Fuel("methane", 1.0, 4.0, 50.0e6, vapor_species="CH4"), GAS["CH4"]), (Fuel("ethane", 2.0, 6.0, 47.5e6), GAS["C2H6"]),
             (Fuel("propane", 3.0, 8.0, 46.35e6), GAS["C3H8"]))
    total = sum(x for _, x in parts)
    return blend_fuels([(fuel, x / total) for fuel, x in parts], "mole", name="hydrocarbons of the natural gas")


HYDROCARBONS = _hydrocarbons()


def geometry(rod: float = ROD) -> SliderCrankGeometry:
    """One cylinder of the engine."""
    return SliderCrankGeometry(bore_m=0.170, stroke_m=0.190, conrod_m=rod, compression_ratio=12.0)


# ---------------------------------------------------------------------------- excerpt
def _read(start: int, size: int) -> bytes:
    """Part of the archive; the server allows only a few requests per minute."""
    request = urllib.request.Request(ARCHIVE, headers={"Range": f"bytes={start}-{start + size - 1}",
                                                       "User-Agent": "python-urllib (research data download)"})
    for attempt in range(8):
        try:
            with urllib.request.urlopen(request, timeout=600) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            if error.code != 429:
                raise
            time.sleep(min(float(error.headers.get("Retry-After") or 30 * (attempt + 1)), 300.0))
    raise OSError("The server still refuses the requests; try again later.")


def _extract(member: tuple[int, int], name: str, folder: Path) -> Path:
    """Unpack one file: archive header, the file with its own header, and an end marker form a small archive."""
    target = folder / FOLDER / name
    if target.is_file():
        return target
    tar = shutil.which("bsdtar") or "C:/Windows/System32/tar.exe"
    start, packed = member
    data = _read(start, packed + 1024)
    size, position, shift = 0, 4, 0  # header: CRC (4 bytes), length (7 bits per byte), content
    while True:
        byte = data[position]
        size |= (byte & 0x7F) << shift
        position, shift = position + 1, shift + 7
        if not byte & 0x80:
            break
    small = folder / "part.rar"
    small.write_bytes(_read(0, 29) + data[:position + size + packed] + bytes.fromhex("1d77565103050400"))
    subprocess.run([tar, "-xf", str(small), "-C", str(folder)], check=True)  # compares the CRC-32 of the file
    small.unlink()
    return target


def rebuild(folder: Path) -> None:
    """Write ``pressure.csv`` and ``points.csv`` from the original files."""
    from open_engine_data import read_xlsx  # pyrefly: ignore[missing-import]

    folder.mkdir(parents=True, exist_ok=True)
    sheet = read_xlsx(_extract(TABLE, "Out_cylinder_data/CAT4.xlsx", folder))["Meta-Data"]
    header = next(row for row in sheet if row.get(1) == "Test_ID_new")
    column = {str(name): i for i, name in header.items()}
    rows = {str(row.get(1)): row for row in sheet}
    published = pd.read_csv(EXCERPT / "points.csv", index_col="point")
    columns = {"speed [rpm]": "Speed", "power [kW]": "Power", "gas flow [m3/h]": "Fuel_flow", "air flow [kg/s]": "Air_flow", "intake pressure [mbar]": "p_man",
               "intake temperature [degC]": "T_man", "spark timing [deg BTDC]": "ST", "O2 [%]": "O2", "CO2 [%]": "CO2", "CO [ppm]": "CO", "THC [ppm]": "THC_ppm"}
    points = pd.DataFrame({new: {name: float(rows[name][column[old]]) for name in MEMBERS} for new, old in columns.items()})
    traces = {}
    for name, member in MEMBERS.items():
        path = _extract(member, f"In_cylinder_data/{name}.mat", folder)
        data = loadmat(path, squeeze_me=True, struct_as_record=False)
        cylinders = [np.asarray(getattr(data["CAO"], f"PCYL{i}").Values, dtype=np.float64).reshape(-1, 7200).mean(axis=0) for i in (1, 3, 5, 7)]
        traces[name] = np.mean(cylinders, axis=0)[1800:5401:10] / 1e5  # every degree from -180 to 180 deg ATDC
        path.unlink()
        print(f"  {name}")
    pd.DataFrame(traces, index=pd.Index(range(-180, 181), name="deg ATDC")).to_csv(EXCERPT / "pressure.csv", float_format="%.4f", lineterminator="\n")
    points.join(published[[c for c in published if c not in points]]).round(4).to_csv(EXCERPT / "points.csv", index_label="point", lineterminator="\n")


# ---------------------------------------------------------------------------- evaluation
def excess_air(o2: float) -> float:
    """λ from the volume share of O2 in the dry exhaust gas of a complete, lean combustion."""
    inert = CO2_YIELD + GAS["N2"] + N2_PER_O2 * O2_DEMAND  # dry exhaust gas at λ = 1
    return 1.0 + o2 * inert / (O2_DEMAND * (1.0 - (1.0 + N2_PER_O2) * o2))


def flows(row: pd.Series) -> dict[str, float]:
    """Masses and energy per cylinder and cycle, and the combustion efficiency from the exhaust gas."""
    moles = row["gas flow [m3/h]"] / NORMAL_MOLAR_VOLUME / CYLINDERS / CYCLES_PER_HOUR
    lam = excess_air(row["O2 [%]"] / 100.0)
    gas, air = moles * GAS_MOLAR_MASS, lam * moles * O2_DEMAND * (1.0 + N2_PER_O2) * AIR_MOLAR_MASS
    dry = CO2_YIELD + GAS["N2"] + (lam * (1.0 + N2_PER_O2) - 1.0) * O2_DEMAND  # mol per mol of gas
    # The hydrocarbon analyser is heated and measures the wet gas; its value counts carbon atoms.
    unburned = row["THC [ppm]"] * 1e-6 * (dry + WATER_YIELD) * METHANE_LHV + row["CO [ppm]"] * 1e-6 * dry * CO_LHV
    return {"lambda": lam, "energy": gas * GAS_LHV, "charge": (1.0 + RESIDUAL) * (gas + air), "air": air,
            "efficiency": 1.0 - unburned / (GAS_LHV * GAS_MOLAR_MASS)}


def pegged(theta: NDArray[np.float64], pressure: NDArray[np.float64], intake: float) -> NDArray[np.float64]:
    """Trace with the measured intake pressure [Pa] at the end of the intake stroke."""
    settings = PeggingSettings("reference_pressure", reference_pressure_pa=intake, reference_angle_deg=-177.0, half_window_deg=3.0)
    return peg_single_trace(theta, pressure, settings, geometry()).trace.pressure_pa


def balance(row: pd.Series, theta: NDArray[np.float64], pressure: NDArray[np.float64], model: WallHeatTransfer | None, *,
            fuel: float = 1.0, mass: float = 1.0, gain: float = 1.0, level: float = 0.0, tdc: float = 0.0, wall: float = 0.0) -> dict[str, float]:
    """Heat release and wall loss of the mean cylinder as fractions of the fuel energy.

    The charge follows from the gas flow and λ, so an error of the gas flow changes both.
    """
    state, start = flows(row), -row["spark timing [deg BTDC]"]
    energy = fuel * state["energy"]
    case = EngineCase(
        name=str(row.name), source="test_bench", geometry=geometry(), wall_heat_transfer=model,
        operating_point=OperatingPoint(
            rpm=SPEED, fuel=HYDROCARBONS, lambda_air=state["lambda"], trapped_mass_kg=fuel * mass * state["charge"],
            fuel_mass_per_cycle_kg=energy / HYDROCARBONS.lhv_j_per_kg, residual_mass_fraction=RESIDUAL / (1.0 + RESIDUAL),
            wall_temperature_k=450.0 + wall, ignition_timing_deg=start, intake_valve_closing_deg=IVC, exhaust_valve_opening_deg=EVO),
        trace=CycleTrace(theta + tdc, pegged(theta, pressure * gain, row["intake pressure [mbar]"] * 100.0) + level))
    values = compute_cycle_metrics(case, combustion_window_deg=(start, WINDOW_END)).values
    return {"released": values["q_gross"] / energy, "wall": values["wall_heat_loss"] / energy, "ca50": values["ca50"], "imep": values["imep_gross"] / 1e5}


def balance_table(points: pd.DataFrame, traces: pd.DataFrame) -> pd.DataFrame:
    """Energy balance of every point with the combined standard uncertainty of the inputs."""
    theta, rows = traces.index.to_numpy(dtype=np.float64), []
    for name, row in points.iterrows():
        pressure, state = traces[str(name)].to_numpy(dtype=np.float64) * 1e5, flows(row)
        without, loss = (balance(row, theta, pressure, model) for model in (None, WallHeatTransfer("hohenberg")))
        changes = [balance(row, theta, pressure, WallHeatTransfer("hohenberg"), **v)["released"] - loss["released"] for v in VARIATIONS.values()]
        volume = float(geometry().evaluate(np.array([IVC])).volume_m3[0])
        at_closing = float(np.interp(IVC, theta, pegged(theta, pressure, row["intake pressure [mbar]"] * 100.0)))
        rows.append({
            "point": name, "gross IMEP [bar]": loss["imep"], "lambda": state["lambda"], "published lambda": row["published lambda"],
            "combustion efficiency [%]": 100 * state["efficiency"], "heat release, no wall loss [%]": 100 * without["released"],
            "heat release, Hohenberg [%]": 100 * loss["released"], "not explained [%]": 100 * (state["efficiency"] - loss["released"]),
            "standard uncertainty [%]": 100 * float(np.linalg.norm([*changes, COMBUSTION_UNCERTAINTY])),
            "wall-loss factor that closes": (state["efficiency"] - without["released"]) / (loss["released"] - without["released"]),
            "sensitivity [%]": 100 * (loss["released"] - without["released"]), "published Woschni factor": row["published C0"] / 130.0,
            "CA50 [deg]": loss["ca50"], "measured air / air from gas flow and O2": row["air flow [kg/s]"] * 3600.0 / (state["air"] * CYLINDERS * CYCLES_PER_HOUR),
            # 290 J/(kg K): specific gas constant of the fresh charge with 5 % residual gas.
            "gas temperature at IVC [K]": at_closing * volume / (state["charge"] * 290.0)})
    return pd.DataFrame(rows)


def prediction_table(table: pd.DataFrame) -> pd.DataFrame:
    """Energy residual of a point with the common wall-loss factor of other points.

    The balance is linear in the factor. The common factor is the least-squares one, the mean of the
    single factors weighted with the squared sensitivities.
    """
    sweep = table["point"].str.split("_").str[0]
    needed, sensitivity = (table[c].to_numpy(dtype=float) for c in ("wall-loss factor that closes", "sensitivity [%]"))
    index, rows = np.arange(len(table)), []
    for title, others in (("one point", lambda i: index != i), ("one sweep", lambda i: (sweep != sweep[i]).to_numpy()),
                          ("one load", lambda i: (sweep == "Load").to_numpy() & (index != i))):
        chosen = index if title != "one load" else index[sweep == "Load"]
        factors = np.array([np.average(needed[others(i)], weights=sensitivity[others(i)] ** 2) for i in chosen])
        residual = (needed[chosen] - factors) * sensitivity[chosen]
        rows.append({"left out": title, "points": len(chosen), "lowest factor": factors.min(), "highest factor": factors.max(),
                     "lowest [%]": residual.min(), "highest [%]": residual.max(), "rms [%]": float(np.sqrt((residual**2).mean())),
                     "rms, uncalibrated [%]": float(np.sqrt((table["not explained [%]"].to_numpy(dtype=float)[chosen] ** 2).mean()))})
    return pd.DataFrame(rows)


def rod_table(points: pd.DataFrame, traces: pd.DataFrame) -> pd.DataFrame:
    """Effect of the connecting rod on the pressure level, the estimated compression ratio, and the IMEP.

    The published traces were referenced with a polytropic compression (n = 1.33) between 100 and
    65 deg BTDC. With the rod used there, repeating it changes nothing.
    """
    theta, rows = traces.index.to_numpy(dtype=np.float64), []
    for name in (n for n in map(str, traces.columns) if n.startswith("Load")):
        pressure = traces[name].to_numpy(dtype=np.float64) * 1e5
        row: dict[str, float | str] = {"point": name, "intake pressure [kPa]": float(points["intake pressure [mbar]"][name]) / 10.0,
                                       "pressure at BDC [kPa]": pressure[0] / 1e3}
        for rod in (STATED_ROD, ROD):
            volume = geometry(rod).evaluate(theta).volume_m3
            ratio = float(np.interp(-100.0, theta, volume) / np.interp(-65.0, theta, volume)) ** 1.33
            first, second = (float(np.interp(a, theta, pressure)) for a in (-100.0, -65.0))
            level = peg_single_trace(theta, pressure, PeggingSettings("polytropic", window_deg=(-100.0, -30.0), polytropic_exponent=1.33), geometry(rod))
            fit = estimate_compression(theta, level.trace.pressure_pa, geometry(rod), window_deg=(-100.0, -30.0))
            label = f"{1000 * rod:.0f} mm"
            row[f"offset [kPa], {label}"] = (second - ratio * first) / (ratio - 1.0) / 1e3
            row[f"ratio, {label}"] = fit.compression_ratio
            row[f"gross IMEP [bar], {label}"] = compute_imep(theta, pressure, volume, displaced_volume_m3=geometry().displaced_volume_m3).imep_gross_pa / 1e5
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Energy balance of a marine natural-gas engine.")
    parser.add_argument("--rebuild", type=Path, help="Repeat the excerpt from the original files (2.4 GB), unpacked in this directory.")
    parser.add_argument("--out", type=Path, help="Output directory for the tables.")
    args = parser.parse_args()
    if args.rebuild:
        rebuild(args.rebuild)
    points, traces = pd.read_csv(EXCERPT / "points.csv", index_col="point"), pd.read_csv(EXCERPT / "pressure.csv", index_col=0)
    energy = balance_table(points, traces)
    tables = {"energy": energy, "prediction": prediction_table(energy), "rod": rod_table(points, traces)}
    with pd.option_context("display.width", 260, "display.max_columns", None):
        for name, table in tables.items():
            print(table.to_string(index=False, float_format="{:.3f}".format), "\n")
            if args.out:
                args.out.mkdir(parents=True, exist_ok=True)
                table.to_csv(args.out / f"{name}.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
