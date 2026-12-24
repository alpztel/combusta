"""Compare Combusta with published evaluations of five measured engine data sets.

    python examples/open_engine_data.py --data DIR --download   # about 250 MB, checksums verified
    python examples/open_engine_data.py --data DIR              # results.csv, values.csv, and the figure

All data sets are published under CC BY 4.0; ``docs/validation.md`` cites them and discusses the
results. The published values come from the same pressure traces, so the comparison checks the
analysis of measured signals, not the pressure measurement.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Collection, Iterable
from concurrent.futures import ProcessPoolExecutor
import csv
import math
from pathlib import Path
import struct
from typing import Any
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
from open_data import AVL, CFR, CNR, DATA_MISSING, JICI, RWTH, provide, write_status  # pyrefly: ignore[missing-import]
import pandas as pd

from combusta import (
    DIESEL_SURROGATE,
    HYDROGEN,
    ISO_OCTANE,
    METHANE,
    CycleTrace,
    EngineCase,
    Fuel,
    MultiCycleTrace,
    OperatingPoint,
    SliderCrankGeometry,
    WallHeatTransfer,
    analyze_cycles,
    analyze_knock,
    compute_cycle_metrics,
    estimate_compression,
    extract_burn_fractions,
    peg_to_reference_pressure,
    verify_tdc_phasing,
)

DATA_SETS = (RWTH, AVL, CNR, JICI, CFR)
JICI_FILES = ("Figure_3_AFRvar_combustion.csv", "Figure_A1_PressureTraces_RON95E10_AFR2p3.csv",
              "Figure_A1_PressureTraces_RON95E10_AFR2p5.csv")
CFR_MOTORED = "Dial_250 Motored Trace"
CFR_FIRED = ("PRF92 RON cycles 001", "PRF95 RON cycles 001", "DIPM85 RON cycles 001")


# ---------------------------------------------------------------------------- readers
def read_xlsx(path: Path) -> dict[str, list[dict[int, Any]]]:
    """Cell values per sheet as ``{column index: value}`` per row (no extra dependency)."""
    main = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    link = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
    book = zipfile.ZipFile(path)
    shared: list[str] = []
    if "xl/sharedStrings.xml" in book.namelist():
        shared = ["".join(t.text or "" for t in si.iter(f"{main}t")) for si in ET.fromstring(book.read("xl/sharedStrings.xml"))]
    targets = {r.get("Id"): str(r.get("Target")).lstrip("/") for r in ET.fromstring(book.read("xl/_rels/workbook.xml.rels"))}

    def column(reference: str) -> int:
        index = 0
        for letter in reference.rstrip("0123456789"):
            index = 26 * index + ord(letter) - 64
        return index - 1

    sheets: dict[str, list[dict[int, Any]]] = {}
    for sheet in ET.fromstring(book.read("xl/workbook.xml")).iter(f"{main}sheet"):
        target = targets[sheet.get(link)]
        rows = []
        for _, element in ET.iterparse(book.open(target if target.startswith("xl/") else f"xl/{target}")):
            if element.tag != f"{main}row":
                continue
            row: dict[int, Any] = {}
            for cell in element:
                value = cell.find(f"{main}v")
                if value is not None and value.text is not None:
                    kind = cell.get("t")
                    row[column(str(cell.get("r")))] = (shared[int(value.text)] if kind == "s"
                                                       else value.text if kind in ("str", "e") else float(value.text))  # "e": error such as #VALUE!
            rows.append(row)
            element.clear()
        sheets[str(sheet.get("name"))] = rows
    return sheets


def read_tdms(path: Path) -> tuple[dict[str, dict[str, Any]], dict[str, np.ndarray]]:
    """Properties and numeric channels of a LabVIEW TDMS file (little endian, contiguous or interleaved)."""
    types = {1: "<i1", 2: "<i2", 3: "<i4", 4: "<i8", 5: "<u1", 6: "<u2", 7: "<u4", 8: "<u8", 9: "<f4", 10: "<f8",
             0x19: "<f4", 0x1A: "<f8", 0x21: "?", 0x44: "V16"}
    data, position = path.read_bytes(), 0
    properties: dict[str, dict[str, Any]] = {}
    index: dict[str, tuple[str, int]] = {}
    order: list[str] = []
    parts: dict[str, list[np.ndarray]] = {}

    def number(code: str) -> Any:
        nonlocal position
        value = struct.unpack_from("<" + code, data, position)[0]
        position += struct.calcsize("<" + code)
        return value

    def text() -> str:
        nonlocal position
        length = number("I")
        position += length
        return data[position - length:position].decode("utf-8")

    while position < len(data):
        if data[position:position + 4] != b"TDSm":
            raise ValueError(f"{path.name}: not a TDMS segment at byte {position}.")
        contents, _, following, raw = struct.unpack_from("<IIQQ", data, position + 4)
        start = position + 28
        end, position = min(start + following, len(data)), start
        if contents & 2:
            if contents & 4:
                order = []
            for _ in range(number("I")):
                name, header = text(), number("I")
                if header not in (0, 0xFFFFFFFF):
                    kind, _, count = number("I"), number("I"), number("Q")
                    index[name] = types[kind], count
                if header != 0xFFFFFFFF and name not in order:
                    order.append(name)
                values = properties.setdefault(name, {})
                for _ in range(number("I")):
                    key, kind = text(), number("I")
                    if kind == 0x20:
                        values[key] = text()
                    else:
                        size = np.dtype(types[kind]).itemsize
                        values[key] = np.frombuffer(data, types[kind], 1, position)[0]
                        position += size
        position = start + raw
        while contents & 8 and order and position < end:
            if contents & 32:
                table = np.frombuffer(data, [(name, index[name][0]) for name in order], index[order[0]][1], position)
                position += table.nbytes
                for name in order:
                    parts.setdefault(name, []).append(table[name])
                continue
            for name in order:
                values_of_part = np.frombuffer(data, *index[name], position)
                position += values_of_part.nbytes
                parts.setdefault(name, []).append(values_of_part)
        position = end
    return properties, {name: np.concatenate(p) for name, p in parts.items()}


# ---------------------------------------------------------------------------- RWTH hydrogen engine
RWTH_GEOMETRY = {"bore_m": 0.0719, "stroke_m": 0.082, "conrod_m": 0.137, "compression_ratio": 11.4}


def rwth_point(args: tuple[Path, dict[str, float], WallHeatTransfer | None, float]) -> dict[str, float]:
    """Differences to the published evaluation of one operating point (mean cycle)."""
    root, row, model, offset = args
    data = pd.read_csv(root / RWTH / "IND" / f"TSN256_MP{int(row['MP']):03d}.csv")
    cycles_per_hour = row["Speed_mean_rpm"] / 2.0 * 60.0
    fuel, air = row["H2_mass_flow_mean_kg_h"] / cycles_per_hour, row["Air_mass_flow_mean_kg_h"] / cycles_per_hour
    case = EngineCase(
        name=f"MP{int(row['MP'])}", source="test_bench",
        geometry=SliderCrankGeometry(**RWTH_GEOMETRY, pin_offset_m=offset),
        operating_point=OperatingPoint(
            rpm=row["Speed_mean_rpm"], fuel=HYDROGEN, lambda_air=row["Lambda_Spindt_mean_ratio"],
            fuel_mass_per_cycle_kg=fuel, trapped_mass_kg=air + fuel, wall_temperature_k=450.0,
            intake_valve_closing_deg=-140.0, exhaust_valve_opening_deg=130.0),
        trace=CycleTrace(data["CA_deg"].to_numpy(), data["P_CYL_1_mean_bar"].to_numpy() * 1.0e5),
        wall_heat_transfer=model)
    values = compute_cycle_metrics(case, combustion_window_deg=(-row["Spark_advance_mean_degBTDC"] - 2.0, 100.0)).values
    return {
        "MP": row["MP"], "imep": row["IMEP_net_mean_bar"],
        "imep_gross_pct": 100.0 * (values["imep_gross"] / 1e5 / row["IMEP_gross_mean_bar"] - 1.0),
        "imep_net_pct": 100.0 * (values["imep_net"] / 1e5 / row["IMEP_net_mean_bar"] - 1.0),
        "theta_p_max": values["theta_p_max"] - row["CA_peak_of_mean_pressure_mean_degCA_aTDC"],
        **{key: values[key] - row[f"POST_{key.upper()}_mean_degCA_aTDC"] for key in ("ca10", "ca50", "ca90")},
    }


# ---------------------------------------------------------------------------- AVL optical engine
def avl_sheets(path: Path) -> Iterable[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Name, crank angle, volume [m^3], pressure per cycle [Pa], and published IMEP [bar] of every sheet."""
    for name, rows in read_xlsx(path).items():
        if name not in ("M22", "M25", "M27", "B22", "B25", "B27", "Metano_4ms"):
            continue
        imep = next(r for r in rows if r.get(4) == "IMEP")
        samples = [r for r in rows[6:] if isinstance(r.get(3), float) and isinstance(r.get(4), float)]
        columns = [c for c in sorted(imep) if c >= 5]
        yield (name, np.array([r[3] for r in samples]), np.array([r[4] for r in samples]) * 1e-6,
               np.array([[r[c] for r in samples] for c in columns]) * 1e5, np.array([imep[c] for c in columns]))


def avl_sheet(args: tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]) -> tuple[str, np.ndarray, np.ndarray]:
    """Published and computed net IMEP [bar] of every cycle."""
    name, theta, volume, pressure, published = args
    geometry = SliderCrankGeometry(bore_m=0.085, stroke_m=0.090, conrod_m=0.138, compression_ratio=15.0)
    case = EngineCase(
        name=name, source="test_bench", geometry=geometry,
        operating_point=OperatingPoint(rpm=2000.0, fuel=METHANE, trapped_mass_kg=6.0e-4,
                                       intake_valve_closing_deg=-130.0, exhaust_valve_opening_deg=130.0),
        trace=CycleTrace(theta, pressure[0], volume_m3=volume))
    return name, published, analyze_cycles(case, MultiCycleTrace(theta, pressure)).values["imep_net"] / 1e5


# ---------------------------------------------------------------------------- CNR dual-fuel engine
def cnr_condition(args: tuple[Path, np.ndarray]) -> dict[str, Any]:
    """Pressure-rise rate and CA50 of the 100 cycles of one condition against the published columns."""
    folder, published_rate = args
    table = np.stack([np.loadtxt(f, skiprows=2) for f in sorted(folder.rglob("*.txt"))])
    theta, pressure, rate = table[0, :, 0], table[:, :, 1] * 1e5, table[:, :, 3]
    start = -float(folder.name.rsplit("_", 1)[1].split("BTDC")[0]) - 12.0
    diesel = "FDI" in folder.name
    case = EngineCase(
        name=folder.name, source="test_bench",
        geometry=SliderCrankGeometry(bore_m=0.082, stroke_m=0.0904, conrod_m=0.145, compression_ratio=18.0),
        operating_point=OperatingPoint(
            rpm=2000.0, fuel=DIESEL_SURROGATE if diesel else METHANE, lambda_air=1.45 if diesel else 1.25,
            trapped_mass_kg=4.6e-4 if diesel else 4.3e-4, intake_valve_closing_deg=-130.0, exhaust_valve_opening_deg=140.0),
        trace=CycleTrace(theta, pressure.mean(axis=0)))
    result = analyze_cycles(case, MultiCycleTrace(theta, pressure), combustion_window_deg=(start, 90.0))
    reference = [extract_burn_fractions(theta, q, start_deg=start, end_deg=90.0).ca50_deg for q in rate]
    backward = np.max(np.diff(pressure, axis=1) / np.diff(theta), axis=1) / 1e5
    return {"condition": folder.name, "with_burn_angles": int(np.isfinite(result.values["ca50"]).sum()),
            "ca50": result.values["ca50"] - np.array(reference),
            "backward_rate": backward - published_rate,
            "max_prr_pct": 100.0 * (result.values["max_prr"].mean() / 1e5 / published_rate.mean() - 1.0)}


def cnr_rates(path: Path) -> dict[str, np.ndarray]:
    """Published maximum pressure-rise rate of every cycle [bar/deg] by condition."""
    rows = next(iter(read_xlsx(path).values()))
    rates, strategy = {}, ""
    for column in range(1, max(rows[1]) + 1):
        strategy = rows[0].get(column, strategy)
        if column in rows[1]:
            name = f"2000rpm_100Nm_{strategy}_{int(rows[1][column])}BTDC-SOPI"
            rates[name] = np.array([r[column] for r in rows[4:] if isinstance(r.get(0), float) and column in r])[:100]
    return rates


# ---------------------------------------------------------------------------- RWTH pre-chamber engine
def jici_point(path: Path) -> dict[str, float]:
    """IMEP, its COV, CA50, and burn duration of 200 single cycles of the main chamber."""
    table = np.genfromtxt(path, delimiter=",", skip_header=3, encoding="latin-1")
    table = table[:, ~np.all(np.isnan(table), axis=0)]
    theta, count = table[:, 0], (table.shape[1] - 2) // 2
    pressure = table[:, 1:1 + count].T * 1e5
    geometry = SliderCrankGeometry(bore_m=0.075, stroke_m=0.1132, conrod_m=0.220, compression_ratio=13.2)
    # RON95 E10; composition and heating value are typical values, not those of the batch.
    fuel = Fuel(name="RON95 E10", carbon_atoms=6.7, hydrogen_atoms=12.8, oxygen_atoms=0.23, lhv_j_per_kg=41.3e6)
    i = int(np.argmin(np.abs(theta + 170.0)))
    mass = float(pressure[:, i].mean() * geometry.evaluate(theta).volume_m3[i] / (287.0 * 333.0))
    case = EngineCase(
        name=path.stem, source="test_bench", geometry=geometry,
        operating_point=OperatingPoint(rpm=2000.0, fuel=fuel, lambda_air=float(path.stem[-3:].replace("p", ".")),
                                       trapped_mass_kg=mass, intake_valve_closing_deg=-170.0, exhaust_valve_opening_deg=175.0),
        trace=CycleTrace(theta, pressure.mean(axis=0)))
    st = analyze_cycles(case, MultiCycleTrace(theta, pressure), combustion_window_deg=(-25.0, 90.0)).statistics
    return {"imep_net": st["imep_net"].mean / 1e5, "cov": 100.0 * st["imep_net"].cov, "ca50": st["ca50"].mean,
            "duration": st["burn_duration_10_90"].mean}


# ---------------------------------------------------------------------------- CFR engine
CFR_ANGLE = np.linspace(-360.0, 359.9, 7200, dtype=np.float64)


def cfr_geometry(compression_ratio: float) -> SliderCrankGeometry:
    """Dimensions stored in the data files; they give a compression ratio of 6.8."""
    return SliderCrankGeometry(bore_m=0.08255, stroke_m=0.1143, conrod_m=0.254, compression_ratio=compression_ratio)


def cfr_recording(args: tuple[Path, str]) -> dict[str, Any]:
    """IMEP and burn angles of every cycle against the published values [bar]."""
    root, name = args
    _, channels = read_tdms(root / CFR / f"processed{name}.tdms")
    pressure = np.array([p for key, p in channels.items() if key.startswith("/'Cylinder 1'/")], dtype=float) * 1e3
    n, motored = len(pressure), name == CFR_MOTORED
    # The files hold every table twice.
    published = {k: channels[f"/'Cycle Based'/'Cylinder 1 {k}'"][:n].astype(float) / 100.0 for k in ("IMEP", "NMEP")}
    trace, results, knock = MultiCycleTrace(CFR_ANGLE, pressure), {}, {}
    for ratio in (6.8, 8.4):
        case = EngineCase(
            name=name, source="test_bench", geometry=cfr_geometry(ratio),
            operating_point=OperatingPoint(rpm=600.0, fuel=ISO_OCTANE, lambda_air=1.0, trapped_mass_kg=4.0e-4 if motored else 6.0e-4,
                                           intake_valve_closing_deg=-146.0, exhaust_valve_opening_deg=140.0),
            trace=CycleTrace(CFR_ANGLE, trace.mean_pressure()))
        results[ratio] = analyze_cycles(case, trace, combustion_window_deg=(-13.0, 90.0)).values
        knock[ratio] = analyze_knock(case, trace, band_hz="auto", threshold_pa=1.0e5, window_deg=(-13.0, 90.0))
    own = results[6.8]
    return {"gross": own["imep_gross"] / 1e5 - published["IMEP"], "net": own["imep_net"] / 1e5 - published["NMEP"],
            # The published pumping work treats the volume as zero after the last sample.
            "end_error": pressure[:, -1] / (2.0 * 5.8) / 1e5, "motored": motored,
            "name": name, "knock": knock[6.8],
            **{f"ca50_{ratio}": r["ca50"] for ratio, r in results.items()}}


def cfr_motored(root: Path) -> list[dict[str, Any]]:
    """Pegging of the raw signal, peak position, and the compression ratio that fits the compression line."""
    properties, channels = read_tdms(root / CFR / f"{CFR_MOTORED}.tdms")
    settings, signal = properties["/'CFR'"], channels["/'CFR'/'Cylinder 1'"].astype(float)
    n = int(settings["Cycles"])
    # 2000 kPa/V; the encoder offset of 3.75 deg is 38 samples.
    raw = MultiCycleTrace(CFR_ANGLE, signal[38:38 + 7200 * n].reshape(n, 7200) * 2.0e6)
    pegged = peg_to_reference_pressure(raw, 1e3 * float(settings["Pegging Pressure"]),
                                       reference_angle_deg=float(settings["Pegging Location (ATDC)"])).trace
    _, processed = read_tdms(root / CFR / f"processed{CFR_MOTORED}.tdms")
    reference = np.array([p for key, p in processed.items() if key.startswith("/'Cylinder 1'/")], dtype=float) * 1e3
    mean = pegged.mean_pressure()
    fit = estimate_compression(CFR_ANGLE, mean, cfr_geometry(6.8), window_deg=(-100.0, -15.0))
    return [_value(CFR, "motored: largest pegging difference", "Pa", float(np.abs(pegged.pressure_pa - reference).max())),
            _value(CFR, "motored: peak pressure before TDC", "deg", verify_tdc_phasing(CFR_ANGLE, mean, tolerance_deg=2.0).loss_angle_deg),
            _value(CFR, "motored: compression ratio from the compression line", "-", fit.compression_ratio),
            _value(CFR, "motored: its standard uncertainty for 5 kPa and 0.5 deg", "-", fit.ratio_uncertainty(level_pa=5e3, tdc_deg=0.5)),
            _value(CFR, "motored: polytropic exponent", "-", fit.polytropic_exponent)]


# ---------------------------------------------------------------------------- comparison
def _row(data_set: str, engine: str, quantity: str, unit: str, difference: np.ndarray | pd.Series) -> dict[str, Any]:
    d = np.asarray(difference, dtype=float)
    d = d[np.isfinite(d)]
    return {"data_set": data_set, "engine": engine, "quantity": quantity, "unit": unit, "n": d.size, "mean_difference": d.mean(),
            "standard_deviation": d.std(ddof=1), "largest_absolute": np.abs(d).max()}


def _value(data_set: str, quantity: str, unit: str, value: float) -> dict[str, Any]:
    return {"data_set": data_set, "quantity": quantity, "unit": unit, "value": float(value)}


def compare(root: Path, data_sets: Collection[str] = DATA_SETS) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Differences "Combusta minus published" and single results of the given data sets, and the arrays of the figure."""
    models: dict[str, WallHeatTransfer | None] = {"no wall loss": None, "Hohenberg, uncalibrated": WallHeatTransfer("hohenberg")}
    rows: list[dict[str, Any]] = []
    values: list[dict[str, Any]] = []
    arrays: dict[str, Any] = {}
    with ProcessPoolExecutor() as pool:
        run: Callable[..., Any] = pool.map
        if RWTH in data_sets:
            points = pd.read_csv(root / RWTH / "TSN256_operating_points.csv").to_dict("records")
            rwth = {name: pd.DataFrame(list(run(rwth_point, [(root, p, model, 0.0) for p in points], chunksize=6)))
                    for name, model in models.items()}
            shifted = {o: pd.DataFrame(list(run(rwth_point, [(root, p, None, o) for p in points], chunksize=6)))
                       for o in (0.0076, -0.0076)}
            engine, first = "RWTH hydrogen, 48 points", rwth["no wall loss"]
            rows += [_row(RWTH, engine, "gross IMEP", "%", first["imep_gross_pct"]), _row(RWTH, engine, "net IMEP", "%", first["imep_net_pct"])]
            rows += [_row(RWTH, engine, f"net IMEP, crank offset {1e3 * o:+.1f} mm", "%", t["imep_net_pct"]) for o, t in shifted.items()]
            rows.append(_row(RWTH, engine, "angle of peak pressure", "deg", first["theta_p_max"]))
            rows += [_row(RWTH, engine, f"{key.upper()}, {name}", "deg", t[key]) for name, t in rwth.items() for key in ("ca10", "ca50", "ca90")]
            arrays["rwth"] = rwth
        if AVL in data_sets:
            avl = list(run(avl_sheet, avl_sheets(root / AVL / "Raw_data.xlsx")))
            reference, own = (np.concatenate([sheet[i] for sheet in avl]) for i in (1, 2))
            rows.append(_row(AVL, "AVL optical, single cycles", "net IMEP", "mbar", 1e3 * (own - reference)))
            cov = [100.0 * (o[p > 0.3].std(ddof=1) / o[p > 0.3].mean() - p[p > 0.3].std(ddof=1) / p[p > 0.3].mean()) for _, p, o in avl]
            rows.append(_row(AVL, "AVL optical, 7 recordings", "COV of net IMEP, fired cycles", "percentage points", np.array(cov)))
            arrays["avl"] = reference, own
        if CNR in data_sets:
            rates = cnr_rates(root / CNR / "Maximum pressure rise.xlsx")
            cnr = list(run(cnr_condition, [(root / CNR / "cycles" / name, rate) for name, rate in rates.items()]))
            engine = "CNR dual fuel, single cycles"
            rows += [_row(CNR, engine, "maximum pressure rise, backward difference", "bar/deg", np.concatenate([c["backward_rate"] for c in cnr])),
                     _row(CNR, engine, "CA50 against the published heat release", "deg", np.concatenate([c["ca50"] for c in cnr])),
                     _row(CNR, "CNR dual fuel, 21 conditions", "maximum pressure rise, Combusta", "%", np.array([c["max_prr_pct"] for c in cnr]))]
            values.append(_value(CNR, f"cycles with burn angles, of {100 * len(cnr)}", "cycles", sum(c["with_burn_angles"] for c in cnr)))
        if JICI in data_sets:
            text = (root / JICI / JICI_FILES[0]).read_text(encoding="latin-1")
            published = {r[0]: r for r in csv.reader(text.splitlines()[3:]) if r and r[0]}
            jici = list(run(jici_point, [root / JICI / name for name in JICI_FILES[1:]]))
            lines = [next(r for k, r in published.items() if abs(float(k) - lam) < 0.01) for lam in (2.3059, 2.4969)]
            for key, column, quantity, unit in (("cov", 6, "COV of net IMEP", "percentage points"), ("ca50", 3, "CA50", "deg"),
                                                ("duration", 5, "burn duration", "deg")):
                rows.append(_row(JICI, "RWTH pre-chamber, 2 x 200 cycles", quantity, unit,
                                 np.array([j[key] - float(r[column]) for j, r in zip(jici, lines)])))
        if CFR in data_sets:
            cfr = list(run(cfr_recording, [(root, name) for name in (CFR_MOTORED, *CFR_FIRED)]))
            engine = "CFR, single cycles"
            gross, net, end = (np.concatenate([c[key] for c in cfr]) for key in ("gross", "net", "end_error"))
            rows += [_row(CFR, engine, "gross IMEP", "mbar", 1e3 * gross), _row(CFR, engine, "net IMEP", "mbar", 1e3 * net),
                     _row(CFR, engine, "net IMEP, published end error removed", "mbar", 1e3 * (net - end))]
            for ratio in (6.8, 8.4):
                fired, idle = (np.concatenate([c[f"ca50_{ratio}"] for c in cfr if c["motored"] == m]) for m in (False, True))
                at = f"compression ratio {ratio}"
                values += [_value(CFR, f"fired cycles with burn angles, of {fired.size}, {at}", "cycles", np.isfinite(fired).sum()),
                           _value(CFR, f"motored cycles with burn angles, of {idle.size}, {at}", "cycles", np.isfinite(idle).sum()),
                           _value(CFR, f"mean CA50 of the fired cycles, {at}", "deg", float(np.nanmean(fired)))]
            for c in cfr:
                k = c["knock"]
                recording = f"{c['name']}, MAPO"
                values += [_value(CFR, f"{recording}: lower limit of the band", "kHz", k.band.low_hz / 1e3),
                           _value(CFR, f"{recording}: upper limit of the band", "kHz", k.band.high_hz / 1e3),
                           _value(CFR, f"{recording}: median", "bar", k.percentile(50.0) / 1e5),
                           _value(CFR, f"{recording}: 95th percentile", "bar", k.percentile(95.0) / 1e5),
                           _value(CFR, f"{recording}: cycles above 1 bar", "%", 100.0 * k.share)]
            values += cfr_motored(root)
    return pd.DataFrame(rows), pd.DataFrame(values, columns=["data_set", "quantity", "unit", "value"]), arrays


def plot(arrays: dict[str, Any], path: Path) -> None:
    """IMEP and CA50 differences to the published values."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(9.0, 3.8), constrained_layout=True)
    FigureCanvasAgg(fig)
    left, right = fig.subplots(1, 2)
    reference, own = arrays["avl"]
    left.plot(reference, 1e3 * (own - reference), ".", color="#A6A6A6", ms=3.0, label=f"AVL optical, {own.size} single cycles")
    table = arrays["rwth"]["no wall loss"]
    left.plot(table["imep"], 10.0 * table["imep_net_pct"] * table["imep"], "o", color="#004488", ms=4.0,
              label="RWTH hydrogen, 48 mean cycles")
    left.axhline(0.0, color="#555555", lw=0.8)
    left.set(xlabel="Published net IMEP [bar]", ylabel="Combusta − published [mbar]")
    for (name, t), color, marker in zip(arrays["rwth"].items(), ("#DDAA33", "#BB5566"), ("^", "s")):
        right.plot(t["MP"], t["ca50"], marker, color=color, ms=4.5, label=name)
    right.axhline(0.0, color="#555555", lw=0.8)
    right.set(xlabel="RWTH operating point", ylabel="CA50, Combusta − published [deg]")
    for ax in (left, right):
        ax.grid(True, lw=0.4, alpha=0.5)
        ax.legend(loc="best", fontsize=8)
    fig.savefig(path, dpi=200)


def main() -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Compare Combusta with published evaluations of measured engine data.")
    parser.add_argument("--data", type=Path, required=True, help="Directory of the data sets.")
    parser.add_argument("--download", action="store_true", help="Download the data sets first (about 250 MB).")
    parser.add_argument("--out", type=Path, default=Path("open_data_validation"), help="Output directory.")
    args = parser.parse_args()
    missing = provide(args.data, DATA_SETS, download=args.download)
    available = [name for name in DATA_SETS if name not in missing]
    args.out.mkdir(parents=True, exist_ok=True)
    write_status(args.out / "data_sets.csv", DATA_SETS, missing)
    if available:
        table, values, arrays = compare(args.data, available)
        table.to_csv(args.out / "results.csv", index=False)
        values.to_csv(args.out / "values.csv", index=False)
        if {"rwth", "avl"} <= arrays.keys():
            plot(arrays, args.out / "open_data_validation.png")
        for part in (table, values):
            print(part.drop(columns="data_set").to_string(index=False, float_format=lambda v: f"{v:.4g}" if math.isfinite(v) else "-"))
    return DATA_MISSING if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
