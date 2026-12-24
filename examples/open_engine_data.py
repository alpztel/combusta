"""Compare Combusta with published evaluations of five measured engine data sets.

    python examples/open_engine_data.py --data DIR --download   # about 250 MB, checksums verified
    python examples/open_engine_data.py --data DIR              # results.csv and the figure

All data sets are published under CC BY 4.0; ``docs/validation.md`` cites them and discusses the
results. The published values come from the same pressure traces, so the comparison checks the
analysis of measured signals, not the pressure measurement.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import struct
import subprocess
from typing import Any
import urllib.request
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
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

RWTH, JICI, CNR, AVL = "zenodo_23660663", "zenodo_14732518", "mendeley_d8fhndxmtx", "mendeley_rg4tyrxv2j"
CFR = "mendeley_3bgvkdd4t3"
RWTH_FILES = ("TSN256_operating_points.csv", "IND.zip")
JICI_FILES = ("Figure_3_AFRvar_combustion.csv", "Figure_A1_PressureTraces_RON95E10_AFR2p3.csv",
              "Figure_A1_PressureTraces_RON95E10_AFR2p5.csv")
CFR_MOTORED = "Dial_250 Motored Trace"
CFR_FIRED = ("PRF92 RON cycles 001", "PRF95 RON cycles 001", "DIPM85 RON cycles 001")
CFR_FILES = (f"{CFR_MOTORED}.tdms", *(f"processed{name}.tdms" for name in (CFR_MOTORED, *CFR_FIRED)))


# ---------------------------------------------------------------------------- download
def _get(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "python-urllib (research data download)"})
    with urllib.request.urlopen(request, timeout=600) as response:
        return response.read()


def _store(path: Path, url: str, algorithm: str, digest: str) -> str:
    if not (path.is_file() and hashlib.new(algorithm, path.read_bytes()).hexdigest() == digest):
        content = _get(url)
        if hashlib.new(algorithm, content).hexdigest() != digest:
            raise OSError(f"{path.name}: checksum differs from the one of the repository; try again.")
        path.write_bytes(content)
    return path.name


def _safe_unzip(archive: Path, target: Path) -> None:
    with zipfile.ZipFile(archive) as handle:
        for name in handle.namelist():
            if not (target / name).resolve().is_relative_to(target.resolve()):
                raise OSError(f"{archive.name}: unsafe path {name!r}.")
        handle.extractall(target)


def download(root: Path) -> None:
    """Fetch the data sets from Zenodo and Mendeley Data into ``root`` and unpack them."""
    jobs: list[tuple[Path, str, str, str]] = []
    for record, wanted in ((RWTH, RWTH_FILES), (JICI, JICI_FILES)):
        files = json.loads(_get(f"https://zenodo.org/api/records/{record.removeprefix('zenodo_')}"))["files"]
        jobs += [(root / record / f["key"], f["links"]["self"], "md5", f["checksum"].removeprefix("md5:"))
                 for f in files if f["key"] in wanted]
    for record in (CNR, AVL, CFR):
        files = json.loads(_get(f"https://data.mendeley.com/public-api/datasets/{record.removeprefix('mendeley_')}"))["files"]
        jobs += [(root / record / Path(f["filename"]).name, f["content_details"]["download_url"], "sha256",
                  f["content_details"]["sha256_hash"]) for f in files if f["filename"].endswith((".rar", ".xlsx")) or f["filename"] in CFR_FILES]
    for path, *_ in jobs:
        path.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        for name in pool.map(lambda job: _store(*job), jobs):
            print(f"  {name}")
    _safe_unzip(root / RWTH / "IND.zip", root / RWTH)
    system_tar = Path("C:/Windows/System32/tar.exe")
    tar = str(system_tar) if system_tar.is_file() else shutil.which("bsdtar")
    if tar is None:
        raise OSError("The CNR archives are RAR files: install bsdtar (libarchive) or unpack them into 'cycles/<name>/'.")
    for archive in sorted((root / CNR).glob("*.rar")):
        target = root / CNR / "cycles" / archive.stem
        target.mkdir(parents=True, exist_ok=True)
        subprocess.run([tar, "-xf", str(archive), "-C", str(target)], check=True)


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


def cfr_motored(root: Path) -> dict[str, float]:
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
    return {"largest pegging difference [Pa]": float(np.abs(pegged.pressure_pa - reference).max()),
            "peak pressure before TDC [deg]": verify_tdc_phasing(CFR_ANGLE, mean, tolerance_deg=2.0).loss_angle_deg,
            "compression ratio from the compression line": fit.compression_ratio,
            "its standard uncertainty for 5 kPa and 0.5 deg": fit.ratio_uncertainty(level_pa=5e3, tdc_deg=0.5),
            "polytropic exponent": fit.polytropic_exponent}


# ---------------------------------------------------------------------------- comparison
def _row(engine: str, quantity: str, unit: str, difference: np.ndarray | pd.Series) -> dict[str, Any]:
    d = np.asarray(difference, dtype=float)
    d = d[np.isfinite(d)]
    return {"engine": engine, "quantity": quantity, "unit": unit, "n": d.size, "mean_difference": d.mean(),
            "standard_deviation": d.std(ddof=1), "largest_absolute": np.abs(d).max()}


def compare(root: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """All differences "Combusta minus published", and the arrays of the figure."""
    points = pd.read_csv(root / RWTH / "TSN256_operating_points.csv").to_dict("records")
    models: dict[str, WallHeatTransfer | None] = {"no wall loss": None, "Hohenberg, uncalibrated": WallHeatTransfer("hohenberg")}
    rates = cnr_rates(root / CNR / "Maximum pressure rise.xlsx")
    published = {r[0]: r for r in csv.reader((root / JICI / JICI_FILES[0]).read_text(encoding="latin-1").splitlines()[3:]) if r and r[0]}
    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor() as pool:
        run: Callable[..., Any] = pool.map
        rwth = {name: pd.DataFrame(list(run(rwth_point, [(root, p, model, 0.0) for p in points], chunksize=6)))
                for name, model in models.items()}
        shifted = {o: pd.DataFrame(list(run(rwth_point, [(root, p, None, o) for p in points], chunksize=6)))
                   for o in (0.0076, -0.0076)}
        avl = list(run(avl_sheet, avl_sheets(root / AVL / "Raw_data.xlsx")))
        cnr = list(run(cnr_condition, [(root / CNR / "cycles" / name, rate) for name, rate in rates.items()]))
        jici = list(run(jici_point, [root / JICI / name for name in JICI_FILES[1:]]))
        cfr = list(run(cfr_recording, [(root, name) for name in (CFR_MOTORED, *CFR_FIRED)]))
    engine = "RWTH hydrogen, 48 points"
    first = rwth["no wall loss"]
    rows += [_row(engine, "gross IMEP", "%", first["imep_gross_pct"]), _row(engine, "net IMEP", "%", first["imep_net_pct"])]
    rows += [_row(engine, f"net IMEP, crank offset {1e3 * o:+.1f} mm", "%", t["imep_net_pct"]) for o, t in shifted.items()]
    rows.append(_row(engine, "angle of peak pressure", "deg", first["theta_p_max"]))
    rows += [_row(engine, f"{key.upper()}, {name}", "deg", t[key]) for name, t in rwth.items() for key in ("ca10", "ca50", "ca90")]
    reference, own = (np.concatenate([sheet[i] for sheet in avl]) for i in (1, 2))
    rows.append(_row("AVL optical, single cycles", "net IMEP", "mbar", 1e3 * (own - reference)))
    cov = [100.0 * (o[p > 0.3].std(ddof=1) / o[p > 0.3].mean() - p[p > 0.3].std(ddof=1) / p[p > 0.3].mean()) for _, p, o in avl]
    rows.append(_row("AVL optical, 7 recordings", "COV of net IMEP, fired cycles", "percentage points", np.array(cov)))
    engine = "CNR dual fuel, single cycles"
    rows += [_row(engine, "maximum pressure rise, backward difference", "bar/deg", np.concatenate([c["backward_rate"] for c in cnr])),
             _row(engine, "CA50 against the published heat release", "deg", np.concatenate([c["ca50"] for c in cnr])),
             _row("CNR dual fuel, 21 conditions", "maximum pressure rise, Combusta", "%", np.array([c["max_prr_pct"] for c in cnr]))]
    lines = [next(r for k, r in published.items() if abs(float(k) - lam) < 0.01) for lam in (2.3059, 2.4969)]
    for key, column, quantity, unit in (("cov", 6, "COV of net IMEP", "percentage points"), ("ca50", 3, "CA50", "deg"),
                                        ("duration", 5, "burn duration", "deg")):
        rows.append(_row("RWTH pre-chamber, 2 x 200 cycles", quantity, unit,
                         np.array([j[key] - float(r[column]) for j, r in zip(jici, lines)])))
    engine = "CFR, single cycles"
    gross, net, end = (np.concatenate([c[key] for c in cfr]) for key in ("gross", "net", "end_error"))
    rows += [_row(engine, "gross IMEP", "mbar", 1e3 * gross), _row(engine, "net IMEP", "mbar", 1e3 * net),
             _row(engine, "net IMEP, published end error removed", "mbar", 1e3 * (net - end))]
    for ratio in (6.8, 8.4):
        fired, idle = (np.concatenate([c[f"ca50_{ratio}"] for c in cfr if c["motored"] == m]) for m in (False, True))
        print(f"CFR, compression ratio {ratio}: burn angles in {np.isfinite(fired).sum()} of {fired.size} fired and "
              f"{np.isfinite(idle).sum()} of {idle.size} motored cycles, mean CA50 {np.nanmean(fired):.1f} deg")
    for c in cfr:
        k = c["knock"]
        print(f"{c['name']}, MAPO between {k.band.low_hz * 1e-3:.1f} and {k.band.high_hz * 1e-3:.1f} kHz: median "
              f"{k.percentile(50.0) / 1e5:.2f} bar, 95th percentile {k.percentile(95.0) / 1e5:.2f} bar, above 1 bar in "
              f"{100.0 * k.share:.1f} % of the cycles")
    print("CFR, motored:", ", ".join(f"{k} {v:.3g}" for k, v in cfr_motored(root).items()))
    detected = sum(c["with_burn_angles"] for c in cnr)
    print(f"CNR cycles with burn angles: {detected} of {100 * len(cnr)}")
    return pd.DataFrame(rows), {"rwth": rwth, "avl": (reference, own)}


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
    if args.download:
        download(args.data)
    table, arrays = compare(args.data)
    args.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out / "results.csv", index=False)
    plot(arrays, args.out / "open_data_validation.png")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3g}" if math.isfinite(v) else "-"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
