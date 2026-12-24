# Tutorial: measured recordings

The [first tutorial](tutorial.md) uses manufactured cycles that fit the model. Measured recordings bring other questions. This walkthrough takes two of them through Combusta, from the raw table to the energy balance:

1. get the data;
2. look at a recording of single cycles;
3. write its case file, with the pressure level and the valve timings;
4. analyze the cycles and compare them with the published values;
5. read the notes: the geometry does not fit the pressure;
6. estimate the uncertainty of the results;
7. make the energy balance of an engine with known fuel mass;
8. calibrate the wall heat loss, and see where that fails;
9. know what these data cannot show.

Every block below is executed, in order, by `tests/test_61_tutorial_measured_data.py`, and the outputs shown are compared with the real ones. Long outputs are cut to the rows and columns that the text discusses; the full reports are in `reports/`. Run the blocks in an empty directory, with Combusta installed.

Some options and notes used here are newer than version 0.6.0. If `combusta calibrate --help` reports an unknown command, install the current state: `python -m pip install "combusta @ git+https://github.com/alpztel/combusta.git"`.

## 1. Get the data

The files are small excerpts of two open data sets under the [CC BY 4.0 licence](https://creativecommons.org/licenses/by/4.0/):

- **CFR engine:** five consecutive cycles of a knock-test engine with a reference fuel of octane number 95 (Lucas, 2024). Every second sample was kept.
- **TNO heavy-duty engine:** mean pressure of 50 cycles at five loads with diesel, with the measured fuel and air mass (Kiouranakis et al., 2026). The traces were interpolated to 0.5° and cover −179.5° to 179.5°.

The [notes on the excerpts](../tests/data/open_engines/README.md) name every change. The authors of the data have not reviewed this page.

```python
from pathlib import Path
from urllib.request import urlretrieve

source = "https://raw.githubusercontent.com/alpztel/combusta/main/tests/data/open_engines"
for folder, name in (("cfr_fired", "cycles.csv"), ("cfr_fired", "published.csv"),
                     ("tno_diesel", "pressure.csv"), ("tno_diesel", "published.csv")):
    Path(folder).mkdir(exist_ok=True)
    urlretrieve(f"{source}/{folder}/{name}", f"{folder}/{name}")
```

## 2. Look at the recording

```bash
combusta inspect cfr_fired/cycles.csv
```

```text
header             name                     unit       matched field(s)
Crank Angle [deg]  crank_angle              deg        crank_angle
Cycle 1 [kPa]      cycle_1                  kPa        -
```

There is one pressure column per cycle. `inspect` matches none of them to the cylinder pressure, because it looks for a single trace; the format `csv_cycles` reads them all. The unit comes from the header.

Look at the level of the pressure before anything else:

```python
import pandas as pd

cycles = pd.read_csv("cfr_fired/cycles.csv", index_col=0)
print(f"{cycles.min().min() / 100:.2f} to {cycles.max().max() / 100:.2f} bar")
```

```text
-3.63 to 43.14 bar
```

A negative cylinder pressure is impossible. A piezoelectric transducer measures only changes, so the level of every cycle has to be set from a reference.

## 3. Write the case file

The pressure alone is not enough. The case file states what the recording does not contain:

```python
case_file = """\
name = "CFR engine, PRF 95"
source = "test_bench"

[geometry]
bore_m = 0.08255
stroke_m = 0.1143
conrod_m = 0.254
compression_ratio = 6.8

[operating_point]
rpm = 601.8
fuel = "iso-octane"
lambda_air = 1.0
trapped_mass_kg = 6.0e-4
ignition_timing_deg = -13.0
intake_valve_closing_deg = -146.0
exhaust_valve_opening_deg = 140.0

[trace]
file = "cycles.csv"
format = "csv_cycles"

[pegging]
method = "reference_pressure"
reference_pressure_pa = 84500.0
reference_angle_deg = -175.0
"""
Path("cfr_fired/case.toml").write_text(case_file, encoding="utf-8")
```

Four entries deserve attention with measured data:

- **`[pegging]`** has no default. Here the publishers give the reference: 84.5 kPa at −175°. Without a measured intake pressure, a polytropic compression can set the level ([case-file reference](case-file.md#pegging)), but it is less reliable on noisy signals.
- **Valve timings.** The recording covers 720°. Without the timings, the heat release would be evaluated between ±180°, although the valves are open for a part of that range.
- **`trapped_mass_kg`** is an estimate. The air and fuel channels of this data set contain no usable signal.
- **`compression_ratio`** is the value stored in the data files. Step 5 returns to it.

The fuel was a mixture of 95 % iso-octane and 5 % n-heptane; pure iso-octane is close enough here.

## 4. Analyze the cycles

```bash
combusta multicycle cfr_fired --out reports/cycles
```

The report `reports/cycles/multicycle_report.md` starts with data checks, among them the pressure offsets, and then gives the statistics. The single cycles are in `multicycle_cycles.csv`. The data set publishes its own IMEP of the same cycles:

```python
own = pd.read_csv("reports/cycles/multicycle_cycles.csv", index_col="cycle")
published = pd.read_csv("cfr_fired/published.csv", index_col="cycle")
table = pd.DataFrame({
    "gross, Combusta [bar]": own["imep_gross"] / 1e5,
    "gross, published [bar]": published["imep_gross_kpa"] / 100,
    "net, Combusta [bar]": own["imep_net"] / 1e5,
    "net, published [bar]": published["imep_net_kpa"] / 100,
})
print(table.round(3).to_string())
```

```text
       gross, Combusta [bar]  gross, published [bar]  net, Combusta [bar]  net, published [bar]
cycle
1                      6.494                   6.495                6.425                 6.364
2                      6.395                   6.395                6.269                 6.202
3                      6.392                   6.392                6.318                 6.240
4                      6.588                   6.587                6.451                 6.382
5                      6.270                   6.269                6.236                 6.172
```

The gross IMEP agrees within 0.001 bar. It needs only pressure, volume, and the kinematics, so units, crank angles, and geometry were read correctly. It says nothing about the transducer, because both values come from the same signal.

The net IMEP is higher by 0.06 to 0.08 bar in every cycle. A difference that always has the same sign is no scatter and has a cause: the published value treats the volume as zero after the last sample ([details](validation.md#findings)).

**Five cycles are too few for statistics.** The report says so, and the interval of the COV of the gross IMEP shows it:

```python
statistics = pd.read_csv("reports/cycles/multicycle_statistics.csv", index_col="metric")
imep = statistics.loc["imep_gross"]
print(f"COV {100 * imep['cov']:.1f} %, 95 % interval {100 * imep['cov_low']:.1f} to {100 * imep['cov_high']:.1f} %")
```

```text
COV 1.9 %, 95 % interval 0.5 to 6.9 %
```

## 5. Read the notes

The report ends with analysis notes. Two of them matter more than any number above:

```text
The cycle burns, but its energy balance does not close: apparent heat uptake in the combustion window is 43 % of the heat release.
The compression line does not fit the compression ratio of 6.8: between -100 and -13 deg ATDC a polytropic fit gives 9.0 ± 0.8 with an exponent of 1.20, and the stated ratio needs an exponent of 1.38 (usual: 1.25 to 1.35).
```

A heat release that seems to vanish again is no property of the combustion. Something in the input is wrong. The pressure cannot tell whether it is the compression ratio, the pressure level, or TDC. It can tell which results depend on it:

```python
from dataclasses import replace

from combusta import compute_cycle_metrics, load_case

case = load_case("cfr_fired").case
for ratio in (6.8, 8.4, 9.0):
    geometry = replace(case.geometry, compression_ratio=ratio)
    values = compute_cycle_metrics(replace(case, geometry=geometry)).values
    print(f"ratio {ratio}: gross IMEP {values['imep_gross'] / 1e5:.2f} bar, "
          f"CA10 {values['ca10']:.1f} deg, CA50 {values['ca50']:.1f} deg, CA90 {values['ca90']:.1f} deg")
```

```text
ratio 6.8: gross IMEP 6.43 bar, CA10 -6.2 deg, CA50 4.3 deg, CA90 8.2 deg
ratio 8.4: gross IMEP 6.43 bar, CA10 -1.8 deg, CA50 7.0 deg, CA90 9.4 deg
ratio 9.0: gross IMEP 6.43 bar, CA10 -0.5 deg, CA50 7.8 deg, CA90 9.7 deg
```

The IMEP does not change. CA50 moves by 3.5° between the stated and the fitted ratio, and CA10 by almost 6°. **Do not replace the stated ratio by the fitted one** just because the balance then looks better: ask for the measured clearance volume first. Until then, report the IMEP of this engine, and the burn angles only with this reservation.

## 6. Estimate the uncertainty

The errors of the measuring chain and of the inputs can be propagated. The data set states none, so the values here are assumptions: 0.1° for TDC, 5 kPa for the pressure level, 1 % for the gain, and 0.8 for the compression ratio, the uncertainty that the fit above gave.

```bash
combusta measurement cfr_fired --tdc 0.1 --offset 5000 --gain 0.01 --compression-ratio-uncertainty 0.8 --samples 0 --out reports/uncertainty
```

| Metric | Unit | Nominal | TDC phasing | Pegging offset | Transducer gain | Compression ratio | u (linear) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gross IMEP | bar | 6.43 | 0.0271 | 1.75e-15 | 0.0643 | – | 0.0698 |
| CA50 | deg ATDC | 4.26 | 0.106 | 0.0727 | 0.00712 | 1.66 | 1.66 |

The columns are the contributions of the single errors. The uncertainty of the IMEP comes from the gain and TDC. That of CA50 comes almost entirely from the compression ratio. The command uses the mean of the five cycles; the scatter between the cycles is in the report of step 4.

## 7. Make the energy balance

The gross heat release should equal the burned fuel energy. This can be checked only if the fuel mass was measured, as in the second data set. Its table has one pressure column per load, so `[trace.columns]` has to name the column. Fuel mass, λ, and combustion efficiency come from `published.csv`:

```python
template = """\
name = "TNO, {torque_nm} Nm"
source = "test_bench"

[geometry]
bore_m = 0.170
stroke_m = 0.180
conrod_m = 0.3397
compression_ratio = 14.0

[operating_point]
rpm = {rpm}
fuel = "diesel"
lambda_air = {lambda_air}
fuel_mass_per_cycle_kg = {fuel_kg_per_cycle}
trapped_mass_kg = {trapped_mass_kg}
residual_mass_fraction = 0.03
wall_temperature_k = 450.0
intake_valve_closing_deg = -140.0
exhaust_valve_opening_deg = 130.0

[trace]
file = "../tno_diesel/pressure.csv"
format = "csv"

[trace.columns]
pressure = {{ column = "{torque_nm} Nm [bar]", unit = "bar" }}

[scalars]
combustion_efficiency = {combustion_efficiency}
"""
points = pd.read_csv("tno_diesel/published.csv", dtype=str).to_dict("records")
for point in points:
    fresh = float(point["fuel_kg_per_cycle"]) + float(point["air_kg_per_cycle"])
    folder = Path(f"load_{int(point['torque_nm']):03d}")
    folder.mkdir()
    (folder / "case.toml").write_text(template.format(**point, trapped_mass_kg=round(fresh / 0.97, 7)), encoding="utf-8")
```

The residual gas (3 %), the wall temperature (450 K), and the valve timings are assumptions. Compare the lowest with the highest load:

```bash
combusta compare load_040 load_417 --combustion-window -25 125 --out reports/no_wall_loss
```

| Metric | Unit | TNO, 40 Nm (baseline) | TNO, 417 Nm |
| :--- | :--- | ---: | ---: |
| Gross IMEP | bar | 2.81 | 14.89 (Δ +12.08) |
| Net IMEP (full trace) | bar | 2.81 | 14.89 (Δ +12.08) |
| CA50 | deg ATDC | 0.6985 | 9.645 (Δ +8.947) |
| CA90 | deg ATDC | 10.52 | 23.4 (Δ +12.88) |
| Gross heat release / fuel energy | % | 65.57 | 84.43 (Δ +18.86) |
| Combustion efficiency (exhaust chemical energy) | % | 99.25 | 99.76 (Δ +0.5102) |

The exhaust shows that more than 99 % of the fuel burned, but at low load a third of its energy is missing in the heat release. **This is not poor combustion.** The report names the reason: without wall heat-loss data, the loss is taken as zero. Two smaller things to notice:

- Net and gross IMEP are equal, because the excerpt has no gas exchange. This value is not the net IMEP of the engine.
- No difference carries a marker, because no uncertainty was given.

## 8. Calibrate the wall heat loss

A correlation such as Hohenberg's estimates the loss, but its constants belong to other engines. Add it to every case and compare again:

```python
for path in Path().glob("load_*/case.toml"):
    path.write_text(path.read_text(encoding="utf-8") + '\n[wall_heat_transfer]\nmodel = "hohenberg"\n', encoding="utf-8")
```

```bash
combusta compare load_040 load_417 --combustion-window -25 125 --out reports/hohenberg
```

| Metric | Unit | TNO, 40 Nm (baseline) | TNO, 417 Nm |
| :--- | :--- | ---: | ---: |
| CA50 | deg ATDC | 1.009 | 10.26 (Δ +9.25) |
| CA90 | deg ATDC | 14.08 | 27.84 (Δ +13.75) |
| Gross heat release / fuel energy | % | 80.88 | 95.25 (Δ +14.38) |

More of the energy is explained, but at low load almost a fifth is still missing. The burn angles moved as well: at the highest load CA50 by 0.6° and CA90 by 4.4°. They are only as good as the assumed wall loss.

`calibrate` finds the factor on the correlation that closes the balance. Fit one factor to all five loads:

```bash
combusta calibrate load_* --combustion-window -25 125 --fuel-mass-uncertainty 0.01 --trapped-mass-uncertainty 0.05 --combustion-efficiency-uncertainty 0.001 --wall-temperature-uncertainty 50 --out reports/calibration
```

| Case | Combustion efficiency [%] | Released without loss [%] | Factor | u (factor) | Residual [% of fuel energy] |
| :--- | ---: | ---: | ---: | ---: | ---: |
| TNO, 40 Nm | 99.25 | 65.57 | 2.198 | 0.313 | +5.68 |
| TNO, 100 Nm | 99.55 | 72.42 | 1.973 | 0.251 | +2.01 |
| TNO, 209 Nm | 99.73 | 79.26 | 1.680 | 0.202 | -1.80 |
| TNO, 302 Nm | 99.73 | 82.34 | 1.498 | 0.188 | -3.83 |
| TNO, 417 Nm | 99.76 | 84.43 | 1.416 | 0.185 | -4.46 |

```text
Factor 1.827
One factor does not describe these points.
```

The options are assumed standard uncertainties: 1 % for the fuel mass, 5 % for the trapped mass, 0.1 percentage points for the combustion efficiency, and 50 K for the wall temperature. The common factor of 1.83 fits no single load: energy is missing at the two lowest loads, and too much is released at the three others. The five loads need factors from 1.4 to 2.2, and the command says so in its findings. The factor also absorbs every other error of the balance, such as blow-by. How badly such a factor predicts loads that it was not fitted to is shown under [Measured data](validation.md#does-a-calibrated-wall-loss-predict-other-points).

What can be reported for this engine: the IMEP, the efficiency, and the size of the energy that is not explained. The burn angles belong in the report only together with the assumed wall loss.

## 9. What these data cannot show

- **How accurate the pressure was.** Neither data set documents the uncertainty of its pressure level or TDC.
- **How the engines scatter.** Five cycles, or a mean of 50, say little about cycle-to-cycle variation.
- **Why the balances stay open.** A wrong wall loss, a wrong geometry, blow-by, and a wrong fuel flow look alike in the heat release.
- **Whether the assumed inputs are right.** Trapped mass, wall temperature, and residual gas were not measured.
- **How other engines behave.** Two engines at one speed each are examples, not a validation. The [comparison with measured engines](validation.md) uses the complete data sets of more engines.

## With your own recording

Start with steps 2 and 3, and set the pressure level from a measured intake pressure if you can. Then read the notes before the numbers. A motored recording of the same day helps most: its [peak lies 0.5° to 1° before TDC](validation.md#motored-cycles-wall-heat-flux-and-loss-angle), and its compression line tests the compression ratio without combustion ([Section 16](theory.md#16-compression-ratio-from-the-compression-stroke)).

## References

- Kiouranakis, K., Willems, R., de Vos, P., & Geertsma, R. (2026). *Data underlying chapters 4 and 5 of the PhD dissertation: Experimental thermodynamic analysis of premixed methanol combustion in marine spark and compression ignition engine* [data set]. 4TU.ResearchData. https://doi.org/10.4121/9bcf4ce5-942d-4fd1-819d-3ede4baced6a.v1
- Lucas, S. (2024). *Combustion characteristics of diisopropoxymethane a low-reactivity oxymethylene ether - CFR engine* [data set]. Mendeley Data. https://doi.org/10.17632/3bgvkdd4t3.1
