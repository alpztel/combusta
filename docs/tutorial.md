# Tutorial: from a CFD export to a comparison report

This walkthrough covers the whole workflow on **manufactured (synthetic) data**:

1. generate cases;
2. inspect an export and its case file;
3. attach a numerical uncertainty from a grid study;
4. compare two cases;
5. compare two spark-timing sweeps at matched CA50 and at MBT;
6. analyze a pre-chamber case;
7. estimate the pressure-measurement uncertainty;
8. read the reports.

The manufactured cycles have a known heat release. They show what each step does, not how a real engine behaves; every report built from them carries a synthetic-data warning.

Every code block below is executed, in order, by `tests/test_27_tutorial.py`, so the tutorial cannot go stale. Run it in an empty directory, with Combusta installed. The commands work in bash and in PowerShell: Combusta expands wildcard patterns such as `sweeps/*/*` itself when the shell does not.

## 1. Generate cases

With CFD output you would start at step 2. Here, a Python script writes the cases instead. There are two configurations, each a spark-timing sweep of six cases at the same fuel, λ, speed, and fuel mass:

- `slow_burn` burns over 45° with an ignition delay of 6°;
- `fast_burn` burns over 28° with a delay of 4°.

Each case is a directory with a Forte-style `thermo.csv` and a `case.toml`.

```python
from pathlib import Path

from combusta import HYDROGEN, SliderCrankGeometry, manufactured_cycle, write_case_directory

geometry = SliderCrankGeometry(bore_m=0.086, stroke_m=0.086, conrod_m=0.145, compression_ratio=12.0)
sweeps = {"slow_burn": (6.0, 45.0), "fast_burn": (4.0, 28.0)}  # ignition delay, burn duration [deg]
for name, (delay, duration) in sweeps.items():
    for spark in (-30.0, -24.0, -18.0, -12.0, -6.0, 0.0):
        cycle = manufactured_cycle(
            f"{name}_{spark:+.0f}", geometry, HYDROGEN, lambda_air=2.0, rpm=2000.0,
            combustion_start_deg=spark + delay, combustion_duration_deg=duration,
            wall_heat_loss_j=60.0, ignition_timing_deg=spark,
        )
        write_case_directory(cycle.case, Path("sweeps") / name / f"{spark:+.0f}",
                             fuel_key="hydrogen", configuration=name)
```

The wall heat loss is prescribed and its shape does not depend on phasing, so the MBT phasing of these sweeps is not representative of a real engine.

## 2. Inspect an export and its case file

For a new export format, start with `inspect`. It lists every column with its unit and the Combusta field it is matched to:

```bash
combusta inspect sweeps/slow_burn/-18/thermo.csv
```

Columns that are matched to nothing are ignored. The case file states the geometry, the operating point, and how to read the trace; with your own data you write it yourself, using the column names that `inspect` printed ([case-file reference](case-file.md)). The generated one looks like this:

```python
print(Path("sweeps/slow_burn/-18/case.toml").read_text(encoding="utf-8"))
```

`configuration` groups the cases into sweeps for step 5, and `ignition_timing_deg` is needed for the MBT comparison. `[metadata]` marks the case as synthetic, so its reports carry a warning.

## 3. Attach a numerical uncertainty

A difference between two CFD cases is only meaningful if it exceeds their numerical uncertainty. With CFD this uncertainty comes from a grid study: the same case on three systematically refined meshes, evaluated by the Grid Convergence Index (Celik et al., 2008).

Here the grid study is manufactured: the error $C h^2$ is added to the computed peak pressure on three "grids" with refinement ratio 1.5. The GCI then gives a band that contains the exact value.

```python
from combusta import compute_cycle_metrics, compute_gci, load_case, uncertainty_from_gci

exact = compute_cycle_metrics(load_case("sweeps/slow_burn/-18").case).values["p_max"]
h = (1.0, 1.5, 2.25)  # representative cell sizes, fine to coarse
p_max = [exact * (1.0 + 0.01 * hi**2) for hi in h]  # manufactured discretization error
gci = compute_gci(*p_max, h1=h[0], h2=h[1], h3=h[2])
u_p_max = uncertainty_from_gci(gci)
print(f"apparent order {gci.apparent_order_p:.2f}, U(p_max) = {u_p_max * 1e-5:.3f} bar")
assert abs(p_max[0] - exact) <= u_p_max
```

The uncertainty belongs in the `[uncertainty]` table of the case file, in SI units. For this tutorial every case gets the same value:

```python
for case_toml in sorted(Path("sweeps").glob("*/*/case.toml")):
    text = case_toml.read_text(encoding="utf-8")
    case_toml.write_text(text + f"\n[uncertainty]\np_max = {u_p_max:.6g}\n", encoding="utf-8")
```

In a real study each configuration needs its own grid study, and [`combusta grid`](commands.md#estimate-the-grid-and-time-step-error) evaluates it for every metric and writes the table. In Python, with four or more grids use `least_squares_uncertainty` (Eça & Hoekstra, 2014); combine time-step and grid uncertainties with `combine_numerical_uncertainties`.

## 4. Compare two cases

Compare the two configurations at the same spark timing:

```bash
combusta compare sweeps/slow_burn/-18 sweeps/fast_burn/-18 --out reports/compare --figure-format svg
```

`reports/compare/` then contains:

| File | Contents |
|---|---|
| `report.md` | provenance (Combusta version, case files, SHA-256 of every trace), data checks, the comparison table, analysis settings, and the figure |
| `metrics.csv` | one row per metric and case, in SI and display units |
| `table.tex` | the comparison table for LaTeX (booktabs) |
| `pressure_heat_release.svg` | pressure and heat-release overlay (`--figure-format png`, `pdf`, or `svg`) |

In the table, `*` marks a difference larger than the combined numerical uncertainty $\sqrt{U_a^2 + U_b^2}$, and `~` one within it. Metrics without an uncertainty have no marker: their differences cannot be judged.

The same comparison in Python gives the numbers directly:

```python
from combusta import write_comparison_report

report = write_comparison_report(["sweeps/slow_burn/-18", "sweeps/fast_burn/-18"], "reports/compare_py",
                                 figure=False)
row = report.comparison.row("p_max")
print(f"Δp_max = {row.deltas[1] * 1e-5:+.2f} bar, significant: {row.significant[1]}")
```

## 5. Compare the sweeps at matched CA50 and at MBT

At equal spark timing, the faster burn also has earlier combustion phasing, so the comparison mixes the combustion system with its phasing. `matched` interpolates each sweep to a common CA50, or evaluates each configuration at its own MBT timing:

```bash
combusta matched sweeps/*/* --ca50 8 --baseline slow_burn --out reports/matched_ca50
combusta matched sweeps/*/* --mbt --baseline slow_burn --out reports/matched_mbt
```

`--baseline slow_burn` keeps the reference of step 4; without it, the first configuration found is the baseline. In this example most of the peak-pressure difference of step 4 comes from phasing: at matched CA50 it is about a quarter of the difference at equal spark timing.

Metrics are interpolated within each sweep with a monotone cubic; a target outside a sweep is rejected rather than extrapolated. The MBT timing is the vertex of a quadratic fit of gross IMEP over five timings around the sweep maximum. Its uncertainty, expanded with Student's t, is propagated into every metric at MBT. `matched_report.md` lists the bracketing cases, the MBT fits, and this contribution. In `matched_metrics.csv`, `interpolation_spread_si` shows how much cubic and linear interpolation differ; large values mean the sweep is too coarse.

## 6. Analyze a pre-chamber case

A pre-chamber case needs separate traces for the pre-chamber and the main chamber; the main-chamber trace must exclude the pre-chamber volume ([CFD output checklist](forte-output-checklist.md)). The manufactured cycle below has burned gas in the jet. The pre-chamber can only burn the charge it holds, so its share of the heat release (1 %) is well below its share of the charge.

```python
from combusta import manufactured_pre_chamber_cycle, write_pre_chamber_case_directory
from combusta.prechamber import PreChamberGeometry

pc = PreChamberGeometry(volume_m3=1.0e-6, orifice_count=6, orifice_diameter_m=1.2e-3, discharge_coefficient=0.7)
pc_cycle = manufactured_pre_chamber_cycle(
    geometry, pc, HYDROGEN, lambda_air=2.0, rpm=2000.0, composition="burned_unburned",
    pc_energy_fraction=0.01, combustion_efficiency=0.9,
)
write_pre_chamber_case_directory(pc_cycle, geometry, pc, "prechamber", name="synthetic_prechamber",
                                 fuel_key="hydrogen", lambda_air=2.0, include_temperatures=True)
```

```bash
combusta prechamber prechamber --out reports/prechamber
```

The report gives the pressure difference across the orifices, jet start and end, the jet mass, and the heat release of each volume with the pre-chamber share. Each volume tracks its burned mass fraction, and burned gas carried by the jet does not count as heat release of the main chamber. Because zone temperatures are exported, the report also fits an effective discharge coefficient to the mass exchange.

## 7. Pressure-measurement uncertainty

For test-bench data, the measurement chain adds its own errors: TDC phasing, pegging offset, transducer gain, and noise. `measurement` propagates their standard uncertainties into every metric, linearly and by Monte Carlo. The values below are illustrative; take yours from the calibration certificate and the TDC determination of your test bench.

```bash
combusta measurement sweeps/slow_burn/-18 --tdc 0.1 --offset 2000 --gain 0.005 --noise 1000 --samples 200 --out reports/measurement
```

## 8. Read the reports

```python
for path in sorted(Path("reports").glob("*/*.md")):
    print(path)
```

Before using a number from a report, check four things:

1. **Data checks** lists nothing unexpected, such as an uncertainty key that matches no metric or differing operating points in a matched comparison.
2. Each difference you report has a marker. Without an uncertainty a difference cannot be judged.
3. **Provenance** names the trace files you meant, by SHA-256.
4. The synthetic-data warning is gone once you use real data.

## With measured data

The [second tutorial](tutorial-measured-data.md) works with recordings of two engines: pressure level, valve timings, a geometry that does not fit, and an energy balance that does not close.

## With real CFD data

Replace step 1 with your exports. Decide on the outputs before the runs ([CFD output checklist](forte-output-checklist.md)), write a `case.toml` per run, and check the column mapping with `inspect`. The remaining steps are the same. Keep solver output out of public repositories; only derived results belong there.

## References

- Celik, I. B., Ghia, U., Roache, P. J., Freitas, C. J., Coleman, H., & Raad, P. E. (2008). Procedure for estimation and reporting of uncertainty due to discretization in CFD applications. *Journal of Fluids Engineering*, 130(7), 078001. https://doi.org/10.1115/1.2960953
- Eça, L., & Hoekstra, M. (2014). A procedure for the estimation of the numerical uncertainty of CFD calculations based on grid refinement studies. *Journal of Computational Physics*, 262, 104–130. https://doi.org/10.1016/j.jcp.2014.01.006
