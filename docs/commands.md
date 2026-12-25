# Command line

Every analysis runs from [case files](case-file.md): a directory per engine case, with its trace and a `case.toml`. `combusta <command> --help` lists all options.

| Command | Purpose | Writes |
| :--- | :--- | :--- |
| `combusta inspect` | List the columns of an export and the fields they map to | Text |
| `combusta compare` | Compare cases with a baseline | Report, CSV table, `table.tex`, figure |
| `combusta matched` | Compare spark-timing sweeps at the same CA50 or at MBT | Report, CSV table, `table.tex`, figure |
| `combusta prechamber` | Analyze a pre-chamber engine as two volumes | Report, CSV table, figure |
| `combusta measurement` | Effect of errors of the pressure and of the other analysis inputs on every metric | Report, CSV table |
| `combusta validate` | Validate a simulation against an experiment (ASME V&V 20) | Report, CSV table |
| `combusta validate-sweep` | The same at several operating points, with the mean and the trend of the error | Report, CSV tables, figure |
| `combusta multicycle` | Statistics of a recording of many cycles | Report, CSV tables of the statistics and the cycles, figure |
| `combusta grid` | Numerical uncertainty from runs with different grids or time steps | Report, CSV table, `uncertainty.toml`, figure |
| `combusta calibrate` | Fit the wall heat loss to the fuel energy | Report, CSV table, `wall_heat_transfer.toml` |

Files of the same name in the output directory are overwritten.

## Inspect an export and compare cases

The [tutorial](tutorial.md) walks through the whole workflow on manufactured data: generating cases, a grid uncertainty, a comparison, matched-CA50 and MBT sweeps, a pre-chamber case, and the measurement uncertainty. Every command in it is executed by the test suite. A [second tutorial](tutorial-measured-data.md) uses measured recordings with `inspect`, `multicycle`, `measurement`, `compare`, and `calibrate`.

Each engine case is a directory with its trace file and a `case.toml` that states geometry, operating point, and how to read the trace ([format reference](case-file.md)). Two manufactured example cases are included:

```bash
combusta inspect examples/cases/synthetic_slow_burn/thermo.csv
combusta compare examples/cases/synthetic_slow_burn examples/cases/synthetic_fast_burn --out report
```

`inspect` lists the columns of an export, their units, and the field each is matched to. `compare` writes `report.md` (case provenance with the SHA-256 of every trace, data checks, the comparison table with significance against the declared uncertainties, analysis settings), `metrics.csv`, `table.tex`, and a pressure / heat-release overlay. Before running simulations, read the [CFD output checklist](forte-output-checklist.md): it lists the outputs the analysis needs, including those for a pre-chamber study.

For a thesis or paper, `--figure-format pdf` or `svg` writes vector figures (for `compare`, `matched`, and `prechamber`; text stays text and the files carry no creation date, so the same figure gives the same file). `table.tex` is the comparison table as a LaTeX `table` with booktabs rules (`\usepackage{booktabs}`), in display units, with the significance markers explained in the caption; `CaseComparison.to_latex()` and `MatchedComparison.to_latex()` return the same text with an optional caption and label.

```bash
combusta compare examples/cases/synthetic_slow_burn examples/cases/synthetic_fast_burn --out report --figure-format pdf
```

## Compare configurations at matched combustion phasing

Comparing two combustion systems at the same spark timing mixes the effect of the system with the effect of combustion phasing. Give every case of a spark-timing sweep the same `configuration` key in its `case.toml`, then compare the configurations at a common CA50 or each at its own MBT timing:

```bash
combusta matched open/*/ prechamber/*/ --ca50 8 --out matched
combusta matched open/*/ prechamber/*/ --mbt --out matched_mbt
```

Wildcard patterns such as `open/*/` also work in PowerShell and `cmd`, which pass them on unexpanded: Combusta expands them itself. Metrics are interpolated within each sweep (no extrapolation); the MBT timing comes from a quadratic fit of gross IMEP around the sweep maximum, and its uncertainty is carried into every metric at MBT ([Section 9](theory.md#9-case-comparison)).

For test-bench sweeps, `--measurement` adds the errors of the `[measurement]` and `[input_uncertainty]` tables, including the shift of CA50 or of the MBT timing that they cause. Name the errors that are the same in all configurations, for example those of one transducer that recorded all of them:

```bash
combusta matched open/*/ prechamber/*/ --ca50 8 --measurement --shared-errors tdc gain --out matched
```

## Analyze a pre-chamber case

A case file with a `[pre_chamber]` table (volume, orifices, discharge coefficient, and the pre-chamber pressure column) is analyzed as two volumes connected by the orifices ([Section 10](theory.md#10-pre-chamber-two-volume-analysis)):

```bash
combusta prechamber prechamber_case --out pc_report
```

If the case has no zone temperatures, add `--reference-window -140 -30` (a part of the compression stroke before ignition) to estimate and remove the offset between the two pressure traces, and `--offset-uncertainty 100` to see how much the results depend on it.

If the pre-chamber has its own injector, add a [`[pre_chamber.injection]`](case-file.md#fuel-injected-into-the-pre-chamber) table with the fuel and its mass; each volume then gets its own mixture.

The report gives the pressure difference across the orifices, jet start and end, the mass leaving the pre-chamber, the heat release of each volume and the pre-chamber share, and, when zone temperatures or masses are exported, the effective discharge coefficient fitted to the exported mass exchange. If the case states a wall heat loss, by a traced column, `[wall_heat_transfer]` for the main chamber, or `wall_heat_loss_fraction` for the pre-chamber, a further column shows the results without it.

## Estimate the uncertainty from the pressure measurement

For test-bench data, give the standard uncertainties of the measurement chain in a `[measurement]` table of the case file or on the command line:

```bash
combusta measurement bench_case --tdc 0.2 --offset 5000 --gain 0.01 --noise 2000 --savgol 21 --out meas
```

The report lists the contribution of each error source to every metric (linear propagation) and the Monte Carlo standard deviation of all sources combined ([Section 8](theory.md#8-validation-asme-vv-20)). `--thermal-shock rai1999_kistler_6125a` (or `_6123`) adds the published thermal-shock correction of gross IMEP and its residual uncertainty.

To use these uncertainties in a comparison, put them in the case files and add `--measurement`; name the errors that all cases have in common, for example because one transducer recorded them:

```bash
combusta compare bench_a bench_b --measurement --shared-errors gain --out report
```

The heat release and the burn angles also depend on the compression ratio, the wall heat loss, the wall temperature, the trapped mass, and $`\lambda`$. State how well they are known in the [`[input_uncertainty]`](case-file.md#input_uncertainty) table, or on the command line:

```bash
combusta measurement bench_case --compression-ratio-uncertainty 0.1 --wall-heat-loss-uncertainty 0.3 --out meas
```

`compare --measurement` and `validate` read the same table. Cases of one engine have the same error of the compression ratio, so add `--shared-errors compression_ratio` there. The numbers are illustrative.

## Estimate the grid and time-step error

`grid` evaluates three or more runs of one operating point that differ in cell size, time step, or both ([Section 7](theory.md#7-verification-grid-convergence-index)). State both in the case file of every run:

```toml
[discretization]
cell_count = 1920000              # or cell_size_m
time_step_s = 1.0e-6
```

```bash
combusta grid fine medium coarse --out grid
```

The report gives the observed order, the convergence type, the extrapolated value, and the uncertainty of every metric. It names the metrics that oscillate, diverge, or converge faster than the formal order. Copy `uncertainty.toml` into the case file of the finest run, in place of an existing `[uncertainty]` table; `compare` and `validate` then use it. The [case file reference](case-file.md#grid-and-time-step-studies) lists the options.

For the time-step error, add at least two runs with larger time steps on the finest grid. Without them the report says that the time-step error is missing. Adaptive mesh refinement is not a systematic refinement ([limitations](limitations.md)).

## Validate a simulation against an experiment

`validate` compares a simulation with a test-bench case at the same operating point, following ASME V&V 20 ([Section 8](theory.md#8-validation-asme-vv-20)):

```bash
combusta validate cfd_case bench_case --out validation
```

The numerical uncertainty comes from `[uncertainty]` of the simulation, the experimental uncertainty from `[measurement]`, `[input_uncertainty]`, and `[experiment]` (cycle-to-cycle scatter and other systematic errors) of the bench case. The report gives $`E = S - D`$, $`u_\mathrm{val}`$, $`|E|/u_\mathrm{val}`$, and the interval of the model error for every metric, the parts of $`u_\mathrm{val}`$, and the differences between the two cases that enter $`E`$. A metric for which a part was not stated gets no verdict; the report lists what is missing. The [case file reference](case-file.md#experiment) describes the tables.

If the bench case is a recording of many cycles, the measured values and their scatter come from its cycles, and no `[experiment.standard_deviation]` is needed.

### Several operating points

A model can agree with one operating point and still follow a load, speed, or λ sweep wrongly. `validate-sweep` validates several pairs of cases at once. Name the operating point in every case file, with the same `validation_point` for the simulation and its experiment:

```toml
validation_point = "2000rpm_8bar"
```

```bash
combusta validate-sweep --simulations cfd/* --experiments bench/* --over rpm --out validation_sweep
```

The report has a table and a figure panel for every metric: $`E`$, the interval of the model error, and the verdict at every point over the varied quantity. The mean and the slope of $`E`$ describe an offset that is similar everywhere and a trend that the model misses. Errors that all points share, such as those of the transducer gain, the TDC position, or the compression ratio, do not average out, and the uncertainties of mean and slope take this into account. There is no verdict for the sweep as a whole. The [case file reference](case-file.md#validation-at-several-operating-points) lists the options.

## Analyze a recording of many cycles

A case file can point to a table with one pressure column per cycle, or with a cycle-number column (`format = "csv_cycles"`). Its `[pegging]` table states how the absolute pressure level is set; there is no default:

```toml
[trace]
file = "cycles.csv"
format = "csv_cycles"

[pegging]
method = "reference_pressure"     # pressure at inlet BDC = intake manifold pressure
reference_pressure_pa = 1.013e5
```

```bash
combusta multicycle bench_case --misfire-fraction 0.1 --partial-burn-fraction 0.8 --out cycles
```

The report gives the pegging offsets, the statistics of every metric with the uncertainty of its mean, corrected for correlated cycles, a warning if the recording contains a drift or a load change, the numbers of the misfiring and partially burning cycles, and the number of cycles from which the COV of IMEP stays within 3 % of its final value ([Section 15](theory.md#15-multi-cycle-analysis)). The thresholds in the example are illustrative; without thresholds the cycles are not classified. A note says if the compression line does not fit the compression ratio of the case ([Section 16](theory.md#16-compression-ratio-from-the-compression-stroke)). All other commands use the mean cycle of such a case.

`--knock-band LOW HIGH` (in Hz) or `--knock-band-auto` adds knock statistics: MAPO and ringing intensity with percentiles, and the share of cycles above a threshold ([Section 17](theory.md#17-knock-statistics)). `--knock-band-auto` derives the band from the bore and the gas temperature. The command stops if the recording is too coarse for the band; 0.1° at 2000 rev/min (120 kHz) is fine enough. The band and the threshold, 0.5 bar here, are illustrative:

```bash
combusta multicycle bench_case --knock-band 4000 20000 --knock-threshold 50000 --out cycles
```

`multicycle_cycles.csv` then contains `mapo_pa` and `ringing_intensity_w_m2` of every cycle.

The [case file reference](case-file.md#pegging) describes the layouts and pegging methods.

## Calibrate the wall heat loss

`calibrate` finds the factor on the Woschni or Hohenberg correlation that closes the energy balance of one or more operating points of one engine ([Section 4](theory.md#4-wall-heat-transfer)):

```bash
combusta calibrate load_3bar load_8bar load_15bar --fuel-mass-uncertainty 0.01 --trapped-mass-uncertainty 0.03 --combustion-efficiency-uncertainty 0.005 --wall-temperature-uncertainty 30 --out calibration
```

Every case needs a `[wall_heat_transfer]` table with the correlation, the fuel mass, the wall temperature, and a combustion efficiency: from `[emissions_kg_per_cycle]` or `[emissions_ppm]`, or as `combustion_efficiency` (a fraction) in `[scalars]`. It is never assumed to be 1. The options are standard uncertainties; those of the pressure come from `[measurement]`, and values for the trapped mass and the wall temperature in `[input_uncertainty]` of a case replace the options. With `trapped_mass_kg = "from_flows"`, the uncertainty of the fuel mass includes its effect on the trapped mass; `--trapped-mass-uncertainty` then holds the other errors, among them that of λ, for which `calibrate` has no option. The values above are illustrative. Input errors count as common to all points unless `--independent-errors` is given.

The report lists the factor and the residual of every point, the scatter of the factors, the share of each input in the uncertainty, and the load range. `wall_heat_transfer.toml` holds the table for your case files, with the origin of the factor; the command does not change the case files. A factor outside 0.5 to 2 is reported, and its table is written only with `--accept-implausible`.

The factor absorbs every other error of the energy balance, such as blow-by or a wrong compression ratio. The report says if the compression line does not fit the compression ratio of a case; this check finds large errors only, and fewer of them without `ignition_timing_deg` ([Section 16](theory.md#16-compression-ratio-from-the-compression-stroke)). Do not use it outside the load range and for other fuels than those of its data. On [two measured engines](validation.md#does-a-calibrated-wall-loss-predict-other-points), a factor from another load or another fuel could be worse than none. Fit the factor to several loads that enclose the ones you analyze.
