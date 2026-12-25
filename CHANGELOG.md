# Changelog

All notable changes to **`combusta`** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- [Four more open data sets](docs/validation.md): IMEP of 84 single-cylinder traces of a six-cylinder diesel engine and of 27 mean cycles of a pre-chamber engine, an energy balance at five loads from 2.7 to 14.4 bar IMEP that closes within its uncertainty, and motored cycles of two engines whose TDC the check rejects. `examples/more_open_engines.py` downloads the data and repeats the comparison; excerpts of three sets are part of the tests.
- [Energy balance of a marine natural-gas engine](docs/validation.md#a-fourth-engine-marine-natural-gas-engine) at 26 points with sweeps of load, λ, spark timing, and intake temperature. `examples/marine_gas_engine.py` evaluates the excerpt in the repository and can rebuild it from the original files.
- [Energy balance of a heavy-duty hydrogen engine](docs/validation.md#a-fifth-engine-heavy-duty-hydrogen-engine) at two points (`examples/hydrogen_engine.py`). It does not close: 9 to 11 % more heat is released than the fuel contains, and the exhaust gas also disagrees with the measured flows. Part of #88.
- The notes of a result name gaseous fuels without `vapor_species` (`Fuel.gases_without_species`). Their share of the charge was left out without a comment, which lowers the heat release of hydrogen by several percent. No value changes.
- Pegging of a single trace, such as a published mean of many cycles: `peg_single_trace` (`PeggedTrace`), and `[pegging]` in case files with trace format `csv`. Reports state the method and the offset. `parse_trace_csv(absolute_pressure=False)` reads such a signal.
- `compute_cycle_metrics` notes when the gross heat release is more than 105 % of the fuel energy or, with a wall heat loss, less than 80 % (`PLAUSIBLE_RELEASED_FRACTION`, a heuristic). No value changes.
- Validation at several operating points: `combusta validate-sweep` and `validation_sweep` match simulations and experiments by the new `validation_point` key of the case file and give, for every metric, the comparison error, the interval of the model error, and the verdict over the varied quantity, with a table and a figure. The mean and the slope of the error have uncertainties in which errors common to all points do not average out ([Section 8](docs/theory.md#8-validation-asme-vv-20)). There is no verdict for the sweep as a whole.
- Knock statistics of recorded cycles: `analyze_knock` and `combusta multicycle --knock-band LOW HIGH` or `--knock-band-auto` (with `--knock-threshold`) give MAPO and ringing intensity per cycle, their percentiles, and the share of knocking cycles with its 95 % interval. The band is given or derived from the bore and the gas temperature, and is checked against the sampling rate ([Section 17](docs/theory.md#17-knock-statistics)). Closes #83.
- Exhaust gas recirculation, residual gas, and intake humidity in the operating point (`egr_mass_fraction`, `residual_mass_fraction`, `intake_humidity_kg_per_kg`). They enter the unburned charge of the single-zone and the pre-chamber analysis, and the humidity the conversion of emissions; on request the trapped mass follows from the flows (`trapped_mass_kg = "from_flows"`). `manufactured_cycle`, `reactant_moles`, `ReactingCharge.from_fuel`, and the emission functions take the same inputs. Closes #78.
- Wall heat loss of both volumes in the pre-chamber analysis: the main chamber uses the `[wall_heat_transfer]` correlation of the case, which `combusta prechamber` ignored before, and the pre-chamber a stated fraction of its heat release (`wall_heat_loss_fraction` in `[pre_chamber]`, `PreChamberWallLoss`). The report gives every result with and without the losses, and `manufactured_pre_chamber_cycle` takes them as well. Closes #79.
- Direct injection of gaseous fuel: with `DirectInjection` or `[operating_point.direct_injection]` (start and duration or a rate table, gas temperature), the mass and enthalpy of the injected fuel enter the heat release (`FuelInjection` of `compute_heat_release`). A premixed analysis reads the injection of hydrogen as 3 to 5 % heat release. For liquid fuel, the [formulation](docs/theory.md#3-first-law-heat-release) estimates that the effect on the heat release (up to 1 %) is below the uncertainty of the wall heat loss, so there is no option; for CA50 (about 1°) both are of the same size. Closes #77.
- Fuel blends from mass, energy, or mole shares, for example hydrogen in methane or a pilot fuel: `blend_fuels`, and `components` in the fuel table of a case file.
- Grid and time-step studies from the command line: `combusta grid` and `grid_study` evaluate runs of one operating point with a `[discretization]` table (cell size or cell count, time step) for every cycle metric, with the GCI for three runs and the least-squares procedure for four or more. The report gives the observed order, the convergence type, and the uncertainty, names oscillating and diverging metrics, and states the limits for adaptive meshes. `uncertainty.toml` holds the `[uncertainty]` table of the finest run. Closes #85.
- Calibration of the wall heat loss from the fuel energy: `calibrate_wall_heat_transfer` and `combusta calibrate` find the factor on the Woschni or Hohenberg correlation that closes the energy balance of one or more operating points, with its standard uncertainty from fuel mass, combustion efficiency, trapped mass, pressure level, gain, TDC position, and wall temperature, the scatter of the single factors, and the residual of every point. Factors outside 0.5 to 2 are reported and not applied by default. Verified on manufactured cycles. On two measured engines, a factor predicts points that were not used in the fit with an RMS residual of 1.5 to 5.0 % of the fuel energy (2.4 to 11.1 % without a calibration), but [does not carry over](docs/validation.md#does-a-calibrated-wall-loss-predict-other-points) to other loads and fuels. Closes #75.
- Uncertainty of the other analysis inputs: `AnalysisInputUncertainty` and the `[input_uncertainty]` table of a case file state the standard uncertainties of compression ratio, wall heat loss, wall temperature, trapped mass, and λ, without defaults. `combusta measurement`, `compare --measurement`, and `validate` propagate them into heat release, burn angles, and wall heat loss next to the pressure errors; `--shared-errors` accepts them. Reports name the inputs that were taken as exact. Closes #76.
- Active pre-chambers with their own fuel supply: a `[pre_chamber.injection]` table (`PreChamberFuelling`, `analyze_fuelled_pre_chamber`) gives fuel, mass, and timing of the injection, and each volume gets the mixture that follows from its own fuel and the charge that flows in. The report states λ of the main charge and of the pre-chamber; `main_charge_lambda` derives the former from the exhaust-gas λ. In [two measured recordings](docs/validation.md#heat-release-in-the-pre-chamber), the pre-chamber then releases about 60 to 65 % of its fuel energy; with one charge for both volumes it would be all of it or more. The window of the pressure offset must end before the injection. Methanol vapour (`CH3OH`) is a gas species. Closes #80.
- `origin` of `WallHeatTransfer` and of `[wall_heat_transfer]`: where the multiplier comes from, printed in notes and reports.
- Statistics of recorded cycles: effective number of independent cycles, uncertainty of the mean corrected for the correlation of consecutive cycles, 95 % interval of the COV of IMEP, and a test for a drift or a load change (`CycleStatistics.n_effective`, `u_mean`, `cov_interval`, `trend`; `TrendTest`), in the report and the CSV file of `combusta multicycle`. Closes #82.
- `estimate_compression` (`CompressionEstimate`): clearance volume and polytropic exponent from the compression stroke, on request also the pressure level and the TDC offset, with standard uncertainties, correlations, and the sensitivity to errors of level and TDC (Klein et al., 2006). The [formulation](docs/theory.md#16-compression-ratio-from-the-compression-stroke) states the bias from wall heat loss and which parameters cannot be determined together. Closes #81.
- `compare_cases`, `analyze_cycles`, and the reports of `combusta compare` and `combusta multicycle` note when the compression line does not fit the stated compression ratio (`check_compression_line`, a heuristic). No result changes.
- `combusta matched --measurement` (with `--shared-errors`, `--coverage-factor`, `--noise-samples`) includes the errors of the pressure measurement and of the other analysis inputs in the significance test, with the shift of the matched CA50 or MBT timing that they cause; the report lists the numerical, measurement, and MBT-timing parts. In Python: `build_sweep(measurement=...)`, `compare_matched(shared_errors=..., coverage_factor=...)`, `matched_measurement`. Results without measurement tables are unchanged. Closes #84.
- Workflow *Comparison with measured engines*, started by hand before a release: it downloads the open data sets, repeats the [comparison with measured engines](docs/validation.md), and checks every result against the committed values in `examples/open_data_expected/`. A data repository that does not answer is reported as such, not as a difference. `examples/check_open_data.py` does the same on your computer.

### Changed
- The error for a pressure of 0 Pa or less gives the value and its crank angle and says that a signal without a reference level must be pegged.
- `compute_knock_metrics` needs `mixture`, and `band_hz` unless `use_prr_correlation=True`. The defaults were diesel combustion products and 4 to 20 kHz for every engine. A trace that is too coarse or unevenly sampled for the band is an error; before, Eng's estimate from the pressure-rise rate silently took the place of the measured oscillation.
- In a matched comparison at MBT, `ComparisonRow.numerical_uncertainties` holds the numerical part alone; it included the MBT-timing part, which is in `MatchedComparison.timing_uncertainties`. The combined uncertainty is the same.
- The notes of an analysis say when no residual gas is stated. `combusta matched` and `combusta validate` report cases that differ in recirculated and residual gas. Results of existing cases do not change.
- `write_case_directory` writes a fuel that is not in the library as a table, so that the case can be loaded again.
- `combusta validate` and `CycleStatistics.standard_uncertainty` use the corrected uncertainty of the mean of recorded cycles instead of s/√n, so the validation uncertainty can be larger than in 0.6.0. The report names correlated metrics, drifts, load changes, and records with fewer than 10 effective cycles. `u_mean_type_a` is still s/√n.
- `pressure_measurement_uncertainty` gives no Monte Carlo value, instead of 0, for a metric on which none of the stated errors acts.
- `CycleStatistics` has new required fields; code that creates it directly must be changed.
- `examples/open_engine_data.py` uses `estimate_compression` instead of its own fit.
- The two scripts for measured engines check every data file against the checksums in `examples/open_data_files.csv` instead of those the repository states. They go on without a data set that is not available and then end with exit code 3.

### Fixed
- [Measured data](docs/validation.md): the largest difference of the net IMEP of the RWTH hydrogen engine is 0.13 %, not 0.14 %; the value had been rounded twice. The result itself has not changed.
- `compute_gci` judged divergence by R ≥ 1, which holds only for equal refinement ratios. With unequal ratios, converging triplets could be called divergent, so that no uncertainty was given (an exact second-order solution on cell sizes 1, 2, and 2.6), and some diverging triplets were called monotonic and got an uncertainty, or ended in an error about a missing root. The limit is now the R at which the order passes through zero. The order and the GCI values themselves are unchanged. If you used refinement ratios r21 ≠ r32, check the regime again.
- A metric that is equal in every cycle, such as an input, could be reported as correlated because of the rounding of its mean.
- [Measured data](docs/validation.md): the range of the CFR compression ratio with plausible errors is 7.1 to 9.6 for the windows that are now stated. The page gave 7.1 to 9.8 without naming the windows.
- **Uncertainties with `trapped_mass_kg = "from_flows"` were too small.** The trapped mass was computed once and kept its value when the fuel mass or λ was changed. `combusta calibrate` therefore stated 21 to 29 % too little for the effect of the fuel mass on the wall-loss factor, and `lambda_air_relative` gave a change of the heat release that was several times too small, in part with the wrong sign. The trapped mass now follows its inputs in every command: `OperatingPoint.trapped_mass_flow_ratio` keeps its origin, `OperatingPoint.with_inputs` computes it again, and `dataclasses.replace` refuses to leave an outdated mass behind. Results with a stated trapped mass do not change. No release contains the error.
- `combusta calibrate` left out the uncertainty of the trapped mass for directly injected fuel if the gas temperature was traced.
- `combusta matched` now names differences in the fuel, the direct injection (apart from its start), and the intake humidity, and `combusta validate` those in the humidity.
- The standard uncertainties of the energy balances of the John Deere and the marine gas engine did not contain that their charge mass follows the fuel flow. They rise by 0.1 to 0.4 % of the fuel energy ([Measured data](docs/validation.md)); no conclusion changes.
- The same for the RWTH alcohol and TNO engines (`examples/open_energy_balance.py`): an error of the fuel flow now also changes the air mass (two RWTH methanol points), λ (TNO), and the combustion efficiency (ethanol and TNO), wherever these were computed with the fuel flow. The standard uncertainty of the balance rises by 0.10 % of the fuel energy at the two methanol points and by 0.01 to 0.05 % at the other 52; no heat release, wall-loss factor, or conclusion changes.
- `write_case_directory` writes a trapped mass from the flows as `"from_flows"`, not as a number.

### Documentation
- README and roadmap list the finished work for 0.7.0 as finished.
- [Tutorial with measured recordings](docs/tutorial-measured-data.md) of two engines: pressure level, valve timings, comparison with published values, a compression ratio that does not fit, uncertainty, and an energy balance that does not close. The test suite runs it and compares every output shown.
- [Energy balance](docs/validation.md#energy-balance): the diesel pilot of the TNO methanol points is analysed as part of a blend, and the assumed residual gas enters the composition of the charge. The heat release rises by 0.0 to 0.7 % of the fuel energy; all 37 points above 12 bar IMEP now lie within the uncertainty (36 before), one of them by a margin of 0.04 percentage points.
- Roadmap for version 0.7.0 with 18 issues in five groups; the contribution guide explains the issue labels.
- Documentation site: new start page with the results of the comparison with measured engines, including the load range in which the energy balance does not close; own colours; new pages for installation, the command line, Python examples, verification, assumptions and limitations, the altitude example, and third-party notices. The contribution guide, code of conduct, security policy, and accessibility statement are now pages of the site, generated from the files in the repository.
- Logo, icons, and preview image for shared links ([brand files](assets/brand/README.md)), written by `tools/make_brand.py`.
- README shortened from 1100 to about 180 lines. The formulation, the references, the verification table, the limitations, and the altitude example moved to `docs/`; their content is unchanged. `docs/theory.md` is now the source of the formulation and reads correctly on GitHub and on the site.
- Code of conduct: full text of the Contributor Covenant 2.1 instead of a summary with a link.
- Security policy: 0.6.x is the supported version (the table still named 0.5.x); current list of the files Combusta reads and writes; how to check the provenance of a release. A test compares the table with the version.
- Accessibility statement: state and limits of the documentation site.

## [0.6.0] - 2026-12-22

Results that say what they depend on. This version adds the wall heat loss, the measurement uncertainty, and ASME V&V 20 validation to the case files and the command line, reads recordings of many cycles and CONVERGE output, and is the first one that was **compared with measured engines**. Measured data uncovered errors that manufactured cycles had hidden; see *Fixed*.

### Upgrading from 0.5.0
- For the same input files, every cycle metric of two example cases, three manufactured cycles, and four ANSYS Forte runs is unchanged.
- Results change for full 720 deg traces without a temperature, and for burning cycles with noise or pressure oscillations, which now have burn angles (see *Fixed*). `verify_tdc_phasing` gives a slightly different peak position.
- Calls that must be changed: `hardenberg_hase_delay(pressure_coupling=...)` and `ValidationAssistantError` (see *Removed*).
- Inputs that are now rejected: case scalars with the name of a computed metric, unknown keys in `[uncertainty]`, and unknown fuel types in `compute_fuel_chemical_exergy`.

### Added: comparison with measurements
- [Comparison with five measured engines](docs/validation.md) from open data sets: net IMEP within 0.2 % at 48 operating points of a hydrogen engine and within 0.01 bar for 1809 single cycles of an optical engine, gross IMEP of 15 200 single cycles of a CFR engine, COV of IMEP, burn angles, and pressure-rise rates. `examples/open_engine_data.py` downloads the data and repeats it. Part of #11.
- [Energy balance of two measured engines](docs/validation.md#energy-balance): at 54 operating points with measured fuel flow and emissions, the gross heat release with the uncalibrated Hohenberg correlation agrees with the combustion efficiency within the uncertainty at 36 of 37 points above 12 bar IMEP; in a diesel engine at 3 to 8 bar, 8 to 18 % of the fuel energy stay unexplained. The page also compares the orifice model with measured pre-chamber pressures, and simulated motored cycles with measured heat fluxes and loss angles. `examples/open_energy_balance.py` repeats the balance and the pre-chamber comparison. Closes #11.
- `manufactured_cycle(combustion_efficiency=0)`: motored cycles, for example for the expected loss angle of `verify_tdc_phasing`.
- `intake_valve_closing_deg` and `exhaust_valve_opening_deg` of `OperatingPoint` and of `[operating_point]`: the heat release is evaluated between them.

### Added: wall heat loss and energy balances
- Wall heat loss from the Woschni or Hohenberg correlation for cases without a traced loss: `WallHeatTransfer`, `EngineCase.wall_heat_transfer`, and the `[wall_heat_transfer]` table of a case file. The loss is evaluated at the gas temperature of the analysis, in the iteration on the burned fraction, and for every cycle in `analyze_cycles`. Notes and reports name the correlation, its settings, and whether it is calibrated. The pre-chamber analysis does not use it. Closes #48.
- `compute_heat_release(dq_ht_j_per_deg=...)` also accepts a function of the gas temperature.
- `manufactured_cycle(wall_heat_transfer=..., wall_temperature_k=...)`: manufactured cycles that lose heat by a correlation.
- `closed_cycle_energy_residual` (`EnergyResidual`): energy balance of the cylinder averages of a CFD solver over the crank angle. The [CFD output checklist](docs/forte-output-checklist.md) shows the residual of four ANSYS Forte runs and what it excludes. Part of #54.
- `ReactingCharge` and `compute_reacting_exergy_rates`: exergy budget of a premixed gaseous charge that changes from unburned to burned gas, with the reaction exergy of the charge and the destruction from its Gibbs energy. The balance closes within 0.02 % on manufactured cycles, where the constant-composition model with dry air left up to 5 % open. Closes #50.
- `estimate_pressure_offset`: constant offset between the pre-chamber and main-chamber pressure traces, estimated from the compression stroke together with an effective discharge coefficient (known coefficients are found within 1 %). `combusta prechamber --reference-window` (case key `reference_window_deg`) removes it before the analysis; `--offset-uncertainty` (`pressure_offset_uncertainty_pa`) reports the change of every result for a given offset. Closes #49.

### Added: uncertainty and validation
- Measurement uncertainty in comparisons: `combusta compare --measurement` combines the `[measurement]` tables with the numerical uncertainties, `--shared-errors` treats an error as common to all measured cases, and the report and `metrics.csv` show both parts and the uncertainty of every difference. In Python: `measurement_contributions` and the `measurement`, `shared_errors`, and `coverage_factor` arguments of `compare_cases`. Reports say when a `[measurement]` table is not used. Closes #51.
- `combusta validate SIMULATION EXPERIMENT`: ASME V&V 20 validation of every cycle metric, with a report and a CSV file. The report gives the comparison error, the validation uncertainty and the origin of its parts, the interval of the model error, the differences between the two cases, and the metrics for which a part of the uncertainty was not stated; those get no verdict. In Python: `validate_cases` and `write_validation_report`. Closes #52.
- `[experiment]` table of a case file (`ExperimentUncertainty`): number of averaged cycles, cycle-to-cycle standard deviation, and further systematic uncertainties per metric. `combusta compare` and `matched` say that they do not use it.
- `MetricUncertainty.signed_contributions`; the thermal-shock residual now also reaches specific emissions.

### Added: readers and multi-cycle analysis
- Trace format `converge_thermo` (`parse_converge_thermo`): cylinder averages of CONVERGE CFD (`thermo.out`, `thermo_region<n>.out`), with the choice of the engine cycle. `combusta inspect` lists their columns. Checked on published files of three versions. Closes #16.
- Recordings of many cycles in case files: trace format `csv_cycles` (`parse_cycles_csv`) for tables with one pressure column per cycle or with a cycle-number column, and a required `[pegging]` table (`PeggingSettings`). The case holds the mean cycle, so every command can use it. Closes #53.
- `combusta multicycle CASE` (`write_multicycle_report`, `plot_cycles`): pegging offsets, statistics of every metric, misfire and partial-burn cycles for thresholds given by the user, convergence of the COV of IMEP, a figure, and CSV files per metric and per cycle.
- `combusta validate` takes the measured value, the scatter, and the number of cycles from such a recording. ISFC and specific emissions follow from the mean work, not from the mean of the single-cycle ratios.
- Reports warn when the lag-1 autocorrelation exceeds 2/√n (`CycleStatistics.correlated`).
- `write_case_directory(cycles=..., cycle_layout=..., pegging=...)`.

### Changed
- An analysis without wall heat-loss data says that the loss was taken as zero: in the metric notes, in the data checks of the comparison and matched reports, in the pre-chamber report, and in the multi-cycle table.
- A case scalar with the name of a metric computed from the trace (for example `p_max`) raises `ValueError` instead of replacing the computed value. A scalar may still supply a standard metric that could not be computed; the analysis notes say so.
- `load_case` rejects unknown keys in `[uncertainty]`, as it does in the other tables. Valid keys are the standard metrics and the emissions and scalars of the case (`combusta.compare.metric_keys`).
- The pre-chamber report has a data-check section. It states how sensitive the orifice model is to an offset between the two pressure traces, and a failed orifice integration names that offset as a possible cause.
- `compute_exergy_cycle_budget` warns when the closure error exceeds 1 % of the fuel exergy (`EXERGY_CLOSURE_WARNING`, a heuristic). The dry-air default of `compute_exergy_rates` leaves 3-5 % open on burning charges.
- `compute_gci` warns when the three solutions are identical.
- `KnockMetrics.method` states whether MAPO was measured with the band-pass filter or estimated from the pressure-rise rate.
- The orifice integration of the pre-chamber analysis uses plain floats. It is about 50 times faster with noisy pressure traces (13.9 s to 0.3 s with 200 Pa of noise) and gives the same result within the solver tolerance.
- The readers share one module for headers, units, and column matching (`combusta.io.table`). Import paths and error messages are unchanged. Closes #56.

### Fixed
- A pressure trace over the full 720 deg cycle without a temperature stopped with a temperature error, or gave a heat release during the gas exchange. The heat release is now evaluated in the closed part of the cycle only; the net IMEP still uses the whole trace.
- Burn angles were withheld for burning cycles with pressure oscillations or noise: 618 of 2100 measured dual-fuel cycles. The check now sums the heat release over intervals of 5 deg, with a limit of 0.4 instead of 0.5 (`MIN_NET_TO_ABSOLUTE`).
- Burning cycles were reported as "no combustion" when a wrong compression ratio or pressure level made much of the released heat seem to vanish again: 14 480 of 15 000 cycles of a CFR engine. The ratio of expansion to compression work now also shows combustion (`MIN_EXPANSION_TO_COMPRESSION_WORK`, a heuristic). The notes then say that the energy balance does not close and what to check. Both limits are heuristics, checked on 19 109 measured cycles.
- `verify_tdc_phasing` took the motored peak from the samples next to the highest one and followed the noise. It now fits a parabola within ±5 deg (`PEAK_FIT_HALF_WIDTH_DEG`); the scatter between measured single cycles falls from 0.37 to 0.16 deg.
- A gas temperature outside the range of the gas properties is now reported with its crank angle, value, and likely causes.
- `load_ecn_spray_data` took a first data row with an empty cell for a unit row and dropped it without a message; it now reports the missing value. If a header appeared twice, the last column replaced the first; the first is now used, as in the other readers.
- `write_case_directory` lost the pin offset, the crown-area multiplier, the scalars, and the emissions of a case; loading the written case now returns them.
- `manufactured_cycle` failed with a temperature-range error for some pin offsets (for example 1.5 mm and 1.57 mm) when the cycle started at BDC, because SciPy's estimate of the first step ignores `max_step`. All forward integrations now start with `ODE_FIRST_STEP_DEG`.
- The committed example cases (`examples/cases`) had been written before the forward model conserved energy, so `combusta compare` reported about 110 % of the fuel energy as heat release. They are regenerated and release their fuel energy within 0.1 %; a test now checks them.
- `plot_gci_convergence` drew the Richardson curve with the apparent order even when the formal order had limited the extrapolation and the GCI. The curve now uses the order of the GCI and passes through the fine and medium solutions.
- `compute_fuel_chemical_exergy` gave an unknown `fuel_type` the exergy factor of kerosene; it now raises `ValueError`. `"jp-8"` is accepted.

### Removed
- The argument `pressure_coupling` of `hardenberg_hase_delay`. Its value `"additive"`, deprecated since 0.3.0, was not the published correlation; the published product form is now the only one. Remove the argument from calls. Closes #55.
- `ValidationAssistantError`, the name of the base exception before 0.3.0. Use `CombustaError`.

### Tests and continuous integration
- New test modules `test_32` to `test_46`. Three of them use excerpts of measured data (CC BY 4.0) and one an excerpt of a CONVERGE run (MIT); the excerpts are part of the repository, not of the distributions.
- New jobs test the oldest supported dependency versions (on Python 3.11) and Windows. Line coverage below 90 % fails the build, and warnings that no test expects are errors. Part of #57.
- Faster runs: installation with uv, one worker per test module, and forward integrations with steps of up to 1 deg (`ODE_MAX_STEP_DEG`) at the same accuracy with 2 to 8 times fewer evaluations.
- The altitude example is tested in a temporary directory (`--out`) and against the README table; the former test passed on the committed figures even if the example wrote none. The type check runs once per job instead of in seven tests.
- Tests for gaps found with 190 random small errors put into the numerical modules, among them unit and species tables, displayed units, jet timing, the exergy balance residual, and weighted fit deviations (`tests/test_35_tables_and_units.py`, `tests/test_36_closed_form_details.py`). The tests now detect 181 of the 190.

### Documentation
- [Comparison with measured engine data](docs/validation.md), a new page with methods, results, and limits.
- README: reorganized introduction, feature overview, and roadmap; corrected statements about the Forte readers; limitations of the orifice model, missing wall heat loss, direct injection, and the exergy gas model.
- Documentation site: new home page, roadmap, and changelog pages.

## [0.5.0] - 2026-12-19

First release on PyPI (`pip install combusta`) and first contact with real data: four ANSYS Forte closed-cycle runs of a hydrogen engine (open chamber and pre-chamber, two spark timings each). Solver output is not distributed; the checks run locally. The library is still **not validated against engine measurements** (issues #11 and #16 wait for data).

### Distribution
- Published on PyPI by trusted publishing (OIDC) from the release workflow: no API token is stored; PyPI attestations are generated by `pypa/gh-action-pypi-publish`. The wheel and sdist remain attached to the GitHub release with build provenance attestations. The PyPI project description is `PYPI_README.md` (absolute links, no GitHub-only math); the documentation site is the project's documentation URL. Closes #29.

### Added (multi-cycle analysis)
- `combusta.multicycle`: `MultiCycleTrace` (consecutive cycles on one grid, ensemble mean); the four single-transducer pegging procedures compared by Randolph (1990): `peg_to_reference_pressure` (inlet BDC pressure equal to the manifold pressure), `peg_to_mean_pressure` (window mean, e.g. exhaust stroke, equal to a reference pressure), and `peg_polytropic` with a fixed exponent (least squares on pressure residuals, da Silva et al., 2019, Eq. 5) or with the exponent estimated per cycle (nonlinear least squares, Zhang & Shen, 2017); no default exponent; `cov_convergence` (COV against the number of cycles, 3 % criterion of da Silva et al., 2019); `analyze_cycles` (metrics of every cycle and of the mean cycle, `CycleStatistics` with mean, standard deviation, COV and LNV of IMEP, percentiles, Type A uncertainty of the mean, lag-1 autocorrelation, and `standard_uncertainty(u_B)` for `u_D`), and misfire / partial-burn classification with user-given thresholds. README Section 15. The reader for test-bench files waits for an example export. Closes #12.
- `tests/test_30_multicycle.py`.

### Added (documentation)
- Documentation site (MkDocs, Material, mkdocstrings with NumPy docstrings): home, tutorial, case-file reference, CFD output checklist, the mathematical formulation (generated from the README at build time by `tools/mkdocs_hooks.py`, so it has one source), and an API reference of every module. LaTeX in the docstrings renders with MathJax. The `Documentation` workflow builds it with `--strict` on pull requests and deploys it to GitHub Pages from `main`; `docs` extra in `pyproject.toml`. `tests/test_29_docs_site.py`. Closes #26.
- `docs/tutorial.md`: end-to-end walkthrough on manufactured data (generate cases, inspect, grid uncertainty, comparison, matched CA50 and MBT, pre-chamber, measurement uncertainty, reading the reports). `tests/test_27_tutorial.py` runs every block, so the tutorial cannot go stale. Closes #25.
- The command line expands wildcard patterns of case paths itself (`expand_case_patterns`), so `combusta matched sweeps/*/*` also works in PowerShell and `cmd`.

### Added (reports)
- `--figure-format png|pdf|svg` for `compare`, `matched`, and `prechamber` (`figure_format=` in the report functions). PDF and SVG carry no creation date (byte-identical when rewritten); PDF figures embed TrueType fonts. The Markdown report embeds SVG and links PDF.
- `CaseComparison.to_latex()`, `MatchedComparison.to_latex()` (`rows_to_latex`, `latex_escape`) and `table.tex` next to `report.md` and `matched_report.md`: booktabs table in display units, significance markers explained in the caption. `ComparisonReport.table_path`, `MatchedReport.table_path`. Closes #24.
- `tests/test_26_thesis_output.py`.

### Added (pre-chamber)
- `analyze_pre_chamber(..., burned_mixture=...)`: each volume tracks its burned mass fraction, blends its properties by it, and accounts for burned gas carried by the jet; the gross heat release is the chemical heat release at 298.15 K (open-zone extension of `composition_change_factor`). New `PreChamberResult` fields `pre_chamber_burned_fraction`, `main_chamber_burned_fraction`, `property_iterations`. Closes #13.
- `manufactured_pre_chamber_cycle(..., composition="burned_unburned", combustion_efficiency=...)`: manufactured two-volume cycle with burned/unburned composition.
- `tests/test_25_prechamber_composition.py`.

### Changed (pre-chamber)
- `write_pre_chamber_report` and `analyze_case_pre_chamber` use burned/unburned composition by default (`variable_composition=True`), as the single-zone analysis does. On a manufactured hydrogen cycle at λ = 2 the frozen model missed the main-chamber heat release by about 6 %; reports of earlier versions are affected.

### Continuous integration
- Faster and more reliable test runs. The manufactured pre-chamber cycles are integrated with RK45 instead of LSODA (`PRE_CHAMBER_ODE_METHOD`): the orifice flow is not Lipschitz at equal pressures, and a relative change of 1e-12 in the inputs could raise LSODA's cost a hundredfold (one fixture took 452 s in the coverage job). RK45 is also more accurate (4e-8 against 1.7e-7 relative to an rtol = 1e-12 reference). `tests/test_28_integrator_robustness.py` bounds the number of right-hand-side evaluations under such perturbations.
- Tests run in parallel with `pytest-xdist` (`-n auto --dist loadscope`); the coverage job uses the `sys.monitoring` core (`COVERAGE_CORE=sysmon`). Locally the suite with coverage runs in 20 s instead of about 45 s without it.
- The tolerance of the burned-mass identity in `test_25` matches the global error of the ODE solver (1e-6; Python 3.12 CI gave 5e-8 against 1e-8).
- Python 3.14 added to the test matrix and the classifiers. The Python 3.12 job measures line coverage with `pytest-cov` and writes the total and the per-module table to the job summary; no floor is enforced yet. Closes #27.

### Added (emissions)
- `[emissions_ppm]` case-file table with `basis = "wet" | "dry"`, converted to mass per cycle with `species_mass_from_mole_fraction`; the comparison and matched reports list the unit each species was given in. `mole_fraction_from_species_mass` is the inverse conversion. Closes #23.
- `tests/test_24_emissions_ppm.py`.

### Added (matched comparison)
- MBT comparisons propagate the MBT-timing uncertainty into every metric: `MatchedPoint.sensitivities` (PCHIP slope), `MBTResult.residual_dof` and `coverage_factor` (Student t, JCGM 100:2008 Annex G), `MatchedComparison.timing_uncertainties`; row uncertainties combine it in quadrature with the numerical uncertainty, and the matched report lists both parts. Closes #22.

### Added (verification)
- `space_time_least_squares` and `SpaceTimeFit`: spatial and temporal error terms fitted to runs on arbitrary grids and time steps (Eça, Vaz, Toxopeus & Hoekstra, 2019, Eq. 4 and Sec. 2.3.3).
- `iterative_error_estimate` and `IterativeErrorFit`: iterative error from four or more convergence criteria without a solution converged to machine accuracy (Eça et al., 2019, Eq. 3).
- `SpaceTimeErrorTerms.spatial_uncertainty` / `temporal_uncertainty` with the two-grid factor of safety 3 (`TWO_GRID_SAFETY_FACTOR`, Roache, 2009, Sec. 5.9).
- Documentation: adaptive time stepping handled by scaling the stored time-step sequence (Roache, 2009, Sec. 8.11); Eça et al. (2019) show that the root-sum-square of numerical error contributions is not conservative.
- `tests/test_23_unsteady_numerical_errors.py`.
- `combusta.vv.space_time`: time-step uncertainty and its combination with the grid uncertainty — `space_time_error_terms` (spatial and temporal error terms from three solutions, Oberkampf & Roy, 2010, Eqs. 8.87-8.92; Roy, 2005), `matched_time_refinement_ratio` (r_t = r_x^(p/q), Eq. 5.35), `combine_numerical_uncertainties` (linear sum, Oberkampf & Roy Eq. 13.24 and NIST IR 8298 Eq. 14; root-sum-square of Stern et al., 2001, as an option). Time-step studies use `compute_gci` and `least_squares_uncertainty` with the time steps as cell sizes (Celik et al., 2006). Closes #28.
- `tests/test_22_space_time_uncertainty.py`.
- `combusta.vv.least_squares`: numerical uncertainty from four or more grids by the least-squares procedure of Eça & Hoekstra (2014, J. Comput. Phys. 262, 104-130) — `least_squares_uncertainty` (power-series fits with and without weights, estimator selection, safety factor, and Eqs. 20-21), `PowerSeriesFit`, `LeastSquaresUncertaintyResult`, `grid_weights`; `numerical_uncertainty_from_least_squares` for V&V 20 with a user-chosen coverage factor. Closes #15.
- `tests/test_21_least_squares_uncertainty.py`.

### Added (measurement)
- `combusta.thermal_shock`: thermal-shock error of piezoelectric pressure transducers. `ThermalShockImepCorrelation` with the gross-IMEP corrections of Rai et al. (1999, SAE 1999-01-1329, Eq. 2) for the Kistler 6123 and 6125A (`RAI_1999_KISTLER_6123`, `RAI_1999_KISTLER_6125A`, `THERMAL_SHOCK_CORRELATIONS`), and `thermal_shock_pressure_error`, the crank-angle-resolved error from the diaphragm surface temperature of Lee et al. (2005, SAE 2005-01-2092, Eq. 3).
- `PressureMeasurementUncertainty(thermal_shock=...)`, the `[measurement] thermal_shock` case-file key, and `combusta measurement --thermal-shock`: the budget reports the correction of the gross-work metrics (not applied to the nominal values) and the residual of the corrected IMEP as a rectangular source; out-of-range operating points are noted. Closes #14.
- `tests/test_20_thermal_shock.py`.

### Added (sprays)
- `combusta.spray.liquid_length`: liquid-length scaling law of Siebers (1999, SAE 1999-01-0528) — `siebers_saturation_state` (solves Eq. 8 for the saturation temperature and B), `liquid_length_from_b` and `siebers_liquid_length` (Eq. 18b), `dimensionless_liquid_length` (Eq. 18a), `fuel_ambient_flow_ratio` (Eq. 17), `siebers_spreading_angle_deg` (Eq. A2), constants `SIEBERS_A`, `SIEBERS_B`, `SIEBERS_B_THEORETICAL`, `SIEBERS_ANGLE_C`. Fuel properties are supplied by the user (`FuelVaporizationProperties`); no property data are shipped. Closes #18.
- `tests/test_19_liquid_length.py`.
- `combusta.spray.variable_profile`: steady variable-profile fuel jet of Musculus and Kattke as given by Pickett et al. (2011, SAE 2011-01-0686): `steady_jet_mixing` (cross-section-averaged, centreline, and local fuel volume fraction, fuel-ambient ratio, mixture fraction, equivalence ratio; Eqs. 1-3, 11, A6, A8), `variable_profile_penetration` and `variable_profile_time` (constant-beta penetration, Eq. 12), `profile_momentum_factor` (Eq. 11).
- `tests/test_18_variable_profile_jet.py`: profile averages and the penetration-rate equation (Eq. B2) checked by numerical quadrature; uniform-profile limit against Naber and Siebers (1996).

### Documentation (sources)
- README Section 3 and `composition_change_factor`: Heywood (2018, Sec. 9.2.2) derives the classical heat-release rate neglecting the change of the gas constant, which is justified only when burned and unburned gas have nearly the same molecular weight.
- README Section 13 and `naber_siebers_penetration`: the later revision of the dispersion constant `a` reported by Pickett et al. (2011); reference added.

### Fixed
- Forte `thermo.csv`: the `In-cylinder volume` and `In-cylinder mass` columns are now recognized, so a stock export no longer needs a column mapping.
- `ColumnSpec` (and `[trace.columns]`) accepts a header written with its unit, for example `"In-cylinder volume (cm3)"`, as the documentation already implied.
- Slider-crank geometry with a pin offset: crank angles are now measured from TDC (minimum volume) instead of from the crank position on the cylinder axis. A 1.57 mm offset had shifted TDC by 0.43 deg and the volume check of a Forte export by 1.5 %. **Changes results for cases with `pin_offset_m` != 0.**
- Single-zone heat release with burned-gas properties now accounts for the change of the gas constant and of the sensible energy as unburned gas turns into burned gas (`composition_change_factor`, `compute_heat_release(composition_change=True)`, the default). The classical equation underestimated the heat release of hydrogen by 5.7-7.3 % on the Forte runs and by 8.8 % in a manufactured cycle at lambda = 2; for stoichiometric methane the change is about 1 %. **Changes gross heat release, burn fractions, and heat-release fraction for all cases with `lambda_air`**; `composition_change=False` restores the classical rate.
- `manufactured_cycle` now conserves energy with absolute internal energies (the pressure responds to the change of composition), so its heat release is no longer recovered exactly by the classical equation it was built from.

### Added
- `parse_engine_summary` and `ForteEngineSummary`: reader for Forte `engine_summary.csv`, with SI conversion and burn angles mapped from the 0-720 deg cycle to deg ATDC.
- `SliderCrankGeometry.tdc_crank_offset_deg`, `REFERENCE_TEMPERATURE_K`.
- `tests/test_16_forte_real_data.py` (Forte header layout, TDC reference, summary reader, energy-conserving heat release) and `tests/test_17_forte_validation.py` (runs on local Forte output when `COMBUSTA_FORTE_DATA` is set: IMEP, peak pressure, and wall heat loss against the solver summary).

### Documentation
- README: TDC reference with pin offset (Section 1), composition-change factor (Section 3), project status, verification table.
- `docs/forte-output-checklist.md`: comparison with the solver summary and a new section on the energy balance of the CFD run (the first Forte runs lost about 10-20 % of the chemical heat release without reporting it as wall heat; Combusta's heat release matched the chemical heat release minus this residual within 1 %).
- `docs/case-file.md`: pin-offset convention and headers with units in `[trace.columns]`.
- README: the GCI sign function uses `\mathrm{sgn}` (GitHub math does not allow `\operatorname`, so the equation block did not render); scope, Turkish summary, quick start (measurement uncertainty), package table, limitations, development notes, and citation version brought up to date.
- CONTRIBUTING: module map, SI boundary rules for case files and reports, test-speed guidance; SECURITY: scope covers case files, generic traces, and written reports, and states that case files are trusted input; CODE_OF_CONDUCT: private reporting path clarified.
- Issue and pull-request templates updated; a contact link to the case-file reference added.
- `ACCESSIBILITY.md`: outputs, colour scheme, known limitations, and how to report barriers.
- `benchmarks/README.md` rewritten as a local workspace for open reference data; data files in `benchmarks/` are ignored by Git.

## [0.4.0] - 2026-11-26

From exported data to a comparison report, and the analyses needed to compare an open-chamber and a pre-chamber engine: case files and a command line, comparison at matched combustion phasing or MBT timing, a two-volume pre-chamber analysis, and the uncertainty of pressure-derived metrics from measurement errors. All new models are verified against closed-form results and manufactured solutions; the library has **still not been validated against engine or CFD measurements**.

### Added (measurement uncertainty)
- `combusta.measurement`: `PressureMeasurementUncertainty` (TDC phasing, pegging offset, gain, noise), `perturb_pressure`, and `pressure_measurement_uncertainty` with a linear uncertainty budget (central differences, JCGM 100:2008) and a Monte Carlo propagation (JCGM 101:2008) reported with the standard error of its standard deviation. A traced temperature is replaced by the ideal-gas reconstruction when the trapped mass is known.
- `[measurement]` table in case files, `combusta measurement` (with `--savgol` to reproduce the filtering of real data), `write_measurement_report`.
- `tests/test_15_measurement_uncertainty.py`.
- Documentation: README Section 8 (measurement uncertainty), Brunt & Emtage (1996), Randolph (1990), and JCGM 101:2008 references; case-file reference.

### Added (pre-chamber)
- `combusta.prechamber`: isentropic orifice flow with choking (`orifice_mass_flow`, `critical_pressure_ratio`, `transfer_rate`), open-system apparent heat release with mass exchange (`zone_apparent_heat_release`), two-volume analysis `analyze_pre_chamber` (zone masses from exported masses, exported temperatures, or the orifice model integrated from the trapped mass), `pre_chamber_metrics` (pressure difference, jet start/end, jet mass, peak jet flow, choked share, heat release of both volumes and pre-chamber share, burn fractions), and `estimate_discharge_coefficient`.
- `[pre_chamber]` table in case files (`PreChamberInput`), `combusta prechamber`, `write_pre_chamber_report`, `plot_pre_chamber`.
- `manufactured_pre_chamber_cycle` and `write_pre_chamber_case_directory` for verification.
- `tests/test_14_prechamber.py`.
- Documentation: README Section 10 (later sections renumbered), Toulson et al. (2010) reference, case-file and checklist updates.

### Added (matched comparison)
- `combusta.sweep`: `build_sweep`, `metrics_at` (PCHIP interpolation to a target CA50 or spark timing, no extrapolation), `find_mbt` (quadratic least-squares vertex of gross IMEP with delta-method uncertainty), and `compare_matched` (configurations at matched CA50 or at their own MBT timing, with the significance test of `compare_cases`).
- `configuration` key in `case.toml`; `combusta matched CASE ... (--ca50 DEG | --mbt)`; `write_matched_report` and `plot_sweep_overview`.
- `ignition_timing` metric in cycle metrics; `manufactured_cycle(ignition_timing_deg=...)`.
- `tests/test_13_matched_comparison.py`.
- Documentation: matched comparison in the README (Section 9, quick start, verification table), `configuration` and `combusta matched` in `docs/case-file.md`, sweep planning in `docs/forte-output-checklist.md`, and `examples/matched_sweep_demo.py`.

### Added (data intake and command line)
- **Case files** (`combusta.casefile`): `load_case` builds an `EngineCase` from a `case.toml` (geometry, operating point, fuel by name or as a table, trace file and format, column map, wall heat-loss sign, scalars, emissions, uncertainties, metadata). Unknown keys are rejected. The trace file's SHA-256 is recorded. Format reference in `docs/case-file.md`.
- **Column mapping** for all readers: `ColumnSpec(column, unit)` and a `columns=` argument on `parse_thermo_csv`, `parse_spray_csv`, and `parse_dynamic_csv`; `inspect_columns` lists headers, units, and matched fields. Error messages name the available columns. Repeated headers get a numeric suffix instead of overwriting each other.
- `parse_trace_csv` (`combusta.io.trace_csv`): generic crank-angle table reader for test-bench and 1D-model data; only crank angle and pressure are required.
- **Reports and command line**: `write_comparison_report` (`combusta.report`) and the `combusta` command with `inspect` and `compare`; the report contains provenance, data checks (volume consistency, missing inputs, unused uncertainty keys), the comparison table, analysis settings and notes, a metrics CSV, and a pressure / heat-release overlay (`plot_case_overlay`).
- `combusta.synthetic`: `manufactured_cycle` (forward-integrated single-zone cycle with Wiebe heat release, composition-dependent gas properties, and optional wall heat loss) and `write_case_directory`, for testing an analysis chain before real data exist.
- `docs/forte-output-checklist.md`: outputs a CFD run must write for case comparison, grid studies, and pre-chamber analysis.
- `examples/make_example_cases.py` and two manufactured example cases in `examples/cases/`.
- `tests/test_12_data_intake.py`.

### Changed
- Manufactured cycles (`manufactured_cycle`, `manufactured_pre_chamber_cycle`) evaluate their right-hand side with plain-float NASA polynomials and slider-crank kinematics instead of the array APIs; the same equations, about 10 and 35 times faster. The test suite uses the same helpers in its own forward models and runs pyrefly once per session instead of once per package; the local suite time drops from about 72 s to 41 s.
- CI no longer runs the altitude demo as a separate step (the test suite already runs it) and prints the 15 slowest tests.
- CI runs on pull requests and on pushes to `main` only (previously on every push as well, which ran the suite twice per pull request), cancels superseded pull-request runs, and can be started manually.

### Fixed
- `write_case_directory` writes LF line endings on every platform, so the SHA-256 of a written trace no longer depends on the operating system (#17).
- Without a temperature trace, `compute_cycle_metrics` reconstructed the temperature with the unburned gas constant. It now passes the trapped mass to `compute_heat_release(trapped_mass_kg=...)`, which evaluates $T = PV/(m R(x_b))$ inside the $x_b$ iteration. For hydrogen at λ = 2 the old behaviour overstated the gross heat release of a manufactured case by 0.4 %.

## [0.3.0] - 2026-11-25

First release under the name **Combusta**. Versions 0.1.0 and 0.2.0 were published as `ice-cfd-validation-assistant`. This release has been verified against closed-form solutions and published reference data, but **not yet validated against engine or CFD measurements**.

### Repository
- Security policy with private vulnerability reporting, a code of conduct (Contributor Covenant 2.1), rewritten contribution guidelines, issue forms (bug report, physics/reference issue, feature request), and a pull request template.
- Dependabot for Python dependencies and GitHub Actions; CodeQL code scanning.
- Release workflow that builds the sdist and wheel, checks them with `twine`, smoke-tests the wheel outside the source tree, attaches them to the GitHub release, and generates build provenance attestations.
- Package classifier changed from "Beta" to "Alpha" to reflect the validation status.

### Documentation
- README rewritten: scope, quick start, package overview, a complete mathematical formulation, a verification table that names the reference of every check, assumptions and limitations, and a verified reference list. Third-party license notices moved from `LICENSE` (now the plain MIT text) into the README and corrected.
- Corrected citations: Gatowski et al. (1984) is SAE 841359; Caton (2000) is SAE 2000-01-1081; Rakopoulos & Giakoumis (2006) is a review in *Progress in Energy and Combustion Science*; the 2008 TDC paper by Pipitone et al. is SAE 2008-36-0059.
- `CITATION.cff` rewritten and validated against the CFF 1.2.0 schema.

### Changed (example)
- `examples/altitude_sweep_demo.py` rewritten: start of combustion now comes from the Livengood-Wu prediction on the motored state (it previously started before the predicted ignition), the turbocharger holds manifold pressure up to a critical altitude, the GCI figure is labeled as a manufactured example, and synthetic spray samples are no longer labeled as Forte output.

### Fixed
- **Hardenberg–Hase ignition delay** now uses the published form, in which the temperature and pressure terms multiply inside the exponent (Hardenberg & Hase, 1979; Heywood, 2018, Eq. 10.37). The former default added them, which lengthened delays by a factor of about 2.3 at typical conditions (0.46 ms vs. 0.20 ms at 900 K, 60 bar, CN 50). `pressure_coupling="additive"` remains for reproducing old results and emits a `DeprecationWarning`.
- The 1.24 MPa Hardenberg–Hase limit is described as the validity limit of the correlation (its pressure term is singular), no longer as a physical auto-ignition or misfire threshold.
- **Exergy budget**: exergy destruction is now computed from entropy generation (Gouy–Stodola) instead of as the balance residual, so `closure_error_j` is a real consistency check of the inputs (it was zero by construction). New `balance_residual_rate_j_per_deg`, `e_released_j`, `e_unreleased_j`, and `unreleased_share_pct`. Thermomechanical exergy is no longer clipped at zero.
- **GCI**: divergent triplets emit a `UserWarning`; the new `formal_order` argument caps an apparent order above the formal order of the scheme (Roache, 1998), reported via `order_used_p` and `order_limited`.
- Naber & Siebers (1996) penetration was mislabeled "Siebers (1999)"; Siebers (1999) is the liquid-length scaling, which is not implemented. The altitude spray risk docstring now states that tip penetration is not a liquid wall-wetting criterion.
- `compute_knock_metrics` documents that MAPO needs a local pressure signal; spatially averaged CFD pressure is not suitable.

### Changed
- Project renamed from `ice-cfd-validation-assistant` / `ice_cfd_validator` to **Combusta** (`combusta`), reflecting the move to a fuel-agnostic engine analysis, case comparison, and V&V toolkit. The GitHub repository is now `alpztel/combusta`; old URLs redirect.
- Base exception renamed to `CombustaError`; `ValidationAssistantError` remains as an alias.
- Removed the AST "no explicit loops" test audits; the pyrefly type check is kept.

### Added
- `combusta.thermo.fuels`: `Fuel` (any C<sub>x</sub>H<sub>y</sub>O<sub>z</sub>, including pure H<sub>2</sub>), stoichiometric air-fuel ratio, reactant/product species and NASA mixtures for any air-excess ratio λ (rich mixtures for carbon-free fuels), element bookkeeping, and the fuel library `HYDROGEN`, `METHANE`, `ISO_OCTANE`, `N_DODECANE`, `DIESEL_SURROGATE`, `JET_A1_SURROGATE`.
- GRI-Mech 3.0 NASA polynomials for H<sub>2</sub> and CH<sub>4</sub>.
- `blend_burned_unburned`: mass-weighted unburned/burned gas properties at mass fraction burned x<sub>b</sub>.
- `compute_heat_release(..., burned_mixture=...)`: x<sub>b</sub>-dependent γ resolved by fixed-point iteration (Gatowski et al., 1984; Brunt et al., 1998). Results expose `mass_fraction_burned` and `property_iterations`.
- `combusta.case`: source-independent `EngineCase`, `OperatingPoint`, and `CycleTrace`, with `EngineCase.from_forte_thermo`, provenance (`source`, including `"synthetic"` for verification fixtures), ideal-gas temperature reconstruction, and a geometry/volume consistency check that detects crank-angle offsets.
- `combusta.compare`: `compute_cycle_metrics` (peak pressure and phasing, max. pressure-rise rate, gross/net IMEP, gross indicated power, efficiency and ISFC, CA10/50/90, heat release) and `compare_cases` with baseline differences, significance against the combined numerical uncertainty U<sub>Δ</sub> = √(U<sub>a</sub>² + U<sub>b</sub>²), Markdown/DataFrame output, and a banner for synthetic data. `uncertainty_from_gci` converts a GCI result into an absolute uncertainty and rejects divergent triplets.
- `combusta.emissions`: exhaust amount and water fraction of complete combustion, ppm (wet/dry) to mass per cycle with NOx as NO<sub>2</sub> equivalent, specific emissions (g/kWh), emission indices (g/kg fuel), and combustion efficiency from exhaust chemical energy (Heywood, 2018, Eq. 4.69).
- `EngineCase.emissions_kg_per_cycle`: emission masses are turned into `is_<species>`, `ei_<species>`, and `combustion_efficiency` metrics and appear in `compare_cases` tables.
- `combusta.vv.validation` (ASME V&V 20-2009): `validate` (comparison error E = S − D, validation uncertainty u<sub>val</sub>, model-error interval E ± k·u<sub>val</sub>, scalar or crank-angle-resolved), `numerical_uncertainty_from_gci`, `sensitivity_coefficient`, `input_uncertainty` (first-order propagation), and `experimental_uncertainty` (GUM Type A + Type B).
- `tests/test_10_emissions_and_validation.py`: exhaust mass conservation, NIST molar masses, wet/dry conversion, Heywood combustion efficiency, closed-form GUM statistics, and exactness of central differences for quadratic responses.
- CI fix: `cumulative_trapezoid(..., initial=0)` for scipy-stubs 1.18.
- Combustion plausibility check (net vs. absolute apparent heat release) so motored or misfiring traces do not yield spurious CA50 values.
- `EngineCase.from_forte_thermo(..., wall_heat_loss_sign=...)` to align the exported wall heat-loss sign with the Combusta convention (positive = heat leaving the gas).
- `tests/test_09_case_comparison.py`: Otto-cycle efficiency limit, analytical Wiebe CA10/50/90, zero work of a reversible motored cycle, and the GCI bound on a power-law triplet.
- `tests/test_08_fuels_and_case.py`: checks against NIST-JANAF/ATcT data and Heywood (2018) stoichiometry, element conservation, and a manufactured-solution verification of the x<sub>b</sub>-dependent heat release.

## [0.2.0] - 2026-11-08

### Added
- **`combusta.ignition` (Step 6 — High-Altitude Auto-Ignition Kinetics & CFD Diagnostics)**:
  - `correlations.py`: Arrhenius-type empirical auto-ignition models (`arrhenius_state_delay`, `compute_apparent_activation_energy`, `scale_activation_energy`) with verified Wolfer (1938) and Assanis et al. (2003) parameters for EN590 Diesel and Jet-A1 / JP-8 / F-34.
  - Hardenberg & Hase (1979, SAE 790493) global ignition delay correlation (`hardenberg_hase_delay`, `HardenbergHaseResult`) supporting both classic additive and multiplicative pressure coupling, apparent activation energy scaling from Cetane Number ($E_a = 618840 / (\text{CN} + 25)$), and strict $P_{\text{TDC}} \le 1.24\ \text{MPa}$ (`12.4 bar`) singularity guards.
  - `livengood_wu.py`: Vectorized Livengood-Wu (1955) auto-ignition integral solver (`solve_livengood_wu`, `livengood_wu_integral`, `LivengoodWuResult`) on dynamic in-cylinder pressure and temperature histories. Features Hermite cubic sub-grid interpolation for off-node SOI injection angles, exact machine-precision root solving ($I(\theta_{\text{SOC}}) = 1.0$), and high-altitude misfire detection ($I(\theta) < 1.0$).
  - `cfd_detector.py`: Multi-criteria chronological ignition detector (`extract_cfd_ignition_metrics`, `CFDIgnitionMetrics`) resolving evaporative cooling trough energy ($Q_{\text{evap}}$ [J]), zero-crossing $\theta_{\text{SOC}}^{\text{AHRR0}}$, $\text{CA01}$, $\text{CA02}$, $\text{CA05}$, and maximum pressure curvature $\theta_{\max(d^2P/d\theta^2)}$.
  - Two-stage ignition cool-flame separator (`detect_two_stage_ignition`, `TwoStageIgnitionResult`) decomposing Low-Temperature Heat Release (LTHR), Negative Temperature Coefficient (NTC) dwell, and High-Temperature Heat Release (HTHR) peaks, with defensive single-stage false-positive prevention.
- **`combusta.exergy` (Step 7 — Second-Law Thermodynamics & Exergy Budget)**:
  - `dead_state.py`: Altitude-dependent thermodynamic dead-state generator (`DeadStateConditions.from_altitude`) via ISO 2533 extending from sea level through the $11\ \text{km}$ tropopause to the $15\ \text{km}$ isothermal stratosphere.
  - Kotas (1995) fuel chemical exergy calculator (`compute_fuel_chemical_exergy`, `FuelChemicalExergy`) supporting mass ratio $h/c$, atomic ratio $(H/C)$ with NIST IUPAC atomic weights ($M_H = 1.00794, M_C = 12.0107$), and predefined fuel factors (`DIESEL_EN590_EXERGY_FACTOR`, `JET_A1_EXERGY_FACTOR`, `HYDROGEN_EXERGY_FACTOR`).
  - `second_law.py`: Vectorized thermomechanical exergy engine (`compute_thermomechanical_exergy`) strictly positive-definite over $50 \times 50$ $(T, P)$ Gibbs convexity grids, with NASA RP-1311 14-coefficient polynomial entropy continuity ($|\Delta e_{\text{tm}}| < 0.01\ \text{J/kg}$ across $T = 1000\ \text{K}$) and exact Maxwell partial derivative identities.
  - Closed-cycle Second-Law exergy rate and cumulative budget solver (`compute_exergy_rates`, `compute_exergy_cycle_budget`, `ExergyRatesResult`, `ExergyCycleBudget`) proving Gouy-Stodola theorem ($E_{\text{dest}} = T_0 S_{\text{gen}}$) closure within $5 \times 10^{-7}\ \text{J}$, 100.0000% closed-cycle budget closure with $< 10^{-9}\ \text{J}$ error, and high-altitude exhaust blowdown exergy recovery potential ($+24.87\%$ gain at $30{,}000\ \text{ft}$).
- **Centralized Test Architecture & Pytest Markers (`tests/`)**:
  - Consolidated 11 fragmented test scripts into 7 modular, standard-compliant test suites (`test_01` through `test_07`) sharing central fixtures (`conftest.py`: `standard_engine_geom`, `generate_synthetic_rk45_cycle`, `assert_package_vectorized_and_typed`).
  - Configured custom pytest markers `unit` and `strict_audit` in `pyproject.toml` enabling fast unit runs (`pytest -m unit` in 4.35s) and rigorous analytical torture audits (`pytest -m strict_audit` in 19.62s).
  - All 65 tests passing with zero explicit element-wise loops in numerical packages and 0 errors in `pyrefly check`.

## [0.1.0] - 2026-11-07

### Added
- **`combusta.constants`**:
  - Exact CODATA 2018 / CIPM-2007 / NIST SP 811 fundamental constants (`R_UNIVERSAL`, `MOLAR_MASS_DRY_AIR`, `R_SPECIFIC_DRY_AIR`, `STD_GRAVITY_M_S2`, `STD_ATM_PA`, `ZERO_CELSIUS_K`, `FEET_TO_M`).
  - Eight strict-SI conversion dictionaries (`PRESSURE_TO_PA`, `VOLUME_TO_M3`, `LENGTH_TO_M`, `MASS_TO_KG`, `TIME_TO_S`, `ANGLE_TO_DEG`, `TEMP_TO_K`, `HEAT_RATE_TO_J_PER_DEG`) supporting metric, CGS (`dyne/cm^2`, `erg/CA`), and affine Celsius (`degC -> K`) tokens.
  - Vectorized ISO 2533:1975 International Standard Atmosphere model (`compute_isa_conditions`, `ISAConditions`) covering both the linear-lapse troposphere (`0–11,000 m`) and isothermal lower stratosphere (`11,000–20,000 m`).
- **`combusta.io`**:
  - `forte_parser.py`: Automated 1-row and 2-row header parsers (`parse_thermo_csv`, `parse_spray_csv`, `parse_dynamic_csv`) returning immutable `ForteThermoData`, `ForteSprayData`, and `ForteDynamicData` containers with strict positivity bounds and `source_units` audit provenance.
  - `ecn_loader.py`: Sandia Engine Combustion Network (ECN Spray A / Spray D) experimental loader (`load_ecn_spray_data`, `ECNSprayDataset`) supporting comma- and whitespace-delimited tables, `#`/`%` comment headers, pre-SOI timestamp trimming, and experimental standard-deviation (`u_D`) extraction.
- **`combusta.signal`**:
  - `savgol_zero_phase` and `butterworth_zero_phase` (`sosfiltfilt`) zero-phase pressure smoothing and acoustic bandpass filters preventing artificial `CA50` crank-angle phase lag.
  - Loop-free `compute_derivative` combining 5-point $\mathcal{O}(\Delta\theta^4)$ central/Fornberg boundary stencils on uniform grids with analytical `CubicSpline` differentiation on non-uniform adaptive CFD grids.
- **`combusta.thermo`**:
  - `kinematics.py`: Centered and wrist-pin-offset slider-crank solver (`SliderCrankGeometry`, `KinematicsState`, `compute_kinematics`, `compute_slider_crank_kinematics`) with exact analytical $dV/d\theta$ (`rad -> deg` Jacobian) and sub-degree motored TDC loss-angle auditor (`verify_tdc_phasing`, `TDCPhasingResult`).
  - `nasa_polynomials.py`: 14-coefficient (two-interval `200–1000 K` & `1000–6000 K`) NASA RP-1311 / GRI-Mech 3.0 ideal-gas property engine (`NASAGasMixture`, `DRY_AIR`, `DIESEL_BURNED_PRODUCTS`, `STOICHIOMETRIC_PRODUCTS`, `mix_nasa_species`, `make_combustion_mixture`, `compute_cp`, `compute_cv`, `compute_gamma`).
  - `heat_transfer.py`: Vectorized Woschni (1967, SAE 670931) and Hohenberg (1979, SAE 790825) in-cylinder wall heat-transfer models (`WoschniCorrelation`, `HohenbergCorrelation`, `compute_woschni_heat_transfer`, `compute_hohenberg_heat_transfer`).
  - `heat_release.py`: Heywood (2018) single-zone First-Law net and gross AHRR (`compute_heat_release`), sub-degree cubic-spline `CA10`/`CA50`/`CA90` MFB solver (`extract_burn_fractions`), Gross/Net `IMEP` & `PMEP` (`compute_imep`), and `MAPO` + Eng (2002) acoustic Ringing Intensity (`compute_knock_metrics`).
- **`combusta.spray`**:
  - Vectorized continuous ($C^0$) Hiroyasu & Arai (1990, SAE 900475) two-regime spray penetration (`hiroyasu_arai_penetration`).
  - Vectorized Newton-exact Naber & Siebers (1996, SAE 960034) / Siebers (1999) momentum scaling (`naber_siebers_penetration`).
  - High-altitude gas-density over-penetration and sub-step piston-bowl wall-impingement auditor (`evaluate_altitude_spray_risk`) plus asynchronous CFD error norms (`compute_spray_validation_metrics`: `RMSE`, `MAPE`, $L_2$, $L_\infty$).
- **`combusta.vv`**:
  - Roache (1998), Celik et al. (2008), and ASME V&V 20-2009 three-mesh verification module (`compute_grid_size`, `compute_gci`, `GridSizeResult`, `GCIResult`) featuring 3D cube-root grid sizing, non-uniform $q(p)$ fixed-point / Brent root-finding, and `NaN`-proof Adaptive Mesh Refinement (AMR) oscillatory convergence handling.
- **`combusta.plotting`**:
  - Headless Agg 300-DPI SAE/IEEE STIX-mathtext diagnostic figure generators (`plot_thermo_diagnostics`, `plot_pv_log_diagram`, `plot_altitude_spray_comparison`, `plot_gci_convergence`).
- **Verification, Showcase & CI/CD**:
  - End-to-end non-proprietary Aero-Diesel altitude sweep (`examples/altitude_sweep_demo.py`: `0 ft`, `15,000 ft`, `30,000 ft`) and exported 300-DPI figures in `assets/`.
  - 39 automated unit, analytical roundtrip, AST vectorization, memory-leak, and `pyrefly` static-typing audit tests under `tests/`.
  - Multi-version Ubuntu GitHub Actions workflow (`.github/workflows/ci_validation.yml`) for Python 3.11, 3.12, and 3.13.

[Unreleased]: https://github.com/alpztel/combusta/compare/v0.6.0...HEAD
[0.6.0]: https://github.com/alpztel/combusta/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/alpztel/combusta/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/alpztel/combusta/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/alpztel/combusta/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/alpztel/combusta/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/alpztel/combusta/releases/tag/v0.1.0
