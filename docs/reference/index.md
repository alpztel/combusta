# Package overview

The names used most are importable from `combusta` directly. Numerical functions take and return SI quantities; the unit is part of the parameter name (`pressure_pa`, `volume_m3`).

| Module | Content |
| :--- | :--- |
| [`combusta.case`](cases.md) | `EngineCase`, `OperatingPoint`, `DirectInjection`, `CycleTrace`; provenance (`cfd`, `test_bench`, `model_1d`, `synthetic`); Forte adapter; volume consistency check |
| [`combusta.casefile`](cases.md) | `load_case`: engine cases from `case.toml` files with strict key checking and trace provenance (SHA-256) |
| [`combusta.compare`](comparison.md) | `compute_cycle_metrics`, `compare_cases`, `uncertainty_from_gci`; Markdown, LaTeX, and pandas output |
| [`combusta.case_validation`](vv.md) | `validate_cases`: ASME V&V 20 validation of every cycle metric of a simulation case against an experiment case, with the parts of the validation uncertainty and the metrics without enough information |
| [`combusta.validation_sweep`](vv.md) | `validation_sweep`: the validation at several operating points over the varied quantity, with the mean and the slope of the comparison error and their uncertainties |
| [`combusta.grid_study`](vv.md) | `grid_study`: numerical uncertainty of every cycle metric from runs with different cell sizes or time steps, by the GCI or the least-squares procedure |
| [`combusta.multicycle`](measurement.md) | Multi-cycle traces: pegging to a reference pressure or to a polytropic compression, cycle statistics (mean, COV and LNV of IMEP, percentiles, uncertainty of the mean of correlated cycles, interval of the COV, test for drift), mean cycle, misfire and partial-burn classification |
| [`combusta.knock`](measurement.md) | `analyze_knock`: MAPO and ringing intensity of every recorded cycle, percentiles, share of knocking cycles with its interval; acoustic modes and the band derived from them |
| [`combusta.measurement`](measurement.md) | Uncertainty of cycle metrics from pressure-measurement errors (TDC phasing, pegging offset, gain, noise, optional thermal shock): linear budget and Monte Carlo |
| [`combusta.input_uncertainty`](measurement.md) | Standard uncertainties of compression ratio, wall heat loss, wall temperature, trapped mass, and λ for the same budget |
| [`combusta.thermal_shock`](measurement.md) | Thermal-shock error of piezoelectric transducers: gross-IMEP correlations (Rai et al., 1999) and the pressure error from the diaphragm temperature (Lee et al., 2005) |
| [`combusta.prechamber`](prechamber.md) | Two-volume pre-chamber analysis: isentropic orifice flow, open-system heat release of both volumes with burned/unburned composition and burned gas carried by the jet, jet timing and mass, discharge-coefficient fit, offset between the two pressure traces |
| [`combusta.prechamber_fuelling`](prechamber.md) | Pre-chamber with its own fuel injection: composition, air-excess ratio, and heat release of both volumes |
| [`combusta.sweep`](comparison.md) | Spark-timing sweeps: `metrics_at` (interpolation to a target CA50 or spark timing), `find_mbt` (quadratic MBT fit with uncertainty), `compare_matched` |
| [`combusta.report`](reports.md), [`combusta.cli`](reports.md) | `write_comparison_report`, `write_matched_report`, `write_pre_chamber_report`, `write_measurement_report`, `write_validation_report`, `write_validation_sweep_report`, `write_multicycle_report`, `write_grid_report` (PNG, PDF, or SVG figures; LaTeX tables); the `combusta inspect`, `compare`, `matched`, `prechamber`, `measurement`, `validate`, `validate-sweep`, `multicycle`, and `grid` commands |
| [`combusta.synthetic`](cases.md) | Manufactured single-zone and two-volume pre-chamber cycles with known heat release, and their case files, for testing a pipeline before real data exist |
| [`combusta.thermo`](thermo.md) | Fuels and stoichiometry, NASA 7-coefficient polynomials, slider-crank kinematics, heat release, burn fractions, IMEP, Woschni and Hohenberg heat transfer, knock metrics, TDC phasing check, energy residual of the closed cycle of a CFD run |
| [`combusta.emissions`](comparison.md) | Exhaust composition, ppm to mass and back (wet/dry), specific emissions, emission indices, combustion efficiency |
| [`combusta.vv`](vv.md) | Grid Convergence Index (`compute_gci`, `compute_grid_size`), least-squares uncertainty from four or more grids (`least_squares_uncertainty`, Eça & Hoekstra, 2014), spatial and temporal error terms, their fit to arbitrary grids and time steps, the iterative error, and their combination (`space_time_error_terms`, `space_time_least_squares`, `iterative_error_estimate`, `combine_numerical_uncertainties`), and ASME V&V 20 validation (`validate` and uncertainty helpers) |
| [`combusta.signal`](signal.md) | Zero-phase Savitzky-Golay and Butterworth filtering; fourth-order and spline differentiation |
| [`combusta.io`](io.md) | ANSYS Forte `thermo.csv`, `spray.csv`, `dynamic.csv` readers, a CONVERGE `thermo.out` reader (`parse_converge_thermo`), a generic crank-angle table reader, and a multi-cycle table reader (`parse_cycles_csv`), with unit detection, explicit column mapping (`ColumnSpec`), and `inspect_columns`; ECN spray data loader |
| [`combusta.ignition`](ignition.md) | Wolfer, Assanis et al. and Hardenberg-Hase ignition delay; Livengood-Wu integral; CFD ignition and two-stage heat-release detection |
| [`combusta.spray`](spray.md) | Hiroyasu-Arai and Naber-Siebers tip penetration; variable-profile steady jet (local mixture fraction and penetration, Pickett et al., 2011); liquid length (Siebers, 1999); altitude density scaling; penetration error norms |
| [`combusta.exergy`](exergy.md) | Dead state from the standard atmosphere; fuel chemical exergy; thermomechanical exergy; Gouy-Stodola destruction; budget of a gas of constant composition or of a premixed charge that burns |
| [`combusta.plotting`](reports.md) | Headless publication figures (cycle diagnostics, case overlay, sweep overview, pre-chamber diagnostics, log P-V, spray, GCI) |
| [`combusta.constants`](constants.md) | Physical constants, unit conversion tables, ISO 2533 standard atmosphere |
