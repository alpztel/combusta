# Case file reference (`case.toml`)

A case file describes one engine configuration at one operating point: geometry, operating conditions, the crank-angle trace and how to read it, and optional scalar results, emissions, and numerical uncertainties. `combusta.load_case` turns it into an `EngineCase`; `combusta compare` turns several of them into a report.

Keys are the field names of the Combusta data classes and carry their SI unit in the name (`bore_m`, `intake_pressure_pa`). Unknown keys are rejected, so a typing error like `bore_mm` stops the analysis instead of being silently ignored.

## Minimal example

```toml
name = "open_chamber"
source = "cfd"                    # cfd | test_bench | model_1d | synthetic

[geometry]
bore_m = 0.086
stroke_m = 0.086
conrod_m = 0.145
compression_ratio = 12.0

[operating_point]
rpm = 2000.0
fuel = "hydrogen"
lambda_air = 2.0
fuel_mass_per_cycle_kg = 6.93e-6

[trace]
file = "thermo.csv"               # relative to this file
format = "forte_thermo"           # forte_thermo | converge_thermo | csv | csv_cycles
```

## Sections

### Top level

| Key | Type | Required | Meaning |
| :--- | :--- | :---: | :--- |
| `name` | string | yes | Case label in tables and figures; must be unique within one comparison. |
| `source` | string | yes | Provenance: `cfd`, `test_bench`, `model_1d`, or `synthetic`. Reports with a `synthetic` case carry a warning banner. |
| `description` | string | no | Stored in the case metadata. |
| `configuration` | string | no | Engine configuration the case belongs to (for example `open_chamber`). Cases with the same value form one spark-timing sweep for `combusta matched`; required there. |
| `validation_point` | string | no | Name of the operating point, for example `2000rpm_8bar`. `combusta validate-sweep` compares the simulation and the experiment that have the same value; required there. |

### `[geometry]`

Fields of `combusta.thermo.kinematics.SliderCrankGeometry`.

| Key | Unit | Required |
| :--- | :--- | :---: |
| `bore_m`, `stroke_m`, `conrod_m` | m | yes |
| `compression_ratio` | – | yes |
| `pin_offset_m` | m | no (0) |
| `crown_area_multiplier` | – | no (1) |

Crank angles are measured from TDC (minimum volume). With a pin offset, TDC lies a little after the crank passes the cylinder axis; the geometry accounts for this, so `pin_offset_m` can be taken directly from the solver setup (ANSYS Forte reports it as "piston pin offset distance").

### `[operating_point]`

Fields of `combusta.case.OperatingPoint`.

| Key | Unit | Notes |
| :--- | :--- | :--- |
| `rpm` | rev/min | required |
| `fuel` | – | required; a name, a table, or a [blend](#fuel-blends) |
| `lambda_air` | – | fresh, dry air; needed for composition-dependent gas properties |
| `fuel_mass_per_cycle_kg` | kg | needed for efficiency, ISFC, and emission indices |
| `trapped_mass_kg` | kg | needed when the trace has no temperature; a number, or `"from_flows"` ([below](#recirculated-gas-residual-gas-and-humidity)) |
| `egr_mass_fraction` | – | optional; recirculated exhaust gas divided by the mass of air, fuel, and recirculated gas |
| `residual_mass_fraction` | – | optional; residual gas divided by the whole charge |
| `intake_humidity_kg_per_kg` | kg/kg | optional; water per kg of **dry** air, 0.010 for 10 g/kg |
| `direct_injection` | – | optional table; gaseous fuel injected into the closed cylinder ([below](#direct-injection-of-gaseous-fuel)) |
| `ignition_timing_deg` | deg ATDC | spark timing or start of injection |
| `intake_pressure_pa`, `intake_temperature_k`, `wall_temperature_k` | Pa, K | optional |
| `intake_valve_closing_deg`, `exhaust_valve_opening_deg` | deg ATDC | optional; the heat release is evaluated between them only. Without them it is evaluated from −180 to 180 deg |

Fuel names (case-insensitive): `hydrogen`/`H2`, `methane`/`CH4`, `iso-octane`/`isooctane`/`C8H18`, `n-dodecane`/`C12H26`, `diesel`, `jet-a1`/`jp-8`, or the full names in `combusta.FUEL_LIBRARY`. Any other C<sub>x</sub>H<sub>y</sub>O<sub>z</sub> fuel is defined as a table with the fields of `combusta.thermo.fuels.Fuel`:

```toml
[operating_point.fuel]
name = "ethanol"
carbon_atoms = 2.0
hydrogen_atoms = 6.0
oxygen_atoms = 1.0
lhv_j_per_kg = 26.8e6             # take the LHV from your fuel specification
```

#### Fuel blends

A fuel table with `components` is a blend. `basis` states what the shares are: `"mass"`, `"energy"` (mass times lower heating value), or `"mole"` (volume share of gases). They must add up to 1. `name` is optional.

```toml
[operating_point.fuel]
name = "hydrogen with diesel pilot"
basis = "energy"
components = [
    { fuel = "hydrogen", share = 0.95 },
    { fuel = "diesel", share = 0.05 },
]
```

A component is a name or a fuel table like the one above. `fuel_mass_per_cycle_kg` and `lambda_air` refer to the whole blend.

#### Recirculated gas, residual gas, and humidity

```toml
[operating_point]
lambda_air = 1.4
fuel_mass_per_cycle_kg = 1.2e-5
egr_mass_fraction = 0.15
residual_mass_fraction = 0.04
intake_humidity_kg_per_kg = 0.010
trapped_mass_kg = "from_flows"
```

Recirculated and residual gas are burned gas of the same fuel and λ ([Section 2](theory.md#2-gas-properties-fuels-and-stoichiometry)). They change the unburned charge. Three points decide whether the numbers are right:

- **Fractions are by mass.** An EGR rate from CO<sub>2</sub> is a mole fraction.
- **The recirculated fraction includes the fuel in its denominator**, also with direct injection. From $`e = m_\mathrm{EGR}/(m_\mathrm{air} + m_\mathrm{EGR})`$ it follows as $`e / [1 + (1 - e)/(\lambda (A/F)_s)]`$ (dry air).
- **λ counts fresh air only.** This is the λ of the exhaust gas in steady operation.

`trapped_mass_kg = "from_flows"` computes the trapped mass from fuel mass, λ, humidity, and both fractions. It requires `residual_mass_fraction`, if only as 0, and assumes that all fresh air stays in the cylinder. Without that value, the trapped mass is the number you give, and the fractions change only the composition.

The computed mass keeps its connection to these inputs. Where an uncertainty changes λ or, in `combusta calibrate`, the fuel mass, the trapped mass changes with it. From Python, change such an operating point with `OperatingPoint.with_inputs`; `dataclasses.replace` refuses to change an input and keep the old mass.

#### Direct injection of gaseous fuel

```toml
[operating_point.direct_injection]
fuel_temperature_k = 330.0        # gas at rest before the injector
start_deg = -60.0
duration_deg = 20.0
```

Without this table the charge is premixed, and the analysis reads an injection inside the combustion window as heat release: 3 to 5 % of the fuel energy for hydrogen ([Section 3](theory.md#3-first-law-heat-release)). The table needs a gaseous fuel, `lambda_air`, and `trapped_mass_kg`; the trapped mass and `ignition_timing_deg` keep their meaning, and the mass **includes** the injected fuel.

| Key | Unit | Meaning |
| :--- | :--- | :--- |
| `fuel_temperature_k` | K | required |
| `start_deg`, `duration_deg` | deg ATDC, deg | injection with a constant mass flow; use the flow into the cylinder, not the electrical signal |
| `crank_angle_deg`, `relative_rate` | deg ATDC, any | instead of start and duration: lists of the same length with the mass flow, linear in between, scaled to the injected mass. Several injections fit into one table |
| `fuel_share` | – | injected part of the fuel mass, default 1; the rest is premixed |

The injected mass follows from the trapped mass, λ, and `fuel_share`. Leave the table out for liquid fuel, which it does not accept, and for the pre-chamber analysis.

### `[trace]`

| Key | Default | Meaning |
| :--- | :--- | :--- |
| `file` | – | Trace file, relative to the case file. |
| `format` | `forte_thermo` | `forte_thermo`: ANSYS Forte cylinder-average table; crank angle, pressure, and volume are required. `converge_thermo`: CONVERGE `thermo.out` or `thermo_region<n>.out`, see [below](#converge-output). `csv`: generic crank-angle table (test bench, 1D model); only crank angle and pressure are required, volume comes from the geometry when absent; a pressure without a reference level needs a [`[pegging]`](#pegging) table. `csv_cycles`: recording of many cycles, see [below](#recordings-of-many-cycles); needs a [`[pegging]`](#pegging) table. |
| `wall_heat_loss_sign` | `1.0` | `+1` if the file reports heat leaving the gas as positive, `-1` if as negative. Combusta uses positive = heat leaving the gas. Not used with `csv_cycles` and `converge_thermo`. |
| `cycle` | – | `converge_thermo` only: engine cycle to read, with firing TDC at 720 × `cycle` deg. Required if the file contains more than one firing TDC. |

The other formats accept CSV files with units inline (`Pressure [MPa]`, `Volume (cm^3)`) or in a second header row. Headers are matched case-insensitively, with runs of non-alphanumeric characters treated as one underscore. A header that appears twice gets a numeric suffix in file order (`pressure`, `pressure_2`), so no column is dropped.

### `[trace.columns]`

Explicit header (and unit) per canonical field, for files whose headers are not recognized or carry no unit. Unmapped fields are still searched by their aliases.

```toml
[trace.columns]
crank_angle = { column = "Crank Angle", unit = "deg" }
pressure = { column = "Mean Pressure", unit = "MPa" }
volume = "Total Volume"           # header name only; the unit comes from the file
trapped_mass = "In-cylinder mass (g)"  # the header may also be given with its unit
```

Canonical fields: `crank_angle`, `pressure`, `volume`, `temperature`, `wall_heat_loss`; `time` and `trapped_mass` are also accepted for `forte_thermo`. Run `combusta inspect <file>` to see the headers, units, and current matches of a file. Accepted unit tokens are listed in `combusta.constants` (`PRESSURE_TO_PA`, `VOLUME_TO_M3`, `TEMP_TO_K`, `ANGLE_TO_DEG`, `HEAT_RATE_TO_J_PER_DEG`, ...).

#### CONVERGE output

```toml
[trace]
file = "thermo_region0.out"
format = "converge_thermo"
cycle = 1                         # firing TDC at 720 deg
```

- Use the file of the **cylinder region**. `thermo.out` averages the whole domain, including the ports; its pressure and mass are then not those of the cylinder.
- Crank angle, pressure, volume, and mean temperature are read. In Python, `parse_converge_thermo` also returns the mass and the accumulated chemical heat release, which allows a comparison with the heat release from the pressure.
- The files contain no wall heat loss. Choose a [correlation](#wall_heat_transfer), or the loss is taken as zero.
- Runs over time instead of crank angle are refused.

The format was checked on published files of the versions 2.3.29, 3.0.22, and 4.0.3.

#### Recordings of many cycles

`format = "csv_cycles"` reads two layouts. With one pressure column per cycle, the headers are a number, `Cycle 12`, or a pressure name with a number:

```text
Crank Angle [deg],Cycle 1 [bar],Cycle 2 [bar],Cycle 3 [bar]
-180,0.02,0.05,-0.01
-179.5,0.02,0.05,-0.01
```

With a cycle-number column (`Cycle`, `Cycle Number`, `Cycle No`), every row is one sample:

```text
Cycle,Crank Angle [deg],Pressure [bar]
1,-180,0.02
1,-179.5,0.02
2,-180,0.05
```

The pressures may be relative, even negative, as a piezoelectric transducer gives them. All cycles need the same crank angles; remove incomplete cycles at the start and end of the recording. Canonical fields in `[trace.columns]` are `crank_angle`, `pressure`, and `cycle`. With one column per cycle, `pressure` names the common part of the headers: `pressure = { column = "Zyl1", unit = "bar" }` stands for `Zyl1_1`, `Zyl1_2`, and so on. Columns that are not used are listed in the report.

The case holds the mean of the pegged cycles, which `compare`, `matched`, and `measurement` use. `combusta multicycle` and `combusta validate` evaluate the single cycles.

### `[pegging]`

How the absolute pressure level of every cycle is set ([Section 15](theory.md#15-multi-cycle-analysis)). Required with `csv_cycles`; there is no default method and no default reference. With `csv`, the table is optional and pegs the single trace of the file, for example a published mean of many cycles. Without it, the pressure counts as absolute.

| `method` | Required keys | Optional keys |
| :--- | :--- | :--- |
| `"reference_pressure"`: pressure at one crank angle equals a reference, such as the intake manifold pressure at inlet BDC | `reference_pressure_pa` | `reference_angle_deg` (−180), `half_window_deg` (0): average over this half-width |
| `"mean_pressure"`: mean pressure over a window equals a reference, such as the exhaust back-pressure | `reference_pressure_pa`, `window_deg` | – |
| `"polytropic"`: polytropic compression in a window between valve closing and ignition | `window_deg`, `polytropic_exponent` (a number, or `"estimate"` to fit it for every cycle) | – |
| `"none"`: the recorded pressures are absolute | – | – |

```toml
[pegging]
method = "polytropic"
window_deg = [-100.0, -40.0]
polytropic_exponent = 1.32
```

The polytropic method uses the volume of `[geometry]`, so its result depends on the compression ratio. A key that the method does not use is rejected, and so is a pegged pressure of 0 Pa or less.

### `[scalars]`

Scalar results compared as given, for example a value read from a solver summary:

```toml
[scalars]
nox_ppm_evo = 118.0
```

A scalar must not have the name of a metric that Combusta computes from the trace. To compare a solver value with the computed one, give it its own name, for example `solver_p_max`. A standard metric that cannot be computed, such as `combustion_efficiency` without emissions, may be supplied here; the report says so.

### `[emissions_kg_per_cycle]`

Exhaust species mass per cycle and cylinder [kg]. NO<sub>x</sub> is given as NO<sub>2</sub> equivalent. They become specific emissions (`is_<species>`, g/kWh), emission indices (`ei_<species>`, g/kg fuel), and the combustion efficiency.

```toml
[emissions_kg_per_cycle]
NOx = 2.1e-8
H2 = 4.0e-8
```

### `[emissions_ppm]`

Exhaust mole fractions in ppm, as CFD species output or exhaust analysers report them, with the measurement basis. They are converted to mass per cycle with the complete-combustion exhaust amount at the global λ and the intake humidity, if it is given ([Section 6](theory.md#6-exhaust-emissions)), so `operating_point.lambda_air` and `operating_point.fuel_mass_per_cycle_kg` are required. `basis` is `"wet"` or `"dry"`; dry values are corrected with the complete-combustion water fraction. Known species: NO, NO2, NOx (NO<sub>2</sub> equivalent), N2O, NH3, CO, CO2, H2, H2O, CH4, O2. A species may appear in only one of the two emission tables; hydrocarbons are given as mass because their carbon basis is ambiguous in ppm. The reports list the unit each species was given in.

```toml
[emissions_ppm]
basis = "dry"
NOx = 412.0
H2 = 1500.0
```

### `[wall_heat_transfer]`

Wall heat loss from a correlation, for traces without a wall heat-loss column. `operating_point.wall_temperature_k` is required. A traced loss takes precedence.

| Key | Unit | Required | Meaning |
|---|---|---|---|
| `model` | – | yes | `"woschni"` or `"hohenberg"` |
| `multiplier` | – | no (1) | Factor on the heat-transfer coefficient; 1 means not calibrated |
| `motored_exponent` | – | for `woschni` | Polytropic exponent of the motored pressure in the combustion term |
| `reference_angle_deg` | deg ATDC | no | `woschni` only: reference state between intake valve closing and combustion; default is the start of the trace, or −180 for longer traces |
| `swirl_velocity_m_s` | m/s | no (0) | `woschni` only |
| `origin` | – | no | Where the multiplier comes from, in one line; the reports print it |

```toml
[wall_heat_transfer]
model = "hohenberg"
multiplier = 1.0
```

The published constants were fitted to other engines and can be wrong by tens of percent for yours. Use a multiplier only if the wall heat loss is known from another source or from the fuel energy: [`combusta calibrate`](commands.md#calibrate-the-wall-heat-loss) fits it and writes this table with its `origin`. Check how much the result depends on it. `compare`, `matched`, `measurement`, and the multi-cycle analysis use this table; `prechamber` does not.

### `[uncertainty]`

Absolute numerical uncertainty $U$ in SI units per metric key (`p_max` in Pa, `ca50` in deg, `imep_gross` in Pa, ...). `compare_cases` flags a difference as significant when it exceeds $\sqrt{U_a^2 + U_b^2}$; the test is made only when both cases give an uncertainty for that metric. Typical sources are a three-grid GCI study (`uncertainty_from_gci`), a study on four or more grids (`least_squares_uncertainty(...).uncertainty_fine`, Eça & Hoekstra, 2014), or a time-step study, combined with `combine_numerical_uncertainties`. Valid keys are the standard metrics and the emissions and scalars of the case; any other key is rejected.

```toml
[uncertainty]
p_max = 3.0e4
ca50 = 0.3
```

[`combusta grid`](#grid-and-time-step-studies) writes this table for a grid or time-step study. Its values belong to the finest run.

### `[discretization]`

Cell size and time step of a simulation, used by `combusta grid`.

| Key | Unit | Notes |
| :--- | :--- | :--- |
| `cell_size_m` | m | Representative cell size, for example the base cell size of the mesh |
| `cell_count` | – | Number of cells $N$ instead of the cell size; the relative cell size is $N^{-1/3}$, so the mesh must be three-dimensional. Use the count at the same crank angle for every run |
| `time_step_s` | s | Time step; a step of $\Delta\theta$ degrees at $n$ rev/min is $\Delta\theta / (6 n)$ seconds |

Give `cell_size_m` or `cell_count`, not both, and the same keys in every run of a study. Runs on the same grid need the same value, even if adaptive refinement changed their cell counts slightly.

```toml
[discretization]
cell_size_m = 5.0e-4
time_step_s = 1.0e-6
```

### `[measurement]`

Standard uncertainties of the cylinder-pressure measurement, used by `combusta measurement` (command-line options override them). All keys are optional; each numeric error is treated as normally distributed and independent of the others.

| Key | Unit | Meaning |
| :--- | :--- | :--- |
| `tdc_offset_deg` | deg | Crank-angle phasing (TDC) error |
| `pegging_offset_pa` | Pa | Absolute pressure referencing error |
| `gain_relative` | – | Relative transducer sensitivity error (0.01 = 1 %) |
| `noise_pa` | Pa | Standard deviation of uncorrelated sample noise |
| `thermal_shock` | – | Gross-IMEP thermal-shock correlation of the transducer: `"rai1999_kistler_6123"` or `"rai1999_kistler_6125a"` (Rai et al., 1999) |

```toml
[measurement]
tdc_offset_deg = 0.2
pegging_offset_pa = 5000.0
gain_relative = 0.01
noise_pa = 2000.0
```

```bash
combusta measurement bench_case --samples 500 --savgol 21 --out meas
```

The report gives the contribution of each systematic source (linear propagation) and the Monte Carlo standard deviation of all sources including noise. Use `--savgol WINDOW` when the real data are filtered, so that the noise is filtered the same way. The result is the measurement part of the experimental uncertainty; `combusta validate` combines it with the cycle-to-cycle scatter of the [`[experiment]`](#experiment) table.

`combusta compare --measurement` includes this table in the significance test. By default the errors of the cases are independent; `--shared-errors` names the ones that are the same error in all measured cases, which needs equal values in their tables: `tdc`, `offset`, `gain`, and `thermal_shock` of the pressure measurement, and `compression_ratio`, `wall_heat_loss`, `wall_temperature`, `trapped_mass`, and `lambda_air` of [`[input_uncertainty]`](#input_uncertainty). `--coverage-factor` (default 2) expands the standard uncertainties, and `--noise-samples` sets the Monte Carlo trials for the noise. The report lists the numerical part, the measurement part, and the uncertainty of every difference. Without `--measurement` the report says that the table was not used.

`combusta matched --measurement` takes the same options. Every case of a configuration needs the same tables, or none; all values of `[measurement]` except `noise_pa` and all values of `[input_uncertainty]` must be equal within a configuration, because they describe one error of the whole sweep. `--shared-errors` then names the errors common to all measured configurations. The uncertainty includes the shift of the matched CA50 or MBT timing ([Section 9](theory.md#9-case-comparison)), and the report lists the numerical, the measurement, and the MBT-timing part.

With `thermal_shock`, the report adds the estimated thermal-shock correction of the gross-work metrics (gross IMEP, gross indicated power and efficiency, ISFC) and the residual of the corrected IMEP as a further source, rectangular between the bounds Rai et al. report after correction (Kistler 6123: −1.5 % to +1.4 %; Kistler 6125A: −0.4 % to +0.8 %). The correction is not applied to the nominal values. The correlations were calibrated on one spark-ignition engine at 1000–5000 rpm with flush-mounted transducers and 300-cycle averages; the report notes when a case lies outside that range. For another engine or transducer, calibrate a `ThermalShockImepCorrelation` against a water-cooled reference transducer, as Rai et al. did, and pass it from Python.

### `[input_uncertainty]`

Standard uncertainties of the inputs that the heat-release analysis needs besides the pressure, used by `combusta measurement`, `combusta compare --measurement`, and `combusta validate`. All keys are optional and have no default. A key that is left out means *not stated*: the input is taken as exact, and the reports say so. State an input that is known exactly as 0.

| Key | Unit | Meaning |
| :--- | :--- | :--- |
| `compression_ratio` | – | Uncertainty of the compression ratio (0.2 for 12 ± 0.2) |
| `wall_heat_loss_relative` | – | Relative uncertainty of the wall heat loss: of the multiplier in `[wall_heat_transfer]`, or of the traced loss (0.3 = 30 %) |
| `wall_temperature_k` | K | Uncertainty of the wall temperature; needs a wall heat-transfer correlation |
| `trapped_mass_relative` | – | Relative uncertainty of the trapped mass; with `"from_flows"`, without the part that comes from $`\lambda`$ |
| `lambda_air_relative` | – | Relative uncertainty of $`\lambda`$: in the gas properties and, with `trapped_mass_kg = "from_flows"`, in the trapped mass |

```toml
[input_uncertainty]
compression_ratio = 0.1
wall_heat_loss_relative = 0.3
wall_temperature_k = 20.0
trapped_mass_relative = 0.03
lambda_air_relative = 0.02
```

The values are illustrative. Relative uncertainties must be below 0.5, and an uncertainty of an input that the case does not have is an error. They change CA10, CA50, CA90, the combustion duration, the heat release, and the wall heat loss; peak pressure, IMEP, and efficiency do not depend on these inputs ([Section 8](theory.md#8-validation-asme-vv-20)). `combusta calibrate` gives the uncertainty of a calibrated multiplier. With `trapped_mass_kg = "from_flows"`, a relative error of the fuel mass is one of the trapped mass: include it in `trapped_mass_relative` for these commands, but leave it out for `calibrate`, which has its own option for the fuel mass. The effect of $`\lambda`$ on emissions converted from ppm is not included; it belongs in `[experiment.systematic_uncertainty]`, as does the uncertainty of the fuel mass.

### `[experiment]`

Uncertainties of the measured values that neither `[measurement]` nor `[input_uncertainty]` contains, used by `combusta validate`.

| Key | Unit | Meaning |
| :--- | :--- | :--- |
| `averaged_cycles` | – | Number $n$ of cycles whose mean the trace and the other measured values represent; 1 for a single cycle |
| `standard_deviation` | SI, per metric | Table with the cycle-to-cycle standard deviation $s$; the mean has the standard uncertainty $s/\sqrt{n}$, which assumes independent cycles |
| `systematic_uncertainty` | SI, per metric | Table with further systematic standard uncertainties, for example from the fuel flow or the exhaust-gas analyser |

```toml
[experiment]
averaged_cycles = 300

[experiment.standard_deviation]
p_max = 2.4e5
imep_gross = 1.5e4
isfc_gross = 3.0e-10

[experiment.systematic_uncertainty]
isfc_gross = 1.7e-10              # fuel flow, 1 % of 60 g/kWh
```

The keys are those of `[uncertainty]`. If the experiment is a recording of many cycles (`csv_cycles`), the scatter of all metrics that depend on the pressure comes from the recording and must not be given here; scalars and emission indices still need it. Metrics that need more than the cylinder pressure (efficiency, ISFC, heat release relative to the fuel energy, wall heat loss, emissions, scalars) need an entry in `systematic_uncertainty`; for the other metrics `[measurement]` is enough. Without a `[measurement]` table, the systematic values must contain the pressure errors too. State a negligible part as 0: a part that is missing is not taken as zero, and the metric gets no verdict. Within `[measurement]`, keys that are left out count as 0, as in the other commands; the report names them.

### `[pre_chamber]`

Declares a pre-chamber engine for `combusta prechamber`. The case trace then describes the **main chamber only** (its pressure, volume, and optionally temperature and wall heat loss); the pre-chamber volume must not be part of it.

| Key | Unit | Required | Meaning |
| :--- | :--- | :---: | :--- |
| `volume_m3` | m³ | yes | Pre-chamber volume including the orifices |
| `orifice_count` | – | yes | Number of orifices |
| `orifice_diameter_m` | m | yes | Orifice diameter |
| `reference_window_deg` | deg ATDC | no | `[start, end]` of the window for the pressure offset; without it the traces are used as given |
| `pressure_offset_uncertainty_pa` | Pa | no | Offset uncertainty for the sensitivity column |
| `discharge_coefficient` | – | yes | $C_D$ in (0, 1]; no default, take it from measurement, CFD, or the fitted value in the report |
| `wall_heat_loss_fraction` | – | no | Wall heat loss of the pre-chamber divided by its heat release in the analysis window, 0 to 0.9; instead of a `wall_heat_loss` column. No default: take it from CFD |
| `wall_temperature_k` | K | no | Pre-chamber wall temperature for that loss; default: the one in `[operating_point]` |
| `file` | – | no | File with the pre-chamber signals; defaults to the trace file |

`[pre_chamber.columns]` maps the pre-chamber signals with the same syntax as `[trace.columns]` (fields `crank_angle`, `pressure`, `temperature`, `wall_heat_loss`). If the signals are in the trace file itself, `pressure` must be mapped explicitly, otherwise the main-chamber pressure would be found by its alias. Signals on a different crank-angle grid are interpolated linearly onto the trace grid; they must cover it.

The main chamber loses heat according to its `wall_heat_loss` column or, without one, to the correlation in `[wall_heat_transfer]`. That correlation is not used for the pre-chamber ([Section 10](theory.md#10-pre-chamber-two-volume-analysis)). The report gives every result with and without the losses.

Zone masses come from the pre-chamber and main-chamber temperatures when both are exported; otherwise the orifice model is integrated with `operating_point.trapped_mass_kg`, which is then the total mass of both volumes. The orifice model reacts strongly to an offset between the two pressure traces (a few hundred pascals change the pre-chamber heat release by tens of percent), so export the temperatures whenever possible or give `reference_window_deg`: the offset is then estimated over this part of the compression stroke and removed from the pre-chamber pressure. Choose a long window between intake valve closing and ignition. `pressure_offset_uncertainty_pa` adds a column with the change of every result for this offset. The command-line options `--reference-window START END` and `--offset-uncertainty PA` override both keys. `lambda_air` is required (gas model of both volumes): both volumes share that charge unless fuel is injected into the pre-chamber (below), and each tracks its burned mass fraction (burned/unburned composition, as in the single-zone analysis).

```toml
[pre_chamber]
volume_m3 = 1.0e-6
orifice_count = 6
orifice_diameter_m = 1.2e-3
discharge_coefficient = 0.7
file = "prechamber.csv"

[pre_chamber.columns]
pressure = "PC Pressure"
temperature = "PC Temperature"
```

#### Fuel injected into the pre-chamber

```toml
[pre_chamber.injection]
fuel = "methane"
mass_kg = 0.6e-6
start_deg = -120
duration_deg = 40
fuel_temperature_k = 330
```

Without this table both volumes share one charge. With it, the mixture of each volume follows from its own fuel and the charge that flows in ([Section 10](theory.md#10-pre-chamber-two-volume-analysis)), and the report gives λ of the main charge and of the pre-chamber.

| Key | Unit | Required | Meaning |
| :--- | :--- | :---: | :--- |
| `fuel` | – | yes | name or table, as for `operating_point.fuel`; it may differ from the main fuel |
| `mass_kg` | kg | yes | injected mass per cycle |
| `start_deg`, `duration_deg` | deg ATDC, deg | yes | injection with a constant mass flow, inside the trace |
| `fuel_temperature_k` | K | yes | temperature of the fuel before the injector |
| `latent_heat_j_per_kg` | J/kg | no | latent heat of a fuel that is injected as a liquid; 0 without it |

The other keys keep their meaning for the whole engine: `lambda_air` is the λ of an exhaust-gas analysis, with the fuel of **both** volumes, and `trapped_mass_kg` **includes** the injected fuel. `fuel` in `[operating_point]` is the fuel of the main charge. `trapped_mass_kg = "from_flows"` needs the same fuel in both volumes and the mass of both as `fuel_mass_per_cycle_kg`. `reference_window_deg` must end before the injection starts, because the injection changes the pressure without a flow through the orifices.

### `[metadata]`

Free-form strings stored with the case (solver version, mesh name, run date). The loader adds `case_file`, `trace_file`, `trace_format`, `trace_sha256`, the source unit of every column, and `wall_heat_loss_sign`.

## Command line

```bash
combusta prechamber prechamber_case --out pc_report   # case with a [pre_chamber] table
combusta inspect open/thermo.csv
combusta compare open prechamber --out report --baseline open_chamber
```

`compare` accepts case files or directories containing `case.toml` and writes `report.md` (provenance with SHA-256 of every trace, data checks, comparison table, analysis settings and notes), `metrics.csv`, and `pressure_heat_release.png`. Options: `--combustion-window START END`, `--gross-window START END`, `--revolutions 1|2`, `--no-figure`.

### Validation against an experiment

```bash
combusta validate cfd_case bench_case --out validation
```

The simulation comes first (`source` = `cfd`, `model_1d`, or `synthetic`), the experiment second (`test_bench` or `synthetic`). For every metric the command forms $E = S - D$ and the validation uncertainty $u_{val}$ of ASME V&V 20 from these tables:

| Part | Source |
| :--- | :--- |
| Numerical, $u_{num} = U/k_{num}$ | `[uncertainty]` of the simulation; $k_{num}$ from `--numerical-coverage-factor` (default 1.15) |
| Pressure measurement | `[measurement]` of the experiment, without `noise_pa`, which the scatter already contains |
| Other systematic errors | `[experiment.systematic_uncertainty]` of the experiment |
| Uncertainty of the cycle mean | The recorded cycles (`csv_cycles`), corrected for their correlation; otherwise $s/\sqrt{n}$ from `[experiment]` of the experiment |

The model error lies in $E \pm k\,u_{val}$ with $k$ from `--coverage-factor` (default 2). The default $k_{num} = 1.15$ is the cautious choice for a GCI; use 2 if the numerical uncertainty is a 95 % value of a normal distribution. The uncertainty of the simulation inputs is not evaluated, so the interval also contains the effect of input errors. With `thermal_shock`, the estimated correction is added to $D$.

With recorded cycles, $D$ is the mean of the single-cycle values. ISFC and specific emissions follow from the mean work instead, because the mean of single-cycle ratios is not the fuel or emission divided by the work of all cycles.

Output: `validation_report.md` (results, parts of $u_{val}$, metrics without enough information and what is missing, differences between the cases that enter $E$) and `validation.csv`. The options `--combustion-window`, `--gross-window`, and `--revolutions` work as for `compare`.

### Validation at several operating points

```bash
combusta validate-sweep --simulations cfd/* --experiments bench/* --out validation_sweep
```

Every case needs a `validation_point`. Each value must occur once among the simulations and once among the experiments; a point without a counterpart is an error. Each pair is validated as by `combusta validate`, with the same tables and options.

| Option | Meaning |
| :--- | :--- |
| `--over QUANTITY` | The quantity on the horizontal axis, taken from the experiment: `rpm`, `lambda_air`, `fuel_mass_per_cycle_kg`, `trapped_mass_kg`, `intake_pressure_pa`, `intake_temperature_k`, `burned_gas_mass_fraction`, `ignition_timing_deg`, `compression_ratio`, or `imep_gross` (the measured load). Without it, the only input that varies by more than 2 % (spark timing: 0.1°) is used; if several vary, the command stops and names them. |
| `--independent-errors SOURCE …` | Errors of the experiment that differ from point to point. By default all of `[measurement]` and `[input_uncertainty]` are errors common to all points. |

Output: `validation_sweep_report.md` (mean and slope of $E$ for every metric, a table per metric with $E$, the interval of the model error, and the verdict at every point, missing information), `validation_sweep.csv` (one row per point and metric), `validation_trends.csv` (mean and slope with their standard uncertainties), and `validation_sweep.png`. [Section 8](theory.md#8-validation-asme-vv-20) gives the equations.

### Recordings of many cycles

```bash
combusta multicycle bench_case --misfire-fraction 0.1 --partial-burn-fraction 0.8 --out cycles
```

The case needs trace format `csv_cycles`. A cycle is a misfire or a partial burn when its gross heat release is below the given fraction of the median cycle; definitions in the literature differ, so there are no defaults, and without both thresholds the cycles are not classified. `--cov-tolerance` (default 0.03) is the band for the convergence of the COV of gross IMEP. The options `--combustion-window`, `--gross-window`, `--revolutions`, `--no-figure`, and `--figure-format` work as for `compare`.

Output: `multicycle_report.md` (data checks with correlated cycles, drifts, and load changes, pegging offsets, statistics with the 95 % interval of the COV and the uncertainty of every mean, numbers of the abnormal cycles, convergence), `multicycle_statistics.csv` (one row per metric), `multicycle_cycles.csv` (one row per cycle), and `multicycle.png` (all cycles with the mean cycle, IMEP per cycle, and convergence of its COV).

### Grid and time-step studies

```bash
combusta grid fine medium coarse --out grid
```

Three or more runs of one operating point, in any order, each with a `[discretization]` table. Geometry, operating point, and exported signals must be the same; different fuel or trapped masses are reported. Three runs are evaluated with the GCI, four or more with the least-squares procedure. If cell size and time step both vary, the runs must form a grid study at the smallest time step and a time-step study on the finest grid, or refine both together ([Section 7](theory.md#7-verification-grid-convergence-index)).

`--formal-order` and `--formal-time-order` (default 2) are the formal orders of the solver in space and time. They limit the order in a three-run GCI. Set `--formal-time-order 1` for a first-order time scheme; otherwise the uncertainty can be too small. The options `--combustion-window`, `--gross-window`, `--revolutions`, `--no-figure`, and `--figure-format` work as for `compare`.

Output: `grid_report.md` (runs, order, convergence type, and uncertainty of every metric, findings about oscillating and diverging metrics, limits), `grid_study.csv`, `grid_study.png`, and `uncertainty.toml`, the `[uncertainty]` table for the case file of the finest run. The command does not change the case files. Metrics without a valid estimate are not in the table.

### Matched comparison of spark-timing sweeps

```bash
combusta matched open/*/ prechamber/*/ --ca50 8 --out matched      # at a common CA50
combusta matched open/*/ prechamber/*/ --mbt --out matched_mbt     # each at its MBT timing
```

`matched` groups the cases by `configuration`; every configuration needs at least two cases, and an MBT comparison needs `ignition_timing_deg` in every case. All metrics are interpolated within each sweep with a monotone cubic (PCHIP); targets outside a sweep are rejected. The MBT timing is the vertex of a quadratic least-squares fit of gross IMEP over the `--fit-points` timings (default 5) around the sweep maximum; it is reported with its standard uncertainty when more than three points are fitted. Numerical uncertainties from `[uncertainty]` are interpolated linearly between the two bracketing cases. Output: `matched_report.md`, `matched_metrics.csv` (including `interpolation_spread_si`, the difference between cubic and linear interpolation, as an indicator of sweep resolution), and `sweep_overview.png`. The same analysis options as for `compare` apply, plus `--baseline`; `--measurement` includes the [`[measurement]`](#measurement) and [`[input_uncertainty]`](#input_uncertainty) tables.
