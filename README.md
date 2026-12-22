<div align="center">

# Combusta

**Engine cycle analysis for CFD and test-bench data, with the uncertainty stated.**

[![CI](https://github.com/alpztel/combusta/actions/workflows/ci_validation.yml/badge.svg)](https://github.com/alpztel/combusta/actions/workflows/ci_validation.yml)
[![Documentation](https://github.com/alpztel/combusta/actions/workflows/docs.yml/badge.svg)](https://alpztel.github.io/combusta/)
[![PyPI](https://img.shields.io/pypi/v/combusta?color=4477AA)](https://pypi.org/project/combusta/)
[![Python 3.11 | 3.12 | 3.13 | 3.14](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-004488.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-117733.svg)](LICENSE)
[![Typed: PEP 561](https://img.shields.io/badge/typing-PEP%20561%20%7C%20pyrefly-DDAA33.svg)](src/combusta/py.typed)
[![Citation: CFF](https://img.shields.io/badge/cite-CITATION.cff-44AA99.svg)](CITATION.cff)

[Documentation](https://alpztel.github.io/combusta/) ·
[Tutorial](https://alpztel.github.io/combusta/tutorial/) ·
[API reference](https://alpztel.github.io/combusta/reference/cases/) ·
[Roadmap](https://alpztel.github.io/combusta/roadmap/) ·
[Changelog](CHANGELOG.md)

</div>

**Combusta** is a Python library and command-line tool for internal combustion engine cycles. It reduces crank-angle-resolved pressure traces from simulation or a test bench to standard cycle metrics, compares engine configurations side by side, and reports whether the differences exceed their numerical uncertainty. Gas properties are fuel-agnostic: any C<sub>x</sub>H<sub>y</sub>O<sub>z</sub> fuel, including hydrogen, in SI units.

```bash
python -m pip install combusta
combusta compare open_chamber pre_chamber --out report
```

| Case comparison | Matched spark-timing sweeps | Pre-chamber analysis |
| :---: | :---: | :---: |
| ![Cylinder pressure and gross heat-release rate of two cases over crank angle](assets/case_comparison.png) | ![Gross IMEP over spark timing and indicated efficiency over CA50 for two sweeps](assets/matched_sweep.png) | ![Pressures, pressure difference with orifice flow, and heat release of both chambers](assets/prechamber_analysis.png) |

<p align="center"><sub>Figures of the <code>compare</code>, <code>matched</code>, and <code>prechamber</code> reports for manufactured cycles (<a href="examples/make_readme_figures.py">script</a>). Synthetic data, not engineering results.</sub></p>

> [!IMPORTANT]
> **Project status — 0.5.0 (alpha).** Every model is verified against closed-form solutions and published reference data (see [Verification](#verification)). The readers and the single-zone analysis have been checked against four ANSYS Forte runs of a hydrogen engine (IMEP, peak pressure, and wall heat loss agree with the solver's own summary within 0.5 %, 0.01 %, and 1 %) and against [seven measured engines](https://alpztel.github.io/combusta/validation/) (net IMEP within 0.2 % at 48 operating points of a hydrogen engine and within 0.01 bar for 1809 single cycles of an optical engine; CA50 of the hydrogen engine within 1.5°, depending on the wall heat loss). With an uncalibrated wall heat-loss correlation, the **energy balance** of two measured engines closes within its uncertainty at 36 of 37 operating points above 12 bar IMEP, but leaves 8 to 18 % of the fuel energy open in a diesel engine below 9 bar. Treat results that depend on the wall heat loss as research-grade unless the correlation is calibrated.

<details>
<summary><b>Türkçe özet</b></summary>

Combusta, içten yanmalı motor çevrimlerini simülasyon (ör. ANSYS Forte) ve test düzeneği verisinden analiz eden bir Python kütüphanesi ve komut satırı aracıdır. Krank açısına bağlı basınç izlerinden IMEP, verim, özgül yakıt tüketimi, CA10/50/90 gibi standart çevrim metriklerini çıkarır; farklı motor konfigürasyonlarını yan yana karşılaştırır ve farkların sayısal belirsizlikten (GCI) büyük olup olmadığını raporlar.

- **Vaka dosyaları ve komut satırı:** her vaka bir `case.toml` ile tanımlanır; `combusta compare` girdilerin SHA-256 özetini içeren bir rapor üretir.
- **Eşleştirilmiş karşılaştırma:** avans taramaları aynı CA50'de ya da her konfigürasyonun kendi MBT avansında karşılaştırılır (`combusta matched`).
- **Ön yanma odası analizi:** ön oda ve ana oda, orifislerle bağlı iki hacim olarak incelenir; jet zamanlaması, jet kütlesi ve ısı salımı paylaşımı hesaplanır (`combusta prechamber`).
- **Çok çevrimli kayıtlar:** seviyeleme, IMEP'in COV değeri, tekleme ve kısmi yanma sınıflandırması, ortalamanın belirsizliği (`combusta multicycle`).
- **Ölçüm belirsizliği:** ÜÖN faz hatası, seviyeleme ofseti, kazanç hatası ve gürültünün metriklere etkisi hesaplanır (`combusta measurement`).
- **Emisyon ve doğrulama:** ppm → g/kWh dönüşümü, emisyon indeksi, yanma verimi; simülasyonun deneyle ASME V&V 20 karşılaştırması (E = S − D, u<sub>val</sub>; `combusta validate`).

Tüm modeller analitik çözümlere ve literatür verisine karşı doğrulanmıştır. Okuyucular ve tek bölgeli analiz, bir hidrojen motorunun dört ANSYS Forte koşusuyla ve [dört gerçek motorun](https://alpztel.github.io/combusta/validation/) yayımlanmış ölçüm değerlendirmeleriyle karşılaştırılmıştır: IMEP ve COV uyuşmaktadır, yanma açıları duvar ısı kaybı varsayımına bağlıdır. Enerji dengesi ve duvar ısı kaybı bağıntıları ölçümle henüz doğrulanmamıştır. Planlanan işler [yol haritasında](#roadmap) listelenir.

</details>

## Contents

1. [Features](#features)
2. [Installation](#installation)
3. [Quick start](#quick-start)
4. [Package overview](#package-overview)
5. [Mathematical formulation](#mathematical-formulation)
6. [Verification](#verification)
7. [Example: synthetic altitude sweep](#example-synthetic-altitude-sweep)
8. [Assumptions and limitations](#assumptions-and-limitations)
9. [Roadmap](#roadmap)
10. [Development](#development)
11. [How to cite](#how-to-cite)
12. [License and third-party notices](#license-and-third-party-notices)
13. [References](#references)

## Features

| Question | What Combusta provides | Use |
| :--- | :--- | :--- |
| What does this cycle do? | Gross and apparent heat release with temperature- and composition-dependent gas properties, CA10/50/90, IMEP, efficiency, specific fuel consumption, emissions | `combusta compare`, Python |
| Which configuration is better, and is the difference real? | Side-by-side comparison against a baseline with a significance test against the combined numerical and measurement uncertainty | `combusta compare` |
| Is the comparison fair? | Spark-timing sweeps compared at the same CA50 or each at its own MBT timing | `combusta matched` |
| What does the pre-chamber do? | Two volumes connected by orifices: pressure difference, jet timing and mass, heat release of each volume | `combusta prechamber` |
| How much does the pressure measurement matter? | Effect of TDC phasing, pegging, gain, noise, and thermal shock on every metric, linear and Monte Carlo | `combusta measurement` |
| How large is the discretization error? | Grid Convergence Index, least-squares uncertainty from four or more grids, time-step and iterative error | Python |
| Does the simulation agree with the experiment? | ASME V&V 20 comparison error and validation uncertainty of every metric, with the origin of each part | `combusta validate`, Python |
| How repeatable is the engine? | Pegging, COV and lowest normalized value of IMEP, Type A uncertainty, misfire classification | `combusta multicycle`, Python |
| Ignition, sprays, Second Law? | Ignition-delay correlations, spray penetration and liquid length, exergy budget, standard atmosphere | Python |

Cases are plain TOML files, reports record the SHA-256 of every trace, and figures are written as PNG, PDF, or SVG with a LaTeX table.

**What Combusta does not do**

- It does not solve flow fields or chemical kinetics; it post-processes their results.
- It is not a 1D gas-exchange simulator; analyses are restricted to the closed part of the cycle unless the trace covers more.
- It does not certify compliance with any standard. Implementations follow published equations; see [Assumptions and limitations](#assumptions-and-limitations).

## Installation

Combusta requires Python 3.11 or later and is published on [PyPI](https://pypi.org/project/combusta/):

```bash
python -m pip install combusta
```

A tagged release can also be installed directly from GitHub, for example `python -m pip install "combusta @ git+https://github.com/alpztel/combusta.git@v0.5.0"`.

The wheel and source distribution of each version are also attached to its [GitHub release](https://github.com/alpztel/combusta/releases), with build provenance attestations that can be checked with `gh attestation verify <file> --repo alpztel/combusta`.

For development, clone the repository and install it in editable mode:

```bash
git clone https://github.com/alpztel/combusta.git
cd combusta
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
python -m pip install -e ".[dev]"
```

Runtime dependencies are NumPy, SciPy, pandas, and Matplotlib. The `dev` extra adds pytest (with pytest-cov and pytest-xdist), pyrefly, and scipy-stubs.

## Quick start

### From case files on the command line

The [tutorial](docs/tutorial.md) walks through the whole workflow on manufactured data: generating cases, a grid uncertainty, a comparison, matched-CA50 and MBT sweeps, a pre-chamber case, and the measurement uncertainty. Every command in it is executed by the test suite.

Each engine case is a directory with its trace file and a `case.toml` that states geometry, operating point, and how to read the trace ([format reference](docs/case-file.md)). Two manufactured example cases are included:

```bash
combusta inspect examples/cases/synthetic_slow_burn/thermo.csv
combusta compare examples/cases/synthetic_slow_burn examples/cases/synthetic_fast_burn --out report
```

`inspect` lists the columns of an export, their units, and the field each is matched to. `compare` writes `report.md` (case provenance with the SHA-256 of every trace, data checks, the comparison table with significance against the declared uncertainties, analysis settings), `metrics.csv`, `table.tex`, and a pressure / heat-release overlay. Before running simulations, read the [CFD output checklist](docs/forte-output-checklist.md): it lists the outputs the analysis needs, including those for a pre-chamber study.

For a thesis or paper, `--figure-format pdf` or `svg` writes vector figures (for `compare`, `matched`, and `prechamber`; text stays text and the files carry no creation date, so the same figure gives the same file). `table.tex` is the comparison table as a LaTeX `table` with booktabs rules (`\usepackage{booktabs}`), in display units, with the significance markers explained in the caption; `CaseComparison.to_latex()` and `MatchedComparison.to_latex()` return the same text with an optional caption and label.

```bash
combusta compare examples/cases/synthetic_slow_burn examples/cases/synthetic_fast_burn --out report --figure-format pdf
```

### Compare configurations at matched combustion phasing

Comparing two combustion systems at the same spark timing mixes the effect of the system with the effect of combustion phasing. Give every case of a spark-timing sweep the same `configuration` key in its `case.toml`, then compare the configurations at a common CA50 or each at its own MBT timing:

```bash
combusta matched open/*/ prechamber/*/ --ca50 8 --out matched
combusta matched open/*/ prechamber/*/ --mbt --out matched_mbt
```

Wildcard patterns such as `open/*/` also work in PowerShell and `cmd`, which pass them on unexpanded: Combusta expands them itself. Metrics are interpolated within each sweep (no extrapolation); the MBT timing comes from a quadratic fit of gross IMEP around the sweep maximum, and its uncertainty is carried into every metric at MBT ([Section 9](#9-case-comparison)).

### Analyze a pre-chamber case

A case file with a `[pre_chamber]` table (volume, orifices, discharge coefficient, and the pre-chamber pressure column) is analyzed as two volumes connected by the orifices ([Section 10](#10-pre-chamber-two-volume-analysis)):

```bash
combusta prechamber prechamber_case --out pc_report
```

If the case has no zone temperatures, add `--reference-window -140 -30` (a part of the compression stroke before ignition) to estimate and remove the offset between the two pressure traces, and `--offset-uncertainty 100` to see how much the results depend on it.

The report gives the pressure difference across the orifices, jet start and end, the mass leaving the pre-chamber, the heat release of each volume and the pre-chamber share, and, when zone temperatures or masses are exported, the effective discharge coefficient fitted to the exported mass exchange.

### Estimate the uncertainty from the pressure measurement

For test-bench data, give the standard uncertainties of the measurement chain in a `[measurement]` table of the case file or on the command line:

```bash
combusta measurement bench_case --tdc 0.2 --offset 5000 --gain 0.01 --noise 2000 --savgol 21 --out meas
```

The report lists the contribution of each error source to every metric (linear propagation) and the Monte Carlo standard deviation of all sources combined ([Section 8](#8-validation-asme-vv-20)). `--thermal-shock rai1999_kistler_6125a` (or `_6123`) adds the published thermal-shock correction of gross IMEP and its residual uncertainty.

To use these uncertainties in a comparison, put them in the case files and add `--measurement`; name the errors that all cases have in common, for example because one transducer recorded them:

```bash
combusta compare bench_a bench_b --measurement --shared-errors gain --out report
```

### Validate a simulation against an experiment

`validate` compares a simulation with a test-bench case at the same operating point, following ASME V&V 20 ([Section 8](#8-validation-asme-vv-20)):

```bash
combusta validate cfd_case bench_case --out validation
```

The numerical uncertainty comes from `[uncertainty]` of the simulation, the experimental uncertainty from `[measurement]` and `[experiment]` (cycle-to-cycle scatter and other systematic errors) of the bench case. The report gives $`E = S - D`$, $`u_\mathrm{val}`$, $`|E|/u_\mathrm{val}`$, and the interval of the model error for every metric, the parts of $`u_\mathrm{val}`$, and the differences between the two cases that enter $`E`$. A metric for which a part was not stated gets no verdict; the report lists what is missing. The [case file reference](docs/case-file.md#experiment) describes the tables.

If the bench case is a recording of many cycles, the measured values and their scatter come from its cycles, and no `[experiment.standard_deviation]` is needed.

### Analyze a recording of many cycles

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

The report gives the pegging offsets, the statistics of every metric, the numbers of the misfiring and partially burning cycles, and the number of cycles from which the COV of IMEP stays within 3 % of its final value ([Section 15](#15-multi-cycle-analysis)). The thresholds in the example are illustrative; without thresholds the cycles are not classified. All other commands use the mean cycle of such a case. The [case file reference](docs/case-file.md#pegging) describes the layouts and pegging methods.

### Compare two engine configurations in Python

```python
from combusta import (
    HYDROGEN, EngineCase, OperatingPoint, SliderCrankGeometry,
    compare_cases, parse_thermo_csv, species_mass_from_mole_fraction,
)

geometry = SliderCrankGeometry(bore_m=0.086, stroke_m=0.086, conrod_m=0.145, compression_ratio=12.0)
op = OperatingPoint(rpm=2000.0, fuel=HYDROGEN, lambda_air=2.0, fuel_mass_per_cycle_kg=1.1e-5)

nox = species_mass_from_mole_fraction(120e-6, "NOx", fuel=HYDROGEN, lambda_air=2.0, fuel_mass_kg=1.1e-5)

open_chamber = EngineCase.from_forte_thermo(
    "open chamber", parse_thermo_csv("open/thermo.csv"),
    geometry=geometry, operating_point=op, emissions_kg_per_cycle={"NOx": nox},
)
pre_chamber = EngineCase.from_forte_thermo(
    "pre-chamber", parse_thermo_csv("prechamber/thermo.csv"),
    geometry=geometry, operating_point=op,
)

print(open_chamber.volume_consistency_error())  # exported volume vs. declared geometry
comparison = compare_cases([open_chamber, pre_chamber])
print(comparison.to_markdown())                  # Pmax, IMEP, efficiency, ISFC, CA10/50/90, NOx ...
```

### Attach numerical uncertainty from a grid study

```python
from combusta import compute_gci, compute_grid_size, uncertainty_from_gci

grid = compute_grid_size(cell_counts=(1_920_000, 680_000, 235_000), domain_volume_m3=5.6e-4)
gci = compute_gci(13.25e6, 13.15e6, 12.93e6, grid=grid, formal_order=2.0)  # peak pressure, fine -> coarse

comparison = compare_cases(
    [open_chamber, pre_chamber],
    uncertainties={"open chamber": {"p_max": uncertainty_from_gci(gci)},
                   "pre-chamber": {"p_max": uncertainty_from_gci(gci)}},
)
```

With four or more grids, `least_squares_uncertainty(phi, h)` gives the uncertainty of Eça & Hoekstra (2014), which tolerates scatter ([Section 7](#7-verification-grid-convergence-index)); its `uncertainty_fine` replaces `uncertainty_from_gci(gci)` above.

### Validate a single value in Python (ASME V&V 20)

```python
from combusta import experimental_uncertainty, numerical_uncertainty_from_gci, validate

u_d = experimental_uncertainty(samples=measured_pmax_cycles, systematic_standard_uncertainty=0.05e6)
result = validate(simulated_pmax, float(measured_pmax_cycles.mean()),
                  u_num=numerical_uncertainty_from_gci(gci), u_d=u_d)
print(result.summary())
```

## Package overview

| Module | Content |
| :--- | :--- |
| `combusta.case` | `EngineCase`, `OperatingPoint`, `CycleTrace`; provenance (`cfd`, `test_bench`, `model_1d`, `synthetic`); Forte adapter; volume consistency check |
| `combusta.casefile` | `load_case`: engine cases from `case.toml` files with strict key checking and trace provenance (SHA-256) |
| `combusta.compare` | `compute_cycle_metrics`, `compare_cases`, `uncertainty_from_gci`; Markdown, LaTeX, and pandas output |
| `combusta.case_validation` | `validate_cases`: ASME V&V 20 validation of every cycle metric of a simulation case against an experiment case, with the parts of the validation uncertainty and the metrics without enough information |
| `combusta.multicycle` | Multi-cycle traces: pegging to a reference pressure or to a polytropic compression, cycle statistics (mean, COV and LNV of IMEP, percentiles, Type A uncertainty, lag-1 autocorrelation), mean cycle, misfire and partial-burn classification |
| `combusta.measurement` | Uncertainty of cycle metrics from pressure-measurement errors (TDC phasing, pegging offset, gain, noise, optional thermal shock): linear budget and Monte Carlo |
| `combusta.thermal_shock` | Thermal-shock error of piezoelectric transducers: gross-IMEP correlations (Rai et al., 1999) and the pressure error from the diaphragm temperature (Lee et al., 2005) |
| `combusta.prechamber` | Two-volume pre-chamber analysis: isentropic orifice flow, open-system heat release of both volumes with burned/unburned composition and burned gas carried by the jet, jet timing and mass, discharge-coefficient fit, offset between the two pressure traces |
| `combusta.sweep` | Spark-timing sweeps: `metrics_at` (interpolation to a target CA50 or spark timing), `find_mbt` (quadratic MBT fit with uncertainty), `compare_matched` |
| `combusta.report`, `combusta.cli` | `write_comparison_report`, `write_matched_report`, `write_pre_chamber_report`, `write_measurement_report`, `write_validation_report`, `write_multicycle_report` (PNG, PDF, or SVG figures; LaTeX tables); the `combusta inspect`, `compare`, `matched`, `prechamber`, `measurement`, `validate`, and `multicycle` commands |
| `combusta.synthetic` | Manufactured single-zone and two-volume pre-chamber cycles with known heat release, and their case files, for testing a pipeline before real data exist |
| `combusta.thermo` | Fuels and stoichiometry, NASA 7-coefficient polynomials, slider-crank kinematics, heat release, burn fractions, IMEP, Woschni and Hohenberg heat transfer, knock metrics, TDC phasing check |
| `combusta.emissions` | Exhaust composition, ppm to mass and back (wet/dry), specific emissions, emission indices, combustion efficiency |
| `combusta.vv` | Grid Convergence Index (`compute_gci`, `compute_grid_size`), least-squares uncertainty from four or more grids (`least_squares_uncertainty`, Eça & Hoekstra, 2014), spatial and temporal error terms, their fit to arbitrary grids and time steps, the iterative error, and their combination (`space_time_error_terms`, `space_time_least_squares`, `iterative_error_estimate`, `combine_numerical_uncertainties`), and ASME V&V 20 validation (`validate` and uncertainty helpers) |
| `combusta.signal` | Zero-phase Savitzky-Golay and Butterworth filtering; fourth-order and spline differentiation |
| `combusta.io` | ANSYS Forte `thermo.csv`, `spray.csv`, `dynamic.csv` readers, a generic crank-angle table reader, and a multi-cycle table reader (`parse_cycles_csv`), with unit detection, explicit column mapping (`ColumnSpec`), and `inspect_columns`; ECN spray data loader |
| `combusta.ignition` | Wolfer, Assanis et al. and Hardenberg-Hase ignition delay; Livengood-Wu integral; CFD ignition and two-stage heat-release detection |
| `combusta.spray` | Hiroyasu-Arai and Naber-Siebers tip penetration; variable-profile steady jet (local mixture fraction and penetration, Pickett et al., 2011); liquid length (Siebers, 1999); altitude density scaling; penetration error norms |
| `combusta.exergy` | Dead state from the standard atmosphere; fuel chemical exergy; thermomechanical exergy; Gouy-Stodola destruction; budget of a gas of constant composition or of a premixed charge that burns |
| `combusta.plotting` | Headless publication figures (cycle diagnostics, case overlay, sweep overview, pre-chamber diagnostics, log P-V, spray, GCI) |
| `combusta.constants` | Physical constants, unit conversion tables, ISO 2533 standard atmosphere |

## Mathematical formulation

Notation: $`\theta`$ crank angle [deg], $`P`$ pressure [Pa], $`V`$ volume [m³], $`T`$ temperature [K], $`m`$ trapped mass [kg], $`N`$ engine speed [rev/min], $`R_u = 8.314462618`$ J/(mol·K). Derivatives with respect to crank angle are per degree.

### 1. Slider-crank kinematics

For bore $`B`$, crank radius $`a = S/2`$, connecting-rod length $`l`$, wrist-pin offset $`e`$, compression ratio $`r_c`$, and piston area $`A_p = \pi B^2/4`$ (Heywood, 2018, Ch. 2):

```math
s(\theta) = \sqrt{(l+a)^2 - e^2} - a\cos\theta - \sqrt{l^2 - (a\sin\theta - e)^2},
\qquad V(\theta) = V_c + A_p\, s(\theta)
```

```math
\frac{dV}{d\theta} = \frac{\pi}{180}\, A_p \left[ a\sin\theta + \frac{a\cos\theta\,(a\sin\theta - e)}{\sqrt{l^2 - (a\sin\theta - e)^2}} \right]
```

```math
V_d = A_p\left[\sqrt{(l+a)^2 - e^2} - \sqrt{(l-a)^2 - e^2}\right], \qquad V_c = \frac{V_d}{r_c - 1},
\qquad A_w(\theta) = 2 c_A A_p + \pi B\left(\frac{V_c}{A_p} + s(\theta)\right)
```

where $`c_A`$ scales the head and piston-crown area relative to a flat bore. The crank angle $`\theta`$ in these equations is the crank position measured from the cylinder axis. With a pin offset, TDC (minimum volume, crank and rod aligned) lies at $`\theta_0 = \arcsin\big(e/(l+a)\big)`$, and Combusta evaluates the geometry at $`\theta + \theta_0`$ so that crank angles are measured from TDC, as in engine solvers such as ANSYS Forte. Without this shift, a 1.57 mm offset moved TDC by 0.43° and the traced volume of a Forte export deviated from the geometry by 1.5 %.

### 2. Gas properties, fuels, and stoichiometry

Species properties use the NASA 7-coefficient polynomials (Gordon & McBride, 1994; McBride et al., 2002) with GRI-Mech 3.0 coefficients, on two temperature ranges joined at 1000 K:

```math
\frac{c_p^\circ}{R_u} = a_1 + a_2 T + a_3 T^2 + a_4 T^3 + a_5 T^4,
\qquad
\frac{h^\circ}{R_u T} = a_1 + \frac{a_2}{2}T + \frac{a_3}{3}T^2 + \frac{a_4}{4}T^3 + \frac{a_5}{5}T^4 + \frac{a_6}{T}
```

A mixture with mole fractions $`y_k`$ uses mole-weighted coefficients and molar mass $`W = \sum_k y_k W_k`$; mass-specific values follow from division by $`W`$, and $`\gamma = c_p/(c_p - R)`$ with $`R = R_u/W`$.

For a fuel $`\mathrm{C}_x\mathrm{H}_y\mathrm{O}_z`$ burning in dry air with oxygen mole fraction $`x_{\mathrm{O_2}} = 0.20946`$:

```math
a_s = x + \frac{y}{4} - \frac{z}{2},
\qquad
\left(\frac{A}{F}\right)_s = \frac{a_s}{x_{\mathrm{O_2}}}\,\frac{W_\mathrm{air}}{W_f},
\qquad
\lambda = \frac{A/F}{(A/F)_s}
```

Burned gas is taken as complete combustion without dissociation (Heywood, 2018, Sec. 4.7): per mole of fuel, $`x`$ CO<sub>2</sub>, $`y/2`$ H<sub>2</sub>O and $`(\lambda - 1)a_s`$ O<sub>2</sub> for $`\lambda \ge 1`$. For carbon-free fuels at $`\lambda < 1`$, all oxygen forms water and the excess hydrogen remains as H<sub>2</sub>; rich hydrocarbon mixtures are rejected because they require a water-gas shift equilibrium.

A partially burned single-zone charge at mass fraction burned $`x_b`$ blends unburned (u) and burned (b) properties by mass (Gatowski et al., 1984):

```math
c_p = (1 - x_b)\,c_{p,u}(T) + x_b\,c_{p,b}(T),
\qquad
R = (1 - x_b)\,R_u + x_b\,R_b,
\qquad
\gamma = \frac{c_p}{c_p - R}
```

### 3. First-Law heat release

The closed-system single-zone energy equation gives the apparent (net) heat-release rate; adding the wall heat loss gives the gross rate (Heywood, 2018, Ch. 9):

```math
\frac{dQ_n}{d\theta} = \frac{\gamma}{\gamma - 1}\,P\,\frac{dV}{d\theta} + \frac{1}{\gamma - 1}\,V\,\frac{dP}{d\theta},
\qquad
\frac{dQ_g}{d\theta} = \frac{dQ_n}{d\theta} + \frac{dQ_{w}}{d\theta}
```

$`dP/d\theta`$ uses five-point fourth-order central differences with fourth-order one-sided stencils at the boundaries (Fornberg, 1988) on uniform grids, and cubic-spline derivatives otherwise. When $`\gamma`$ depends on $`x_b`$, and $`x_b`$ itself is the normalized cumulative gross heat release over the combustion window $`[\theta_s, \theta_e]`$, the pair is solved by fixed-point iteration (Gatowski et al., 1984; Brunt et al., 1998):

```math
x_b^{(k+1)}(\theta) = \frac{\displaystyle\int_{\theta_s}^{\theta} \frac{dQ_g}{d\theta'}\Big[\gamma\big(T, x_b^{(k)}\big)\Big]\,d\theta'}{\displaystyle\int_{\theta_s}^{\theta_e} \frac{dQ_g}{d\theta'}\Big[\gamma\big(T, x_b^{(k)}\big)\Big]\,d\theta'},
\qquad
\max_\theta \left| x_b^{(k+1)} - x_b^{(k)} \right| \le 10^{-9}
```

When no temperature trace is available (typical for test-bench data), the temperature is reconstructed from the ideal-gas law with the trapped mass $`m`$ and a composition-dependent gas constant, updated in every iteration:

```math
T^{(k)}(\theta) = \frac{P\,V}{m\left[\big(1 - x_b^{(k)}\big) R_u + x_b^{(k)} R_b\right]}
```

A constant unburned $`R_u`$ would overestimate the post-combustion temperature when combustion reduces the number of moles; for hydrogen ($`2\,\mathrm{H_2} + \mathrm{O_2} \to 2\,\mathrm{H_2O}`$) at $`\lambda = 2`$ it overstates the gross heat release of the manufactured test case by 0.4 %.

The equation for $`dQ_n/d\theta`$ above treats the charge as one gas whose composition does not change: Heywood (2018, Sec. 9.2.2) derives it from the ideal-gas law "neglecting the change in gas constant $`R`$", on the grounds that the molecular weights of burned and unburned gas are essentially the same. For hydrogen they are not. When unburned gas turns into burned gas, the gas constant and the sensible energy change as well. With absolute (formation-inclusive) internal energies $`u_u(T)`$, $`u_b(T)`$, the First Law $`d(mu) = -P\,dV - \delta Q_w`$ and $`PV = mR(x_b)T`$ give the chemical heat release at the reference state, $`dQ_{ch} = m\,\Delta h_c\,dx_b`$ with $`\Delta h_c = h_u(T_0) - h_b(T_0)`$ and $`T_0 = 298.15`$ K:

```math
\frac{dQ_{ch}}{d\theta} = f\,\frac{dQ_g}{d\theta},
\qquad
f = \frac{\Delta h_c}{u_u(T) - u_b(T) + c_v\,T\,(R_b - R_u)/R}
```

with $`c_v`$ and $`R`$ blended at $`x_b`$. The factor is derived for Combusta from the First Law and the ideal-gas law. It equals 1 when both gases have the same $`c_v(T)`$ and $`R`$. Hydrogen combustion reduces the number of moles ($`R_b < R_u`$), so $`f > 1`$ and grows with temperature. At $`\lambda = 2`$ it is 1.02 at compression temperatures and 1.16 at the peak temperature of the manufactured test cycle. There the classical rate underestimates the heat release by 8.8 %, and on the four Forte runs by 5.7–7.3 %. For stoichiometric methane, which nearly conserves moles, $`f`$ stays within 0.975–1.003 and the classical bias is 1.1 %. Combusta applies $`f`$ whenever burned-gas properties are used (`composition_change=True`, the default), and the gross heat release is then directly comparable with $`m_f Q_\mathrm{LHV}`$. A forward model that integrates the energy equation in temperature, independently of the closed form of $`f`$, verifies the recovered heat release to 0.02 %.

Burn fractions CA10, CA50 and CA90 are the roots of $`x_b(\theta) = 0.1, 0.5, 0.9`$ on a cubic-spline interpolant. Burn fractions are reported only for cycles that burn. A cycle counts as burning if the heat release $`\Delta Q`$ of intervals of 5° satisfies $`\sum \Delta Q \ge 0.4 \sum |\Delta Q|`$ in the window, or if the expansion work is at least 1.2 times the compression work between crank angles symmetric to TDC. In the second case the notes say that the energy balance does not close. Both limits are Combusta heuristics that prevent spurious CA50 values on motored or misfiring traces.

### 4. Wall heat transfer

```math
\frac{dQ_w}{d\theta} = \frac{h\,A_w\,(T - T_w)}{6N}
```

Woschni (1967), with $`P`$ in bar, mean piston speed $`\bar S_p`$, swirl velocity $`v_u`$, and the motored pressure $`P_m`$ referenced to a state $`(P_r, V_r, T_r)`$:

```math
h = 130\,B^{-0.2} P^{0.8} T^{-0.53} w^{0.8},
\qquad
w = \left(2.28 + 0.308\,\frac{v_u}{\bar S_p}\right)\bar S_p + 3.24\times10^{-3}\,\frac{V_d T_r}{P_r V_r}\,(P - P_m)
```

Hohenberg (1979), with $`V`$ in m³ and $`P`$ in bar:

```math
h = 130\,V^{-0.06} P^{0.8} T^{-0.4} \left(\bar S_p + 1.4\right)^{0.8}
```

A traced wall heat loss is always preferred. Without one, a case can name a correlation (`WallHeatTransfer`, or `[wall_heat_transfer]` in the case file), which is evaluated at the gas temperature of the heat-release analysis. When that temperature is reconstructed from the trapped mass, it depends on $`x_b`$, so the loss is updated in the same fixed-point iteration. For Woschni, $`P_m = P_r (V_r/V)^n`$ with a required exponent $`n`$ and the reference state at a given crank angle, by default the start of the closed cycle.

The constants were fitted to other engines. A multiplier scales $`h`$; its default of 1 means *not calibrated*, and the reports say so. As an indication, on two ANSYS Forte runs of an open-chamber hydrogen engine ($`\lambda = 2`$, 1500 rpm) both correlations gave 25–50 % less wall heat loss than the solver, for wall temperatures of 400–500 K. The gross heat release was then 5–13 % below the value with the solver's own loss, against 19–27 % when the loss was left out. Do not fit the multiplier to the energy balance unless every other loss is known, because the fit then hides them.

### 5. Cycle metrics

```math
\mathrm{IMEP}_g = \frac{1}{V_d}\int_{-180^\circ}^{180^\circ} P\,\frac{dV}{d\theta}\,d\theta,
\qquad
P_{ig} = \frac{W_{c,ig}\,N}{60\,n_R},
\qquad
\eta_{f,ig} = \frac{W_{c,ig}}{m_f\,Q_\mathrm{LHV}},
\qquad
\mathrm{isfc}_g = \frac{m_f}{W_{c,ig}}
```

with $`W_{c,ig} = \mathrm{IMEP}_g V_d`$ and $`n_R = 2`$ for four-stroke engines (Heywood, 2018, Eqs. 2.13–2.24). The net IMEP integrates over the full trace.

### 6. Exhaust emissions

The exhaust amount per cycle follows from complete combustion of the fuel mass $`m_f`$ at the global $`\lambda`$, with product moles $`\nu_i`$ per mole of fuel:

```math
n_\mathrm{exh} = \frac{m_f}{W_f}\sum_i \nu_i,
\qquad
m_i = x_{i,\mathrm{wet}}\; n_\mathrm{exh}\; W_i,
\qquad
x_{i,\mathrm{wet}} = x_{i,\mathrm{dry}}\,\big(1 - x_{\mathrm{H_2O}}\big)
```

NO<sub>x</sub> is converted with the molar mass of NO<sub>2</sub>, the reporting convention of exhaust-emission regulations (ISO 8178; 40 CFR Part 1065). Specific emission, emission index, and combustion efficiency (Heywood, 2018, Eq. 4.69):

```math
\mathrm{is}_i = \frac{m_i}{W_{c,ig}},
\qquad
\mathrm{EI}_i = \frac{m_i}{m_f},
\qquad
\eta_c = 1 - \frac{\sum_i m_i\,Q_{\mathrm{LHV},i}}{m_f\,Q_{\mathrm{LHV},f}}
```

where the sum runs over combustible species in the exhaust (H<sub>2</sub>, CO, CH<sub>4</sub>, and unburned hydrocarbons at the fuel heating value). Case files accept species either as mass per cycle (`[emissions_kg_per_cycle]`) or as mole fractions in ppm with a wet or dry basis (`[emissions_ppm]`), which are converted with the relations above; the reports list the unit each species was given in. Hydrocarbons in ppm are not accepted because their carbon basis (ppm C<sub>1</sub>, C<sub>3</sub>, …) must be stated.

### 7. Verification: Grid Convergence Index

For three systematically refined grids with representative spacing $`h_i = (V/N_i)^{1/3}`$, $`h_1 < h_2 < h_3`$, refinement ratios $`r_{21} = h_2/h_1`$, $`r_{32} = h_3/h_2`$ (recommended $`\ge 1.3`$), and solutions $`\phi_i`$ (Celik et al., 2008; Roache, 1998):

```math
\varepsilon_{21} = \phi_2 - \phi_1,\quad \varepsilon_{32} = \phi_3 - \phi_2,\quad
s = \mathrm{sgn}\left(\frac{\varepsilon_{32}}{\varepsilon_{21}}\right),\quad
R = \frac{\varepsilon_{21}}{\varepsilon_{32}}
```

```math
p = \frac{1}{\ln r_{21}}\left|\,\ln\left|\frac{\varepsilon_{32}}{\varepsilon_{21}}\right| + q(p)\right|,
\qquad
q(p) = \ln\left(\frac{r_{21}^{\,p} - s}{r_{32}^{\,p} - s}\right)
```

The apparent order $`p`$ is found by fixed-point iteration with Aitken acceleration, falling back to bracketed Brent root finding. Then

```math
\phi_\mathrm{ext}^{21} = \frac{r_{21}^{\,p}\phi_1 - \phi_2}{r_{21}^{\,p} - 1},
\qquad
e_a^{21} = \left|\frac{\phi_1 - \phi_2}{\phi_1}\right|,
\qquad
\mathrm{GCI}_\mathrm{fine}^{21} = \frac{F_s\,e_a^{21}}{r_{21}^{\,p} - 1},\quad F_s = 1.25
```

The convergence regime is monotonic for $`0 < R < 1`$, oscillatory for $`R < 0`$, and divergent for $`R \ge 1`$; a divergent triplet raises a warning because its GCI is not a valid uncertainty. When a formal order $`p_f`$ is given and $`p > p_f`$, $`p_f`$ replaces $`p`$ in the extrapolation and the GCI, which avoids an optimistic uncertainty (Roache, 1998). The absolute uncertainty of the fine-grid value is $`U_\mathrm{num} = \mathrm{GCI}_\mathrm{fine}^{21}\,|\phi_1|`$.

**Four or more grids with scatter.** A grid triplet gives exactly one value of $`p`$, and small perturbations of the data change it strongly. Unstructured or adaptive meshes, flux limiters, and turbulence-model switches produce such scatter (Eça & Hoekstra, 2014). `least_squares_uncertainty` follows their procedure: the power series

```math
\delta_{RE} = \alpha h_i^{\,p},
\qquad
\delta_1 = \alpha h_i,
\qquad
\delta_2 = \alpha h_i^{2},
\qquad
\delta_{12} = \alpha_1 h_i + \alpha_2 h_i^{2}
```

of $`\phi_i - \phi_0`$ are fitted in the least-squares sense, without weights and with $`w_i \propto 1/h_i`$, and the fit with the smallest standard deviation $`\sigma`$ is selected. $`\delta_{RE}`$ is used when its observed order lies in $`0.5 \le p \le 2`$; for $`p > 2`$ the fixed-order fits $`\delta_1`$ and $`\delta_2`$ replace it, and for $`p < 0.5`$ or for data without a fit with $`p > 0`$ the fits $`\delta_1`$, $`\delta_2`$, and $`\delta_{12}`$. With the data range $`\Delta_\phi = (\phi_\max - \phi_\min)/(n_g - 1)`$ and the error estimate $`\epsilon_\phi = |\delta(h_i)|`$,

```math
U_\phi = F_s\,\epsilon_\phi + \sigma + |\phi_i - \phi_\mathrm{fit}| \quad (\sigma < \Delta_\phi),
\qquad
U_\phi = 3\,\frac{\sigma}{\Delta_\phi}\left(\epsilon_\phi + \sigma + |\phi_i - \phi_\mathrm{fit}|\right) \quad (\sigma \ge \Delta_\phi),
```

with $`F_s = 1.25`$ if $`0.5 \le p < 2.1`$ and $`\sigma < \Delta_\phi`$, otherwise $`F_s = 3`$. $`U_\phi`$ is meant to contain the exact solution with 95 % coverage; for monotonic data without scatter it equals the GCI. The procedure assumes a discretization of at most second order, geometrically similar grids characterized by one cell size, and negligible iterative and round-off errors. Where the paper's Section 2.4 and its summary (Appendix A) differ in the choice between the weighted and unweighted fits of $`\delta_{RE}`$, Appendix A is followed. `numerical_uncertainty_from_least_squares` divides $`U_\phi`$ by a coverage factor of the user's choice for V&V 20.

**Time step.** For a transient computation the error has separate spatial and temporal terms (Oberkampf & Roy, 2010, Eqs. 5.27 and 8.87; Roy, 2005),

```math
f(h, \Delta t) = \tilde f + g_x h^{\,p} + g_t\,\Delta t^{\,q} + \ldots
```

A grid study at a fixed time step carries the constant term $`g_t \Delta t^{q}`$, which cancels from the observed order; it estimates the spatial error and extrapolates to $`\tilde f + g_t \Delta t^{q}`$. A time-step study on a fixed grid is the same analysis with $`\Delta t`$ in place of $`h`$: for unsteady RANS the time step "is treated just as another mesh parameter" (Celik et al., 2006). Both studies therefore use `compute_gci` or `least_squares_uncertainty` unchanged, with the time-step sizes as `h` and the temporal order as the formal order. The time step must be controlled explicitly: disable adaptive time stepping (Oberkampf & Roy, Sec. 5.5.3), or store the time-step sequence the adaptive algorithm produced and repeat the run with the whole sequence scaled by a factor, analogous to grid refinement (Roache, 2009, Sec. 8.11). When runs are expensive, `space_time_error_terms` estimates both terms from three solutions with assumed formal orders, $`g_x h^{p} = (f_2 - f_1)/(r_x^{p} - 1)`$ and $`g_t \Delta t^{q} = (f_3 - f_1)/(r_t^{q} - 1)`$ (Eqs. 8.91–8.92), which shows where refinement pays off; because each term rests on two solutions and an assumed order, its uncertainty uses the two-grid factor of safety $`F_s = 3`$ (Roache, 2009, Sec. 5.9). For runs on arbitrary grids and time steps (at least two of each), `space_time_least_squares` fits $`\phi_i = \phi_0 + \alpha_x (h_i/h_1)^{p_x} + \alpha_t (\tau_i/\tau_1)^{p_t}`$ in the least-squares sense (Eça et al., 2019, Eq. 4): five runs determine both orders, three suffice with the formal orders fixed. The errors of a grid study at time step $`\tau_m`$ and a time-step study on grid $`h_n`$ add up to the error of the shared run $`(h_n, \tau_m)`$ (their Eq. 10); `matched_time_refinement_ratio` gives $`r_t = r_x^{p/q}`$, which reduces both terms by the same factor when space and time are refined together (Eq. 5.35). `combine_numerical_uncertainties` adds the contributions,

```math
U_N = |U_S| + |U_T| + |U_I|,
```

as Oberkampf & Roy (2010, Eq. 13.24) and NIST IR 8298 (Eq. 14) recommend because the contributions cannot be assumed independent; the root-sum-square of Stern et al. (2001) is available with `method="rss"` and is never larger. Roache (2009, Sec. 5.10.2) likewise adds directional GCI contributions, and Eça et al. (2019, Sec. 4.4) show with manufactured solutions that iterative and discretization errors are not independent, so the root-sum-square is not conservative while the sum is. All contributions must share units and coverage. The iterative contribution can be estimated without a solution converged to machine accuracy from four or more runs that differ only in the convergence criterion $`\varepsilon`$ applied at each time step: `iterative_error_estimate` fits $`\phi = \phi_o + \alpha \exp(H(\varepsilon)\beta)`$ with $`H = \ln\varepsilon`$ or $`H = -1/\varepsilon^{p}`$, $`0.1 \le p \le 3`$, and keeps the form with the smaller standard deviation (Eça et al., 2019, Eq. 3). Celik et al. (2006) found in practice that the safer route is to make the time-step error small first, checked on the finest grid, and then to run the grid study at that time step.

### 8. Validation: ASME V&V 20

A simulation result $`S`$ is compared with an experimental value $`D`$ (ASME V&V 20-2009):

```math
E = S - D,
\qquad
u_\mathrm{val} = \sqrt{u_\mathrm{num}^2 + u_\mathrm{input}^2 + u_D^2},
\qquad
\delta_\mathrm{model} \in \left[E - k\,u_\mathrm{val},\; E + k\,u_\mathrm{val}\right]
```

If $`|E| \le k\,u_\mathrm{val}`$, the model error cannot be distinguished from the validation uncertainty. The three standard uncertainties are built as follows:

```math
u_\mathrm{num} = \frac{U_\mathrm{num}}{k_\mathrm{GCI}},
\qquad
u_\mathrm{input} = \sqrt{\sum_i \left(\frac{\partial S}{\partial X_i}\,u_{X_i}\right)^2},
\quad
\frac{\partial S}{\partial X_i} \approx \frac{S(X_i + \Delta X_i) - S(X_i - \Delta X_i)}{2\,\Delta X_i},
\qquad
u_D = \sqrt{\frac{s^2}{n} + u_B^2}
```

$`u_D`$ combines the Type A uncertainty of a mean of $`n`$ repeated measurements with a Type B (systematic) contribution (JCGM 100:2008). The default $`k_\mathrm{GCI} = 1.15`$ follows the range summarized in NIST IR 8298 for V&V 20 (about 2 for a Gaussian error distribution, 1.1–1.15 for a shifted one); it is a user choice and should be reported.

**Validation of two cases.** `validate_cases` and `combusta validate` apply this to every cycle metric with

```math
u_\mathrm{val}^2 = \left(\frac{U_\mathrm{num}}{k_\mathrm{GCI}}\right)^2 + \sum_i (c_i u_i)^2 + u_B^2 + \frac{s^2}{n}
```

where $`c_i u_i`$ are the systematic pressure-measurement errors described below, $`u_B`$ a further systematic uncertainty (fuel flow, exhaust-gas analysis), and $`s/\sqrt{n}`$ the uncertainty of the mean of $`n`$ measured cycles. Four rules keep the result honest. The sample noise of the pressure signal is not added, because the measured cycle-to-cycle scatter already contains it (JCGM 100:2008, Sec. 4.3.10). An estimated thermal-shock correction is added to $`D`$, because its residual uncertainty belongs to the corrected value (Sec. 3.2.4). A part that was not stated is not taken as zero: the metric gets no verdict. And $`u_\mathrm{input}`$ is not evaluated, so the interval contains the model error together with the effect of input errors; the report says so.

**Pressure-measurement uncertainty.** The systematic part of $`u_D`$ for pressure-derived metrics comes from the measurement chain. Crank-angle phasing and transducer sensitivity are among the main sources of IMEP error (Brunt & Emtage, 1996), and piezoelectric transducers need absolute referencing, or pegging (Randolph, 1990). `pressure_measurement_uncertainty` models the measured trace as

```math
p_\mathrm{meas}(\theta) = (1 + \varepsilon_g)\,p(\theta + \delta_\theta) + \Delta p_0 + n(\theta)
```

with independent, normally distributed TDC phasing error $`\delta_\theta`$, gain error $`\varepsilon_g`$, pegging offset $`\Delta p_0`$, and sample noise $`n`$. The budget gives each systematic contribution $`|c_i u_i| = |y(x_i = u_i) - y(x_i = -u_i)|/2`$ and their root-sum-square (JCGM 100:2008); a Monte Carlo propagation of all four sources (JCGM 101:2008) checks linearity and adds noise. Its standard deviation is reported with the standard error $`u_\mathrm{MC}/\sqrt{2(M-1)}`$; the number of trials is too small for the coverage intervals of JCGM 101, so none are given. Two exact properties serve as tests: a pegging offset leaves gross IMEP integrated from BDC to BDC unchanged, and $`d\,\mathrm{IMEP}/d\delta_\theta = V_d^{-1}\int (dp/d\theta)(dV/d\theta)\,d\theta`$. Encoder resolution and geometry errors are not modeled.

**Thermal shock.** Flame contact deforms the diaphragm of a piezoelectric transducer within each cycle, so the transducer reads low from combustion into the exhaust stroke. In a spark-ignition engine the resulting gross-IMEP error was −2 % to −5 % for a Kistler 6125A and −7 % to −20 % for a Kistler 6123 (Rai et al., 1999). Rai et al. correlate the error of 300-cycle averages with peak pressure and speed,

```math
\mathrm{IMEP}_\mathrm{corr} = \mathrm{IMEP}_\mathrm{meas} + F\,p_\mathrm{max} + O,
\qquad
F = f_2 n^2 + f_1 n + f_0,
\qquad
O = o_1 n,
\qquad
n = N / 1000
```

(IMEP and $`p_\mathrm{max}`$ in bar, $`N`$ in rev/min), with residuals of −1.5 % to +1.4 % (6123) and −0.4 % to +0.8 % (6125A) after correction. `PressureMeasurementUncertainty(thermal_shock=RAI_1999_KISTLER_6125A)` reports this correction for the gross-work metrics without applying it, and adds the residual as a rectangular source, $`u = (r_\mathrm{high} - r_\mathrm{low})/\sqrt{12}`$ (JCGM 100:2008, 4.3.7). The coefficients belong to one engine (1000–5000 rpm, peak pressure up to about 65 bar); for the same transducer type in another spark-ignition engine, Lee et al. (2005, Fig. 17) estimated IMEP errors about 30 % smaller than the correlation gives at 2000 rpm. Another engine or transducer needs its own calibration against a water-cooled reference transducer. When the diaphragm surface temperature is measured, `thermal_shock_pressure_error` gives the crank-angle-resolved error of Lee et al. (2005, Eq. 3),

```math
\Delta p = -\sqrt{A\,\Delta T^2 + B\,\Delta T},
```

with $`\Delta T`$ the rise above the cycle minimum and $`A = 62.7`$ kPa²/K², $`B = 3.5`$ kPa²/K fitted for an uncooled Kistler 6125A in a diesel engine; the corrected trace $`p_\mathrm{meas} - \Delta p`$ then serves every metric.

### 9. Case comparison

For a metric with values $`\phi_a`$ (baseline) and $`\phi_b`$ and expanded numerical uncertainties $`U_a`$, $`U_b`$:

```math
\Delta = \phi_b - \phi_a,
\qquad
U_\Delta = \sqrt{U_a^2 + U_b^2},
\qquad
\text{significant if } |\Delta| > U_\Delta
```

Combining in quadrature assumes independent numerical errors. Designs meshed with the same strategy usually have positively correlated errors, which makes the test conservative.

**Measured cases.** `combusta compare --measurement` adds the errors of the pressure measurement (Section 8). With $`s_{a,i}`$ the standard uncertainty of a metric of case $`a`$ from error source $`i`$, carrying the sign of the sensitivity, and the coverage factor $`k`$ (default 2):

```math
U_\Delta^2 = U_a^2 + U_b^2 + k^2\left[\sum_{i\,\text{shared}} (s_{b,i} - s_{a,i})^2 + \sum_{i\,\text{independent}} \left(s_{a,i}^2 + s_{b,i}^2\right)\right]
```

A source is shared when the same error acts on both cases, for example the gain of one transducer that recorded both (fully correlated inputs, JCGM 100:2008, Sec. 5.2). It then largely cancels in the difference. By default all sources are independent, and noise always is. The choice can decide the result: for two manufactured cycles with 0.1° TDC, 5 kPa offset, 1 % gain, and 1 kPa noise uncertainty, $`U_\Delta`$ of the gross IMEP is 0.26 bar with independent and 0.004 bar with shared errors. Share a source only if the instrument and its setting did not change between the recordings.

**Matched conditions.** Configurations with different burn rates reach different combustion phasing at the same spark timing. `compare_matched` therefore compares spark-timing sweeps either at a common CA50, interpolating every metric with a monotone cubic Hermite interpolant (PCHIP; Fritsch & Carlson, 1980) without extrapolation, or at each configuration's MBT timing. MBT is the vertex of a least-squares parabola $`y = a + b\,\theta + c\,\theta^2`$ fitted to gross IMEP around the sweep maximum, with first-order uncertainty from the coefficient covariance $`\boldsymbol{\Sigma} = s^2(\mathbf{X}^\mathsf{T}\mathbf{X})^{-1}`$ (JCGM 100:2008):

```math
\theta_\mathrm{MBT} = -\frac{b}{2c},
\qquad
u^2(\theta_\mathrm{MBT}) = \mathbf{g}^\mathsf{T}\boldsymbol{\Sigma}\,\mathbf{g},
\qquad
\mathbf{g} = \left(0,\ -\frac{1}{2c},\ \frac{b}{2c^2}\right)
```

Defining MBT on gross IMEP assumes friction and pumping work do not change with spark timing. An unbracketed maximum (knock- or pre-ignition-limited sweeps) is reported as an error instead of being extrapolated. Because every metric is interpolated to the fitted timing, the timing uncertainty carries over to first order (JCGM 100:2008, Sec. 5.1),

```math
u_\theta(y) = \left|\frac{\mathrm{d}y}{\mathrm{d}\theta_s}\right|_{\theta_\mathrm{MBT}} u(\theta_\mathrm{MBT}),
\qquad
U_\theta = t_{0.975}(n - 3)\,u_\theta,
\qquad
U^2 = U_\mathrm{num}^2 + U_\theta^2,
```

with the slope taken from the PCHIP interpolant and the Student factor for the $`n - 3`$ residual degrees of freedom of the fit (JCGM 100:2008, Annex G; 4.30 for five fit points). The two 95 % contributions are combined in quadrature as independent errors, the same assumption the comparison already makes between cases. Gross IMEP itself has nearly zero slope at its maximum and gains little; phasing metrics such as CA50 gain most. A three-point fit has no residual variance, and nothing is propagated.

### 10. Pre-chamber two-volume analysis

The pre-chamber (constant volume $`V_{pc}`$) and the main chamber ($`V_{mc}(\theta)`$) are two single-zone open systems connected by the orifices (pre-chamber jet ignition systems are reviewed by Toulson et al., 2010). The orifice mass flow is quasi-steady isentropic flow through a restriction with discharge coefficient $`C_D`$ and total area $`A`$, from the zone with the higher pressure (stagnation state $`p_0, T_0`$) to the other ($`p_T`$) (Heywood, 2018, App. C):

```math
\dot m = \frac{C_D A\,p_0}{\sqrt{R T_0}}\left(\frac{p_T}{p_0}\right)^{1/\gamma}\sqrt{\frac{2\gamma}{\gamma-1}\left[1-\left(\frac{p_T}{p_0}\right)^{(\gamma-1)/\gamma}\right]},
\qquad
\frac{p_T}{p_0} \ge \left(\frac{2}{\gamma+1}\right)^{\gamma/(\gamma-1)}
```

Below the critical pressure ratio the flow is choked and the ratio is replaced by its critical value. For each zone with net inflow $`dm`$ carrying the specific enthalpy $`h_f`$ of the zone it leaves, the First Law with $`pV = mRT`$, $`dU = m c_v\,dT + u\,dm`$ gives the apparent heat release

```math
dQ = \frac{V\,dp}{\gamma - 1} + \frac{\gamma\,p\,dV}{\gamma - 1} + \left(u - c_v T - h_f\right)dm
```

For outflow the bracket equals $`-c_p T`$, and a rigid adiabatic zone then follows isentropic blowdown, $`dp/p = \gamma\,dm/m`$ (checked in the tests). Zone masses come from exported zone masses or temperatures; otherwise the pre-chamber mass is integrated with the orifice model from a uniform initial temperature and the trapped mass. When masses are exported, `estimate_discharge_coefficient` fits the effective $`C_D`$ that maps the orifice model onto the exported mass exchange. Reported metrics are the peak and minimum pressure difference, jet start and end (zero crossings of $`\Delta p`$ around its maximum), jet mass and peak jet flow, the choked share of the jet, the heat release of each volume and the pre-chamber share, and the burn fractions of both volumes.

With a burned-gas mixture (the default in reports when `lambda_air` is given), each volume is a mixture of unburned charge and complete-combustion products with burned mass fraction $`y`$, and $`c_v`$, $`R`$, $`\gamma`$ and the absolute energy $`u`$ are blended by $`y`$ as in Section 3. The flow carries the enthalpy $`h_f`$ and burned fraction $`y_f`$ of the zone it leaves. With $`dU = u\,dm + m c_v\,dT + m(u_b - u_u)\,dy`$ and $`pV = mRT`$, the First Law of each volume becomes

```math
L \equiv \frac{V\,dp}{\gamma - 1} + \frac{\gamma\,p\,dV}{\gamma - 1} + \left(u - c_v T - h_f\right)dm + \delta Q_{ht} = m D\,dy,
\qquad
D = u_u(T) - u_b(T) + c_v T\,\frac{R_b - R_u}{R}
```

The burned mass changes by inflow and by combustion, $`m\,dy = (y_f - y)\,dm + m\,d\xi`$, so the chemical heat release at 298.15 K, $`dQ_{ch} = m\,\Delta h_c\,d\xi`$, is

```math
dQ_{ch} = \frac{\Delta h_c}{D}\,L - \Delta h_c\,(y_f - y)\,dm
```

The second term keeps burned gas brought in by the jet from being counted as heat release of the receiving volume. $`y`$ follows from $`dy = L/(mD)`$, integrated from $`y = 0`$ in both volumes and found by fixed-point iteration, since the properties (and, without exported masses, the zone masses) depend on it. These relations follow from the First Law and the ideal-gas law; they extend the composition factor of Section 3 to open zones (derived for Combusta). Both volumes must share one charge (a passive or homogeneously fuelled pre-chamber), and residual gas at the first crank angle counts as unburned charge. On a manufactured hydrogen cycle at $`\lambda = 2`$ with burned gas in the jet, the frozen unburned-charge model (`burned_mixture=None`, or `variable_composition=False` in reports) misses the heat release of the main chamber by about 6 % and that of the pre-chamber by 2–6 %, depending on the mass source; the composition model recovers it within 0.02 % from exported masses or temperatures and within 0.2 % with the orifice model.

**Offset between the two pressure traces.** Without exported masses, the mass exchange follows from a small difference of two large pressures, so a constant offset $`\delta`$ between the traces matters. `estimate_pressure_offset` finds it from the compression stroke. Before combustion the pre-chamber is a rigid volume that fills through the orifices, and its pressure rise fixes the inflow without using the pressure difference:

```math
\dot m = \frac{V_{pc}}{\gamma R T_{mc}}\,\frac{dp_{pc}}{dt},
\qquad
p_{pc} - p_{mc} = \delta + \Delta p_m(\dot m; C_D)
```

$`\Delta p_m`$ is the pressure difference with which the orifice model passes $`\dot m`$. A least-squares fit over a window between intake valve closing and ignition gives $`\delta`$ and the effective $`C_D`$; the declared $`C_D`$ is not used. The derivation is Combusta's own; it neglects wall heat transfer in the pre-chamber. On manufactured hydrogen cycles $`C_D`$ is found within 1 % and the offset within 20 Pa for pressure differences below 1 bar. In two measured recordings with differences of up to 7 bar, one $`C_D`$ describes the whole compression ([comparison](https://alpztel.github.io/combusta/validation/#flow-into-the-pre-chamber)). An offset of 200 Pa changed the pre-chamber heat release by 43 % there; after the correction the error was 2.4 %.

### 11. Auto-ignition

Arrhenius-type ignition delay with pressure in bar (Wolfer, 1938; Assanis et al., 2003):

```math
\tau_{id} = A\,\phi^{-k}\,P^{-n}\exp\!\left(\frac{T_a}{T}\right)
```

Hardenberg and Hase (1979), in crank-angle degrees, with $`E_A = 618\,840/(\mathrm{CN} + 25)`$ J/mol and $`P`$ in bar (Heywood, 2018, Eq. 10.37):

```math
\tau_{id} = \left(0.36 + 0.22\,\bar S_p\right)\exp\!\left[E_A\left(\frac{1}{R_u T} - \frac{1}{17\,190}\right)\left(\frac{21.2}{P - 12.4}\right)^{0.63}\right]
```

The correlation is singular at 12.4 bar; this is a validity limit of the fit, not a physical ignition limit. Under varying conditions, ignition occurs when the Livengood-Wu (1955) integral reaches unity:

```math
I(\theta) = \int_{\theta_\mathrm{SOI}}^{\theta} \frac{d\theta'}{6N\,\tau_{id}\big(P(\theta'), T(\theta')\big)},
\qquad
I(\theta_\mathrm{SOC}) = 1
```

### 12. Second-Law analysis

The dead state $`(P_0, T_0)`$ follows the ISO 2533 atmosphere at the flight altitude. Thermomechanical exergy of the charge, with $`s - s_0 = s^\circ(T) - s^\circ(T_0) - R\ln(P/P_0)`$:

```math
E_{tm} = m\left[(u - u_0) + P_0\,(v - v_0) - T_0\,(s - s_0)\right]
```

Fuel chemical exergy uses the Kotas (1995) factor for liquid fuels with mass ratios $`h/c`$, $`o/c`$, $`s/c`$:

```math
\varphi = \frac{e_\mathrm{ch}}{Q_\mathrm{LHV}} = 1.0401 + 0.1728\,\frac{h}{c} + 0.0432\,\frac{o}{c} + 0.2169\,\frac{s}{c}\left(1 - 2.0628\,\frac{h}{c}\right)
```

Treating combustion as heat release at the gas temperature, the exergy transfer rates and the destruction rate from entropy generation (Gouy-Stodola, $`dE_d = T_0\,dS_\mathrm{gen}`$) are (Rakopoulos & Giakoumis, 2006; Caton, 2000):

```math
\frac{dE_W}{d\theta} = (P - P_0)\frac{dV}{d\theta},
\qquad
\frac{dE_Q}{d\theta} = \left(1 - \frac{T_0}{T_w}\right)\frac{dQ_w}{d\theta},
\qquad
\frac{dE_\mathrm{in}}{d\theta} = \varphi\,\frac{dQ_g}{d\theta}
```

```math
\frac{dE_d}{d\theta} = \left(\varphi - 1 + \frac{T_0}{T}\right)\frac{dQ_g}{d\theta} + T_0\left(\frac{1}{T_w} - \frac{1}{T}\right)\frac{dQ_w}{d\theta}
```

Because $`dE_d`$ is computed from entropy generation, the balance

```math
\varepsilon_E = \int\left(\frac{dE_\mathrm{in}}{d\theta} - \frac{dE_W}{d\theta} - \frac{dE_Q}{d\theta} - \frac{dE_d}{d\theta}\right)d\theta - \Delta E_{tm}
```

is an independent check: it vanishes, to discretization error, only when pressure, temperature, and heat-release inputs satisfy the First Law with the chosen gas model. The cycle budget also reports the fuel exergy not released as heat, $`m_f\,\varphi\,Q_\mathrm{LHV} - \varphi\int dQ_g`$.

**Charge that burns.** The equations above treat combustion as heat supplied to a gas of constant composition. For a premixed gaseous fuel, `compute_reacting_exergy_rates` follows the change from unburned to burned gas instead. Both gases share $`T`$ and $`P`$ as in Section 3, and $`x`$ follows from the chemical heat release, $`dQ_{ch} = m\,\Delta h_c\,dx`$. With absolute energies and entropies and $`\Delta g = g_u - g_b`$, $`g = h - Ts`$, the First and Second Law give

```math
m\,\Delta g(T_0, P_0)\,dx = (P - P_0)\,dV + \left(1 - \frac{T_0}{T_w}\right)dQ_w + dE_{tm} + dE_d
```

```math
dE_d = T_0\left[\frac{m\,\Delta g(T, P)}{T}\,dx + \left(\frac{1}{T_w} - \frac{1}{T}\right)dQ_w\right]
```

The dead state of $`E_{tm}`$ has the current composition. The second equation comes from the Gibbs relation of the charge and does not use the balance, so the closure check stays independent. With equal heat capacities and gas constants of both gases it reduces to the equation for constant composition with $`\varphi = \Delta g(T_0, P_0)/\Delta h_c`$. The derivation is Combusta's own.

$`\Delta g(T_0, P_0)`$ is the exergy of turning the premixed charge into its products with water as vapour. For hydrogen at $`\lambda = 2`$ it gives $`\varphi = 0.937`$, less than the 0.985 of pure hydrogen, because mixing with air has already destroyed exergy and the products still differ from the environment. On manufactured hydrogen and methane cycles the balance closes within 0.02 % of the released exergy. On two ANSYS Forte runs of an open-chamber hydrogen engine the closure error fell from 3.3 % and 2.8 % of the fuel exergy with dry air to 0.04 % and 0.16 %.

### 13. Spray tip penetration

Hiroyasu and Arai (1990), with nozzle diameter $`d_0`$, injection pressure drop $`\Delta P`$, and liquid and gas densities $`\rho_l`$, $`\rho_g`$:

```math
t_b = 28.65\,\frac{\rho_l\,d_0}{\sqrt{\rho_g\,\Delta P}},
\qquad
S(t) =
\begin{cases}
c_\mathrm{pre}\sqrt{2\Delta P/\rho_l}\;t, & t < t_b\\[4pt]
2.95\left(\Delta P/\rho_g\right)^{1/4}\sqrt{d_0\,t}, & t \ge t_b
\end{cases}
```

with $`c_\mathrm{pre} = 2.95/\sqrt{2 \cdot 28.65} \approx 0.390`$ chosen for continuity at $`t_b`$ (the original paper reports 0.39). Naber and Siebers (1996), with spreading angle $`\theta_s`$, $`\tilde S = S/x^+`$ and $`\tilde t = t/t^+`$:

```math
x^+ = \frac{\sqrt{C_a}\,d_0\sqrt{\rho_l/\rho_g}}{a\tan(\theta_s/2)},
\quad
t^+ = \frac{x^+}{C_v\sqrt{2\Delta P/\rho_l}},
\quad
\tilde t = \frac{\tilde S}{2} + \frac{\tilde S}{4}\sqrt{1 + 16\tilde S^2} + \frac{1}{16}\ln\!\left(4\tilde S + \sqrt{1 + 16\tilde S^2}\right)
```

solved for $`\tilde S`$ by Newton iteration, with $`a = 0.66`$ by default. Pickett et al. (2011) note that $`a`$ was later revised to 0.75 after new measurements of the orifice coefficients, and that a comparison with the variable-profile model below suggests $`a < 0.70`$. Both correlations describe the tip of a non-vaporizing jet; liquid wall wetting in an evaporating spray is governed by the liquid length.

**Liquid length** (Siebers, 1999, Eqs. 3, 8, 11, 12, 17, 18). An idealized spray with uniform profiles, a constant spreading angle, and no velocity slip vaporizes the fuel completely where the fuel-to-ambient mass flow ratio, $`\dot m_f/\dot m_a = 2/(\sqrt{1 + 16\tilde x^2} - 1)`$, has fallen to the value $`B`$ at which the mixture reaches the saturated state:

```math
B = \frac{Z_a(T_s, P_a - P_s)\,P_s\,M_f}{Z_f(T_s, P_s)\,(P_a - P_s)\,M_a}
  = \frac{h_a(T_a, P_a) - h_a(T_s, P_a - P_s)}{h_f(T_s) - h_f(T_f, P_a)},
\qquad
L = \frac{b}{a}\sqrt{\frac{\rho_f}{\rho_a}}\,\frac{\sqrt{C_a}\,d}{\tan(\theta/2)}\sqrt{\left(\frac{2}{B} + 1\right)^2 - 1}
```

$`T_s`$ is the mixture temperature at the liquid length and $`P_s(T_s)`$ the fuel vapour pressure; Eq. (8) is solved for $`T_s`$ by bracketing, since its equation-of-state side rises and its energy side falls with $`T_s`$. The analysis gives $`b = 0.25`$; Siebers recommends $`b = 0.41`$ from a fit to cetane and HMN data (standard deviation 4 %), with $`a = 0.66`$. The liquid length does not depend on the injection pressure. The vaporizing-spray angle can be taken from Siebers' empirical fit (Eq. A2), $`\tan(\theta/2) = c\,[(\rho_a/\rho_f)^{0.19} - 0.0043\sqrt{\rho_f/\rho_a}]`$ with $`c = 0.260`$ for his 246 µm orifice (0.255–0.276 for the others). The law is for single-component fuels; diesel fuel needs a single-component surrogate. Siebers used real-gas (Lee–Kesler) properties. Combusta takes the fuel properties from the user (`FuelVaporizationProperties`: vapour pressure, liquid and vapour enthalpy, optional compressibility) and treats the ambient gas as an ideal-gas NASA mixture unless a compressibility is supplied; the effect of this simplification at diesel pressures has not been quantified. No fuel property data are shipped.

**Variable-profile steady jet** (Musculus and Kattke, as given by Pickett et al., 2011, Eqs. 1–3, 11, 12, A6, A8). Fuel liquid-volume fraction and velocity share the radial profile $`(1 - \xi^\alpha)^2`$ with $`\xi = r/R`$, $`R = \tan(\theta/2)\,x'`$, and $`x' = x + x_0`$ measured from the virtual origin $`x_0 = \sqrt{C_a}\,d_0/(2\tan(\theta/2))`$. Mass and momentum conservation for a steady injection rate give the cross-section average, the centreline value, and the local mixture fraction:

```math
\bar{\bar\chi}_f = \frac{2}{(\tilde\rho - 1)\left[\sqrt{1 + 16\beta\tilde x^2} - 1\right]},
\qquad
\bar\chi_{f,c} = \frac{(\alpha+1)(\alpha+2)}{\alpha^2}\,\bar{\bar\chi}_f,
\qquad
Z = \frac{\rho_f\bar\chi_f}{\rho_f\bar\chi_f + \rho_a(1 - \bar\chi_f)}
```

with $`\tilde\rho = \rho_f/\rho_a`$, $`\beta = 6(\alpha+1)(\alpha+2)/\big((3\alpha+2)(2\alpha+1)\big)`$ ($`\beta = 105/52`$ for the fully developed $`\alpha = 1.5`$), $`\tilde x = x'/x^+`$, and the penetration

```math
x^+ = \tilde\rho^{1/2}\,\frac{\tilde\rho - 1}{\tilde\rho}\,\frac{\sqrt{C_a}\,d_0}{\tan(\theta/2)},
\quad
t^+ = \frac{\tilde\rho - 1}{\tilde\rho}\,\frac{x^+}{\bar{\bar u}_0},
\quad
\tilde t = \frac{\tilde S}{2\beta} + \frac{\tilde S}{4\beta}\sqrt{1 + 16\beta\tilde S^2} + \frac{1}{16\beta^{3/2}}\ln\!\left(4\sqrt\beta\,\tilde S + \sqrt{1 + 16\beta\tilde S^2}\right)
```

which reduces to the Naber–Siebers form for $`\beta = 1`$. The spreading angle $`\theta`$ is that of the outer jet edge. Schlieren-based angles depend on the optical setup, so Pickett et al. (2011) recommend choosing $`\theta`$ such that the model reproduces the measured vapour penetration. The model has no droplet slip and no temperature input, and it applies downstream of the short near-nozzle transition region. The implementation (`steady_jet_mixing`, `variable_profile_penetration`) is verified against numerical quadrature of the profile averages and of the penetration-rate equation (Appendix B, Eq. B2); it has not been compared with measured mixture fractions.

### 14. Standard atmosphere

ISO 2533 troposphere ($`z \le 11`$ km, lapse rate $`L = 6.5`$ K/km) and isothermal lower stratosphere:

```math
T(z) = T_0 - L z,\quad P(z) = P_0\left(\frac{T(z)}{T_0}\right)^{g_0/(R L)};
\qquad
T = 216.65\ \mathrm{K},\quad P(z) = P_{11}\exp\!\left(-\frac{g_0 (z - z_{11})}{R\,T}\right)
```

### 15. Multi-cycle analysis

`MultiCycleTrace` holds consecutive cycles on one crank-angle grid, and `analyze_cycles` evaluates every cycle with the analysis of Sections 3 and 5. A piezoelectric transducer measures pressure changes, so the absolute level of every cycle has to be set ("pegging"). Randolph (1990) reviews nine pegging procedures and compares four of them. Combusta implements these four; each adds a constant offset $`\Delta p_i`$ to cycle $`i`$ and is applied cycle by cycle:

| Function | Procedure (Randolph, 1990) | Assumption |
|---|---|---|
| `peg_to_reference_pressure` | 1: pressure at inlet BDC equals the intake manifold absolute pressure (Randolph averaged IBDC and ±1°, `window_deg=1`) | untuned intake or low speed |
| `peg_to_mean_pressure` | 2: mean pressure over a window, such as the exhaust stroke, equals the exhaust back-pressure (Randolph: 40° after BDC to 40° before TDC) | untuned exhaust or low speed |
| `peg_polytropic(..., polytropic_exponent=n)` | 3: polytropic compression with a fixed exponent | polytropic compression, known $`n`$ |
| `peg_polytropic(..., polytropic_exponent=None)` | 4: polytropic compression, exponent estimated per cycle | polytropic compression |

For the polytropic methods, $`(p_j + \Delta p)\,V_j^{\,n} = C`$ over a window between inlet valve closing and the start of combustion makes the measured pressure linear in $`V^{-n}`$. The offset follows from least squares on the pressure residuals (da Silva et al., 2019, Eq. 5; Zhang & Shen, 2017, Eq. 4):

```math
p_j = -\Delta p + C\,V_j^{-n},
\qquad
\Delta p = \frac{p_2 V_2^{\,n} - p_1 V_1^{\,n}}{V_1^{\,n} - V_2^{\,n}} \ \text{(two samples)}
```

Residuals in pressure match additive measurement noise. A fit of $`p V^n`$ against $`V^n`$ weights the noise by $`V^n`$. With 15 samples between 91° and 49° BTDC and 2 kPa noise, that fit scatters the offset by 1.96 kPa against 1.69 kPa for the pressure residuals.

**Choosing the exponent.** A fixed exponent is only as good as its value, so Combusta gives no default. Randolph reports 1.25–1.35 as the usual range, quoting Hohenberg and Killmann's 1.32 for homogeneous-charge and 1.27 for diesel engines. da Silva et al. (2019) found 1.31–1.33 on a diesel engine. How strongly the pegged level depends on $`n`$ can be seen on a manufactured hydrogen cycle at $`\lambda = 2`$ (adiabatic compression from 1 bar):

- $`n = 1.39`$, close to $`\gamma`$ of the charge, gives zero offset;
- $`n = 1.36`$ shifts the level by 7 kPa (7 % of the intake pressure);
- $`n = 1.33`$ shifts it by 14.5 kPa (15 %).

**Variable exponent.** With `polytropic_exponent=None`, the exponent and the offset are estimated together by nonlinear least squares (Zhang & Shen, 2017, Eq. 12). The offset and $`C`$ are linear for a given $`n`$, so only $`n`$ is searched. Randolph found this variant "considerably worse", and da Silva et al. report its sensitivity to noise. In the manufactured test with 1.5 kPa noise, it scatters the offset 4.4 times more than the true fixed exponent. The estimated exponents are returned for checking.

**Practical guidance.** On his engine, Randolph found IBDC pegging best. For tuned manifolds, where intake or exhaust pressure waves make the reference wrong, he recommends the fixed-exponent polytropic method. In da Silva et al.'s diesel engine, the least-squares method scattered least and the fixed-point method most. Randolph concludes that the choice of procedure matters less than thermal shock of the transducer. Simultaneous correction of TDC and pressure offsets from heat-release integrals (Žvar Baškovič et al., 2017) needs a heat-transfer model and is not implemented.

For each metric with $`N`$ finite cycle values $`x_i`$, the statistics are:

- the mean $`\bar x`$ and the sample standard deviation $`s`$;
- $`\mathrm{COV} = s/\bar x`$ and the lowest normalized value $`\mathrm{LNV} = \min_i x_i/\bar x`$, both for IMEP;
- the 5th, 50th, and 95th percentiles;
- the Type A standard uncertainty of the mean, $`s/\sqrt N`$ (JCGM 100:2008, Sec. 4.2), which assumes independent cycles;
- the lag-1 autocorrelation as a check of that assumption:

```math
r_1 = \frac{\sum_{i=1}^{N-1} (x_i - \bar x)(x_{i+1} - \bar x)}{\sum_{i=1}^{N} (x_i - \bar x)^2}
```

A clearly positive $`r_1`$, for example from residual gas linking consecutive cycles, means that $`s/\sqrt N`$ is too small. How many cycles are enough depends on the engine and the metric. da Silva et al. (2019) needed 250–700 cycles for the COV of IMEP of a diesel engine, taking it as stable once it stayed within 3 % of its 1000-cycle value. `cov_convergence` applies that criterion to the recorded cycles. It shows whether the record has settled relative to itself, not whether it is long enough in absolute terms. `CycleStatistics.standard_uncertainty(u_B)` combines the Type A value with a Type B part such as the pressure-measurement uncertainty of Section 8, giving $`u_D`$ for a validation.

For independent cycles, $`r_1`$ of a long recording is approximately normal with standard deviation $`1/\sqrt N`$; reports warn above $`2/\sqrt N`$.

The metrics of the ensemble-averaged pressure trace are reported as well. Gross IMEP is linear in pressure, so the mean cycle has the mean IMEP; nonlinear metrics such as the peak pressure and the burn angles differ. ISFC and specific emissions need care: the fuel of $`N`$ cycles divided by their work is the value of the mean cycle, while the mean of the single-cycle ratios is larger and grows without limit when a cycle does almost no work. In a manufactured set of 120 cycles with one misfire, the mean of the ratios was 92.9 g/kWh and the ISFC of the set 59.6 g/kWh.

A validation (Section 8) takes $`D`$, $`s`$, and $`n`$ from the recorded cycles: $`D`$ is the mean of the single-cycle values, to which $`s/\sqrt n`$ belongs. ISFC and specific emissions follow from the mean work, with the relative scatter of the IMEP.

A cycle can be classified by its gross heat release relative to the median cycle: misfire below one threshold, partial burn below another. Definitions in the literature differ, so both thresholds are required arguments without defaults.

## Verification

Verification checks that the equations are implemented correctly; it says nothing about how well the models represent a real engine (that is validation). Each check compares the code against a closed-form solution, a conservation law, or independently published data, never against output of the code itself.

| Test module | What is checked | Reference |
| :--- | :--- | :--- |
| `test_01_io_and_constants` | Unit detection and conversion of Forte-style headers; physical-bounds guards; standard atmosphere across the tropopause | ISO 2533 |
| `test_02_signal_and_thermo` | Zero apparent heat release on a polytropic trace; CA50 preserved by zero-phase filtering under noise; fourth-order derivative accuracy; analytic $`dV/d\theta`$; energy closure of a forward-ODE/inverse heat-release round trip | Closed form |
| `test_03_spray_correlations` | $`\rho_g^{-1/4}`$ density scaling; continuity at breakup; Newton residual of the Naber-Siebers inversion; error norms | Closed form |
| `test_04_vv_gci` | Exact recovery of $`p = 2`$ and $`\phi_\mathrm{ext}`$ for $`\phi = 10 + 2h^2`$; unequal refinement ratios; oscillatory and divergent triplets | Celik et al. (2008) |
| `test_05_plotting_and_pipeline` | Figure export without global state, with the stated resolution; the altitude example runs as a script and prints the numbers of the [table below](#example-synthetic-altitude-sweep); the committed example cases match their generator | This README; generator scripts |
| `test_06_ignition_kinetics` | Livengood-Wu root for constant and exponential delay histories; Hardenberg-Hase hand calculation that distinguishes the published product form | Heywood (2018), Eq. 10.37 |
| `test_07_exergy_second_law` | Zero exergy at the dead state and non-negativity without clipping; zero destruction for a reversible cycle; Gouy-Stodola closure on a First-Law-consistent cycle and detection of an inconsistent one | Kotas (1995) |
| `test_08_fuels_and_case` | $`c_p`$(298 K) and enthalpies of formation of H<sub>2</sub>, H<sub>2</sub>O, CH<sub>4</sub>, CO<sub>2</sub>; stoichiometric A/F of H<sub>2</sub>, CH<sub>4</sub>, iso-octane, n-dodecane; 29.5 % H<sub>2</sub> in stoichiometric H<sub>2</sub>-air; element conservation; recovery of a manufactured heat release with $`x_b`$-dependent $`\gamma`$ | NIST-JANAF, ATcT, Heywood (2018) App. D |
| `test_09_case_comparison` | Gross indicated efficiency equal to the Otto efficiency $`1 - r_c^{1-\gamma}`$ for near-instantaneous combustion; analytical Wiebe CA10/50/90; zero work of a reversible motored cycle; GCI bound on a power law | Heywood (2018), Eq. 5.31 |
| `test_10_emissions_and_validation` | Exhaust mass equals fuel plus air mass; NIST molar masses; wet/dry conversion; combustion efficiency; Type A/B uncertainty; exactness of central differences for quadratic responses | NIST, JCGM 100:2008 |
| `test_11_review_fixes` | Formal-order cap of the GCI; divergence warning; published Hardenberg-Hase form; unclipped thermomechanical exergy | Roache (1998) |
| `test_12_data_intake` | A manufactured hydrogen cycle written as a Forte-style file (MPa, cm<sup>3</sup>, negative heat-loss sign) and as a bench table (bar, no volume or temperature) gives the same metrics and its exact heat release (relative error < 2·10<sup>-4</sup>); composition-dependent temperature reconstruction; column mapping, case-file validation, report, and command line | Manufactured solution (Roache, 1998) |
| `test_13_matched_comparison` | Exact vertex of a parabola; delta-method vertex uncertainty against a 4000-sample Monte Carlo experiment; PCHIP reproduces sweep members and linear data; two manufactured sweeps with the same burn law but a 2 deg longer ignition delay agree at matched CA50 (IMEP and efficiency within 0.1 %) and shift MBT timing by 2 deg; the MBT-timing uncertainty propagated through the PCHIP slope matches the sampling variance of a metric interpolated at the fitted MBT (3000-sample Monte Carlo), with the Student factor 4.30 for five fit points | JCGM 100:2008; Fritsch & Carlson (1980) |
| `test_14_prechamber` | Critical pressure ratio 0.5283 and choked flow function 0.6847 (γ = 1.4); continuity at the critical ratio; isentropic blowdown of a rigid zone; a manufactured two-volume cycle inverted from zone masses, zone temperatures, and the orifice model recovers both heat releases (pre-chamber within 0.1 %, main chamber within 0.01 %) and the discharge coefficient (0.700); case file, report, and command line | Heywood (2018) App. C; manufactured solution |
| `test_15_measurement_uncertainty` | Pegging offset leaves BDC-to-BDC IMEP unchanged and shifts peak pressure by the offset; gain scales IMEP and peak pressure exactly; TDC phasing shifts the angle of peak pressure by the error; IMEP sensitivity to phasing equals the integral of dP/dθ·dV/dθ; Monte Carlo standard deviation within 3 standard errors of linear propagation (M = 1000) | JCGM 100:2008, JCGM 101:2008 |
| `test_16_forte_real_data` | Forte header layout (in-cylinder volume and mass, headers mapped with their unit); crank angle measured from TDC with a pin offset (minimum volume at 0°, compression ratio and swept volume preserved, BDC position); `engine_summary.csv` reader with burn angles mapped to deg ATDC; composition-change factor equal to 1 for gases differing only in formation enthalpy; heat release of an energy-conserving forward model integrated in temperature recovered to 0.02 % for hydrogen and methane, against a classical bias of −8.8 % and +1.1 % | Heywood (2018), Ch. 2 and 9 |
| `test_17_forte_validation` | Runs only with `COMBUSTA_FORTE_DATA` pointing to Forte run directories: gross IMEP, peak pressure, and integrated wall heat loss from `thermo.csv` agree with the solver's `engine_summary.csv` (0.5 %, 0.01 %, 1 %); burn angles ordered and in deg ATDC | Solver output (not distributed) |
| `test_18_variable_profile_jet` | Variable-profile jet: $`\beta`$ equals the momentum shape factor of the radial profile (quadrature); the area average of the local volume fraction equals the closed-form mean (Eq. A8); Eq. A6 equals the dimensionless Eq. A7; pure fuel at the nozzle for a uniform profile; $`O(1/x)`$ far-field decay; penetration equals the quadrature of the penetration-rate equation B2 and reduces to Naber–Siebers for $`\beta = 1`$ | Pickett et al. (2011) |
| `test_19_liquid_length` | Siebers liquid length: Eq. 17 from the mass and momentum balances; $`b = 0.25`$ inverts Eq. 17; $`\tilde L`$ over the $`B`$ range described by Heywood (2018); Eq. 18b and linear scaling with orifice diameter; spreading-angle fit (A2); both sides of Eq. 8 agree at the solved $`T_s`$; liquid length falls with ambient temperature and density and rises with lower fuel volatility, as Siebers reports (synthetic fuel properties) | Siebers (1999) |
| `test_20_thermal_shock` | Thermal-shock correlations: hand calculations of Rai et al. (1999) Eq. 2 and Lee et al. (2005) Eq. 3; the Kistler 6125A correction is one third of the 6123 correction, as Rai et al. state; the speed polynomial reproduces their per-speed regressions (Fig. 18) within 0.07 bar; the correction and the rectangular residual reach exactly the gross-work metrics, and the Monte Carlo standard deviation of the residual matches $`(r_\mathrm{high} - r_\mathrm{low})/\sqrt{12}`$ | Rai et al. (1999), Lee et al. (2005), JCGM 100:2008 |
| `test_21_least_squares_uncertainty` | Least-squares fits against `numpy.polyfit` with and without weights and standard deviations against their definitions (Appendix B); exact power laws recover $`\phi_0`$, $`\alpha`$, and $`p`$ in any length unit; estimator selection for $`p`$ in range, above 2, below 0.5, and for divergent data (Appendix A); without scatter the uncertainty equals the GCI of `compute_gci`; Eqs. 20 and 21; for second-order series with scatter, $`\phi_1 \pm U_\phi`$ covers the exact solution in at least 95 % of 300 samples | Eça & Hoekstra (2014) |
| `test_22_space_time_uncertainty` | Manufactured solution $`f = \tilde f + g_x h^2 + g_t \Delta t`$: a grid study at fixed time step recovers $`p = 2`$ and extrapolates to $`\tilde f + g_t \Delta t`$, a time-step study recovers $`q = 1`$ (GCI and least squares); three solutions give both error terms and $`\tilde f`$ exactly; $`r_t = r_x^{p/q}`$ reproduces Table 5.3 of Oberkampf & Roy and reduces both terms equally; the linear sum is never below the root-sum-square | Oberkampf & Roy (2010), Roy (2005) |
| `test_23_unsteady_numerical_errors` | The fit of Eq. 4 recovers $`\phi_0`$, both error constants, and both orders (also off the scan grid) from runs on arbitrary grids and time steps, exactly with five runs and with three when the orders are fixed; runs that do not separate space and time are rejected; the errors of independent grid and time studies add up to the error of the shared run (Eq. 10); the iterative error of Eq. 3 is recovered for both forms of $`H`$; two-solution error terms carry $`F_s = 3`$ | Eça et al. (2019), Roache (2009) |
| `test_24_emissions_ppm` | Round trip ppm → mass → ppm on wet and dry basis for hydrogen and iso-octane; dry basis gives $`(1 - x_\mathrm{H_2O})`$ times the wet mass; an `[emissions_ppm]` case table gives the same masses, emission indices, and specific emissions as the direct conversion and a mass input; the report shows each source unit; invalid tables are rejected | Closed form |
| `test_25_prechamber_composition` | A manufactured two-volume hydrogen cycle with burned/unburned composition and burned gas in the jet conserves mass and absolute energy, and its burned mass times $`\Delta h_c`$ equals the prescribed heat release; the frozen-composition analysis is biased by more than 3 % (main chamber), the composition analysis recovers both heat releases (within 0.02 % from masses or temperatures, 0.2 % with the orifice model), the burned fractions, and CA50; the main chamber is not credited with jet burned gas before its own ignition; case-file report | Manufactured solution; First Law |
| `test_26_thesis_output` | PDF and SVG figures have the right file signature and are byte-identical when written twice; the Markdown report embeds SVG and links PDF; the LaTeX table has one row per metric and one column per case, the values, differences, and markers of the Markdown table, escaped case names and symbols, exponents in $`\times 10^{n}`$ form, and a caption that explains the markers and flags synthetic data; `table.tex` of the comparison and matched reports; `--figure-format` on the command line | File formats; table contents |
| `test_27_tutorial` | Every `python` and `combusta` block of `docs/tutorial.md` runs in order in an empty directory and writes the reports it describes; the attached grid uncertainty reaches the comparison table; matching CA50 reduces the peak-pressure difference as the text states; the MBT report includes the timing contribution; wildcard patterns are expanded in sorted order and a pattern without a match is an error | Tutorial; command line |
| `test_28_integrator_robustness` | The manufactured pre-chamber cycles need fewer than 10⁵ right-hand-side evaluations and agree to 1e-7 when the initial pressure changes by ±1e-12 (the orifice flow is not Lipschitz at equal pressures; LSODA needed 2.5·10⁶ evaluations) | Integrator robustness |
| `test_29_docs_site` | Every module of `combusta` has an API reference entry and every reference page is in the navigation; the README formulation converts to MathJax syntax completely (inline and display math, links into `docs/`, section links) | Documentation |
| `test_30_multicycle` | Known pegging offsets recovered from the inlet-BDC pressure and from a window mean; offsets of an exactly polytropic compression recovered by the least-squares and two-point fits, and the exponents and offsets of cycles with different exponents by the variable-exponent fit; under additive pressure noise the pressure-residual fit scatters less than a fit of $`pV^n`$, and the variable exponent scatters the offset more than a fixed one; the pegged level depends on the exponent; the CA50 of manufactured cycles with normally distributed start of combustion matches the closed-form Wiebe value per cycle (0.05°) and in mean and standard deviation; the mean cycle has the mean gross IMEP; COV, LNV, percentiles, Type A uncertainty, and the COV convergence follow their definitions; lag-1 autocorrelation of AR(1) sequences (ρ = 0.6 and 0); misfires and a partial burn found at their known positions | Randolph (1990); da Silva et al. (2019); Zhang & Shen (2017); manufactured cycles |
| `test_31_packaging` | One version in `pyproject.toml`, `combusta.__version__`, `CITATION.cff`, the README, and the changelog; the PyPI description uses absolute links and no GitHub-only math, and its Python quick start runs | Packaging |
| `test_32_silent_failures` | Manufactured cycles with pin offsets up to 5 mm return their heat release; the example cases release their fuel energy within 0.1 %; written case files keep geometry, scalars, and emissions; scalars cannot replace computed metrics; misspelled uncertainty keys and unknown fuel names are rejected; missing wall heat loss, a non-closing exergy balance, and the orifice-model sensitivity are reported; the plotted GCI curve passes through the fine and medium solutions | Manufactured cycles; closed form |
| `test_33_wall_heat_transfer` | Loss rates of both correlations against the written-out formulas; manufactured hydrogen and methane cycles that lose heat by the same correlation (separate plain-float code) return their heat release within 0.03 % and their wall loss within 0.1 %, with and without a temperature trace, per cycle of a multi-cycle trace, and from a case file; a traced loss takes precedence; invalid settings are rejected; uncalibrated constants are reported | Woschni (1967), Hohenberg (1979); manufactured cycles |
| `test_34_pressure_offset` | Offsets from −5 to +20 kPa added to a manufactured two-volume cycle are recovered within 20 Pa and the discharge coefficient within 3 %, independent of the declared one; the stated uncertainty matches the scatter of 150 noisy samples; the corrected analysis returns both heat releases (3 % and 0.5 %); unsuitable windows and swapped traces are rejected; report, case-file keys, and command line | Manufactured cycle |
| `test_35_tables_and_units` | Every unit token against its exact definition; molar masses and heating values against NIST molar masses and enthalpies of formation; display values of every metric against its unit; IMEP of a rectangular diagram; the standard error of a Monte Carlo standard deviation | BIPM SI brochure; NIST Chemistry WebBook; closed form |
| `test_36_closed_form_details` | Jet start and end at the zero crossings of a cosine pressure difference; apparent heat release equal to gross minus wall loss; pegging window centred on its reference angle; default swept volume of the Woschni model; expanded uncertainty in the validation summary; speed of sound at sea level and 11 km; standard entropies of the gases and their continuity at 1000 K | Closed form; ISO 2533; NIST-JANAF |
| `test_37_reacting_exergy` | Reaction exergy of a hydrogen charge from the Gibbs energy of formation of water vapour; mixture entropies equal the species sums; the balance closes within 0.02 % on manufactured hydrogen and methane cycles at five mixtures and two altitudes; the exergy destruction equals $`T_0`$ times the entropy generated between the end states; adiabatic combustion at constant volume; reduction to the equations for constant composition; liquid fuels and inconsistent heat release are rejected or reported | NIST-JANAF; closed form; manufactured cycles |
| `test_38_measurement_in_comparison` | Gain and pegging errors in the difference of two cases, independent and shared, against their closed forms; quadrature with the numerical part; no significance between identical cases; a shared TDC error against a Monte Carlo experiment on the difference; noise is never shared; thermal-shock residual in every metric of the gross work; report, CSV file, and command line | JCGM 100:2008; closed form |
| `test_39_validate_cases` | A manufactured simulation with a model error of 3 % against an experiment with known gain, pegging, scatter, and numerical uncertainties: $`E`$, every part of $`u_\mathrm{val}`$, and the verdict against their closed forms; in 400 random experiments $`E`$ scatters with $`u_\mathrm{val}`$ and the interval contains the model error as often as a normal distribution predicts; noise is not counted twice; the thermal-shock correction enters $`D`$; every missing part is named; swapped cases and differing operating points are rejected or reported; case-file table, report, CSV file, and command line | ASME V&V 20; JCGM 100:2008; closed form |
| `test_40_multicycle_files` | Manufactured cycles with known offsets, written with one column per cycle and with a cycle-number column, are pegged and give the statistics of the arrays they came from; every pegging method of a case file against its function; header names, units, incomplete cycles, and missing pegging; misfire and partial-burn numbers; a drift in the recording is reported; $`D`$ and $`s/\sqrt n`$ of a validation against their closed forms, with ISFC from the mean work; report, CSV files, figure, and command line | Manufactured cycles; closed form |
| `test_41_shared_table_reader` | The readers of comma-separated and ECN tables, which share one implementation, keep the error messages of 0.5.0; delimiters, comments, and unit rows of ECN files; an empty cell in the first row and a repeated header no longer drop data; removed names | Closed form |
| `test_42_full_cycle_traces` | A manufactured closed cycle extended by its gas exchange keeps every combustion result, and the net IMEP gains the known pumping work; readings after the exhaust valve opens have no influence when valve timings are given; pressure oscillations do not hide the combustion, and noisy motored cycles have no burn angles | Manufactured cycles; closed form |
| `test_43_measured_engine_data` | Excerpts of three measured engines against their published evaluations: gross and net IMEP, angle of peak pressure, CA10 and CA50 of a hydrogen engine; net IMEP of single cycles, COV, and motored cycles of an optical engine; pressure-rise rate and detection of combustion with strong oscillations in a dual-fuel engine | Golc et al. (2026); Lisboa (2026); De Simio (2019) |
| `test_44_cfr_engine_data` | Excerpts of a CFR engine: gross IMEP of single cycles from a transducer signal without a reference; the end error of the published net IMEP; combustion recognized although the energy balance does not close; peak position of single motored cycles; vertex of closed-form peaks with and without noise | Lucas (2024); closed form |
| `test_45_energy_balance` | Energy balance of two measured engines, net efficiency, and λ from the flows; orifice model against the measured pressure difference of a pre-chamber; loss angle of a simulated motored cycle against a capacitive TDC sensor; peak heat flux against an independent evaluation; energy residual of cylinder averages with a known loss | Burkardt et al. (2024, 2025); Kiouranakis et al. (2026); Pipitone & Beccari (2007); Broekaert (2018); closed form |
| `test_46_converge_reader` | CONVERGE cylinder averages: excerpt of a published hydrogen-engine run with two cycles; a manufactured cycle in the same layout returns its values and metrics; runs over time, damaged files, and missing cycle selections are refused | Bertrand (2026), MIT licence; closed form |

At the time of writing, 799 tests pass on Python 3.11 to 3.14 (one further module runs only on local ANSYS Forte output, see below), the package type-checks cleanly with pyrefly, and the tests execute about 93 % of the lines of `combusta` (measured with `pytest-cov`; the Python 3.12 job publishes the figure in its summary). Line coverage does not show whether a wrong number would be noticed. In December 2026, 190 random small errors (a constant changed by 2 %, or an operator swapped) were put into the numerical modules one at a time. After the gaps they revealed were closed, the tests detect 181 of them; the other nine change only tolerances, limits, or nothing.

## Example: synthetic altitude sweep

> [!WARNING]
> **Synthetic data.** The example below is generated entirely from textbook models; it contains no engine, CFD, or test data, and the engine parameters are illustrative assumptions rather than data of any specific engine. It demonstrates the workflow and the figures, not engineering results.

`python examples/altitude_sweep_demo.py` runs a single-cylinder aero-diesel at 0 ft, 15,000 ft, and 30,000 ft ($`B = 85`$ mm, $`S = 90`$ mm, $`l = 155`$ mm, $`r_c = 16.5`$, 2400 rpm, Jet A-1). The model chain is:

1. ISO 2533 ambient state; a two-stage turbocharger holds 243 kPa manifold pressure up to a maximum overall pressure ratio of 5.5 (critical altitude of about 21,000 ft), followed by charge-air cooling.
2. Motored compression with NASA dry-air properties and Woschni heat transfer.
3. Start of combustion from the Livengood-Wu integral of the Assanis et al. (2003) delay on the motored state, from injection at −8° ATDC.
4. Fired cycle with a Wiebe heat release starting at the predicted SOC; 3.5 kPa synthetic transducer noise removed with a zero-phase filter.
5. Inverse analysis of the filtered trace, spray tip penetration at the in-cylinder density at injection, and the exergy budget with the altitude dead state.

| Altitude | $`P_\mathrm{amb}`$ [kPa] | $`P_\mathrm{IVC}`$ [kPa] | $`\rho_\mathrm{SOI}`$ [kg/m³] | Ignition delay [deg / ms] | SOC [deg ATDC] | $`P_\mathrm{max}`$ [MPa] | IMEP<sub>net</sub> [bar] | CA50 [deg ATDC] | $`\eta_{II}`$ [%] |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sea level | 101.3 | 243.2 | 39.1 | 5.1 / 0.35 | −2.93 | 11.39 | 10.70 | 15.66 | 48.4 |
| 15,000 ft | 57.2 | 243.2 | 41.1 | 5.6 / 0.39 | −2.44 | 11.51 | 10.79 | 16.14 | 48.9 |
| 30,000 ft | 30.1 | 165.5 | 30.6 | 8.9 / 0.62 | +0.90 | 7.99 | 10.58 | 19.49 | 47.9 |

Up to the critical altitude the turbocharger keeps the manifold pressure, and the colder charge air at 15,000 ft slightly raises the in-cylinder density. Above it, the lower charge density and temperature lengthen the ignition delay and retard combustion. The exergy closure error (Section 12) is below 0.01 % in all three cases.

| First-Law cycle diagnostics | Logarithmic P-V diagram |
| :---: | :---: |
| ![Cycle diagnostics](assets/thermo_diagnostics.png) | ![Log P-V diagram](assets/pv_log_diagram.png) |
| **Spray tip penetration** | **GCI procedure (manufactured triplet)** |
| ![Spray tip penetration](assets/altitude_spray_comparison.png) | ![GCI](assets/gci_convergence.png) |

Within 0.85 ms after injection the Hiroyasu-Arai tip does not reach the 38 mm bowl wall at any altitude, while the Naber-Siebers tip reaches it after roughly 0.73–0.85 ms; the two correlations differ in this regime, and neither predicts liquid wall wetting. The GCI figure applies the procedure to a manufactured second-order triplet to illustrate the method; it is not a mesh study.

## Assumptions and limitations

- **Single-zone thermodynamics.** Heat release treats the charge as one ideal-gas zone with uniform temperature; crevice flows, blow-by, and stratification are not modeled.
- **Composition.** Burned gas is complete combustion without dissociation, which is adequate below about 2200 K. Rich hydrocarbon products are not supported.
- **Direct injection.** The charge is a closed system of constant mass. The mass and enthalpy of fuel injected during the cycle are not part of the balance.
- **Heat transfer.** Without a wall heat-loss trace or a chosen correlation the loss is taken as zero, so the gross heat release is too low by the actual loss; reports say so. The Woschni and Hohenberg correlations carry their original constants and must be calibrated for a specific engine ([Section 4](#4-wall-heat-transfer)). They are not used by the pre-chamber analysis.
- **Ignition.** The delay correlations were fitted to diesel engines; applying them to kerosene through cetane-number scaling is a heuristic. The Livengood-Wu integral is exact only for homogeneous mixtures.
- **Spray.** Tip-penetration correlations do not predict liquid wall wetting (Section 13).
- **Knock.** MAPO and ringing intensity need a local pressure signal; spatially averaged CFD pressure removes the acoustic modes.
- **GCI with adaptive meshing.** Adaptive mesh refinement is not a systematic refinement, and both the GCI and the least-squares procedure assume geometrically similar grids characterized by one cell size. The least-squares procedure tolerates the resulting scatter but cannot remove a lack of similarity; uncertainties from cell counts of AMR runs should be interpreted with care. A time-step study needs an explicitly controlled time step; with CFL-limited adaptive time stepping (as in ANSYS Forte), scaling the CFL limits is not by itself a systematic refinement. Roache (2009, Sec. 8.11) instead repeats the run with the stored adaptive time-step sequence scaled by a factor, which requires a solver that accepts a prescribed time-step history.
- **Exergy.** For premixed gaseous fuels, `compute_reacting_exergy_rates` follows the change of composition ([Section 12](#12-second-law-analysis)). `compute_exergy_rates` uses one gas of constant composition and is the only choice for liquid fuels, whose vapour properties are not in the species data. On manufactured cycles it left 2.7–5 % of the fuel exergy open with the dry-air default and 0.1–1.6 % with the burned gas; the budget warns above 1 %.
- **Multi-cycle analysis.** The Type A uncertainty of a cycle mean assumes independent cycles (check $`r_1`$); polytropic pegging is only as good as the exponent given; misfire and partial-burn thresholds must be chosen by the user. Wall heat loss comes from a correlation or is taken as zero. Combustion is recognized by heuristics on the heat release and on the ratio of expansion to compression work, checked on 19 109 measured cycles. The reader needs one crank-angle grid for all cycles and rejects recordings with incomplete cycles. Formats of indicating systems other than plain tables are not read.
- **Pre-chamber.** Each volume is one zone of uniform state; burned/unburned composition assumes one charge for both volumes (no separately fuelled pre-chamber) and counts residual gas as unburned charge; the orifice flow is quasi-steady with a constant discharge coefficient; the main-chamber trace must exclude the pre-chamber volume. Without exported zone temperatures or masses, the mass exchange follows the small pressure difference across the orifices and is very sensitive to an offset between the two pressure traces ([Section 10](#10-pre-chamber-two-volume-analysis)); large offsets make the integration fail. Give a compression window to estimate and remove the offset. The main-chamber heat release is hardly affected.
- **Matched comparison.** MBT is defined on gross IMEP, assuming friction and pumping work independent of spark timing; the MBT-timing uncertainty is propagated to first order, which assumes a smooth metric near MBT; targets outside a sweep are rejected.
- **Measurement uncertainty.** Encoder resolution and geometry errors are not modeled. Thermal shock is covered for gross-work metrics only, by correlations calibrated on one spark-ignition engine; the Monte Carlo trial count is too small for coverage intervals. Matched comparisons do not include measurement errors, and `compare` propagates noise without a filter.
- **Measured data.** The comparison with [seven measured engines](https://alpztel.github.io/combusta/validation/) covers IMEP, its scatter, burn angles, pressure-rise rates, the flow into a pre-chamber, and the energy balance of two engines. The heat release inside a pre-chamber has not been tested on measurements. The Woschni and Hohenberg correlations miss measured motored heat fluxes by up to a factor of two. The TDC check was tested for its scatter; its expected loss angle was compared with published values.
- **Validation.** `combusta validate` compares cycle metrics, not traces. It does not evaluate the uncertainty of the simulation inputs, and assumes independent cycles. If the case file holds an averaged trace instead of the recorded cycles, $`D`$ is evaluated from it, and peak pressure and burn angles differ from the means of the single cycles.
- **Readers.** The ANSYS Forte readers were checked on four closed-cycle runs of one engine and one solver version. Other headers are mapped in the case file (`[trace.columns]`), and the sign of the wall heat-loss column should be checked for every new source (`wall_heat_loss_sign`); see the [CFD output checklist](docs/forte-output-checklist.md).

## Roadmap

The next version is **v0.6.0**. It connects models that exist in the library to the case-file and command-line workflow and closes the gaps that can bias a result. The [roadmap page](https://alpztel.github.io/combusta/roadmap/) gives the reasons and the scope; the [milestone](https://github.com/alpztel/combusta/milestone/2) and the [tracking issue](https://github.com/alpztel/combusta/issues/58) show the state.

| Area | Planned work |
| :--- | :--- |
| Models that can bias a result | Wall heat loss from Woschni or Hohenberg in case files and multi-cycle analysis ([#48](https://github.com/alpztel/combusta/issues/48), done); pre-chamber pressure referencing ([#49](https://github.com/alpztel/combusta/issues/49), done); exergy budget with burned gas ([#50](https://github.com/alpztel/combusta/issues/50), done) |
| Uncertainty and multi-cycle workflow | Measurement uncertainty in comparisons ([#51](https://github.com/alpztel/combusta/issues/51), done); ASME V&V 20 from the command line ([#52](https://github.com/alpztel/combusta/issues/52), done); multi-cycle files and command ([#53](https://github.com/alpztel/combusta/issues/53), done) |
| Real data | Validation against engine measurements ([#11](https://github.com/alpztel/combusta/issues/11), done); energy residual of the ANSYS Forte runs ([#54](https://github.com/alpztel/combusta/issues/54), range documented, cause open) |
| Maintenance | Deprecated names ([#55](https://github.com/alpztel/combusta/issues/55), done); shared parser code ([#56](https://github.com/alpztel/combusta/issues/56), done); CI requirements ([#57](https://github.com/alpztel/combusta/issues/57), done) |

## Development

```bash
pytest                 # full test suite
pytest -n auto --dist loadfile  # the same on all CPU cores (pytest-xdist)
pytest -m unit         # fast unit tests
pytest -m strict_audit # analytical audits
pyrefly check          # static type check
mkdocs serve           # documentation site at http://127.0.0.1:8000/combusta/ (pip install -e ".[docs]")
```

Continuous integration runs the type check and the test suite (which also runs the altitude example end to end) on Python 3.11, 3.12, 3.13, and 3.14 for every pull request and every push to `main`. Two more jobs test the oldest supported versions of the dependencies and Windows. The Python 3.12 job requires at least 90 % line coverage and writes the figures to its summary; unexpected warnings are errors. The documentation workflow builds the [documentation site](https://alpztel.github.io/combusta/) with warnings as errors and deploys it to GitHub Pages from `main`. CodeQL scans the code and Dependabot keeps dependencies current. Pull requests into `main` require the test jobs to pass. Releases are built, attested, and published to [PyPI](https://pypi.org/project/combusta/) by trusted publishing from the release workflow. See [CONTRIBUTING.md](CONTRIBUTING.md) for contribution guidelines, [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) for the code of conduct, [SECURITY.md](SECURITY.md) for reporting vulnerabilities, [ACCESSIBILITY.md](ACCESSIBILITY.md) for the accessibility of outputs and documentation, and [CHANGELOG.md](CHANGELOG.md) and the [releases page](https://github.com/alpztel/combusta/releases) for the version history.

## How to cite

Please cite Combusta through the metadata in [CITATION.cff](CITATION.cff) (GitHub's "Cite this repository" button) or:

```bibtex
@software{oztel_combusta,
  author  = {{\"O}ztel, Alperen},
  title   = {Combusta: Fuel-Agnostic Engine Combustion Analysis, Case Comparison, and Verification \& Validation Toolkit},
  year    = {2026},
  version = {0.5.0},
  url     = {https://github.com/alpztel/combusta},
  license = {MIT}
}
```

## License and third-party notices

### Combusta

Combusta is released under the [MIT License](LICENSE). Copyright © 2026 Alperen Öztel.

### Third-party software

Combusta depends on the following packages. They are installed separately and are not redistributed with Combusta; each remains under its own license.

| Package | Role | License |
| :--- | :--- | :--- |
| [NumPy](https://numpy.org) | Array computing | BSD-3-Clause (bundled components under 0BSD, MIT, Zlib, CC0-1.0) |
| [SciPy](https://scipy.org) | Integration, interpolation, root finding, signal processing | BSD-3-Clause |
| [pandas](https://pandas.pydata.org) | CSV parsing, tabular output | BSD-3-Clause |
| [Matplotlib](https://matplotlib.org) | Figures | Matplotlib License (PSF-based, BSD-compatible) |
| [pytest](https://pytest.org) | Test runner (development) | MIT |
| [pyrefly](https://pyrefly.org) | Static type checker (development) | MIT |
| [scipy-stubs](https://github.com/scipy/scipy-stubs) | Type stubs for SciPy (development) | BSD-3-Clause |

### Data and constants

- **NASA polynomial coefficients.** The 7-coefficient form follows NASA RP-1311 and NASA/TP-2002-211556, works of the United States Government. Coefficients for N<sub>2</sub>, O<sub>2</sub>, Ar, CO<sub>2</sub>, H<sub>2</sub>O, H<sub>2</sub>, and CH<sub>4</sub> are taken from the GRI-Mech 3.0 thermodynamic database (Smith et al.), which is distributed freely for research use with citation.
- **Reference data in tests.** NIST-JANAF, Active Thermochemical Tables, and NIST molar masses are used only as cited reference values in the test suite.
- **Atomic weights.** IUPAC conventional values (Wieser & Berglund, 2009).
- **Engine Combustion Network.** The ECN loader reads data that users obtain from the Sandia ECN website under the ECN's terms; no ECN data are included in this repository.

### Standards

ASME V&V 20, ISO 2533, ISO 8178, 40 CFR Part 1065, JCGM 100 (GUM), and JCGM 101 are cited for the methods they describe. Combusta implements published equations independently and reproduces no text from these documents. Use of Combusta does not by itself establish compliance with any standard.

### Trademarks and proprietary data

ANSYS and Forte are trademarks of their respective owner; Combusta is an independent project and is not affiliated with or endorsed by any software vendor or engine manufacturer. The repository contains no proprietary geometry, calibration, tutorial, or test-cell data.

## References

**Engine fundamentals and heat release**

1. Heywood, J. B. (2018). *Internal Combustion Engine Fundamentals* (2nd ed.). McGraw-Hill Education.
2. Gatowski, J. A., Balles, E. N., Chun, K. M., Nelson, F. E., Ekchian, J. A., & Heywood, J. B. (1984). Heat release analysis of engine pressure data. *SAE Technical Paper* 841359. https://doi.org/10.4271/841359
3. Brunt, M. F. J., Rai, H., & Emtage, A. L. (1998). The calculation of heat release energy from engine cylinder pressure data. *SAE Technical Paper* 981052. https://doi.org/10.4271/981052
4. Woschni, G. (1967). A universally applicable equation for the instantaneous heat transfer coefficient in the internal combustion engine. *SAE Technical Paper* 670931. https://doi.org/10.4271/670931
5. Hohenberg, G. F. (1979). Advanced approaches for heat transfer calculations. *SAE Technical Paper* 790825. https://doi.org/10.4271/790825
6. Pipitone, E., Beccari, A., & Beccari, S. (2008). Reliable TDC position determination: a comparison of different thermodynamic methods through experimental data and simulations. *SAE Technical Paper* 2008-36-0059. https://doi.org/10.4271/2008-36-0059
7. Eng, J. A. (2002). Characterization of pressure waves in HCCI combustion. *SAE Technical Paper* 2002-01-2859. https://doi.org/10.4271/2002-01-2859
8. Turns, S. R. (2012). *An Introduction to Combustion: Concepts and Applications* (3rd ed.). McGraw-Hill.
9. Toulson, E., Schock, H., & Attard, W. (2010). A review of pre-chamber initiated jet ignition combustion systems. *SAE Technical Paper* 2010-01-2263. https://doi.org/10.4271/2010-01-2263
10. Brunt, M. F. J., & Emtage, A. L. (1996). Evaluation of IMEP routines and analysis errors. *SAE Technical Paper* 960609. https://doi.org/10.4271/960609
11. Randolph, A. L. (1990). Methods of processing cylinder-pressure transducer signals to maximize data accuracy. *SAE Technical Paper* 900170. https://doi.org/10.4271/900170
12. Rai, H. S., Brunt, M. F. J., & Loader, C. P. (1999). Quantification and reduction of IMEP errors resulting from pressure transducer thermal shock in an S.I. engine. *SAE Technical Paper* 1999-01-1329. https://doi.org/10.4271/1999-01-1329
13. Lee, S., Bae, C., Prucka, R., Fernandes, G., Filipi, Z. S., & Assanis, D. N. (2005). Quantification of thermal shock in a piezoelectric pressure transducer. *SAE Technical Paper* 2005-01-2092. https://doi.org/10.4271/2005-01-2092
14. da Silva, M. J., de Oliveira, A., & Sodré, J. R. (2019). Analysis of processing methods for combustion pressure measurement in a diesel engine. *Journal of the Brazilian Society of Mechanical Sciences and Engineering*, 41, 282. https://doi.org/10.1007/s40430-019-1785-9
15. Zhang, Y., & Shen, T. (2017). In-cylinder pressure pegging algorithm based on cyclic polytropic coefficient learning. *International Journal of Automotive Engineering*, 8(2), 79–86. https://doi.org/10.20485/jsaeijae.8.2_79
16. Žvar Baškovič, U., Vihar, R., Mele, I., & Katrašnik, T. (2017). A new method for simultaneous determination of the TDC offset and the pressure offset in fired cylinders of an internal combustion engine. *Energies*, 10(1), 143. https://doi.org/10.3390/en10010143

**Thermochemical data**

17. Gordon, S., & McBride, B. J. (1994). *Computer Program for Calculation of Complex Chemical Equilibrium Compositions and Applications. I. Analysis*. NASA Reference Publication 1311.
18. McBride, B. J., Zehe, M. J., & Gordon, S. (2002). *NASA Glenn Coefficients for Calculating Thermodynamic Properties of Individual Species*. NASA/TP-2002-211556.
19. Smith, G. P., Golden, D. M., Frenklach, M., Moriarty, N. W., Eiteneer, B., Goldenberg, M., Bowman, C. T., Hanson, R. K., Song, S., Gardiner, W. C., Lissianski, V. V., & Qin, Z. *GRI-Mech 3.0*. http://combustion.berkeley.edu/gri-mech/
20. Chase, M. W. (1998). *NIST-JANAF Thermochemical Tables* (4th ed.). Journal of Physical and Chemical Reference Data, Monograph 9.
21. Ruscic, B., & Bross, D. H. *Active Thermochemical Tables (ATcT)*. Argonne National Laboratory. https://atct.anl.gov
22. Wieser, M. E., & Berglund, M. (2009). Atomic weights of the elements 2007 (IUPAC Technical Report). *Pure and Applied Chemistry*, 81(11), 2131–2156.

**Auto-ignition**

23. Wolfer, H. H. (1938). Der Zündverzug im Dieselmotor. *VDI-Forschungsheft* 392.
24. Livengood, J. C., & Wu, P. C. (1955). Correlation of autoignition phenomena in internal combustion engines and rapid compression machines. *Fifth Symposium (International) on Combustion*, 347–356. https://doi.org/10.1016/S0082-0784(55)80047-1
25. Hardenberg, H. O., & Hase, F. W. (1979). An empirical formula for computing the pressure rise delay of a fuel from its cetane number and from the relevant parameters of direct-injection diesel engines. *SAE Technical Paper* 790493. https://doi.org/10.4271/790493
26. Assanis, D. N., Filipi, Z. S., Fiveland, S. B., & Syrimis, M. (2003). A predictive ignition delay correlation under steady-state and transient operation of a direct injection diesel engine. *Journal of Engineering for Gas Turbines and Power*, 125(2), 450–457. https://doi.org/10.1115/1.1563238

**Fuel sprays**

27. Hiroyasu, H., & Arai, M. (1990). Structures of fuel sprays in diesel engines. *SAE Technical Paper* 900475. https://doi.org/10.4271/900475
28. Naber, J. D., & Siebers, D. L. (1996). Effects of gas density and vaporization on penetration and dispersion of diesel sprays. *SAE Technical Paper* 960034. https://doi.org/10.4271/960034
29. Siebers, D. L. (1999). Scaling liquid-phase fuel penetration in diesel sprays based on mixing-limited vaporization. *SAE Technical Paper* 1999-01-0528. https://doi.org/10.4271/1999-01-0528
30. Pickett, L. M., Manin, J., Genzale, C. L., Siebers, D. L., Musculus, M. P. B., & Idicheria, C. A. (2011). Relationship between diesel fuel spray vapor penetration/dispersion and local fuel mixture fraction. *SAE International Journal of Engines*, 4(1), 764–799. https://doi.org/10.4271/2011-01-0686

**Second-Law analysis**

31. Kotas, T. J. (1995). *The Exergy Method of Thermal Plant Analysis* (reprint ed.). Krieger Publishing.
32. Caton, J. A. (2000). A review of investigations using the second law of thermodynamics to study internal-combustion engines. *SAE Technical Paper* 2000-01-1081. https://doi.org/10.4271/2000-01-1081
33. Rakopoulos, C. D., & Giakoumis, E. G. (2006). Second-law analyses applied to internal combustion engines operation. *Progress in Energy and Combustion Science*, 32(1), 2–47.

**Verification, validation, and uncertainty**

34. Roache, P. J. (1998). *Verification and Validation in Computational Science and Engineering*. Hermosa Publishers.
35. Celik, I. B., Ghia, U., Roache, P. J., Freitas, C. J., Coleman, H., & Raad, P. E. (2008). Procedure for estimation and reporting of uncertainty due to discretization in CFD applications. *Journal of Fluids Engineering*, 130(7), 078001. https://doi.org/10.1115/1.2960953
36. ASME (2009). *V&V 20-2009: Standard for Verification and Validation in Computational Fluid Dynamics and Heat Transfer*. American Society of Mechanical Engineers.
37. JCGM (2008). *JCGM 100:2008 — Evaluation of measurement data: Guide to the expression of uncertainty in measurement*. Joint Committee for Guides in Metrology.
38. JCGM (2008). *JCGM 101:2008 — Evaluation of measurement data: Supplement 1 to the "Guide to the expression of uncertainty in measurement" — Propagation of distributions using a Monte Carlo method*. Joint Committee for Guides in Metrology.
39. National Institute of Standards and Technology (2020). *A Summary of Industrial Verification, Validation, and Uncertainty Quantification Procedures in Computational Fluid Dynamics*. NIST IR 8298. https://doi.org/10.6028/NIST.IR.8298
40. Eça, L., & Hoekstra, M. (2014). A procedure for the estimation of the numerical uncertainty of CFD calculations based on grid refinement studies. *Journal of Computational Physics*, 262, 104–130. https://doi.org/10.1016/j.jcp.2014.01.006
41. Celik, I., Klein, M., Freitag, M., & Janicka, J. (2006). Assessment measures for URANS/DES/LES: an overview with applications. *Journal of Turbulence*, 7, N48. https://doi.org/10.1080/14685240600794379
42. Roy, C. J. (2005). Review of code and solution verification procedures for computational simulation. *Journal of Computational Physics*, 205(1), 131–156. https://doi.org/10.1016/j.jcp.2004.10.036
43. Oberkampf, W. L., & Roy, C. J. (2010). *Verification and Validation in Scientific Computing*. Cambridge University Press.
44. Stern, F., Wilson, R. V., Coleman, H. W., & Paterson, E. G. (2001). Comprehensive approach to verification and validation of CFD simulations—Part 1: Methodology and procedures. *Journal of Fluids Engineering*, 123, 793–802.
45. Eça, L., Vaz, G., Toxopeus, S. L., & Hoekstra, M. (2019). Numerical errors in unsteady flow simulations. *Journal of Verification, Validation and Uncertainty Quantification*, 4(2), 021001. https://doi.org/10.1115/1.4043975
46. Roache, P. J. (2009). *Fundamentals of Verification and Validation*. Hermosa Publishers.

**Signal processing and interpolation**

47. Savitzky, A., & Golay, M. J. E. (1964). Smoothing and differentiation of data by simplified least squares procedures. *Analytical Chemistry*, 36(8), 1627–1639. https://doi.org/10.1021/ac60214a047
48. Fornberg, B. (1988). Generation of finite difference formulas on arbitrarily spaced grids. *Mathematics of Computation*, 51(184), 699–706. https://doi.org/10.1090/S0025-5718-1988-0935077-0
49. Fritsch, F. N., & Carlson, R. E. (1980). Monotone piecewise cubic interpolation. *SIAM Journal on Numerical Analysis*, 17(2), 238–246. https://doi.org/10.1137/0717021

**Standards and data sources**

50. ISO 2533:1975. *Standard Atmosphere*. International Organization for Standardization.
51. ISO 8178-1. *Reciprocating internal combustion engines — Exhaust emission measurement — Part 1: Test-bed measurement systems of gaseous and particulate emissions*. International Organization for Standardization.
52. U.S. Code of Federal Regulations, Title 40, Part 1065. *Engine-Testing Procedures*.
53. Thompson, A., & Taylor, B. N. (2008). *Guide for the Use of the International System of Units (SI)*. NIST Special Publication 811.
54. Engine Combustion Network. Sandia National Laboratories. https://ecn.sandia.gov
55. Golc, D., Chu, H., Brand, B., Esposito, S., Lehmann, T., Howarth, T., Beeckmann, J., & Pitsch, H. (2026). *Characterization of thermodiffusive instabilities across various hydrogen engine conditions based on numerical and experimental investigations* [Data set]. Zenodo. https://doi.org/10.5281/zenodo.23660663
56. Burkardt, P., Günther, M., Villforth, J., & Pischinger, S. *Dataset for the publication: Jet-Induced Compression Ignition (JICI)* [Data set]. Zenodo. https://doi.org/10.5281/zenodo.14732518
57. De Simio, L. (2019). *Dataset for comparison between single and double pilot injection in diesel-natural gas dual fuel engine* [Data set]. Mendeley Data. https://doi.org/10.17632/d8fhndxmtx.1
58. Lisboa, F. (2026). *Experimental dataset and processing scripts for ultra-lean methane and biogas combustion in an optically accessible single-cylinder engine* [Data set]. Mendeley Data. https://doi.org/10.17632/rg4tyrxv2j.1
