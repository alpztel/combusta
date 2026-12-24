# Combusta

Combusta is a Python library for the analysis of internal combustion engine cycles from simulation (for example ANSYS Forte) and test-bench data. It reduces crank-angle-resolved pressure traces to standard cycle metrics, compares engine configurations side by side, and reports whether the differences exceed their numerical uncertainty. Thermodynamic properties are fuel-agnostic: any CxHyOz fuel, including hydrogen, at any air-excess ratio, in SI units.

**Status: alpha.** Every model is verified against closed-form solutions, manufactured solutions, and published reference data. The analysis was compared with [open data of eleven measured engines](https://alpztel.github.io/combusta/validation/): IMEP and its cycle-to-cycle scatter agree, and burn angles depend on the assumed wall heat loss. With an uncalibrated wall heat-loss correlation, the energy balance of three engines closes within its uncertainty above 12 bar IMEP, but **not at low load** in one of them. Treat results that depend on the wall heat loss as research-grade.

## What it does

- First-Law heat release with temperature- and composition-dependent gas properties (NASA polynomials), including the change of the gas constant during hydrogen combustion.
- Wall heat loss from a traced value or from the Woschni or Hohenberg correlation.
- Cycle metrics: IMEP, indicated efficiency, burn angles (CA10/50/90), pressure-rise rate, emissions, combustion efficiency.
- Case comparison with a significance test against numerical and measurement uncertainty; comparison at matched CA50 or at MBT timing, with the MBT-timing and measurement uncertainty propagated.
- Two-volume pre-chamber analysis with orifice flow and burned/unburned composition in both volumes.
- Recordings of many cycles: pressure pegging, COV and lowest normalized value of IMEP, uncertainty of the mean of correlated cycles, misfire classification, knock statistics (MAPO).
- Readers for ANSYS Forte and CONVERGE cylinder averages and for generic crank-angle tables.
- Verification and validation: Grid Convergence Index, least-squares grid uncertainty (Eça & Hoekstra, 2014), time-step uncertainty, ASME V&V 20 validation, pressure-measurement uncertainty including transducer thermal shock.
- Reports from TOML case files on the command line (`combusta compare`, `matched`, `prechamber`, `measurement`, `validate`, `multicycle`, `grid`), with PNG, PDF, or SVG figures and LaTeX tables.

## Installation

```bash
python -m pip install combusta
```

Python 3.11 or later. Runtime dependencies: NumPy, SciPy, pandas, Matplotlib.

## Quick start

```bash
combusta inspect thermo.csv                  # columns of an export and the fields they map to
combusta compare case_a case_b --out report  # report.md, metrics.csv, table.tex, figure
combusta validate simulation experiment      # ASME V&V 20 comparison of every metric
```

```python
from combusta import compare_cases, load_case

a, b = load_case("case_a"), load_case("case_b")
comparison = compare_cases([a.case, b.case])
print(comparison.to_markdown())
```

## Documentation

- Documentation site, with the tutorial, the mathematical formulation, and the API reference: https://alpztel.github.io/combusta/
- Roadmap: https://alpztel.github.io/combusta/roadmap/
- Source code and issue tracker: https://github.com/alpztel/combusta
- Changelog: https://github.com/alpztel/combusta/blob/main/CHANGELOG.md
- How to cite: https://github.com/alpztel/combusta/blob/main/CITATION.cff

Released under the MIT License.
