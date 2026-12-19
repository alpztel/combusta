# Combusta

Combusta analyzes internal-combustion engine cycles from simulations (for example ANSYS Forte) and test-bench data. From crank-angle-resolved pressure traces it derives the standard cycle metrics (IMEP, efficiency, CA10/50/90, emissions), compares engine configurations side by side, and reports whether the differences exceed the numerical uncertainty. It includes a two-volume analysis of pre-chamber engines and the verification and validation procedures (GCI, least-squares grid uncertainty, ASME V&V 20) needed to judge a CFD result.

The library is verified against closed-form results and manufactured solutions; it has **not yet been validated against engine or CFD measurements**.

## Where to start

- [Tutorial](tutorial.md): the whole workflow on manufactured data, from generating cases to reading the reports.
- [Case files](case-file.md): how a `case.toml` describes an export.
- [CFD output checklist](forte-output-checklist.md): the outputs to request before running simulations.
- [Mathematical formulation](theory.md): the equations behind every analysis, with their sources.
- API reference: every public module, generated from the docstrings.

## Installation

Combusta requires Python 3.11 or later and is not published on PyPI. To use a tagged release, install it from GitHub:

```bash
python -m pip install "combusta @ git+https://github.com/alpztel/combusta.git@v0.4.0"
```

The source, issue tracker, releases, and changelog are on [GitHub](https://github.com/alpztel/combusta).
