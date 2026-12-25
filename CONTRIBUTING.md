# Contributing to Combusta

Contributions are welcome: bug reports, verification cases, corrections to the physics or the references, documentation, and code. Combusta produces numbers that may end up in engineering reports and theses, so every change has to be traceable to a published source or a closed-form result.

Please read the [Code of Conduct](CODE_OF_CONDUCT.md) before taking part. Security problems are **not** reported through issues; see [SECURITY.md](SECURITY.md).

## Ways to contribute

- **Bug reports.** Use the [bug report form](https://github.com/alpztel/combusta/issues/new/choose). Include the version, a minimal reproduction on synthetic data, and the expected result.
- **Physics and reference corrections.** If a formula, constant, or citation is wrong, open a *Physics / reference issue* and cite the source (equation, table, or page) that shows the correct value.
- **Feature requests.** Describe the analysis you need and the literature it is based on.
- **Data.** Measured or simulated traces that may be shared help most: the [roadmap](https://alpztel.github.io/combusta/roadmap/) states where data are missing.
- **Pull requests.** For anything larger than a small fix, open an issue first so the approach can be agreed before you write code.

## Ground rules

Technical disagreement is part of engineering work. Settle it with evidence: equations, references, and reproducible tests.

### No proprietary data

Never commit, attach, or paste confidential material: engine geometry or meshes, OEM calibration maps, test-cell logs, ANSYS Forte project or restart files, or licensed tutorial files. Tests, examples, and benchmarks use only

1. closed-form or manufactured solutions (polytropic and Otto cycles, forward-integrated Wiebe cycles, power-law grid triplets), or
2. openly licensed data, such as the Sandia [Engine Combustion Network](https://ecn.sandia.gov/) archives, with their source and terms stated. Only small excerpts whose licence allows redistribution belong in the repository (`tests/data/`); data under a non-commercial licence do not.

### SI units inside, conversions at the boundary

Every function in the numerical modules (`thermo`, `signal`, `spray`, `vv`, `ignition`, `exergy`, `emissions`, `compare`, `case`, `sweep`, `prechamber`, `measurement`, `input_uncertainty`, `calibration`, `multicycle`, `thermal_shock`, `case_validation`, `synthetic`) takes and returns SI quantities. Units appear in parameter names (`pressure_pa`, `crank_angle_deg`, `dv_dtheta_m3_per_deg`) and in brackets in docstrings (`[Pa]`, `[J/deg]`). Unit conversion happens only at the boundaries: on input in `combusta.io` and `combusta.casefile` (using the tables in `combusta.constants`), on output in `combusta.plotting` and the reports of `combusta.report`. Case-file keys carry their SI unit in the name (`bore_m`, `intake_pressure_pa`).

### Where things live

| Area | Modules |
| :--- | :--- |
| Data model and input | `case`, `casefile`, `io` |
| Cycle analysis | `thermo`, `signal`, `compare` |
| Comparison and specialised analyses | `sweep`, `prechamber`, `emissions`, `exergy`, `ignition`, `spray` |
| Recordings of many cycles | `multicycle` |
| Uncertainty and V&V | `vv`, `measurement`, `input_uncertainty`, `calibration`, `thermal_shock`, `case_validation` |
| Output | `report`, `cli`, `plotting` |
| Verification fixtures | `synthetic` (manufactured cycles), `tests/` |
| Documentation | `docs/` (site pages), `mkdocs.yml`, `tools/mkdocs_hooks.py` |

A new analysis usually needs a function in a numerical module, a verification test, and, if it should be usable without code, a report function and a `combusta` subcommand.

### Every model has a source and a test

A new correlation, model, or procedure must

1. cite its primary source (SAE paper number, journal article, standard and clause, or textbook equation) in the module docstring and in the reference list of [docs/theory.md](docs/theory.md#references),
2. reject non-physical input with `PhysicalBoundsError` from `combusta.exceptions` (for example $P \le 0$, $T \le 0$, a compression ratio $\le 1$), and state the validity range of the correlation, and
3. come with a verification test against a closed-form solution, a published table, or a theoretical order of accuracy. Name the reference in the test docstring and add a row to the table in [docs/verification.md](docs/verification.md).

Heuristics that are not taken from the literature (for example a plausibility threshold) must be labeled as such in the docstring and the documentation. New limits of a model belong in [docs/limitations.md](docs/limitations.md).

### Typing and style

- Python 3.11 or newer; complete type annotations on public functions, including return types.
- Results are returned as `@dataclass(frozen=True, slots=True)` containers.
- NumPy-style docstrings.
- `pyrefly check` must report no errors.

## Development setup

```bash
git clone https://github.com/alpztel/combusta.git
cd combusta
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

## Before you open a pull request

Run these from the repository root; CI runs the same steps on Python 3.11, 3.12, 3.13, and 3.14, with the oldest supported dependencies, and on Windows. The Python 3.12 job requires 90 % line coverage:

```bash
pyrefly check            # static type check, 0 errors
pytest                   # full test suite (also runs examples/altitude_sweep_demo.py)
pytest -n auto --dist loadfile   # the same in parallel, one worker per test module
pytest -m unit           # fast subset while iterating
pytest --cov=combusta     # with line coverage (pytest-cov)
mkdocs build --strict     # documentation site, warnings as errors (pip install -e ".[docs]")
```

The full suite takes under a minute locally. Keep it that way: forward models that an ODE solver calls many times should use plain-float arithmetic (see `combusta.synthetic`), and expensive fixtures should have module scope. CI prints the 15 slowest tests. A warning that no test expects is a failure (`filterwarnings` in `pyproject.toml`); expect it with `pytest.warns` or fix its cause. Tests must not write into the repository.

Then:

- add an entry under `[Unreleased]` in [CHANGELOG.md](CHANGELOG.md) (Keep a Changelog sections: Added, Changed, Fixed, Removed, Documentation),
- update the pages in `docs/` if you changed a public API, an equation, or a reference, and the README if its summary is affected,
- write commit messages in the Conventional Commits style (`feat(thermo): ...`, `fix(vv): ...`, `docs: ...`).

**Values that follow from other inputs.** If a value is computed from inputs that an uncertainty analysis changes, it has to be computed again for every change. Keep its origin in the data class and refuse an inconsistent state in `__post_init__`, as `OperatingPoint` does for a trapped mass from the flows (`with_inputs`). Test the effect against a reference that does not use the changed code; `tests/test_62_trapped_mass_from_flows.py` also fails if a new field of `OperatingPoint` is not classified.

## Review and merging

`main` is protected. Pull requests are merged after the test jobs pass and the maintainer has reviewed the change; CodeQL runs on every pull request as well. Review concentrates on physical correctness, traceability to the literature, and test coverage, in that order. Planned work is described in the [roadmap](https://alpztel.github.io/combusta/roadmap/) and tracked in the [milestones](https://github.com/alpztel/combusta/milestones); issues labelled `roadmap` describe their scope and the verification expected.

### Issue labels

| Group | Labels | Meaning |
| :--- | :--- | :--- |
| Type | `bug`, `enhancement`, `physics`, `verification`, `validation`, `documentation`, `maintenance`, `ci` | `verification` checks the code against closed-form or published reference cases, `validation` compares it with measured engines or other solvers |
| Area | `area: …` | Part of the library that is affected |
| State | `ready`, `blocked: data`, `blocked: source`, `decision` | Whether work can start, and what is missing if not |
| Priority | `priority: high`, `priority: medium`, `priority: low` | High: affects the correctness or the stated uncertainty of results. Low: does not hold a release |

New issues get their type from the form; the maintainer adds the rest. `good first issue` and `help wanted` mark the best places to start.

## Measured engines

The [comparison with measured engines](https://alpztel.github.io/combusta/validation/) needs about 555 MB of data and does not run on pull requests. Start the workflow *Comparison with measured engines* on your branch if a change could move its results (`gh workflow run measured_engines.yml --ref BRANCH`), or run the three scripts named on that page. If the results move for a good reason, accept them with `python examples/check_open_data.py ... --update`, correct the tables of the page, and explain the change in the pull request. `tests/test_56_measured_engine_check.py` checks that the page and the committed results agree.

## Releases

Combusta follows [Semantic Versioning](https://semver.org/). While the version is 0.x, minor releases may change the public API; such changes are listed in the changelog. A release consists of a version bump in `pyproject.toml`, `src/combusta/__init__.py`, `CITATION.cff`, the README status line and citation, and the supported versions in `SECURITY.md` (`tests/test_31_packaging.py` checks that they agree), a dated changelog section, the tables of planned and finished issues in the README and in `docs/roadmap.md`, an annotated `vX.Y.Z` tag, and a GitHub release. Publishing the GitHub release starts the release workflow, which builds and checks the wheel and source distribution, attests their provenance, attaches them to the release, and publishes them to PyPI by trusted publishing (environment `pypi`, no stored token). A version can be uploaded to PyPI only once, so check the release candidate before publishing the release. The workflow *Comparison with measured engines* must have passed on the commit that is released (`gh workflow run measured_engines.yml --ref main`); if a data repository did not answer, repeat the run. The PyPI project description is `PYPI_README.md`; keep its links absolute.

## License

By contributing, you agree that your contributions are licensed under the [MIT License](LICENSE) of this project.
