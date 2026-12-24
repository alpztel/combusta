# Examples

## `altitude_sweep_demo.py` — synthetic aero-diesel altitude sweep

```bash
python examples/altitude_sweep_demo.py
```

A fully synthetic, end-to-end demonstration of the Combusta workflow for a single-cylinder aero-diesel at 0 ft, 15,000 ft, and 30,000 ft. All inputs are textbook models and illustrative assumptions; the outputs are not engineering results.

The script chains:

1. ISO 2533 ambient conditions and a boost-controlled two-stage turbocharger (critical altitude of about 21,000 ft) with charge-air cooling.
2. A motored closed-cycle single-zone simulation with NASA dry-air properties and Woschni heat transfer.
3. The Livengood-Wu integral of the Assanis et al. (2003) ignition delay on the motored state, which sets the start of combustion.
4. A fired cycle with Wiebe heat release from the predicted start of combustion, synthetic transducer noise, and zero-phase filtering.
5. Inverse heat-release analysis, burn fractions, IMEP, spray tip penetration, and the Second-Law exergy budget with its independent closure check.
6. The Grid Convergence Index procedure applied to a manufactured three-grid triplet (an illustration of the method, not a mesh study).

It prints a Markdown summary table and writes four figures to `../assets/`. The page [Example: synthetic altitude sweep](../docs/altitude-example.md) discusses the results.

## `make_example_cases.py` and `cases/` — case files and the command line

```bash
python examples/make_example_cases.py
combusta compare examples/cases/synthetic_slow_burn examples/cases/synthetic_fast_burn --out examples/output
```

Two manufactured hydrogen cases (λ = 2, 2000 rpm) whose pressure traces were integrated forward from a prescribed Wiebe heat release (`combusta.synthetic.manufactured_cycle`). They differ only in burn start and duration and do not represent any particular combustion system. `synthetic_slow_burn` uses the ANSYS Forte cylinder-average layout (MPa, cm³, wall heat loss reported as negative); `synthetic_fast_burn` is a test-bench style table (bar, crank angle and pressure only). Both recover the prescribed heat release of 831.83 J (checked by `tests/test_32_silent_failures.py`), which makes them a check of unit conversion, sign handling, and temperature reconstruction. The uncertainties in their case files are illustrative, not the result of a grid study. The `cases/` directory is committed; regenerate it with the script. The report goes to `examples/output/`, which is not tracked.

## `matched_sweep_demo.py` — comparison at matched CA50 and at MBT timing

```bash
python examples/matched_sweep_demo.py
```

Writes two manufactured spark-timing sweeps (six cases each) as case files with a `configuration` key and compares them with `write_matched_report`, once at CA50 = 8 deg ATDC and once each at its own MBT timing. The configurations differ only in burn duration and ignition delay. Their wall heat loss is prescribed with a shape that does not depend on phasing, so their MBT phasing (CA50 near TDC) is not representative of real engines; the example shows the method, not a combustion-system result. Output goes to `examples/output/` (not tracked).

## `make_readme_figures.py` — figures of the README and the documentation site

```bash
python examples/make_readme_figures.py
```

Writes `case_comparison.png`, `matched_sweep.png`, and `prechamber_analysis.png` to `../assets/` with the ordinary report functions, from the example cases, the sweeps of `matched_sweep_demo.py`, and a manufactured pre-chamber cycle. Synthetic data, not engineering results.

## `open_engine_data.py`, `open_energy_balance.py`, and `check_open_data.py` — measured engines

```bash
python examples/open_engine_data.py --data open_engine_data --download       # about 250 MB
python examples/open_energy_balance.py --data open_engine_data --download    # about 315 MB
python examples/check_open_data.py open_data_validation open_energy_balance
```

Compare Combusta with the published evaluations of seven measured engines and check the results against `open_data_expected/`. The page [Comparison with measured engine data](../docs/validation.md) cites the data sets and discusses the results. `open_data.py` downloads the files listed in `open_data_files.csv` and checks them.

## `more_open_engines.py`, `marine_gas_engine.py`, and `hydrogen_engine.py` — further measured engines

```bash
python examples/more_open_engines.py --data open_engine_data --download   # about 15 MB
python examples/marine_gas_engine.py                                      # no download, excerpt in the repository
python examples/hydrogen_engine.py                                        # no download, excerpt in the repository
```

Compare Combusta with six more engines on the same page. The first downloads its data sets and verifies their checksums. These results are not part of `check_open_data.py`.
