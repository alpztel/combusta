# CFD output checklist (ANSYS Forte and similar solvers)

An analysis can only use what the simulation wrote out, and missing output usually means repeating the run. This checklist lists the quantities Combusta needs for a case comparison, a grid study, and a pre-chamber analysis. Decide on them **before** the simulations are started.

> [!NOTE]
> This document lists *what* is needed, not *where to click*. Output variable names and the way regions or monitors are defined differ between solver versions and setups; check them in the documentation of your solver version. Combusta's readers do not depend on particular header names: `combusta inspect` shows what a file contains, and `[trace.columns]` in the case file maps any header (see [case-file.md](case-file.md)).

## 1. Every case

Cylinder-averaged quantities over the closed part of the cycle (at least intake valve closing to exhaust valve opening), on one crank-angle grid:

| Quantity | Why | Required |
| :--- | :--- | :---: |
| Crank angle | Common abscissa; record the reference (deg ATDC firing) | yes |
| Pressure (absolute) | Heat release, IMEP, peak pressure, pressure-rise rate | yes |
| Volume | Work; checked against the declared geometry (a crank-angle offset shows up here) | strongly recommended |
| Mass-averaged temperature | Gas properties; otherwise reconstructed from trapped mass | recommended |
| Total mass in the cylinder | Trapped mass; needed if temperature is missing; reveals crevice/blow-by models | recommended |
| Wall heat-transfer rate | Gross heat release; **note the sign convention** | yes |
| Heat-release rate computed by the solver | Independent cross-check of Combusta's apparent heat release | recommended |
| Species masses or mole fractions at exhaust valve opening: NO, NO<sub>2</sub>, CO, CO<sub>2</sub>, unburned fuel (H<sub>2</sub> for hydrogen), H<sub>2</sub>O, O<sub>2</sub> | Specific emissions, emission indices, combustion efficiency | yes for emissions |

Case data that are not in the trace but belong in `case.toml`: bore, stroke, connecting-rod length, compression ratio, speed, fuel and λ, fuel mass per cycle, spark timing, intake pressure and temperature, wall temperatures.

## 2. Grid and time-step studies

A Grid Convergence Index needs the **same outputs** from at least three systematically refined meshes (refinement ratio above 1.3 per Celik et al., 2008), plus:

- the cell count history (or mean cell size) of each run,
- the base grid size and any adaptive-refinement and embedding settings.

Adaptive mesh refinement does not give a systematic refinement by itself; keep the refinement criteria proportional between the three runs and record them. The resulting uncertainty goes into `[uncertainty]` of each case.

For the time-step part, run at least three time steps on the finest grid with the adaptive time-step control disabled (Oberkampf & Roy, 2010, Sec. 5.5.3) and record the time step of each run. If the solver only offers CFL-limited adaptive stepping, scaling the CFL limits does not by itself give a systematic refinement; Roache (2009, Sec. 8.11) instead stores the adaptive time-step sequence and repeats the run with the whole sequence scaled by a factor, which needs a solver that accepts a prescribed time-step history. Otherwise report the limitation. Analyse the time-step runs with `compute_gci` or `least_squares_uncertainty` using the time steps as `h`, and combine the spatial and temporal uncertainties with `combine_numerical_uncertainties`. Runs on arbitrary grid and time-step combinations (at least two of each, five runs in total) can be fitted at once with `space_time_least_squares` (Eça et al., 2019). For the iterative contribution, repeat one run with four or more convergence criteria per time step (residual or change between iterations, not an iteration count) and use `iterative_error_estimate`.

## 3. Pre-chamber (turbulent jet ignition) cases

The pre-chamber analysis (`combusta prechamber`, `[pre_chamber]` in [case-file.md](case-file.md)) treats the pre-chamber and the main chamber as two control volumes connected by the orifices. It needs, **separately for each volume**:

| Quantity | Why |
| :--- | :--- |
| Volume-averaged pressure | Pressure difference across the orifices, jet timing |
| Mass-averaged temperature | Gas properties, orifice flow |
| Mass in the volume | Mass exchange through the orifices |
| Volume (constant for the pre-chamber) | First Law per volume |
| Heat-release rate and wall heat transfer, if the solver can report them per region | Cross-check and gross heat release per volume |
| Mass flow rate through the orifices, if available | Direct check of the orifice flow model |

If the pre-chamber is not defined as a separate region or monitor volume in the setup, its pressure cannot be recovered afterwards from cylinder averages. Record the orifice number and diameter in `[pre_chamber]` and the orifice length in `[metadata]`.

The main-chamber trace must exclude the pre-chamber volume. If only a whole-cylinder average (main chamber plus pre-chamber) is available, the two-volume analysis cannot be applied to it. With exported zone temperatures or masses, the report also fits an effective discharge coefficient to the solver's mass exchange, which is a useful check of the $C_D$ declared in the case file.

## 4. Simulation plan for a fair comparison

Comparing two combustion systems at the same spark timing compares them at different combustion phasing, because their burn rates differ. Plan each configuration as a **spark-timing sweep** (several timings bracketing the timing of maximum IMEP) at the same fuel mass and λ, so that the configurations can be compared at matched CA50 or at their own maximum-brake-torque timing (`combusta matched`, see [case-file.md](case-file.md#command-line)).

Practical consequences for the sweep:

- Store the spark timing of every run as `ignition_timing_deg` and the configuration name as `configuration` in its case file.
- For an MBT comparison the IMEP maximum must lie **inside** the sweep, with at least one timing on each side; five or more timings around the maximum also give an uncertainty for the MBT timing. If knock or pre-ignition prevents reaching the maximum, compare at matched CA50 instead.
- For a matched-CA50 comparison the target CA50 must lie inside the CA50 range of every configuration; Combusta does not extrapolate.
- Keep speed, λ, and fuel mass the same across all runs; the matched report warns when they differ by more than 1 %.

## 5. Export and first use

1. Export CSV tables with units in the headers (or a unit row), one file per case and quantity group.
2. Record the solver version, mesh, and run date in `[metadata]`.
3. Never commit licensed files (solver projects, restart files, tutorial geometry) to a public repository.
4. On the first exported file:
   - run `combusta inspect thermo.csv` and map unrecognized headers in `[trace.columns]`,
   - check the wall heat-loss sign: with the correct sign the cumulative wall heat loss is positive and the gross heat release is close to fuel energy times combustion efficiency; with the wrong sign the gross heat release is low by about twice the wall heat loss,
   - check the volume warning of the report (traced vs. declared geometry, threshold 1 %),
   - compare Combusta's gross heat release with the solver's own heat-release output,
   - read the solver's cycle summary with `combusta.parse_engine_summary` (ANSYS Forte: `engine_summary.csv`) and compare IMEP, peak pressure, and wall heat loss; `tests/test_17_forte_validation.py` does this for every run below the folder in `COMBUSTA_FORTE_DATA`.

## 6. Energy balance of the CFD run

A pressure-based heat release can only recover the energy that is still in the gas. If the solver writes the cylinder mass, the mass-averaged specific enthalpy (formation-inclusive), the pressure, and the volume, the closure $`\Delta(m u) + \int p\,dV + Q_w`$ with $`u = h - pV/m`$ should be close to zero over the closed cycle; a negative value is energy that left the gas without being reported as wall heat. Combusta's gross heat release should then agree with the solver's chemical heat release **minus** this residual, not with the chemical heat release itself.

On the first four hydrogen runs analyzed with Combusta (ANSYS Forte, closed cycle IVC to +134° ATDC) the residual was −171 J for the open chamber and −93 J for the pre-chamber at spark timing −15° (about 20 % and 10 % of the chemical heat release; an independent NASA-polynomial evaluation of the end state with the exported species gave the same values). Combusta's gross heat release agreed with the chemical heat release minus the residual within 0.5 % and 1 %. The cause of the residual (for example numerical dissipation at immersed boundaries or a heat flux that is not included in the reported wall heat) is not known; a motored run of the same mesh shows whether it is linked to combustion, and a mesh-refinement study whether it is numerical.
