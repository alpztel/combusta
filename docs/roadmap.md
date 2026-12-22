# Roadmap

Planned work is tracked as [issues on GitHub](https://github.com/alpztel/combusta/issues). Released changes are in the [changelog](../CHANGELOG.md). No constant is presented as calibrated without data, and every model needs a closed-form or manufactured reference.

## Open work

| Issue | Work | Needed |
| :--- | :--- | :--- |
| [#54](https://github.com/alpztel/combusta/issues/54) | Find the cause of the energy residual in the ANSYS Forte runs ([range and excluded causes](forte-output-checklist.md#6-energy-balance-of-the-cfd-run) documented) | To prove the cause: a motored run, a run with adiabatic walls, and a grid study |

## Candidates for later versions

- **Calibration of the wall heat loss.** The comparison with [measured engines](validation.md#energy-balance) shows that the uncalibrated correlations are too low at low load. A calibration from the fuel energy needs a documented method and its uncertainty.
- **Separately fuelled pre-chambers, and the mass and enthalpy of directly injected fuel.** Both need charge models that the library does not have. Open recordings of an active pre-chamber exist; none was found of a passive one with both pressures.
- **Dissociation and rich hydrocarbon products.** They need an equilibrium solver.
- **Residual gas in the unburned charge.** Assuming 10 % residual changed the total heat release of the manufactured cycles by less than 1 %.
- **Further CFD and 1D formats.** Readers are written only from real example exports. No usable export of GT-Power, AVL FIRE, STAR-CCM+, or Fluent was found.

## Completed in 0.6.0

| Issue | Work |
| :--- | :--- |
| [#11](https://github.com/alpztel/combusta/issues/11) | [Comparison with measured engines](validation.md): IMEP, scatter, burn angles, energy balance, pre-chamber flow |
| [#16](https://github.com/alpztel/combusta/issues/16) | Reader for CONVERGE output |
| [#48](https://github.com/alpztel/combusta/issues/48) | Wall heat loss from Woschni or Hohenberg in case files and multi-cycle analysis |
| [#49](https://github.com/alpztel/combusta/issues/49) | Pre-chamber: reference the two pressure traces to each other and report the offset sensitivity |
| [#50](https://github.com/alpztel/combusta/issues/50) | Exergy budget with burned and unburned composition |
| [#51](https://github.com/alpztel/combusta/issues/51) | Combine measurement and numerical uncertainty in case comparisons |
| [#52](https://github.com/alpztel/combusta/issues/52) | ASME V&V 20 validation from the command line, with a report |
| [#53](https://github.com/alpztel/combusta/issues/53) | Multi-cycle files and the `combusta multicycle` command |
| [#55](https://github.com/alpztel/combusta/issues/55) | Remove deprecated names and options |
| [#56](https://github.com/alpztel/combusta/issues/56) | Share the table-parsing code of the readers |
| [#57](https://github.com/alpztel/combusta/issues/57) | Coverage floor of 90 % and Python 3.14 as a required check |

## How to influence it

Open a [feature request](https://github.com/alpztel/combusta/issues/new/choose) with the analysis you need and its source in the literature. Example exports help most, as long as they may be shared.
