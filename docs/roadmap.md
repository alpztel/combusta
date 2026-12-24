# Roadmap

Planned work is tracked as [issues on GitHub](https://github.com/alpztel/combusta/issues). Released changes are in the [changelog](../CHANGELOG.md). No constant is presented as calibrated without data, and every model needs a closed-form or manufactured reference.

## Version 0.7.0

**Reduce and state the model errors that 0.6.0 measured.** The comparison with [measured engines](validation.md) showed where the analysis is limited: the wall heat loss, inputs that no uncertainty covers, and charges that the model does not describe. The order and the dependencies are in the [tracking issue](https://github.com/alpztel/combusta/issues/92). Only the first group holds the release.

### Correct uncertainty of the results

| Issue | Work | Why |
| :--- | :--- | :--- |
| [#75](https://github.com/alpztel/combusta/issues/75) | Calibrate the wall heat loss from the fuel energy | The factor that closes the energy balance of measured engines lies between 0.4 and 2.2 |
| [#76](https://github.com/alpztel/combusta/issues/76) | Uncertainty from compression ratio, wall heat loss, and trapped mass | A wall loss 30 % higher moves CA90 by 1.1°, more than a TDC error of 0.1° |
| [#82](https://github.com/alpztel/combusta/issues/82) | Uncertainty of cycle means when cycles are correlated | In some measured recordings, s/√n is too small by a factor of 1.2 to 3.6 |

### Charges and geometry that the model does not cover

| Issue | Work | Why |
| :--- | :--- | :--- |
| [#81](https://github.com/alpztel/combusta/issues/81) | Estimate compression ratio and pressure level from the compression stroke | The stated ratio of the measured CFR engine does not fit its pressure |
| [#78](https://github.com/alpztel/combusta/issues/78) | Exhaust gas recirculation, residual gas, and fuel blends | 30 % recirculated gas changes the heat release by up to 3.6 % |
| [#77](https://github.com/alpztel/combusta/issues/77) | Mass and enthalpy of directly injected fuel | In a premixed analysis, injected hydrogen counts as 3 to 5 % heat release |
| [#79](https://github.com/alpztel/combusta/issues/79) | Wall heat loss in the pre-chamber analysis | Without it, the heat release of both volumes is too low by the loss |
| [#80](https://github.com/alpztel/combusta/issues/80) | Separately fuelled pre-chambers, tested on measurements | With one charge for both volumes, a measured pre-chamber would release up to 110 % of its fuel energy |

### Comparison workflow

| Issue | Work | Why |
| :--- | :--- | :--- |
| [#84](https://github.com/alpztel/combusta/issues/84) | Measurement uncertainty in matched comparisons | `compare` has it, `matched` does not |
| [#85](https://github.com/alpztel/combusta/issues/85) | Grid and time-step studies from the command line | Available from Python only |
| [#83](https://github.com/alpztel/combusta/issues/83) | Knock statistics of many cycles | Available from Python only, for one trace |
| [#86](https://github.com/alpztel/combusta/issues/86) | Validation at several operating points | `validate` compares one pair of cases |

### Evidence from data

| Issue | Work | Why |
| :--- | :--- | :--- |
| [#87](https://github.com/alpztel/combusta/issues/87) | Repeat the comparison with measured engines before every release | It is repeated by hand |
| [#54](https://github.com/alpztel/combusta/issues/54) | Cause of the energy residual in the ANSYS Forte runs | Needs a motored run, a run with adiabatic walls, and a grid study; the [range and excluded causes](forte-output-checklist.md#6-energy-balance-of-the-cfd-run) are documented |
| [#88](https://github.com/alpztel/combusta/issues/88) | Energy balance of a hydrogen engine | Needs open data with a reliable fuel flow |

### Documentation and project

| Issue | Work | Why |
| :--- | :--- | :--- |
| [#90](https://github.com/alpztel/combusta/issues/90) | Stable public API and criteria for leaving alpha | Needs a decision |
| [#89](https://github.com/alpztel/combusta/issues/89) | Tutorial with measured data | The present one uses manufactured cycles |
| [#91](https://github.com/alpztel/combusta/issues/91) | Archive releases with a DOI | Needs a decision |

## Candidates for later versions

- **Dissociation and rich hydrocarbon products.** They need an equilibrium solver. Without dissociation the gas properties are adequate below about 2200 K; manufactured stoichiometric cycles reach 2900 K.
- **A wall heat-loss correlation for hydrogen.** It needs its primary source and data to test it.
- **Further CFD, 1D, and indicating-system formats.** Readers are written only from real example exports. No usable export of GT-Power, AVL FIRE, STAR-CCM+, or Fluent was found.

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
