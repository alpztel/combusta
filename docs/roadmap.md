# Roadmap

Planned work is tracked on GitHub: the [v0.6.0 milestone](https://github.com/alpztel/combusta/milestone/2) holds the issues, and the [tracking issue](https://github.com/alpztel/combusta/issues/58) shows their state. Released changes are in the [changelog](changelog.md).

## v0.6.0: results that say what they depend on

Version 0.6.0 connects models that exist in the library to the case-file and command-line workflow, and closes the gaps that can bias a result. Every item needs a closed-form or manufactured reference. No constant is presented as calibrated without data.

### 1. Models that can bias a result

| Issue | Work | Why |
| :--- | :--- | :--- |
| [#48](https://github.com/alpztel/combusta/issues/48) | Wall heat loss from Woschni or Hohenberg in case files and multi-cycle analysis (**done**, in the next release) | Without a loss trace the loss is zero. In a manufactured hydrogen cycle the gross heat release was then 7 % too low. |
| [#49](https://github.com/alpztel/combusta/issues/49) | Pre-chamber: reference the two pressure traces to each other and report the offset sensitivity (**done**, in the next release) | With the orifice model, an offset of 200 Pa changed the pre-chamber heat release of a manufactured cycle by 24 %. |
| [#50](https://github.com/alpztel/combusta/issues/50) | Exergy budget with burned and unburned composition (**done**, in the next release) | One gas of constant composition leaves up to 5 % of the fuel exergy unaccounted for. |

### 2. Uncertainty and multi-cycle workflow

| Issue | Work | Why |
| :--- | :--- | :--- |
| [#51](https://github.com/alpztel/combusta/issues/51) | Combine measurement and numerical uncertainty in case comparisons (**done**, in the next release) | The significance test uses the numerical part only. |
| [#52](https://github.com/alpztel/combusta/issues/52) | ASME V&V 20 validation from the command line, with a report (**done**, in the next release) | Validation was available from Python only, one value at a time. |
| [#53](https://github.com/alpztel/combusta/issues/53) | Multi-cycle files and the `combusta multicycle` command (**done**, in the next release) | The statistics existed, but there was no reader and no report. |

### 3. Real data

These items depend on data. The release waits for further comparisons with measured data ([#11](https://github.com/alpztel/combusta/issues/11)), but not for #54.

| Issue | Work | Needed |
| :--- | :--- | :--- |
| [#11](https://github.com/alpztel/combusta/issues/11) | Validate the analyses against engine measurements ([comparison](validation.md) **done**, in the next release) | – |
| [#54](https://github.com/alpztel/combusta/issues/54) | Find the cause of the energy residual in the ANSYS Forte runs ([range and excluded causes](forte-output-checklist.md#6-energy-balance-of-the-cfd-run) **documented**) | To prove the cause: a motored run, a run with adiabatic walls, and a grid study |

### 4. Maintenance

| Issue | Work |
| :--- | :--- |
| [#55](https://github.com/alpztel/combusta/issues/55) | Remove deprecated names and options (**done**, in the next release) |
| [#56](https://github.com/alpztel/combusta/issues/56) | Share the table-parsing code of the readers (**done**, in the next release) |
| [#57](https://github.com/alpztel/combusta/issues/57) | Coverage floor of 90 % and Python 3.14 as a required check (**done**) |

## Not in v0.6.0

- **Dissociation and rich hydrocarbon products.** They need an equilibrium solver.
- **Separately fuelled pre-chambers, and the mass and enthalpy of directly injected fuel.** Both need charge models that the library does not have.
- **Residual gas in the unburned charge.** Assuming 10 % residual changed the total heat release of the manufactured cycles by less than 1 %.
- **Further CFD and 1D formats.** Readers are written only from real example exports. CONVERGE is covered ([#16](https://github.com/alpztel/combusta/issues/16), **done**, in the next release); no usable export of GT-Power, AVL FIRE, STAR-CCM+, or Fluent was found.

## How to influence it

Open a [feature request](https://github.com/alpztel/combusta/issues/new/choose) with the analysis you need and its source in the literature. Example exports help most, as long as they may be shared.
