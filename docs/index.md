---
title: Home
hide:
  - navigation
  - toc
---

<div class="cb-intro" markdown>
<div markdown>

# Combusta

Engine cycle analysis for CFD and test-bench data, with the uncertainty stated.
{ .cb-lead }

Combusta is a Python library and command-line tool. It turns crank-angle-resolved pressure traces into cycle metrics, compares engine configurations, and says whether a difference exceeds its uncertainty. It works with any CxHyOz fuel, including hydrogen.

```bash
python -m pip install combusta
```

[Start the tutorial](tutorial.md){ .md-button .md-button--primary }
[View on GitHub](https://github.com/alpztel/combusta){ .md-button }

</div>

<figure markdown>
![Cylinder pressure and gross heat-release rate of two synthetic cases over crank angle](../assets/case_comparison.png)
<figcaption>Figure of a <code>combusta compare</code> report for two manufactured cycles. Synthetic data, not engineering results.</figcaption>
</figure>
</div>

## Which question do you have?

<div class="cb-wide" markdown>

| Question | Command or page |
| :--- | :--- |
| Which configuration is better, and is the difference real? | [`combusta compare`](commands.md#inspect-an-export-and-compare-cases) |
| Is the comparison fair, at the same CA50 or each at its own MBT timing? | [`combusta matched`](commands.md#compare-configurations-at-matched-combustion-phasing) |
| What does the pre-chamber do? | [`combusta prechamber`](commands.md#analyze-a-pre-chamber-case) |
| How much do the errors of the pressure, compression ratio, wall loss, and trapped mass matter? | [`combusta measurement`](commands.md#estimate-the-uncertainty-from-the-pressure-measurement) |
| Does the simulation agree with the experiment (ASME V&V 20)? | [`combusta validate`](commands.md#validate-a-simulation-against-an-experiment) |
| Does it follow a speed, load, or λ sweep? | [`combusta validate-sweep`](commands.md#several-operating-points) |
| How repeatable is the engine over many cycles? | [`combusta multicycle`](commands.md#analyze-a-recording-of-many-cycles) |
| How large is the grid or time-step error? | [`combusta grid`](commands.md#estimate-the-grid-and-time-step-error) |
| Ignition delay, sprays, exergy? | [Package overview](reference/index.md) |

</div>

Input is read from ANSYS Forte and CONVERGE cylinder averages and from generic crank-angle tables. Every report records the SHA-256 of its traces.

## How far can you trust it?

Every model is verified against closed-form solutions, manufactured solutions, or published reference data. The results were also compared with the published evaluations of eleven measured engines:

<div class="cb-wide" markdown>

| Quantity | Measured data | Result |
| :--- | :--- | :--- |
| Gross IMEP | Hydrogen engine, 48 operating points | Within 0.17 % |
| Net IMEP | Optical engine, 1809 single cycles | Within 9.7 mbar |
| COV of net IMEP | Optical engine, 7 recordings | Within 0.13 percentage points |
| CA50 | Hydrogen engine, 48 operating points | Within 1.5°, depending on the assumed wall heat loss |
| Energy balance above 12 bar IMEP | Three engines, 38 operating points | Closes within its uncertainty (k = 2) at all of them |
| Energy balance, 2.7 to 14.4 bar IMEP | Six-cylinder diesel engine, 5 loads | Closes within its uncertainty of 7 to 10 % (k = 2) |
| Energy balance, 4.5 to 12.6 bar IMEP | Marine natural-gas engine, 26 operating points | Closes within its uncertainty of 9 to 11 % (k = 2); gas flow and air flow of the data disagree by up to 15 % |
| Energy balance, 9 and 14 bar IMEP | Heavy-duty hydrogen engine, 2 operating points | **Does not close:** 9 to 11 % more heat than the fuel contains; the measured flows are doubtful |
| Energy balance below 9 bar IMEP | Heavy-duty diesel engine, 3 operating points | **Does not close:** 8 to 18 % of the fuel energy is missing |

</div>

Combusta is alpha software. The wall heat-loss correlations are not calibrated, so treat results that depend on them as research-grade. Read the [comparison with measured data](validation.md), the [verification](verification.md), and the [assumptions and limitations](limitations.md).

## Where to go next

- **New here:** the [tutorial](tutorial.md) runs the whole workflow on synthetic data; the [second one](tutorial-measured-data.md) takes two measured recordings from the raw table to the energy balance.
- **You have data:** describe it in a [case file](case-file.md).
- **You plan a simulation:** the [CFD output checklist](forte-output-checklist.md) lists the outputs the analysis needs.
- **You want to check an equation:** the [mathematical formulation](theory.md) gives each one with its source.
- **You want to take part:** see [contributing](../CONTRIBUTING.md) and the [roadmap](roadmap.md).
