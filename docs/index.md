---
title: Home
hide:
  - navigation
  - toc
---

# Combusta

**Engine cycle analysis for CFD and test-bench data, with the uncertainty stated.**

Combusta reduces crank-angle-resolved pressure traces to standard cycle metrics (IMEP, efficiency, CA10/50/90, emissions), compares engine configurations side by side, and reports whether the differences exceed their numerical uncertainty. It works with any CxHyOz fuel, including hydrogen.

```bash
python -m pip install combusta
combusta compare open_chamber pre_chamber --out report
```

[Start the tutorial](tutorial.md){ .md-button .md-button--primary }
[View on GitHub](https://github.com/alpztel/combusta){ .md-button .md-button--primary }

!!! warning "Alpha: partly validated against engine measurements"

    Every model is verified against closed-form solutions, manufactured solutions, and published data. IMEP, its cycle-to-cycle scatter, and burn angles were compared with the published evaluations of [seven measured engines](validation.md). With an uncalibrated wall heat-loss correlation, the energy balance of two engines closes within its uncertainty above 12 bar IMEP, but not at low load.

## What you can do

<div class="grid cards" markdown>

-   :material-compare-horizontal: **Compare configurations**

    ---

    One table with every metric, the difference to a baseline, and a significance test against the numerical uncertainty.

    [See it in the tutorial](tutorial.md)

-   :material-target: **Compare at matched phasing**

    ---

    Spark-timing sweeps at the same CA50, or each at its own MBT timing.

    [Comparison and sweeps](reference/comparison.md)

-   :material-set-split: **Analyze a pre-chamber**

    ---

    Two volumes connected by orifices: jet timing, jet mass, and the heat release of each volume.

    [Pre-chamber analysis](reference/prechamber.md)

-   :material-gauge: **Judge the measurement**

    ---

    Effect of TDC phasing, pegging, gain, noise, and thermal shock on every metric; statistics of recordings with many cycles.

    [Measurement and multi-cycle](reference/measurement.md)

-   :material-grid: **Judge the simulation**

    ---

    Grid Convergence Index, least-squares grid uncertainty, time-step error, and ASME V&V 20 validation against an experiment.

    [Verification and validation](reference/vv.md)

-   :material-file-document-outline: **Report it**

    ---

    Markdown reports with the SHA-256 of every trace, CSV and LaTeX tables, and PNG, PDF, or SVG figures.

    [Reports and command line](reference/reports.md)

</div>

## Example output

![Cylinder pressure and gross heat-release rate of two synthetic cases over crank angle](figures/case_comparison.png){ width="640" }

Figure of the `compare` report for the two manufactured cases in the repository. Synthetic data, not engineering results.

## Where to go next

| You want to | Read |
| :--- | :--- |
| See the whole workflow on synthetic data | [Tutorial](tutorial.md) |
| Describe your own export | [Case files](case-file.md) |
| Plan the outputs of a simulation before running it | [CFD output checklist](forte-output-checklist.md) |
| Check the equations and their sources | [Mathematical formulation](theory.md) |
| See how it compares with measured engines | [Measured data](validation.md) |
| Look up a function | [API reference](reference/cases.md) |
| See what is planned | [Roadmap](roadmap.md) |
