<div align="center">

<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/lockup-on-dark.svg">
    <img src="assets/brand/lockup.svg" alt="Combusta" height="96">
  </picture>
</h1>

**Engine cycle analysis for CFD and test-bench data, with the uncertainty stated.**

[![CI](https://github.com/alpztel/combusta/actions/workflows/ci_validation.yml/badge.svg)](https://github.com/alpztel/combusta/actions/workflows/ci_validation.yml)
[![Documentation](https://github.com/alpztel/combusta/actions/workflows/docs.yml/badge.svg)](https://alpztel.github.io/combusta/)
[![PyPI](https://img.shields.io/pypi/v/combusta?color=004488)](https://pypi.org/project/combusta/)
[![Python 3.11 | 3.12 | 3.13 | 3.14](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-004488.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-004488.svg)](LICENSE)

[Documentation](https://alpztel.github.io/combusta/) ·
[Tutorial](https://alpztel.github.io/combusta/tutorial/) ·
[API reference](https://alpztel.github.io/combusta/reference/) ·
[Roadmap](https://alpztel.github.io/combusta/roadmap/) ·
[Changelog](CHANGELOG.md)

</div>

**Combusta** is a Python library and command-line tool for internal combustion engine cycles. It reduces crank-angle-resolved pressure traces from simulation or a test bench to standard cycle metrics, compares engine configurations side by side, and reports whether the differences exceed their numerical uncertainty. Gas properties are fuel-agnostic: any C<sub>x</sub>H<sub>y</sub>O<sub>z</sub> fuel, including hydrogen, in SI units.

| Case comparison | Matched spark-timing sweeps | Pre-chamber analysis |
| :---: | :---: | :---: |
| ![Cylinder pressure and gross heat-release rate of two cases over crank angle](assets/case_comparison.png) | ![Gross IMEP over spark timing and indicated efficiency over CA50 for two sweeps](assets/matched_sweep.png) | ![Pressures, pressure difference with orifice flow, and heat release of both chambers](assets/prechamber_analysis.png) |

<p align="center"><sub>Figures of the <code>compare</code>, <code>matched</code>, and <code>prechamber</code> reports for manufactured cycles (<a href="examples/make_readme_figures.py">script</a>). Synthetic data, not engineering results.</sub></p>

> [!IMPORTANT]
> **Project status — 0.6.0 (alpha).** Every model is verified against closed-form solutions and published reference data ([verification](docs/verification.md)). The readers and the single-zone analysis have been checked against four ANSYS Forte runs of a hydrogen engine (IMEP, peak pressure, and wall heat loss agree with the solver's own summary within 0.5 %, 0.01 %, and 1 %) and against [eleven measured engines](docs/validation.md) (net IMEP within 0.2 % at 48 operating points of a hydrogen engine and within 0.01 bar for 1809 single cycles of an optical engine; CA50 of the hydrogen engine within 1.5°, depending on the wall heat loss). With an uncalibrated wall heat-loss correlation, the **energy balance** of three measured engines closes within its uncertainty at all 38 operating points above 12 bar IMEP, but leaves 8 to 18 % of the fuel energy open in a heavy-duty diesel engine below 9 bar. Treat results that depend on the wall heat loss as research-grade unless the correlation is calibrated.

<details>
<summary><b>Türkçe özet</b></summary>

Combusta, içten yanmalı motor çevrimlerini simülasyon (ör. ANSYS Forte) ve test düzeneği verisinden analiz eden bir Python kütüphanesi ve komut satırı aracıdır. Krank açısına bağlı basınç izlerinden IMEP, verim, özgül yakıt tüketimi, CA10/50/90 gibi standart çevrim metriklerini çıkarır; farklı motor konfigürasyonlarını yan yana karşılaştırır ve farkların sayısal belirsizlikten (GCI) büyük olup olmadığını raporlar.

- **Vaka dosyaları ve komut satırı:** her vaka bir `case.toml` ile tanımlanır; `combusta compare` girdilerin SHA-256 özetini içeren bir rapor üretir.
- **Eşleştirilmiş karşılaştırma:** avans taramaları aynı CA50'de ya da her konfigürasyonun kendi MBT avansında karşılaştırılır (`combusta matched`).
- **Ön yanma odası analizi:** ön oda ve ana oda, orifislerle bağlı iki hacim olarak incelenir; jet zamanlaması, jet kütlesi ve ısı salımı paylaşımı hesaplanır (`combusta prechamber`).
- **Çok çevrimli kayıtlar:** seviyeleme, IMEP'in COV değeri, tekleme ve kısmi yanma sınıflandırması, ortalamanın belirsizliği, vuruntu istatistikleri (`combusta multicycle`).
- **Ölçüm belirsizliği:** ÜÖN faz hatası, seviyeleme ofseti, kazanç hatası ve gürültünün, ayrıca sıkıştırma oranı, duvar ısı kaybı, duvar sıcaklığı, hapsolan kütle ve λ belirsizliklerinin metriklere etkisi hesaplanır (`combusta measurement`).
- **Emisyon ve doğrulama:** ppm → g/kWh dönüşümü, emisyon indeksi, yanma verimi; simülasyonun deneyle ASME V&V 20 karşılaştırması (E = S − D, u<sub>val</sub>; `combusta validate`).

Tüm modeller analitik çözümlere ve literatür verisine karşı doğrulanmıştır. Okuyucular ve tek bölgeli analiz, bir hidrojen motorunun dört ANSYS Forte koşusuyla ve [on bir gerçek motorun](docs/validation.md) açık ölçüm verileriyle karşılaştırılmıştır: IMEP ve COV uyuşmaktadır, yanma açıları duvar ısı kaybı varsayımına bağlıdır. Kalibre edilmemiş duvar ısı kaybı bağıntısıyla üç motorun enerji dengesi 12 bar IMEP'in üstünde belirsizlik içinde kapanmaktadır; düşük yükte bunlardan birinde kapanmamaktadır. Planlanan işler [yol haritasında](#roadmap) listelenir.

</details>

## Features

| Question | What Combusta provides | Use |
| :--- | :--- | :--- |
| What does this cycle do? | Gross and apparent heat release with temperature- and composition-dependent gas properties, CA10/50/90, IMEP, efficiency, specific fuel consumption, emissions | `combusta compare`, Python |
| Which configuration is better, and is the difference real? | Side-by-side comparison against a baseline with a significance test against the combined numerical and measurement uncertainty | `combusta compare` |
| Is the comparison fair? | Spark-timing sweeps compared at the same CA50 or each at its own MBT timing, with numerical, measurement, and MBT-timing uncertainty | `combusta matched` |
| What does the pre-chamber do? | Two volumes connected by orifices: pressure difference, jet timing and mass, heat release of each volume | `combusta prechamber` |
| How much do the errors of the measured inputs matter? | Effect of TDC phasing, pegging, gain, noise, and thermal shock on every metric, and of compression ratio, wall heat loss, wall temperature, trapped mass, and λ on heat release and burn angles; linear and Monte Carlo | `combusta measurement` |
| How large is the discretization error? | Grid Convergence Index, least-squares uncertainty from four or more grids, time-step and iterative error | `combusta grid`, Python |
| Does the simulation agree with the experiment? | ASME V&V 20 comparison error and validation uncertainty of every metric, with the origin of each part; at several operating points also the mean and the trend of the error | `combusta validate`, `combusta validate-sweep`, Python |
| How repeatable is the engine? | Pegging, COV and lowest normalized value of IMEP, uncertainty of the mean of correlated cycles, misfire classification, knock statistics (MAPO) | `combusta multicycle`, Python |
| Ignition, sprays, Second Law? | Ignition-delay correlations, spray penetration and liquid length, exergy budget, standard atmosphere | Python |

Cases are plain TOML files, reports record the SHA-256 of every trace, and figures are written as PNG, PDF, or SVG with a LaTeX table.

**What Combusta does not do**

- It does not solve flow fields or chemical kinetics; it post-processes their results.
- It is not a 1D gas-exchange simulator; analyses are restricted to the closed part of the cycle unless the trace covers more.
- It does not certify compliance with any standard. Implementations follow published equations; see [assumptions and limitations](docs/limitations.md).

## Installation

Combusta requires Python 3.11 or later and is published on [PyPI](https://pypi.org/project/combusta/):

```bash
python -m pip install combusta
```

It depends on NumPy, SciPy, pandas, and Matplotlib. The [installation page](docs/installation.md) covers upgrades, installation from GitHub, and how to check the provenance of a release.

## Quick start

A case is a directory with a pressure trace and a `case.toml` that states the geometry, the operating point, and how to read the trace. Two manufactured cases are included in this repository:

```bash
git clone https://github.com/alpztel/combusta.git
cd combusta
combusta inspect examples/cases/synthetic_slow_burn/thermo.csv
combusta compare examples/cases/synthetic_slow_burn examples/cases/synthetic_fast_burn --out report
```

`inspect` lists the columns of an export and the fields they map to. `compare` writes a Markdown report, a CSV file, a LaTeX table, and a figure. An extract of the result:

| Metric | Unit | synthetic_slow_burn (baseline) | synthetic_fast_burn |
| :--- | :--- | ---: | ---: |
| Peak cylinder pressure | MPa | 5.722 | 6.333 (Δ +0.6112 *) |
| Gross IMEP | bar | 8.013 | 8.094 (Δ +0.08161 *) |
| CA50 | deg ATDC | 5.901 | 5.005 (Δ −0.8958 *) |
| Combustion duration CA10-CA90 | deg | 20 | 12.45 (Δ −7.557) |

`*` marks a difference that exceeds the declared uncertainty; no marker means that none was declared. The same comparison in Python:

```python
from combusta import compare_cases, load_case

loaded = [load_case(f"examples/cases/synthetic_{name}_burn") for name in ("slow", "fast")]
comparison = compare_cases(
    [item.case for item in loaded],
    uncertainties={item.case.name: item.uncertainties for item in loaded},
)
print(comparison.to_markdown())
```

For your own data, follow the [tutorial](docs/tutorial.md) and the [case-file reference](docs/case-file.md). Before running simulations, read the [CFD output checklist](docs/forte-output-checklist.md).

## Documentation

| Topic | Page |
| :--- | :--- |
| Whole workflow on synthetic data | [Tutorial](docs/tutorial.md) |
| Measured recordings, from the raw table to the energy balance | [Tutorial: measured recordings](docs/tutorial-measured-data.md) |
| Commands and Python examples | [Command line](docs/commands.md), [Python API by example](docs/python.md) |
| Input format | [Case files](docs/case-file.md), [CFD output checklist](docs/forte-output-checklist.md) |
| Equations and references | [Mathematical formulation](docs/theory.md) |
| Evidence | [Verification](docs/verification.md), [comparison with measured engines](docs/validation.md) |
| What the models leave out | [Assumptions and limitations](docs/limitations.md) |
| Modules and functions | [API reference](https://alpztel.github.io/combusta/reference/) |
| Scripts | [Examples](examples/README.md) |

## Roadmap

Version 0.7.0 works on the model errors that the comparison with measured engines showed. Most of it is finished and in the main branch, but not yet released; the [changelog](CHANGELOG.md) lists it under *Unreleased*, and the [roadmap page](https://alpztel.github.io/combusta/roadmap/) gives the reason for every item, and the [tracking issue](https://github.com/alpztel/combusta/issues/92) the scope.

| State | Work for 0.7.0 |
| :--- | :--- |
| Finished: uncertainty of the results | Wall heat loss calibrated from the fuel energy ([#75](https://github.com/alpztel/combusta/issues/75)), uncertainty from compression ratio, wall heat loss, and trapped mass ([#76](https://github.com/alpztel/combusta/issues/76)), uncertainty of the means of correlated cycles ([#82](https://github.com/alpztel/combusta/issues/82)) |
| Finished: charges and geometry | Compression ratio and pressure level from the compression stroke ([#81](https://github.com/alpztel/combusta/issues/81)), exhaust gas recirculation, residual gas, and fuel blends ([#78](https://github.com/alpztel/combusta/issues/78)), directly injected gaseous fuel ([#77](https://github.com/alpztel/combusta/issues/77)), wall heat loss in the pre-chamber analysis ([#79](https://github.com/alpztel/combusta/issues/79)), separately fuelled pre-chambers ([#80](https://github.com/alpztel/combusta/issues/80)) |
| Finished: comparison workflow | Measurement uncertainty in matched comparisons ([#84](https://github.com/alpztel/combusta/issues/84)), grid and time-step studies ([#85](https://github.com/alpztel/combusta/issues/85)), knock statistics of many cycles ([#83](https://github.com/alpztel/combusta/issues/83)), validation at several operating points ([#86](https://github.com/alpztel/combusta/issues/86)), repeated comparison with measured engines ([#87](https://github.com/alpztel/combusta/issues/87)), tutorial with measured data ([#89](https://github.com/alpztel/combusta/issues/89)) |
| Open, waiting for data | Cause of the energy residual in the ANSYS Forte runs ([#54](https://github.com/alpztel/combusta/issues/54)), energy balance of a hydrogen engine ([#88](https://github.com/alpztel/combusta/issues/88)) |
| Open, waiting for a decision | Stable public API and criteria for leaving alpha ([#90](https://github.com/alpztel/combusta/issues/90)), archive releases with a DOI ([#91](https://github.com/alpztel/combusta/issues/91)) |

## Development

```bash
python -m pip install -e ".[dev]"
pytest -n auto --dist loadfile   # full test suite on all CPU cores
pyrefly check                    # static type check
```

Every pull request is tested on Python 3.11 to 3.14, with the oldest supported dependencies, and on Windows. [CONTRIBUTING.md](CONTRIBUTING.md) describes the setup, the rules for new models, and the release process.

## Community

| | |
| :--- | :--- |
| Report a bug, a wrong formula, or request a feature | [Issue forms](https://github.com/alpztel/combusta/issues/new/choose) |
| Contribute | [CONTRIBUTING.md](CONTRIBUTING.md) and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) |
| Report a vulnerability privately | [SECURITY.md](SECURITY.md) |
| Report an accessibility barrier | [ACCESSIBILITY.md](ACCESSIBILITY.md) |

## How to cite

Please cite Combusta through the metadata in [CITATION.cff](CITATION.cff) (GitHub's "Cite this repository" button) or:

```bibtex
@software{oztel_combusta,
  author  = {{\"O}ztel, Alperen},
  title   = {Combusta: Fuel-Agnostic Engine Combustion Analysis, Case Comparison, and Verification \& Validation Toolkit},
  year    = {2026},
  version = {0.6.0},
  url     = {https://github.com/alpztel/combusta},
  license = {MIT}
}
```

## License

Combusta is developed without commercial interest and released under the [MIT License](LICENSE). Copyright © 2026 Alperen Öztel. Licences of the dependencies and data, and notes on standards and trademarks, are listed in the [third-party notices](docs/license.md).

ANSYS and Forte are trademarks of their respective owner. Combusta is an independent project and is not affiliated with or endorsed by any software vendor or engine manufacturer.
