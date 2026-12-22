# License and third-party notices

## Combusta

Combusta is released under the [MIT License](../LICENSE). Copyright © 2026 Alperen Öztel.

## Third-party software

Combusta depends on the following packages. They are installed separately and are not redistributed with Combusta; each remains under its own license.

| Package | Role | License |
| :--- | :--- | :--- |
| [NumPy](https://numpy.org) | Array computing | BSD-3-Clause (bundled components under 0BSD, MIT, Zlib, CC0-1.0) |
| [SciPy](https://scipy.org) | Integration, interpolation, root finding, signal processing | BSD-3-Clause |
| [pandas](https://pandas.pydata.org) | CSV parsing, tabular output | BSD-3-Clause |
| [Matplotlib](https://matplotlib.org) | Figures | Matplotlib License (PSF-based, BSD-compatible) |
| [pytest](https://pytest.org) | Test runner (development) | MIT |
| [pyrefly](https://pyrefly.org) | Static type checker (development) | MIT |
| [scipy-stubs](https://github.com/scipy/scipy-stubs) | Type stubs for SciPy (development) | BSD-3-Clause |

## Font of the logo

The name in the [logo](../assets/brand/README.md) and the text of the preview image are set in [Instrument Sans](https://github.com/Instrument/instrument-sans), Copyright 2022 The Instrument Sans Project Authors, under the [SIL Open Font License 1.1](../tools/fonts/InstrumentSans-OFL.txt). The font files are in the repository, not in the wheel.

## Data and constants

- **NASA polynomial coefficients.** The 7-coefficient form follows NASA RP-1311 and NASA/TP-2002-211556, works of the United States Government. Coefficients for N<sub>2</sub>, O<sub>2</sub>, Ar, CO<sub>2</sub>, H<sub>2</sub>O, H<sub>2</sub>, and CH<sub>4</sub> are taken from the GRI-Mech 3.0 thermodynamic database (Smith et al.), which is distributed freely for research use with citation.
- **Reference data in tests.** NIST-JANAF, Active Thermochemical Tables, and NIST molar masses are used only as cited reference values in the test suite.
- **Atomic weights.** IUPAC conventional values (Wieser & Berglund, 2009).
- **Measured engine data.** The test suite contains small excerpts of open data sets under CC BY 4.0 and of a CONVERGE run under the MIT License. Their authors, licences, and the changes made are listed next to the excerpts ([engines](../tests/data/open_engines/README.md), [CONVERGE](../tests/data/converge)). They are not part of the wheel.
- **Engine Combustion Network.** The ECN loader reads data that users obtain from the Sandia ECN website under the ECN's terms; no ECN data are included in this repository.

## Standards

ASME V&V 20, ISO 2533, ISO 8178, 40 CFR Part 1065, JCGM 100 (GUM), and JCGM 101 are cited for the methods they describe. Combusta implements published equations independently and reproduces no text from these documents. Use of Combusta does not by itself establish compliance with any standard.

## Trademarks and proprietary data

ANSYS and Forte are trademarks of their respective owner; Combusta is an independent project and is not affiliated with or endorsed by any software vendor or engine manufacturer. The repository contains no proprietary geometry, calibration, tutorial, or test-cell data.
