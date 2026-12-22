# Example: synthetic altitude sweep

!!! warning "Synthetic data"

    The example below is generated entirely from textbook models; it contains no engine, CFD, or test data, and the engine parameters are illustrative assumptions rather than data of any specific engine. It demonstrates the workflow and the figures, not engineering results.

`python examples/altitude_sweep_demo.py` runs a single-cylinder aero-diesel at 0 ft, 15,000 ft, and 30,000 ft ($`B = 85`$ mm, $`S = 90`$ mm, $`l = 155`$ mm, $`r_c = 16.5`$, 2400 rpm, Jet A-1). The model chain is:

1. ISO 2533 ambient state; a two-stage turbocharger holds 243 kPa manifold pressure up to a maximum overall pressure ratio of 5.5 (critical altitude of about 21,000 ft), followed by charge-air cooling.
2. Motored compression with NASA dry-air properties and Woschni heat transfer.
3. Start of combustion from the Livengood-Wu integral of the Assanis et al. (2003) delay on the motored state, from injection at −8° ATDC.
4. Fired cycle with a Wiebe heat release starting at the predicted SOC; 3.5 kPa synthetic transducer noise removed with a zero-phase filter.
5. Inverse analysis of the filtered trace, spray tip penetration at the in-cylinder density at injection, and the exergy budget with the altitude dead state.

| Altitude | $`P_\mathrm{amb}`$ [kPa] | $`P_\mathrm{IVC}`$ [kPa] | $`\rho_\mathrm{SOI}`$ [kg/m³] | Ignition delay [deg / ms] | SOC [deg ATDC] | $`P_\mathrm{max}`$ [MPa] | IMEP<sub>net</sub> [bar] | CA50 [deg ATDC] | $`\eta_{II}`$ [%] |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sea level | 101.3 | 243.2 | 39.1 | 5.1 / 0.35 | −2.93 | 11.39 | 10.70 | 15.66 | 48.4 |
| 15,000 ft | 57.2 | 243.2 | 41.1 | 5.6 / 0.39 | −2.44 | 11.51 | 10.79 | 16.14 | 48.9 |
| 30,000 ft | 30.1 | 165.5 | 30.6 | 8.9 / 0.62 | +0.90 | 7.99 | 10.58 | 19.49 | 47.9 |

Up to the critical altitude the turbocharger keeps the manifold pressure, and the colder charge air at 15,000 ft slightly raises the in-cylinder density. Above it, the lower charge density and temperature lengthen the ignition delay and retard combustion. The exergy closure error ([Section 12](theory.md#12-second-law-analysis)) is below 0.01 % in all three cases.

| First-Law cycle diagnostics | Logarithmic P-V diagram |
| :---: | :---: |
| ![Cycle diagnostics](../assets/thermo_diagnostics.png) | ![Log P-V diagram](../assets/pv_log_diagram.png) |
| **Spray tip penetration** | **GCI procedure (manufactured triplet)** |
| ![Spray tip penetration](../assets/altitude_spray_comparison.png) | ![GCI](../assets/gci_convergence.png) |

Within 0.85 ms after injection the Hiroyasu-Arai tip does not reach the 38 mm bowl wall at any altitude, while the Naber-Siebers tip reaches it after roughly 0.73–0.85 ms; the two correlations differ in this regime, and neither predicts liquid wall wetting. The GCI figure applies the procedure to a manufactured second-order triplet to illustrate the method; it is not a mesh study.
