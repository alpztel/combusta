# Comparison with measured engine data

Combusta was compared with the published evaluations of eleven measured engines, and its TDC and compression checks were tried on motored recordings of two more. The data sets are open (CC BY 4.0), except for one that is published under GPL-3.0 and only downloaded, not distributed.

!!! note "What this comparison shows"

    For IMEP, scatter, and burn angles, the published values come from the same pressure traces that Combusta analyzed. Agreement shows that the analysis of real signals is correct: reading, units, kinematics, integration, and statistics. It says nothing about the accuracy of the pressure measurement.

    The [energy balance](#energy-balance), the [pre-chamber flow](#flow-into-the-pre-chamber), and the [wall heat loss and loss angle](#motored-cycles-wall-heat-flux-and-loss-angle) are compared with quantities that were measured independently of the cylinder pressure.

## Engines and data

| Data set | Engine | Used here |
| :--- | :--- | :--- |
| [RWTH hydrogen](https://doi.org/10.5281/zenodo.23660663) (Golc et al., 2026) | Single cylinder, 71.9 × 82 mm, compression ratio 11.4, hydrogen port injection | 48 operating points at 5, 8, and 12 bar; mean cycles, 0.2° |
| [AVL optical](https://doi.org/10.17632/rg4tyrxv2j.1) (Lisboa, 2026) | AVL 5402, 85 × 90 mm, compression ratio 15, methane mixtures | 1809 single cycles in 7 recordings, 681 of them motored, 0.5° |
| [CNR dual fuel](https://doi.org/10.17632/d8fhndxmtx.1) (De Simio, 2019) | Four cylinders, 82 × 90.4 mm, compression ratio 18, diesel and natural gas | 21 conditions with 100 single cycles each, 0.5° |
| [RWTH pre-chamber](https://doi.org/10.5281/zenodo.14732518) (Burkardt et al.) | Single cylinder, 75 × 113.2 mm, compression ratio 13.2, gasoline, active pre-chamber | 2 operating points with 200 single cycles each, 0.1°; main chamber only |
| [CFR](https://doi.org/10.17632/3bgvkdd4t3.1) (Lucas, 2024) | Single cylinder, 82.55 × 114.3 mm, compression ratio 6.8 according to the data files, two reference fuels and an oxygenated blend | 15 fired recordings with 1000 single cycles each and one motored recording with 200, 600 rev/min, 0.1° |
| RWTH alcohol, [orifice orientation](https://doi.org/10.17632/r7wfyb4bzt.1) and [autoignition](https://doi.org/10.17632/vhkfgzmp4n.1) (Burkardt et al., 2024, 2025) | Single cylinder, 75 × 113.2 mm, compression ratio 16.4 and 17.6, ethanol and methanol, active pre-chamber | 8 operating points with fuel flow, exhaust-gas λ, and emissions; both chamber pressures at 2 of them, 0.1° |
| [TNO heavy duty](https://doi.org/10.4121/9bcf4ce5-942d-4fd1-819d-3ede4baced6a.v1) (Kiouranakis et al., 2026) | Single cylinder, 170 × 180 mm, compression ratio 14, diesel, and methanol with a diesel pilot | 46 operating points with fuel and air flow and emissions, 1500 rev/min; mean of 50 cycles, 0.1° |
| [Colorado State diesel](https://doi.org/10.1016/j.dib.2020.106580) (Wan Mansor et al., 2020) | Six cylinders, 106 × 127 mm, compression ratio 17, turbocharged, diesel | 84 of 90 traces: five loads, three tests, six cylinders, 1800 rev/min, 0.25°; fuel flow and emissions |
| [Delft marine gas engine](https://doi.org/10.4121/b652d737-e6cd-4f9b-91b9-8c400e6dc72b) (Kiouranakis et al., 2026) | Eight cylinders, 170 × 190 mm, compression ratio 12, turbocharged, spark-ignited, lean natural gas | 26 operating points with gas flow and emissions in sweeps of load, λ, spark timing, and intake temperature, 1500 rev/min; mean of 600 cycles of four cylinders, 0.1° |
| [Brighton hydrogen](https://doi.org/10.6084/m9.figshare.33297486) (Panesar, 2026) | Single cylinder, 131 × 158 mm, compression ratio 12.6, spark-ignited, direct injection of hydrogen | 6 operating points with fuel and air flow and exhaust gas at 9 and 14 bar, 1800 rev/min; mean cycle of 2 of them, 0.1° |
| [Pre-chamber, ethanol and hydrogen](https://doi.org/10.17632/zkhcbbgnz8.1) (Santos et al., 2019) | Four-stroke spark-ignition engine, geometry not stated | 27 mean cycles at 4, 5, and 7 bar without, with homogeneous, and with stratified pre-chamber, 2250 rev/min, 1° |
| [Motored diesel](https://doi.org/10.17632/zbvxn7dpc7.1) (Mishra, 2019) | Single cylinder, 102 × 116 mm, compression ratio 16 | Mean of ten motored cycles, 1500 rev/min, 0.25°; TDC and compression ratio only |
| [Kansas diesel](https://github.com/depcik/heat-release) (Depcik, Mattson & Alam, [2023](https://www.mdpi.com/1996-1073/16/6/2514)) | Single cylinder, 86 × 75 mm, compression ratio 21.2, diesel with dimethyl ether | 60 motored and 60 fired cycles, 1800 rev/min, 0.2°; GPL-3.0, download only |

The compression ratio of the RWTH hydrogen engine is taken from the paper that accompanies the data ([doi:10.1016/j.proci.2026.106867](https://doi.org/10.1016/j.proci.2026.106867), Table 3).

## Results

Differences are Combusta minus published value.

| Quantity | Data | n | Mean difference | Standard deviation | Largest |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Gross IMEP | RWTH hydrogen | 48 | −0.11 % | 0.02 % | 0.17 % |
| Net IMEP | RWTH hydrogen | 48 | −0.08 % | 0.02 % | 0.13 % |
| Net IMEP | AVL, single cycles | 1809 | +3.5 mbar | 2.1 mbar | 9.7 mbar |
| Gross IMEP | CFR, single cycles | 3200 | 0.00 mbar | 0.00 mbar | 0.01 mbar |
| Net IMEP | CFR, single cycles | 3200 | +67.9 mbar | 8.0 mbar | 95.6 mbar |
| Net IMEP, published end error removed | CFR, single cycles | 3200 | 0.00 mbar | 0.00 mbar | 0.01 mbar |
| COV of net IMEP | AVL, fired cycles | 7 | −0.05 points | 0.05 points | 0.13 points |
| COV of net IMEP | RWTH pre-chamber | 2 | 0.00 points | 0.01 points | 0.00 points |
| CA10, no wall heat loss | RWTH hydrogen | 48 | 0.0° | 0.1° | 0.2° |
| CA50, no wall heat loss | RWTH hydrogen | 48 | −0.6° | 0.3° | 1.2° |
| CA50, Hohenberg, uncalibrated | RWTH hydrogen | 48 | +1.0° | 0.2° | 1.5° |
| CA90, no wall heat loss | RWTH hydrogen | 48 | −7.4° | 1.7° | 10.2° |
| CA90, Hohenberg, uncalibrated | RWTH hydrogen | 48 | +2.5° | 0.9° | 5.0° |
| CA50, no wall heat loss | RWTH pre-chamber | 2 | +0.6° | 0.3° | 0.8° |
| CA50 against the published heat release | CNR, single cycles | 2100 | −1.9° | 0.7° | 4.3° |

The COV of the pre-chamber engine is 3.55 % and 0.73 % in both evaluations. The table contains 3 of the 15 fired CFR recordings; the gross IMEP of the other 12 agrees as well.

The IMEP of two engines that were added later:

| Quantity | Data | n | Mean difference | Standard deviation | Largest |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Gross and net IMEP | Pre-chamber, ethanol and hydrogen | 24 | +2.9 mbar | 0.1 mbar | 3.1 mbar |
| Gross IMEP | Colorado State diesel, single traces | 84 | +2.47 % | 0.17 % | 2.83 % |

For the pre-chamber engine with ethanol and hydrogen, bore, stroke, and connecting rod are not part of the data set. Its IMEP was computed with a stroke of 81.4 mm and a rod of 137 mm, which were assumed; only their ratio matters. A rod of 120 or 150 mm would shift the net IMEP by +0.10 or −0.05 bar, so the agreement also supports the assumption and is not fully independent of it. The three points missing in the table are discussed under [Findings](#findings).

![Differences of the net IMEP and of CA50 to the published values](../assets/open_data_validation.png)

## Energy balance

Three data sets of two engines state fuel flow, air flow or λ, and emissions together with the pressure: the RWTH engine with alcohol fuels (8 points) and the TNO heavy-duty engine with diesel and with methanol and a diesel pilot (46 points). The gross heat release should equal the fuel energy times the combustion efficiency, which follows from the emissions. The balance was made without a wall loss and with the uncalibrated Hohenberg correlation:

| Engine and fuel | Gross IMEP | Points | Combustion efficiency | Heat release without wall loss | With Hohenberg | Not explained |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| TNO, diesel | 2.8 bar | 1 | 99.2 % | 65.8 % | 81.1 % | 18.1 % |
| TNO, diesel | 4.7 bar | 1 | 99.5 % | 72.6 % | 86.4 % | 13.2 % |
| TNO, diesel | 8.1 bar | 1 | 99.7 % | 79.4 % | 91.6 % | 8.1 % |
| TNO, diesel | 11.0 bar | 1 | 99.7 % | 82.5 % | 94.2 % | 5.5 % |
| TNO, diesel | 14.9 bar | 1 | 99.8 % | 84.6 % | 95.5 % | 4.3 % |
| RWTH, ethanol | 6 bar | 3 | 94.3–95.3 % | 74.9–75.7 % | 88.8–89.6 % | 4.8 to 6.3 % |
| RWTH, ethanol | 15 bar | 3 | 95.5–95.9 % | 81.0–82.5 % | 93.8–95.3 % | 0.6 to 2.1 % |
| RWTH, methanol | 12 bar | 2 | 99.0–99.2 % | 80.3–80.7 % | 95.3–95.6 % | 3.5 to 3.7 % |
| TNO, methanol and diesel | 10–11 bar | 10 | 86.9–91.5 % | 78.9–81.7 % | 88.1–90.5 % | −2.2 to 1.0 % |
| TNO, methanol and diesel | 14–15 bar | 31 | 86.7–92.8 % | 79.6–86.2 % | 88.4–95.5 % | −5.4 to −1.0 % |

![Fuel energy that the analysis does not explain over the load, and pressure difference between main chamber and pre-chamber](../assets/open_energy_balance.png)

The standard uncertainty of the balance is 2.2 to 3.6 % of the fuel energy. It combines assumed uncertainties, since the data sets state none: fuel flow 1 %, trapped mass 5 %, pressure gain 1 %, pressure level 50 mbar, TDC 0.1°, wall temperature 50 K, and 15 % of the combustion loss. An error of the fuel flow also changes what was computed from it: the air mass of the RWTH methanol points (from λ), λ of the TNO points, and the combustion efficiency of the ethanol and TNO points, whose loss is taken as measured without the fuel flow.

- **Above 12 bar the balance closes.** All 37 points lie within the expanded uncertainty (k = 2), though four of them use 85 to 99 % of it.
- **At low load it does not close with diesel**, where the combustion is almost complete and the balance therefore most reliable. About the same energy is missing at every load, 490 to 590 J per cycle. The uncalibrated correlation is too low: the wall loss would have to be 1.4 times larger at 15 bar and 2.2 times larger at 2.8 bar.
- **Without a wall loss, up to 34 % of the fuel energy is missing.** Results of such an analysis must not be read as poor combustion.
- **The analysis follows incomplete combustion.** In a λ sweep at constant load (14 points), the measured combustion efficiency falls from 92.8 to 86.7 % and the heat release from 93.8 to 88.4 % (correlation coefficient 0.99).

At the RWTH points, the net efficiency computed from pressure and fuel flow agrees with the published one within 0.4 percentage points, and λ from the flows agrees with λ from the exhaust gas within 2 %. At the TNO points λ from the flows is 2 to 10 % higher than λ from the exhaust gas.

The diesel pilot of the 41 TNO methanol points is analysed as a [blend](case-file.md#fuel-blends) with methanol. With the pilot treated as methanol, their heat release is 0.1 to 0.5 % of the fuel energy lower.

Limits: the wall temperature (450 K) and the residual gas (3 % of the fresh charge) are assumed. The combustion efficiency of the alcohol points depends on corrections. A flame ionization detector underrates unburned alcohol; for the TNO engine the response factor of its authors (0.63) is used. For ethanol only HC is published; the loss is taken as 1.92 times its energy, the ratio found in a [third data set](https://doi.org/10.5281/zenodo.10911963) of the same engine, which states both (1.88 to 1.97 at λ 1.6 to 1.8). Blow-by is not included. The RWTH pressure files do not name their operating point. It was identified from the intake pressure (ethanol) and from the published maximum pressure difference, which matches one point to four digits (methanol).

### Does a calibrated wall loss predict other points?

`combusta calibrate` closes the energy balance of the points it was fitted to ([Section 4](theory.md#4-wall-heat-transfer)). The test here is stricter: one factor on the Hohenberg correlation is fitted without a point, a load, a sweep, or a fuel, and then has to predict the energy balance of what was left out. The residual is the converted minus the released energy, in percent of the fuel energy.

| Engine and fuel | Left out of the fit | Points | Factor of the fit | Residual | RMS | RMS uncalibrated |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| RWTH, ethanol | One point | 6 | 1.23–1.31 | −3.4 to +3.0 | 2.6 | 4.2 |
| RWTH, ethanol | One of two loads | 6 | 1.10 and 1.41 | −4.7 to +4.9 | 4.2 | 4.2 |
| RWTH, ethanol and methanol | One fuel | 8 | 1.24 and 1.27 | −2.5 to +2.8 | 1.9 | 4.1 |
| TNO, diesel | One point | 5 | 1.66–1.88 | −5.3 to +8.0 | 5.0 | 11.1 |
| TNO, methanol and diesel | One point | 41 | 0.78–0.80 | −3.7 to +3.4 | 1.5 | 2.4 |
| TNO, methanol and diesel | One of four sweeps | 41 | 0.75–0.85 | −4.1 to +3.8 | 1.7 | 2.4 |
| TNO, both fuel sets | One fuel set | 46 | 0.79 and 1.81 | −12.3 to +21.3 | 10.0 | 4.3 |

- **For a single unused point, the factor is better than no calibration on average.** The RMS residual falls by 38 to 55 %, and 1.5 to 5.0 % of the fuel energy remain. Single points can get worse, such as two of the three ethanol points at 15 bar.
- **One factor does not carry over to another load.** For diesel the residual falls steadily from +8.0 % at 2.8 bar to −5.3 % at 14.9 bar. With ethanol, the factor of the 6 bar points (1.41) is worse at 15 bar than the published constants (−4.7 to −3.2 % against +0.6 to +2.1 %), and the factor of the 15 bar points (1.10) removes only a quarter of the residual at 6 bar.
- **It can be worse than no calibration for another fuel.** On the TNO engine, the factor of the diesel points (1.81) leaves −12.3 to −8.0 % open in the methanol points, and their factor (0.79) leaves +6.5 to +21.3 % open in the diesel points. The two fuels of the RWTH engine need similar factors, but there are only two methanol points, at one load.
- **How significant the residuals are depends on the input errors.** If the assumed errors are common to all points, as for one transducer and one fuel meter, the residuals of all 11 ethanol and diesel points and of 16 of the 41 methanol/diesel points exceed twice their standard uncertainty when one point is left out. If they are independent from point to point, none does. The failure between the fuels of the TNO engine exceeds it in both cases, at all 46 points.

The residual does not say what is wrong. A wall loss that depends differently on load and fuel than the correlation, or an error of the combustion efficiency of the alcohol points, which depends on the detector correction described above, gives the same picture. Many methanol/diesel points are neighbours in a sweep, so leaving out one of them is the easier test. Both engines ran at one speed; prediction at another speed was not tested.

### A third engine: six-cylinder diesel

The Colorado State data state the fuel flow and the exhaust gas of a turbocharged six-cylinder engine over its load range. The pressure signals have no reference level, so it was set by a polytropic compression with an exponent of 1.35 between −100° and −30°. The air mass follows from the fuel flow and from λ, which was calculated from the ratio of O₂ to CO₂.

| Load | Gross IMEP | λ | Combustion efficiency | Heat release without wall loss | With Hohenberg | Not explained | Standard uncertainty |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 12 % | 2.7 bar | 4.4 | 99.2 % | 81.8 % | 95.4 % | 3.7 % | 5.1 % |
| 25 % | 4.3 bar | 3.2 | 99.6 % | 82.5 % | 93.5 % | 6.0 % | 4.2 % |
| 50 % | 7.5 bar | 2.4 | 99.8 % | 86.1 % | 95.3 % | 4.5 % | 3.7 % |
| 75 % | 10.8 bar | 2.0 | 99.9 % | 87.2 % | 96.2 % | 3.6 % | 3.7 % |
| 100 % | 14.4 bar | 1.9 | 99.8 % | 88.1 % | 96.5 % | 3.3 % | 3.6 % |

- **The balance closes within the expanded uncertainty (k = 2) at all five loads**, also at low load, where that of the TNO engine does not. This is a weak test: the uncertainty is larger, mainly because of the assumed exponent (±0.02), the fuel flow (2 %, reported by the engine software and not by a flow meter), and the trapped mass (10 %). The data set states none of them.
- **Heat is missing at every load, as with the other engines.** The uncalibrated Hohenberg loss would have to be 1.3 to 1.5 times larger. The TNO diesel needs 1.4 to 2.2 times.
- **Here one factor does carry over between loads.** The factor fitted to four loads (1.36 to 1.47) leaves −2.7 to +2.0 % of the fuel energy open at the fifth (RMS 1.6 %, uncalibrated 4.3 %). The TNO diesel shows the opposite, so whether a calibration holds over the load range has to be tested for each engine.
- The charge mass from fuel flow and λ and the pegged pressure give 319 to 363 K at −140°, which is plausible for a charge that is heated in the cylinder.

### A fourth engine: marine natural-gas engine

The Delft data hold 26 operating points of a lean-burn spark-ignition engine, and the article about them ([Kiouranakis et al., 2025](https://doi.org/10.1016/j.applthermaleng.2025.127509)) publishes λ, the combustion efficiency, and a wall-loss factor for its own evaluation. λ and the combustion efficiency were calculated here from the measured exhaust gas and the published gas composition. λ agrees with the published values within 0.02 at all points, and the combustion efficiency within 0.5 points of the fuel energy at the eight points for which the article states it.

| Points | Gross IMEP | λ | Not explained, Hohenberg | Wall-loss factor that closes the balance |
| :--- | ---: | ---: | ---: | ---: |
| Load sweep, 5 | 4.5 to 12.6 bar | 1.43 to 1.61 | −2.9 to +2.6 % | 1.22 falling to 0.70 |
| λ sweep, 8 | 6.7 to 7.0 bar | 1.26 to 1.78 | −0.1 to +2.5 % | 0.99 to 1.21 |
| Spark-timing sweep, 6 | 6.8 bar | 1.53 to 1.55 | +0.3 to +0.6 % | 1.03 to 1.05 |
| Intake-temperature sweep, 7 | 6.8 bar | 1.51 to 1.61 | +0.2 to +0.7 % | 1.02 to 1.07 |

- **The balance closes within its standard uncertainty at all 26 points**, with the published constants of the Hohenberg correlation. The root mean square of the residuals is 1.2 % of the fuel energy; the standard uncertainty is 4.7 to 5.6 %, including the effect of an error of the gas flow on the charge mass. The points of the last two sweeps hardly differ from each other and are not independent tests.
- **The agreement is partly luck.** The intake air meter reads 5 to 15 % more air than follows from gas flow and exhaust O₂, and the charge mass from these two gives 415 to 460 K at intake valve closing, where the article states 378 to 392 K for the intake-temperature sweep. Both would fit a gas flow that is about 10 % larger. In that case 8 to 13 % of the fuel energy would be missing in the load sweep, and the wall loss would need a factor of 2.0 to 2.3. The article reports difficulties with the air meter and also uses the exhaust O₂ for λ.
- **The reference state of the gas flow is not stated.** Normal cubic metres (0 °C) were assumed. With them, the published brake efficiencies correspond to generator efficiencies of 0.92 to 0.97; with a reference of 25 °C these would have to be 1.00 to 1.06.
- **One factor does not carry over between loads.** The factor of the other loads leaves −3.1 to +4.1 % of the fuel energy open (RMS 2.6 %), more than no calibration (2.0 %). The published factors for the Woschni correlation also fall with load, from 1.76 to 1.49 times the original constant. The published factors are larger throughout; the article puts the wall loss at 16.0 to 16.7 % (± 2.1 %) of the fuel energy in the intake-temperature sweep, against 11 % with the Hohenberg correlation here.
- The mean of the four recorded cylinders stands for all eight. Their gross IMEP differs by 1.5 to 9.5 %, most at the leanest points.

### A fifth engine: heavy-duty hydrogen engine

The Brighton data hold the fuel flow, the air flow, and the exhaust gas of a hydrogen engine at six points, and the cylinder pressure at two of them. The combustion efficiency was not measured; 99.7 ± 0.3 % is assumed, because a [later study on the engine](https://doi.org/10.2139/ssrn.6613168) reports 0.02 to 0.37 g/kWh of unburned hydrogen.

| Gross IMEP | λ, flows | λ, exhaust O₂ | Heat release without wall loss | With Hohenberg | Not explained | Standard uncertainty |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8.9 bar | 2.98 | 2.59 | 98.2 % | 111.1 % | −11.4 % | 5.4 % |
| 14.1 bar | 2.58 | 2.40 | 96.3 % | 108.8 % | −9.1 % | 4.9 % |

- **The balance does not close.** With the wall loss, the gas releases 9 to 11 % more heat than the fuel contains, 2.1 and 1.9 times the standard uncertainty. The wall loss would have to be 0.12 and 0.28 times the correlation, which is not plausible. `compute_cycle_metrics` notes the contradiction at both points.
- **The measured fuel flow may be too low; the data do not prove it.** The published heat release of the test-bench software is already 91 to 99.5 % of the fuel energy at all six points; the data do not say whether it contains a wall loss. If the exhaust O₂ was measured in dry gas, λ is 5 to 13 % lower than from the flows. A fuel flow 15 and 8 % larger would remove this difference and close the balance at both points (+3.6 and −1.1 %). If it was measured in wet gas, λ would be higher than from the flows. The data state neither, and the readings lie between the two cases.
- **The pressure level is doubtful as well.** The compression line gives compression ratios of 11.6 and 14.5; [the manufacturer states 12.6](https://ricardo.com/media/ifpnbc2p/ricardo-h2-view-article-heavy-duty.pdf). An exponent of 1.36 would need +14 kPa at the first point and −22 kPa at the second. This does not explain the balance: with these offsets, 114 and 106 % are released.
- The gross IMEP agrees with the published one within 0.5 %. The published CA50 is 1.8° to 2.6° earlier; its method is not stated.
- The result was repeated with a separate calculation from the internal energies of the gas at spark and at 110° (NIST Shomate equations) and the Hohenberg formula written out: 110.5 and 108.2 %.

These two points are therefore no evidence that the heat release is right for hydrogen, and none that it is wrong.

## Flow into the pre-chamber

During compression, the pre-chamber pressure lags behind the main chamber by up to 7 bar in the methanol recordings. With one discharge coefficient, the orifice model reproduces this difference over the whole compression (right part of the figure). The coefficient is 0.54 to 0.55 for both recordings and for five different fit windows, with residuals of 10 to 28 mbar. The orifices (6 × 0.85 mm) and the volume (1080 mm³) are published with the data.

The fit windows contain the injection of fuel into the pre-chamber, which the fit ignores. On manufactured cycles with the same injections, the coefficient stays within 4 % of the true one, but the fit reports an offset of −65 to −210 mbar that is not there. The offsets fitted here (+1 to −71 mbar) are therefore not used.

## Heat release in the pre-chamber

The same two recordings are analysed with the fuel that was injected into the pre-chamber ([Section 10](theory.md#10-pre-chamber-two-volume-analysis)): 1.17 mg of methanol (spark ignition) and 0.68 mg of diethoxymethane (autoignition), both with a methanol main charge at an exhaust-gas λ of 2.90. For comparison, the second column of each pair treats both volumes as one charge, as Combusta did before.

| Quantity | Methanol, own fuel | Methanol, one charge | Diethoxymethane, own fuel | Diethoxymethane, one charge |
| :--- | ---: | ---: | ---: | ---: |
| λ in the pre-chamber at −19° | 1.51–1.56 | 2.90 | 1.65–1.69 | 2.90 |
| λ when 10 % are burned | 1.61–1.66 | 2.90 | 1.66–1.71 | 2.90 |
| λ published | 1.71 | | 1.76 | |
| Fuel energy in the pre-chamber when 10 % are burned | 51–53 J | 29–31 J | 45–47 J | 25–27 J |
| Heat released in the pre-chamber until −5° | 32–34 J | 30–32 J | 27–29 J | 26–28 J |
| Released share of that fuel energy | 61–67 % | 98–110 % | 58–64 % | 97–109 % |

The ranges cover an assumed offset between the two pressure traces of ±20 mbar.

- **One charge for both volumes cannot explain the pressure.** The pre-chamber would have to burn all of its fuel or more, although gas leaves it through the orifices at the same time. With its own fuel, about 60 to 65 % suffice.
- **The heat release itself changes little**, by +7 % (methanol) and +4 % (diethoxymethane). It follows mainly from the pressure. The composition decides how it is to be read.
- **λ is 4 to 12 % below the published value at −19°, and 3 to 6 % when 10 % are burned.** The published value is no measurement: it can be reproduced from the λ of the main charge and the published share of the main fuel in the pre-chamber, which was calculated. The data do not state the crank angle or the gas temperature behind it. Combusta finds less gas in the pre-chamber.

This is a check of plausibility, not a validation: the heat release of a pre-chamber was not measured independently in any of the data sets. The wall heat loss of the pre-chamber is not included, so the true heat release is larger. After −5° the two chambers exchange burning gas, and the result depends more strongly on the assumptions. The temperature of the injected fuel (90 °C) is assumed. An error of 50 K changes the heat release by less than 1 %; without the latent heat it would be 1 % (diethoxymethane) to 4 % (methanol) lower.

## Motored cycles: wall heat flux and loss angle

Two quantities of motored cycles were measured with separate sensors. They are compared with cycles that Combusta simulates (`manufactured_cycle` with `combustion_efficiency=0`), because the pressure traces are not published.

| Quantity | Measured | Combusta, Hohenberg | Combusta, Woschni |
| :--- | ---: | ---: | ---: |
| Peak heat flux, CFR engine, 900 rev/min | 34 ± 2 W/cm² | 26 | 16 |
| Peak heat flux, Scania D13, 1200 rev/min | 63 ± 4 W/cm² | 88 | 55 |
| Peak pressure before TDC, 1500 to 3000 rev/min | 0.73° to 0.79° | 0.54° to 0.68° | 0.36° to 0.42° |

The heat flux was measured by Broekaert (2018, [Ghent University](https://biblio.ugent.be/publication/8547486), Tables 4.4 and E.1) at one position of each engine. Broekaert evaluated the same correlations independently and found peaks of 28 and 16 W/cm² for the CFR engine and 81 and 49 W/cm² for the Scania engine. Combusta agrees with them within 15 %, although wall temperature and charge heating are not published and were assumed. **The correlations themselves miss the measurement by up to a factor of two**, and in different directions for the two engines.

The loss angle was measured by Pipitone and Beccari (2007, [doi:10.4271/2007-24-0052](https://doi.org/10.4271/2007-24-0052), Table 4) with a capacitive TDC sensor (±0.1°). The simulated angle is 0.1° to 0.2° smaller. Blow-by, which is not simulated, moves the peak further from TDC. For a TDC check, expect the motored peak 0.5° to 1° before TDC, not at TDC (`expected_loss_angle_deg`).

## Findings

**IMEP and its scatter agree.** They follow from pressure and volume alone.

**Burn angles depend on the wall heat loss.** The published CA50 of the hydrogen engine lies between the results without a loss and with an uncalibrated Hohenberg correlation at all 48 points. CA90 differs by up to 10° between these assumptions. Its value says little unless the wall heat loss is known. The published evaluations do not state their heat-loss model (RWTH), or use fixed values of γ and none (CNR), so the differences in CA50 cannot be assigned to one side.

**The published IMEP of the hydrogen engine neglects the crank offset.** The data state an offset of −7.6 mm. With it, the IMEP changes by +1.8 % or −2.1 %, depending on its direction; without it, the published values are met within 0.2 %. The true IMEP therefore has an uncertainty of about 2 % that the data set does not mention.

**Fuel and air flow of the hydrogen engine do not match the exhaust-gas λ.** At 5 and 8 bar, λ from the flows is often 10 to 20 % lower than the published λ. The heat release cannot be checked against the fuel energy better than that.

**The heavy-duty hydrogen engine releases more heat than its fuel contains.** A separate calculation gives the same result, and the exhaust gas also disagrees with the measured flows ([details](#a-fifth-engine-heavy-duty-hydrogen-engine)). Together with the RWTH data, no open hydrogen data set was found whose fuel energy is reliable enough for this check.

**The published net IMEP of the fired CFR cycles is about 1 % too low.** The difference to Combusta equals $p\,V_c / (2 V_d)$ in every cycle, with the pressure $p$ of the last sample and the clearance volume $V_c$. This is the work of a last step in which the volume falls to zero, probably an error at the end of the array. The gross IMEP does not contain this step and agrees.

**The published IMEP of the six-cylinder diesel is 2.3 to 2.7 % lower at every load.** The ratio scatters by 0.02 to 0.2 % within a load, so neither noise nor single cylinders explain it. An integral over a shorter part of the cycle, about −160° to 144°, reproduces all 84 values within 6 kPa, and so does a combination of a TDC shift of a quarter degree and another range. The article does not describe the integration, so the cause remains open.

**Three published IMEP values of the pre-chamber engine do not belong to the published traces.** At 5 bar without pre-chamber, the IMEP of compression and expansion differs by 0.16 to 0.23 bar, while all 24 other points agree within 0.004 bar.

**The six-cylinder data contain values that are not measurements.** At 25 % load, the results of the third test are exactly the means of the first two, and its traces contain spikes; it was left out. O₂ and CO₂ of the dry exhaust gas add up to 23.6 % at full load, which is impossible with diesel fuel and air. Their ratio, used here, is not affected if both analysers have the same gain error; otherwise λ is wrong. The BSFC is the same at 25 and 50 % load, although the published efficiencies differ.

**Two motored recordings have a doubtful TDC.** The peak of the motored cycle lies 0.84° after TDC in one recording, which heat loss and blow-by cannot cause, and 2.5° before TDC in the Kansas data, more than the 0.5° to 1° measured elsewhere. `verify_tdc_phasing` rejects both. The fired Kansas cycle releases only 74 % of its fuel energy with the Hohenberg loss, and 85 % if the crank angle is shifted by 2°. The authors shift it by 0.4°; the closed-cycle work is then 224 J, compared with their 226 J.

**The marine gas engine data were referenced with a wrong connecting rod.** The files state a rod of 816 mm for a stroke of 190 mm. A later thesis on this engine reports that the length in use was wrong and corrects it to about 380 mm ([Baan, 2025](https://repository.tudelft.nl/file/File_6b15f4a0-fe5d-4d00-bfad-375696ec8e6f)). The recorded pressures were referenced with a polytropic compression between −100° and −65°. Repeating that with 816 mm changes them by no more than 1 kPa, and with 380 mm by +6 to +18 kPa, so the wrong length went into the published pressures. It also lowers the gross IMEP by 4 to 5 %. Combusta uses 380 mm and references the traces to the measured intake pressure at bottom dead centre, which does not depend on the rod.

**The estimated compression ratio is below the stated one in both motored recordings.** For stated ratios of 16 and 21.2, `estimate_compression` gives 14.0 to 15.2 and 16.4 to 18.5, depending on the window. This agrees in sign with the [bias of the polytropic model](theory.md#16-compression-ratio-from-the-compression-stroke), but the doubtful TDC contributes, and the true ratios were not measured.

**The compression ratio of the CFR engine does not fit its pressure.** The data files state 6.8. Lossless compression of air from the reference state (84.5 kPa at −175°) would then end at 12.4 bar, but the motored cycles reach 14.0 bar. A polytropic fit of the compression line with unknown clearance volume, one of the methods of Klein et al. (2006, [doi:10.1016/j.conengprac.2005.03.022](https://doi.org/10.1016/j.conengprac.2005.03.022)), gives 8.3 with an exponent of 1.31. With errors of ±10 kPa in the pressure level and ±1° in TDC, and windows from −100° or −80° to −30°, −20°, or −15°, it gives 7.1 to 9.6. Windows that end earlier determine the ratio less well: up to −40° the range is 6.9 to 9.9, and up to −50° it includes the stated 6.8. `estimate_compression` repeats this fit, and `compare` and `multicycle` now report the mismatch ([Section 16](theory.md#16-compression-ratio-from-the-compression-stroke)). The cause cannot be determined from the data. IMEP does not depend on the clearance volume, but the heat release does: with 8.4 instead of 6.8, the mean CA50 is 2.3° later.

**The peak of a motored trace needs many cycles.** In the motored CFR recording, the pressure peak lies 0.54° before the TDC of the data. Between single cycles this position scatters by 0.16°, between means of 100 cycles by 0.02°. The data do not say how TDC was determined, so this is no check of the TDC position itself.

**Polytropic pegging with an estimated exponent is unreliable on noisy signals.** For 50 motored CFR cycles (window −100° to −40°, compression ratio 8.4) the pressure level scattered by 21 kPa with an exponent estimated for every cycle, and by 4 kPa with a fixed exponent.

**The maximum pressure-rise rate depends on the differentiation.** The CNR values are plain differences of neighbouring samples. The fourth-order derivative of Combusta is 0 to 9 % lower for steep combustion sampled at 0.5°. Compare pressure-rise rates only if both use the same method and resolution.

**Consecutive cycles are not always independent.** The uncertainty of the mean IMEP (gross for CFR, net for AVL), corrected for the autocorrelation of the cycles ([Section 15](theory.md#15-multi-cycle-analysis)), was compared with $s/\sqrt n$ for the published IMEP of all 15 fired CFR recordings (1000 cycles each) and the three AVL recordings that contain motored and fired cycles:

| Recordings | $r_1$ | $u(\bar x)$ relative to $s/\sqrt n$ |
| :--- | ---: | ---: |
| CFR, PRF 92 and PRF 95 (10) | 0.01 to 0.06 | 1.0 to 1.3 |
| CFR, DIPM85 (5) | 0.20 to 0.31 | 1.2 to 1.6, and 4.8 in one recording |
| AVL, motored and fired (3) | 0.90 to 0.99 | 6.7 to 11.2 |

In the recording with 4.8, the mean IMEP rises by 0.09 bar (1.4 %) near cycle 725, which the test for a change reports ($p$ = 0.001, the smallest value it can give); its first 725 cycles alone give 1.2. In four other CFR recordings the test finds changes of 0.02 to 0.05 bar (0.4 to 0.7 %), 0.2 to 0.4 times the standard deviation of single cycles. The data do not say what caused them. The AVL recordings switch between motored and fired operation 2 to 20 times. The test, which looks for one change, does not report them, but fewer than 10 effective cycles are reported.

**Knock of the CFR engine depends on the fuel as expected.** The fired recordings knock. MAPO was evaluated with the band derived from the bore and the gas temperature (4.3 to 17.4 kHz) between −13° and 90°, in all 15 recordings of 1000 cycles, at the nominal 600 rev/min (36 kHz); the ranges are those of the five recordings of each fuel ([Section 17](theory.md#17-knock-statistics)):

| Recordings | Median [bar] | 95th percentile [bar] | Cycles above 1 bar |
| :--- | ---: | ---: | ---: |
| PRF 92 (5) | 1.42 to 1.48 | 2.46 to 2.59 | 80 to 82 % |
| PRF 95 (5) | 1.07 to 1.12 | 1.80 to 1.92 | 56 to 62 % |
| DIPM85 (5) | 1.12 to 1.26 | 2.17 to 2.45 | 59 to 68 % |
| Motored (1, 200 cycles) | 0.02 | 0.03 | 0 % |

The files state the same ignition timing (−13°) and compression ratio for all fuels, and the pressures at −40° and −15° differ by less than 1 % between PRF 92 and PRF 95. The fuel with the lower octane number knocks harder, as it should. This is a check of plausibility: the data contain no published MAPO. The limit of 1 bar only serves the comparison. With 5.8 samples per period of the first mode, the values are too low: in 300 cycles each of PRF 92 and PRF 95, interpolating the filtered signal between the samples raised the median by 7 and 8 %.

**The acoustic frequencies lie below the simple estimate.** The mean spectra between 5° and 30° of four of these recordings have peaks at 6.2, 9.5 to 9.6, 11.8 to 11.9, and 13.9 to 14.1 kHz. The four lowest modes are expected at 7.2 to 7.3, 12.0 to 12.1, 15.0 to 15.2, and 16.5 to 16.6 kHz, which is 14 to 21 % too high. The estimate uses the highest mean temperature (about 2900 K without dissociation) and a trapped mass that is assumed, because the data have no usable air flow. The margins of the derived band were chosen with these spectra in view, so this engine is no independent test of them.

## Errors that the data uncovered

The manufactured cycles used so far cover the closed part of the cycle and have smooth traces. Measured recordings showed five errors, which version 0.6.0 fixes; the last of them was never part of a release. The data sets added after 0.6.0 showed three gaps (6 to 8):

1. A trace over the full 720° cycle stopped with a temperature error, because the heat release was also evaluated during the gas exchange. It is now limited to the closed part of the cycle, and valve timings can be given.
2. Burn angles were withheld for 618 of the 2100 burning CNR cycles, because pressure oscillations looked like missing combustion. All 2100 are now recognized, and the 681 motored AVL cycles still are not mistaken for combustion.
3. "No combustion" was reported for 14 480 of the 15 000 burning CFR cycles. With the compression ratio of the data files, a large part of the released heat seems to vanish again, and the check took this for a motored cycle. Combusta now also compares the expansion work with the compression work, which hardly depends on the geometry: 0.79 to 0.87 in 881 motored cycles, at least 2.9 in the 15 000 fired CFR cycles. All of these now have burn angles, with a note that the energy balance does not close and what to check.
4. The TDC check took the peak of a motored trace from the samples next to the highest one. With measured noise, the result scattered by 0.37° between single cycles. It now fits a parabola within ±5°, which reduces the scatter to 0.16°.
5. The discharge coefficient estimated from the compression stroke was too high, by 12 % to 28 % for pressure differences of several bar. The method used the pressure rise of the main chamber for the pre-chamber, which rises more slowly. It now finds known coefficients within 1 %.
6. A single trace could not be pegged, although data sets often publish only the mean of many cycles, without a reference level. `peg_single_trace` and `[pegging]` with trace format `csv` now do this, and the error message for a negative pressure names them.
7. A heat release that contradicts the fuel energy was passed on without a comment, both the 74 % of the Kansas engine and the data set below in which more heat was released than the fuel contains. `compute_cycle_metrics` now adds a note above 105 % and, with a wall loss, below 80 %. Of the 87 operating points in the tables of the energy balance, only the two of the heavy-duty hydrogen engine lie outside these limits.
8. A gaseous fuel defined by hand without `vapor_species` was treated like a liquid one, without a comment. For hydrogen at λ = 3 this lowers the heat release by 4 % of the fuel energy, for the natural gas above by half a percent. The notes of the result now name such fuels.

## Limits

- No data set has a documented uncertainty of its pressure referencing and TDC position. Only the Delft data state the accuracy of the instruments.
- Nitrogen and CO₂ in a fuel gas cannot be described as part of a `Fuel`. For the Dutch natural gas, with 13 % nitrogen, they were counted in the trapped mass only; they are about 1 % of the charge.
- The excess-air ratio of the AVL recordings is unclear (the record states λ ≈ 5.5), so their burn angles were not compared.
- The heat release inside the pre-chamber could only be checked for [plausibility](#heat-release-in-the-pre-chamber) at two operating points. No independent measurement of it was found, and the wall heat loss of the pre-chamber is not included.
- The energy balance was tested at one speed per engine (1500, 1800, and 2000 rev/min). With hydrogen, it does not close at the only two points that could be evaluated; the measured flows are doubtful.
- A diesel and natural-gas data set ([doi:10.17632/2yvx7f9yfm](https://doi.org/10.17632/2yvx7f9yfm.1)) was examined and not used: with a wall heat-loss correlation, the heat release exceeded the fuel energy at all 36 points, and its fuel flows appear to be calculated from the air flow.
- Two more diesel data sets were examined and not used. In that of a Kirloskar engine with corn-oil biodiesel ([doi:10.1016/j.dib.2019.104683](https://doi.org/10.1016/j.dib.2019.104683)), the indicated work at 25 % load is 54 % of the fuel energy, which points to a wrong TDC. The fusel-oil data ([doi:10.17632/njymfbgfp2](https://doi.org/10.17632/njymfbgfp2.3)) have negative pressures, and the traces of two fuels are identical in 718 of 721 samples.
- No open motored pressure trace with an independently determined TDC was found. The TDC check was tested for its scatter on measured data; the loss angle was compared with published values only.
- The air and fuel flow channels of the CFR data contain no usable signal, so the energy balance could not be checked.
- MAPO was not compared with published values; no open data set with both was found.

## Reproduce it

```bash
python examples/open_engine_data.py --data open_engine_data --download       # about 250 MB
python examples/open_energy_balance.py --data open_engine_data --download    # about 315 MB
python examples/check_open_data.py open_data_validation open_energy_balance
python examples/more_open_engines.py --data open_engine_data --download      # about 15 MB
python examples/marine_gas_engine.py                                         # uses the excerpt in the repository
python examples/hydrogen_engine.py                                           # uses the excerpt in the repository
```

The scripts check every file against the checksums in `examples/open_data_files.csv`. The first repeats the comparison of IMEP, scatter, and burn angles, evaluates the knock of three fired CFR recordings and the motored one, and writes `results.csv` and its figure. The second repeats the energy balance, the prediction of unused points, the pre-chamber flow, and the heat release in the pre-chamber. On Linux and macOS, unpacking the CNR and TNO archives needs `bsdtar`. The third compares the results with the committed ones in `examples/open_data_expected/`, from which the tables under [Results](#results), [Energy balance](#energy-balance), [Does a calibrated wall loss predict other points?](#does-a-calibrated-wall-loss-predict-other-points), and [Heat release in the pre-chamber](#heat-release-in-the-pre-chamber) are taken. The tolerance of every column is a tenth of the last digit reported there, or less.

The workflow *Comparison with measured engines* runs the three scripts on GitHub. It is started by hand before every release, and for a change that could move the results. If a data repository does not answer, the run says so and still compares the other data sets.

The check covers these four tables, the pre-chamber flow, the burn-angle counts of the CNR and CFR cycles, the compression line of the CFR engine, and the knock of one recording of each fuel and the motored one. It does not cover the simulated [motored cycles](#motored-cycles-wall-heat-flux-and-loss-angle), the table of correlated cycles, the 12 CFR recordings that are not in the results table (their knock included), the acoustic spectra, and the ranges of the compression ratio for other windows and errors; these were calculated separately.

The last three scripts belong to the engines added after version 0.6.0 and are not part of that check; excerpts of all but one are part of the test suite instead. `more_open_engines.py` evaluates the six-cylinder diesel, the pre-chamber engine with ethanol and hydrogen, and the motored recordings. `marine_gas_engine.py` evaluates the marine gas engine; with `--rebuild`, it repeats the excerpt from the original files, which it reads one by one (2.4 GB) out of an archive of 47 GB and unpacks with `bsdtar`. `hydrogen_engine.py` evaluates the heavy-duty hydrogen engine; `--rebuild` repeats the excerpt from the published workbook.

Small excerpts of twelve data sets are part of the test suite (`tests/test_43_measured_engine_data.py` to `tests/test_45_energy_balance.py`, and `tests/test_60_more_open_engines.py`).
