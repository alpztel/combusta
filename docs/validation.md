# Comparison with measured engine data

Combusta was compared with the published evaluations of five measured engines. All data sets are open (CC BY 4.0).

!!! note "What this comparison shows"

    The published values come from the same pressure traces that Combusta analyzed. Agreement shows that the analysis of real signals is correct: reading, units, kinematics, integration, and statistics. It says nothing about the accuracy of the pressure measurement. The energy balance and the wall heat-loss correlations are **not** validated by it.

## Engines and data

| Data set | Engine | Used here |
| :--- | :--- | :--- |
| [RWTH hydrogen](https://doi.org/10.5281/zenodo.23660663) (Golc et al., 2026) | Single cylinder, 71.9 × 82 mm, compression ratio 11.4, hydrogen port injection | 48 operating points at 5, 8, and 12 bar; mean cycles, 0.2° |
| [AVL optical](https://doi.org/10.17632/rg4tyrxv2j.1) (Lisboa, 2026) | AVL 5402, 85 × 90 mm, compression ratio 15, methane mixtures | 1809 single cycles in 7 recordings, 681 of them motored, 0.5° |
| [CNR dual fuel](https://doi.org/10.17632/d8fhndxmtx.1) (De Simio, 2019) | Four cylinders, 82 × 90.4 mm, compression ratio 18, diesel and natural gas | 21 conditions with 100 single cycles each, 0.5° |
| [RWTH pre-chamber](https://doi.org/10.5281/zenodo.14732518) (Burkardt et al.) | Single cylinder, 75 × 113.2 mm, compression ratio 13.2, gasoline, active pre-chamber | 2 operating points with 200 single cycles each, 0.1°; main chamber only |
| [CFR](https://doi.org/10.17632/3bgvkdd4t3.1) (Lucas, 2024) | Single cylinder, 82.55 × 114.3 mm, compression ratio 6.8 according to the data files, two reference fuels and an oxygenated blend | 15 fired recordings with 1000 single cycles each and one motored recording with 200, 600 rev/min, 0.1° |

The compression ratio of the RWTH hydrogen engine is taken from the paper that accompanies the data ([doi:10.1016/j.proci.2026.106867](https://doi.org/10.1016/j.proci.2026.106867), Table 3).

## Results

Differences are Combusta minus published value.

| Quantity | Data | n | Mean difference | Standard deviation | Largest |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Gross IMEP | RWTH hydrogen | 48 | −0.11 % | 0.02 % | 0.17 % |
| Net IMEP | RWTH hydrogen | 48 | −0.08 % | 0.02 % | 0.14 % |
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

![Differences of the net IMEP and of CA50 to the published values](figures/open_data_validation.png)

## Findings

**IMEP and its scatter agree.** They follow from pressure and volume alone.

**Burn angles depend on the wall heat loss.** The published CA50 of the hydrogen engine lies between the results without a loss and with an uncalibrated Hohenberg correlation at all 48 points. CA90 differs by up to 10° between these assumptions. Its value says little unless the wall heat loss is known. The published evaluations do not state their heat-loss model (RWTH), or use fixed values of γ and none (CNR), so the differences in CA50 cannot be assigned to one side.

**The published IMEP of the hydrogen engine neglects the crank offset.** The data state an offset of −7.6 mm. With it, the IMEP changes by +1.8 % or −2.1 %, depending on its direction; without it, the published values are met within 0.2 %. The true IMEP therefore has an uncertainty of about 2 % that the data set does not mention.

**Fuel and air flow of the hydrogen engine do not match the exhaust-gas λ.** At 5 and 8 bar, λ from the flows is often 10 to 20 % lower than the published λ. The heat release cannot be checked against the fuel energy better than that.

**The published net IMEP of the fired CFR cycles is about 1 % too low.** The difference to Combusta equals $p\,V_c / (2 V_d)$ in every cycle, with the pressure $p$ of the last sample and the clearance volume $V_c$. This is the work of a last step in which the volume falls to zero, probably an error at the end of the array. The gross IMEP does not contain this step and agrees.

**The compression ratio of the CFR engine does not fit its pressure.** The data files state 6.8. Lossless compression of air from the reference state (84.5 kPa at −175°) would then end at 12.4 bar, but the motored cycles reach 14.0 bar. A polytropic fit of the compression line with unknown clearance volume, one of the methods of Klein et al. (2006, [doi:10.1016/j.conengprac.2005.03.022](https://doi.org/10.1016/j.conengprac.2005.03.022)), gives 8.3 with an exponent of 1.31. With errors of ±10 kPa in the pressure level and ±1° in TDC, and with other fit windows, it gives 7.1 to 9.8. The cause cannot be determined from the data. IMEP does not depend on the clearance volume, but the heat release does: with 8.4 instead of 6.8, the mean CA50 is 2.3° later.

**The peak of a motored trace needs many cycles.** In the motored CFR recording, the pressure peak lies 0.54° before the TDC of the data. Between single cycles this position scatters by 0.16°, between means of 100 cycles by 0.02°. The data do not say how TDC was determined, so this is no check of the TDC position itself.

**Polytropic pegging with an estimated exponent is unreliable on noisy signals.** For 50 motored CFR cycles (window −100° to −40°, compression ratio 8.4) the pressure level scattered by 21 kPa with an exponent estimated for every cycle, and by 4 kPa with a fixed exponent.

**The maximum pressure-rise rate depends on the differentiation.** The CNR values are plain differences of neighbouring samples. The fourth-order derivative of Combusta is 0 to 9 % lower for steep combustion sampled at 0.5°. Compare pressure-rise rates only if both use the same method and resolution.

## Errors that the data uncovered

The manufactured cycles used so far cover the closed part of the cycle and have smooth traces. Measured recordings showed four errors, which are fixed in the next release:

1. A trace over the full 720° cycle stopped with a temperature error, because the heat release was also evaluated during the gas exchange. It is now limited to the closed part of the cycle, and valve timings can be given.
2. Burn angles were withheld for 618 of the 2100 burning CNR cycles, because pressure oscillations looked like missing combustion. All 2100 are now recognized, and the 681 motored AVL cycles still are not mistaken for combustion.
3. "No combustion" was reported for 14 480 of the 15 000 burning CFR cycles. With the compression ratio of the data files, a large part of the released heat seems to vanish again, and the check took this for a motored cycle. Combusta now also compares the expansion work with the compression work, which hardly depends on the geometry: 0.79 to 0.87 in 881 motored cycles, at least 2.9 in the 15 000 fired CFR cycles. All of these now have burn angles, with a note that the energy balance does not close and what to check.
4. The TDC check took the peak of a motored trace from the samples next to the highest one. With measured noise, the result scattered by 0.37° between single cycles. It now fits a parabola within ±5°, which reduces the scatter to 0.16°.

## Limits

- No data set has a documented uncertainty of its pressure referencing and TDC position.
- The excess-air ratio of the AVL recordings is unclear (the record states λ ≈ 5.5), so their burn angles were not compared.
- The two-volume analysis was not tested on the pre-chamber engine. Its pre-chamber has a separate fuel supply, which the model does not cover.
- No motored measurement with an independently determined TDC was found. The TDC check was tested for its scatter on measured data, not for its accuracy.
- The air and fuel flow channels of the CFR data contain no usable signal, so the energy balance could not be checked.

## Reproduce it

```bash
python examples/open_engine_data.py --data open_engine_data --download   # about 250 MB
```

The script checks the checksums, repeats every comparison, and writes `results.csv` and the figure. On Linux and macOS, unpacking the CNR archives needs `bsdtar`. Small excerpts of four data sets are part of the test suite (`tests/test_43_measured_engine_data.py`, `tests/test_44_cfr_engine_data.py`).
