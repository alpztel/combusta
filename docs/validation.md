# Comparison with measured engine data

Combusta was compared with the published evaluations of four measured engines. All data sets are open (CC BY 4.0).

!!! note "What this comparison shows"

    The published values come from the same pressure traces that Combusta analyzed. Agreement shows that the analysis of real signals is correct: reading, units, kinematics, integration, and statistics. It says nothing about the accuracy of the pressure measurement. The energy balance and the wall heat-loss correlations are **not** validated by it.

## Engines and data

| Data set | Engine | Used here |
| :--- | :--- | :--- |
| [RWTH hydrogen](https://doi.org/10.5281/zenodo.23660663) (Golc et al., 2026) | Single cylinder, 71.9 × 82 mm, compression ratio 11.4, hydrogen port injection | 48 operating points at 5, 8, and 12 bar; mean cycles, 0.2° |
| [AVL optical](https://doi.org/10.17632/rg4tyrxv2j.1) (Lisboa, 2026) | AVL 5402, 85 × 90 mm, compression ratio 15, methane mixtures | 1809 single cycles in 7 recordings, 681 of them motored, 0.5° |
| [CNR dual fuel](https://doi.org/10.17632/d8fhndxmtx.1) (De Simio, 2019) | Four cylinders, 82 × 90.4 mm, compression ratio 18, diesel and natural gas | 21 conditions with 100 single cycles each, 0.5° |
| [RWTH pre-chamber](https://doi.org/10.5281/zenodo.14732518) (Burkardt et al.) | Single cylinder, 75 × 113.2 mm, compression ratio 13.2, gasoline, active pre-chamber | 2 operating points with 200 single cycles each, 0.1°; main chamber only |

The compression ratio of the RWTH hydrogen engine is taken from the paper that accompanies the data ([doi:10.1016/j.proci.2026.106867](https://doi.org/10.1016/j.proci.2026.106867), Table 3).

## Results

Differences are Combusta minus published value.

| Quantity | Data | n | Mean difference | Standard deviation | Largest |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Gross IMEP | RWTH hydrogen | 48 | −0.11 % | 0.02 % | 0.17 % |
| Net IMEP | RWTH hydrogen | 48 | −0.08 % | 0.02 % | 0.14 % |
| Net IMEP | AVL, single cycles | 1809 | +3.5 mbar | 2.1 mbar | 9.7 mbar |
| COV of net IMEP | AVL, fired cycles | 7 | −0.05 points | 0.05 points | 0.13 points |
| COV of net IMEP | RWTH pre-chamber | 2 | 0.00 points | 0.01 points | 0.00 points |
| CA10, no wall heat loss | RWTH hydrogen | 48 | 0.0° | 0.1° | 0.2° |
| CA50, no wall heat loss | RWTH hydrogen | 48 | −0.6° | 0.3° | 1.2° |
| CA50, Hohenberg, uncalibrated | RWTH hydrogen | 48 | +1.0° | 0.2° | 1.5° |
| CA90, no wall heat loss | RWTH hydrogen | 48 | −7.4° | 1.7° | 10.2° |
| CA90, Hohenberg, uncalibrated | RWTH hydrogen | 48 | +2.5° | 0.9° | 5.0° |
| CA50, no wall heat loss | RWTH pre-chamber | 2 | +0.6° | 0.3° | 0.8° |
| CA50 against the published heat release | CNR, single cycles | 2100 | −1.9° | 0.7° | 4.3° |

The COV of the pre-chamber engine is 3.55 % and 0.73 % in both evaluations.

![Differences of the net IMEP and of CA50 to the published values](figures/open_data_validation.png)

## Findings

**IMEP and its scatter agree.** They follow from pressure and volume alone.

**Burn angles depend on the wall heat loss.** The published CA50 of the hydrogen engine lies between the results without a loss and with an uncalibrated Hohenberg correlation at all 48 points. CA90 differs by up to 10° between these assumptions. Its value says little unless the wall heat loss is known. The published evaluations do not state their heat-loss model (RWTH), or use fixed values of γ and none (CNR), so the differences in CA50 cannot be assigned to one side.

**The published IMEP of the hydrogen engine neglects the crank offset.** The data state an offset of −7.6 mm. With it, the IMEP changes by +1.8 % or −2.1 %, depending on its direction; without it, the published values are met within 0.2 %. The true IMEP therefore has an uncertainty of about 2 % that the data set does not mention.

**Fuel and air flow of the hydrogen engine do not match the exhaust-gas λ.** At 5 and 8 bar, λ from the flows is often 10 to 20 % lower than the published λ. The heat release cannot be checked against the fuel energy better than that.

**The maximum pressure-rise rate depends on the differentiation.** The CNR values are plain differences of neighbouring samples. The fourth-order derivative of Combusta is 0 to 9 % lower for steep combustion sampled at 0.5°. Compare pressure-rise rates only if both use the same method and resolution.

## Errors that the data uncovered

The manufactured cycles used so far cover the closed part of the cycle and have smooth traces. Measured recordings showed two errors, which are fixed in the next release:

1. A trace over the full 720° cycle stopped with a temperature error, because the heat release was also evaluated during the gas exchange. It is now limited to the closed part of the cycle, and valve timings can be given.
2. Burn angles were withheld for 618 of the 2100 burning CNR cycles, because pressure oscillations looked like missing combustion. All 2100 are now recognized, and the 681 motored AVL cycles still are not mistaken for combustion.

## Limits

- No data set has a documented uncertainty of its pressure referencing and TDC position.
- The excess-air ratio of the AVL recordings is unclear (the record states λ ≈ 5.5), so their burn angles were not compared.
- The two-volume analysis was not tested on the pre-chamber engine. Its pre-chamber has a separate fuel supply, which the model does not cover.
- No pure motored measurement with a known peak-pressure position was found; the TDC check is therefore not tested on measured data.

## Reproduce it

```bash
python examples/open_engine_data.py --data open_engine_data --download   # about 140 MB
```

The script checks the checksums, repeats every comparison, and writes `results.csv` and the figure. On Linux and macOS, unpacking the CNR archives needs `bsdtar`. Small excerpts of three data sets are part of the test suite (`tests/test_43_measured_engine_data.py`).
