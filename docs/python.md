# Python API by example

## Compare two engine configurations

```python
from combusta import (
    HYDROGEN, EngineCase, OperatingPoint, SliderCrankGeometry,
    compare_cases, parse_thermo_csv, species_mass_from_mole_fraction,
)

geometry = SliderCrankGeometry(bore_m=0.086, stroke_m=0.086, conrod_m=0.145, compression_ratio=12.0)
op = OperatingPoint(rpm=2000.0, fuel=HYDROGEN, lambda_air=2.0, fuel_mass_per_cycle_kg=1.1e-5)

nox = species_mass_from_mole_fraction(120e-6, "NOx", fuel=HYDROGEN, lambda_air=2.0, fuel_mass_kg=1.1e-5)

open_chamber = EngineCase.from_forte_thermo(
    "open chamber", parse_thermo_csv("open/thermo.csv"),
    geometry=geometry, operating_point=op, emissions_kg_per_cycle={"NOx": nox},
)
pre_chamber = EngineCase.from_forte_thermo(
    "pre-chamber", parse_thermo_csv("prechamber/thermo.csv"),
    geometry=geometry, operating_point=op,
)

print(open_chamber.volume_consistency_error())  # exported volume vs. declared geometry
comparison = compare_cases([open_chamber, pre_chamber])
print(comparison.to_markdown())                  # Pmax, IMEP, efficiency, ISFC, CA10/50/90, NOx ...
```

## Attach numerical uncertainty from a grid study

```python
from combusta import compute_gci, compute_grid_size, uncertainty_from_gci

grid = compute_grid_size(cell_counts=(1_920_000, 680_000, 235_000), domain_volume_m3=5.6e-4)
gci = compute_gci(13.25e6, 13.15e6, 12.93e6, grid=grid, formal_order=2.0)  # peak pressure, fine -> coarse

comparison = compare_cases(
    [open_chamber, pre_chamber],
    uncertainties={"open chamber": {"p_max": uncertainty_from_gci(gci)},
                   "pre-chamber": {"p_max": uncertainty_from_gci(gci)}},
)
```

With four or more grids, `least_squares_uncertainty(phi, h)` gives the uncertainty of Eça & Hoekstra (2014), which tolerates scatter ([Section 7](theory.md#7-verification-grid-convergence-index)); its `uncertainty_fine` replaces `uncertainty_from_gci(gci)` above.

`grid_study` does this for every metric of whole cases, with cell size, time step, or both varied. The same analysis runs from case files with [`combusta grid`](commands.md#estimate-the-grid-and-time-step-error):

```python
from combusta import Discretization, grid_study

study = grid_study([fine, medium, coarse],
                   [Discretization(cell_count=n) for n in (1_920_000, 680_000, 235_000)])
print(study.to_markdown())
comparison = compare_cases([fine, other], uncertainties={fine.name: study.uncertainties, other.name: other_study.uncertainties})
```

## Validate a single value in Python (ASME V&V 20)

```python
from combusta import experimental_uncertainty, numerical_uncertainty_from_gci, validate

u_d = experimental_uncertainty(samples=measured_pmax_cycles, systematic_standard_uncertainty=0.05e6)
result = validate(simulated_pmax, float(measured_pmax_cycles.mean()),
                  u_num=numerical_uncertainty_from_gci(gci), u_d=u_d)
print(result.summary())
```

## Estimate the compression ratio

```python
from combusta import estimate_compression

# Mean of many motored cycles, absolute pressure; geometry.compression_ratio is only the starting value.
found = estimate_compression(crank_angle_deg, motored_pressure_pa, geometry, window_deg=(-100.0, -15.0))
u = found.ratio_uncertainty(level_pa=2.0e3, tdc_deg=0.1)  # standard uncertainties of your pegging and TDC
print(f"{found.compression_ratio:.2f} ± {2 * u:.2f}, exponent {found.polytropic_exponent:.3f}")
print(found.correlation_of("compression_ratio", "polytropic_exponent"), found.correlated_residuals)
```

The result is biased towards low ratios, by 3 to 14 % in manufactured motored cycles ([Section 16](theory.md#16-compression-ratio-from-the-compression-stroke)).
