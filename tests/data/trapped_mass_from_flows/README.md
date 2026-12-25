# Reference cycles for a trapped mass from the flows

Used by `tests/test_62_trapped_mass_from_flows.py`. `reference.py` writes both files. It shares no code with Combusta: the gas properties come from [Cantera](https://cantera.org) 3.2 (GRI-Mech 3.0 data), which is not needed to run the tests.

- `cycles.csv`: cylinder pressure of a hydrogen cycle (λ = 2) and of a methane cycle (λ = 1.4, 10 % residual gas, 10 g water per kg dry air), with 1.3 times the wall heat loss of the Hohenberg correlation
- `expected.csv`: masses, and the effect of wrong inputs on an analysis of these pressures: change of the wall-loss factor for 1 % fuel mass, and relative change of heat release and wall loss for 3 % of λ (half the difference between +3 % and −3 %). Columns that end in `_mass_kept` hold the same with a trapped mass that does not follow its inputs.

The heat release of an energy balance that does not close depends on how the composition is assumed to follow it. The reference turns the charge into burned gas in proportion to the heat release, up to complete combustion at the end of the window.
