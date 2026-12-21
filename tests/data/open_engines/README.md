# Excerpts of measured engine data

These files are excerpts of open data sets, used by `tests/test_43_measured_engine_data.py`. They are published by their authors under the [Creative Commons Attribution 4.0 International licence](https://creativecommons.org/licenses/by/4.0/) and stay under that licence; the MIT licence of Combusta does not apply to them. The authors have not reviewed or endorsed Combusta.

| Folder | Source | Excerpt and changes |
| :--- | :--- | :--- |
| `rwth_hydrogen` | Golc, D., Chu, H., Brand, B., Esposito, S., Lehmann, T., Howarth, T., Beeckmann, J., & Pitsch, H. (2026). *Characterization of thermodiffusive instabilities across various hydrogen engine conditions based on numerical and experimental investigations* [data set]. Zenodo. <https://doi.org/10.5281/zenodo.23660663> | Mean cylinder pressure of measurement points 1, 10, 34, and 41, rounded to 0.0001 bar and joined in one table; 11 columns of the operating-point table |
| `avl_optical` | Lisboa, F. (2026). *Experimental dataset and processing scripts for ultra-lean methane and biogas combustion in an optically accessible single-cylinder engine* [data set]. Mendeley Data. <https://doi.org/10.17632/rg4tyrxv2j.1> | Sheet `Metano_4ms`: 6 motored and 10 fired cycles with their published IMEP, rounded to 0.0001 bar |
| `cnr_dual_fuel` | De Simio, L. (2019). *Dataset for comparison between single and double pilot injection in diesel-natural gas dual fuel engine* [data set]. Mendeley Data. <https://doi.org/10.17632/d8fhndxmtx.1>; described in *Data in Brief*, <https://doi.org/10.1016/j.dib.2019.104963> | Condition `SPI (min. D)`, 45 deg BTDC: cylinder pressure of cycles 1 to 14 and their published maximum pressure-rise rate |

The `case.toml` files were added for Combusta. The trapped masses in them are estimates.
