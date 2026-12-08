# Changelog

All notable changes to this project will be documented in this file.

## [0.2.5] - Unreleased

### Added
- **Mass balance:** `df.bulk.isocon()` (Grant 1986, `frame` required) and `df.bulk.gresens()` (Gresens 1967), with isocon, gain/loss and Gresens plots
- **Compositional data analysis** on `df.oxides`, `df.moles`, `df.cations` and `df.bulk`: closure, perturbation, clr/alr/ilr and their inverses, balances, centre, variation and Aitchison distance
- **Zeros and detection limits:** summarise and replace below-detection and missing values (four methods), with multiple imputation; strings such as `"<0.01"`, `"bdl"` or `"n.a."` no longer break input cleaning
- **Trace-element units** in `df.bulk`: wt%, ppm, ppb and ppt are tracked per column, read from headers such as `Rb_ppm` and converted with `to_units()`
- **File readers** in `petropandas.io`: `read_epma()` for microprobe Excel exports, `read_bureau_veritas()`/`read_acme()` and `read_actlabs()` for lab reports, keeping units and detection limits
- `df.bulk.use_method()` picks which lab method supplies an analyte
- Example datasets for mass balance and example lab reports in `petropandas.data`

### Fixed
- **Perple_X ferric iron:** `Perplexbulk()` wrote four times too much `O2` (default is now 0.005, was 0.02). Regenerate inputs made with earlier versions
- `Perplexbulk()` and `TCbulk()`: `NCKFMASHTOCr` was missing `CaO`, and `NCKFMASTOCr` was missing `K2O` and `Na2O`
- `MAGEMin(db="sb24")` dropped all iron; it is now written as `Fe` + `O`
- `TernaryPlot` drew distorted triangles
- `PetroDB`: `delete()` no longer raises on success, profile spots come in profile order, names containing `?` or `#` can be searched (`/` is rejected), `create_profile()` requires `mineral`, and non-JSON server responses raise a readable `APIError`

### Changed
- New documentation site, with Markdown tutorials replacing the walkthrough notebook

## [0.2.4] - 2026-11-10

### Added
- `MAGEMin()` supports all databases, adding `igd`, `igad`, `sb11`, `sb21` and `sb24`

### Fixed
- `MAGEMin(db="ume")` includes `Cr2O3` and `CO2`
- Thermodynamic bulk output sums to 100 for systems without an oxygen component

## [0.2.3] - 2026-09-05

### Added
- `calc()` accepts a dict to add several columns at once
- `df.mineral.variables(phase)`: site fractions and compositional variables of an hpxeos phase

### Changed
- Ion names such as `Mg{2+}` no longer need backticks in `calc()` and plot expressions
- `repr()` of a mineral also shows abbreviation, cation total and oxygen basis

## [0.2.2] - 2026-09-04

### Added
- `calc(new_col, expr)` on all accessors
- `df.cations.total_charge()`

## [0.2.1] - 2026-08-29

### Added
- `sum()` on all accessors, with optional `groupby`
- `df.mineral.stoichiometry_quality()`: a single 0–1 score
- `mdb` registry to look up minerals by name or abbreviation

## [0.2] - 2026-08-29

### Added
- Mineral fractionation for spherical grains
- `mean()`, `reframe()`, `normalize()` and `select()` on all accessors; `mean()` weights may be an array

### Changed
- `normalized()` renamed to `normalize(to=100.0)`

## [0.1.4] - 2026-07-13

### Added
- `dataframe=` option for thermodynamic bulk output
- Automatic grouping and scaling in profile plots

## [0.1.3] - 2025-12-16

### Added
- `mbe` MAGEMin database and `Garnet_TC`
- Profile plots accept `ax`, `show` and `high`

## [0.1.2] - 2025-11-27

### Added
- `PetroDB` client for the petrodb database API
- Ternary contours and expression arguments
- `plot`, `heatmap` and `boxplot` accessor methods
- Columns containing only `NA` are dropped by default

### Fixed
- Pyroxene recalculation rewritten
- `molprop` available on all accessors; oxide order configurable

## [0.1.1] - 2025-10-27

- Initial release
