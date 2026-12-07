# Changelog

All notable changes to this project will be documented in this file.

## [0.2.5] - Unreleased

### Added
- Mass balance in `df.bulk`: `isocon(ref, *, frame, ...)` (Grant 1986) returns an `IsoconResult` (slope, gains/losses, mass and volume change; `frame` is required); `gresens(ref, *, density, ref_density)` (Gresens 1967) returns a `GresensResult` with `x(fv)`, `fv_at_zero` and Leitch & Day (1990) `log_fv()`
- Compositional data analysis on `df.oxides`, `df.moles`, `df.cations` (APFU) and `df.bulk`: `closure()`, `power()`, `perturb()`, `perturb_diff()`, `clr()`, `alr()`, `ilr(sbp=None, basis="pivot"|"helmert")`, `balance()`, `centre()`, `aitchison_distance()`, `variation_matrix()`, `total_variance()`, `amalgamate()`, `subcomposition()`; inverses `clr_inv`, `alr_inv`, `ilr_inv` (reads parts and basis from `attrs`) and `sbp_contrast`, `pivot_sbp`, `helmert_sbp`
- Per-part units in `df.bulk` (wt%, ppm, ppb, ppt and aliases): inferred (oxides wt%, elements ppm), set with `units=` / `set_units()`, read from headers such as `"Rb_ppm"`; `part_units()`, `to_units()`
- Zeros, detection limits and missing values: `missing_summary()`, `censored()` (`CensoredData` with `obs`/`bdl`/`sz`/`mar` status per cell) and `replace_zeros(method=...)` with `"mult"` (multiplicative), `"lognormal"`, `"lrem"` (log-ratio EM; `variance="truncated"` removes the published method's downward bias) and `"lrda"` (log-ratio data augmentation); the model-based methods also impute missing values (`missing="impute"`). Detection limits come from `dl=`, `"<x"` cells or negative codes and are converted with their parts
- Multiple imputation: `multiple_imputation(m, rng=...)` returns *m* completed data sets; `rubin_pool()` combines per-set results by Rubin's rules (`PooledEstimate` with total variance, degrees of freedom and relative increase in variance)
- Input cleaning reads censored strings (`"<0.01"`, `"bdl"`, `"n.d."`) as 0 and missing tokens (`"n.a."`, `"-"`) as missing instead of failing
- `petropandas.io`: readers for commercial-lab geochemistry reports, `read_bureau_veritas()` (alias `read_acme()`, CSV) and `read_actlabs()` (`.xlsx` and legacy `.xls`, all header-block layouts). They return the client samples (QC rows skipped) indexed by `Sample`, keep below-detection cells as `"<dl"` strings, suffix every column of a secondary package (a method that re-reports an analyte of an earlier one, e.g. aqua regia AQ200 or Actlabs TD-MS) with the method code (`Ni_AQ200`, `Al_TD-MS`), and record units, detection limits, methods and report metadata in `attrs` (`petro_part_units`, `petro_dl`, `petro_methods`, `petro_source`). Example reports in `petropandas.data.reports`
- `petropandas.io.read_epma(path, sheet=0)` reads microprobe analyses from Excel (e.g. JEOL summary sheets): finds the header row by its oxide names, skips preambles of any length, blank rows, page breaks and the statistics footer (`Minimum` … `No. of data`), strips column names and text cells, keeps `Group`/`Sample`/quantity in `attrs["petro_source"]`; `sheet=None` stacks all sheets with a `Sheet` column
- `df.bulk.use_method(method, analytes=None)` switches which lab method supplies an analyte: the method's suffixed columns take the plain names and the displaced ones get their method suffix (`Ni` <-> `Ni_AQ200`), with units, detection limits and methods in `attrs` following their columns
- `df.bulk.censored()` / `replace_zeros()` (and the other censored-data methods) use detection limits stored in `attrs["petro_dl"]` when no `dl=` is given; `to_units()` rescales them, and `df.bulk` results keep them
- Plots: `IsoconPlot`, `GainLossPlot`, `GresensPlot` (also via `IsoconResult.plot()`/`.barplot()` and `GresensResult.plot()`)
- Datasets `grant1986`, `leitch_day1990`, `potdevin1993`, `riverin_hodgson1980`, `ague_vanharen1996` in `petropandas.data`, transcribed from the cited publications

### Fixed
- `PetroDB` `delete()` no longer raises after a successful delete (the server answers `204` with no body); it returns `None`
- `PetroDB` profile spots are ordered by their position on the profile, not by database ID
- `PetroDB` searches by name or label encode `?` and `#`; a `/` raises `ValueError`
- `Sample.create_profile()` requires `mineral`, as the database does
- `PetroDB` raises `APIError` with the HTTP status, URL and start of the body when the server answers with something other than JSON, instead of a `JSONDecodeError`
- `TernaryPlot` drew a distorted triangle (stretched to a square box since 0.2.4); its axes box now follows the triangle's own height/width, so x and y are scaled equally for full and clipped triangles

### Changed
- Documentation moved from Sphinx to [MkDocs NG](https://mkdocs-ng.org) with mkdocs-ng-material and mkdocstrings (`docs` extra; ReadTheDocs builds with warnings as errors)
- The walkthrough notebook is replaced by Markdown tutorials (basic usage, mineral recalculations, mineral plots, bulk rock, mass balance, compositional data, PetroDB); `scripts/render_tutorials.py` writes their outputs and figures, and `tests/test_tutorials.py` fails on stale outputs
- pre-commit hooks updated (pre-commit-hooks v6.0.0, ruff-pre-commit v0.17.6)

## [0.2.4] - 2026-11-10

### Added
- `df.bulk.MAGEMin()` supports every MAGEMin database: `igd`, `igad`, `sb11`, `sb21` and `sb24` (whose metallic `Fe` component is always 0) join the existing ones

### Fixed
- `df.bulk.MAGEMin(db="ume")` now includes the `Cr2O3` and `CO2` components
- Thermodynamic bulk output (`MAGEMin`, `TCbulk`, `Perplexbulk`) no longer reserves room for the oxygen component when the system has none, so rows sum to 100 (previously 99.99 for MAGEMin `mtl`, `sb11`, `sb21` and for `TCbulk(system="KFMASH")`, 99.98 for `Perplexbulk(system="KFMASH")`)

## [0.2.3] - 2026-09-05

### Added
- `calc()` accepts a `{new_col: expr, ...}` dict to add several computed columns in one call, evaluated in order so a later expression may reference an earlier `new_col`
- `df.mineral.variables(phase)`: an hpxeos `Phase`'s site fractions followed by its independent compositional variables (x, y, z, m, Q, ...), the two a-x pipeline stages between site allocation and `end_members()`; order-disorder variables default to fully disordered (0.0) — call `phase.variables(...)` directly for `order_parameters`

### Changed
- `calc(new_col, expr)` and plotting axis expressions (`ScatterPlot`/`TernaryPlot`) no longer require backtick-quoting ion-notation column names (e.g. `"Mg{2+} + Fe{2+}"` now works directly) — they're auto-detected and quoted internally; backtick-quoting is still supported and still required for other special-character names
- `Mineral.__repr__` now reports name, abbreviation, ideal cation total, and oxygen basis together, e.g. `repr(Grt) == "Garnet[Grt] cations=8 n_oxygens=12"` (previously just `"Garnet"`); `str(mineral)` is unchanged

## [0.2.2] - 2026-09-04

### Added
- `df.cations.total_charge()`: total positive charge per row, summed over ion-named columns
- `df.<accessor>.calc(new_col, expr)`, available on all `_BaseAccessor` subclasses: add a column computed from a `pandas.eval()`-style expression, reusing the plotting axes' expression syntax (`petropandas._calc.eval_expr`)

## [0.2.1] - 2026-08-29

### Added
- `sum(*, groupby=None)` available on all accessors alongside `mean()`
- `df.mineral.stoichiometry_quality(mineral)`: single 0–1 score, the mean of `check_stoichiometry()`'s `cation_deviation`, `site_vacancies`, and `leftover_cations`
- `Mineral.__str__` returns `.abbreviation` and `Mineral.__repr__` returns `.name`; every built-in mineral now sets `.abbreviation` matching its instance name (e.g. `Grt.abbreviation == "Grt"`)
- `mdb` mineral registry (`from petropandas import mdb`): `all()`, `by_name()`, `by_abbreviation()` (case-insensitive), and `names`/`abbreviations` properties over the 16 built-in minerals

## [0.2] - 2026-08-29

### Added
- mineral-fractionation mass balance for spherical grains
- `mean()`, `reframe()`, `normalize()`, and `select()` available on all accessors

### Changed
- `normalized()` renamed to `normalize(to=100.0)`, with a configurable target row sum
- `mean()`'s `weights` argument now also accepts an array-like of numbers
- added a `tests` optional-dependency group; `dev` now pulls in `lab`/`tests`/`docs` plus `ruff`/`pre-commit`
- CI now measures test coverage and uploads it to Codecov; release workflow pins Python to 3.12

## [0.1.4] - 2026-07-13

### Added
- dataframe kwarg added to petrosoftware bulk calculations
- petroplots.profile autogrouping and autoscaling implemented

## [0.1.3] - 2025-12-16

### Added

- profile accepts ax, show and high
- mbe added to MAGEMin
- Garnet_TC added

## [0.1.2] - 2025-11-27

### Added

- Ternary accepts pandas expressions as args or `c`, `s`, `v` kwargs
- Ternary contour added
- Client for postresql petrodb database API
- accessors plotting methods plot, heatmap and boxplot Added
- drop columns with only `NA` by default

### Fixed

- pyroxene recoded
- molprop method available for all accessors
- oxides order could be defined in config

## [0.1.1] - 2025-10-27

- Initial release
