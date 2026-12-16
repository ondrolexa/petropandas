# Changelog

All notable changes to this project will be documented in this file.

## [0.3.0] - 2026-12-16

This major release extends petropandas from mineral recalculation to a wider petrology toolkit, with new subpackages for thermobarometry (`thermobaro`), MAGEMin equilibria and pseudosections (`mageminapi`), lab and microprobe file readers (`io`) and IMA mineral symbols (`ima`), plus the CIPW norm, mass balance and compositional data analysis. Structural formulas now come from one calculation (`Mineral.formula()`), and many site-allocation, Fe³⁺, oxygen-basis and unit errors are fixed, so **some results differ from earlier versions**, mostly for amphiboles, hydrous minerals and FeO-only analyses. Python 3.14 is required, `PetroDB` needs a server with `/api/v2` and the documentation is rewritten.

### Added
- **Thermobarometry** (`from petropandas import thermobaro as tb`): published thermometers and barometers for silicate, oxide, carbonate and mineral-liquid systems, including saturation and trace-element thermometers. Phases are given by role (`temperature(grt=g, bt=b, pressure_kbar=5)`); `solve_pt()` couples any T and P pair, `run()`, `compare()` and `methods_for()` work on whole assemblages, `check_equilibrium()` tests mineral-liquid pairs, and `benchmark()` checks calibrations against published values (`data.thermobaro_benchmarks`)
- **MAGEMin** equilibria, paths and pseudosections (`mageminapi`, extra `petropandas[magemin]`)
- **CIPW norm:** `df.bulk.cipw()` (Verma et al. 2003)
- **Mass balance:** `df.bulk.isocon()` and `gresens()`, with isocon, gain/loss and Gresens plots
- **Compositional data analysis:** closure, perturbation, clr/alr/ilr, balances, centre, variation and Aitchison distance; replacement of zeros and below-detection values with multiple imputation
- **File readers:** `read_epma()`, `read_bureau_veritas()`/`read_acme()` and `read_actlabs()`, keeping units and detection limits
- **Units:** per-column wt%, ppm, ppb and ppt with `to_units()`, `df.elements()`, `df.bulk.use_method()`
- **Mineral symbols:** `petropandas.ima` and `mdb.find()` resolve any mineral name or abbreviation, with typo correction
- **Ten more minerals** (25 in `mdb`): `Zrn`, `Rt`, `Qz`, `Ap`, `Ol`, `Mag`, `Pl`, `Kfs`, `Cc` and `Dol`, with `n_cations` normalisation where anions are not measured
- **`Mineral.formula()`** returns the whole structural formula, and **`Mineral.variant()`** changes the Fe³⁺ method or site occupancy of the now immutable minerals
- `df.bulk.anhydrous()`, `loi_corrected()` and `melt_components()`; `df.oxides.oxygen_equivalent()` and `total(correct_halogens=True)`; `series.oxide`
- `PetroDB`: analytical sessions, grains and textural positions, files and X-ray maps, project-wide filters and roles, units and detection limits kept with uploads

### Changed
- **Requires Python 3.14** (was 3.12)
- **`PetroDB` needs a petrodb server with `/api/v2`:** `Analysis` and `AnalysisRecords` replace `Spot`, `Bulk` and `ProfileSpot`; `sample.analysis()` replaces `spot()` and `bulk()`; `create_profile()` no longer takes a mineral. Uploads store only measured numbers as values
- **`GrtFe3` is removed:** use `Grt.variant(end_member_method="matrix")`
- **Amphibole Fe³⁺** defaults to the average of the stoichiometric bounds (was Schumacher); other constraints via `Amp.variant(fe3_method=...)`
- **`Cld` is on 6 oxygens** (was 12; APFU halve, end-members unchanged) and **`St` on 46** (was 48)
- `analytical_total` of `Ap`, `Bt`, `Ms` and `Amp` includes F and Cl less their oxygen equivalent; ranges adjusted
- `df.cations()` no longer returns F and Cl; all accessors convert ppm and ppb columns to wt% first
- New documentation site (getting started, design, theory, tutorials and API reference) instead of the walkthrough notebook

### Deprecated
- The `compositions()` builders and the `*_pt()` and site-fraction helpers of `thermobaro` (removed in 0.4.0): give the phases by role

### Fixed
- **Amphibole sites and end-members:** sites are filled in the right order, so tetrahedral Al, Pargasite and Tschermakite are no longer lost; groups follow Hawthorne et al. (2012)
- **`apfu()` and `site_allocations()` dropped cations** because of incomplete or misordered site lists (several minerals and `TC_*` phases)
- **Fe³⁺/Fe²⁺ split** of FeO-only analyses kept `Fe{2+}` at total iron: earlier results are wrong
- **Hydrous minerals with analysed H₂O** were normalised to the anhydrous oxygen basis
- **hpxeos:** wrong oxygen bases or iron handling in `TC_mu`, `TC_ma`, `TC_ctd`, `TC_st` and `TC_sa`; `TC_chl` failed with both FeO and Fe₂O₃
- **Thermodynamic bulk formats:** ppm and molar input was read as wt%; `Perplexbulk()` wrote four times too much `O2` (regenerate old inputs); `NCKFMASHTOCr` and `NCKFMASTOCr` missed oxides; `MAGEMin(db="sb24")` dropped iron; `ppconfig` changes were ignored
- `PetroDB`: `delete()` no longer raises on success, names with `?`, `#` or `/` can be searched, and server errors raise a readable `APIError`
- `TernaryPlot` drew distorted triangles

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
