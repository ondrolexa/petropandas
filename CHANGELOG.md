# Changelog

All notable changes to this project will be documented in this file.

## [0.3.1] - 2026-12-17

### Added
- **Mineral identification:** `df.mineral.identify()` appends the best-matching mineral, its score, the runner-up and the margin to each analysis; ranges are in `Mineral.signature` (changeable with `variant()`), scores in `Formula.match()`
- `openpyxl` is a dependency, so `df.to_excel()` writes `.xlsx` out of the box

### Fixed
- **Droop and Schumacher Fe³⁺ did not rescale the cations** (`fe3="droop"`, `fe3="schumacher"`, `split_valence()`, `TC_hb`): they are now multiplied by ideal/sum, so the formula keeps its oxygen basis and the two methods agree. APFU and end-members change wherever Fe³⁺ is estimated, i.e. for analyses with iron in one column and for spinels and magnetite (which always merge it); magnetite gave Fe²⁺ ≈ 2 instead of 1. The default `Amp` method and analyses with both FeO and Fe₂O₃ are not affected

## [0.3.0] - 2026-12-16

Extends petropandas from mineral recalculation to a wider petrology toolkit: thermobarometry, MAGEMin pseudosections, file readers, IMA mineral symbols, CIPW norm, mass balance and compositional data analysis. Structural formulas now come from one calculation (`Mineral.formula()`) and many site, Fe³⁺, oxygen-basis and unit errors are fixed, so **some results differ from earlier versions**, mostly for amphiboles, hydrous minerals and FeO-only analyses. Requires Python 3.14; `PetroDB` needs a server with `/api/v2`.

### Added
- **Thermobarometry** (`from petropandas import thermobaro as tb`): published thermometers and barometers for silicate, oxide, carbonate and mineral-liquid systems, with phases given by role (`temperature(grt=g, bt=b, pressure_kbar=5)`); `solve_pt()`, `run()`, `compare()`, `methods_for()`, `check_equilibrium()` and `benchmark()` (`data.thermobaro_benchmarks`)
- **MAGEMin** equilibria, paths and pseudosections (`mageminapi`, extra `petropandas[magemin]`)
- **Bulk rock:** `df.bulk.cipw()` (Verma et al. 2003), `anhydrous()`, `loi_corrected()`, `melt_components()`; isocon and Gresens mass balance with plots; compositional data analysis (closure, clr/alr/ilr, balances, centre, Aitchison distance, zero and below-detection replacement)
- **File readers:** `read_epma()`, `read_bureau_veritas()`/`read_acme()` and `read_actlabs()`, keeping units and detection limits
- **Units:** per-column wt%, ppm, ppb and ppt with `to_units()`, `df.elements()`, `df.bulk.use_method()`
- **Mineral symbols:** `petropandas.ima` and `mdb.find()` resolve any name or abbreviation, with typo correction
- Ten more minerals (25 in `mdb`): `Zrn`, `Rt`, `Qz`, `Ap`, `Ol`, `Mag`, `Pl`, `Kfs`, `Cc`, `Dol`
- `Mineral.formula()` returns the whole structural formula; `Mineral.variant()` changes the Fe³⁺ method or site occupancy of the now immutable minerals
- `df.oxides.oxygen_equivalent()` and `total(correct_halogens=True)`; `series.oxide`
- `PetroDB`: analytical sessions, grains, files and X-ray maps, project-wide filters and roles, units and detection limits

### Changed
- **Requires Python 3.14** (was 3.12)
- **`PetroDB` needs `/api/v2`:** `Analysis` and `AnalysisRecords` replace `Spot`, `Bulk` and `ProfileSpot`; `sample.analysis()` replaces `spot()` and `bulk()`; uploads store only measured numbers
- **`GrtFe3` is removed:** use `Grt.variant(end_member_method="matrix")`
- **Amphibole Fe³⁺** defaults to the average of the stoichiometric bounds (was Schumacher); see `Amp.variant(fe3_method=...)`
- **`Cld` is on 6 oxygens** (was 12; APFU halve) and **`St` on 46** (was 48)
- `analytical_total` of `Ap`, `Bt`, `Ms` and `Amp` includes F and Cl less their oxygen equivalent
- `df.cations()` no longer returns F and Cl; all accessors convert ppm and ppb columns to wt% first
- New documentation site instead of the walkthrough notebook

### Deprecated
- The `compositions()` builders and the `*_pt()` and site-fraction helpers of `thermobaro` (removed in 0.4.0): give the phases by role

### Fixed
- **Amphibole sites and end-members:** sites are filled in the right order, so tetrahedral Al, Pargasite and Tschermakite are no longer lost
- **`apfu()` and `site_allocations()` dropped cations** because of incomplete or misordered site lists (several minerals and `TC_*` phases)
- **Fe³⁺/Fe²⁺ split** of FeO-only analyses kept `Fe{2+}` at total iron
- **Hydrous minerals with analysed H₂O** were normalised to the anhydrous oxygen basis
- **hpxeos:** wrong oxygen bases or iron handling in `TC_mu`, `TC_ma`, `TC_ctd`, `TC_st` and `TC_sa`; `TC_chl` failed with both FeO and Fe₂O₃
- **Thermodynamic bulk formats:** ppm and molar input was read as wt%; `Perplexbulk()` wrote four times too much `O2` (regenerate old inputs); `NCKFMASHTOCr` and `NCKFMASTOCr` missed oxides; `MAGEMin(db="sb24")` dropped iron; `ppconfig` changes were ignored
- `PetroDB` errors and searches (`delete()`, names with `?`, `#` or `/`, readable `APIError`); `TernaryPlot` drew distorted triangles

## [0.2.4] - 2026-11-10
- `MAGEMin()` supports all databases (`igd`, `igad`, `sb11`, `sb21`, `sb24` added); `ume` includes `Cr2O3` and `CO2`; thermodynamic bulk output sums to 100 for systems without an oxygen component

## [0.2.3] - 2026-09-05
- `calc()` accepts a dict, and ion names such as `Mg{2+}` need no backticks in `calc()` and plot expressions
- `df.mineral.variables(phase)`; `repr()` of a mineral shows abbreviation, cation total and oxygen basis

## [0.2.2] - 2026-09-04
- `calc(new_col, expr)` on all accessors; `df.cations.total_charge()`

## [0.2.1] - 2026-08-29
- `sum()` on all accessors, `df.mineral.stoichiometry_quality()`, and the `mdb` mineral registry

## [0.2] - 2026-08-29
- Mineral fractionation for spherical grains; `mean()`, `reframe()`, `normalize()` and `select()` on all accessors
- `normalized()` renamed to `normalize(to=100.0)`

## [0.1.4] - 2026-07-13
- `dataframe=` option for thermodynamic bulk output; automatic grouping and scaling in profile plots

## [0.1.3] - 2025-12-16
- `mbe` MAGEMin database and `Garnet_TC`; profile plots accept `ax`, `show` and `high`

## [0.1.2] - 2025-11-27
- `PetroDB` client, ternary contours, `plot`, `heatmap` and `boxplot` accessor methods; columns with only `NA` are dropped by default
- Pyroxene recalculation rewritten; `molprop` on all accessors

## [0.1.1] - 2025-10-27
- Initial release
