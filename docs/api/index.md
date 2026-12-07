# API Reference

petropandas extends pandas DataFrames with mineral analysis functionality
through registered accessors.

## DataFlow Accessors

These accessors convert between different representations of oxide data.

| Accessor | Input Units | Output | Description |
|----|----|----|----|
| `df.oxides()` | any | wt% | Return oxide columns in weight percent |
| `df.moles()` | any | moles | Return molar proportions |
| `df.apfu(n_oxygens=N)` | any | APFU | Atoms per formula unit with ion-named columns |

All accessors auto-convert from the current unit tracked in
`df.attrs["petro_units"]` (default: `"wt%"`).

| Accessor | Description |
|----|----|
| `df.cations.total_charge()` | Total positive charge per row, summed over ion-named columns |
| `df.<accessor>.calc(new_col, expr)` or `.calc({new_col: expr, ...})` | Add one or more columns computed from `pandas.eval()`-style expressions (later expressions may reference an earlier `new_col`); ion-notation names are auto-quoted, other special-character column names need backtick-quoting |

## Mineral Analysis Accessor

| Accessor | Description |
|----|----|
| `df.mineral.apfu(mineral)` | Compute APFU with Fe<sup>3+</sup>/Fe<sup>2+</sup> splitting; columns ordered by decreasing charge then increasing ionic radius |
| `df.mineral.site_allocations(mineral)` | Allocate cations to crystallographic sites |
| `df.mineral.end_members(mineral)` | Calculate end-member proportions |
| `df.mineral.variables(phase)` | hpxeos `Phase` only: site fractions followed by compositional variables (x, y, z, m, Q, ...), the two stages before end-member proportions |
| `df.mineral.check_stoichiometry(mineral)` | Score analytical quality (0–1) |
| `df.mineral.stoichiometry_quality(mineral)` | Single 0–1 quality score (mean of cation_deviation, site_vacancies, leftover_cations) |

## Bulk Composition Accessor

| Accessor | Description |
|----|----|
| `df.bulk()` | Cleaned copy in wt% |
| `df.bulk.mean(*, groupby=None, weights=None)` | Mean oxide wt%; optional weighted mean |
| `df.bulk.sum(*, groupby=None)` | Sum of oxide wt%; optional groupby |
| `df.bulk.cipw()` | CIPW normative mineralogy |
| `df.bulk.alumina_saturation()` | A/NK and A/CNK molar ratios |
| `df.bulk.oxide_ratios()` | Mg#, Fe<sub>OT</sub>, total alkalis |
| `df.bulk.fractionate(profile, fraction, *, mineral=None, order="core-to-rim")` | Subtract a fractionating mineral, volume-integrated from a radial profile, via molar mass balance |
| `df.bulk.TCbulk()` | THERMOCALC bulk composition |
| `df.bulk.Perplexbulk()` | PerpleX bulk composition |
| `df.bulk.MAGEMin()` | MAGEMin bulk composition (`db`: `ig`, `igd`, `igad`, `mp`, `mpe`, `mb`, `mbe`, `um`, `ume`, `mtl`, `all`, `sb11`, `sb21`, `sb24`) |

## Mass Balance & Compositional Data

| Accessor | Description |
|----|----|
| `df.bulk.isocon(ref, *, frame, immobile=None, ...)` | Grant (1986) isocon: slope, gains/losses, mass and volume change; `frame` is required. Returns `IsoconResult` with `.plot()` / `.barplot()` |
| `df.bulk.gresens(ref, *, density, ref_density=None)` | Gresens (1967) composition-volume relation; `GresensResult` with `.x(fv)`, `.fv_at_zero`, `.log_fv()`, `.plot()` |
| `df.<acc>.closure()` / `clr()` / `alr(ref_part=None)` / `ilr(sbp=None, *, basis="pivot")` | Closure and log-ratio transforms on `df.oxides` (wt%), `df.moles`, `df.cations` (APFU) and `df.bulk` (mixed units scaled to wt%); `basis="helmert"` for Helmert coordinates; invert with `clr_inv`, `alr_inv`, `ilr_inv` |
| `df.<acc>.centre(*, groupby=None)` / `balance(plus, minus)` / `power(alpha)` | Compositional centre (Aitchison mean), balances, powering |
| `df.<acc>.perturb(other)` / `perturb_diff(other)` / `aitchison_distance(other)` | Aitchison-geometry operations against a reference composition |
| `df.<acc>.variation_matrix()` / `total_variance(*, convention)` | Dispersion; `convention` is `"sum"` (E&PG 2019) or `"mean"` (Greenacre et al. 2023) |
| `df.<acc>.amalgamate(groups)` / `subcomposition(parts)` | Sum or select parts (the way to handle structural zeros) |
| `df.<acc>.missing_summary(dl=...)` / `censored(...)` / `replace_zeros(method="mult", *, dl=...)` | Classify zeros, below-detection, negative and missing cells; multiplicative (`"mult"`, `"lognormal"`), log-ratio EM (`"lrem"`) or data augmentation (`"lrda"`), both also imputing missing values with `missing="impute"`, or `"additive"` replacement |
| `df.<acc>.multiple_imputation(m=5, *, dl=..., rng=...)` / `rubin_pool(estimates, variances=None)` | *m* completed copies by log-ratio data augmentation; combine per-copy results by Rubin's rules |
| `df.bulk.part_units()` / `set_units(units)` / `to_units(units)` | Per-part units (wt%, ppm, ppb, ...); read from headers such as `"Rb_ppm"` |

## Example Data

Built-in example datasets available via `petropandas.data`:

```python
from petropandas.data import minerals, grt_profile, bulk, avgpelite
```

| Dataset | Rows | Description |
|----|----|----|
| `minerals` | 315 | Analyses across 21 mineral groups (`Mineral` column) |
| `grt_profile` | 99 | Garnet compositional profile |
| `bulk` | 9 | Bulk rock compositions |
| `avgpelite` | 1 | Average pelite composition |
| `grant1986` | 3 | Migmatite paleosome/melanosome/leucosome (Grant 1986) |
| `leitch_day1990` | 21 | Bralorne vein wall rocks with SG and distance (Leitch & Day 1990) |
| `potdevin1993` | 2 | Rouergue gabbro and mylonite (Potdevin 1993) |
| `riverin_hodgson1980` | 17 | Millenbach alteration facies means with densities (Riverin & Hodgson 1980) |
| `ague_vanharen1996` | 13 | Wepawaug marbles, unaltered/altered, traces in ppm (Ague & van Haren 1996) |

## Modules

| Page | Contents |
|----|----|
| [accessors](accessors.md) | `df.oxides`, `df.moles`, `df.cations`, `df.mineral`, `df.bulk` and the Series accessor |
| [minerals](minerals.md) | `Mineral`, the IMA mineral instances, `mdb` and the THERMOCALC `hpxeos` phases |
| [calc](calc.md) | pure functions behind the accessors: unit conversion, valence, norms |
| [masstransfer](masstransfer.md) | isocon, Gresens and compositional-data functions and result classes |
| [plotting](plotting.md) | `ScatterPlot`, `TernaryPlot`, `ProfilePlot`, `IsoconPlot`, `GainLossPlot`, `GresensPlot` |
| [database](database.md) | `PetroDB` REST client and its data model |
