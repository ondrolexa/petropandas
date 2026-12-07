# Mass Transfer & Compositional Data

The `petropandas._masstransfer` module holds the math behind
`df.bulk.isocon()`, `df.bulk.gresens()` and the `df.bulk` CoDa methods.
Notation is Grant's (1986) throughout: `O` is the original rock
(protolith), `A` the altered rock.

## Results

::: petropandas._masstransfer.IsoconResult

::: petropandas._masstransfer.GresensResult

## Isocon (Grant 1986)

::: petropandas._masstransfer.slope_immobile

::: petropandas._masstransfer.slope_constant_volume

::: petropandas._masstransfer.delta_C

::: petropandas._masstransfer.relative_change

::: petropandas._masstransfer.mass_change

::: petropandas._masstransfer.volume_change

## Gresens (1967) composition-volume

::: petropandas._masstransfer.gresens_x

::: petropandas._masstransfer.gresens_fv_at_zero

::: petropandas._masstransfer.gresens_ratio

::: petropandas._masstransfer.log_volume_factor

## Compositional data (CoDa)

Array functions accept numpy arrays or DataFrames (rows = compositions,
columns = parts). `clr_inv`, `alr_inv`, `ilr_inv`, `sbp_contrast`,
`pivot_sbp` and `helmert_sbp` are also exported from `petropandas`. The
accessor methods (`df.oxides.clr()`, `df.moles.centre()`, `df.bulk.ilr()`, ...)
are documented with the [accessors](accessors.md).

::: petropandas._masstransfer.closure

::: petropandas._masstransfer.perturb

::: petropandas._masstransfer.power

::: petropandas._masstransfer.perturb_diff

::: petropandas._masstransfer.clr

::: petropandas._masstransfer.clr_inv

::: petropandas._masstransfer.alr

::: petropandas._masstransfer.alr_inv

::: petropandas._masstransfer.sbp_contrast

::: petropandas._masstransfer.pivot_sbp

::: petropandas._masstransfer.helmert_sbp

::: petropandas._masstransfer.basis_sbp

::: petropandas._masstransfer.ilr

::: petropandas._masstransfer.ilr_inv

::: petropandas._masstransfer.balance

::: petropandas._masstransfer.aitchison_distance

::: petropandas._masstransfer.centre

::: petropandas._masstransfer.variation_matrix

::: petropandas._masstransfer.total_variance

## Units of the parts

::: petropandas._units
    options:
      members:
        - MASS_FRACTION
        - canonical_unit
        - to_wt_factor
        - split_unit_header
        - infer_unit
        - resolve_units

## Zeros, detection limits and missing values

::: petropandas._censored
    options:
      members:
        - CensoredData
        - parse_cell
        - classify
        - replace_censored
        - multiple_imputation
        - rubin_pool
        - PooledEstimate
        - lrem_values
        - lrda_values
        - censored_normal_fit
