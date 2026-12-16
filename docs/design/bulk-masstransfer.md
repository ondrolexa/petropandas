# Bulk rock and mass transfer

Whole-rock work is in [`df.bulk`][petropandas._accessors.BulkAccessor], with its maths in separate modules so
it can be tested and used without the accessor.

## Layers

| Piece | Module | Role |
|-------|--------|------|
| `BulkAccessor` | `_accessors` | cleans mixed wt%/ppm data and calls the functions below |
| ratios, alumina saturation, fractionation | `_calc`, `BulkAccessor` |
| CIPW norm (Standard Igneous Norm) | `_cipw`, `BulkAccessor.cipw` | single-sample derived quantities |
| Isocon, Gresens | `_masstransfer` | mass-balance math and the result dataclasses |
| Closure, log-ratios, centre, distances | `_coda` (`_CodaMixin`) | compositional-data analysis |
| Zeros and detection limits | `_censored` (`CensoredData`) | censored data, imputation, Rubin pooling |

`BulkAccessor.isocon()`, `.gresens()` and the CoDa methods are thin wrappers.

## Result objects

[`IsoconResult`][petropandas._masstransfer.IsoconResult] and
[`GresensResult`][petropandas._masstransfer.GresensResult] are dataclasses that hold the numbers
(slope, gains and losses, mass and volume change) and know how to plot themselves
(`.plot()`, `.barplot()`), using [`IsoconPlot`, `GainLossPlot`, `GresensPlot`](io-plotting-db.md).

The **reference frame** is explicit: `isocon(..., frame=...)` has no default, because the
answer depends on what is assumed conserved. Grant's alphabet is used internally (O original, A altered).

## Mixed units

Bulk tables mix oxides in wt% with trace elements in ppm. Per-part units are read from headers
such as `Rb_ppm` or from `df.attrs["petro_part_units"]` and scaled to wt% before any calculation;
lab readers (`petropandas.io`) fill these automatically along with detection limits.

Theory and references: [Bulk rock](../theory/bulk-rock.md), [Mass balance](../theory/mass-balance.md),
[Compositional data](../theory/compositional-data.md).
