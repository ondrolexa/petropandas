# Accessors

Accessors are the user-facing surface of petropandas. They are registered on import
(`import petropandas`) and defined in `_accessors.py`; the one-column counterpart is in
`_series.py`.

## The family

```mermaid
classDiagram
    class _CleaningAccessor {
        cleans input
        mean()
        reframe()
    }
    class _BaseAccessor {
        normalize()
        sum()
        select()
        calc()
    }
    _CleaningAccessor <|-- _BaseAccessor
    _CleaningAccessor <|-- MineralAccessor
    _BaseAccessor <|-- OxidesAccessor
    _BaseAccessor <|-- MolesAccessor
    _BaseAccessor <|-- CationsAccessor
    _BaseAccessor <|-- ElementsAccessor
    _BaseAccessor <|-- BulkAccessor
```

| Accessor | Unit it works in | Purpose |
|----------|------------------|---------|
| [`df.oxides`][petropandas._accessors.OxidesAccessor] | wt% | clean oxide data; sort, normalise, split or merge Fe valences |
| [`df.moles`][petropandas._accessors.MolesAccessor] | moles | molar proportions |
| [`df.cations`][petropandas._accessors.CationsAccessor] | APFU | cations per formula unit on an oxygen or cation basis |
| [`df.elements`][petropandas._accessors.ElementsAccessor] | wt% / ppm | element contents, trace elements |
| [`df.mineral`][petropandas._accessors.MineralAccessor] | wt% in | structural formula, sites, end-members, QC for a given `Mineral` |
| [`df.bulk`][petropandas._accessors.BulkAccessor] | wt% / ppm | whole-rock tools: norms, ratios, thermodynamic input, mass balance |

## Calling versus methods

`df.oxides()` (the **call**) returns a cleaned copy. `df.oxides.select(...)`, `.mean()`, …
(the **methods**) clean first, then operate. Cleaning strips whitespace, renames aliases
(`FeOt` → `FeO`), keeps only recognised columns, fills missing values with 0 and clips
negatives.

## Unit tracking

The current unit is in `df.attrs["petro_units"]`. Callable accessors convert from any unit
to their own, so `df.oxides().moles().oxides()` round-trips. `mean()` and `reframe()` are shared by
all accessors and keep the data in the unit they find. Details: [Core concepts](../getting-started/concepts.md#2-units-are-tracked).

## Compositional data

`OxidesAccessor`, `MolesAccessor`, `CationsAccessor` and `BulkAccessor` mix in
`_CodaMixin` (closure, log-ratios, centre, zeros and detection limits). See
[Bulk rock and mass transfer](bulk-masstransfer.md).

## Series accessor

`series.oxide` / `series.mineral` ([`MineralSeriesAccessor`][petropandas._series.MineralSeriesAccessor])
run the per-mineral calculations on a single column or row. Use them when your data are not
a table.
