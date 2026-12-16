# Design overview

This section explains **how petropandas is organised and why**. Read it once and the
[API reference](../api/index.md) becomes easy to navigate. For what each calculation
assumes, see [Theory](../theory/index.md); for task recipes, see
[Tutorials](../tutorials/index.md).

## The idea

Microprobe and whole-rock data already live in tables, so petropandas does not invent a
data model. Everything hangs off pandas `DataFrame`/`Series` **accessors**; the maths is
in plain functions; the knowledge about minerals and calibrations is in small, immutable,
stateless objects that you pass to the accessors.

## The pipeline

A mineral analysis is reduced in fixed stages. Each stage is a method you can stop at.

```mermaid
flowchart LR
    A["oxide wt%<br/>df.oxides"] --> B["moles<br/>df.moles"]
    B --> C["APFU<br/>df.cations / df.mineral.apfu"]
    C --> D["site allocation<br/>df.mineral.site_allocations"]
    D --> E["end-members<br/>df.mineral.end_members"]
    C --> F["stoichiometry QC<br/>df.mineral.check_stoichiometry"]
    C --> G["thermobarometers<br/>petropandas.thermobaro"]
```

All mineral-specific stages read one calculation, `Mineral.formula(df)`, which returns a
[`Formula`][petropandas._formula.Formula]. Nothing is computed twice, and a change in, say,
the Fe³⁺ strategy changes every downstream result consistently.

## Layers

| Layer | Purpose | Modules | Page |
|-------|---------|---------|------|
| Tables | element and oxide data, molecular weights, aliases | `_core`, `_units` | [Accessors](accessors.md) |
| Accessors | pandas entry points that clean, convert and delegate | `_accessors`, `_series` | [Accessors](accessors.md) |
| Maths | wt% → moles → APFU → sites → end-members | `_calc`, `_formula` | [Minerals](minerals.md) |
| Knowledge | `Mineral` instances, THERMOCALC phases, IMA symbols | `_minerals`, `hpxeos`, `ima` | [Minerals](minerals.md) |
| Thermobarometry | published calibrations and the machinery to run them | `thermobaro` | [Thermobarometry](thermobaro.md) |
| Whole rock | norms, mass balance, compositional data | `_masstransfer`, `_coda`, `_censored` | [Bulk rock](bulk-masstransfer.md) |
| Edges | file readers, plots, database client | `io`, `_plotting`, `_database` | [I/O, plots, database](io-plotting-db.md) |

## Principles

- **Accessors over objects.** Your DataFrame stays a DataFrame, and results are DataFrames too.
- **Stateless knowledge.** `Mineral` and `Calibration` objects are immutable; use `.variant(...)`
  for a changed copy. They are safe to share between calls and threads.
- **One calculation, many readers.** `Formula` is computed once; everything reads it.
- **Rows are never dropped.** Bad input becomes NaN; a calibration's validity is a flag (`in_range`).
- **Provenance travels.** Results carry units, mineral settings and calibration in `attrs`.
- **Explicit over implicit.** You name the calibration you use; the registry's per-method default is only a documented most-cited pick.

## Where do I find…?

| I need… | Look at |
|---------|---------|
| to add a mineral | [Minerals and formulas](minerals.md) |
| to add a calibration | [Thermobarometry](thermobaro.md) |
| to read a new file format | [Input, plotting and database](io-plotting-db.md) |
