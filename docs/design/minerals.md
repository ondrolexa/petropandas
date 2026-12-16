# Minerals and formulas

## `Mineral`: knowledge as a value

A [`Mineral`][petropandas._minerals.Mineral] is an immutable, stateless bundle of class
attributes: oxygen basis (`n_oxygens` or `n_cations`), `ideal_cations`, `valence_splits`,
`site_definitions`, the analytical-total range and end-member formulas. The built-in ones
(`Grt`, `Cpx`, `Amp`, `Fsp`, `Bt`, …) are instances in `_minerals.py`, exported from the package and
collected in the registry `mdb`.

Strategies are **fields**, not subclasses. `fe3` (how ferric iron is estimated) and `occupancy`
(how Mg-Fe are distributed) are changed by derivation:

```python
Grt.variant(fe3="none")      # a new object; Grt itself is untouched
```

## `Formula`: the one calculation

`Mineral.formula(df)` (or `df.mineral.formula(Grt)`) runs the structural-formula calculation once and
returns a [`Formula`][petropandas._formula.Formula] with these stages:

```mermaid
flowchart LR
    ox["oxides<br/>(cleaned wt%)"] --> tot["total"]
    ox --> ionsraw["ions_raw<br/>(normalised, Fe as given)"]
    ionsraw --> ions["ions<br/>(Fe3+ estimated)"]
    ions --> sites["sites<br/>(site allocation)"]
```

`apfu`, `site_allocations`, `end_members`, the stoichiometry checks, the hpxeos phases and
the thermobarometer inputs are all views of this object. How each stage is computed is in
[Formula recalculation](../theory/formula-recalculation.md).

## THERMOCALC phases (`hpxeos`)

`petropandas.hpxeos` ports real THERMOCALC activity-composition axfiles. A
[`Phase`][petropandas.hpxeos.base.Phase] is a `Mineral` subclass that adds the
site fraction → compositional variable → end-member polynomial pipeline. The `metapelite`, `metabasite`
and `igneous` sub-packages hold only the axfile-specific formulas (phases shared between axfiles
are re-used). A `TC_<abbrev>` instance works with the same `df.mineral.*` methods as `Grt`.
See [THERMOCALC a-x models](../theory/thermocalc-ax.md).

## IMA symbols

`petropandas.ima` is a stand-alone, standard-library-only module (a copy is kept by
petrodb) that turns any mineral name or abbreviation into its IMA symbol and back, with typo
correction. The data are generated from the hand-checked tables in `scripts/ima/`.

## Adding a mineral

1. Define the `Mineral` subclass instance in `_minerals.py`.
2. Export it from `__init__.py`.
3. Add fixtures to `tests/conftest.py`.
