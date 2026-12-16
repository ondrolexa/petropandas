# Minerals

All mineral classes and instances are importable from the top-level package.

## Base Class

::: petropandas._minerals.Mineral

## Formula

`Mineral.formula(df)` (or `df.mineral.formula(mineral)`) computes the structural
formula once; `apfu`, `site_allocations`, `end_members`, the stoichiometry checks,
hpxeos phases and the thermobarometer inputs all read it. Strategies such as the
Fe³⁺ estimate (`fe3`) and the Mg-Fe distribution (`occupancy`) are fields of the
immutable mineral: `Grt.variant(fe3="none")` returns a changed copy. See
[Design → Minerals and formulas](../design/minerals.md).

::: petropandas._formula.Formula

## IMA Mineral Instances

The pre-configured [`Mineral`][petropandas._minerals.Mineral] instances (`Grt`, `Fsp`, `Cpx`, `Opx`, `Ms`, `Bt`,
`St`, `Chl`, `Ep`, `Amp`, `Ttn`, `Cld`, `Crd`, `Ilm`, `Spl`, `Mag`, `Zrn`, `Rt`, `Qz`, `Ap`, `Ol`, `Pl`, `Kfs`, `Cc`, `Dol`)
use IMA-standard abbreviations. Their oxygen basis, cations and Fe³⁺ method are tabulated in
[Theory → Minerals](../theory/minerals.md#instances).

## Mineral Registry

`mdb` is a ready-made registry over the built-in instances (not the
`hpxeos` phases below):

```python
from petropandas import mdb

list(mdb.all())
mdb.names
mdb.abbreviations
mdb.by_name("garnet")        # case-insensitive
mdb.by_abbreviation("GRT")   # case-insensitive
```

::: petropandas._minerals.MineralDatabase

## THERMOCALC a-x Models (`hpxeos`)

THERMOCALC activity-composition (a-x) solution models live in the
`petropandas.hpxeos` subpackage, transcribed directly from real THERMOCALC
axfiles. Three phase sets are available — `petropandas.hpxeos.metapelite`,
`petropandas.hpxeos.metabasite`, and `petropandas.hpxeos.igneous` — each
built on the shared [`Phase`][petropandas.hpxeos.base.Phase] base class (itself
a [`Mineral`][petropandas._minerals.Mineral] subclass), and each exposing
pre-configured `TC_<abbreviation>` instances ready for `df.mineral.*`:

```python
from petropandas.hpxeos.metapelite import TC_g

df.mineral.apfu(TC_g)
df.mineral.end_members(TC_g)
```

Phases with order-disorder variables not recoverable from bulk composition
(e.g. Biotite's `Q`, Augite's `Qfm`/`Qal`) accept an
`order_parameters` dict, forwarded via
`df.mineral.end_members(mineral, order_parameters={...})`.

::: petropandas.hpxeos.base.Phase

### Phase Sets

The phases of the three datasets (`hpxeos.metapelite`, `hpxeos.metabasite`, `hpxeos.igneous`), with their `TC_<abbrev>`
instances and end-members, are tabulated in [Theory → THERMOCALC a-x models](../theory/thermocalc-ax.md#phase-sets).
