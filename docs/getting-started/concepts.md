# Core concepts

Four ideas explain almost everything in petropandas. Once you know them, the API is
predictable.

## 1. Everything is an accessor

petropandas adds **accessors** to `pandas.DataFrame` (and `Series`). There is no separate
data object: your data stay a DataFrame, and pandas tools (filtering, grouping,
`read_csv`, …) keep working next to petropandas.

| Accessor       | Works on                              | Typical use |
|----------------|---------------------------------------|-------------|
| `df.oxides`    | oxide columns in wt%                  | clean, select, normalise, Fe³⁺/Fe²⁺ split |
| `df.moles`     | molar proportions                     | convert, mean |
| `df.cations`   | cations per formula unit (APFU)       | oxygen- or cation-basis recalculation |
| `df.elements`  | element contents (ppm, wt%)           | trace elements |
| `df.mineral`   | oxide analyses of one mineral         | structural formula, sites, end-members, QC |
| `df.bulk`      | whole-rock analyses                   | norms, ratios, mass balance, compositional data |

Calling an accessor, `df.oxides()`, returns a **cleaned copy**; methods, `df.oxides.select(...)`,
act on that cleaned view. See [Design: accessors](../design/accessors.md).

## 2. Units are tracked

A DataFrame carries its current unit in `df.attrs["petro_units"]`: `"wt%"` →
`"moles"` → `"apfu"`. The callable accessors convert from wherever the data are, so
conversions chain and round-trip:

```python
df.oxides().moles().oxides()           # back to wt%
df.cations(n_oxygens=12).oxides()      # APFU back to wt%, ratios preserved
```

Per-column units such as ppm live in `df.attrs["petro_part_units"]` or in a header
suffix (`Zr_ppm`), and every accessor scales them to wt% first. A column without a recorded
unit is wt%, except in `df.bulk` and `df.elements`, which take bare element names as ppm.

## 3. Minerals are objects

A [`Mineral`][petropandas._minerals.Mineral] (`Grt`, `Cpx`, `Amp`, `Fsp`, …) is an immutable
bundle of what is known about a mineral group: oxygen basis, ideal cations, Fe³⁺ strategy, sites
and end-member formulas. It holds no data, so reuse it freely. To change a setting, derive a copy:

```python
Grt.variant(fe3="none")   # garnet with all iron as Fe2+
```

Pass the mineral to `df.mineral.apfu(Grt)`, `.site_allocations(Grt)`,
`.end_members(Grt)` or `.check_stoichiometry(Grt)`. THERMOCALC phases (`TC_g`, …) are also
minerals and work the same way. See [Design: minerals](../design/minerals.md).

## 4. Column names follow one convention {#column-names}

| Kind                   | Form                       | Example |
|------------------------|----------------------------|---------|
| oxide                  | formula string             | `SiO2`, `FeO`, `Fe2O3` |
| ion (APFU)             | element with explicit charge | `Fe{2+}`, `Fe{3+}`, `Si{4+}`, `Na{+}` |
| structural formula     | `(site, ion)` tuple         | `("Z", "Si{4+}")`, `("X", "Fe{2+}")` |
| plot axis              | `pandas.eval()` expression  | `"Prp+Sps"`, `"Fe{2+}/(Fe{2+}+Mg{2+})"` |

Common aliases are renamed on cleaning (`FeOt` → `FeO`, `H2O+` → `H2O`). Use ion names in
expressions without quoting; other special characters need backticks.

## Results never lose rows

Calculations keep your rows: invalid input yields NaN, thermobarometers return an
`in_range` flag instead of dropping a row, and results carry their provenance (calibration,
mineral settings, units) in `df.attrs`.

## Next

- [Quickstart](quickstart.md) if you have not run it yet.
- [Design](../design/index.md): how the pieces are organised.
- [Theory](../theory/index.md): what each calculation assumes, with references.
