# Minerals

The built-in [`Mineral`][petropandas._minerals.Mineral] instances, each a bundle of normalisation basis,
ideal cation total and Fe³⁺ method (how these are used: [Formula recalculation](formula-recalculation.md)).
All are importable from `petropandas` and collected in the registry `mdb`. The API of the base class is
in the [API reference](../api/minerals.md).

## Instances

| Instance | O | Cations | Fe³⁺ method |
|----------|---|---------|-------------|
| `Grt` | 12 | 8 | Droop (`end_member_method="matrix"` for matrix-inversion end-members) |
| `Fsp` | 8 | 5 | — |
| `Cpx` | 6 | 4 | Droop |
| `Opx` | 6 | 4 | Droop |
| `Ms` | 11 | 7 | — |
| `Bt` | 11 | 7 | — |
| `St` | 46 | — | — |
| `Chl` | 14 \* | — | — |
| `Ep` | 12.5 | 8 | FeO → Fe<sub>2</sub>O<sub>3</sub> |
| `Amp` | 23 | 15 | average of stoichiometric bounds |
| `Ttn` | 5 | 3 | FeO → Fe<sub>2</sub>O<sub>3</sub> |
| `Cld` | 6 | 4 | Droop |
| `Crd` | 18 | 11 | — |
| `Ilm` | 3 | 2 | Droop |
| `Spl` | 4 | 3 | Droop |
| `Mag` | 4 | 3 | Droop (a named `Spl`) |
| `Zrn` | 4 | 2 | — |
| `Rt` | 2 | 1 | — |
| `Qz` | 2 | 1 | — |
| `Ap` | — \*\* | 8 | — |
| `Ol` | 4 | 3 | — |
| `Pl` | 8 | 5 | — (a named `Fsp`) |
| `Kfs` | 8 | 5 | — (a named `Fsp`) |
| `Cc` | — \*\* | 1 | — |
| `Dol` | — \*\* | 2 | — |

The oxygens are those of anhydrous analyses; with H₂O a hydrous mineral uses its whole formula, see
[Formula recalculation](formula-recalculation.md#analysed-h2o).

\* Chlorite uses 28-charge normalisation (`n_oxygens=14` effective).

\*\* Normalised to a number of cations (`n_cations`), because the anions (OH, F, Cl, CO<sub>3</sub>) are not all
measured. Apatite scales F and Cl by the same factor as the cations and carbonates are scored without CO<sub>2</sub>.
`Cc.variant(n_cations=2)` changes the basis.

## Special cases

- **Garnet.** End-members are allocated sequentially (Locock 2008) by default. `Grt.variant(end_member_method="matrix")` instead solves
  all six at once by least squares on the cations with total iron (Walters 2022), which tells andradite from grossular without
  a Fe³⁺ estimate; formulas and sites are the same for both.
- **Spinel.** Fe₂O₃ is merged into FeO before the Droop split (inverse-spinel model).
- **Epidote and titanite.** All FeO is converted to Fe₂O₃ before normalisation, unlike the Droop-based minerals.
- **Staurolite.** `ideal_cations=29.5` approximates the typical partial vacancy of the divalent Y site (the
  crystallographic maximum is 30: T = 8, M = 18, Y = 4). The basis is 46 O without H₂O and 48 O with it.
- **Chlorite.** 28-charge normalisation, shared by `Chl` and the THERMOCALC `TC_chl`.
- **Amphibole.** The group (calcic, sodic-calcic, sodic) follows the Na share of the B site (Hawthorne et al. 2012);
  the Fe³⁺ estimate is a choice, see [Formula recalculation](formula-recalculation.md#3-ferric-iron).
- **Aliases.** `Mag`, `Pl` and `Kfs` are named variants of `Spl` and `Fsp`. `Fsp` is the generic feldspar (ternary,
  perthitic or unidentified); `Pl` and `Kfs` only add the name, and the results are identical.

## Registry

`mdb` looks minerals up by name or IMA abbreviation (case-insensitive): `mdb.by_name("garnet")`,
`mdb.by_abbreviation("GRT")`, `mdb.names`, `mdb.abbreviations`. IMA symbols for any mineral name are in `petropandas.ima`.

## References

- Hawthorne, F. C. et al. (2012) *American Mineralogist* 97, 2031–2048.
- Warr, L. N. (2021) IMA–CNMNC approved mineral symbols. *Mineralogical Magazine* 85, 291–320.
