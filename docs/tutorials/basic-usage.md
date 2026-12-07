# Basic usage

petropandas adds **accessors** to `pandas.DataFrame`: everything is a method on
`df.oxides`, `df.moles`, `df.cations`, `df.mineral` or `df.bulk`, so the usual pandas
tools (reading files, filtering, grouping, plotting) keep working alongside.

| Accessor | Use it for |
|----|----|
| `df.oxides` | oxide wt% utilities: sorting, normalising, selecting, Fe³⁺/Fe²⁺ splitting |
| `df.moles` | molar proportions |
| `df.cations` | cations per formula unit on an oxygen or cation basis |
| `df.mineral` | mineral formulas, site allocation, end-members, stoichiometry checks |
| `df.bulk` | whole-rock tools: norms, thermodynamic software input, mass balance |

## Loading data

Any DataFrame with oxide columns works: read your own data with `pd.read_csv`,
`pd.read_excel`, `pd.read_clipboard`, … (petropandas re-exports `pd`). The examples
use the bundled datasets in `petropandas.data`.

```python
from petropandas import pd
from petropandas.data import minerals

minerals[
    ["Analysis_ID", "Mineral", "Rock_Type", "SiO2", "Al2O3", "FeO", "MgO"]
].head()
```

<!-- output -->
``` { .text .output }
  Analysis_ID Mineral       Rock_Type   SiO2  Al2O3    FeO   MgO
0   GA-PEL-01  Garnet  Pelitic Schist  37.10  21.47  33.07  3.15
1   GA-PEL-02  Garnet  Pelitic Schist  37.20  21.08  33.42  2.96
2   GA-PEL-03  Garnet  Pelitic Schist  36.96  21.23  33.27  3.27
3   GA-PEL-04  Garnet  Pelitic Schist  37.42  21.29  33.58  3.08
4   GA-PEL-05  Garnet  Pelitic Schist  37.17  21.48  33.47  3.17
```
<!-- /output -->

`minerals` holds 315 microprobe analyses of 21 mineral groups, named in the
`Mineral` column.

## Cleaning and oxide columns

Calling an accessor returns a cleaned copy: only the recognised formula columns,
with whitespace stripped, common aliases renamed (`FeOt` → `FeO`, `Fe2O3T` →
`Fe2O3`, `H2O+` → `H2O`, …), missing values set to 0 and negative values clipped.

```python
raw = pd.DataFrame(
    {
        "SiO2 ": [36.9],
        "Al2O3": [21.1],
        "FeOt": [33.4],
        "MgO": [3.1],
        "CaO": [-0.01],
    }
)
raw.oxides()
```

<!-- output -->
``` { .text .output }
   SiO2  Al2O3   FeO  MgO  CaO
0  36.9   21.1  33.4  3.1  0.0
```
<!-- /output -->

`sorted()` reorders the columns in standard petrological order (SiO₂ first,
volatiles last):

```python
df = minerals.oxides.sorted()
df.head(3)
```

<!-- output -->
``` { .text .output }
    SiO2  TiO2  Al2O3    FeO  Fe2O3   MnO   MgO   CaO  Na2O   K2O  Cr2O3  ZnO
0  37.10  0.05  21.47  33.07   0.19  3.33  3.15  1.47  0.01  0.01   0.02  0.0
1  37.20  0.04  21.08  33.42   0.17  3.11  2.96  1.56  0.01  0.01   0.02  0.0
2  36.96  0.05  21.23  33.27   0.18  3.14  3.27  1.50  0.01  0.01   0.02  0.0
```
<!-- /output -->

## Selecting rows

`select()` picks rows by index label, a list of labels, a boolean mask, or — with
`on=` — by searching a text column:

```python
g = minerals.oxides.select("Garnet", on="Mineral")
g.oxides.sorted().head(3)
```

<!-- output -->
``` { .text .output }
    SiO2  TiO2  Al2O3    FeO  Fe2O3   MnO   MgO   CaO  Na2O   K2O  Cr2O3  ZnO
0  37.10  0.05  21.47  33.07   0.19  3.33  3.15  1.47  0.01  0.01   0.02  0.0
1  37.20  0.04  21.08  33.42   0.17  3.11  2.96  1.56  0.01  0.01   0.02  0.0
2  36.96  0.05  21.23  33.27   0.18  3.14  3.27  1.50  0.01  0.01   0.02  0.0
```
<!-- /output -->

## Units and conversions

The unit a DataFrame is in is tracked in `df.attrs["petro_units"]` (`"wt%"`,
`"moles"`, `"apfu"`). The callable accessors convert from whatever the data are
in, so conversions chain and round-trip:

```python
m = g.moles()
m.attrs["petro_units"]
```

<!-- output -->
``` { .text .output }
moles
```
<!-- /output -->

```python
m[["SiO2", "Al2O3", "FeO", "MgO", "CaO"]].round(4).head(3)
```

<!-- output -->
``` { .text .output }
    SiO2  Al2O3    FeO    MgO    CaO
0  0.618  0.211  0.460  0.078  0.026
1  0.619  0.207  0.465  0.073  0.028
2  0.615  0.208  0.463  0.081  0.027
```
<!-- /output -->

```python
g.oxides().moles().oxides().round(2).head(3)
```

<!-- output -->
``` { .text .output }
    SiO2  TiO2  Al2O3  Cr2O3  Fe2O3    FeO   MnO   MgO   CaO  Na2O   K2O  ZnO
0  37.10  0.05  21.47   0.02   0.19  33.07  3.33  3.15  1.47  0.01  0.01  0.0
1  37.20  0.04  21.08   0.02   0.17  33.42  3.11  2.96  1.56  0.01  0.01  0.0
2  36.96  0.05  21.23   0.02   0.18  33.27  3.14  3.27  1.50  0.01  0.01  0.0
```
<!-- /output -->

Cations per formula unit need a normalisation basis — a number of oxygens or a
number of cations:

```python
g.cations(n_oxygens=12).head(3)
```

<!-- output -->
``` { .text .output }
   Si{4+}  Ti{4+}  Al{3+}  Cr{3+}  Fe{3+}  Fe{2+}  ...  Ca{2+}  Na{+}   K{+}  Zn{2+}    F   Cl
0   2.983   0.003   2.035   0.001   0.011   2.224  ...   0.127  0.002  0.001     0.0  0.0  0.0
1   3.004   0.002   2.006   0.001   0.010   2.257  ...   0.135  0.002  0.001     0.0  0.0  0.0
2   2.982   0.003   2.019   0.001   0.011   2.245  ...   0.130  0.002  0.001     0.0  0.0  0.0

[3 rows x 14 columns]
```
<!-- /output -->

```python
g.cations(n_cations=8).head(3)
```

<!-- output -->
``` { .text .output }
   Si{4+}  Ti{4+}  Al{3+}  Cr{3+}  Fe{3+}  Fe{2+}  ...  Ca{2+}  Na{+}   K{+}  Zn{2+}    F   Cl
0   2.987   0.003   2.037   0.001   0.012   2.226  ...   0.127  0.002  0.001     0.0  0.0  0.0
1   3.009   0.002   2.009   0.001   0.010   2.260  ...   0.135  0.002  0.001     0.0  0.0  0.0
2   2.982   0.003   2.018   0.001   0.011   2.245  ...   0.130  0.002  0.001     0.0  0.0  0.0

[3 rows x 14 columns]
```
<!-- /output -->

Column names use ion notation with explicit charge (`Si{4+}`, `Fe{2+}`, `Na{+}`).
`total_charge()` sums the positive charge, a quick charge-balance check:

```python
g.cations(n_oxygens=12).cations.total_charge().head(3)
```

<!-- output -->
``` { .text .output }
0    24.0
1    24.0
2    24.0
```
<!-- /output -->

APFU can be converted back to oxide wt% with the ratios preserved:

```python
g.cations(n_oxygens=12).oxides().round(2).head(3)
```

<!-- output -->
``` { .text .output }
    SiO2  TiO2  Al2O3  Cr2O3  Fe2O3    FeO   MnO   MgO   CaO  Na2O   K2O  ZnO
0  37.10  0.05  21.47   0.02   0.19  33.07  3.33  3.15  1.47  0.01  0.01  0.0
1  37.20  0.04  21.08   0.02   0.17  33.42  3.11  2.96  1.56  0.01  0.01  0.0
2  36.96  0.05  21.23   0.02   0.18  33.27  3.14  3.27  1.50  0.01  0.01  0.0
```
<!-- /output -->

## Fe³⁺/Fe²⁺ and other oxide utilities

`split_valence()` splits an element into its low- and high-charge oxides from
stoichiometry, by the charge-balance method of Droop (1987) or the oxygen-excess
method of Schumacher (1991). Arguments: element, method, oxygens, ideal cations.
These analyses already report Fe₂O₃, so we first merge all iron into FeO with
`reduce()` and then recalculate the split:

```python
total_fe = g.oxides.reduce()
pd.concat(
    {
        method: total_fe.oxides.split_valence("Fe", method, 12, 8)[
            ["FeO", "Fe2O3"]
        ]
        for method in ("droop", "schumacher")
    },
    axis=1,
).head(5)
```

<!-- output -->
``` { .text .output }
    droop        schumacher
      FeO  Fe2O3        FeO  Fe2O3
0  33.241  0.000     33.241  0.000
1  33.573  0.000     33.573  0.000
2  33.358  0.222     33.358  0.222
3  33.778  0.000     33.778  0.000
4  33.602  0.089     33.602  0.089
```
<!-- /output -->

Other oxide utilities:

- `reduce()` merges Fe₂O₃ into FeO (all iron as Fe²⁺);
- `oxidize(o_excess)` splits FeO the THERMOCALC way, Fe₂O₃ = 2 × excess oxygen;
- `apatite_correction()` removes the CaO bound in apatite and sets P₂O₅ to zero;
- `normalize(to=100)` rescales every row to a fixed total.

```python
g.oxides.reduce().oxides.normalize().round(2).head(3)
```

<!-- output -->
``` { .text .output }
    SiO2  TiO2  Al2O3  Cr2O3    FeO   MnO   MgO   CaO  Na2O   K2O  ZnO
0  37.16  0.05  21.50   0.02  33.29  3.33  3.15  1.47  0.01  0.01  0.0
1  37.36  0.04  21.17   0.02  33.72  3.12  2.97  1.57  0.01  0.01  0.0
2  37.10  0.05  21.31   0.02  33.56  3.15  3.28  1.51  0.01  0.01  0.0
```
<!-- /output -->

## Averages, sums and computed columns

`mean()` and `sum()` work in the data's current units, optionally per group or
weighted (by a column name or an array of weights):

```python
minerals.oxides.mean(groupby="Mineral").round(2).head()
```

<!-- output -->
``` { .text .output }
             SiO2  TiO2  Al2O3  Cr2O3  Fe2O3    FeO  ...    CaO  Na2O   K2O   ZnO     F    Cl
Mineral                                              ...
Amphibole   51.76  0.43   7.84   0.02   1.10  10.80  ...   7.85  2.93  0.36  0.00  0.10  0.03
Augite      52.52  0.30   3.72   0.06   0.86   8.83  ...  20.63  0.79  0.01  0.00  0.00  0.00
Biotite     35.18  2.61  16.90   0.01   0.39  22.05  ...   0.05  0.18  9.07  0.00  0.28  0.06
Chlorite    26.51  0.03  21.40   0.04   0.20  23.34  ...   0.05  0.02  0.01  0.00  0.06  0.01
Chloritoid  24.69  0.12  40.90   0.03   1.12  16.14  ...   0.03  0.02  0.01  0.03  0.04  0.01

[5 rows x 14 columns]
```
<!-- /output -->

`calc()` adds columns computed from `pandas.eval()` expressions. Ion names need no
quoting, and later expressions may use earlier results:

```python
apfu = g.cations(n_oxygens=12)
apfu.cations.calc({"XMg": "Mg{2+} / (Mg{2+} + Fe{2+})", "XMg100": "100 * XMg"})[
    ["XMg", "XMg100"]
].head(3)
```

<!-- output -->
``` { .text .output }
     XMg  XMg100
0  0.145  14.515
1  0.136  13.635
2  0.149  14.908
```
<!-- /output -->

`reframe()` returns exactly the requested columns, in that order, filling missing
ones with zero — handy before exporting to software with a fixed component list:

```python
g.oxides.reframe(["SiO2", "Al2O3", "FeO", "MgO", "Cr2O3"]).head(3)
```

<!-- output -->
``` { .text .output }
    SiO2  Al2O3    FeO   MgO  Cr2O3
0  37.10  21.47  33.07  3.15   0.02
1  37.20  21.08  33.42  2.96   0.02
2  36.96  21.23  33.27  3.27   0.02
```
<!-- /output -->

## Single columns

The Series accessor `series.mineral` works on one column at a time:

```python
s = g["FeO"]
s.mineral.is_oxide, s.mineral.element, round(s.mineral.molecular_weight, 3)
```

<!-- output -->
``` { .text .output }
(True, 'Fe', 71.844)
```
<!-- /output -->

## Next steps

- [Mineral recalculations](mineral-recalculations.md): structural formulas and end-members
- [Mineral plots](mineral-plots.md): profiles, ternary and scatter diagrams
- [Bulk rock calculations](bulk-rock.md): norms and thermodynamic software input
