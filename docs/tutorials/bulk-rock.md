# Bulk rock calculations

**You will learn** to read laboratory reports, compute oxide ratios, alumina saturation and CIPW norms, plot
classification diagrams, average EPMA areas, write input for thermodynamic software and remove a fractionating mineral.

!!! info "Background"
    Definitions and references: [Theory → Bulk rock](../theory/bulk-rock.md). Mass balance and compositional data have
    their own tutorials: [Mass balance](mass-balance.md) and [Compositional data](compositional-data.md).

The `df.bulk` accessor holds the whole-rock tools and everything on `df.oxides` (`mean()`, `normalize()`, `select()`, …).

## Whole-rock analyses

`cipw_almishwat2015` holds 119 whole-rock analyses of volcanic and plutonic rocks from textbook compilations, with the
norm published with them ([Al-Mishwat, 2015](../theory/bulk-rock.md#references)). The tutorial uses the oxides:

```python
from petropandas import Grt, ScatterPlot, TernaryPlot, pd
from petropandas.data import bulk, cipw_almishwat2015, grt_profile

oxides = ["SiO2", "TiO2", "Al2O3", "Fe2O3", "FeO", "MnO", "MgO", "CaO", "Na2O", "K2O", "P2O5"]
rocks = cipw_almishwat2015.set_index("Sample")[["Type", *oxides]]
rocks["Type"] = rocks["Type"].map({"V": "volcanic", "P": "plutonic"})
rocks[["Type", "SiO2", "Al2O3", "FeO", "Fe2O3", "MgO", "CaO"]].head()
```

<!-- output -->
``` { .text .output }
              Type   SiO2  Al2O3   FeO  Fe2O3    MgO    CaO
Sample
BARK1     plutonic  42.80  10.15  9.90   2.71  13.10  12.27
BARK2     plutonic  75.20  12.27  1.89   0.63   0.27   0.81
HORNBLND  plutonic  48.40   7.27  9.53   2.44  15.86  11.25
MC-14     volcanic  50.22  15.14  8.27   3.64   7.18  10.07
MC-15     volcanic  50.80  15.25  7.23   2.91   8.27   9.83
```
<!-- /output -->

## Reading laboratory reports

`petropandas.io` reads geochemical reports as commercial labs issue them:
`read_bureau_veritas()` (also `read_acme()`) for Bureau Veritas / ACME CSV files
and `read_actlabs()` for Actlabs Excel reports (`.xlsx` and legacy `.xls`). Only
the client samples are returned; standards, duplicates and blanks are skipped.
Values below the detection limit stay as `"<dl"` strings:

```python
from petropandas import io
from petropandas.data import reports

rep = io.read_bureau_veritas(reports["bureau_veritas_report.csv"])
rep[["SiO2", "Cr2O3", "LOI", "Total", "Rb", "S", "Ni", "Ni_AQ200", "Au_AQ200"]]
```

<!-- output -->
``` { .text .output }
         SiO2   Cr2O3  LOI  Total     Rb      S     Ni  Ni_AQ200 Au_AQ200
Sample
G-1     73.91  <0.002  0.8  99.95  271.3  <0.02    <20       0.5     <0.5
B-2     47.50   0.045  1.6  99.96    5.2   0.08  120.0     118.0      2.1
```
<!-- /output -->

`Ni` is reported twice, by fusion (LF200) and by aqua regia (AQ200). The
aqua-regia package re-reports an analyte of the fusion, so it is a secondary
package: all of its columns get the method as a suffix (`Ni_AQ200`, `Au_AQ200`)
and stay out of the composition. The units, detection limits and methods of the columns, and
the report metadata, travel in `attrs`:

```python
rep.attrs["petro_source"]
```

<!-- output -->
``` { .text .output }
{'file': 'bureau_veritas_report.csv', 'lab': 'Bureau Veritas Commodities Canada Ltd.', 'client': 'Example University', 'date': '30-Jan-2014', 'job': 'VAN00000001', 'n_samples': '2', 'project': 'DEMO', 'received': '31-Dec-2013'}
```
<!-- /output -->

```python
pd.DataFrame(
    {key: rep.attrs[f"petro_{key}"] for key in ("part_units", "dl", "methods")}
).tail(6)
```

<!-- output -->
``` { .text .output }
         part_units    dl methods
Rb              ppm  0.10   LF200
Zr              ppm  0.10   LF200
C               wt%  0.02   TC000
S               wt%  0.02   TC000
Ni_AQ200        ppm  0.10   AQ200
Au_AQ200        ppb  0.50   AQ200
```
<!-- /output -->

`use_method()` swaps a method in: its columns take the plain names, and the
columns they displace get their own method suffix, so switching back is
`use_method("LF200")`. Units and detection limits follow their columns:

```python
aq = rep.bulk.use_method("AQ200", analytes=["Ni"])
aq[["Ni", "Ni_LF200"]].assign(dl_Ni=aq.attrs["petro_dl"]["Ni"])
```

<!-- output -->
``` { .text .output }
           Ni Ni_LF200  dl_Ni
Sample
G-1       0.5      <20    0.1
B-2     118.0    120.0    0.1
```
<!-- /output -->

`df.bulk` takes the units from there (`Rb` in ppm, `S` in wt%), and
`censored()` and `replace_zeros()` take the lab detection limits when no `dl=`
is given (see [Compositional data](compositional-data.md)):

```python
rep.bulk.censored().summary().query("bdl > 0")
```

<!-- output -->
``` { .text .output }
       obs  bdl  sz  mar
part
Cr2O3    1    1   0    0
Ni       1    1   0    0
S        1    1   0    0
```
<!-- /output -->

## Mixed units and elements

A lab report mixes units: oxides in wt%, traces in ppm or ppb. Every accessor reads the unit of each column
(from `attrs["petro_part_units"]`, a header suffix such as `Zr_ppm`, or, in `df.bulk` and `df.elements` only, the
convention that a bare element is ppm), scales it to wt% and then does the calculation, so `df.moles()` of a
report gives moles per 100 g for the oxides and the traces alike. `df.elements()` returns the element masses of
the whole analysis instead: K from `K2O`, Al from `Al2O3`, Fe from `FeO` plus `Fe2O3`, and Zr from the ppm column.
When an element is reported both as an oxide and on its own, the oxide wins and the dropped column is listed in
`attrs["petro_dropped"]`:

```python
el = rep[["SiO2", "Al2O3", "K2O", "Rb", "Zr"]].replace("<dl", float("nan")).astype(float)
el.attrs["petro_part_units"] = {"Rb": "ppm", "Zr": "ppm"}
print(el.elements(units="ppm").round(0))
print((el.elements().moles() * 1000).round(2))  # mmol per 100 g
```

<!-- output -->
``` { .text .output }
              Si       Al        K     Rb    Zr
Sample
G-1     345482.0  79124.0  36610.0  271.0  40.0
B-2     222032.0  80447.0   3321.0    5.0  95.0
             Si      Al      K    Rb    Zr
Sample
G-1     1230.13  293.25  93.63  0.32  0.04
B-2      790.57  298.16   8.49  0.01  0.10
```
<!-- /output -->

`df.elements().moles()` is the moles of each element in 100 g. `df.elements().cations()` raises: the oxygen of the
analysis, and so the valence of the cations, is not known from elements alone.

## Oxide ratios and alumina saturation

`oxide_ratios()` collects the ratios used in classification diagrams: total iron
as FeO, Mg#, total alkalis and the alkali and lime ratios:

```python
rocks.bulk.oxide_ratios().head()
```

<!-- output -->
``` { .text .output }
            FeOT    Mg#  Na2O+K2O  K2O/Na2O  CaO/Na2O   SiO2  TiO2
Sample
BARK1     12.338  0.702      2.52     0.167     5.681  42.80  3.57
BARK2      2.457  0.203      8.05     1.639     0.266  75.20  0.35
HORNBLND  11.726  0.748      2.07     0.089     5.921  48.40  1.08
MC-14     11.545  0.607      2.26     0.171     5.218  50.22  2.08
MC-15      9.848  0.671      2.43     0.130     4.572  50.80  1.93
```
<!-- /output -->

`alumina_saturation()` gives the molar A/NK and A/CNK; with `classify=True` it adds
Shand's class (peraluminous, metaluminous or peralkaline):

```python
rocks.bulk.alumina_saturation(classify=True).head()
```

<!-- output -->
``` { .text .output }
           A/NK  A/CNK   shand_class
Sample
BARK1     2.574  0.387  metaluminous
BARK2     1.176  1.031  peraluminous
HORNBLND  2.197  0.306  metaluminous
MC-14     4.286  0.693  metaluminous
MC-15     3.971  0.702  metaluminous
```
<!-- /output -->

## CIPW norm

`cipw()` is the Standard Igneous Norm of Verma et al. (2003) ([what it does](../theory/bulk-rock.md#cipw-norm)): the
analysis is recalculated to 100 wt% without volatiles, and the minerals are named by their IMA symbols.
Measured FeO and Fe₂O₃ are used as they are; the iron of an analysis that gives only FeO (or only Fe₂O₃) is partitioned by
the TAS field of the rock ([Middlemost, 1989](../theory/bulk-rock.md#references)):

```python
rocks.bulk.cipw().head()
```

<!-- output -->
``` { .text .output }
              Qz      Or      Ab      An  Lct    Nph  ...  Lrn    Mag  Hem    Ilm     Ap  Total
Sample                                                ...
BARK1      0.000   2.175  10.875  17.315  0.0  4.232  ...  0.0  4.017  0.0  6.933  1.469  100.0
BARK2     35.369  29.669  25.914   3.641  0.0  0.000  ...  0.0  0.917  0.0  0.667  0.140  100.0
HORNBLND   0.000   1.025  16.405  11.026  0.0  0.000  ...  0.0  3.610  0.0  2.093  0.000  100.0
MC-14      5.666   1.964  16.449  31.902  0.0  0.000  ...  0.0  5.316  0.0  3.979  0.583  100.0
MC-15      4.398   1.670  18.365  31.428  0.0  0.000  ...  0.0  4.259  0.0  3.700  0.585  100.0

[5 rows x 23 columns]
```
<!-- /output -->

The norm adds up to the adjusted analysis. `details=True` appends the iron ratio that was used, the oxygen displaced by F, Cl and S,
and the mass-balance `Closure`, which is zero up to rounding errors; with `group=True` the solid solutions are summed
into `Cpx`, `Opx` and `Ol`:

```python
rocks.bulk.cipw(details=True, group=True)[["Total", "Fe_ratio", "Closure"]].head()
```

<!-- output -->
``` { .text .output }
          Total  Fe_ratio    Closure
Sample
BARK1     100.0     0.274  0.000e+00
BARK2     100.0     0.333  0.000e+00
HORNBLND  100.0     0.256 -2.842e-14
MC-14     100.0     0.440  1.421e-14
MC-15     100.0     0.402  0.000e+00
```
<!-- /output -->

The iron oxidation dominates the norm of an iron-rich rock. `fe_adjust` selects what is done: `"none"` takes the analysis
as it is, `"lemaitre"` partitions the total iron by SiO₂ and the alkalis (`rock=` gives the volcanic or plutonic
regression, here from the `Type` column), `"middlemost"` by TAS field and `"ratio"` with a fixed Fe₂O₃/FeO:

```python
pd.DataFrame(
    {
        fe: rocks.bulk.cipw(fe_adjust=fe, rock="Type", fe_ratio=0.3, group=True)["Mag"]
        for fe in ["none", "lemaitre", "middlemost", "ratio"]
    }
).head()
```

<!-- output -->
``` { .text .output }
           none  lemaitre  middlemost  ratio
Sample
BARK1     4.017     4.871       2.420  4.320
BARK2     0.917     1.720       1.233  0.845
HORNBLND  3.610     4.556       2.942  4.097
MC-14     5.316     5.798       2.863  3.986
MC-15     4.259     5.061       2.446  3.407
```
<!-- /output -->

CO₂ becomes calcite by default; `carbonate="natrite"` forms Na₂CO₃ first and `"free"` leaves CO₂ out of the minerals. The
norm can be grouped like any other DataFrame, e.g. the mean normative quartz and feldspars per rock type:

```python
norm = rocks.bulk.cipw()
norm.groupby(rocks["Type"])[["Qz", "Or", "Ab", "An"]].mean()
```

<!-- output -->
``` { .text .output }
              Qz      Or      Ab      An
Type
plutonic  14.304  12.961  25.738  16.102
volcanic   6.028  12.530  25.620  19.145
```
<!-- /output -->

## Classification diagrams

The plot classes from [Mineral plots](mineral-plots.md) take whole-rock data too.
Total alkalis versus silica, one group per rock type:

```python
tas = ScatterPlot(
    "SiO2",
    "Na2O+K2O",
    ylabel="Na$_2$O + K$_2$O (wt%)",
    title="Total alkalis vs silica",
)
for name, group in rocks.groupby("Type"):
    tas.add(group.oxides(), label=name)
tas.show()
```

<!-- output -->

![Total alkalis vs silica](../images/tutorials/bulk-rock-1.png)
<!-- /output -->

The AFM diagram of Irvine & Baragar (1971), with total iron as FeO:

```python
afm = TernaryPlot(
    top="FeO+0.8998*Fe2O3",
    left="Na2O+K2O",
    right="MgO",
    top_label="F",
    left_label="A",
    right_label="M",
    title="AFM",
)
for name, group in rocks.groupby("Type"):
    afm.add(group.oxides(), label=name)
afm.show()
```

<!-- output -->

![AFM](../images/tutorials/bulk-rock-2.png)
<!-- /output -->

## Averaging EPMA areas

A local bulk composition can be measured on a thin section as broad-beam EPMA
areas. `bulk` holds nine such areas:

```python
bulk
```

<!-- output -->
``` { .text .output }
        Label  Na2O   MgO  Al2O3   SiO2  P2O5   K2O   CaO  TiO2   MnO    FeO   Total
0  Spectrum 1  3.33  1.46   9.32  77.82  0.00  1.84  0.90  0.75  0.06   3.96   99.35
1  Spectrum 2  4.18  2.05  13.19  73.44  0.03  2.64  1.13  1.07  0.07   5.81  103.62
2  Spectrum 3  2.31  6.25  20.73  39.89  0.33  6.35  0.89  3.53  0.83  19.01  100.11
3  Spectrum 4  1.89  4.06  20.62  38.54  0.74  2.20  2.01  3.73  4.62  24.50  102.90
4  Spectrum 5  3.80  3.97  21.22  43.56  0.31  3.65  1.48  3.29  1.84  17.02  100.15
5  Spectrum 6  2.67  4.66  20.09  41.00  0.30  3.89  1.45  2.93  2.84  20.59  100.42
6  Spectrum 7  0.57  3.86  19.62  35.74  0.51  1.29  1.99  3.48  6.68  28.32  102.06
7  Spectrum 8  1.54  6.96  19.39  38.36  0.24  7.05  0.67  3.63  0.97  20.72   99.52
8  Spectrum 9  3.06  1.39   8.66  80.20  0.00  1.74  0.85  0.74  0.05   4.08  100.70
```
<!-- /output -->

Their average (in the data's own units, here wt%) is the effective bulk
composition:

```python
avg = bulk.oxides.mean()
avg
```

<!-- output -->
``` { .text .output }
    Na2O    MgO   Al2O3    SiO2   P2O5    K2O    CaO   TiO2    MnO     FeO
0  2.594  3.851  16.982  52.061  0.273  3.406  1.263  2.572  1.996  16.001
```
<!-- /output -->

`mean()` also takes `weights` — a column name or one number per row — e.g. when the
areas differ in size, and `groupby` to average several domains at once.

## Input for thermodynamic software

`TCbulk()`, `Perplexbulk()` and `MAGEMin()` print the composition in the format
each program reads. They apply the apatite correction, merge iron into FeO, recast
to the components of the chosen system and add H₂O and the oxygen (Fe³⁺) term:

```python
avg.bulk.TCbulk(H2O=1.5, oxygen=0.1)
```

<!-- output -->
``` { .text .output }
bulk    H2O   SiO2  Al2O3    CaO    MgO    FeO    K2O   Na2O   TiO2    MnO      O
bulk  5.329 54.420 10.461  1.012  6.001 13.988  2.271  2.629  2.023  1.767  0.100  % 0
```
<!-- /output -->

```python
avg.bulk.Perplexbulk(H2O=1.5, oxygen=0.1)
```

<!-- output -->
``` { .text .output }
begin thermodynamic component list
H2O   1  5.33122      0.00000      0.00000     molar amount
SiO2  1 54.44751      0.00000      0.00000     molar amount
Al2O3 1 10.46600      0.00000      0.00000     molar amount
CaO   1  1.01229      0.00000      0.00000     molar amount
MgO   1  6.00419      0.00000      0.00000     molar amount
FeO   1 13.99510      0.00000      0.00000     molar amount
K2O   1  2.27182      0.00000      0.00000     molar amount
Na2O  1  2.63038      0.00000      0.00000     molar amount
TiO2  1  2.02380      0.00000      0.00000     molar amount
MnO   1  1.76769      0.00000      0.00000     molar amount
O2    1  0.05000      0.00000      0.00000     molar amount
end thermodynamic component list
```
<!-- /output -->

```python
avg.bulk.MAGEMin(H2O=1.5, oxygen=0.1, db="mp")
```

<!-- output -->
``` { .text .output }
# HEADER
title; comments; db; sysUnit; oxide; frac; frac2
# BULK-ROCK COMPOSITION
0;petropandas;mp;mol;[SiO2, Al2O3, CaO, MgO, FeO, K2O, Na2O, TiO2, O, MnO, H2O];[54.4203, 10.4608, 1.0118, 6.0012, 13.9881, 2.2707, 2.6291, 2.0228, 0.1000, 1.7668, 5.3286];
```
<!-- /output -->

Pass `dataframe=True` to get the recast composition as a DataFrame instead of
printed text, and `system=` to choose another THERMOCALC/Perple_X chemical system
(default `MnNCKFMASHTO`):

```python
avg.bulk.TCbulk(system="NCKFMASHTO", H2O=1.5, oxygen=0.1, dataframe=True)
```

<!-- output -->
``` { .text .output }
     H2O  SiO2   Al2O3   CaO    MgO    FeO    K2O   Na2O   TiO2    O
0  5.424  55.4  10.649  1.03  6.109  14.24  2.312  2.676  2.059  0.1
```
<!-- /output -->

The defaults come from the `ppconfig` settings object, so a whole session can
switch e.g. to the igneous MAGEMin database at once:

<!-- no-exec -->
```python
from petropandas import ppconfig

ppconfig.default_db = "ig"
ppconfig.default_H2O = 2.0
ppconfig.reset()  # back to the defaults
```

## Mineral fractionation

Fractionation removes a zoned mineral (a radial EPMA profile, integrated over a spherical grain) from the bulk to get an
*effective bulk* ([method](../theory/bulk-rock.md#mineral-fractionation)). Here 3 mol% of garnet,
from the rim-core-rim profile `grt_profile`, is removed from the average bulk:

```python
avg.bulk.fractionate(
    grt_profile, fraction=[0.03], mineral=Grt, order="rim-core-rim"
)
```

<!-- output -->
``` { .text .output }
    Na2O    MgO   Al2O3    SiO2   P2O5    K2O    CaO   TiO2    MnO     FeO
0  3.024  3.852  16.279  54.444  0.315  3.972  1.088  2.996  1.488  13.543
```
<!-- /output -->

`fraction` can also be a list with one value per bulk row (for progressive
fractionation steps), or the name of a column holding per-row fractions. With
`mineral=`, `fraction` counts moles of mineral formula units (scaled by the
mineral's `ideal_cations`); without it, `fraction` is a plain molar fraction of
the system oxides.

```python
steps = pd.concat([avg] * 3, ignore_index=True)
steps.bulk.fractionate(
    grt_profile, fraction=[0.01, 0.03, 0.05], mineral=Grt, order="rim-core-rim"
)
```

<!-- output -->
``` { .text .output }
    Na2O    MgO   Al2O3    SiO2   P2O5    K2O    CaO   TiO2    MnO     FeO
0  2.723  3.851  16.771  52.776  0.286  3.576  1.211  2.699  1.843  15.264
1  3.024  3.852  16.279  54.444  0.315  3.972  1.088  2.996  1.488  13.543
2  3.399  3.852  15.664  56.528  0.352  4.468  0.934  3.367  1.044  11.392
```
<!-- /output -->
