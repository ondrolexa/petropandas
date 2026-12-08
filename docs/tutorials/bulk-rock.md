# Bulk rock calculations

The `df.bulk` accessor holds whole-rock tools: normative mineralogy, alumina
saturation, common oxide ratios, input for thermodynamic modelling software and
mineral fractionation. It also carries everything on `df.oxides` (`mean()`,
`normalize()`, `select()`, …). Mass balance and compositional data analysis have
their own pages: [Mass balance](mass-balance.md) and
[Compositional data](compositional-data.md).

## Whole-rock analyses

`sazava` holds 14 whole-rock analyses of the Sázava and Požáry intrusions and
associated basic rocks (Central Bohemian Plutonic Complex):

```python
from petropandas import Grt, ScatterPlot, TernaryPlot, pd
from petropandas.data import bulk, grt_profile, sazava

rocks = sazava.set_index("Sample")
rocks[
    ["Intrusion", "Petrology", "SiO2", "Al2O3", "FeO", "Fe2O3", "MgO", "CaO"]
].head()
```

<!-- output -->
``` { .text .output }
       Intrusion               Petrology   SiO2  Al2O3   FeO  Fe2O3   MgO   CaO
Sample
Sa-1      Sazava  bi-amph quartz diorite  59.98  16.42  5.46   1.35  3.21  7.04
Sa-2      Sazava  bi-amph quartz diorite  55.17  17.00  5.26   2.66  3.67  8.22
Sa-3      Sazava  bi-amph quartz diorite  55.09  17.59  5.81   2.13  3.52  8.20
Sa-4      Sazava  bi-amph quartz diorite  50.72  17.57  7.65   2.19  5.18  9.92
Sa-7      Sazava        bi-amph tonalite  57.73  18.82  5.43   1.00  2.82  7.47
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
Sa-1    6.675  0.512      5.02     0.992     2.794  59.98  0.63
Sa-2    7.653  0.554      5.06     0.506     2.446  55.17  0.71
Sa-3    7.727  0.519      4.87     0.721     2.898  55.09  0.75
Sa-4    9.621  0.547      4.43     0.565     3.505  50.72  0.83
Sa-7    6.330  0.481      4.21     0.657     2.941  57.73  0.95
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
Sa-1    2.396  0.836  metaluminous
Sa-2    2.307  0.762  metaluminous
Sa-3    2.563  0.808  metaluminous
Sa-4    2.751  0.719  metaluminous
Sa-7    3.144  0.962  metaluminous
```
<!-- /output -->

## CIPW norm

Three variants of the CIPW norm are available:

- `cipw_simple()` — a compact norm on the common oxides only;
- `cipw()` — the full standard norm, a port of GCDkit's `CIPW()`, including
  carbonate, sulphide and halogen minerals;
- `cipwhb()` — GCDkit's `CIPWhb()`, which recasts the mafic components into biotite
  and hornblende instead of diopside, hypersthene and olivine — more realistic for
  hydrous granitoids.

```python
rocks.bulk.cipw_simple().head()
```

<!-- output -->
``` { .text .output }
           Ap     Il     Mt      Or      Ab      An      C      Di      Hy       Q
Sample
Sa-1    0.350  1.197  1.957  14.774  21.323  26.108  0.000   6.132  13.023  14.407
Sa-2    0.371  1.349  3.857  10.046  28.431  26.282  0.000  10.507  10.559   6.518
Sa-3    0.459  1.425  3.088  12.055  23.946  29.267  0.000   7.923  12.765   7.241
Sa-4    0.415  1.577  3.175   9.455  23.946  30.512  0.000  13.688  17.424   0.000
Sa-7    0.809  1.805  1.450   9.869  21.492  34.884  0.049   0.000  14.600  13.843
```
<!-- /output -->

```python
rocks.bulk.cipw().head()
```

<!-- output -->
``` { .text .output }
           Q      C      Or      Ab      An      Di  ...     Il     Ap     Fr     Py     Cc  \
Sa-1  14.514  0.000  14.774  21.323  26.108   5.495  ...  1.197  0.379  0.000  0.000  0.409
Sa-2   6.508  0.000  10.046  28.431  26.282  10.745  ...  1.349  0.403  0.000  0.094  0.091
Sa-3   7.395  0.000  12.055  23.946  29.267   7.499  ...  1.425  0.497  0.105  0.094  0.205
Sa-4   0.000  0.000   9.455  23.946  30.512  13.915  ...  1.577  0.450  0.000  0.000  0.205
Sa-7  14.313  0.439   9.869  21.492  33.820   0.000  ...  1.805  0.876  0.000  0.225  0.296

       Total
Sa-1  99.651
Sa-2  98.168
Sa-3  98.490
Sa-4  99.023
Sa-7  99.161

[5 rows x 15 columns]
```
<!-- /output -->

```python
rocks.bulk.cipwhb().head()
```

<!-- output -->
``` { .text .output }
           Q      C     Or      Ab      An     Wo  ...     Fr     Py     Cc      Bi     Hbl  \
Sa-1  23.045  0.000  1.602  21.323  26.108  2.770  ...  0.000  0.000  0.409  20.860   0.000
Sa-2  12.630  0.000  0.000  28.431  26.282  4.001  ...  0.000  0.094  0.091  15.608   5.423
Sa-3  14.999  0.000  0.000  23.946  29.267  3.015  ...  0.105  0.094  0.205  18.953   2.895
Sa-4   3.207  0.000  0.000  23.946  30.512  1.832  ...  0.000  0.000  0.205  14.849  19.269
Sa-7  20.705  0.439  0.000  21.492  33.820  0.000  ...  0.000  0.225  0.296  15.666   0.000

       Total
Sa-1  99.651
Sa-2  98.168
Sa-3  98.490
Sa-4  99.023
Sa-7  96.773

[5 rows x 15 columns]
```
<!-- /output -->

The norm can be grouped and plotted like any other DataFrame, e.g. the mean
normative quartz and feldspars per intrusion:

```python
norm = rocks.bulk.cipw()
norm.groupby(rocks["Intrusion"])[["Q", "Or", "Ab", "An"]].mean()
```

<!-- output -->
``` { .text .output }
                Q      Or      Ab      An
Intrusion
Pozary     29.677  11.228  29.192  20.359
Sazava      8.546  11.240  23.828  29.198
basic       4.122   7.304  19.039  32.286
```
<!-- /output -->

## Classification diagrams

The plot classes from [Mineral plots](mineral-plots.md) take whole-rock data too.
Total alkalis versus silica, one group per intrusion:

```python
tas = ScatterPlot(
    "SiO2",
    "Na2O+K2O",
    ylabel="Na$_2$O + K$_2$O (wt%)",
    title="Total alkalis vs silica",
)
for name, group in rocks.groupby("Intrusion"):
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
for name, group in rocks.groupby("Intrusion"):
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

Fractionation removes a modelled mineral's composition from the bulk to get a
depleted *effective bulk* for further modelling. Because the mineral is zoned,
`fractionate()` first integrates a radial EPMA profile across a spherical grain
(volume-weighted, so the outer shells dominate) to one equivalent composition,
then removes a molar fraction of it from each bulk row. Here 3 mol% of garnet,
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
