# Mineral recalculations

**You will learn** to turn mineral analyses into atoms per formula unit, site occupancies and end-members, to check
their stoichiometry, and to use the THERMOCALC a-x models.

!!! info "Background"
    How the formula is computed (normalisation, Fe³⁺ estimates, sites, scores): [Theory → Formula recalculation](../theory/formula-recalculation.md).
    Which minerals exist and their settings: [Theory → Minerals](../theory/minerals.md).
    How the objects fit together: [Design → Minerals and formulas](../design/minerals.md).

Structural formulas come from **mineral objects** (`Grt`, `Cpx`, …): stateless bundles of the oxygen basis, Fe³⁺ method, sites
and end-members. Pass one to the `df.mineral` accessor.

```python
from petropandas import (
    pd,
    Grt,
    Ms,
    Bt,
    Amp,
    St,
    Crd,
    Fsp,
    Cpx,
    Chl,
    mdb,
)
from petropandas.data import minerals

g = minerals.oxides.select("Garnet", on="Mineral")
Grt
```

<!-- output -->
``` { .text .output }
Garnet[Grt] cations=8 n_oxygens=12
```
<!-- /output -->

All 16 built-in minerals are registered in `mdb`, searchable by name or IMA
abbreviation (case-insensitive):

```python
mdb.abbreviations
```

<!-- output -->
``` { .text .output }
['Grt', 'Fsp', 'Cpx', 'Opx', 'Ms', 'Bt', 'St', 'Chl', 'Ep', 'Amp', 'Ttn', 'Cld', 'Crd', 'Ilm', 'Spl', 'Zrn', 'Rt', 'Qz', 'Ap', 'Ol', 'Mag', 'Pl', 'Kfs', 'Cc', 'Dol']
```
<!-- /output -->

```python
mdb.by_name("staurolite"), mdb.by_abbreviation("CPX")
```

<!-- output -->
``` { .text .output }
(Staurolite[St] cations=29.5 n_oxygens=46, Clinopyroxene[Cpx] cations=4 n_oxygens=6)
```
<!-- /output -->

## Reading microprobe exports

`petropandas.io.read_epma()` reads analyses exported to Excel by the microprobe
software, such as JEOL summary sheets. The header row is found by its oxide
names, so the preamble (`Weight percent`, `Group : ...`, `Page 1`) and the
statistics footer (`Minimum` … `No. of data`) are skipped. Column names and
comments are stripped of padding. `sheet=None` stacks every sheet and adds a
`Sheet` column:

<!-- no-exec -->
```python
from petropandas import io

grt = io.read_epma("240227-SX-grt.xlsx")  # first sheet
grt.attrs["petro_source"]  # {'file': ..., 'group': ..., 'sample': ..., 'quantity': 'Weight percent'}
grt.mineral.end_members(Grt)

both = io.read_epma("230130.xlsx", sheet=None)  # Epidote and Garnet sheets
```

## Formula units, sites and end-members

`apfu()` returns atoms per formula unit after Fe³⁺/Fe²⁺ estimation and site
allocation (cations that fit no site are left out):

```python
g.mineral.apfu(Grt).head(3)
```

<!-- output -->
``` { .text .output }
   Si{4+}  Ti{4+}  Al{3+}  Cr{3+}  Fe{3+}  Mg{2+}  Fe{2+}  Mn{2+}  Ca{2+}
0   2.983     0.0   2.017     0.0     0.0   0.378   2.224   0.227   0.127
1   3.000     0.0   2.000     0.0     0.0   0.356   2.257   0.213   0.135
2   2.982     0.0   2.018     0.0     0.0   0.393   2.245   0.215   0.130
```
<!-- /output -->

`site_allocations()` shows where each cation went, with `(site, cation)` column
pairs:

```python
g.mineral.site_allocations(Grt).head(3)
```

<!-- output -->
``` { .text .output }
       Z                          X                ...      Y                              \
  Si{4+} Al{3+} _unallocated Ca{2+} Mn{2+} Fe{2+}  ... Ti{4+} Cr{3+} Fe{3+} Mg{2+} Fe{2+}
0  2.983  0.017          0.0  0.127  0.227  2.224  ...    0.0    0.0    0.0    0.0    0.0
1  3.000  0.000          0.0  0.135  0.213  2.257  ...    0.0    0.0    0.0    0.0    0.0
2  2.982  0.018          0.0  0.130  0.215  2.245  ...    0.0    0.0    0.0    0.0    0.0

  _unallocated
0          0.0
1          0.0
2          0.0

[3 rows x 15 columns]
```
<!-- /output -->

`end_members()` gives end-member proportions in percent. Proportions of end-members
outside the composition space (e.g. pyrophyllite in some muscovites below) can be
slightly negative:

```python
g.mineral.end_members(Grt).head()
```

<!-- output -->
``` { .text .output }
      Prp     Alm    Sps    Grs    Adr    Uvr
0  12.779  75.260  7.675  3.638  0.584  0.065
1  12.034  76.224  7.184  3.970  0.523  0.065
2  13.187  75.270  7.195  3.734  0.550  0.064
3  12.434  76.048  7.340  3.441  0.672  0.064
4  12.749  75.513  7.518  3.608  0.548  0.064
```
<!-- /output -->

`Grt` allocates the six end-members sequentially. `end_member_method="matrix"` solves them
by matrix inversion instead (Walters 2022; Locock 2008), so the Fe³⁺ and Cr³⁺ end-members
can come out differently:

```python
g.mineral.end_members(Grt.variant(end_member_method="matrix")).head(3)
```

<!-- output -->
``` { .text .output }
      Prp     Alm    Sps    Grs  Adr    Uvr
0  12.280  74.448  7.330  5.942  0.0  0.000
1  11.901  75.649  7.147  5.082  0.0  0.221
2  12.857  75.066  6.940  5.137  0.0  0.000
```
<!-- /output -->

## Other minerals

The same three calls work for every mineral; select its analyses and pass the
matching object:

```python
minerals.oxides.select("Muscovite", on="Mineral").mineral.end_members(Ms).head(
    3
)
```

<!-- output -->
``` { .text .output }
    Al-Celadonite  Fe-Al-Celadonite  Pyrophyllite  Margarite  Paragonite  Muscovite  Trioctahedral
90         14.327             8.544         0.274      0.055       9.387     67.412            0.0
91         14.207             8.375         2.244      0.111       7.099     67.964            0.0
92         14.116             8.343        -1.601      0.111      11.018     68.014            0.0
```
<!-- /output -->

```python
minerals.oxides.select("Biotite", on="Mineral").mineral.end_members(Bt).head(3)
```

<!-- output -->
``` { .text .output }
    Phlogopite  Annite  Eastonite  Siderophyllite  Dioctahedral
15      32.190  32.210     14.111          14.120         7.369
16      32.633  31.471     14.825          14.297         6.775
17      31.515  30.766     15.574          15.203         6.943
```
<!-- /output -->

```python
minerals.oxides.select("Amphibole", on="Mineral").mineral.end_members(Amp).head(
    3
)
```

<!-- output -->
``` { .text .output }
    Tremolite  Actinolite  Edenite  Ferro-Edenite  Pargasite  Ferro-Pargasite  ...  Taramite  \
60     78.851      19.297    0.575          0.141      0.007            0.002  ...       0.0
61     75.199      17.826    3.973          0.942      0.084            0.020  ...       0.0
62     80.666      17.613    0.731          0.160      0.006            0.001  ...       0.0

    Ferro-Taramite  Glaucophane  Ferro-Glaucophane  Riebeckite  Magnesio-Riebeckite
60             0.0          0.0                0.0         0.0                  0.0
61             0.0          0.0                0.0         0.0                  0.0
62             0.0          0.0                0.0         0.0                  0.0

[3 rows x 21 columns]
```
<!-- /output -->

```python
minerals.oxides.select("Plagioclase", on="Mineral").mineral.end_members(
    Fsp
).head(3)
```

<!-- output -->
``` { .text .output }
       An      Ab     Or
30  1.316  98.336  0.348
31  1.084  98.636  0.280
32  1.034  98.615  0.352
```
<!-- /output -->

```python
minerals.oxides.select("Clinopyroxene", on="Mineral").mineral.end_members(
    Cpx
).head(3)
```

<!-- output -->
``` { .text .output }
        Jd     Ae      Di      Hd  Kosmochlor   CaTs     Wo   En   Fs
45  38.473  3.749  41.519  12.320       0.170  0.555  3.213  0.0  0.0
46  38.967  3.958  40.861  12.329       0.141  0.000  3.744  0.0  0.0
47  37.303  3.905  44.715  12.742       0.116  0.000  1.219  0.0  0.0
```
<!-- /output -->

```python
minerals.oxides.select("Staurolite", on="Mineral").mineral.end_members(St).head(
    3
)
```

<!-- output -->
``` { .text .output }
    Fe-Staurolite  Mg-Staurolite  Zn-Staurolite  Mn-Staurolite
75         78.823         19.698          0.467          1.012
76         78.437         19.688          0.678          1.196
77         76.811         20.966          0.583          1.641
```
<!-- /output -->

```python
minerals.oxides.select("Cordierite", on="Mineral").mineral.end_members(
    Crd
).head(3)
```

<!-- output -->
``` { .text .output }
     H₂O-Crd  Mg-Crd  Fe-Crd  Mn-Crd
180    2.980  61.098  35.117   0.805
181    4.203  58.583  36.419   0.795
182    3.906  60.223  35.106   0.765
```
<!-- /output -->

A few minerals use special normalisations (chlorite, epidote, titanite, spinel, staurolite), handled inside the mineral
object; see [Theory → Minerals](../theory/minerals.md#special-cases).

```python
minerals.oxides.select("Chlorite", on="Mineral").mineral.end_members(Chl).head(
    3
)
```

<!-- output -->
``` { .text .output }
     Clinochlore  Chamosite  Pennantite  Nimite  Mg-Sudoite  Fe-Sudoite
105       35.612     32.966       0.511     0.0      16.052      14.859
106       39.306     38.237       0.431     0.0      11.165      10.861
107       37.764     34.715       0.416     0.0      14.123      12.983
```
<!-- /output -->

## Checking stoichiometry

`check_stoichiometry()` scores every analysis on several criteria from 0 (bad) to
1 (perfect fit). Criteria that do not apply to a mineral are dropped.

```python
g.mineral.check_stoichiometry(Grt).head()
```

<!-- output -->
``` { .text .output }
   analytical_total  cation_deviation  charge_balance  fe3+_validity  site_vacancies  \
0               1.0             0.999             1.0            1.0           0.994
1               1.0             0.998             1.0            1.0           0.995
2               1.0             1.000             1.0            1.0           0.998
3               1.0             0.998             1.0            1.0           0.995
4               1.0             1.000             1.0            1.0           0.996

   leftover_cations
0             0.995
1             0.997
2             0.998
3             0.996
4             0.997
```
<!-- /output -->

`stoichiometry_quality()` condenses `cation_deviation`, `site_vacancies` and
`leftover_cations` into a single score per analysis — useful to filter out poor
analyses:

```python
quality = g.mineral.stoichiometry_quality(Grt)
quality.describe()
```

<!-- output -->
``` { .text .output }
count    15.000
mean      0.997
std       0.002
min       0.993
25%       0.996
50%       0.997
75%       0.998
max       0.999
```
<!-- /output -->

```python
good = g[quality > 0.99]
len(g), len(good)
```

<!-- output -->
``` { .text .output }
(15, 15)
```
<!-- /output -->

Scoring analyses with the wrong mineral model lowers the score, which helps to
catch misidentified analyses. Here the garnets are scored as feldspar:

```python
g.mineral.stoichiometry_quality(Fsp).describe()
```

<!-- output -->
``` { .text .output }
count    15.000
mean      0.763
std       0.012
min       0.753
25%       0.755
50%       0.758
75%       0.775
max       0.783
```
<!-- /output -->

## Identifying minerals

`identify()` labels unknown analyses. It appends `mineral` (the best candidate, empty if nothing scores at least
`min_score`), `mineral_score`, the runner-up `mineral_alt` and `mineral_margin`; the
[scores](../theory/formula-recalculation.md#7-mineral-identification) are explained in Theory.
Read the new column as `result["mineral"]`: `result.mineral` is the accessor.

```python
result = minerals.mineral.identify()
result.value_counts(["Mineral", "mineral"], dropna=False).sort_index()
```

<!-- output -->
``` { .text .output }
Mineral        mineral
Amphibole      Amp        15
Augite         Cpx        15
Biotite        Bt         15
Chlorite       Chl        15
Chloritoid     Cld        15
Clinopyroxene  Cpx        15
Cordierite     Crd        15
Epidote        Ep         15
Garnet         Grt        15
Ilmenite       Ilm        15
K-feldspar     Kfs        13
               <NA>        2
Magnetite      Mag        15
Margarite      <NA>       15
Muscovite      Ms         14
               <NA>        1
Olivine        Ol         15
Omphacite      Cpx        15
Orthopyroxene  Opx        15
Plagioclase    Pl         15
Sapphirine     <NA>       15
Spinel         Spl        15
Staurolite     St         15
```
<!-- /output -->

The labels of the dataset (left) agree with the identified symbols. Margarite and sapphirine are not in `mdb` and get
no label (see the limits in Theory).

When the assemblage is known, list the candidates:

```python
pelite = minerals.oxides.select(["Garnet", "Biotite", "Muscovite"], on="Mineral")
pelite.mineral.identify(candidates=[Grt, Bt, Ms, "Pl"])["mineral"].value_counts(dropna=False)
```

<!-- output -->
``` { .text .output }
mineral
Grt     15
Bt      15
Ms      14
<NA>     1
```
<!-- /output -->

## THERMOCALC activity-composition models

The `petropandas.hpxeos` subpackage ports the THERMOCALC a-x models of the
metapelite, metabasite and igneous datasets. Each phase is a `TC_<abbreviation>`
object used through the same `df.mineral` methods; its end-members are the
thermodynamic ones of the a-x model.

```python
from petropandas.hpxeos.metapelite import TC_g, TC_bi

g.mineral.end_members(TC_g).head(3)
```

<!-- output -->
``` { .text .output }
       py     alm   spss     gr    kho
0  12.217  75.260  7.675  4.286  0.562
1  11.522  76.224  7.184  4.558  0.512
2  12.649  75.270  7.195  4.348  0.538
```
<!-- /output -->

`variables()` shows the two intermediate stages of the a-x model: site fractions,
then the compositional variables (x, y, z, m, …) that THERMOCALC starting guesses
use:

```python
g.mineral.variables(TC_g).head(3)
```

<!-- output -->
``` { .text .output }
    xMgX   xFeX   xMnX   xCaX   xAlY  xFe3Y      x      z      m      f
0  0.128  0.753  0.077  0.043  0.994  0.006  0.855  0.043  0.077  0.006
1  0.120  0.762  0.072  0.046  0.995  0.005  0.864  0.046  0.072  0.005
2  0.132  0.753  0.072  0.043  0.995  0.005  0.851  0.043  0.072  0.005
```
<!-- /output -->

Phases with order-disorder variables that the composition cannot fix (e.g. biotite
`Q`) are fully disordered (0) unless given explicitly. As in THERMOCALC,
end-member proportions of an a-x model may be negative:

```python
bt = minerals.oxides.select("Biotite", on="Mineral")
bt.mineral.end_members(TC_bi, order_parameters={"Q": 0.2}).head(3)
```

<!-- output -->
``` { .text .output }
       phl    annm    obi    east    tbi    fbi   mmbi
15  15.621  43.350 -1.863  32.261  7.465  2.757  0.409
16  16.022  42.427 -1.566  32.081  7.788  2.843  0.405
17  15.877  42.732 -1.600  30.939  8.461  3.224  0.367
```
<!-- /output -->

Chlorite (`TC_chl`) needs this most: at the default `QAl = Q1 = Q4 = 0` its end-members are often
strongly negative (clinochlore of −30 % or less for Fe-rich analyses), and `end_members()` warns about it.
Pass the ordering you assume, e.g.
`end_members(TC_chl, order_parameters={"QAl": 0.3, "Q1": 0.2, "Q4": 0.2})`, which moves the proportions towards the
physical range. `Fe₂O₃` of the analysis enters as Fe³⁺ (end-member `f3clin`), as for the built-in `Chl`.

The phases available in each dataset (the [a-x models page](../theory/thermocalc-ax.md#phase-sets)
lists their end-members):

```python
import petropandas.hpxeos.igneous as igneous
import petropandas.hpxeos.metabasite as metabasite
import petropandas.hpxeos.metapelite as metapelite

for dataset in (metapelite, metabasite, igneous):
    phases = [n for n in dir(dataset) if n.startswith("TC_")]
    print(f"{dataset.__name__.split('.')[-1]:11}", " ".join(phases))
```

<!-- output -->
``` { .text .output }
metapelite  TC_bi TC_cd TC_chl TC_ctd TC_ep TC_g TC_ilm TC_ilmm TC_k4tr TC_ksp TC_ma TC_mt1 TC_mu TC_opx TC_pl4tr TC_plc TC_sa TC_sp TC_st
metabasite  TC_abc TC_aug TC_bi TC_chl TC_dio TC_ep TC_g TC_hb TC_ilm TC_ilmm TC_k4tr TC_ksp TC_mu TC_ol TC_opx TC_pl4tr TC_plc TC_pli TC_sp
igneous     TC_bi_G25 TC_cd_G25 TC_cpx_W24 TC_ep TC_g_W24 TC_hb TC_ilm_W24 TC_mu TC_ol_H18 TC_opx_W24 TC_pl4tr TC_spl_T21
```
<!-- /output -->
