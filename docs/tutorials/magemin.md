# Equilibria with MAGEMin

**You will learn** to compute the stable assemblage of a bulk rock at a point and along a P-T path, read modes and
phase compositions as DataFrames, and draw a pseudosection with the path on it.

!!! info "Optional dependency"
    This needs the `magemin` extra and the MAGEMin library:

    <!-- no-exec -->
    ```bash
    pip install petropandas[magemin]
    magemin-install
    ```

## 1. A system: database and bulk rock

A `System` holds a MAGEMin database, a bulk composition and the options of the minimisation. The bulk is one
analysis in any unit petropandas knows; it is converted like `df.bulk.MAGEMin()`: Fe₂O₃ becomes FeO and O, CaO is
corrected for apatite and H₂O fills the total up to 100 wt% (`oxygen=` and `H2O=` change that).

```python
import matplotlib.pyplot as plt

from petropandas import Grt, mageminapi as mm
from petropandas.data import avgpelite

s = mm.System("mp", avgpelite)
s.bulk_at().round(2)
```

<!-- output -->
``` { .text .output }
SiO2     53.99
Al2O3     8.82
CaO       1.05
MgO       3.53
FeO       4.39
K2O       2.03
Na2O      1.51
TiO2      0.51
O         0.01
MnO       0.08
H2O      24.09
```
<!-- /output -->

## 2. The assemblage at a point

`Point` takes P in kbar and T in °C. `assemblage()` gives a row per stable phase: modes in volume, weight and molar
%, the composition in oxide wt% (MAGEMin's excess O is shown as Fe₂O₃), density, molar volumes and seismic
velocities. Phase names are MAGEMin's.

```python
point = mm.Point(P=8, T=650)
asm = s.assemblage(point)
asm[["mode_vol", "mode_wt", "SiO2", "Al2O3", "FeO", "Fe2O3", "MgO", "CaO", "rho"]].round(2)
```

<!-- output -->
``` { .text .output }
       mode_vol  mode_wt    SiO2  Al2O3    FeO  Fe2O3    MgO   CaO      rho
phase
bi        15.14    18.53   35.78  16.79  19.58   0.13  12.01  0.00  3021.86
g          3.02     5.00   37.72  21.31  32.68   0.05   4.63  1.86  4089.53
H2O       18.14     6.52    0.00   0.00   0.00   0.00   0.00  0.00   887.90
mu        14.59    16.63   46.27  37.10   0.48   0.01   0.38  0.18  2815.76
pl        16.55    17.67   61.76  24.11   0.00   0.00   0.00  5.48  2637.09
q         29.93    31.70  100.00   0.00   0.00   0.00   0.00  0.00  2615.88
ru         0.22     0.37    0.00   0.00   0.00   0.00   0.00  0.00  4190.93
st         2.41     3.58   27.18  54.78  12.30   0.04   2.77  0.00  3669.63
```
<!-- /output -->

The oxide columns are ordinary analyses, so the mineral accessor works on them:

```python
asm.loc[["g"]].mineral.end_members(Grt).round(1)
```

<!-- output -->
``` { .text .output }
        Prp   Alm  Sps  Grs  Adr  Uvr
phase
g      18.3  72.5  3.9  5.1  0.1  0.0
```
<!-- /output -->

`details=` adds the end-member fractions (`"em"`), site fractions and compositional variables (`"sf"`) and atoms per
formula unit with Mg# (`"apfu"`) as MAGEMin calculates them:

```python
s.assemblage(point, details="em").loc["g"].filter(like="em:").dropna().astype(float).round(3)
```

<!-- output -->
``` { .text .output }
em:py      0.182
em:alm     0.725
em:spss    0.039
em:gr      0.053
em:kho     0.001
```
<!-- /output -->

!!! note "MAGEMin's formulas and petropandas' own"
    The [minerals](mineral-recalculations.md) and THERMOCALC phases of petropandas recalculate MAGEMin's
    compositions, H₂O included, to the same atoms per formula unit (within about 0.001). The exception is chlorite
    with Fe³⁺, whose 28-charge normalisation counts all iron as Fe²⁺ (differences up to about 0.02). Order
    parameters and MAGEMin's own site fractions come with `details="sf"`. MAGEMin 2.1.1 mislabels some of them in the
    metapelite databases: the site-fraction names of chlorite are shifted, `sf:xSiT` and `sf:xAlT` of orthopyroxene
    are swapped, and the order parameter `Q` of metabasite omphacite is called `var:c`.

## 3. Along a path

A `Path` is a sequence of points: give `P` and `T`, use `Path.linear()`, or `Path.from_frame()` for a table. `mode()`
returns a column per phase and a row per point.

```python
path = mm.Path.linear((4, 500), (8, 670), n=18, label="prograde path")
modes = s.mode(path)
modes.round(1).iloc[::3]
```

<!-- output -->
``` { .text .output }
                bi  chl    g   H2O  ilm    mu    pl     q   ru   st
P_kbar T_C
4.000  500.0  10.0  7.9  0.0  16.1  0.0  19.6  16.6  29.5  0.4  0.0
4.706  530.0  11.2  7.1  0.1  16.1  0.0  19.2  16.1  29.9  0.3  0.0
5.412  560.0  12.4  5.9  0.4  16.3  0.0  18.9  15.4  30.3  0.3  0.0
6.118  590.0  17.8  0.0  0.5  18.4  0.0  12.2  16.5  30.6  0.2  3.7
6.824  620.0  17.3  0.0  1.0  18.4  0.0  12.1  16.9  30.5  0.2  3.7
7.529  650.0  16.4  0.0  1.9  18.4  0.0  12.8  17.0  30.2  0.2  3.2
```
<!-- /output -->

```python
ax = modes.droplevel("P_kbar").plot.area(figsize=(8, 4), cmap="tab20", linewidth=0)
ax.set(title="Modes along the path", xlabel="Temperature (°C)", ylabel="vol %", ylim=(0, 100))
ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left")
plt.show()
```

<!-- output -->

![Modes along the path](../images/tutorials/magemin-1.png)
<!-- /output -->

`calculate()` gives system properties per point, and with `phase=` also the mode and composition of chosen phases.
Where a phase is absent its values are NaN.

```python
res = s.calculate(path, props=["rho", "vp", "frac_s_vol"], phase="g")
res["g"][["mode_vol", "FeO", "MgO", "CaO", "MnO"]].round(2).iloc[::3]
```

<!-- output -->
``` { .text .output }
       mode_vol    FeO   MgO   CaO    MnO
point
0           NaN    NaN   NaN   NaN    NaN
3          0.07  23.97  1.69  2.54  13.83
6          0.43  29.53  2.42  2.07   7.83
9          0.54  30.49  3.32  1.78   5.90
12         0.97  31.71  3.79  1.73   4.08
15         1.89  32.53  4.36  1.67   2.51
```
<!-- /output -->

## 4. A pseudosection with the path

`pt()` builds a P-T pseudosection; `plot()` draws points and paths on it. `quality="draft"` is fast, use `"normal"`
or `"publication"` for figures.

```python
section = s.pt(P=(3, 10), T=(450, 700), quality="draft")
section.plot(paths=path, legend="right")
plt.show()
```

<!-- output -->

![P-T pseudosection (mp)](../images/tutorials/magemin-2.png)
<!-- /output -->

`section.fields` lists the fields, and `section.assemblage()`, `mode()` and `calculate()` work at section coordinates:

```python
section.fields[["assemblage", "T", "P"]].head().round(1)
```

<!-- output -->
``` { .text .output }
                     assemblage      T    P
field
1        H2O bi g mu pl q ru st  637.9  7.5
2       H2O bi chl g mu pl q ru  543.8  6.9
3         H2O bi chl mu pl q ru  485.9  4.0
4      H2O bi g mu pl q ru sill  660.2  5.7
5       H2O bi g mu pat pl q ru  591.8  9.0
```
<!-- /output -->

Isopleths are those of magemin and go in `isopleths=`, one or a list. `quantity` is `"mode"`, `"mode_vol"` or
`"mode_wt"`, an end-member (`"em:an"`), a site fraction (`"sf:xMgX"`), `"apfu:Si"`, `"mg#"`, or, for the whole rock
(no phase), an attribute such as `"rho"`; `n=`, `value=` or `between=` choose the levels.

```python
section.plot(
    paths=path,
    isopleths=[
        mm.Isopleth("g", "mode_vol", n=4),
        mm.Isopleth("pl", "em:an", linestyle="--"),
    ],
    legend="right",
)
plt.show()
```

<!-- output -->

![P-T pseudosection (mp)](../images/tutorials/magemin-3.png)
<!-- /output -->

`save()` writes PDF, SVG, PNG or an interactive HTML page (which holds isopleths but not points and paths; use
`to_plotly(paths).write_html()` for those), and `section.section` is the `magemin.Pseudosection` itself.

## 5. Compositional sections

With a second analysis `bulk_b`, `X` runs from 0 (`bulk`) to 1 (`bulk_b`). `px()` and `tx()` build the sections, and
points and paths take `X`.

```python
s2 = mm.System("mp", avgpelite, bulk_b=avgpelite.assign(Al2O3=25.0))
s2.mode(mm.Path(P=8, T=600, X=[0.0, 0.5, 1.0])).round(1)
```

<!-- output -->
``` { .text .output }
                   afs    bi     g   H2O    ky   ma    mu   pat    pl     q   ru   st
P_kbar T_C   X
8.0    600.0 0.0   0.0  15.7   3.6  17.0   0.0  0.0  15.8   5.8  10.9  30.9  0.3  0.0
             0.5   0.0  16.3   5.1   3.1   0.0  0.1  17.1  23.8   0.0  34.2  0.3  0.0
             1.0  28.3   0.0  17.8   0.0  15.4  0.0   0.0   0.0  16.9  21.1  0.5  0.0
```
<!-- /output -->

```python
tx = s2.tx(P=8, T=(450, 700), quality="draft")
tx.plot(paths=mm.Path(T=[500, 650], X=[0.2, 0.8]), legend="right")
plt.show()
```

<!-- output -->

![T-X pseudosection (mp), P = 8 kbar](../images/tutorials/magemin-4.png)
<!-- /output -->
