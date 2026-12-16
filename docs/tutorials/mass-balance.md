# Mass balance

**You will learn** to compute gains and losses of metasomatic alteration with `df.bulk.isocon()` and
`df.bulk.gresens()`, choose a reference frame, and draw isocon and composition-volume diagrams.

!!! info "Background"
    Equations and assumptions: [Theory → Mass balance](../theory/mass-balance.md); reference suites use the
    [compositional centre](../theory/compositional-data.md#centre-variability-distance).

Every row of the DataFrame is an altered sample; the original rock (protolith) is given as
`ref`: a row label, a Series, or a DataFrame of several protolith analyses.

The bundled datasets reproduce published examples, so every number below can be
checked against its source.

## Reference frame first

A gain or loss only means something in a stated **reference frame** (constant mass, constant volume or immobile
components). `isocon()` therefore has no default `frame`, and the frame and immobile set are stored on every result.

Grant's (1986) migmatite: a paleosome (the protolith) and its melanosome and
leucosome, with total iron as `Fe2O3t` (recognised as Fe₂O₃):

```python
from petropandas.data import grant1986

df = grant1986.set_index("Label")
df
```

<!-- output -->
``` { .text .output }
                 role   SiO2  TiO2  Al2O3  Fe2O3t   MnO   MgO   CaO  Na2O   K2O  P2O5
Label
paleosome   protolith  65.04  0.42  16.08    4.43  0.05  3.67  4.61  3.05  2.34  0.29
melanosome    altered  48.92  0.84  20.34    8.66  0.11  6.94  6.66  3.35  3.63  0.55
leucosome       other  62.91  0.08  22.16    0.80  0.01  0.52  6.97  5.29  1.23  0.03
```
<!-- /output -->

Grant took Fe₂O₃ as immobile:

```python
r = df.bulk.isocon("paleosome", frame="immobile", immobile=["Fe2O3"])
r.summary()
```

<!-- output -->
``` { .text .output }
            slope  mass_change  volume_change     frame immobile
Label
melanosome  1.955       -0.488            NaN  immobile    Fe2O3
leucosome   0.181        4.537            NaN  immobile    Fe2O3
```
<!-- /output -->

The slope M<sup>O</sup>/M<sup>A</sup> of the isocon is 1.955 for the melanosome: it lost almost half
its mass. `dC` is the gain or loss of each component in g per 100 g of protolith,
and `rel` the relative change ΔC/C<sup>O</sup>:

```python
r.dC.round(2)
```

<!-- output -->
``` { .text .output }
              SiO2  TiO2   Al2O3  Fe2O3   MnO   MgO    CaO   Na2O   K2O  P2O5
Label
melanosome  -40.02  0.01   -5.68    0.0  0.01 -0.12  -1.20  -1.34 -0.48 -0.01
leucosome   283.32  0.02  106.63    0.0  0.01 -0.79  33.99  26.24  4.47 -0.12
```
<!-- /output -->

```python
r.rel.round(2)
```

<!-- output -->
``` { .text .output }
            SiO2  TiO2  Al2O3  Fe2O3   MnO   MgO   CaO  Na2O   K2O  P2O5
Label
melanosome -0.62  0.02  -0.35    0.0  0.13 -0.03 -0.26 -0.44 -0.21 -0.03
leucosome   4.36  0.05   6.63    0.0  0.11 -0.22  7.37  8.60  1.91 -0.43
```
<!-- /output -->

## Isocon diagram

`plot()` draws the isocon diagram of one sample: altered against original
concentrations, with the isocon through the immobile component(s). Components
above the line were gained, below it lost. `scale` multiplies components so they
spread over the plot:

```python
r.plot(sample="melanosome", scale={"SiO2": 0.25, "MnO": 20, "P2O5": 10}).show()
```

<!-- output -->

![IsoconPlot](../images/tutorials/mass-balance-1.png)
<!-- /output -->

`barplot()` shows the relative gains and losses; `sort="value"` orders the bars:

```python
r.barplot(sample="melanosome", sort="value").show()
```

<!-- output -->

![GainLossPlot](../images/tutorials/mass-balance-2.png)
<!-- /output -->

## Other frames

The other frames are `frame="mass"` (slope 1), `frame="volume"` (slope
ρ<sup>O</sup>/ρ<sup>A</sup>, needs densities) and `frame="slope"` with an explicit `slope=`. With
several immobile components, `fit="lsq"` (default) fits a line through the origin
and `fit="sum"` uses the ratio of summed concentrations (Ague & van Haren 1996).

Volume change needs densities: pass `density` (a column name or a number) and,
if the reference row does not hold the same column, `ref_density`.

Riverin & Hodgson (1980) report mean compositions and densities of increasingly
altered quartz-feldspar porphyry (QFP) around the Millenbach Cu–Zn mine. With
Al₂O₃ and TiO₂ immobile:

```python
from petropandas.data import riverin_hodgson1980

qfp = riverin_hodgson1980.set_index("Label").query("unit == 'QFP'")
r = qfp.bulk.isocon(
    "QFP Fresh", frame="immobile", immobile=["Al2O3", "TiO2"], density="density"
)
r.summary()
```

<!-- output -->
``` { .text .output }
                    slope  mass_change  volume_change     frame     immobile
Label
QFP Weakly altered  0.998        0.002         -0.020  immobile  Al2O3, TiO2
QFP Spotted         0.994        0.006         -0.013  immobile  Al2O3, TiO2
QFP Giant spots     0.945        0.059          0.028  immobile  Al2O3, TiO2
QFP Silicified      0.814        0.228          0.214  immobile  Al2O3, TiO2
QFP Core            0.884        0.131          0.094  immobile  Al2O3, TiO2
```
<!-- /output -->

The same samples at constant volume:

```python
qfp.bulk.isocon("QFP Fresh", frame="volume", density="density").summary().round(
    3
)
```

<!-- output -->
``` { .text .output }
                    slope  mass_change  volume_change   frame immobile
Label
QFP Weakly altered  0.978        0.023           -0.0  volume
QFP Spotted         0.982        0.019            0.0  volume
QFP Giant spots     0.971        0.030           -0.0  volume
QFP Silicified      0.989        0.011            0.0  volume
QFP Core            0.967        0.034           -0.0  volume
```
<!-- /output -->

```python
r.barplot(sample="QFP Silicified", sort="value").show()
```

<!-- output -->

![GainLossPlot](../images/tutorials/mass-balance-3.png)
<!-- /output -->

## Reference suites

When `ref` is a DataFrame with several rows, it is averaged with the
**compositional centre** (the closed geometric mean) instead of the arithmetic
mean. Trace elements in ppm are scaled to wt% for the closure and back.

Ague & van Haren (1996) compared unaltered and hydrothermally altered marbles of
the Wepawaug Schist, with five immobile trace elements:

```python
from petropandas.data import ague_vanharen1996 as wep

unaltered = wep[wep.group == "unaltered"]
altered = wep[wep.group == "altered"]

r = altered.bulk.centre(columns=["LOI"]).bulk.isocon(
    unaltered,
    frame="immobile",
    immobile=["Zr", "Zn", "Ni", "Nb", "Co"],
    fit="sum",
    density=float(altered.density.mean()),
    ref_density="density",
    columns=["LOI"],
)
r.summary()
```

<!-- output -->
``` { .text .output }
   slope  mass_change  volume_change     frame            immobile
0  1.351        -0.26         -0.313  immobile  Zr, Zn, Ni, Nb, Co
```
<!-- /output -->

A mass loss of about 26 % (Ague & van Haren 1996: −27 %). `columns=["LOI"]` adds a
non-formula column as a component.

## Gresens composition-volume diagram

Gresens' (1967) approach does not fix the frame in advance: it computes the
gain or loss of every component as a function of the volume factor f<sub>v</sub>, and the
f<sub>v</sub> at which each component would be immobile (one row per altered sample;
shown transposed here). Potdevin's (1993) gabbro and its mylonite:

```python
from petropandas.data import potdevin1993

df = potdevin1993.set_index("Label")
g = df.bulk.gresens("undeformed", density="density_rel")
g.fv_at_zero.T.round(3)
```

<!-- output -->
``` { .text .output }
Label  mylonite
SiO2      0.961
Al2O3     0.959
FeO       1.130
K2O       0.412
MgO       1.335
...         ...
Nb        1.033
Rb        0.264
Sr        1.285
Y         1.007
Zr        0.791

[16 rows x 1 columns]
```
<!-- /output -->

Gains and losses for a chosen volume factor, e.g. with K₂O immobile:

```python
g.x(g.fv_at_zero["K2O"]).T.round(2)
```

<!-- output -->
``` { .text .output }
Label  mylonite
SiO2     -30.02
Al2O3     -9.35
FeO       -5.46
K2O       -0.00
MgO       -3.80
...         ...
Nb        -3.73
Rb        18.80
Sr      -456.56
Y        -17.96
Zr       -52.74

[16 rows x 1 columns]
```
<!-- /output -->

Leitch & Day (1990) log volume factors for a set of immobile components:

```python
g.log_fv(["Al2O3", "TiO2", "Zr"])
```

<!-- output -->
``` { .text .output }
          Al2O3   TiO2     Zr   mean
Label
mylonite -0.018  0.075 -0.102 -0.015
```
<!-- /output -->

The composition-volume diagram plots every component's gain or loss against f<sub>v</sub>;
the shaded band spans the f<sub>v</sub> values at which the chosen immobile components
cross zero:

```python
g.plot(immobile=["Al2O3", "TiO2", "Zr"], relative=True).show()
```

<!-- output -->

![GresensPlot](../images/tutorials/mass-balance-4.png)
<!-- /output -->

## Next

References for the method and the bundled published examples are in [Theory → Mass balance](../theory/mass-balance.md#references).
