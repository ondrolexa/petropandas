# Mineral plots

**You will learn** to draw profile, ternary and scatter diagrams of mineral analyses, group data, and save figures.

!!! info "Background"
    How the plot classes are organised: [Design → Input, plotting and database](../design/io-plotting-db.md#plots).
    Their arguments: [API → plotting](../api/plotting.md).

Three plot classes cover the common diagrams for mineral analyses. They share one
pattern: configure the plot, `add()` one or more groups of samples (each becomes a
legend entry), then `show()`, `render()` (returns the matplotlib figure and axes for
further tweaking) or `savefig("file.png")`.

Axes are **expressions** over the DataFrame columns, evaluated by `pandas.eval()`:
`"Prp+Sps"`, `"Si{4+}/Al{3+}"`, `"Al2O3-3*K2O-CaO"`. Ion names need no quoting;
other column names with special characters are back-quoted.

```python
from petropandas import Grt, Bt, Ms, Pl, Kfs, Cld, Crd, St
from petropandas import ProfilePlot, ScatterPlot, TernaryPlot
from petropandas.data import grt_profile, minerals

g = minerals.oxides.select("Garnet", on="Mineral")
profile = grt_profile.mineral.end_members(Grt)
profile.head(3)
```

<!-- output -->
``` { .text .output }
      Prp     Alm    Sps    Grs    Adr    Uvr
0  16.377  73.351  4.601  3.743  1.927  0.000
1  18.334  71.715  4.459  4.565  0.814  0.113
2  18.363  71.182  4.788  4.134  1.533  0.000
```
<!-- /output -->

## Profiles

`ProfilePlot` draws columns against the DataFrame index — here 99 points of a
rim-core-rim traverse across a garnet. `split="auto"` moves columns with much
smaller values to a secondary y-axis:

```python
p = ProfilePlot(
    columns=["Alm", "Prp", "Grs", "Sps"], split="auto", title="Garnet profile"
)
p.add(profile, lw=2)
p.show()
```

<!-- output -->

![Garnet profile](../images/tutorials/mineral-plots-1.png)
<!-- /output -->

Choose the secondary columns yourself with `secondary_columns`, and label the axes:

```python
p = ProfilePlot(
    columns=["Alm", "Prp", "Grs", "Sps"],
    secondary_columns=["Alm"],
    xlabel="point",
    ylabel="Prp, Grs, Sps (mol%)",
    secondary_ylabel="Alm (mol%)",
    title="Garnet zoning",
)
p.add(profile, lw=2)
p.show()
```

<!-- output -->

![Garnet zoning](../images/tutorials/mineral-plots-2.png)
<!-- /output -->

## Ternary diagrams

`TernaryPlot(top, left, right)` closes the three expressions to 100. Limits zoom
into part of the triangle:

```python
t = TernaryPlot(
    top="Prp+Sps",
    left="Alm",
    right="Grs",
    llim=(35, 100),
    tlim=(15, 50),
    title="Garnet compositions",
)
t.add(profile, label="Grt profile")
t.add(g.mineral.end_members(Grt), label="Matrix garnet", marker="s")
t.show()
```

<!-- output -->

![Garnet compositions](../images/tutorials/mineral-plots-3.png)
<!-- /output -->

Any expression works as an apex. An AFM projection from muscovite needs molar
proportions with iron as FeO and apatite removed, which the accessors chain.
(Biotite is left out: projected from muscovite it has negative A and plots below
the FeO–MgO edge.)

```python
afm = TernaryPlot(top="Al2O3-3*K2O-CaO", left="FeO", right="MgO", title="AFM")
for name in ["Garnet", "Muscovite", "Chloritoid", "Cordierite", "Staurolite"]:
    afm.add(
        minerals.oxides.select(name, on="Mineral")
        .oxides.reduce()
        .oxides.apatite_correction()
        .moles.normalize(),
        label=name,
        marker="x",
    )
afm.show()
```

<!-- output -->

![AFM](../images/tutorials/mineral-plots-4.png)
<!-- /output -->

## Scatter plots

`ScatterPlot(x, y)` plots two expressions. With APFU data the expressions use ion
names:

```python
pairs = [
    ("Garnet", Grt),
    ("Biotite", Bt),
    ("Plagioclase", Pl),
    ("Muscovite", Ms),
    ("K-feldspar", Kfs),
    ("Chloritoid", Cld),
    ("Cordierite", Crd),
    ("Staurolite", St),
]
s = ScatterPlot(
    "Si{4+}/Al{3+}",
    "(Ca{2+}+Na{+}+K{+})/(Fe{2+}+Fe{3+}+Mg{2+})",
    xlabel="Si/Al",
    ylabel="(Ca+Na+K)/(Fe+Mg)",
    title="Cation ratios",
)
for name, model in pairs:
    s.add(
        minerals.oxides.select(name, on="Mineral").mineral.apfu(model),
        label=name,
    )
s.show()
```

<!-- output -->

![Cation ratios](../images/tutorials/mineral-plots-5.png)
<!-- /output -->

Keyword arguments of `add()` go to matplotlib, so every group can be styled on its
own; `grid=True` and axis limits are plot options:

```python
apfu = minerals.oxides.select("Garnet", on="Mineral").cations(n_oxygens=12)
s = ScatterPlot(
    "Mg{2+}/(Mg{2+}+Fe{2+})",
    "Ca{2+}",
    xlabel="XMg",
    ylabel="Ca (apfu)",
    grid=True,
    title="Garnet",
)
for rock, group in apfu.groupby(minerals["Rock_Type"]):
    s.add(group, label=rock, s=40, edgecolor="k")
s.show()
```

<!-- output -->

![Garnet](../images/tutorials/mineral-plots-6.png)
<!-- /output -->

## Saving and customising figures

`savefig()` takes the same arguments as matplotlib's. For anything the plot
options do not cover, `render()` returns the figure and axes:

<!-- no-exec -->
```python
fig, ax = s.render()
ax.axvline(0.2, color="0.5", ls="--")
fig.savefig("garnet.pdf")

s.savefig("garnet.png", dpi=300)
```
