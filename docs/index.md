---
hide:
  - navigation
  - toc
---

<div class="pp-home" markdown>

<div class="pp-hero" markdown>

<div class="pp-hero-text" markdown>

# petropandas { .pp-title }

From microprobe spot to pressure and temperature, in plain pandas.
{ .pp-headline }

Structural formulas, end-members, thermobarometry, whole-rock geochemistry and
publication-ready plots, all on the DataFrame you already have.
{ .pp-intro }

[Get started](getting-started/quickstart.md){ .md-button .md-button--primary }
[Tutorials](tutorials/index.md){ .md-button }
{ .pp-actions }

`pip install petropandas`
{ .pp-install }

</div>

<div class="pp-hero-code" data-md-color-scheme="slate" markdown>

<!-- no-exec -->
```python title="analysis.py"
from petropandas import Grt, TernaryPlot
from petropandas import thermobaro as tb
from petropandas.io import read_epma

df = read_epma("probe.xlsx")
grt = df.oxides.select("Grt", on="Mineral")
bt = df.oxides.select("Bt", on="Mineral")

em = grt.mineral.end_members(Grt)
T = tb.compare("Grt-Bt", {"grt": grt, "bt": bt},
               pressure_kbar=5)
plot = TernaryPlot("Prp", "Alm", "Grs")
plot.add(em)
plot.show()
```

</div>

</div>

## From analyses to results { .pp-rule }

No file conversion, no spreadsheet templates, no new data model. Load your analyses with pandas and ask for
what you need:

```python
from petropandas import Grt, thermobaro as tb
from petropandas.data import minerals

grt = minerals.oxides.select("Garnet", on="Mineral").head(4).reset_index(drop=True)
grt.mineral.end_members(Grt).round(1)
```

<!-- output -->
``` { .text .output }
    Prp   Alm  Sps  Grs  Adr  Uvr
0  12.8  75.3  7.7  3.6  0.6  0.1
1  12.0  76.2  7.2  4.0  0.5  0.1
2  13.2  75.3  7.2  3.7  0.5  0.1
3  12.4  76.0  7.3  3.4  0.7  0.1
```
<!-- /output -->

Is your temperature robust, or an artefact of the calibration you picked? Compare them side by side:

```python
bt = minerals.oxides.select("Biotite", on="Mineral").head(4).reset_index(drop=True)
result = tb.compare("Grt-Bt", {"grt": grt, "bt": bt}, pressure_kbar=5.0)
result.xs("T_C", axis=1, level=1).T.round(0)
```

<!-- output -->
``` { .text .output }
pair                   0      1      2      3
calibration
FerrySpear1978     569.0  534.0  572.0  544.0
HodgesSpear1982    586.0  552.0  590.0  560.0
GangulySaxena1984  565.0  536.0  564.0  542.0
Holdaway1997       600.0  587.0  602.0  590.0
Holdaway2000       602.0  581.0  603.0  586.0
KanekoMiyano2004A  601.0  580.0  603.0  585.0
KanekoMiyano2004B  600.0  579.0  602.0  584.0
```
<!-- /output -->

## Figures from a few lines of code { .pp-rule }

<div class="pp-plate" markdown>

<figure markdown>
![AFM diagram of metapelite minerals](images/tutorials/mineral-plots-4.png)
<figcaption markdown="span">**Ternary diagrams.** Metapelite minerals in an AFM projection. [Mineral plots](tutorials/mineral-plots.md)</figcaption>
</figure>

<figure markdown>
![Thermobarometry results in P-T space](images/tutorials/thermobarometry-1.png)
<figcaption markdown="span">**Thermobarometry.** Garnet-biotite temperatures from four calibrations. [Thermobarometry](tutorials/thermobarometry.md)</figcaption>
</figure>

<figure markdown>
![P-T pseudosection with a prograde path](images/tutorials/magemin-2.png)
<figcaption markdown="span">**Pseudosections.** MAGEMin equilibria with a prograde path. [MAGEMin](tutorials/magemin.md)</figcaption>
</figure>

<figure markdown>
![Isocon diagram of a migmatite](images/tutorials/mass-balance-1.png)
<figcaption markdown="span">**Mass balance.** Isocon diagram of a migmatite. [Mass balance](tutorials/mass-balance.md)</figcaption>
</figure>

</div>

## What is inside { .pp-rule }

Accessors
:   `df.mineral`, `df.bulk` and friends clean the input and track units, from wt% and ppm
    to moles and atoms per formula unit. [Core concepts](getting-started/concepts.md)

Mineral chemistry
:   25 ready-made minerals with Fe<sup>3+</sup> estimation, site allocation, end-members and a
    stoichiometry score that flags bad analyses. [Mineral recalculations](tutorials/mineral-recalculations.md)

Thermobarometry
:   more than 100 calibrations named after their papers, with range flags and more than 800 benchmark cases
    from the literature. [Calibrations](theory/calibrations.md)

Phase equilibria
:   39 THERMOCALC a-x models, THERMOCALC and Perple_X input, and MAGEMin pseudosections.
    [MAGEMin equilibria](tutorials/magemin.md)

Whole rocks
:   CIPW norm, alumina saturation, isocon and Gresens mass balance, and compositional data
    analysis with detection limits. [Bulk rock](tutorials/bulk-rock.md)

Input files
:   Readers for microprobe Excel exports and Bureau Veritas, ACME and Actlabs reports, and a
    client for the PetroDB database. [Reading data](tutorials/mineral-recalculations.md#reading-microprobe-exports)

## Install { .pp-rule }

petropandas requires Python 3.14 or later.

=== "uv"

    ```bash
    uv add petropandas
    ```

=== "pip"

    ```bash
    pip install petropandas
    ```

## Where next { .pp-rule }

New here? The [Quickstart](getting-started/quickstart.md) takes you from installation to a first
result. The [tutorials](tutorials/index.md) work through one task at a time.
[Design](design/index.md) explains how the package is organised, [Theory](theory/index.md) gives the
equations, assumptions and references behind each calculation, and the
[API reference](api/index.md) lists every function. The source is on
[GitHub](https://github.com/ondrolexa/petropandas).

</div>
