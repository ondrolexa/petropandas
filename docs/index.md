---
hide:
  - navigation
  - toc
---

<div class="pp-hero" markdown>
<div class="pp-hero__text" markdown>

<span class="pp-badge">Open-source petrology for Python</span>

# petropandas

<p class="pp-tagline">From microprobe spot to <span>pressure and temperature</span>, in plain pandas.</p>

<p class="pp-lead">Structural formulas, end-members, thermobarometry, whole-rock geochemistry and
publication-ready plots, all on the DataFrame you already have.</p>

[Get started in 5 minutes](getting-started/quickstart.md){ .md-button .md-button--primary }
[Browse the tutorials](tutorials/index.md){ .md-button }

</div>
<div class="pp-hero__code" markdown>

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

<div class="pp-stats" markdown>

- **25** ready-made minerals
- **39** THERMOCALC a-x models
- **86** thermobarometer calibrations
- **800+** benchmark cases from the literature

</div>

## From analyses to answers in a few lines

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
```
<!-- /output -->

## Why petropandas

<div class="grid cards" markdown>

- :material-table:{ .lg .middle } **It is just pandas**

    ---

    Filter, group, merge and export as usual. Accessors such as `df.mineral` and `df.bulk` clean the
    input and track units for you, from wt% and ppm to moles and atoms per formula unit.

    [:octicons-arrow-right-24: Core concepts](getting-started/concepts.md)

- :material-hexagon-multiple:{ .lg .middle } **Mineral chemistry done properly**

    ---

    Fe<sup>3+</sup> estimation, site allocation, end-members and a 0–1 stoichiometry score that flags bad
    analyses before they reach your figures.

    [:octicons-arrow-right-24: Mineral recalculations](tutorials/mineral-recalculations.md)

- :material-thermometer:{ .lg .middle } **Thermobarometry you can defend**

    ---

    Every calibration is named after its paper, flags results outside its range and can be tested against
    published values. Solve P and T together or run a whole assemblage at once.

    [:octicons-arrow-right-24: Calibrations](theory/calibrations.md)

- :material-chart-scatter-plot:{ .lg .middle } **Ready for phase equilibria**

    ---

    Use THERMOCALC a-x models like any mineral, write THERMOCALC and Perple_X input, or compute MAGEMin
    pseudosections from Python.

    [:octicons-arrow-right-24: MAGEMin equilibria](tutorials/magemin.md)

- :material-scale-balance:{ .lg .middle } **Whole rocks too**

    ---

    CIPW norm, alumina saturation, isocon and Gresens mass balance, and compositional data analysis with
    proper treatment of detection limits.

    [:octicons-arrow-right-24: Bulk rock](tutorials/bulk-rock.md)

- :material-file-import:{ .lg .middle } **Starts from your files**

    ---

    Readers for microprobe Excel exports and Bureau Veritas, ACME and Actlabs reports keep units and
    detection limits. A client for the PetroDB database is included.

    [:octicons-arrow-right-24: Reading data](tutorials/mineral-recalculations.md#reading-microprobe-exports)

</div>

## Figures from a few lines of code

<div class="pp-gallery" markdown>

<figure markdown="span">
  [![AFM diagram of metapelite minerals](images/tutorials/mineral-plots-4.png)](tutorials/mineral-plots.md)
  <figcaption>Ternary diagrams</figcaption>
</figure>

<figure markdown="span">
  [![P-T pseudosection with a prograde path](images/tutorials/magemin-2.png)](tutorials/magemin.md)
  <figcaption>Pseudosections</figcaption>
</figure>

<figure markdown="span">
  [![Isocon diagram of a migmatite](images/tutorials/mass-balance-1.png)](tutorials/mass-balance.md)
  <figcaption>Isocon mass balance</figcaption>
</figure>

</div>

## Open about its methods

Black boxes do not survive peer review. The [Theory](theory/index.md) section gives the equations,
assumptions and references behind every calculation, the [Design](design/index.md) section shows how the
code fits together, and the source is on [GitHub](https://github.com/ondrolexa/petropandas).

## Install

petropandas requires Python 3.14 or later.

=== "uv"

    ```bash
    uv add petropandas
    ```

=== "pip"

    ```bash
    pip install petropandas
    ```

Then follow the [Quickstart](getting-started/quickstart.md), or look up any function in the
[API reference](api/index.md).
