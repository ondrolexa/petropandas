# petropandas

A pandas-accessor library for processing electron microprobe (EMPA) mineral
analyses — convert oxide wt% to APFU, compute structural formulas, estimate
Fe<sup>3+</sup>/Fe<sup>2+</sup>, calculate end-members, validate stoichiometry,
evaluate metasomatic mass transfer, and produce publication-ready plots.

## Highlights

- **Seamless pandas integration** — all operations available as DataFrame
  accessors (`df.oxides`, `df.moles`, `df.cations`, `df.mineral`,
  `df.bulk`)
- **16 IMA mineral objects** — Garnet, Feldspar, Pyroxenes, Micas, Chlorite,
  Epidote, Amphibole, and more
- **33 THERMOCALC activity-composition (a-x) solution models**
- **Fe³⁺/Fe²⁺ estimation** — Droop (1987) and Schumacher (1991) methods
- **Bulk composition tools** — CIPW norm, THERMOCALC/PerpleX/MAGEMin output
  formatting
- **Mass balance** — Grant isocon and Gresens composition-volume diagrams,
  compositional data analysis (clr, alr, ilr, centre)
- **Publication-ready plots** — ScatterPlot, TernaryPlot, ProfilePlot with
  grouped data support, plus IsoconPlot, GainLossPlot and GresensPlot for
  mass balance

## Quick Example

```python
from petropandas import pd, Grt

df = pd.read_csv("garnet.csv")  # oxide wt% columns: SiO2, Al2O3, FeO, ...

# End-member proportions for garnet
df.mineral.end_members(Grt)

# Plot garnet compositions on a ternary diagram
from petropandas import TernaryPlot

t = TernaryPlot(top="Prp+Sps", left="Alm", right="Grs")
t.add(df.mineral.end_members(Grt))
t.show()
```

## Where next

- [Installation](installation.md)
- [Tutorials](tutorials/index.md): [basic usage](tutorials/basic-usage.md),
  [mineral recalculations](tutorials/mineral-recalculations.md),
  [mineral plots](tutorials/mineral-plots.md),
  [bulk rock calculations](tutorials/bulk-rock.md),
  [mass balance](tutorials/mass-balance.md),
  [compositional data](tutorials/compositional-data.md) and the
  [PetroDB database](tutorials/database.md)
- [API reference](api/index.md)
