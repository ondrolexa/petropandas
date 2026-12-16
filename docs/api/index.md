# API reference

The complete reference of everything importable from `petropandas`, generated from the docstrings. Members of each
class are listed **alphabetically**, with a summary table at the top of each class.

!!! tip "Looking for how things fit together?"
    This section answers "what are the arguments of X?". For "which function do I need?" see the
    [Tutorials](../tutorials/index.md), for the architecture the [Design](../design/index.md) section, and for the
    equations and assumptions [Theory](../theory/index.md).

## Modules

| Page | Contents |
|------|----------|
| [accessors](accessors.md) | `df.oxides`, `df.moles`, `df.cations`, `df.elements`, `df.mineral`, `df.bulk` and the Series accessor |
| [minerals](minerals.md) | `Mineral`, `Formula`, the mineral registry `mdb` and the THERMOCALC `hpxeos` phases |
| [ima](ima.md) | IMA mineral symbols: names, abbreviations and typo correction |
| [calc](calc.md) | the pure functions behind the accessors: unit conversion, valence, norms |
| [thermobaro](thermobaro.md) | calibrations, the registry, `run`, `compare`, `solve_pt` and the benchmark runner |
| [masstransfer](masstransfer.md) | isocon, Gresens and compositional-data functions and result classes |
| [plotting](plotting.md) | `ScatterPlot`, `TernaryPlot`, `ProfilePlot`, `IsoconPlot`, `GainLossPlot`, `GresensPlot`, `PTPlot`, `CalibrationComparePlot` |
| [io](io.md) | readers for microprobe and laboratory files |
| [database](database.md) | the `PetroDB` REST client and its data model |
| [mageminapi](mageminapi.md) | optional: MAGEMin equilibria and pseudosections as DataFrames |

## Which accessor?

| I have… | Use | Then |
|---------|-----|------|
| oxide wt% of one mineral | `df.mineral` | `.apfu(Grt)`, `.end_members(Grt)`, `.check_stoichiometry(Grt)` |
| any oxide table | `df.oxides` | `.select()`, `.normalize()`, `.split_valence()`, `.mean()` |
| whole-rock oxides and traces | `df.bulk` | `.cipw()`, `.isocon()`, `.TCbulk()`, `.clr()` |
| a table to convert | `df.oxides()`, `df.moles()`, `df.cations(n_oxygens=N)` | any unit to any unit |
| trace elements | `df.elements` | `.select()`, `.moles()` |

Example datasets are on [Getting started → Example data](../getting-started/data.md).
