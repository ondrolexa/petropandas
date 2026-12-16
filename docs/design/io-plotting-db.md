# Input, plotting and database

## File readers (`petropandas.io`)

| Reader | Source |
|--------|--------|
| `read_epma` | microprobe Excel exports (JEOL summaries) |
| `read_bureau_veritas`, `read_acme` | commercial-lab whole-rock CSV reports |
| `read_actlabs` | Actlabs xlsx/xls |

Each lab module parses its layout into `Analyte` records plus sample rows, and
`io/_common.py:finalize` builds the samples-only DataFrame. `"<dl"` strings are
kept, `petro_units` is deliberately *not* set (so accessor cleaning still runs), and per-column
`petro_part_units`, `petro_dl`, `petro_methods` and `petro_source` go to `attrs`.
A new lab is a module with a grid-level `parse_*` and a file-level `read_*`, exported from `io/__init__.py`.

## Plots

All plots subclass `BasePlot` and share `add()`, `render()`, `show()` and `savefig()`. Axes
are `pandas.eval()` expressions over the columns of the DataFrame you add, so no
reshaping is needed.

| Class | For |
|-------|-----|
| `ScatterPlot`, `TernaryPlot`, `ProfilePlot` | mineral compositions, grouped data |
| `IsoconPlot`, `GainLossPlot`, `GresensPlot` | mass-balance results |
| `PTPlot`, `CalibrationComparePlot` | thermobarometry results |

## Database client

[`PetroDB`][petropandas._database.PetroDB] is a REST client for a separate microprobe-database
web service (projects → samples → analyses, with grains and profiles). It is independent of the local
oxide pipeline: it returns DataFrames you then feed to the accessors, and uploads them back.
Tutorial: [PetroDB database](../tutorials/database.md).
