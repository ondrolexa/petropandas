# Tutorials

Step-by-step guides to petropandas, from loading analyses to mass balance. Every
code block runs against the bundled example data, and the outputs and figures
shown are generated from the current version of petropandas, so you can copy any
example and get the same result.

| Tutorial | Topics |
|----|----|
| [Basic usage](basic-usage.md) | accessors, loading and cleaning data, unit conversions, cations per formula unit, Fe³⁺/Fe²⁺, averages, computed columns |
| [Mineral recalculations](mineral-recalculations.md) | mineral objects, APFU, site allocation, end-members, stoichiometry checks, THERMOCALC a-x models |
| [Mineral plots](mineral-plots.md) | profile, ternary and scatter diagrams |
| [Bulk rock calculations](bulk-rock.md) | oxide ratios, alumina saturation, CIPW norms, classification diagrams, THERMOCALC/Perple_X/MAGEMin input, fractionation |
| [Mass balance](mass-balance.md) | isocon (Grant 1986) and Gresens composition-volume diagrams, reference frames and suites |
| [Compositional data](compositional-data.md) | closure, clr/alr/ilr, compositional centre, variation matrix, perturbation, Aitchison distance |
| [PetroDB database](database.md) | reading and writing microprobe data on a PetroDB server |

The examples use the datasets bundled in `petropandas.data`:

| Dataset | Content |
|----|----|
| `minerals` | 315 microprobe analyses of 21 mineral groups |
| `grt_profile` | 99-point rim-core-rim garnet profile |
| `bulk` | 9 broad-beam EPMA area analyses of one thin section |
| `sazava` | 14 whole-rock analyses of granitoids and basic rocks |
| `avgpelite` | average pelite composition |
| `grant1986`, `leitch_day1990`, `potdevin1993`, `riverin_hodgson1980`, `ague_vanharen1996` | published mass-balance examples (see [Mass balance](mass-balance.md)) |
