# Example data

The datasets bundled in `petropandas.data` are what every example in this documentation runs
on, so you can reproduce them exactly.

```python
from petropandas.data import minerals, grt_profile, bulk, cipw_almishwat2015, avgpelite
```

## Microprobe and whole-rock data

| Dataset       | Rows | Content |
|---------------|-----:|---------|
| `minerals`    | 315  | EPMA analyses of 21 mineral groups (`Mineral` column) |
| `grt_profile` | 99   | rim–core–rim garnet profile |
| `bulk`        | 9    | broad-beam EPMA area analyses of one thin section |
| `cipw_almishwat2015` | 119 | whole-rock analyses of volcanic and plutonic rocks (Al-Mishwat 2015), with their CIPWFULL norms |
| `avgpelite`   | 1    | average pelite composition |

## Published test cases

These reproduce results from the literature and double as regression tests.

| Dataset | Rows | Used for |
|---------|-----:|----------|
| `thermobaro_benchmarks`, `hodges_spear1982`, `ferry_spear1978` | | thermobarometer test cases ([benchmarks](../tutorials/thermobarometry.md#9-benchmarks)) |
| `grant1986` | 3 | migmatite paleosome/melanosome/leucosome (Grant 1986) |
| `leitch_day1990` | 21 | Bralorne vein wall rocks with SG and distance (Leitch & Day 1990) |
| `potdevin1993` | 2 | Rouergue gabbro and mylonite (Potdevin 1993) |
| `riverin_hodgson1980` | 17 | Millenbach alteration facies means with densities (Riverin & Hodgson 1980) |
| `ague_vanharen1996` | 13 | Wepawaug marbles, unaltered/altered, traces in ppm (Ague & van Haren 1996) |
| `cipw_almishwat2015` | 119 | analyses of volcanic (`V`) and plutonic (`P`) rocks with the CIPWFULL norm in the `norm_*` columns (Al-Mishwat 2015) |
| `cipw_almishwat2015_fe` | 30 | ten rocks, each normed with the measured iron, all iron as Fe₂O₃ and all iron as FeO (`Fe_treatment`) |
| `cipw_pruseth2009` | 3 | the worked examples of Pruseth (2009): an iron-rich ultrabasic rock as analysed and with Le Maitre iron, and a basic rock normed also by SINCLAS |

The mass-balance sets are used in the [Mass balance](../tutorials/mass-balance.md) tutorial. The CIPW sets are transcribed
from the publications (`scripts/extract_cipw_datasets.py`); the `norm_*` columns hold the norms as the authors printed them,
so the CIPWFULL ones differ where that program departs from the Standard Igneous Norm (see [CIPW norm](../theory/bulk-rock.md#cipw-norm)).
