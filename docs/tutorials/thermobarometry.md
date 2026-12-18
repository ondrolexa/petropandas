# Thermobarometry

**You will learn** to get a temperature or pressure from oxide analyses: run one calibration, compare several,
run a whole assemblage, couple pressure and temperature, and test a melt for equilibrium.

!!! info "Background"
    What each kind of thermobarometer assumes: [Theory → Thermobarometry](../theory/thermobarometry.md).
    Which calibration to pick, with ranges and references: [Theory → Calibrations](../theory/calibrations.md).
    How the code is organised: [Design → Thermobarometry](../design/thermobaro.md).

`petropandas.thermobaro` (imported as `tb`) offers every published calibration as its own object, named after its
authors and year (`FerryWatson2007`, `HodgesSpear1982`, …). The call always names the one you use. Contents are
in ppm, pressure in kbar, temperature in °C.

## 1. Find a calibration

```python
from petropandas import thermobaro as tb

print(len(tb.registry), "calibrations of", len(tb.registry.methods), "methods")
print([c.name for c in tb.registry.by_method("Grt-Bt")])
print(tb.registry.default("Grt-Bt").name)
```

<!-- output -->
``` { .text .output }
116 calibrations of 44 methods
['FerrySpear1978', 'HodgesSpear1982', 'GangulySaxena1984', 'Holdaway1997', 'Holdaway2000', 'KanekoMiyano2004A', 'KanekoMiyano2004B']
FerrySpear1978
```
<!-- /output -->

`tb.registry.table()` gives the same list as a DataFrame (method, ranges, reference), and `tb.methods_for` lists
the methods the phases you have allow (below).

## 2. One content: Ti-in-zircon

Content-only calibrations take a number, a list, a Series or the name of a column of `data=`. `in_range` tells
whether the result lies in the calibrated range. Activities (`a_tio2`, `a_sio2`) and `pressure_kbar` are accepted
only by calibrations that use them; others raise instead of ignoring the argument. Ti in zircon from
Anderson et al. (2008, Table 1), at `a_TiO2 = 0.7`:

```python
from petropandas.thermobaro import zircon

zircon.FerryWatson2007.temperature([4.1, 6.8, 5.4, 24.9], a_tio2=0.7)
```

<!-- output -->
``` { .text .output }
       T_C  in_range   T_unc
0  697.858      True  11.348
1  743.026      True  11.046
2  721.936      True  11.187
3  880.724      True  12.867
```
<!-- /output -->

The same zircons with all calibrations of the method:

```python
import pandas as pd

ti = [4.1, 6.8, 5.4, 24.9]
pd.DataFrame(
    {c.name: c.temperature(ti, **({"a_tio2": 0.7} if c.accepts_tio2 else {}))["T_C"]
     for c in tb.registry.by_method("Ti-in-zircon")}
).round(0)
```

<!-- output -->
``` { .text .output }
   WatsonHarrison2005  WatsonEtAl2006  FerryWatson2007
0               668.0           668.0            698.0
1               708.0           708.0            743.0
2               689.0           690.0            722.0
3               828.0           828.0            881.0
```
<!-- /output -->

## 3. A mineral pair: garnet-biotite

Pairs are given **by role**: the keyword is the phase (`grt=`, `bt=`), the same for every calibration of a method. Each
calibration recalculates the oxide analyses (wt%) with the Fe³⁺ method of its paper. Row *i* of one phase is paired with row *i*
of the other, so both tables here get a fresh index:

```python
from petropandas import data
from petropandas.thermobaro import garnet_biotite as gb

grt = data.minerals.oxides.select("Garnet", on="Mineral").head(3).reset_index(drop=True)
bt = data.minerals.oxides.select("Biotite", on="Mineral").head(3).reset_index(drop=True)
print(tb.methods_for(["grt", "bt"]))
res = gb.FerrySpear1978.temperature(grt=grt, bt=bt, pressure_kbar=5.0)
res.round(0)
```

<!-- output -->
``` { .text .output }
['Grt-Bt', 'Ti-in-biotite']
     T_C  in_range
0  569.0      True
1  534.0     False
2  572.0      True
```
<!-- /output -->

Rows are never dropped: `in_range` is a mask, and `attrs` records what was used (`calibration`, `reference`, `minerals`,
`pairing`). `pair_on="spot"` pairs by a column (or index level) instead of by position, and lists unmatched rows in
`attrs["pairing"]`:

```python
g = grt.assign(spot=[1, 2, 3])
b = bt.assign(spot=[3, 1, 2])
res = gb.FerrySpear1978.temperature(grt=g, bt=b, pair_on="spot", pressure_kbar=5.0)
print(res["T_C"].round(0).tolist(), res.attrs["pairing"])
```

<!-- output -->
``` { .text .output }
[557.0, 539.0, 579.0] {'how': 'key:spot', 'n': 3, 'unmatched': {'grt': 0, 'bt': 0}}
```
<!-- /output -->

**Change the recalculation.** `minerals={"bt": Bt.variant(...)}` swaps the `Mineral` used for a role, for example to
assume some Fe³⁺ in biotite. The choice is recorded in `attrs["minerals"]`:

```python
from petropandas import Bt

base = gb.Holdaway1997.temperature(grt=grt, bt=bt, pressure_kbar=5.0)
more_fe3 = gb.Holdaway1997.temperature(
    grt=grt, bt=bt, pressure_kbar=5.0, minerals={"bt": Bt.variant(n_oxygens=12, fe3=0.25)}
)
pd.DataFrame({"T_C": base["T_C"], "25% Fe3+ in biotite": more_fe3["T_C"], "in_range": base["in_range"]}).round(0)
```

<!-- output -->
``` { .text .output }
     T_C  25% Fe3+ in biotite  in_range
0  600.0                580.0      True
1  587.0                567.0      True
2  602.0                582.0      True
```
<!-- /output -->

## 4. Compare calibrations and run an assemblage

`tb.compare` puts the calibrations of one method side by side:

```python
tb.compare("Grt-Bt", {"grt": grt, "bt": bt}, pressure_kbar=5.0).xs("T_C", axis=1, level=1).round(0)
```

<!-- output -->
``` { .text .output }
calibration  FerrySpear1978  HodgesSpear1982  GangulySaxena1984  Holdaway1997  Holdaway2000  \
pair
0                     569.0            586.0              565.0         600.0         602.0
1                     534.0            552.0              536.0         587.0         581.0
2                     572.0            590.0              564.0         602.0         603.0

calibration  KanekoMiyano2004A  KanekoMiyano2004B
pair
0                        601.0              600.0
1                        580.0              579.0
2                        603.0              602.0
```
<!-- /output -->

`tb.run` takes a dict of phases, or one long table such as `read_epma` returns with a column of phase names, and runs
every method the phases allow. The result has a row per assemblage and calibration; methods that need a pressure or
temperature you did not give are listed in `attrs["skipped"]`:

```python
both = data.minerals[data.minerals.Mineral.isin(["Garnet", "Biotite"])]
long = both.groupby("Mineral").head(3).copy()
long["spot"] = long.groupby("Mineral").cumcount()
run = tb.run(long, phase_col="Mineral", pair_on="spot", pressure_kbar=5.0, calibrations="all")
run.query("pair == 0").round(0)
```

<!-- output -->
``` { .text .output }
             method        calibration    T_C  in_range
pair
0            Grt-Bt     FerrySpear1978  569.0      True
0            Grt-Bt    HodgesSpear1982  586.0      True
0            Grt-Bt  GangulySaxena1984  565.0      True
0            Grt-Bt       Holdaway1997  600.0      True
0            Grt-Bt       Holdaway2000  602.0      True
0            Grt-Bt  KanekoMiyano2004A  601.0     False
0            Grt-Bt  KanekoMiyano2004B  600.0     False
0     Ti-in-biotite      HenryEtAl2005  523.0      True
```
<!-- /output -->

## 5. Pressure and temperature together

`tb.solve_pt(thermometer, barometer, ...)` iterates a thermometer that takes a pressure with a barometer that takes a
temperature until neither changes by more than `tol`. It returns `T_C`, `P_kbar`, `converged`, `n_iter` and `in_range`, and keeps
the last iterate of rows that do not converge. The worked example of Brey and Köhler (1990) for a garnet peridotite
(printed 1389 °C and 59.1 kbar):

```python
from petropandas.thermobaro import pyroxene as px

opx = pd.DataFrame([dict(SiO2=56.99903, Al2O3=1.25146, Cr2O3=0.26337, FeO=6.42004, MgO=33.52752, CaO=1.53858)])
cpx = pd.DataFrame([dict(SiO2=55.56289, Al2O3=1.89475, Cr2O3=0.52958, FeO=4.43318, MgO=20.33242, CaO=16.15299, Na2O=1.09417)])
grt_p = pd.DataFrame([dict(SiO2=42.25450, TiO2=0.28088, Al2O3=22.22844, Cr2O3=2.22683, FeO=7.40843, MnO=0.28269, MgO=20.73014, CaO=4.58810)])
tb.solve_pt(px.BreyKohler1990, px.BreyKohler1990AlInOpx, opx=opx, cpx=cpx, grt=grt_p, p0_kbar=30.0)[
    ["T_C", "P_kbar", "converged"]
].round(1)
```

<!-- output -->
``` { .text .output }
      T_C  P_kbar  converged
0  1389.0    59.1       True
```
<!-- /output -->

## 6. Melts: mineral-liquid models and equilibrium

Igneous models take the melt (glass or whole rock, oxide wt%) by role `liq=`, plus the crystal (`cpx=`, `ol=`, `pl=`, `amp=`).
The Hawaii pair of Putirka (2008, Table 4), a barometer at the printed 1214 °C and the coupled solution:

```python
from petropandas.thermobaro import pyroxene_liquid as pl

wr = pd.DataFrame([dict(SiO2=50.2, TiO2=2.83, Al2O3=13.74, FeO=11.07, MnO=0.17, MgO=6.6,
                        CaO=10.48, Na2O=2.49, K2O=0.57, Cr2O3=0.202)])
cpx_h = pd.DataFrame([dict(SiO2=52.9, TiO2=0.7, Al2O3=2.1, FeO=7.6, MgO=17.9, CaO=18.7,
                           Na2O=0.27, Cr2O3=0.2)])
p = pl.Putirka2008Eq31.pressure(liq=wr, cpx=cpx_h, temperature_c=1214.0)
print(p["P_kbar"].round(2).iloc[0], "kbar (printed 6.3)")
tb.solve_pt(pl.Putirka2008Eq33, pl.Putirka2008Eq31, liq=wr, cpx=cpx_h, t0_c=1200.0)[
    ["T_C", "P_kbar", "converged", "in_range"]
].round(1)
```

<!-- output -->
``` { .text .output }
6.33 kbar (printed 6.3)
      T_C  P_kbar  converged  in_range
0  1206.0     6.0       True      True
```
<!-- /output -->

A mineral-liquid pair is meaningful only if it was in equilibrium. `tb.check_equilibrium` tests the Fe-Mg distribution
coefficient, and `run(..., equilibrium=True)` adds an `in_equilibrium` column to the results:

```python
amp = pd.DataFrame([{"SiO2": 40.570, "TiO2": 2.450, "Al2O3": 12.820, "FeO": 13.110, "MnO": 0.260,
                     "MgO": 13.020, "CaO": 11.630, "Na2O": 2.200, "K2O": 0.920}])
liq = pd.DataFrame([{"SiO2": 62.317, "TiO2": 0.593, "Al2O3": 17.015, "FeO": 5.579, "MnO": 0.147,
                     "MgO": 1.494, "CaO": 5.199, "Na2O": 3.800, "K2O": 3.840, "P2O5": 0.321, "H2O": 5.0}])
res = tb.run({"amp": amp, "liq": liq}, pressure_kbar=6.2, equilibrium=True)
res[["method", "calibration", "T_C", "P_kbar", "in_equilibrium"]].round(1)
```

<!-- output -->
``` { .text .output }
             method         calibration     T_C  P_kbar in_equilibrium
pair
0            Ol-Liq     Putirka2008Eq14  1020.8     NaN            NaN
0           Opx-Liq         Beattie1993  1115.1     6.2            NaN
0             Amp-T      Putirka2016Eq5   955.9     NaN            NaN
0           Amp-Liq     Putirka2016Eq4a   955.7     NaN           True
0     Ap-saturation  HarrisonWatson1984   953.2     NaN            NaN
```
<!-- /output -->

**Saturation thermometers** take the melt alone. `df.bulk.melt_components()` gives the parameter $M$ they use, and a
`Zr_ppm` column supplies Zr for zircon. For a melt that was not saturated the result is a *minimum* temperature:

```python
from petropandas.thermobaro import saturation

melt = pd.DataFrame({
    "SiO2": [72.0, 50.0], "TiO2": [0.3, 2.0], "Al2O3": [13.0, 14.0], "FeO": [2.0, 10.0],
    "MgO": [0.4, 6.0], "CaO": [1.2, 10.0], "Na2O": [3.5, 2.5], "K2O": [4.5, 0.6],
    "P2O5": [0.05, 0.4], "Zr_ppm": [150.0, 180.0],
})
print(melt.bulk.melt_components()[["M", "Mg#"]].round(3))
tb.compare("Zrn-saturation", {"liq": melt}).xs("T_C", axis=1, level=1).round(0)
```

<!-- output -->
``` { .text .output }
       M    Mg#
0  1.418  0.263
1  3.331  0.517
calibration  WatsonHarrison1983  Boehnke2013
pair
0                         778.0        730.0
1                         668.0        561.0
```
<!-- /output -->

The second melt (a basalt, M = 3.3) is outside the calibration of both zircon equations, and `in_range` says so.

## 7. Solution-model thermobarometers

Calibrations from solution models (garnet-hornblende, garnet-orthopyroxene, olivine-spinel, calcite-dolomite, two feldspars, GASP, garnet-mica) work like the
others, taking a component table or the phases by role. Calcite-dolomite from the Mg and Fe of calcite:

```python
from petropandas.thermobaro import solution_models as sm

cc = pd.DataFrame({"cc_Mg": [0.03, 0.06, 0.10], "cc_Fe": [0.0, 0.0, 0.0]})
sm.AnovitzEssene1987.temperature(cc)[["T_C", "in_range"]].round(0)
```

<!-- output -->
``` { .text .output }
     T_C  in_range
0  429.0      True
1  564.0      True
2  674.0      True
```
<!-- /output -->

Net-transfer barometers need a temperature, and several of them take three phases. Garnet-hornblende-plagioclase-quartz
(Kohn and Spear 1990) from two of the garnet amphibolites of the paper (Table 2), each with its own temperature:

```python
from petropandas.thermobaro import garnet_hornblende_barometers as gh

ox = ["SiO2", "Al2O3", "TiO2", "MgO", "FeO", "MnO", "CaO", "Na2O", "K2O"]
grt = pd.DataFrame(
    [[38.42, 21.93, 0.0, 4.35, 28.75, 3.38, 4.78, 0.0, 0.0], [38.34, 22.02, 0.0, 3.30, 28.84, 2.83, 7.03, 0.0, 0.0]],
    columns=ox, index=["CD-301G", "BP-3A"],
)
amp = pd.DataFrame(
    [[42.44, 19.48, 0.42, 8.94, 13.99, 0.30, 10.66, 2.10, 0.35], [43.82, 14.98, 0.70, 9.03, 16.84, 0.26, 11.25, 1.25, 0.64]],
    columns=ox, index=["CD-301G", "BP-3A"],
)
pl = pd.DataFrame(  # X_An 0.345 and 0.268
    [[59.58, 25.61, 0.0, 0.0, 0.0, 0.0, 7.23, 7.58, 0.0], [61.59, 24.25, 0.0, 0.0, 0.0, 0.0, 5.64, 8.51, 0.0]],
    columns=ox, index=["CD-301G", "BP-3A"],
)
temperature = pd.Series([575.0, 600.0], index=grt.index)
pd.DataFrame(
    {c.name: c.pressure(grt=grt, amp=amp, pl=pl, temperature_c=temperature)["P_kbar"] for c in gh.CALIBRATIONS}
).round(1)
```

<!-- output -->
``` { .text .output }
         KohnSpear1990Mg  KohnSpear1990Fe
CD-301G              7.3              7.2
BP-3A                8.7              8.8
```
<!-- /output -->

The Mg and Fe reactions agree within 0.1 kbar here; the printed pressures of the paper (7.5 and 9.0 kbar) come from other
equilibria and scatter by 0.3-0.4 kbar around the equation. The garnet-biotite and garnet-muscovite families of
Holdaway (2000), Kaneko and Miyano (2004), Wu et al. (2004) and Wu and Zhao (2006) are used the same way, and
`tb.solve_pt(WuZhao2006A, WuZhao2006MgA, grt=g, ms=m, pl=p)` couples the muscovite thermometer with its barometer.

For phengite, `GreenHellman1982Pelitic` (and its low-mg and basaltic forms) is a second garnet-white mica thermometer, and
`MassonneSchreyer1987` a pressure from the Si content of phengite, a minimum unless K-feldspar, phlogopite and quartz
coexist with it: `tb.solve_pt(GreenHellman1982Pelitic, MassonneSchreyer1987, grt=g, ms=m)`.
`KamzolkinEtAl2016` is a second, empirical phengite barometer, and `HynesForest1988Eq9`/`Eq10` are garnet-muscovite
thermometers for low-grade pelites. `CoggonHolland2002` uses an activity model of phengite, and with kyanite and
quartz its barometers `CoggonHolland2002Fe`/`Mg` (method `Grt-Ky-Phe-Qz`) give the pressure.
Chlorite with quartz is a thermometer of its own (method `Chl-Qz`): `BourdelleEtAl2013` below 350 °C, and
`LanariEtAl2014Chl1`/`Chl2` with or without Fe³⁺.

## 8. Plots

`CalibrationComparePlot` shows the calibrations of a method side by side (the result of `tb.compare()`); open markers are
outside the calibrated range. With `reference=` the reference becomes the x axis and a 1:1 line shows each calibration's error:

```python
from petropandas import CalibrationComparePlot, PTPlot

m = data.minerals
phases = {
    "grt": m[m.Mineral == "Garnet"].head(4).reset_index(drop=True),
    "bt": m[m.Mineral == "Biotite"].head(4).reset_index(drop=True),
}
cmp = tb.compare("Grt-Bt", phases, pressure_kbar=5)
p = CalibrationComparePlot(title="Garnet-biotite at 5 kbar")
p.add(cmp)
p.show()
```

<!-- output -->

![Garnet-biotite at 5 kbar](../images/tutorials/thermobarometry-1.png)
<!-- /output -->

`PTPlot` draws results and, with `add_curve()`, the curve of a calibration at the composition of one row. The crossing of a
thermometer and a barometer curve is the P-T estimate of that row:

```python
plag = pd.DataFrame([{"SiO2": 56.0, "Al2O3": 27.0, "CaO": 9.5, "Na2O": 6.0, "K2O": 0.2}])
p = PTPlot(title="Row 0: Grt-Bt and GASP", t_range=(400, 800), p_range=(0, 12))
p.add_curve(gb.FerrySpear1978, phases={k: phases[k] for k in ("grt", "bt")}, row=0)
p.add_curve(sm.HodgesSpear1982, phases={"grt": phases["grt"], "pl": plag}, row=0)
p.show()
```

<!-- output -->

![Row 0: Grt-Bt and GASP](../images/tutorials/thermobarometry-2.png)
<!-- /output -->

## 9. Benchmarks

`data.thermobaro_benchmarks` holds the published cases the calibrations are tested against (`kind` is `printed`, `secondary` or
`recomputed`; see [Theory](../theory/thermobarometry.md#benchmarks)). `tb.benchmark()` runs them with the calibration each names:

```python
res = tb.benchmark(method="Ti-in-zircon", calibration="FerryWatson2007")
res[["kind", "content_ppm", "a_tio2", "expected_T_C", "T_C", "diff_C", "passed"]].round(1)
```

<!-- output -->
``` { .text .output }
          kind  content_ppm  a_tio2  expected_T_C    T_C  diff_C  passed
5    secondary          4.1     0.7         698.0  697.9    -0.1    True
7    secondary          6.8     0.7         743.0  743.0     0.0    True
8    secondary          6.8     0.7         690.0  690.1     0.1    True
10   secondary          5.4     0.7         722.0  721.9    -0.1    True
12   secondary         24.9     0.7         881.0  880.7    -0.3    True
..         ...          ...     ...           ...    ...     ...     ...
19     printed         10.5     0.5         750.0  750.0    -0.0    True
20     printed          6.2     NaN         702.0  702.1     0.1    True
21  recomputed          6.2     NaN         750.0  750.0    -0.0    True
22     printed         17.8     NaN         803.0  802.8    -0.2    True
23  recomputed         17.8     NaN         750.0  750.0     0.0    True

[16 rows x 7 columns]
```
<!-- /output -->

Your own cases can be run the same way: give `benchmark(cases=...)` a table with the columns of `data.thermobaro_benchmarks`.
The Hodges and Spear (1982) pairs and the Ferry and Spear (1978) experiments are bundled as `data.hodges_spear1982` and
`data.ferry_spear1978`.

## Where to find the rest

| Family | Module | Notes |
|--------|--------|-------|
| Ti-in-zircon / quartz, Zr-in-rutile / titanite, Ti-in-biotite | `zircon`, `quartz`, `rutile`, `titanite`, `biotite` | [trace elements](../theory/thermobarometry.md#trace-elements-in-zircon-quartz-rutile-titanite-biotite) |
| Garnet-biotite, garnet-clinopyroxene | `garnet_biotite`, `garnet_clinopyroxene` | [Grt-Bt](../theory/thermobarometry.md#garnet-biotite), [Grt-Cpx](../theory/thermobarometry.md#garnet-clinopyroxene) |
| Amphibole-plagioclase, Al-in-hornblende | `amphibole_plagioclase`, `amphibole_barometer` | [Amp-Pl](../theory/thermobarometry.md#amphibole-plagioclase-and-al-in-hornblende) |
| Pyroxenes, Fe-Ti oxides | `pyroxene`, `two_pyroxene`, `fe_ti_oxides` | [pyroxenes](../theory/thermobarometry.md#pyroxene-sites) |
| Mineral-liquid | `pyroxene_liquid`, `olivine_liquid`, `plagioclase_liquid`, `feldspar_liquid`, `amphibole_liquid`, `beattie` | [mineral-liquid](../theory/thermobarometry.md#mineral-liquid-models) |
| Saturation | `saturation` | [saturation](../theory/thermobarometry.md#saturation-thermometers) |
| Solution models | `solution_models`, `feldspar_ternary` | [solution models](../theory/thermobarometry.md#solution-model-thermobarometers) |

All objects are documented in the [API reference](../api/thermobaro.md).
