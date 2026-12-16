# Quickstart

A complete first session: take raw microprobe analyses, get a structural formula,
end-member proportions and a quality check, plot them and estimate a temperature.
All code runs against the bundled [example data](data.md), so you can paste it
into a notebook and get the same output.

## 1. Load analyses

Any DataFrame with oxide columns (`SiO2`, `Al2O3`, `FeO`, …) in wt% works. Read yours
with `pd.read_csv`, `pd.read_excel` or [`read_epma`](../tutorials/mineral-recalculations.md#reading-microprobe-exports)
for microprobe exports. Here we take the garnet analyses of the bundled dataset:

```python
from petropandas import pd, Grt, Bt, TernaryPlot
from petropandas import thermobaro as tb
from petropandas.data import minerals

grt = minerals.oxides.select("Garnet", on="Mineral").head(5).reset_index(drop=True)
grt[["SiO2", "Al2O3", "FeO", "MgO", "CaO", "MnO"]]
```

<!-- output -->
``` { .text .output }
    SiO2  Al2O3    FeO   MgO   CaO   MnO
0  37.10  21.47  33.07  3.15  1.47  3.33
1  37.20  21.08  33.42  2.96  1.56  3.11
2  36.96  21.23  33.27  3.27  1.50  3.14
3  37.42  21.29  33.58  3.08  1.44  3.20
4  37.17  21.48  33.47  3.17  1.46  3.29
```
<!-- /output -->

`df.oxides` is an **accessor**: calling it returns a cleaned copy with only the
oxide columns, and its methods (`select`, `normalize`, …) work on those columns.

## 2. Structural formula

A mineral is a ready-made object (`Grt`, `Bt`, `Cpx`, … see [Minerals](../theory/minerals.md)).
Pass it to `df.mineral` to recalculate the analyses on the mineral's oxygen basis:

```python
grt.mineral.apfu(Grt).round(3)
```

<!-- output -->
``` { .text .output }
   Si{4+}  Ti{4+}  Al{3+}  Cr{3+}  Fe{3+}  Mg{2+}  Fe{2+}  Mn{2+}  Ca{2+}
0   2.983     0.0   2.017     0.0     0.0   0.378   2.224   0.227   0.127
1   3.000     0.0   2.000     0.0     0.0   0.356   2.257   0.213   0.135
2   2.982     0.0   2.018     0.0     0.0   0.393   2.245   0.215   0.130
3   2.999     0.0   2.001     0.0     0.0   0.368   2.250   0.217   0.124
4   2.980     0.0   2.020     0.0     0.0   0.379   2.244   0.223   0.125
```
<!-- /output -->

The columns are ions in [`Fe{2+}` notation](concepts.md#column-names); each row sums to the
mineral's ideal number of cations. Ferric iron is estimated by the method the mineral
defines (Droop 1987 for garnet), see [Formula recalculation](../theory/formula-recalculation.md).

## 3. End-members and quality

```python
grt.mineral.end_members(Grt).round(3)
```

<!-- output -->
``` { .text .output }
      Prp     Alm    Sps    Grs    Adr    Uvr
0  12.779  75.260  7.675  3.638  0.584  0.065
1  12.034  76.224  7.184  3.970  0.523  0.065
2  13.187  75.270  7.195  3.734  0.550  0.064
3  12.434  76.048  7.340  3.441  0.672  0.064
4  12.749  75.513  7.518  3.608  0.548  0.064
```
<!-- /output -->

Every row is a set of end-member proportions (`Alm`, `Prp`, `Grs`, `Sps`, …). To see whether
the analyses are good garnets at all, score the stoichiometry (1 is ideal):

```python
grt.mineral.stoichiometry_quality(Grt).round(3)
```

<!-- output -->
``` { .text .output }
0    0.996
1    0.997
2    0.998
3    0.997
4    0.998
```
<!-- /output -->

## 4. Plot

Plots take any expression over the columns of the DataFrame you add:

```python
t = TernaryPlot(top="Prp+Sps", left="Alm", right="Grs")
t.add(grt.mineral.end_members(Grt))
t.show()
```

<!-- output -->

![TernaryPlot](../images/tutorials/quickstart-1.png)
<!-- /output -->

## 5. A thermometer

Calibrations live in `petropandas.thermobaro`. Give the oxide analyses of the phases by
role (`grt=`, `bt=`) and a pressure; the result has the temperature and an `in_range` flag
telling whether the analysis lies in the calibrated range. Row *i* of one phase is paired
with row *i* of the other (see [pairing](../tutorials/thermobarometry.md#3-a-mineral-pair-garnet-biotite)):

```python
bt = minerals.oxides.select("Biotite", on="Mineral").head(5).reset_index(drop=True)
tb.registry.get("Grt-Bt", "HodgesSpear1982").temperature(grt=grt, bt=bt, pressure_kbar=5.0).round(0)
```

<!-- output -->
``` { .text .output }
     T_C  in_range
0  586.0      True
1  552.0      True
2  590.0      True
3  560.0      True
4  572.0      True
```
<!-- /output -->

Every published calibration is an object named after its authors and year. You always name the
one you use, because calibrations of one method differ by tens of degrees: see the
[list of calibrations](../theory/calibrations.md) to choose.

## What next

- Learn why the steps are what they are: [Core concepts](concepts.md).
- Do the same for other minerals, or whole-rock data: [Tutorials](../tutorials/index.md).
- See how the pieces fit together: [Design](../design/index.md).
