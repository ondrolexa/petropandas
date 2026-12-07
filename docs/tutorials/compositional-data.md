# Compositional data

Geochemical analyses are **compositions**: only the ratios between components
carry information, because the parts are tied to a fixed total. Ordinary
statistics on raw percentages (means, variances, correlations, distances) can
mislead. Every composition accessor — `df.oxides` (wt%), `df.moles` (molar
proportions), `df.cations` (APFU) and `df.bulk` (whole rock, mixed units) —
provides the core tools of compositional data analysis (CoDa) after Egozcue &
Pawlowsky-Glahn (2019) and Greenacre et al. (2023).

Log-ratio transforms need strictly positive parts: zeros, values below detection
limit and missing values raise an error rather than being dropped silently (see
[Zeros and detection limits](#zeros-and-detection-limits)). In `df.bulk`, oxides
are taken as wt% and element columns (`Zr`, `Rb`, …) as ppm, and every part is
scaled to wt% before closing; record other units with `units={...}` or
`df.bulk.set_units(...)`. Non-formula columns (e.g. `LOI`) can be added as parts
with `columns=[...]`.

```python
from petropandas import clr_inv, pd
from petropandas.data import ague_vanharen1996 as wep

parts = ["SiO2", "Al2O3", "Fe2O3", "MgO", "CaO", "K2O", "LOI"]
marble = wep.set_index("Label")[["group", *parts]]
marble.head()
```

<!-- output -->
``` { .text .output }
           group  SiO2  Al2O3  Fe2O3   MgO   CaO   K2O   LOI
Label
27     unaltered  26.8   5.72   2.44  2.12  32.6  1.81  27.9
28     unaltered  29.0   7.43   4.08  5.53  26.2  1.56  24.5
32     unaltered  28.7   7.61   4.08  3.08  28.7  1.98  24.3
36     unaltered  24.4   7.11   4.61  3.17  28.7  2.15  27.7
37     unaltered  31.3   4.78   2.93  5.71  26.3  1.26  27.2
```
<!-- /output -->

## Closure

`closure()` rescales each row to a constant sum `kappa` (100 by default):

```python
closed = marble.bulk.closure(columns=["LOI"])
closed.head()
```

<!-- output -->
``` { .text .output }
         SiO2  Al2O3  Fe2O3    MgO     CaO    K2O     LOI
Label
27     26.964  5.755  2.455  2.133  32.800  1.821  28.071
28     29.502  7.558  4.151  5.626  26.653  1.587  24.924
32     29.152  7.730  4.144  3.128  29.152  2.011  24.683
36     24.939  7.267  4.712  3.240  29.334  2.197  28.312
37     31.464  4.805  2.945  5.740  26.437  1.267  27.342
```
<!-- /output -->

## Log-ratio transforms

The centred log-ratio `clr()` takes the log of each part over the geometric mean
of its row. Its rows sum to zero:

```python
z = marble.bulk.clr(columns=["LOI"])
z.head()
```

<!-- output -->
``` { .text .output }
        SiO2  Al2O3  Fe2O3    MgO    CaO    K2O    LOI
Label
27     1.277 -0.268 -1.120 -1.260  1.473 -1.418  1.317
28     1.168 -0.194 -0.794 -0.490  1.066 -1.755  0.999
32     1.193 -0.135 -0.758 -1.039  1.193 -1.481  1.026
36     1.011 -0.222 -0.655 -1.029  1.174 -1.418  1.138
37     1.354 -0.525 -1.015 -0.348  1.180 -1.859  1.213
```
<!-- /output -->

```python
round(float(z.sum(axis=1).abs().max()), 12)
```

<!-- output -->
``` { .text .output }
0.0
```
<!-- /output -->

`clr_inv()` maps back to the closed composition:

```python
clr_inv(z).head(3)
```

<!-- output -->
``` { .text .output }
         SiO2  Al2O3  Fe2O3    MgO     CaO    K2O     LOI
Label
27     26.964  5.755  2.455  2.133  32.800  1.821  28.071
28     29.502  7.558  4.151  5.626  26.653  1.587  24.924
32     29.152  7.730  4.144  3.128  29.152  2.011  24.683
```
<!-- /output -->

The additive log-ratio `alr()` divides by a chosen reference part:

```python
marble.bulk.alr("Al2O3", columns=["LOI"]).head(3)
```

<!-- output -->
``` { .text .output }
        SiO2  Fe2O3    MgO    CaO    K2O    LOI
Label
27     1.544 -0.852 -0.993  1.740 -1.151  1.585
28     1.362 -0.599 -0.295  1.260 -1.561  1.193
32     1.327 -0.623 -0.905  1.327 -1.346  1.161
```
<!-- /output -->

The isometric log-ratio `ilr()` gives D−1 orthonormal coordinates — the ones to
use for multivariate statistics. By default it uses pivot balances (part j against
all later parts); `basis="helmert"` gives Helmert coordinates (part j against all
earlier parts; the default of the R package `compositions`), and a sequential
binary partition (`sbp`, a matrix of +1/−1/0) gives balances of your own choice.
All are orthonormal, so distances and variances do not depend on the choice. The
parts and partition are stored with the result, so `ilr_inv()` needs no further
arguments:

```python
marble.bulk.ilr(columns=["LOI"]).head(3)
```

<!-- output -->
``` { .text .output }
        ilr1       ilr2   ilr3   ilr4   ilr5   ilr6
Label
27     1.379 -6.022e-02 -1.026 -1.487  1.244 -1.934
28     1.261  4.064e-04 -0.670 -0.513  1.179 -1.947
32     1.288  7.044e-02 -0.611 -1.113  1.160 -1.773
```
<!-- /output -->

## Centre and variability

The **compositional centre** — the closed geometric mean — replaces the
arithmetic mean. With `groupby` it is computed for each group:

```python
centres = marble.bulk.centre(groupby="group", columns=["LOI"])
centres
```

<!-- output -->
``` { .text .output }
             SiO2  Al2O3  Fe2O3    MgO     CaO    K2O     LOI
group
altered    30.482  7.125  4.931  5.826  33.658  0.202  17.776
unaltered  28.597  5.965  3.364  4.184  28.937  1.645  27.307
```
<!-- /output -->

The variation matrix holds the variance of every pairwise log-ratio,
var[log(xᵢ/xⱼ)]: small values mark parts that vary together.

```python
marble.bulk.variation_matrix(columns=["LOI"])
```

<!-- output -->
``` { .text .output }
        SiO2  Al2O3  Fe2O3    MgO    CaO    K2O    LOI
SiO2   0.000  0.042  0.083  0.103  0.028  3.187  0.149
Al2O3  0.042  0.000  0.047  0.176  0.050  3.349  0.226
Fe2O3  0.083  0.047  0.000  0.142  0.077  3.547  0.274
MgO    0.103  0.176  0.142  0.000  0.132  3.501  0.289
CaO    0.028  0.050  0.077  0.132  0.000  3.071  0.118
K2O    3.187  3.349  3.547  3.501  3.071  0.000  2.226
LOI    0.149  0.226  0.274  0.289  0.118  2.226  0.000
```
<!-- /output -->

Total variance summarises the spread of the sample. It is reported in two
conventions, so the one used must be stated: `"sum"` (sum of clr variances) or
`"mean"` (the same divided by the number of parts D).

```python
{
    group: round(rows.bulk.total_variance(convention="sum", columns=["LOI"]), 3)
    for group, rows in marble.groupby("group")
}
```

<!-- output -->
``` { .text .output }
{'altered': 3.79, 'unaltered': 0.307}
```
<!-- /output -->

## Perturbation and distance

Perturbation is the compositional "addition": parts are multiplied and the result
closed. `perturb_diff()` is the compositional "difference" — the factor that
turns one composition into another. Comparing each altered sample with the
unaltered centre shows which parts grew relative to the others:

```python
ref = centres.loc["unaltered"]
altered = marble[marble.group == "altered"]
altered.bulk.perturb_diff(ref, columns=["LOI"]).head(3)
```

<!-- output -->
``` { .text .output }
         SiO2   Al2O3   Fe2O3     MgO     CaO     K2O     LOI
Label
16     15.810  16.974  17.469  17.255  15.008  10.158   7.325
24A    11.825  13.687  16.451  23.014  14.927  10.276   9.820
34     14.500  16.883  18.209  18.776  19.286   1.042  11.303
```
<!-- /output -->

With seven parts, a part that kept its proportion to the others sits at
100/7 ≈ 14.3: K₂O and LOI were lost relative to the rest, MgO and Fe₂O₃ gained.

The Aitchison distance is the proper distance between compositions, measured on
log-ratios:

```python
marble.bulk.aitchison_distance(ref, columns=["LOI"]).groupby(
    marble["group"]
).mean()
```

<!-- output -->
``` { .text .output }
group
altered      2.274
unaltered    0.499
```
<!-- /output -->

## Units and representations

Changing the unit of the parts — ppm to wt%, or oxide wt% to oxide moles — is
itself a perturbation. Distances, the variation matrix and the total variance do
not change; closed values, centres and log-ratio coordinates do. The accessor you
call chooses the representation, so molar log-ratios come from `df.moles`:

```python
majors = marble[["SiO2", "Al2O3", "Fe2O3", "MgO", "CaO", "K2O"]]
pd.concat(
    {"wt%": majors.oxides.clr().iloc[0], "moles": majors.moles.clr().iloc[0]},
    axis=1,
)
```

<!-- output -->
``` { .text .output }
         wt%  moles
SiO2   1.496  1.744
Al2O3 -0.048 -0.329
Fe2O3 -0.900 -1.630
MgO   -1.041 -0.394
CaO    1.692  2.009
K2O   -1.199 -1.401
```
<!-- /output -->

```python
diff = majors.oxides.variation_matrix() - majors.moles.variation_matrix()
bool(diff.abs().max().max() < 1e-12)
```

<!-- output -->
``` { .text .output }
True
```
<!-- /output -->

In `df.bulk`, units can also be given in the column headers (`"Rb_ppm"`,
`"Au [ppb]"`, `"SiO2 (wt%)"`), and `part_units()` shows what is assumed:

```python
lab = pd.DataFrame(
    {"SiO2 (wt%)": [61.2, 58.4], "Al2O3": [15.1, 16.3], "Rb_ppm": [112, 96],
     "Au [ppb]": [4.0, 11.0]},
    index=["A1", "A2"],
)
lab.bulk.part_units()
```

<!-- output -->
``` { .text .output }
SiO2     wt%
Al2O3    wt%
Rb       ppm
Au       ppb
```
<!-- /output -->

```python
lab.bulk.to_units("ppm")
```

<!-- output -->
``` { .text .output }
        SiO2     Al2O3     Rb     Au
A1  612000.0  151000.0  112.0  0.004
A2  584000.0  163000.0   96.0  0.011
```
<!-- /output -->

## Zeros and detection limits

Real analyses contain values below the detection limit (`"<0.05"`, `"bdl"`,
`"n.d."`), missing values (`"n.a."`, empty cells) and occasionally negative
numbers. The mineral and oxide calculations read censored cells as 0 (an absent
component), but the CoDa methods look at the raw cells. `missing_summary()`
classifies them as observed (`obs`), below detection limit (`bdl`), structural
zero (`sz`) or missing (`mar`):

```python
raw = pd.DataFrame(
    {"SiO2": [60.1, 55.4, 70.2, 65.0, 62.3], "Al2O3": [15.2, 17.1, 13.4, 14.2, 15.0],
     "MgO": [3.1, "<0.05", 1.2, 2.3, 2.8], "Rb": [120, 80, "bdl", 95, 104],
     "Cr": [40, 30, 25, "n.a.", 36]},
    index=["s1", "s2", "s3", "s4", "s5"],
)
raw.bulk.missing_summary()
```

<!-- output -->
``` { .text .output }
       obs  bdl  sz  mar
part
SiO2     5    0   0    0
Al2O3    5    0   0    0
MgO      4    1   0    0
Rb       4    1   0    0
Cr       4    0   0    1
```
<!-- /output -->

A log-ratio method refuses such data and says why:

```python
try:
    raw.bulk.clr()
except ValueError as err:
    print(err)
```

<!-- output -->
``` { .text .output }
Log-ratio methods need strictly positive parts; found MgO: 1 zero/BDL; Rb: 1 zero/BDL; Cr: 1 missing (rows ['s2', 's3', 's4']). Replace censored values with replace_zeros(dl=...), drop those rows with missing='drop_rows', or drop/amalgamate the parts.
```
<!-- /output -->

`replace_zeros()` imputes values below detection limit. The default `"mult"`
method (multiplicative replacement, Martín-Fernández et al. 2003) gives each censored cell the share 0.65 × its
detection limit of the row, and keeps the observed values as measured, so every
ratio among observed parts is kept. Data closed to a constant sum are closed back
to it. `"lognormal"` imputes the expected value below the limit from a
left-censored lognormal maximum-likelihood fit of each part.
`"lrem"` (log-ratio EM, Palarea-Albaladejo & Martín-Fernández 2015) models the alr coordinates as
multivariate normal and estimates each censored cell from the other parts of
its own row, below its detection limit; with `missing="impute"` it also fills
missing values in the same EM. `variance="truncated"` corrects the
published M-step, which biases censored values slightly low. `"lrda"` (log-ratio
data augmentation) replaces the EM by a Markov chain that
draws plausible values instead of expected ones. Both need more rows than parts,
so they do not run on this five-sample example; see the next section.
Detection limits are given in the parts' own units (here ppm for Rb) and are
converted together with the parts; a `"<x"` cell carries its own limit. The
other methods do not impute missing values: leave those rows out with
`missing="drop_rows"`.

```python
filled = raw.bulk.replace_zeros(dl={"Rb": 2.0}, missing="drop_rows")
filled
```

<!-- output -->
``` { .text .output }
    SiO2  Al2O3    MgO     Rb    Cr
s1  60.1   15.2  3.100  120.0  40.0
s2  55.4   17.1  0.033   80.0  30.0
s3  70.2   13.4  1.200    1.3  25.0
s5  62.3   15.0  2.800  104.0  36.0
```
<!-- /output -->

```python
filled.bulk.clr()
```

<!-- output -->
``` { .text .output }
     SiO2  Al2O3    MgO     Rb     Cr
s1  4.495  3.120  1.531 -4.024 -5.122
s2  5.457  4.281 -1.984 -3.386 -4.367
s3  5.833  4.177  1.764 -7.366 -4.409
s5  4.597  3.173  1.494 -4.101 -5.162
```
<!-- /output -->

### Multiple imputation

A single imputed value hides how uncertain it is. `multiple_imputation()` returns
several completed copies of the data, each with different values for the
censored cells, drawn by log-ratio data augmentation (Palarea-Albaladejo &
Martín-Fernández 2015, §3.2.2). Repeat the analysis on every copy and combine the
results with `rubin_pool()` (Rubin's rules): the `between` term is the variance
due to the censored values. Here K₂O in the Wepawaug majors is set below a
detection limit of 0.05 wt% where it is lower, and the clr centre of K₂O is
pooled over five copies (`rng` makes the draws reproducible):

```python
from petropandas import rubin_pool

majors = wep[["SiO2", "TiO2", "Al2O3", "Fe2O3", "MgO", "CaO", "Na2O", "K2O"]]
censored = majors.assign(K2O=majors["K2O"].where(majors["K2O"] >= 0.05, 0.0))
copies = censored.bulk.multiple_imputation(5, dl={"K2O": 0.05}, rng=1)
pooled = rubin_pool([c.bulk.clr().mean() for c in copies])
print(pooled.estimate["K2O"].round(3), pooled.between["K2O"].round(4))
```

<!-- output -->
``` { .text .output }
-1.553 0.0031
```
<!-- /output -->

`replace_zeros("lrda", m=5)` returns the geometric mean of the copies instead, a
single data set for analyses that need no uncertainty.

A structural zero — a part that is truly absent rather than too small to
measure — must not be imputed. Pass `zero="structural"` to
classify zeros that way, and amalgamate the part with related ones
(`amalgamate({"FeOt": ["FeO", "Fe2O3"]})`) or leave it out of the subcomposition
(`subcomposition([...])`).

## References

- Egozcue, J. J. & Pawlowsky-Glahn, V. (2019) Compositional data: the sample space
  and its structure. TEST 28, 599–638.
- Greenacre, M., Grunsky, E., Bacon-Shone, J., Erb, I. & Quinn, T. (2023)
  Aitchison's compositional data analysis 40 years on: a reappraisal. Statistical
  Science 38, 386–410.
- Ague, J. J. & van Haren, J. L. M. (1996) Economic Geology 91, 1169–1182.
- Martín-Fernández, J. A., Barceló-Vidal, C. & Pawlowsky-Glahn, V. (2003) Dealing
  with zeros and missing values in compositional data sets using nonparametric
  imputation. Mathematical Geology 35, 253–278.
- Rubin, D. B. (1987) Multiple Imputation for Nonresponse in Surveys. Wiley,
  New York.
- Schafer, J. L. (1997) Analysis of Incomplete Multivariate Data. Chapman &
  Hall/CRC.
- Palarea-Albaladejo, J. & Martín-Fernández, J. A. (2015) zCompositions — R
  package for multivariate imputation of left-censored data under a compositional
  approach. Chemometrics and Intelligent Laboratory Systems 143, 85–96.
