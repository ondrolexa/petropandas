# Compositional data

Geochemical analyses are **compositions**: only the ratios between the parts carry information, because the parts
are tied to a fixed total (100 wt%). Ordinary statistics on raw percentages (means, variances, correlations,
distances) can mislead. Compositional data analysis (CoDa; Aitchison; Egozcue and Pawlowsky-Glahn 2019;
Greenacre et al. 2023) works on log-ratios.

Every composition accessor (`df.oxides`, `df.moles`, `df.cations`, `df.bulk`) offers the tools below, and the
accessor you call selects the representation (wt%, moles, APFU).

## Closure and the operations

**Closure** rescales the $D$ parts to a constant sum $\kappa$ (100 by default):
$\mathcal C(x) = \kappa\,x/\sum_j x_j$.

**Perturbation** is the compositional addition, $x \oplus y = \mathcal C(x_1 y_1, \dots, x_D y_D)$, and
`perturb_diff` the difference $x \ominus y$ (the perturbation that turns $y$ into $x$). **Powering**
$\alpha \odot x = \mathcal C(x_1^\alpha, \dots, x_D^\alpha)$.

## Log-ratio transforms

All need strictly positive parts.

| Transform | Definition | Coordinates |
|-----------|------------|-------------|
| clr | $\mathrm{clr}(x)_i = \ln\bigl(x_i / g_m(x)\bigr)$, $g_m$ the geometric mean | $D$, sum to 0 |
| alr | $\mathrm{alr}(x)_j = \ln(x_j / x_\mathrm{ref})$ | $D-1$, not orthonormal |
| ilr | orthonormal coordinates of balances | $D-1$ |

An **ilr balance** between a group of $r$ parts (+) and $s$ parts (−) is
$\sqrt{\tfrac{rs}{r+s}}\,\ln\bigl(g_m(x_+)/g_m(x_-)\bigr)$. `basis="pivot"` (default) puts part $j$ against all later
parts, `basis="helmert"` against all earlier parts (the default of the R package `compositions`), and an `sbp`
matrix gives your own sequential binary partition. All bases are orthonormal, so distances and variances do not depend
on the choice. Every transform has its inverse (`clr_inv`, `alr_inv`, `ilr_inv`).

## Centre, variability, distance

- **Centre**: the closed geometric mean, $\mathcal C\bigl(g_m(x_{\cdot 1}), \dots, g_m(x_{\cdot D})\bigr)$.
  It equals Ague and van Haren's (1996) Aitchison measure of location and is used for reference suites in mass balance.
- **Variation matrix** $t_{ij} = \mathrm{var}\bigl[\ln(x_i/x_j)\bigr]$: small values mark parts that vary together.
- **Total variance** is reported in two conventions: `"sum"` (sum of clr variances, Egozcue and Pawlowsky-Glahn) and
  `"mean"` (that divided by $D$, Greenacre et al.). They differ by the factor $D$, so the convention is named.
- **Aitchison distance** $d_a(x,y) = \lVert \mathrm{clr}(x) - \mathrm{clr}(y) \rVert$.

**Units.** Changing the unit of the parts (ppm to wt%, wt% to moles) is a perturbation: distances, the variation matrix and
total variance do not change, but closed values, centres and coordinates do.

## Zeros and detection limits

Real data contain values below detection limit (`"<0.05"`, `"bdl"`), missing values (`"n.a."`) and
occasionally negative numbers. `missing_summary()` classifies each cell as observed (`obs`), below detection
limit (`bdl`), structural zero (`sz`) or missing (`mar`). A log-ratio method refuses such data rather than dropping
them silently.

| Method (`replace_zeros`) | Idea |
|--------------------------|------|
| `"mult"` | multiplicative replacement: each censored cell gets 0.65 × its detection limit, observed parts are rescaled so that ratios among them are kept (Martín-Fernández et al. 2003) |
| `"lognormal"` | expected value below the limit from a left-censored lognormal ML fit per part |
| `"additive"` | additive replacement |
| `"lrem"` | log-ratio EM: alr coordinates as multivariate normal; censored cells estimated from the other parts of the row (Palarea-Albaladejo and Martín-Fernández 2015); `missing="impute"` also fills missing values |
| `"lrda"` | log-ratio data augmentation: a Markov chain draws plausible values instead of expected ones |

`lrem` and `lrda` need more rows than parts. **Multiple imputation** (`multiple_imputation(m)`) returns $m$ completed
copies; combine per-copy results with **Rubin's rules** (`rubin_pool`): the pooled estimate is the mean of the
$m$ estimates $\bar Q$, with total variance $\bar U + (1+1/m)\,B$, where $\bar U$ is the mean within-copy variance and $B$ the
variance between copies (due to the censored values).

A **structural zero** (a part truly absent) must not be imputed: classify with `zero="structural"` and amalgamate the part
with related ones (`amalgamate`) or leave it out (`subcomposition`).

## References

- Egozcue, J. J. & Pawlowsky-Glahn, V. (2019) Compositional data: the sample space and its structure. *TEST* 28, 599–638.
- Greenacre, M., Grunsky, E., Bacon-Shone, J., Erb, I. & Quinn, T. (2023) Aitchison's compositional data analysis
  40 years on: a reappraisal. *Statistical Science* 38, 386–410.
- Ague, J. J. & van Haren, J. L. M. (1996) *Economic Geology* 91, 1169–1182.
- Martín-Fernández, J. A., Barceló-Vidal, C. & Pawlowsky-Glahn, V. (2003) Dealing with zeros and missing values in
  compositional data sets using nonparametric imputation. *Mathematical Geology* 35, 253–278.
- Palarea-Albaladejo, J. & Martín-Fernández, J. A. (2015) zCompositions — R package for multivariate imputation of
  left-censored data under a compositional approach. *Chemometrics and Intelligent Laboratory Systems* 143, 85–96.
- Rubin, D. B. (1987) *Multiple Imputation for Nonresponse in Surveys*. Wiley, New York.
- Schafer, J. L. (1997) *Analysis of Incomplete Multivariate Data*. Chapman & Hall/CRC.
