# petropandas

[![Python testing](https://github.com/ondrolexa/petropandas/actions/workflows/testing.yml/badge.svg)](https://github.com/ondrolexa/petropandas/actions/workflows/testing.yml)
[![codecov](https://codecov.io/gh/ondrolexa/petropandas/graph/badge.svg)](https://codecov.io/gh/ondrolexa/petropandas)

A pandas-accessor library for processing electron microprobe (EMPA) mineral analyses — convert oxide wt% to APFU, compute structural formulas, estimate Fe³⁺/Fe²⁺, calculate end-members, validate stoichiometry, evaluate metasomatic mass transfer (isocon, Gresens, compositional data analysis), and produce publication-ready plots.

Documentation: <https://petropandas.readthedocs.io>

## Install

Requires Python 3.14 or later.

```bash
uv sync
```

### Optional dependencies

```bash
uv sync --extra lab    # Jupyter notebook workflows
uv sync --extra tests  # running the test suite
uv sync --extra docs   # building the documentation
uv sync --extra magemin  # MAGEMin equilibria (petropandas.mageminapi), then `magemin-install`
```

Contributors should instead run `uv sync --dev`, which installs all of the above except `magemin`, plus `ruff` and `pre-commit` (add `--extra magemin` to work on `mageminapi`). Preview the documentation with `uv run mkdocs serve`; after editing a tutorial in `docs/tutorials/`, regenerate its outputs and figures with `uv run python scripts/render_tutorials.py`.

On Linux, `pandas`' clipboard I/O (`pandas.read_clipboard()` / `DataFrame.to_clipboard()`) needs a system-level clipboard utility — install `xclip` or `xsel` via your system package manager (e.g. `sudo apt install xclip`).

## Quick start

```python
from petropandas import pd, Grt
from petropandas.data import minerals as df
# minerals is a DataFrame of example analyses
```

Filter to oxide columns:

```python
df.oxides()
```

Re-order columns in standard petrological order (SiO₂ first, volatiles last):

```python
df.oxides.sorted()
```

Select rows by searching for "Garnet" in column "Mineral":

```python
g = df.oxides.select("Garnet", on="Mineral")
```

Compute element APFU with Fe³⁺/Fe²⁺ splitting for garnet (12 oxygens):

```python
g.mineral.apfu(Grt)
```

Site-allocated structural formula:

```python
g.mineral.site_allocations(Grt)
```

End-member proportions:

```python
g.mineral.end_members(Grt)
```

Validate analysis quality against ideal stoichiometry:

```python
g.mineral.check_stoichiometry(Grt)
```

Returns a DataFrame of 0–1 scores per criterion (1 = perfect fit).

## Supported minerals

| Mineral | Instance | O₂ | Cations | Fe method | End-members |
|---------|----------|----|---------|-----------|-------------|
| Garnet | `Grt` | 12 | 8 | Droop | Prp, Alm, Sps, Grs, Adr, Uvr (`Grt.variant(end_member_method="matrix")`: matrix inversion) |
| Feldspar | `Fsp` | 8 | 5 | — | An, Ab, Or |
| Clinopyroxene | `Cpx` | 6 | 4 | Droop | Jd, Ae, Wo, En, Fs |
| Orthopyroxene | `Opx` | 6 | 4 | Droop | MgTs, Wo, En, Fs |
| Muscovite | `Ms` | 11 | 7 | — | Al-Cel, Fe-Al-Cel, Prl, Mrg, Pg, Ms, Trioct |
| Biotite | `Bt` | 11 | 7 | — | Phl, Ann, Eas, Sid, Dioct |
| Staurolite | `St` | 46 | 29.5† | — | Fe-St, Mg-St, Zn-St, Mn-St |
| Chlorite | `Chl` | 14* | 10 | — | Clin, Cham, Pnn, Nim, Mg-Sud, Fe-Sud |
| Epidote | `Ep` | 12.5 | 8 | FeO→Fe₂O₃ | Czo, Ep, Pmn, Muk, Taw |
| Amphibole | `Amp` | 23 | 15 | Schumacher | Tr, Act, Ed, F-Ed, Prg, F-Prg, Tsch, Rct, Win, Glau, F-Glau, Rieb, Mg-Rieb |
| Titanite | `Ttn` | 5 | 3 | FeO→Fe₂O₃ | Ttn, Al-Ttn, Fe-Ttn, Mal, Other |
| Chloritoid | `Cld` | 6 | 4 | Droop | Cld, Mgcld, Mncld |
| Cordierite | `Crd` | 18 | 11 | — | H₂O-Crd, Mg-Crd, Fe-Crd, Mn-Crd |
| Ilmenite | `Ilm` | 3 | 2 | Droop | Ilm, Gk, Pph, Hem, Chr |
| Spinel | `Spl` | 4 | 3 | Droop | Spl, Herc, Chrm, Mtc, Gahn, Frank, Jac, Ulv, Spss |
| Magnetite | `Mag` | 4 | 3 | Droop | the spinel end-members |
| Zircon | `Zrn` | 4 | 2 | — | Zrn, Hfn |
| Rutile | `Rt` | 2 | 1 | — | Rt |
| Quartz | `Qz` | 2 | 1 | — | Qz |
| Apatite | `Ap` | — | 8‡ | — | Fap, Clap, OHap |
| Olivine | `Ol` | 4 | 3 | — | Fo, Fa, Tep, Ca-Ol, Ni-Ol |
| Plagioclase | `Pl` | 8 | 5 | — | An, Ab, Or |
| K-feldspar | `Kfs` | 8 | 5 | — | An, Ab, Or |
| Calcite | `Cc` | —‡ | 1 | — | Cc, Mgs, Sd, Rds |
| Dolomite | `Dol` | —‡ | 2 | — | Dol, Ank, Kut |

\* Chlorite uses 28-charge normalization (n_oxygens=14 effective).
‡ Apatite, calcite and dolomite are normalised to a number of cations (`n_cations`), because their anions (OH, F, Cl, CO₃) are not all measured; F and Cl of apatite are scaled alike.
† Staurolite's 29.5 reflects typical partial vacancy at its divalent Y-site (crystallographic maximum is 30, across T=8/M=18/Y=4).

All 25 instances above are also registered in `mdb` (`from petropandas import mdb`), a
small lookup registry:

```python
from petropandas import mdb

list(mdb.all())  # every built-in Mineral instance
mdb.names  # ["Garnet", "Feldspar", ...]
mdb.abbreviations  # ["Grt", "Fsp", ...]
mdb.by_name("garnet")  # Grt (case-insensitive)
mdb.by_abbreviation("GRT")  # Grt (case-insensitive)
repr(mdb)  # "Mineral database (25 minerals available)"
```

`mdb` only covers these 25 built-ins, not the `hpxeos` a-x phases below.

THERMOCALC activity-composition (a-x) solution models are available through the
`petropandas.hpxeos` subpackage, covering three real THERMOCALC axfiles —
`hpxeos.metapelite`, `hpxeos.metabasite`, `hpxeos.igneous` — each exposing ready-to-use
`TC_<abbreviation>` instances (e.g. `TC_g`, `TC_pl4tr`) alongside their `Phase` classes:

```python
from petropandas.hpxeos.metapelite import TC_g

df.mineral.apfu(TC_g)
df.mineral.site_allocations(TC_g)
df.mineral.variables(TC_g)
df.mineral.end_members(TC_g)
df.mineral.check_stoichiometry(TC_g)
```

`Phase` subclasses with order-disorder variables (e.g. Biotite `Q`, Augite `Qfm`/`Qal`)
accept an optional `order_parameters` dict, passed through
`df.mineral.end_members(mineral, order_parameters={...})`. `df.mineral.variables(phase)`
returns the a-x pipeline's two intermediate stages — site fractions (e.g. Biotite's
`Fe`, `Mg`, `AlOct`) followed by the derived compositional variables (x, y, z, m, Q,
...), in that column order — between site allocation and end-member proportions, for a
`Phase` instance only (not plain `Mineral` instances, which have no
`site_fractions`/`variables` methods); any order-disorder variable defaults to `0.0`
(fully disordered) — call `phase.variables(...)` directly to supply
`order_parameters`.

## API reference

`OxidesAccessor`, `MolesAccessor`, `CationsAccessor`, and `BulkAccessor` share a common
base with methods, all operating on the accessor's data in whatever
`petro_units` it's currently in (no forced conversion) and tagging the result with
that same unit — `df.mineral` does **not** have these:

| Method | Description |
|--------|-------------|
| `df.<accessor>.mean(*, groupby=None, weights=None)` | Mean across rows; `groupby` is a column name, `weights` is a column name or an array-like of numbers (list/`numpy.ndarray`/`pandas.Series`, matched to rows by position) |
| `df.<accessor>.sum(*, groupby=None)` | Sum across rows; `groupby` is a column name |
| `df.<accessor>.reframe(columns)` | Exactly the given ordered columns; missing ones filled with `0.0` |
| `df.<accessor>.normalize(to=100.0)` | Normalise rows to sum to `to` |
| `df.<accessor>.calc(new_col, expr)` or `.calc({new_col: expr, ...})` | Add one or more columns computed from `pandas.eval()`-style expressions (later expressions may reference earlier `new_col`s in the same call); ion-notation names are auto-quoted (`"Fe{2+} + Mg{2+}"` works with no backticks), other special-character column names still need backtick-quoting |

### OxidesAccessor (`df.oxides`)

| Method | Description |
|--------|-------------|
| `df.oxides()` | Return copy with only recognised oxide columns (wt%) |
| `df.oxides.sorted()` | Return oxide wt% with columns in petrological order |
| `df.oxides.split_valence(elem, method, n_oxy, ideal_cat)` | Split element into low/high charge oxides (wt%) |
| `df.oxides.oxidize(o_excess)` | Split FeO into FeO/Fe₂O₃ by excess oxygen (THERMOCALC) |
| `df.oxides.reduce()` | Merge Fe₂O₃ back into FeO equivalent |
| `df.oxides.apatite_correction()` | Remove CaO bound in apatite, zero P₂O₅ |

### MolesAccessor (`df.moles`)

| Method | Description |
|--------|-------------|
| `df.moles()` | Return oxide columns as molar proportions |

### CationsAccessor (`df.cations`)

| Method | Description |
|--------|-------------|
| `df.cations(n_oxygens=N)` | Atoms per formula unit (oxygen basis) |
| `df.cations(n_cations=N)` | Atoms per formula unit (cation basis) |
| `df.cations.total_charge()` | Total positive charge per row, summed over ion-named columns |

All callable accessors auto-convert from the current `petro_units` attr.
Chains work seamlessly: `df.oxides().moles().oxides()` roundtrips back to wt%.
`df.cations(n_oxygens=N).oxides()` converts APFU back to oxide wt% (ratios preserved).

### MineralAccessor (`df.mineral`)

| Method | Description |
|--------|-------------|
| `df.mineral.apfu(mineral)` | Element APFU with valence splits for a mineral; columns ordered by decreasing charge then increasing ionic radius (T → M → A/B/X) |
| `df.mineral.site_allocations(mineral)` | Site allocations with hierarchical (site, cation) columns |
| `df.mineral.end_members(mineral)` | End-member proportions (%) |
| `df.mineral.check_stoichiometry(mineral)` | Stoichiometry validation scores (0–1) |
| `df.mineral.stoichiometry_quality(mineral)` | Single 0–1 quality score: mean of `cation_deviation`, `site_vacancies`, `leftover_cations` |

### BulkAccessor (`df.bulk`)

| Method | Description |
|--------|-------------|
| `df.bulk()` | Return cleaned copy in wt% |
| `df.bulk.cipw()` | CIPW norm (Standard Igneous Norm of Verma et al. 2003), IMA mineral symbols |
| `df.bulk.alumina_saturation(classify=False)` | A/NK and A/CNK molar ratios; optional Shand classification |
| `df.bulk.anhydrous()` | Drop LOI, H₂O, CO₂, S, F, Cl and renormalise to 100 wt% |
| `df.bulk.loi_corrected()` | LOI plus oxygen gained by FeO oxidation (titrated FeO) |
| `df.oxides.total()` / `oxygen_equivalent()` | Total with F and Cl less O ≡ F,Cl |
| `df.bulk.oxide_ratios()` | Common ratios (Mg#, FeOT, total alkalis, K/Na, etc.) |
| `df.bulk.fractionate(profile, fraction, *, mineral=None, order="core-to-rim")` | Subtract a fractionating mineral (volume-integrated from a radial EPMA profile) from the bulk via molar mass balance |
| `df.bulk.TCbulk(*, system, ...)` | THERMOCALC bulk script output |
| `df.bulk.Perplexbulk(*, system, ...)` | PerpleX thermodynamic component list output |
| `df.bulk.MAGEMin(*, db, ...)` | MAGEMin bulk input file output (`db`: `ig`, `igd`, `igad`, `mp`, `mpe`, `mb`, `mbe`, `um`, `ume`, `mtl`, `all`, `sb11`, `sb21`, `sb24`) |
| `df.bulk.isocon(ref, *, frame, immobile=None, ...)` | Grant (1986) isocon mass balance → `IsoconResult` (slope, `dC`, `rel`, mass/volume change, `.plot()`, `.barplot()`); `frame` is required |
| `df.bulk.gresens(ref, *, density, ref_density=None)` | Gresens (1967) composition-volume relation → `GresensResult` (`x(fv)`, `fv_at_zero`, `log_fv()`, `.plot()`) |
| `df.bulk.closure()` / `clr()` / `alr(ref_part)` / `ilr(sbp=None)` | Closure and log-ratio transforms (ppm element columns scaled to wt%); inverses `clr_inv`, `alr_inv`, `ilr_inv` |
| `df.bulk.centre(*, groupby=None)` | Compositional centre (Aitchison mean) |
| `df.bulk.perturb(other)` / `perturb_diff(other)` / `aitchison_distance(other)` | Aitchison-geometry operations against a reference composition |
| `df.bulk.variation_matrix()` / `total_variance(*, convention)` | Compositional dispersion; `convention` is `"sum"` or `"mean"` |

### Series accessor (`series.mineral`)

| Method | Description |
|--------|-------------|
| `series.mineral.is_oxide` | True if column is a recognised oxide |
| `series.mineral.element` | Element symbol |
| `series.mineral.molecular_weight` | Molecular weight |
| `series.mineral.to_mole()` | Convert one column to moles |
| `series.mineral.to_cation(n_oxygens, total_oxygens)` | Convert one column to APFU |

## Mass balance

Gains and losses during metasomatic alteration, against an original rock (`ref`) in an
explicit reference frame. Every row is an altered sample; a multi-row `ref` (a suite)
is averaged with the compositional centre, not the arithmetic mean.

```python
from petropandas.data import grant1986

df = grant1986.set_index("Label")
r = df.bulk.isocon("paleosome", frame="immobile", immobile=["Fe2O3"])
r.summary()  # slope 1.955, mass change, frame
r.rel  # relative change dC/C^O per component
r.plot(sample="melanosome", scale={"SiO2": 0.25}).show()
r.barplot(sample="melanosome", sort="value").show()
```

Frames are `"mass"`, `"volume"` (needs `density` and `ref_density`), `"immobile"` or
`"slope"`. `df.bulk.gresens()` gives the Gresens composition-volume diagram, and the
CoDa methods (`clr`, `alr`, `ilr`, `centre`, …) work on the same frames. The example
datasets `grant1986`, `leitch_day1990`, `potdevin1993`, `riverin_hodgson1980` and
`ague_vanharen1996` (in `petropandas.data`) are transcribed from the cited
publications.

## Plotting

Six plot classes are available for visualising microprobe, end-member and mass-balance data:

```python
from petropandas import ScatterPlot, TernaryPlot, ProfilePlot
from petropandas import IsoconPlot, GainLossPlot, GresensPlot
```

### ScatterPlot

X/y scatter plot where axes are `pandas.eval()` expressions over DataFrame columns.

```python
s = ScatterPlot("Prp", "Sps+Grs")
s.add(garnet_df, label="Garnet 1")
s.add(other_df, label="Garnet 2")
fig, ax = s.render()
```

### TernaryPlot

Ternary diagram built on plain matplotlib (no mpltern dependency). Axes are `pandas.eval()` expressions.

```python
s = TernaryPlot("Prp", "Sps", "Grs")
s.add(garnet_df, label="Garnet 1")
fig, ax = s.render()
```

### ProfilePlot

Line plot of DataFrame columns against their index, with optional dual y-axes for columns spanning different value scales.

```python
s = ProfilePlot(secondary_columns=["Alm"])
s.add(profile_df, label="Profile 1")
fig, ax = s.render()
```

### IsoconPlot, GainLossPlot, GresensPlot

Mass-balance plots take an `IsoconResult` / `GresensResult` instead of a DataFrame:
isocon diagram (C^A vs C^O, immobile components as filled squares, constant-mass and
constant-volume reference lines, per-component `scale`), gain/loss bar chart, and
Gresens composition-volume diagram.

```python
p = IsoconPlot(scale={"Zr": 0.01})
p.add(r_immobile, sample="Core")
p.add(r_volume, sample="Core")  # overlay another reference frame
fig, ax = p.render()
```

All six inherit from `BasePlot` and share `add()`, `render()`, `show()`, and `savefig()` methods.

## Configuration

Global defaults are stored in the `ppconfig` singleton (`petropandas.PPConfig`):

| Setting | Default | Controls |
|---------|---------|----------|
| `default_system` | `"MnNCKFMASHTO"` | Default thermodynamic system for TCbulk / Perplexbulk |
| `default_oxygen` | `0.01` | Default ferric oxygen for TCbulk / Perplexbulk / MAGEMin |
| `default_H2O` | `-1.0` | Default water wt% (-1 = auto from deficit) |
| `default_db` | `"mp"` | Default MAGEMin database |
| `default_sys_in` | `"mol"` | Default MAGEMin unit system |

```python
from petropandas import ppconfig

ppconfig.default_db = "ig"
ppconfig.default_system = "KFMASH"
ppconfig.reset()  # restore all defaults
```

Mutations are global and persist for the session.

## Stoichiometry checking

`df.mineral.check_stoichiometry(mineral)` returns a DataFrame scored 0–1 for each criterion:

| Criterion | What it checks |
|-----------|----------------|
| `analytical_total` | Total vs mineral-specific ideal range (F + Cl − O ≡ F,Cl included for Ap, Bt, Ms, Amp) |
| `cation_deviation` | Total APFU vs ideal cation count |
| `charge_balance` | Total positive charge vs expected from oxygen count |
| `fe3+_validity` | Fe³⁺ and Fe²⁺ non-negative after valence splitting |
| `site_vacancies` | Mean site occupancy fraction |
| `leftover_cations` | Fraction of APFU not assigned to any site |
| `tetrahedral_fill` | T-site sum vs T-site capacity |

Inapplicable criteria are dropped (all-NaN columns removed).

`df.mineral.stoichiometry_quality(mineral)` condenses three of those criteria —
`cation_deviation`, `site_vacancies`, `leftover_cations` — into a single 0–1 score
(their mean) per analysis, as a `pandas.Series`. NaN if the mineral doesn't define
`ideal_cations` (so `cation_deviation` is NaN).

## Fe³⁺/Fe²⁺ estimation methods

- **Droop (1987)**: `method="droop"` — charge-balance approach on total cations
- **Schumacher (1991)**: `method="schumacher"` — oxygen-excess approach
- **FeO→Fe₂O₃ conversion**: Epidote and Titanite internally convert all FeO to Fe₂O₃ before normalisation
- **Spinel**: Merges Fe₂O₃ into FeO before Droop split (inverse spinel model)
- **`df.oxides.split_valence()`**: General-purpose valence splitting on any element
- **`df.oxides.oxidize(o_excess)`**: THERMOCALC excess-oxygen convention (Fe₂O₃ = 2 × o_excess)

## Conventions

- Ion column names use periodictable notation: `Fe{2+}`, `Fe{3+}`, `Si{4+}`, `Na{+}`
- Structural formula columns: `(site, cation)` tuples (e.g. `("Z", "Si{4+}")`, `("X", "Fe{2+}")`)
- Unit tracking via `df.attrs["petro_units"]`: `"wt%"` (default) → `"moles"` → `"apfu"`
- Callable accessors (`df.oxides()`, `df.moles()`, `df.cations()`) auto-convert from current units
- `Mineral` instances are configuration objects — stateless, reusable
- `str(mineral)` returns `mineral.abbreviation` (e.g. `"Grt"`, matching the instance
  variable it's exported under); `repr(mineral)` returns
  `f"{name}[{abbreviation}] cations={ideal_cations} n_oxygens={n_oxygens}"`
  (e.g. `"Garnet[Grt] cations=8 n_oxygens=12"`)
- Internal modules are underscore-prefixed (`_calc.py`, `_core.py`, `_minerals.py`, `_masstransfer.py`, `_plotting.py`)
