# THERMOCALC a-x models

The `petropandas.hpxeos` package ports activity-composition (a-x) solution models of THERMOCALC
(Holland and Powell; the datasets listed below) from their axfiles to Python. A phase is used like any
other mineral (`df.mineral.end_members(TC_g)`), but its end-members are the **thermodynamic** end-members of
the model, ready as starting guesses or as inputs to thermodynamic calculations.

## Pipeline

Every phase block of an axfile has the same three stages, mirrored by [`Phase`][petropandas.hpxeos.base.Phase]:

1. **Site fractions.** The cations of the structural formula are placed on the sites of the model (`sf` block):
   $x_{i}^{s} = n_i^{s}/\sum_j n_j^{s}$ for cation $i$ on site $s$. See `df.mineral.site_allocations`.
2. **Compositional variables.** Independent variables of the model (x, y, z, m, … and order parameters Q) are
   functions of the site fractions: the axfile's initial-estimate block. See `df.mineral.variables(phase)`.
3. **End-member proportions.** Each end-member proportion is a polynomial $p_k(x, y, z, m, Q, \dots)$ of the
   variables. As in THERMOCALC, a proportion can be negative: the composition then lies outside the end-member
   simplex.

## Order-disorder

Variables that describe cation order (`Q`, `QAl`, `Qfm`, …) cannot be recovered from a bulk composition.
`end_members(..., order_parameters={...})` takes them; any not supplied is **zero, the fully disordered
state**, not an error. `TC_chl` warns when the default gives negative end-members.

## Phase sets

| Subpackage | Axfile | System | Phases |
|------------|--------|--------|-------:|
| `hpxeos.metapelite` | `tc-mp51MnNCKFMASHTO` | MnNCKFMASHTO | 19 |
| `hpxeos.metabasite` | `tc-mb51NCKFMASHTO` | NCKFMASHTO | 19 |
| `hpxeos.igneous` | `tc-ig51NCKFMASHTOCr` | NCKFMASHTOCr | 12 |

`metabasite` and `igneous` reuse the phases of `metapelite` where the axfile blocks are shared; "Mn-free subset"
phases drop the Mn end-members of their parent.

### hpxeos.metapelite (MnNCKFMASHTO)

| Class              | Singleton  | Mineral                 | End-members |
|--------------------|------------|-------------------------|-------------|
| `Biotite`          | `TC_bi`    | Biotite                 | 7           |
| `Chlorite`         | `TC_chl`   | Chlorite                | 8           |
| `Chloritoid`       | `TC_ctd`   | Chloritoid              | 4           |
| `Cordierite`       | `TC_cd`    | Cordierite              | 4           |
| `Epidote`          | `TC_ep`    | Epidote                 | 3           |
| `Garnet`           | `TC_g`     | Garnet                  | 5           |
| `Ilmenite`         | `TC_ilm`   | Ilmenite                | 3           |
| `IlmeniteMixed`    | `TC_ilmm`  | Ilmenite-hematite       | 5           |
| `KFeldspar`        | `TC_k4tr`  | K-feldspar (4TR)        | 3           |
| `KFeldsparCbar1`   | `TC_ksp`   | K-feldspar (Cbar1 ASF)  | 3           |
| `Magnetite`        | `TC_mt1`   | Magnetite               | 3           |
| `Margarite`        | `TC_ma`    | Margarite               | 6           |
| `Muscovite`        | `TC_mu`    | Muscovite               | 6           |
| `Orthopyroxene`    | `TC_opx`   | Orthopyroxene           | 7           |
| `Plagioclase`      | `TC_pl4tr` | Plagioclase (4TR)       | 3           |
| `PlagioclaseCbar1` | `TC_plc`   | Plagioclase (Cbar1 ASF) | 3           |
| `Sapphirine`       | `TC_sa`    | Sapphirine              | 5           |
| `Spinel`           | `TC_sp`    | Spinel                  | 4           |
| `Staurolite`       | `TC_st`    | Staurolite              | 5           |

### hpxeos.metabasite (NCKFMASHTO)

| Class | Singleton | Mineral | End-members | Note |
|----|----|----|----|----|
| `Amphibole` | `TC_hb` | Clinoamphibole | 11 | new |
| `Augite` | `TC_aug` | Augite (Ca-Mg-Fe cpx) | 8 | new |
| `Biotite` | `TC_bi` | Biotite | 6 | Mn-free subset |
| `Chlorite` | `TC_chl` | Chlorite | 7 | Mn-free subset |
| `Garnet` | `TC_g` | Garnet | 4 | Mn-free subset |
| `IlmeniteMixed` | `TC_ilmm` | Ilmenite-hematite | 4 | Mn-free subset |
| `Muscovite` | `TC_mu` | Muscovite | 6 | new (Ca: `mam`) |
| `Olivine` | `TC_ol` | Olivine | 2 | new |
| `Omphacite` | `TC_dio` | Omphacite (Na-Ca cpx) | 7 | new |
| `Orthopyroxene` | `TC_opx` | Orthopyroxene | 6 | Mn-free subset |
| `Peristerite` | `TC_abc` | Low-albite peristerite | 2 | new |
| `PlagioclaseIbar1` | `TC_pli` | Plagioclase (Ibar1 ASF) | 3 | new |
| `Plagioclase` | `TC_pl4tr` | Plagioclase (4TR) | 3 | re-exported |
| `KFeldspar` | `TC_k4tr` | K-feldspar (4TR) | 3 | re-exported |
| `KFeldsparCbar1` | `TC_ksp` | K-feldspar (Cbar1 ASF) | 3 | re-exported |
| `PlagioclaseCbar1` | `TC_plc` | Plagioclase (Cbar1 ASF) | 3 | re-exported |
| `Epidote` | `TC_ep` | Epidote | 3 | re-exported |
| `Spinel` | `TC_sp` | Spinel | 4 | re-exported |
| `Ilmenite` | `TC_ilm` | Ilmenite | 3 | re-exported |

### hpxeos.igneous (NCKFMASHTOCr)

| Class | Singleton | Mineral | End-members | Note |
|----|----|----|----|----|
| `Biotite` | `TC_bi_G25` | Biotite | 6 | Mn-free subset |
| `Clinopyroxene` | `TC_cpx_W24` | Clinopyroxene (Cr/Ti/K) | 10 | new |
| `Cordierite` | `TC_cd_G25` | Cordierite | 3 | Mn-free subset |
| `Garnet` | `TC_g_W24` | Garnet (Cr/Ti-bearing) | 6 | new |
| `Ilmenite` | `TC_ilm_W24` | Ilmenite | 5 | new |
| `Olivine` | `TC_ol_H18` | Olivine (incl. monticellite) | 4 | new |
| `Orthopyroxene` | `TC_opx_W24` | Orthopyroxene (Cr/Ti/Na) | 9 | new |
| `Spinel` | `TC_spl_T21` | Spinel | 8 | new |
| `Epidote` | `TC_ep` | Epidote | 3 | re-exported |
| `Muscovite` | `TC_mu` | Muscovite | 6 | re-exported |
| `Plagioclase` | `TC_pl4tr` | Plagioclase (4TR) | 3 | re-exported |
| `Amphibole` | `TC_hb` | Clinoamphibole | 11 | re-exported |

## References

The models are cited as in the docstring of each phase (`petropandas.hpxeos`), which also give the axfile and the lines
transcribed.

- Holland, T. J. B. & Powell, R. (2011) An improved and extended internally consistent thermodynamic dataset for phases
  of petrological interest, involving a new equation of state for solids. *Journal of Metamorphic Geology* 29, 333–383.
- White, R. W., Powell, R., Holland, T. J. B., Johnson, T. E. & Green, E. C. R. (2014) New mineral activity-composition
  relations for thermodynamic calculations in metapelitic systems. *Journal of Metamorphic Geology* 32, 261–286.
- Green, E. C. R., White, R. W., Diener, J. F. A., Powell, R., Holland, T. J. B. & Palin, R. M. (2016) Activity-composition
  relations for the calculation of partial melting equilibria in metabasic rocks. *Journal of Metamorphic Geology* 34, 845–869.
- Holland, T. J. B., Green, E. C. R. & Powell, R. (2018) Melting of peridotites through to granites: a simple thermodynamic
  model in the system KNCFMASHTOCr. *Journal of Petrology* 59, 881–900.
- Tomlinson, E. L. & Holland, T. J. B. (2021) *Journal of Petrology* 62 (spinel model of the igneous dataset).
- White, R. W., Powell, R., Holland, T. J. B. & Worley, B. A. (2000); White, R. W., Powell, R. & Clarke, G. L. (2002);
  Holland, T. J. B. & Powell, R. (2003); Holland, T. J. B., Green, E. C. R. & Powell, R. (2021, ternary feldspar "4TR").
- Weller et al. (2024) and Green, Holland, Powell, Weller & Riel (2025): the `_W24` and `_G25` phases of the igneous dataset.
