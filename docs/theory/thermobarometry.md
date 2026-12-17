# Thermobarometry

**Classical thermobarometry** calculates the temperature and pressure at which a rock reached chemical
equilibrium from the compositions of the phases that equilibrated. Each equation is a *calibration* of one specific
reaction against experiments, natural assemblages or thermodynamic data, and is valid only inside the range it
was calibrated for. Two calibrations of the same reaction can differ by tens of degrees or several kbar, so
petropandas offers **every published calibration as its own object** and the call always names the one used.
Units: contents in ppm by weight, pressure in kbar, temperature in °C. All calibrations are listed on the
[Calibrations](calibrations.md) page; how the code runs them is in [Design](../design/thermobaro.md).

## Kinds of thermobarometer

| Kind | Reaction | Typical form |
|------|----------|--------------|
| **Exchange** (Grt-Bt, Grt-Cpx, Grt-Opx, Grt-Crd, Grt-Ms, Mt-Ilm, Amp-Pl, …) | components swap between two phases, $\Delta V \approx 0$ | $T = \dfrac{\Delta H + P\,\Delta V}{\Delta S - R\ln K}$ |
| **Net-transfer** (GASP, Opx-Cpx-P, Grt-Opx-Pl-Qz, Grt-Hbl-Pl-Qz, Grt-Bt-Pl-Qz, Grt-Ms-Pl-Qz) | a reaction creates and destroys phases; strongly pressure-dependent | $P = \dfrac{-\Delta H + T\,\Delta S - RT\ln K}{\Delta V}$ |
| **Solvus** (two-pyroxene, two-feldspar, Cc-Dol) | partitioning of a component across a miscibility gap | as exchange, with non-ideal mixing terms |
| **Trace-element** (Ti-in-zircon, Zr-in-rutile, …) | solubility of a trace component in a buffered host | $\log c = A - \dfrac{B + C\,P}{T} - \log a_\mathrm{buffer}$ |
| **Saturation** (Zrn, Ap) | a melt saturated in an accessory mineral | content of the melt as a function of $T$ and composition $M$ |
| **Mineral-liquid** | a crystal in equilibrium with a melt | as above with melt cation fractions |
| **Single-phase** (Al-in-Hbl, Al-in-Opx) | one phase's composition fixed by an assemblage | e.g. $P = 4.76\,\mathrm{Al_{tot}} - 3.01$ (Schmidt 1992) |

At equilibrium, $\Delta G = \Delta H - T\Delta S + P\Delta V + RT\ln K = 0$, where $K$ is the equilibrium constant
written in activities of the end-members. Everything thermobarometry-specific is how those activities are
approximated (ideal, Margules, a published solution model) and how the formula of each phase is recalculated.

## What every calibration shares

- **Phases by role.** The keyword is the phase name (`grt=`, `bt=`, `liq=`), the same on every calibration of
  a method. Oxide analyses (wt%) are recalculated through `Mineral.formula()`, with the Fe³⁺ method the paper
  used (most use all iron as Fe²⁺; Holdaway 1997 fixes Fe³⁺ fractions). The choice is recorded in `attrs["minerals"]`.
- **Pairing.** Row $i$ of one phase belongs with row $i$ of the other: by index label, by position (with a warning),
  or by a key column (`pair_on=`). Unmatched rows are recorded in `attrs["pairing"]`.
- **Range flags.** `in_range` is `True` when the result lies inside the calibrated T (and P) range and any composition
  limits of the paper. Rows are never dropped; a calibration extrapolated outside its range is flagged, not hidden.
- **Activities.** Calibrations with activity terms take `a_sio2` and `a_tio2`; those with a pressure term take
  `pressure_kbar`. An argument a calibration does not use raises an error instead of being ignored.
- **Iteration.** When temperature enters the activity terms (Holdaway 1997) the equation is iterated; rows that do not
  converge are NaN.

## Coupled pressure and temperature

A thermometer that needs $P$ and a barometer that needs $T$ define a fixed-point problem
$T = f(P),\; P = g(T)$. `solve_pt` iterates it until neither changes by more than a tolerance and returns `T_C`,
`P_kbar`, `converged` and `n_iter`; rows that do not converge keep the last iterate and are flagged. Geometrically,
the P–T estimate of a row is the crossing of the thermometer and the barometer curves (`PTPlot.add_curve`).

## Equilibrium tests

Using a mineral-liquid or exchange calibration is only meaningful if the pair was in equilibrium. `check_equilibrium`
tests the Fe-Mg distribution coefficient

$$ K_D(\mathrm{Fe\text{-}Mg}) = \frac{(X_\mathrm{Fe}/X_\mathrm{Mg})_\mathrm{crystal}}{(X_\mathrm{Fe}/X_\mathrm{Mg})_\mathrm{liquid}} $$

(all iron as FeO) against the range the authors accept; for plagioclase also $K_D(\mathrm{Ab\text{-}An})$ at the
temperature of the pair. The result is a boolean `in_equilibrium`; `run(..., equilibrium=True)` adds it to the
mineral-liquid results.

## Notes per family

Short notes on what is specific to each group of calibrations; the equations are in the cited papers.

### Trace elements in zircon, quartz, rutile, titanite, biotite

Contents are ppm by weight. A calibration takes a content (number, list, Series or a column of `data=`). For Ti-in-zircon
and Ti-in-quartz the activities $a_\mathrm{TiO_2}$ and $a_\mathrm{SiO_2}$ matter: with rutile and quartz present both are
1; without them $T$ is a **minimum** unless activities are supplied. Zr-in-titanite (Hayden et al. 2008) is
$\log \mathrm{Zr} = 10.52 - 7708/T - 960\,P/T - \log a_\mathrm{TiO_2} - \log a_\mathrm{SiO_2}$ with $P$ in GPa; the package takes kbar
and converts. Ti-in-biotite (Henry et al. 2005) is a surface fit in Ti (apfu on 22 O, all iron as Fe²⁺) and
$X_\mathrm{Mg}$ for graphitic peraluminous metapelites with ilmenite or rutile. The paper prints the inverse with an exponent
0.333, not 1/3, which gives 3–5 °C too little; the exact inverse is the default and `exponent="printed"` reproduces the
printed form.

### Garnet-biotite

Ferry and Spear (1978), Hodges and Spear (1982), Ganguly and Saxena (1984) take garnet on 12 O and biotite on 11 O with
total iron as Fe²⁺. Holdaway et al. (1997, eq. 10) uses Fe²⁺ after a **fixed** 3 % of the iron of the garnet and 11.6 % of
that of the biotite as Fe³⁺ and biotite on 12 O, because its Margules terms are written for those formulae. The
paper does not print how the Mn and the Al-Ti terms combine; the version here is a reconstruction that reproduces
the 98 Maine temperatures of its Table 6 (mean difference −4 °C, rms 7 °C). The experimental range is 575–950 °C, so
low-grade pelites are flagged.

### Garnet-clinopyroxene

The Fe-Mg exchange uses **Fe²⁺ only**: with total iron as Fe²⁺ the clinopyroxene gives large errors. Fe³⁺ comes from the
stoichiometric estimate of the mineral objects. Ellis and Green (1979) and Powell (1985) use $\mathrm{Ca}/(\mathrm{Ca}+\mathrm{Mg}+\mathrm{Fe})$ of
garnet as $X_\mathrm{Ca}$; for Mn-rich garnet `x_ca_with_mn=True` puts Mn in the denominator as Krogh Ravna do. All four need a pressure.

### Amphibole-plagioclase and Al-in-hornblende

Blundy and Holland (1990, eq. 4b; `form="4a"` for 4a) and the two thermometers of Holland and Blundy (1994): A
(edenite-tremolite, needs quartz) and B (edenite-richterite, silica-free). They need amphibole cations on 23 O with Fe²⁺ and Fe³⁺
separate and the albite fraction of plagioclase; Fe³⁺ by the bracketing scheme of Appendix B or any `Amp` method. They have
**no printed test value**, so they are checked against an independent implementation only. Bundled actinolites lie outside the
calibrated range, and `in_range` says so.

Al-in-hornblende barometers: `Schmidt1992` ($P = 4.76\,\mathrm{Al_{tot}} - 3.01$, 655–700 °C, 2.5–13 kbar),
`JohnsonRutherford1989` ($P = 4.23\,\mathrm{Al_{tot}} - 3.46$, 720–780 °C, 2–8 kbar) and `AndersonSmith1995` with a temperature
term, all from the restatement in Anderson and Smith (1995) (13 cations, Fe³⁺ by charge balance). Meant for hornblende with
$\mathrm{Fe}/(\mathrm{Fe}+\mathrm{Mg})$ 0.40–0.65 and $\mathrm{Fe}^{3+}/\mathrm{Fe} \ge 0.20$; `solve_pt` iterates it with the hornblende-plagioclase thermometer, as the authors did.

### Pyroxenes {#pyroxene-sites}

Brey and Köhler (1990): the two-pyroxene thermometer $T_\mathrm{BKN}$ (eq. 9, recommended), simpler CMS, CMAS and natural forms,
Ca-in-Opx, Na between pyroxenes, and the Al-in-Opx barometer $P_\mathrm{BKN}$. Thermometers need a pressure and the barometer a
temperature, so `solve_pt` iterates the pair. All iron is Fe²⁺ (`fe="total"`); only the pressure is flagged (10–60 kbar).
Older: Wood and Banno (1973) and Wells (1977), which use the *idealised* activity of Mg₂Si₂O₆, $X_\mathrm{Mg}(M1)\,X_\mathrm{Mg}(M2)$,
after removing Ca, Na, Mn from M2 and Al(VI), Cr, Ti, Fe³⁺ from M1; and the Wood and Banno Grt-Opx barometer. Putirka (2008)
two-pyroxene equations 36–39 are written $10^4/T(°\mathrm{C})$, reproduced as printed.

Site occupancy. The built-in `Opx` allocates by priority (Mg to M1, Fe²⁺ to M2: the fully ordered limit). The
thermobarometers use `pyroxene_sites.site_fractions`, which keeps fixed the cations no scheme moves (Si, Al(IV) on T;
Al(VI), Ti, Cr, Fe³⁺ on M1; Ca, Na, Mn on M2) and distributes Mg and Fe²⁺ by `mg_fe`: `"random"` (same Mg# on both
sites), `"exchange"` (ideal two-site equilibrium of Wood and Banno 1973, $\Delta G = 7000 - 2.4\,T$ cal, Opx only, needs
`temperature_c`) or `"ordered"`.

### Fe-Ti oxides

Spencer and Lindsley (1981): magnetite-ilmenite thermometer and oxybarometer (returns `T_C` and `log_fO2`), binary Fe-Ti oxides
only (no Mn, Mg, Al, Cr, V), about 600–1300 °C; total iron is projected along constant Fe/Ti onto the Mt-Usp and Hem-Ilm joins. Andersen
and Lindsley (1988) solves the exchange for $T$ only. Ghiorso and Evans (2008) is software and is not implemented.

### Mineral-liquid models

- **Putirka (2008)** under their equation numbers: Cpx-liquid barometers 30, 31, 32a and thermometers 32d, 33, 34; two-pyroxene 36–39;
  olivine-liquid 13, 14; plagioclase-liquid 23, 24a, 26 and alkali feldspar-liquid 24b. The liquid is expressed in cation
  fractions on the ten-oxide anhydrous basis of Table 1; $\mathrm{H_2O}$ of the liquid is the `h2o` argument. Equations whose
  printed examples are not reproduced are **not offered** (e.g. 15, 16, 25, 27).
- **Beattie (1993)**: saturation temperature of an olivine or orthopyroxene component from the liquid alone (the partition
  coefficient is calculated, no crystal is analysed); pressure optional (default 1 atm).
- **Putirka (2005)** plagioclase-liquid models B, D (thermometers) and C (barometer). The barometer scatters about 1 atm by a
  kbar or two, so slightly negative pressures can converge and are flagged.
- **Putirka (2016)** amphibole: amphibole-only temperatures, amphibole-liquid temperatures and barometers. Eq. 4b is not offered
  because its printed example is not reproduced.

### Saturation thermometers

A melt saturated in zircon (or apatite) holds a Zr (or P₂O₅) content that depends on $T$ and composition, so the Zr of a melt known
to be saturated gives $T$; for an **unsaturated** melt the result is a *minimum*. With $M = (\mathrm{Na}+\mathrm{K}+2\mathrm{Ca})/(\mathrm{Al}\,\mathrm{Si})$
computed from cation fractions of the eight major cations by `df.bulk.melt_components()`. Boehnke et al. (2013) refits Watson and
Harrison (1983) and removes its underprediction of Zr in 25 of 28 runs. `cal.zr_at(t_c, m)` and `cal.p2o5_at(t_c, sio2_fraction)` give the
saturation content at a temperature.

### Solution-model thermobarometers

| Method | Calibration | Roles | Needs |
|--------|-------------|-------|-------|
| `Grt-Hbl` | `GrahamPowell1984` | `grt`, `amp` | all Fe of amphibole is Fe²⁺; `in_range` needs $X_\mathrm{Mn}$ of garnet < 0.1 and $T$ < 850 °C |
| `Ol-Sp` | `Fabries1979` | `ol`, `sp` | Cr and Fe³⁺ of the spinel enter |
| `Cc-Dol` | `AnovitzEssene1987`, `BicklePowell1977` | `cc` | Bickle and Powell need `pressure_kbar`; Fe in calcite (`cc_Fe`) is the correction |
| `Two-Feldspar` | `Stormer1975`; ternary `Benisek2004`, `FuhrmanLindsley1988`, `GreenUsdansky1986` | `afs`, `pl` | `pressure_kbar` |
| `GASP` | `HodgesSpear1982`, `NewtonHaselton1981` | `grt`, `pl` | `temperature_c` |

The ternary two-feldspar models solve the equality of the activities of Ab, Or and An separately, so a pair gives three temperatures
`T_Ab`, `T_Or`, `T_An` and their `spread`; agreement means equilibrium, and `T_C` is their mean unless `use=` picks one. The composition
search of Fuhrman and Lindsley is not implemented.

## Benchmarks

`data.thermobaro_benchmarks` holds the cases the calibrations are tested against. `kind` is `printed` (a value in the paper),
`secondary` (printed in a paper that applies the calibration) or `recomputed` (an independent implementation, not petropandas); `source`
and `locator` give the place in the paper. `tb.benchmark()` runs them with the calibration each names. Not every example of a paper
reproduces, and the table keeps only the rows that do (details in the docstrings of each calibration module).

## References

Full citations of every calibration are in the `reference` field of the [Calibrations](calibrations.md) table and of
`tb.registry.table()`. Cited in the notes:

- Anderson, J. L. & Smith, D. R. (1995) The effects of temperature and fO₂ on the Al-in-hornblende barometer. *American Mineralogist* 80, 549–559.
- Beattie, P. (1993) Olivine-melt and orthopyroxene-melt equilibria. *Contributions to Mineralogy and Petrology* 115, 103–111.
- Blundy, J. D. & Holland, T. J. B. (1990) *Contributions to Mineralogy and Petrology* 104, 208–224.
- Boehnke, P., Watson, E. B., Trail, D., Harrison, T. M. & Schmitt, A. K. (2013) *Chemical Geology* 351, 324–334.
- Brey, G. P. & Köhler, T. (1990) *Journal of Petrology* 31, 1353–1378.
- Ferry, J. M. & Spear, F. S. (1978) *Contributions to Mineralogy and Petrology* 66, 113–117.
- Ferry, J. M. & Watson, E. B. (2007) *Contributions to Mineralogy and Petrology* 154, 429–437.
- Hayden, L. A., Watson, E. B. & Wark, D. A. (2008) *Contributions to Mineralogy and Petrology* 155, 529–540.
- Henry, D. J., Guidotti, C. V. & Thomson, J. A. (2005) *American Mineralogist* 90, 316–328.
- Hodges, K. V. & Spear, F. S. (1982) *American Mineralogist* 67, 1118–1134.
- Holdaway, M. J., Mukhopadhyay, B., Dyar, M. D., Guidotti, C. V. & Dutrow, B. L. (1997) *American Mineralogist* 82, 582–595.
- Holland, T. J. B. & Blundy, J. D. (1994) *Contributions to Mineralogy and Petrology* 116, 433–447.
- Putirka, K. D. (2005) *American Mineralogist* 90, 336–346.
- Putirka, K. D. (2008) Thermometers and barometers for volcanic systems. *Reviews in Mineralogy and Geochemistry* 69, 61–120.
- Putirka, K. D. (2016) *American Mineralogist* 101, 841–858.
- Spencer, K. J. & Lindsley, D. H. (1981) *American Mineralogist* 66, 1189–1201.
- Watson, E. B. & Harrison, T. M. (1983) *Earth and Planetary Science Letters* 64, 295–304.
- Wood, B. J. & Banno, S. (1973) Garnet-orthopyroxene and orthopyroxene-clinopyroxene relationships in simple and complex
  systems. *Contributions to Mineralogy and Petrology* 42, 109–124.
