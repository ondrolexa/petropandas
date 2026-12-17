# Formula recalculation

An electron microprobe measures oxide weight percent. A **structural formula** expresses the same
analysis as atoms per formula unit (APFU) of the mineral, which is what crystal chemistry,
end-member calculations and thermobarometers need. The steps below are what
`Mineral.formula()` does (see [Design](../design/minerals.md#formula-the-one-calculation)).

## 1. Oxide wt% → moles

Each oxide $M_xO_y$ with weight fraction $w$ and molar mass $\mathrm{MW}$ gives

$$ n_\mathrm{ox} = \frac{w}{\mathrm{MW}}, \qquad n_\mathrm{cation} = x\,n_\mathrm{ox}, \qquad n_\mathrm{O} = y\,n_\mathrm{ox}. $$

The molar masses are in `petropandas._core.MW`. `df.moles()` returns $n_\mathrm{ox}$.

## 2. Normalisation

The atomic proportions are scaled to a fixed basis so that analyses of different totals are comparable.

**Oxygen basis** (most minerals). The scale factor is the number of oxygens in the formula divided by the oxygens found:

$$ k = \frac{N_\mathrm{O}}{\sum n_\mathrm{O}}, \qquad \mathrm{APFU}_i = k\,n_{\mathrm{cation},i}. $$

Garnet is on 12 O, biotite on 11 O, amphibole on 23 O, and so on (table on the [Minerals](minerals.md) page).

**Cation basis.** When not all anions are measured (apatite with OH/F/Cl, carbonates with CO₂), oxygen
cannot fix the scale, so the cations are scaled to a fixed total: $k = N_\mathrm{C}/\sum n_\mathrm{cation}$
(`n_cations`). Apatite scales F and Cl by the same factor as the cations.

**Charge basis.** Chlorite is normalised to 28 positive charges (`charge_normalisation=28`; effectively
14 O), because H₂O is not measured.

### Analysed H₂O

The bases above are anhydrous, for microprobe analyses. Where an analysis has H₂O > 0, a hydrous mineral is put on
the oxygen basis of its whole formula, water included (`n_oxygens_hydrous`):

| Minerals | anhydrous O | with H₂O |
|----------|-------------|----------|
| `Ms`, `Bt`, `TC_mu`, `TC_ma`, `TC_bi` | 11 | 12 |
| `St`, `TC_st` | 46 | 48 |
| `Cld`, `TC_ctd` | 6 | 7 |
| `Ep`, `TC_ep` | 12.5 | 13 |
| `Amp`, `TC_hb` | 23 | 24 |
| `Chl`, `TC_chl` | 14 | 18 |

The cations and their Fe³⁺ estimate are calculated on the anhydrous basis and then scaled by

$$ rac{N_\mathrm{hyd}}{N_\mathrm{anh}} \cdot \frac{O_\mathrm{anh}}{O_\mathrm{anh} + n_\mathrm{H_2O}}, $$

where $O_\mathrm{anh}$ are the moles of oxygen of the other oxides, and `ions` gains a `H{+}` column. A formula with
ideal water therefore has the same cations with and without H₂O. Rows without water are unchanged.

Cordierite (`Crd`, `TC_cd`) holds its water in channels, outside the formula: it stays on 18 O and only gains
`H{+}`.

## 3. Ferric iron

The microprobe cannot tell Fe²⁺ from Fe³⁺; all iron is reported as FeO or Fe₂O₃. A formula that sums to
the ideal number of cations *with all iron as Fe²⁺* implies how much of it must be Fe³⁺ for the
charges to balance. petropandas offers these estimates as the `fe3` strategy of a mineral.

**Droop (1987).** For a mineral with $O$ oxygens and $C$ ideal cations, let $S$ be the cation sum
on the oxygen basis with all iron as Fe²⁺. Then

$$ \mathrm{Fe}^{3+} = 2\,O\left(1 - \frac{C}{S}\right), $$

and all cations are then multiplied by $C/S$, which keeps the oxygen basis. Fe³⁺ is not below zero, and where the
formula asks for more Fe³⁺ than there is iron, all of it is ferric and the cations are scaled to balance the charges. Used for garnet, pyroxenes, spinel, ilmenite,
chloritoid and others.

**Schumacher (1991).** The cations are normalised to the ideal total $C$; the oxygen they require is
compared with the basis $O$; the deficit is Fe³⁺:

$$ \mathrm{Fe}^{3+} = 2\,\bigl(O - O_\mathrm{required}\bigr). $$

With every cation in $C$, as petropandas takes it, this is Droop's equation and the two give the same result.
`Amp` offers it as `fe3_method="schumacher"`, but its cation total is uncertain, see below.

**Amphibole constraints.** `Amp` uses by default (`fe3_method="average"`) the mean of a lower and an upper
bound of Fe³⁺/Fe<sub>total</sub> from the stoichiometric constraints of Spear and Kimball (1984) and
Hawthorne et al. (2012): Si ≤ 8, Σ(Si…Ca) ≤ 15, Σ(Si…K) ≤ 16 bound it from below; Si + Al ≥ 8,
Σ(Si…Na) ≥ 15, Σ(Si…Mg) ≥ 13 from above. Each constraint, the bounds, `"schumacher"` and the
Holland and Blundy (1994) scheme are options of `Amp.variant(fe3_method=...)`.

**Other strategies.** `fe3="none"` takes all iron as Fe²⁺ (an analysed Fe₂O₃ is added to it), which is
what most published thermobarometers assume; a number in [0, 1] fixes Fe³⁺/Fe<sub>total</sub>;
`"charge_balance"` (pyroxenes) takes Fe³⁺ from the charge balance of Al, Na, Cr and Ti (Papike et al. 1974).
Epidote and titanite convert all FeO to Fe₂O₃ before normalising.

!!! warning
    An estimated Fe³⁺ carries the whole uncertainty of the analysis (a total error of 0.5 % in an
    oxide shifts $S$). Treat Fe³⁺ of a single analysis as indicative, and check results with
    `Mineral.variant(fe3="none")`.

## 4. Site allocation

The APFU are assigned to crystallographic sites (`Z`, `Y`, `X` for garnet; `T`, `M1`, `M2`, `A` for
amphibole, …) in a fixed priority defined by the mineral's `site_definitions`: each site is filled in order
by the cations that may enter it, and what does not fit is left over. For minerals with an order-disorder
choice (pyroxenes) `occupancy` selects `"random"`, `"exchange"` or `"ordered"` distribution of Mg and Fe²⁺
(see [Thermobarometry](thermobarometry.md#pyroxene-sites)).

## 5. End-members

Each mineral defines how the allocated sites are turned into end-member proportions, in mol% summing to 100.
Garnet follows the sequential scheme of Locock (2008): uvarovite takes Cr (with Ca), andradite Fe³⁺ (with Ca),
grossular the remaining Ca, and pyrope, almandine and spessartine share the X site that is left. `Grt.variant(end_member_method="matrix")` instead fits all six at once by least squares (Walters 2022). Other
minerals use analogous, mineral-specific allocations (for example Or-Ab-An for feldspar). For THERMOCALC phases the
end-members are the thermodynamic ones of the a-x model, see [THERMOCALC a-x models](thermocalc-ax.md).

## 6. Stoichiometry scores

`check_stoichiometry` scores each analysis from 0 (impossible) to 1 (perfect) on independent criteria.
`stoichiometry_quality` is the mean of the first three marked ★.

| Criterion | Compares |
|-----------|----------|
| `analytical_total` | total with the mineral's expected range; for halogen-bearing minerals (`Ap`, `Bt`, `Ms`, `Amp`) it includes F and Cl less their oxygen equivalent |
| `cation_deviation` ★ | total APFU with the ideal cations |
| `charge_balance` | positive charge with the charge of the oxygen basis (exponential decay) |
| `fe3+_validity` | that Fe²⁺ and Fe³⁺ are non-negative after splitting |
| `site_vacancies` ★ | mean site filling |
| `leftover_cations` ★ | share of cations not assigned to any site |
| `tetrahedral_fill` | T-site sum with its capacity |

Criteria a mineral does not define are dropped.

### Halogens and the analytical total

Two monovalent anions F⁻ or Cl⁻ replace one O²⁻, so a total that adds F and Cl at face value is too high by the
oxygen equivalent

$$
w_{\mathrm{O}\equiv\mathrm{F,Cl}} = w_\mathrm{F}\,\frac{M_\mathrm{O}}{2M_\mathrm{F}} + w_\mathrm{Cl}\,\frac{M_\mathrm{O}}{2M_\mathrm{Cl}}
\approx 0.421\,w_\mathrm{F} + 0.226\,w_\mathrm{Cl}.
$$

For the minerals with `halogens = True` (`Ap`, `Bt`, `Ms`, `Amp`) `Formula.total` is the oxide sum plus F and
Cl minus this term, which is how a microprobe total is reported; for the others it is the oxide sum. The
oxygen normalisation never counts F and Cl (the bases are anhydrous), and they are not cations: `df.cations()`
leaves them out, `df.moles()` and `df.elements()` keep them. `df.oxides.total()` and
`df.oxides.oxygen_equivalent()` give the same numbers for any table.

The expected ranges follow from the end-members. Fluor- and chlorapatite total 100 and hydroxylapatite 98.2
(H₂O not measured), so apatite is scored on 97–101. Micas and amphiboles carry 2 (OH, F, Cl) per formula unit:
phlogopite 95.75 wt% oxides with H₂O 4.25, the F end-member 100. The lower bounds are unchanged (F and Cl only add to
the total) and the upper bounds widened by 1 (`Bt`, `Ms`: 94–98) and 0.5 (`Amp`: 96–99.5) for F-rich analyses.

## 7. Mineral identification

`df.mineral.identify()` recalculates every analysis as each candidate mineral and takes the highest
`Formula.match()`

$$ m = \overline{s_\mathrm{structure}} \; s_\mathrm{signature} \; (0.8 + 0.2\, s_\mathrm{total}) $$

where $\overline{s_\mathrm{structure}}$ is the mean of the scores marked ★ above and $s_\mathrm{total}$ the
`analytical_total` score. Well-filled sites are not enough to tell minerals apart (a garnet recalculates tidily on
the 6 oxygens of a pyroxene), so each mineral also has a `signature`: ranges of cation sums on its own basis, for
example $\mathrm{Ca} \le 0.1$ APFU for orthopyroxene or $\mathrm{K} \ge 0.3$ for K-feldspar. A sum inside its range
scores 1 and decays linearly to 0 over $\max(0.05,\, 0.1 \times \text{upper bound})$ APFU outside it;
$s_\mathrm{signature}$ is the worst of these terms.

This is a heuristic, not a classification scheme:

- only the candidates can be found. A mineral outside them (margarite, sapphirine) is labelled as a relative or,
  below `min_score`, not at all;
- chemistry cannot separate polymorphs, and a bulk rock or a mixed analysis may look like a mineral;
- a small `mineral_margin` marks analyses that two candidates explain about equally well;
- solid solutions are cut at fixed values: spinels with Al + Cr above 1 APFU are `Spl`, the others `Mag`, and
  alkali feldspars with more than about 0.3 K are `Kfs`;
- Fe-Mg amphiboles (cummingtonite, grunerite) look like orthopyroxene without their water.

The ranges were adjusted on labelled analyses from the GEOROC database.

The ranges can be changed with `Mineral.variant(signature=...)`.

## References

- Droop, G. T. R. (1987) A general equation for estimating Fe³⁺ concentrations in ferromagnesian
  silicates and oxides from microprobe analyses, using stoichiometric criteria. *Mineralogical Magazine* 51, 431–435.
- Schumacher, J. C. (1991) Empirical ferric iron corrections: necessity, assumptions, and effects on
  selected geothermobarometers. *Mineralogical Magazine* 55, 3–18.
- Spear, F. S. & Kimball, K. L. (1984) RECAMP — a Fortran IV program for estimating Fe³⁺ contents in amphiboles.
  *Computers & Geosciences* 10, 317–325.
- Hawthorne, F. C. et al. (2012) IMA report: nomenclature of the amphibole supergroup. *American Mineralogist* 97, 2031–2048.
- Holland, T. J. B. & Blundy, J. D. (1994) Non-ideal interactions in calcic amphiboles and their bearing on
  amphibole-plagioclase thermometry. *Contributions to Mineralogy and Petrology* 116, 433–447.
- Locock, A. J. (2008) An Excel spreadsheet to recast analyses of garnet into end-member components, and a
  synopsis of the crystal chemistry of natural silicate garnets. *Computers & Geosciences* 34, 1769–1780.
- Papike, J. J., Cameron, K. L. & Baldwin, K. (1974) Amphiboles and pyroxenes: characterization of other than
  quadrilateral components and estimates of ferric iron from microprobe data. *GSA Abstracts with Programs* 6, 1053–1054.
