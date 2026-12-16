# Bulk rock

Whole-rock analyses are oxide wt% (majors) plus trace elements in ppm. `df.bulk` scales every
column to a common unit first (see [Core concepts](../getting-started/concepts.md#2-units-are-tracked)), then
computes the quantities below.

## Oxide ratios

| Quantity | Definition |
|----------|------------|
| FeO<sub>T</sub> | $\mathrm{FeO} + 0.8998\,\mathrm{Fe_2O_3}$ (total iron as FeO) |
| Mg# | $n_\mathrm{MgO}/(n_\mathrm{MgO}+n_\mathrm{FeO})$, molar, FeO as given |
| Na₂O + K₂O | total alkalis (wt%) |
| K₂O/Na₂O, CaO/Na₂O | weight ratios |

## Alumina saturation

Shand's index, from molar proportions of the oxides:

$$ \mathrm{A/NK} = \frac{\mathrm{Al_2O_3}}{\mathrm{Na_2O}+\mathrm{K_2O}}, \qquad
   \mathrm{A/CNK} = \frac{\mathrm{Al_2O_3}}{\mathrm{CaO}+\mathrm{Na_2O}+\mathrm{K_2O}}. $$

With `classify=True`: **peraluminous** A/CNK ≥ 1, **peralkaline** A/NK < 1, otherwise **metaluminous**.
The CaO should be corrected for apatite (`df.oxides.apatite_correction()`) for a strict A/CNK.

## CIPW norm

A norm recasts an analysis into idealised anhydrous minerals by fixed rules. `df.bulk.cipw()` is the **Standard Igneous
Norm** of Verma et al. (2003), the algorithm behind SINCLAS, IgRoCS, CIPWFULL (Al-Mishwat, 2015), MATNORM (Pruseth, 2009) and
shinyNORRRM (González-Guzmán et al., 2023). The calculation is exact in the mass: every mineral is the sum of the oxides it
takes, with molecular weights corrected for the oxides merged into them, so the norm adds up to the adjusted analysis
(`details=True` shows the `Closure`, which is zero to rounding errors) and nothing is rounded between the steps.

**Input.** SiO₂ ... P₂O₅ in wt%, and optionally CO₂, SO₃, F, Cl, S (wt%) and the trace elements Zr, Ba, Sr, Rb, Cs, Li, Ni, Co,
Cr and V (ppm, recast to ZrO₂, BaO, ..., V₂O₃). LOI and H₂O are dropped and everything is recalculated to 100 wt%. MnO, NiO and CoO
are counted as FeO, BaO and SrO as CaO, Rb₂O and Cs₂O as K₂O, Li₂O as Na₂O and V₂O₃ as Cr₂O₃, in moles, and the weight of the
merged oxide is the mole-weighted mean of its members.

**Iron.** The result depends on Fe₂O₃/FeO more than on anything else. With the total iron as $T$ (all as Fe₂O₃) and the mass ratio
$R = \mathrm{Fe_2O_3}/\mathrm{FeO}$ (Pruseth, 2009):

$$ \mathrm{FeO} = \frac{T\, f}{1+R f}, \qquad \mathrm{Fe_2O_3} = T - \frac{T}{1+Rf}, \qquad
   f = \frac{2M_\mathrm{FeO}}{M_\mathrm{Fe_2O_3}} \approx 0.8998. $$

`fe_adjust` chooses $R$: `"none"` uses the analysis; `"auto"` (the default) uses the measured FeO and Fe₂O₃ of every row that has
both, and Middlemost's ratio for a row with only one; `"middlemost"` gives $R$ from the TAS field of the anhydrous analysis
(0.5 for rhyolite, phonolite and trachyte, 0.4 dacite, 0.35 andesite, 0.3 basaltic andesite, 0.2 basalt, 0.15 picrobasalt, 0.15 to
0.4 foidite; the polygons of González-Guzmán et al., 2023); `"lemaitre"` gives
$\mathrm{FeO}/(\mathrm{FeO}+\mathrm{Fe_2O_3}) = 0.93 - 0.0042\,\mathrm{SiO_2} - 0.022\,(\mathrm{Na_2O}+\mathrm{K_2O})$ for volcanic and
$0.88 - 0.0016\,\mathrm{SiO_2} - 0.027\,(\mathrm{Na_2O}+\mathrm{K_2O})$ for plutonic rocks (`rock=`); `"ratio"` a fixed $R$.
shinyNORRRM applies its Le Maitre value as the ratio $R$ itself; here, as in Pruseth, it is the FeO share.

**Order of the allocation** (moles; each step takes the smaller of the two components, then goes on with the rest):

| Step | Mineral | Takes |
|-----:|---------|-------|
| 1 | zircon `Zrn` | ZrO₂ and SiO₂ |
| 2 | apatite `Ap` | P₂O₅ with 10/3 CaO; with F where available, 3CaO·P₂O₅·⅓CaF₂ (2/3 F per P₂O₅) |
| 3–6 | fluorite `Flr`, halite `Hl`, thenardite `Thn`, pyrite `Py` | F with CaO, Cl with Na₂O, SO₃ with Na₂O, S with FeO |
| 7 | calcite `Cal` (or natrite `Nat` first) | CO₂ with CaO (Na₂O) |
| 8–9 | chromite `Chr`, ilmenite `Ilm` | Cr₂O₃, TiO₂ with FeO |
| 10–12 | orthoclase `Or`, albite `Ab`, then acmite `Aeg` | K₂O, Na₂O with Al₂O₃; the Na₂O left with Fe₂O₃. What is left is `Ks` (K₂SiO₃) and `Ns` (Na₂SiO₃) |
| 13 | anorthite `An`, corundum `Crn` | CaO with Al₂O₃; Al₂O₃ left |
| 14–15 | titanite `Ttn` or rutile `Rt`; magnetite `Mag` or hematite `Hem` | TiO₂ with CaO; Fe₂O₃ with FeO |
| 16–17 | diopside `Di`/`Hd`, wollastonite `Wo`, hypersthene `En`/`Fs` | CaO with (Mg,Fe)O; CaO left; (Mg,Fe)O left |
| 18 | quartz `Qz` | SiO₂ left |

All the mafic silicates share one Mg/(Mg+Fe), and the F in apatite and fluorite displaces oxygen, which is reported as `Free_O`.
CO₂, SO₃, P₂O₅ (when the CaO is short), F, Cl, S and Cr₂O₃ that find no partner stay free (`Free_*`, never dropped).

**Silica deficit.** If SiO₂ does not cover the silica of the minerals, silica-poor ones replace them in this order, each only as far as
needed: hypersthene → olivine (`Fo`, `Fa`), titanite → perovskite `Prv`, albite → nepheline `Nph`, orthoclase → leucite `Lct`,
wollastonite → larnite `Lrn` (Ca₂SiO₄), diopside → larnite + olivine, leucite → kaliophilite `Kls`. Pruseth (2009) adds a last step,
anorthite → larnite + corundum, so that even an extreme deficit stays within the minerals; whatever remains is reported as `DefSiO2`.

**Differences between programs.** CIPWFULL does not form thenardite, treats F only as fluorite, and prints negative
minerals for a P₂O₅-rich rock with little CaO (and no acmite for one peralkaline rock of its supplement). Pruseth always forms fluorapatite (3CaO·P₂O₅·⅓CaF₂, 2.2 % heavier) where Verma et al. form
the CaO-apatite without F, as here. shinyNORRRM rounds its intermediate results to three decimals and the Fe ratio to two.
Against shinyNORRRM the norm agrees to 0.015 wt% on the 37 reference rocks of Le Maitre (2002) with Middlemost iron.

**Names.** Minerals carry their IMA symbols. `Ns` and `Ks` are norm components with no IMA symbol: the symbols of natrosilite and
kushiroite, which they would suggest, denote other minerals. Hypersthene is the pair `En`/`Fs` (`Opx` with `group=True`).

## Volatiles: LOI, H₂O, CO₂, F and Cl

Loss on ignition is the net weight change on heating: H₂O⁺, CO₂ and S driven off, part of F and Cl, less the
oxygen gained when FeO oxidises. Therefore

- `anhydrous()` drops LOI, H₂O, CO₂, S, F and Cl and renormalises the oxides to 100 wt%, the basis of the CIPW
  norm, TAS and Harker diagrams;
- `loi_corrected()` returns LOI + $\frac{M_\mathrm{O}}{2M_\mathrm{FeO}}$ FeO ≈ LOI + 0.111 FeO, the true volatile
  content, valid only for FeO measured by titration;
- never add LOI to H₂O, CO₂, F or Cl: LOI already contains a variable part of them. Use independently measured
  H₂O and CO₂ if a volatile budget is needed;
- for a fluid-saturated phase diagram leave LOI out and let H₂O (and CO₂) be the saturating fluid; for an
  undersaturated one put the volatile content in as H₂O. Thermodynamic databases rarely model F and Cl.

The oxygen equivalent of F and Cl (`df.oxides.oxygen_equivalent()`) matters for totals, see
[Formula recalculation](formula-recalculation.md#halogens-and-the-analytical-total).

## Input for thermodynamic software

`TCbulk()`, `Perplexbulk()` and `MAGEMin()` produce the composition in the format of each program. The steps are:
the apatite correction (P₂O₅ removes CaO), all iron merged into FeO, recast to the oxides of the chosen chemical
system, and H₂O and an oxygen term added for the Fe³⁺ content. Defaults live in `ppconfig`.

## Mineral fractionation

Removing a fractionating mineral from the bulk gives the **effective bulk** that reacts at a later stage.
A zoned mineral is represented by the **volume-weighted** composition of a spherical grain from a radial profile
with composition $C(r)$ at radius $r$ (outer shells dominate, weight $\propto r^2\,\mathrm dr$):

$$ \bar C = \frac{\int_0^R C(r)\,r^2\,\mathrm dr}{\int_0^R r^2\,\mathrm dr}. $$

A molar fraction $f$ of this composition is removed from each bulk row on a cation-mole basis, and the result is
renormalised to the original oxide total. With `mineral=`, $f$ counts mole of the mineral's formula units
(scaled by `ideal_cations`).

## References

- Shand, S. J. (1943) *Eruptive Rocks*. Wiley, New York.
- Cross, W., Iddings, J. P., Pirsson, L. V. & Washington, H. S. (1902) A quantitative chemico-mineralogical
  classification and nomenclature of igneous rocks. *Journal of Geology* 10, 555–690.
- Janoušek, V., Farrow, C. M. & Erban, V. (2006) Interpretation of whole-rock geochemical data in igneous
  geochemistry: introducing Geochemical Data Toolkit (GCDkit). *Journal of Petrology* 47, 1255–1259.
- Irvine, T. N. & Baragar, W. R. A. (1971) A guide to the chemical classification of the common volcanic rocks.
  *Canadian Journal of Earth Sciences* 8, 523–548.
- Verma, S. P., Torres-Alvarado, I. S. & Velasco-Tapia, F. (2003) A revised CIPW norm. *Schweizerische Mineralogische und
  Petrographische Mitteilungen* 83, 197–216.
- Verma, S. P., Torres-Alvarado, I. S. & Sotelo-Rodríguez, Z. T. (2002) SINCLAS: standard igneous norm and volcanic rock
  classification system. *Computers & Geosciences* 28, 711–715.
- Pruseth, K. L. (2009) Calculation of the CIPW norm: new formulas. *Journal of Earth System Science* 118, 101–113.
- Al-Mishwat, A. T. (2015) CIPWFULL: a software program for calculation of comprehensive CIPW norms of igneous rocks. *Mathematical Geosciences*
  47, 441–453.
- González-Guzmán, R., Elizondo-Pacheco, L. A., González-Roque, A., Sánchez-Torres, C. E. & Cárdenas-Muñoz, K. S. (2023)
  shinyNORRRM: a cross-platform software to calculate the CIPW norm. *Mathematical Geosciences* 55, 563–577 (the R package
  the Middlemost polygons are taken from).
- Middlemost, E. A. K. (1989) Iron oxidation ratios, norms and the classification of volcanic rocks. *Chemical Geology*
  77, 19–26.
- Le Maitre, R. W. (1976) Some problems of the projection of chemical data into mineralogical classifications.
  *Contributions to Mineralogy and Petrology* 56, 181–189.
