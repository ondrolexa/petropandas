# Theory

What petropandas calculates, the assumptions behind each calculation, and the literature it
comes from. The pages are short on purpose: the key equations, the choices the package
makes, and references. For *how to run* a calculation see the
[Tutorials](../tutorials/index.md); for *how the code is organised* see [Design](../design/index.md).

| Page | Covers |
|------|--------|
| [Formula recalculation](formula-recalculation.md) | wt% → moles → APFU, normalisation bases, Fe³⁺ estimates, site allocation, end-members, stoichiometry scores |
| [Minerals](minerals.md) | the built-in minerals: basis, cations, Fe³⁺ method; special cases |
| [THERMOCALC a-x models](thermocalc-ax.md) | the `hpxeos` phases: site fractions, compositional variables, end-member polynomials |
| [Thermobarometry](thermobarometry.md) | kinds of thermobarometers, how results are produced, P–T coupling, equilibrium, notes per family |
| [Calibrations](calibrations.md) | the table of every calibration, by type |
| [Bulk rock](bulk-rock.md) | oxide ratios, alumina saturation, CIPW norm, fractionation |
| [Mass balance](mass-balance.md) | Grant isocon, Gresens composition–volume, reference frames |
| [Compositional data](compositional-data.md) | closure, log-ratios, centre, zeros and detection limits |
| [References](references.md) | the combined bibliography |

!!! note "A calculation is only as good as its assumptions"
    petropandas implements published methods as faithfully as the papers allow. Where a paper
    does not print enough to reproduce a number, the page says so and the
    [benchmarks](../tutorials/thermobarometry.md#9-benchmarks) record how each calibration was
    checked.
