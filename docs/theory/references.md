# References

Each theory page ends with the literature behind it; this page is the index.

| Topic | References |
|-------|------------|
| Structural formulas, Fe³⁺, end-members | [Formula recalculation](formula-recalculation.md#references) |
| Built-in minerals, IMA symbols | [Minerals](minerals.md#references) |
| THERMOCALC a-x models | [THERMOCALC a-x models](thermocalc-ax.md#references) |
| Thermobarometry | [Thermobarometry](thermobarometry.md#references) |
| Every calibration, full citation with equation number | `tb.registry.table()["reference"]`; shortened in [Calibrations](calibrations.md) |
| Bulk rock, norms, classification | [Bulk rock](bulk-rock.md#references) |
| Isocon and Gresens | [Mass balance](mass-balance.md#references) |
| Compositional data | [Compositional data](compositional-data.md#references) |

## Citing petropandas

If petropandas contributed to a publication, cite the version you used (`petropandas.__version__`) together with
the primary papers of the calibrations and models you applied; the `attrs` of every thermobarometer result record the
calibration and its reference (`res.attrs["reference"]`).
