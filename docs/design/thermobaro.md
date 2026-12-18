# Thermobarometry

`petropandas.thermobaro` holds **one frozen [`Calibration`][petropandas.thermobaro._base.Calibration]
object per published calibration**, a registry that lists them, and the machinery that turns
oxide analyses into a temperature or pressure. Choosing among them is on the
[Calibrations](../theory/calibrations.md) page.

## What a calibration is

A calibration has a method (`"Grt-Bt"`), an author-year name (`HodgesSpear1982`), its reference and
its calibrated T and P ranges. It carries a [`MethodSpec`][petropandas.thermobaro._base.MethodSpec]
that lists the phases it needs as [`Role`][petropandas.thermobaro._base.Role]s (`grt`, `bt`, a
melt `liq`, or a trace element) and how to build its component table from them.

## The front door

Every `temperature()` / `pressure()` goes through one wrapper, so all calibrations behave alike:

```mermaid
flowchart LR
    roles["phases by role<br/>grt=..., bt=...<br/>or data=..."] --> pair["pair rows<br/>_pairing.align_phases"]
    pair --> formula["recalculate<br/>Mineral.formula()"]
    formula --> build["SPEC.build<br/>component table"]
    build --> eq["the calibration's<br/>own equation"]
    eq --> res["DataFrame<br/>T_C / P_kbar / in_range"]
```

Rows are never dropped: `in_range` marks values outside the calibrated range, and what was
used is kept in `attrs` (`calibration`, `reference`, `minerals`, `pairing`).

## Orchestration

| Function | Purpose |
|----------|---------|
| [`run`][petropandas.thermobaro._run.run] | run every method the available phases allow on an assemblage (dict or a long table with a phase column) |
| [`compare`][petropandas.thermobaro._run.compare] | one method, all its calibrations side by side |
| [`solve_pt`][petropandas.thermobaro._solve.solve_pt] | couple any thermometer that needs P with any barometer that needs T by iteration |
| [`methods_for`][petropandas.thermobaro._run.methods_for] | which methods the phases you have allow |
| [`check_equilibrium`][petropandas.thermobaro._equilibrium.check_equilibrium] | K<sub>D</sub> masks (`run(equilibrium=True)` adds `in_equilibrium`) |
| [`benchmark`][petropandas.thermobaro._benchmarks.benchmark] | re-run published test cases (`data.thermobaro_benchmarks`) |

## Families of modules

Calibrations are grouped by physical system, one module each (for example `garnet_biotite`,
`zircon`, `pyroxene_liquid`, `saturation`). Mineral-liquid models take a melt by role `liq`, whose composition
comes from `df.bulk.melt_components()`. `solution_models` hosts calibrations from activity models in
one `SolutionCalibration` class; the garnet families (`garnet_orthopyroxene`, `garnet_hornblende_barometers`,
`garnet_cordierite`, `garnet_biotite_barometers`, `garnet_muscovite`, `white_mica`, `chlorite`) use it too, and the activity models they share
(Ganguly-Saxena garnet, Newton plagioclase, the Holdaway AV polynomials) are in `_activities.py`.

## Adding a calibration

1. Subclass the module's calibration class (or `Calibration`), with the equation and ranges.
2. Register it in `_registry.py`; give it a category (see [Calibrations](../theory/calibrations.md)).
3. Add a published test case to `data.thermobaro_benchmarks`, a unit test, and regenerate the
   tables with `uv run python scripts/render_tutorials.py`.
