# Thermobarometers

The `petropandas.thermobaro` package: one calibration object per published
calibration, a registry that lists them, and the benchmark runner.
See the [tutorial](../tutorials/thermobarometry.md), the
[design](../design/thermobaro.md) and the [list of calibrations](../theory/calibrations.md) by type.

## Front door

The functions that take phase analyses by role and orchestrate whole assemblages.

::: petropandas.thermobaro._run.run

::: petropandas.thermobaro._run.compare

::: petropandas.thermobaro._run.methods_for

::: petropandas.thermobaro._solve.solve_pt

::: petropandas.thermobaro._pairing.align_phases

::: petropandas.thermobaro._base.Role

::: petropandas.thermobaro._base.MethodSpec

## Registry and benchmarks

::: petropandas.thermobaro._registry.CalibrationRegistry

::: petropandas.thermobaro._benchmarks.benchmark

## Calibrations by type

The module names follow the physical system; the calibration objects themselves (for example `zircon.FerryWatson2007`) are
listed, with ranges and references, on [Theory → Calibrations](../theory/calibrations.md).

### Calibration base class

::: petropandas.thermobaro._base.Calibration


### Trace-element thermometers

::: petropandas.thermobaro.zircon.TiInZircon

::: petropandas.thermobaro.quartz.TiInQuartz

::: petropandas.thermobaro.titanite.ZrInTitanite

::: petropandas.thermobaro.biotite.TiInBiotite

::: petropandas.thermobaro.biotite.bt_components


### Accessory-mineral saturation thermometers

::: petropandas.thermobaro.saturation.ZirconSaturation

::: petropandas.thermobaro.saturation.ApatiteSaturation


### Exchange thermometers

::: petropandas.thermobaro.garnet_biotite.GrtBtCalibration

::: petropandas.thermobaro.garnet_biotite.compositions

::: petropandas.thermobaro.garnet_clinopyroxene.GrtCpxCalibration

::: petropandas.thermobaro.garnet_clinopyroxene.compositions

::: petropandas.thermobaro.amphibole_plagioclase.AmpPlCalibration

::: petropandas.thermobaro.amphibole_plagioclase.compositions

::: petropandas.thermobaro.amphibole_plagioclase.amphibole_components

::: petropandas.thermobaro.amphibole_plagioclase.site_fractions

::: petropandas.thermobaro.amphibole_plagioclase.holland_blundy_fe3

::: petropandas.thermobaro.fe_ti_oxides.MtIlmCalibration

::: petropandas.thermobaro.fe_ti_oxides.compositions


### Solvus and pyroxene thermobarometers

::: petropandas.thermobaro.pyroxene.PxCalibration

::: petropandas.thermobaro.pyroxene.compositions

::: petropandas.thermobaro.pyroxene.brey_kohler_pt

::: petropandas.thermobaro.pyroxene_sites.site_fractions

::: petropandas.thermobaro.pyroxene_sites.enstatite_activity

::: petropandas.thermobaro.pyroxene_sites.mg_on_m1_exchange

::: petropandas.thermobaro.two_pyroxene.TwoPxCalibration

::: petropandas.thermobaro.two_pyroxene.compositions

::: petropandas.thermobaro.two_pyroxene.putirka_two_px_pt


### Single-phase barometers

::: petropandas.thermobaro.amphibole_barometer.AlInHbl

::: petropandas.thermobaro.amphibole_barometer.al_total

::: petropandas.thermobaro.amphibole_barometer.anderson_smith_pt


### Mineral-liquid thermobarometers

::: petropandas.thermobaro.pyroxene_liquid.CpxLiqCalibration

::: petropandas.thermobaro.pyroxene_liquid.compositions

::: petropandas.thermobaro.pyroxene_liquid.cpx_components

::: petropandas.thermobaro.pyroxene_liquid.liquid_compositions

::: petropandas.thermobaro.pyroxene_liquid.putirka_pt

::: petropandas.thermobaro.olivine_liquid.OlLiqCalibration

::: petropandas.thermobaro.feldspar_liquid.FspLiqCalibration

::: petropandas.thermobaro.beattie.BeattieCalibration

::: petropandas.thermobaro.beattie.liquid_cation_fractions

::: petropandas.thermobaro.plagioclase_liquid.PlLiqCalibration

::: petropandas.thermobaro.plagioclase_liquid.an_in_equilibrium

::: petropandas.thermobaro.plagioclase_liquid.ab_in_equilibrium

::: petropandas.thermobaro.plagioclase_liquid.or_in_equilibrium

::: petropandas.thermobaro.plagioclase_liquid.h2o_of_liquid

::: petropandas.thermobaro.amphibole_liquid.AmpLiqCalibration

::: petropandas.thermobaro.amphibole_liquid.amphibole_cations

::: petropandas.thermobaro.amphibole_liquid.liquid_mole_fractions

::: petropandas.thermobaro._equilibrium.check_equilibrium


### Solution-model thermobarometers

::: petropandas.thermobaro.solution_models.SolutionCalibration

### Garnet thermobarometers

Each module below holds the calibration objects of one family, with the equation, inputs, required arguments and
benchmark status of every calibration; they share the activity models documented under *Activity models*. Pairs of
a thermometer and a barometer are solved together with
[`solve_pt`][petropandas.thermobaro._solve.solve_pt].

::: petropandas.thermobaro.garnet_orthopyroxene

::: petropandas.thermobaro.garnet_hornblende_barometers

::: petropandas.thermobaro.garnet_cordierite

::: petropandas.thermobaro.garnet_biotite_barometers

::: petropandas.thermobaro.garnet_muscovite

::: petropandas.thermobaro.white_mica

::: petropandas.thermobaro.chlorite

Holdaway (2000) and Kaneko and Miyano (2004) are further garnet-biotite calibrations, next to those of
[`GrtBtCalibration`][petropandas.thermobaro.garnet_biotite.GrtBtCalibration]:

::: petropandas.thermobaro.garnet_biotite
    options:
      members:
        - Holdaway2000
        - KanekoMiyano2004A
        - KanekoMiyano2004B

#### Activity models

::: petropandas.thermobaro._activities
