"""Thermobarometers (thermometers and barometers) as calibration objects.

Every published calibration of a method is offered under an explicit
author-year name; none is marked as the default. Inputs are contents in ppm by
weight (a scalar, array, Series or a column name with ``data=``), pressure in
kbar and temperature in °C. Results are DataFrames with ``in_range`` flags.

    >>> from petropandas.thermobaro import zircon
    >>> zircon.FerryWatson2007.temperature(10.0, a_tio2=0.7)

``registry`` lists all calibrations: ``registry.by_method("Ti-in-zircon")``.
``benchmark()`` computes the cases of ``petropandas.data.thermobaro_benchmarks`` (printed, quoted and
recomputed values) with the calibration each names.
"""

from __future__ import annotations

from petropandas.thermobaro import (
    amphibole_barometer,
    amphibole_liquid,
    amphibole_plagioclase,
    beattie,
    biotite,
    chlorite,
    fe_ti_oxides,
    feldspar_liquid,
    feldspar_ternary,
    garnet_biotite,
    garnet_biotite_barometers,
    garnet_clinopyroxene,
    garnet_cordierite,
    garnet_hornblende_barometers,
    garnet_muscovite,
    garnet_orthopyroxene,
    olivine_liquid,
    plagioclase_liquid,
    pyroxene,
    pyroxene_liquid,
    pyroxene_sites,
    quartz,
    rutile,
    saturation,
    solution_models,
    titanite,
    two_pyroxene,
    white_mica,
    zircon,
)
from petropandas.thermobaro._base import Calibration, MethodSpec, Role
from petropandas.thermobaro._benchmarks import benchmark
from petropandas.thermobaro._equilibrium import check_equilibrium
from petropandas.thermobaro._pairing import align_phases
from petropandas.thermobaro._registry import CalibrationRegistry, registry
from petropandas.thermobaro._run import compare, methods_for, run
from petropandas.thermobaro._solve import solve_pt

__all__ = [
    "Calibration",
    "CalibrationRegistry",
    "MethodSpec",
    "Role",
    "align_phases",
    "amphibole_barometer",
    "amphibole_liquid",
    "amphibole_plagioclase",
    "beattie",
    "benchmark",
    "biotite",
    "check_equilibrium",
    "chlorite",
    "compare",
    "fe_ti_oxides",
    "feldspar_liquid",
    "feldspar_ternary",
    "garnet_biotite",
    "garnet_biotite_barometers",
    "garnet_clinopyroxene",
    "garnet_cordierite",
    "garnet_hornblende_barometers",
    "garnet_muscovite",
    "garnet_orthopyroxene",
    "methods_for",
    "olivine_liquid",
    "plagioclase_liquid",
    "pyroxene",
    "pyroxene_liquid",
    "pyroxene_sites",
    "quartz",
    "registry",
    "run",
    "rutile",
    "saturation",
    "solution_models",
    "solve_pt",
    "titanite",
    "two_pyroxene",
    "white_mica",
    "zircon",
]
