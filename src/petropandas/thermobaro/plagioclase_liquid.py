"""Plagioclase-liquid thermobarometers of Putirka (2005, Am. Mineral. 90, 336-346): models B, C and D.

Model A of the paper is equation 23 of Putirka (2008), registered in
[`feldspar_liquid`][petropandas.thermobaro.feldspar_liquid] as ``Putirka2008Eq23``, with the same coefficients.
The other models:

* **B** thermometer from the albite-anorthite exchange, pressure but no water (SEE 42 C calibration, 53 C test);
* **D** thermometer from the liquid composition and H2O alone (SEE 25 C calibration, 37 C test);
* **C** barometer from the same exchange, needs the temperature (SEE 1.8 kbar).

Pairs are solved together (A or B with C) by [`solve_pt`][petropandas.thermobaro.solve_pt].
Models E-G (the An, Ab and Or of the plagioclase in equilibrium with a liquid) and H (H2O of the liquid from the
plagioclase) are not calibrations of T or P: use the functions
[`an_in_equilibrium`][petropandas.thermobaro.plagioclase_liquid.an_in_equilibrium],
[`ab_in_equilibrium`][petropandas.thermobaro.plagioclase_liquid.ab_in_equilibrium],
[`or_in_equilibrium`][petropandas.thermobaro.plagioclase_liquid.or_in_equilibrium] and
[`h2o_of_liquid`][petropandas.thermobaro.plagioclase_liquid.h2o_of_liquid] on the same component table.
The inputs are those of [`feldspar_liquid`][petropandas.thermobaro.feldspar_liquid]: liquid cation fractions
(``liq_*``) and plagioclase ``pl_An``, ``pl_Ab`` (mole fractions); pressure in kbar, temperature in °C, H2O in wt%.
The worked example of Table 3 (Kilauea 1849 glass: A & C 0.62 kbar 1427 K, B & C -0.28 kbar 1402 K) is a benchmark.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from petropandas.thermobaro._base import Calibration, MethodSpec, Role, Values, resolve
from petropandas.thermobaro.feldspar_liquid import (
    LIQ_COLUMNS,
    PL_COLUMNS,
    _arrays,
    _build,
    _pl_term,
)

_K_LIQ = ("liq_Mg", "liq_Fe")
SPEC = MethodSpec(
    roles=(Role("liq", kind="melt"), Role("pl", "Pl", optional=True)),
    build=lambda frames, minerals: _build(frames, minerals, "pl"),
)


def _t_b(c: dict, f: dict, p: np.ndarray, h2o: np.ndarray) -> np.ndarray:
    """Model B, temperature in K (no water term)."""
    ca, al, si = c["liq_Ca"], c["liq_Al"], c["liq_Si"]
    return 1e4 / (
        68.8
        - 0.86 * _pl_term(f["pl_An"], c)
        + 179 * al
        - 113 * al / (al + si)
        - 7.92 * f["pl_Ab"] * f["pl_An"]
        - 6.13e-2 * p
        - 91.6 * ca * al
        - 155 * si
        + 110.3 * si**2
        - 149 * al**2
    )


def _t_d(c: dict, f: dict, p: np.ndarray, h2o: np.ndarray) -> np.ndarray:
    """Model D, temperature in K from the liquid and H2O alone."""
    return 1e4 / (
        8.759
        - 6.396 * c["liq_Ca"]
        + 0.2147 * h2o
        + 1.221 * c["liq_Si"] ** 3
        - 1.751e-2 * p
        - 8.043 * c["liq_Al"]
    )


def _p_c(c: dict, f: dict, t_k: np.ndarray, h2o: np.ndarray) -> np.ndarray:
    """Model C, pressure in kbar at ``t_k`` (K)."""
    an, ab = f["pl_An"], f["pl_Ab"]
    return (
        -42.2
        + 4.94e-2 * t_k
        + 1.16e-2
        * t_k
        * np.log(ab * c["liq_Al"] * c["liq_Ca"] / (an * c["liq_Na"] * c["liq_Si"]))
        - 382.3 * c["liq_Si"] ** 2
        + 514.2 * c["liq_Si"] ** 3
        - 19.6 * np.log(ab)
        - 139.8 * c["liq_Ca"]
        + 287.2 * c["liq_Na"]
        + 163.9 * c["liq_K"]
    )


@dataclass(frozen=True)
class PlLiqCalibration(Calibration):
    """One plagioclase-liquid model of Putirka (2005): a thermometer (``kind="T"``) or the barometer C (``kind="P"``)."""

    kind: str = "T"
    options: ClassVar[tuple[str, ...]] = ()
    spec: ClassVar[MethodSpec | None] = SPEC
    #: the barometer scatters about 1 atm by a kbar or two: a small negative pressure is a result, not a failure
    p_min_kbar: ClassVar[float] = -np.inf

    @property
    def solves_for(self) -> str:  # type: ignore[override]
        return self.kind

    @property
    def roles_needed(self) -> tuple[str, ...]:
        return ("liq",) if self.name == "Putirka2005D" else ("liq", "pl")

    @property
    def accepts_pressure(self) -> bool:
        return self.kind == "T"

    @property
    def needs_pressure(self) -> bool:
        return self.kind == "T"

    def _inputs(self, data: pd.DataFrame, h2o: Values) -> tuple[dict, dict, np.ndarray]:
        c = _arrays(data, LIQ_COLUMNS)
        f = {} if self.name == "Putirka2005D" else _arrays(data, PL_COLUMNS)
        w = np.nan_to_num(np.asarray(resolve(h2o, data, data.index), dtype=float))
        return c, f, w

    def temperature(  # type: ignore[override]
        self,
        data: pd.DataFrame,
        *,
        pressure_kbar: Values = None,
        h2o: Values = 0.0,
        **options: Any,
    ) -> pd.DataFrame:
        """Temperature in °C of plagioclase-liquid pairs at ``pressure_kbar``.

        Args:
            data: Table with the ``liq_*`` columns and ``pl_An``, ``pl_Ab`` (model D needs the liquid only).
            pressure_kbar: Pressure in kbar: scalar, array-like, Series or a column name of ``data``. Required.
            h2o: H2O of the liquid in wt% (model D only).
            **options: None.

        Returns:
            DataFrame with ``T_C``, ``P_kbar`` and ``in_range``; ``attrs`` holds the calibration metadata.

        Raises:
            ValueError: For a barometer, a missing column or a missing pressure.
            TypeError: For an unknown option.
        """
        if options:
            msg = f"unknown option(s) {sorted(options)}"
            raise TypeError(msg)
        if self.kind != "T":
            msg = f"{self.name} solves for pressure; use pressure(data, temperature_c=...)"
            raise ValueError(msg)
        if pressure_kbar is None:
            msg = f"{self.name} needs pressure_kbar"
            raise ValueError(msg)
        c, f, w = self._inputs(data, h2o)
        p = np.asarray(resolve(pressure_kbar, data, data.index), dtype=float)
        fn = _t_d if self.name == "Putirka2005D" else _t_b
        with np.errstate(divide="ignore", invalid="ignore"):
            t_c = fn(c, f, p, w) - self.kelvin_offset
        return self._result(data.index, t_c, p)

    def pressure(  # type: ignore[override]
        self, data: pd.DataFrame, *, temperature_c: Values = None, h2o: Values = 0.0
    ) -> pd.DataFrame:
        """Pressure in kbar of plagioclase-liquid pairs at ``temperature_c`` (model C).

        Args:
            data: Table with the ``liq_*`` columns and ``pl_An``, ``pl_Ab``.
            temperature_c: Temperature in °C: scalar, array-like, Series or a column name of ``data``. Required.
            h2o: Not used (the model has no water term).

        Returns:
            DataFrame with ``P_kbar``, ``T_C`` and ``in_range``.
        """
        if self.kind != "P":
            msg = f"{self.name} solves for temperature; use temperature(data, pressure_kbar=...)"
            raise ValueError(msg)
        if temperature_c is None:
            msg = f"{self.name} needs temperature_c"
            raise ValueError(msg)
        c, f, w = self._inputs(data, h2o)
        t_c = np.asarray(resolve(temperature_c, data, data.index), dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            p = _p_c(c, f, t_c + self.kelvin_offset, w)
        lo, hi = self.p_range_kbar if self.p_range_kbar else (-np.inf, np.inf)
        out = pd.DataFrame(
            {
                "P_kbar": p,
                "T_C": t_c,
                "in_range": np.isfinite(p) & (p >= lo) & (p <= hi),
            },
            index=data.index,
        )
        out.attrs.update(
            calibration=self.name,
            method=self.method,
            reference=self.reference,
            uncertainty=self.uncertainty,
        )
        return out


def an_in_equilibrium(
    data: pd.DataFrame, pressure_kbar: Values, temperature_c: Values, h2o: Values = 0.0
) -> pd.Series:
    """Model E: mole fraction An of the plagioclase in equilibrium with the liquid at P (kbar) and T (°C)."""
    c = _arrays(data, LIQ_COLUMNS)
    p = np.asarray(resolve(pressure_kbar, data, data.index), dtype=float)
    t = np.asarray(resolve(temperature_c, data, data.index), dtype=float) + 273.15
    w = np.asarray(resolve(h2o, data, data.index), dtype=float)
    ca, na, al, si, k = c["liq_Ca"], c["liq_Na"], c["liq_Al"], c["liq_Si"], c["liq_K"]
    v = np.exp(
        -3.485
        + 22.93 * ca
        + 0.0805 * w
        + 1.0925 * ca / (ca + na)
        + 13.11 * al / (al + si)
        + 5.59258 * si**3
        - 38.786 * p / t
        - 125.04 * ca * al
        + 8.958 * si * k
        - 2589.27 / t
    )
    return pd.Series(v, index=data.index, name="An")


def ab_in_equilibrium(
    data: pd.DataFrame, pressure_kbar: Values, temperature_c: Values, h2o: Values = 0.0
) -> pd.Series:
    """Model F: mole fraction Ab of the plagioclase in equilibrium with the liquid."""
    c = _arrays(data, (*LIQ_COLUMNS, *_K_LIQ))
    p = np.asarray(resolve(pressure_kbar, data, data.index), dtype=float)
    t = np.asarray(resolve(temperature_c, data, data.index), dtype=float) + 273.15
    w = np.asarray(resolve(h2o, data, data.index), dtype=float)
    ln_ab = (
        -2.748
        - 0.1553 * w
        + 1.017 * c["liq_Mg"] / (c["liq_Mg"] + c["liq_Fe"])
        - 1.997 * c["liq_Si"] ** 3
        + 54.556 * p / t
        - 67.878 * c["liq_K"] * c["liq_Al"]
        - 99.03 * c["liq_Ca"] * c["liq_Al"]
        + 4175.307 / t
    )
    return pd.Series(np.exp(ln_ab), index=data.index, name="Ab")


def or_in_equilibrium(data: pd.DataFrame, temperature_c: Values) -> pd.Series:
    """Model G: mole fraction Or of the plagioclase in equilibrium with the liquid at T (°C)."""
    c = _arrays(data, (*LIQ_COLUMNS, "liq_Mg"))
    t = np.asarray(resolve(temperature_c, data, data.index), dtype=float) + 273.15
    ln_or = (
        19.42
        - 12.5 * c["liq_Mg"]
        - 161.4 * c["liq_Na"]
        - 16.65 * c["liq_Ca"] / (c["liq_Ca"] + c["liq_Na"])
        - 528.1 * c["liq_K"] * c["liq_Al"]
        - 10190 / t
        - 19.38 * c["liq_Si"] ** 3
        + 168.2 * c["liq_Si"] * c["liq_Na"]
        - 1951.2 * c["liq_Ca"] * c["liq_K"]
    )
    return pd.Series(np.exp(ln_or), index=data.index, name="Or")


def h2o_of_liquid(data: pd.DataFrame, temperature_c: Values) -> pd.Series:
    """Model H: H2O of the liquid in wt% from an equilibrium plagioclase (``pl_An``, ``pl_Ab``) at T (°C)."""
    c = _arrays(data, LIQ_COLUMNS)
    f = _arrays(data, PL_COLUMNS)
    t = np.asarray(resolve(temperature_c, data, data.index), dtype=float) + 273.15
    v = (
        24.757
        - 2.26e-3 * t * _pl_term(f["pl_An"], c)
        - 3.847 * f["pl_Ab"]
        + 1.927 * (f["pl_An"] / (c["liq_Ca"] / (c["liq_Ca"] + c["liq_Na"])))
    )
    return pd.Series(v, index=data.index, name="H2O")


_REF = "Putirka 2005, Am. Mineral. 90, 336-346"
_RANGE_P = (0.0, 27.0)
Putirka2005B = PlLiqCalibration(
    name="Putirka2005B",
    method="Pl-Liq",
    reference=f"{_REF}, Table 2 model B; plagioclase-liquid, no water term",
    t_range_c=(850.0, 1430.0),
    p_range_kbar=_RANGE_P,
    uncertainty="SEE 42 C calibration, 53 C test (p. 344)",
)
Putirka2005D = PlLiqCalibration(
    name="Putirka2005D",
    method="Pl-Liq",
    reference=f"{_REF}, Table 2 model D; plagioclase saturation, liquid composition and H2O only",
    t_range_c=(850.0, 1430.0),
    p_range_kbar=_RANGE_P,
    uncertainty="SEE 25 C calibration, 37 C test (p. 344)",
)
Putirka2005C = PlLiqCalibration(
    name="Putirka2005C",
    method="Pl-Liq-P",
    reference=f"{_REF}, Table 2 model C; plagioclase-liquid barometer",
    t_range_c=(850.0, 1430.0),
    p_range_kbar=_RANGE_P,
    uncertainty="SEE 1.8 kbar (R 0.94), test 2.2 kbar (pp. 336, 343)",
    kind="P",
)

CALIBRATIONS = (Putirka2005B, Putirka2005D, Putirka2005C)
