"""Garnet-clinopyroxene Fe-Mg exchange thermometers.

Inputs are one row per garnet-clinopyroxene pair, with Fe2+ and cations per formula unit (any
normalisation, only ratios are used) in the columns of
[`compositions`][petropandas.thermobaro.garnet_clinopyroxene.compositions]:
``grt_Fe, grt_Mg, grt_Mn, grt_Ca`` and ``cpx_Fe, cpx_Mg``. Fe is **Fe2+**: all four papers
define ``K_D = (Fe2+/Mg)grt / (Fe2+/Mg)cpx``, and total Fe as Fe2+ gives large errors where
the clinopyroxene carries Fe3+. Pressure is in kbar, temperature in °C. All calibrations are
offered; the registry names one default per method.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from petropandas.thermobaro._base import (
    Calibration,
    MethodSpec,
    Role,
    Values,
    deprecated_builder,
    resolve,
)

GRT_COLUMNS = ("grt_Fe", "grt_Mg", "grt_Mn", "grt_Ca")
CPX_COLUMNS = ("cpx_Fe", "cpx_Mg")


@deprecated_builder("the phases by role, e.g. temperature(grt=..., cpx=...)")
def compositions(
    grt: pd.DataFrame,
    cpx: pd.DataFrame,
    fe_grt: str = "fe2",
    fe_cpx: str = "fe2",
    minerals: Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    """Input table of the garnet-clinopyroxene thermometers from oxide analyses (wt%).

    Deprecated, removed in 0.4.0: give the phases by role (``grt=..., cpx=...``) to the calibration or ``tb.solve_pt``.

    Both minerals go through ``Mineral.formula(...).apfu()``: garnet on 12 oxygens, clinopyroxene on 6
    oxygens, Fe3+ split by the stoichiometric (Droop) estimate of the mineral object.

    Args:
        grt: Garnet analyses, oxide columns in wt%; row ``i`` is paired with row ``i`` of ``cpx``.
        cpx: Clinopyroxene analyses, same length as ``grt`` (the indices may differ; the result takes the index of ``grt``).
        fe_grt: ``"fe2"`` takes Fe2+ of the garnet formula (what the calibrations ask for), ``"total"``
            takes Fe2+ plus Fe3+ as Fe2+ (acceptable for aluminous garnet, Krogh Ravna 2000, p. 217).
        fe_cpx: The same for clinopyroxene; ``"total"`` is the usual source of large errors.
        minerals: Other `Mineral` instances for the roles ``"grt"`` and ``"cpx"``.

    Returns:
        DataFrame with the columns ``grt_Fe, grt_Mg, grt_Mn, grt_Ca, cpx_Fe, cpx_Mg``.

    Raises:
        ValueError: If the frames differ in length or ``fe_grt``/``fe_cpx`` is not recognised.
    """
    for label, val in (("fe_grt", fe_grt), ("fe_cpx", fe_cpx)):
        if val not in ("total", "fe2"):
            msg = f"{label} must be 'total' or 'fe2'"
            raise ValueError(msg)
    if len(grt) != len(cpx):
        msg = "grt and cpx must have one row per pair"
        raise ValueError(msg)
    m = SPEC.minerals(minerals)
    g = grt.mineral.formula(m["grt"]).apfu()
    c = cpx.mineral.formula(m["cpx"]).apfu()

    # rows are paired by position, so the two frames may have different indices
    def col(df: pd.DataFrame, name: str) -> np.ndarray:
        return (
            df[name].to_numpy(dtype=float) if name in df.columns else np.zeros(len(df))
        )

    def iron(df: pd.DataFrame, how: str) -> np.ndarray:
        return col(df, "Fe{2+}") + (col(df, "Fe{3+}") if how == "total" else 0.0)

    return pd.DataFrame(
        {
            "grt_Fe": iron(g, fe_grt),
            "grt_Mg": col(g, "Mg{2+}"),
            "grt_Mn": col(g, "Mn{2+}"),
            "grt_Ca": col(g, "Ca{2+}"),
            "cpx_Fe": iron(c, fe_cpx),
            "cpx_Mg": col(c, "Mg{2+}"),
        },
        index=grt.index,
    )


SPEC = MethodSpec(
    roles=(Role("grt", "Grt"), Role("cpx", "Cpx")),
    build=lambda frames, minerals, fe_grt="fe2", fe_cpx="fe2": compositions.__wrapped__(
        frames["grt"],
        frames["cpx"],
        fe_grt=fe_grt,
        fe_cpx=fe_cpx,
        minerals=minerals,
    ),
    options=("fe_grt", "fe_cpx"),
)


@dataclass(frozen=True)
class GrtCpxCalibration(Calibration):
    """Base of the garnet-clinopyroxene thermometers; ``temperature`` takes a table of pairs, not a content."""

    options: ClassVar[tuple[str, ...]] = ()
    spec: ClassVar[MethodSpec | None] = SPEC

    @property
    def accepts_pressure(self) -> bool:
        return True

    @property
    def needs_pressure(self) -> bool:
        return True

    def temperature(  # type: ignore[override]
        self,
        data: pd.DataFrame,
        *,
        pressure_kbar: Values = None,
        **options: Any,
    ) -> pd.DataFrame:
        """Temperature in °C of garnet-clinopyroxene pairs.

        Args:
            data: Table with the columns of [`compositions`][petropandas.thermobaro.garnet_clinopyroxene.compositions].
            pressure_kbar: Pressure in kbar: scalar, array-like, Series or a column name of ``data``. Required.
            **options: Calibration options (see ``options``).

        Returns:
            DataFrame with ``T_C`` and ``in_range`` (temperature and pressure range of the paper
            where it prints one, plus its composition limits); ``attrs`` holds the calibration metadata.

        Raises:
            ValueError: If a column is missing or pressure is absent.
            TypeError: For an unknown option.
        """
        missing = [c for c in (*GRT_COLUMNS, *CPX_COLUMNS) if c not in data.columns]
        if missing:
            msg = f"data lacks column(s) {missing}; give the phases by role (grt=..., cpx=...)"
            raise ValueError(msg)
        unknown = set(options) - set(self.options)
        if unknown:
            msg = f"{self.name} has no option(s) {sorted(unknown)}"
            raise TypeError(msg)
        if pressure_kbar is None:
            msg = f"{self.name} needs pressure_kbar"
            raise ValueError(msg)
        index = data.index
        p = resolve(pressure_kbar, data, index)
        g = {
            k: data[f"grt_{k}"].to_numpy(dtype=float) for k in ("Fe", "Mg", "Mn", "Ca")
        }
        c = {k: data[f"cpx_{k}"].to_numpy(dtype=float) for k in ("Fe", "Mg")}
        with np.errstate(divide="ignore", invalid="ignore"):
            ln_kd = np.log((g["Fe"] / g["Mg"]) / (c["Fe"] / c["Mg"]))
            t_k = self._temperature_k(g, ln_kd, p, **options)
            ok = self._composition_ok(g)
        return self._result(
            index, t_k - self.kelvin_offset, np.asarray(p, dtype=float), extra_ok=ok
        )

    def _temperature_k(
        self,
        g: dict[str, np.ndarray],
        ln_kd: np.ndarray,
        p_kbar: np.ndarray,
        **options: Any,
    ) -> np.ndarray:
        raise NotImplementedError

    def _composition_ok(self, g: dict[str, np.ndarray]) -> np.ndarray:
        return np.ones_like(g["Fe"], dtype=bool)


def _x_ca_fe_mg(g: dict[str, np.ndarray]) -> np.ndarray:
    """Ca/(Ca+Mg+Fe) of garnet, Mn left out (Ellis and Green 1979, p. 15)."""
    return g["Ca"] / (g["Ca"] + g["Mg"] + g["Fe"])


def _x_ca_all(g: dict[str, np.ndarray]) -> np.ndarray:
    """Ca/(Ca+Mn+Fe+Mg) of garnet (Krogh 1988 p. 44, Krogh Ravna 2000 p. 213)."""
    return g["Ca"] / (g["Ca"] + g["Mn"] + g["Fe"] + g["Mg"])


@dataclass(frozen=True)
class _EllisGreen(GrtCpxCalibration):
    """Eq. 9: ``T(K) = (3104 X_Ca + 3030 + 10.86 P(kb)) / (ln K_D + 1.9034)``, X_Ca = Ca/(Ca+Mg+Fe) of garnet.

    Option ``x_ca_with_mn=True`` puts Mn into the denominator, Ca/(Ca+Mn+Mg+Fe), as Krogh Ravna (2000, Table 4)
    do when they quote this equation; with Mn-rich garnet the two differ by 15 C.
    """

    options: ClassVar[tuple[str, ...]] = ("x_ca_with_mn",)

    def _temperature_k(
        self,
        g: dict[str, np.ndarray],
        ln_kd: np.ndarray,
        p_kbar: np.ndarray,
        x_ca_with_mn: bool = False,
        **options: Any,
    ) -> np.ndarray:
        x = _x_ca_all(g) if x_ca_with_mn else _x_ca_fe_mg(g)
        return (3104.0 * x + 3030.0 + 10.86 * p_kbar) / (ln_kd + 1.9034)


@dataclass(frozen=True)
class _Powell(GrtCpxCalibration):
    """Eq. 17: ``T(K) = (2790 + 10 P(kbar) + 3140 x_Ca,g) / (1.735 + ln K_D)``.

    The denominator of ``x_Ca,g`` is not stated in the text read; Ca/(Ca+Mg+Fe) of garnet is assumed.
    Option ``x_ca_with_mn=True``: Ca/(Ca+Mn+Mg+Fe), as Krogh Ravna (2000, Table 4) use it.
    """

    options: ClassVar[tuple[str, ...]] = ("x_ca_with_mn",)

    def _temperature_k(
        self,
        g: dict[str, np.ndarray],
        ln_kd: np.ndarray,
        p_kbar: np.ndarray,
        x_ca_with_mn: bool = False,
        **options: Any,
    ) -> np.ndarray:
        x = _x_ca_all(g) if x_ca_with_mn else _x_ca_fe_mg(g)
        return (2790.0 + 10.0 * p_kbar + 3140.0 * x) / (1.735 + ln_kd)


@dataclass(frozen=True)
class _Krogh1988(GrtCpxCalibration):
    """Eq. 14: ``T(C) = (-6173 X_Ca^2 + 6731 X_Ca + 1879 + 10 P(kb)) / (ln K_d + 1.393) - 273``."""

    def _temperature_k(
        self,
        g: dict[str, np.ndarray],
        ln_kd: np.ndarray,
        p_kbar: np.ndarray,
        **options: Any,
    ) -> np.ndarray:
        x = _x_ca_all(g)
        return (-6173.0 * x**2 + 6731.0 * x + 1879.0 + 10.0 * p_kbar) / (ln_kd + 1.393)

    def _composition_ok(self, g: dict[str, np.ndarray]) -> np.ndarray:
        x = _x_ca_all(g)
        return (x >= 0.10) & (x <= 0.50)  # p. 47: quadratic "satisfactory" there


@dataclass(frozen=True)
class _KroghRavna2000(GrtCpxCalibration):
    """Krogh Ravna (2000) equation of p. 213, pressure in GPa; X_Mg# is a fraction Mg/(Mg+Fe2+) of garnet."""

    def _temperature_k(
        self,
        g: dict[str, np.ndarray],
        ln_kd: np.ndarray,
        p_kbar: np.ndarray,
        **options: Any,
    ) -> np.ndarray:
        x_ca, x_mn = _x_ca_all(g), g["Mn"] / (g["Ca"] + g["Mn"] + g["Fe"] + g["Mg"])
        x_mg = g["Mg"] / (g["Mg"] + g["Fe"])
        num = (
            1939.9
            + 3270.0 * x_ca
            - 1396.0 * x_ca**2
            + 3319.0 * x_mn
            - 3535.0 * x_mn**2
            + 1105.0 * x_mg
            - 3561.0 * x_mg**2
            + 2324.0 * x_mg**3
            + 169.4 * (p_kbar / 10.0)
        )
        return num / (ln_kd + 1.223)

    def _composition_ok(self, g: dict[str, np.ndarray]) -> np.ndarray:
        x_ca = _x_ca_all(g)
        x_mg = g["Mg"] / (g["Mg"] + g["Fe"])
        return (x_ca >= 0.09) & (x_ca <= 0.47) & (x_mg >= 0.035) & (x_mg <= 0.89)


EllisGreen1979 = _EllisGreen(
    "EllisGreen1979",
    "Grt-Cpx",
    "Ellis and Green 1979, Contrib. Mineral. Petrol. 71, 13-22, eq. 9",
    (750.0, 1300.0),
    p_range_kbar=(15.0, 30.0),
    kelvin_offset=273.15,
    uncertainty="within 5% of T(K) for most tested data; experimental T precision +-15 C (p. 14, 20)",
)
Powell1985 = _Powell(
    "Powell1985",
    "Grt-Cpx",
    "Powell 1985, J. metamorphic Geol. 3, 231-243, eq. 17",
    (700.0, 1500.0),
    kelvin_offset=273.15,
    uncertainty="95% confidence 11-57 C for the Table 3 runs, 21-38 C for the Table 4 rocks (as printed; not reproduced); sigma_V' about 5 K/kb (p. 242)",
)
Krogh1988 = _Krogh1988(
    "Krogh1988",
    "Grt-Cpx",
    "Krogh 1988, Contrib. Mineral. Petrol. 99, 44-48, eq. 14",
    (600.0, 1300.0),
    p_range_kbar=(20.0, 40.0),
    kelvin_offset=273.0,
    uncertainty="Tc - Te up to +-84 C, rms 33 C (derived from Table 1)",
)
KroghRavna2000 = _KroghRavna2000(
    "KroghRavna2000",
    "Grt-Cpx",
    "Krogh Ravna 2000, J. metamorphic Geol. 18, 211-219, p. 213 and Table 3",
    (600.0, 1740.0),
    kelvin_offset=273.0,
    uncertainty="experiments reproduced within +-100 C, r2 = 0.98 (p. 213); coefficient 1 sigma in Table 3",
)

CALIBRATIONS = (EllisGreen1979, Powell1985, Krogh1988, KroghRavna2000)

__all__ = [
    "CALIBRATIONS",
    "CPX_COLUMNS",
    "GRT_COLUMNS",
    "EllisGreen1979",
    "GrtCpxCalibration",
    "Krogh1988",
    "KroghRavna2000",
    "Powell1985",
    "compositions",
]
