"""Accessory-mineral saturation thermometers: zircon (Watson and Harrison 1983, Boehnke et al. 2013) and apatite (Harrison and Watson 1984).

A melt that is saturated in the mineral holds a fixed amount of Zr (or P2O5) at a given
temperature and composition, so the Zr (or P2O5) of a melt that is known to be saturated gives
its temperature; for an unsaturated melt the result is a **minimum** temperature.

The melt goes in as oxide analyses (wt%) by the role ``liq``; zircon saturation needs Zr in ppm
as well (a column ``Zr``, ``Zr_ppm`` or ``ZrO2``). ``M`` is the cation ratio
(Na + K + 2 Ca)/(Al Si) of the cation fractions of the eight major cations
(see `df.bulk.melt_components()`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from petropandas.thermobaro._base import Calibration, MethodSpec, Role, Values

#: Zr of stoichiometric zircon (ppm), the value Boehnke et al. (2013) use
ZR_IN_ZIRCON_PPM = 500_000.0
#: P2O5 of apatite (wt%), Harrison and Watson (1984, p. 1472)
P2O5_IN_APATITE = 42.0

ZRN_COLUMNS = ("liq_Zr_ppm", "liq_M")
AP_COLUMNS = ("liq_SiO2_frac", "liq_P2O5")


def _zrn_table(
    frames: dict[str, pd.DataFrame], minerals: Any, **_: Any
) -> pd.DataFrame:
    liq = frames["liq"]
    el = liq.elements("ppm")
    if "Zr" not in el.columns:
        msg = "zircon saturation needs Zr of the melt (a column Zr, Zr_ppm or ZrO2)"
        raise KeyError(msg)
    mc = liq.bulk.melt_components()
    return pd.DataFrame({"liq_Zr_ppm": el["Zr"], "liq_M": mc["M"]}, index=liq.index)


def _ap_table(frames: dict[str, pd.DataFrame], minerals: Any, **_: Any) -> pd.DataFrame:
    liq = frames["liq"]
    ox = liq.oxides()
    for col in ("SiO2", "P2O5"):
        if col not in ox.columns:
            msg = f"apatite saturation needs {col} of the melt"
            raise KeyError(msg)
    return pd.DataFrame(
        {"liq_SiO2_frac": ox["SiO2"] / 100.0, "liq_P2O5": ox["P2O5"]},
        index=liq.index,
    )


def _columns(data: pd.DataFrame, columns: tuple[str, ...]) -> list[np.ndarray]:
    missing = [c for c in columns if c not in data.columns]
    if missing:
        msg = f"data lacks column(s) {missing}; give the melt by role, liq=..."
        raise ValueError(msg)
    return [data[c].to_numpy(dtype=float) for c in columns]


@dataclass(frozen=True)
class _Saturation(Calibration):
    """Common part: no pressure, no activities; the melt is the only phase."""

    options: ClassVar[tuple[str, ...]] = ()

    def _check(self, pressure_kbar: Values, options: dict[str, Any]) -> None:
        if pressure_kbar is not None:
            msg = f"{self.name} has no pressure term"
            raise ValueError(msg)
        if options:
            msg = f"unknown option(s) {sorted(options)}"
            raise TypeError(msg)


@dataclass(frozen=True)
class ZirconSaturation(_Saturation):
    """``ln D_Zr = b/T + c0 + c1 (M - 1)`` with ``D_Zr = 500000/Zr(melt, ppm)`` and T in K.

    Args:
        b: Temperature coefficient in K.
        c0: Constant.
        c1: Coefficient of ``M - 1``.
        m_range: Range of ``M`` of the calibration.
    """

    spec: ClassVar[MethodSpec | None] = MethodSpec(
        roles=(Role("liq", kind="melt"),), build=_zrn_table
    )
    b: float = 0.0
    c0: float = 0.0
    c1: float = 0.0
    m_range: tuple[float, float] = (0.0, np.inf)

    def temperature(  # type: ignore[override]
        self,
        data: pd.DataFrame,
        *,
        pressure_kbar: Values = None,
        **options: Any,
    ) -> pd.DataFrame:
        """Zircon saturation temperature in °C of melts.

        Args:
            data: Table with ``liq_Zr_ppm`` (Zr of the melt in ppm) and ``liq_M``; or give the melt
                by role, ``temperature(liq=oxides_with_Zr)``.
            pressure_kbar: Not accepted.

        Returns:
            DataFrame with ``T_C`` and ``in_range`` (temperature and ``M`` inside the calibration); ``T_C`` is
            a minimum if the melt was not saturated.
        """
        self._check(pressure_kbar, options)
        zr, m = _columns(data, ZRN_COLUMNS)
        with np.errstate(divide="ignore", invalid="ignore"):
            denom = np.log(ZR_IN_ZIRCON_PPM / zr) - self.c0 - self.c1 * (m - 1.0)
            t_k = np.where(denom > 0, self.b / denom, np.nan)
        ok = (m >= self.m_range[0]) & (m <= self.m_range[1])
        return self._result(data.index, t_k - self.kelvin_offset, None, extra_ok=ok)

    def zr_at(self, t_c: Values, m: Values) -> np.ndarray:
        """Zr (ppm) of a melt saturated in zircon at ``t_c`` (°C) and cation ratio ``M``; the forward direction."""
        t, mm = np.broadcast_arrays(
            np.asarray(t_c, dtype=float) + self.kelvin_offset,
            np.asarray(m, dtype=float),
        )
        return ZR_IN_ZIRCON_PPM / np.exp(self.b / t + self.c0 + self.c1 * (mm - 1.0))


@dataclass(frozen=True)
class ApatiteSaturation(_Saturation):
    """Apatite saturation of Harrison and Watson (1984), eq. 7.

    ``ln D_P = [8400 + (S - 0.5) 2.64e4]/T - [3.1 + 12.4 (S - 0.5)]`` with ``D_P = 42.0/P2O5(melt, wt%)``,
    ``S`` the weight fraction of SiO2 of the melt (0.45-0.75) and T in K.
    """

    spec: ClassVar[MethodSpec | None] = MethodSpec(
        roles=(Role("liq", kind="melt"),), build=_ap_table
    )
    s_range: tuple[float, float] = (0.45, 0.75)

    def temperature(  # type: ignore[override]
        self,
        data: pd.DataFrame,
        *,
        pressure_kbar: Values = None,
        **options: Any,
    ) -> pd.DataFrame:
        """Apatite saturation temperature in °C of melts.

        Args:
            data: Table with ``liq_SiO2_frac`` (weight fraction) and ``liq_P2O5`` (wt%); or give the melt by
                role, ``temperature(liq=oxides)``.
            pressure_kbar: Not accepted.

        Returns:
            DataFrame with ``T_C`` and ``in_range``; ``T_C`` is a minimum if the melt was not saturated.
        """
        self._check(pressure_kbar, options)
        s, p2o5 = _columns(data, AP_COLUMNS)
        with np.errstate(divide="ignore", invalid="ignore"):
            num = 8400.0 + (s - 0.5) * 2.64e4
            denom = np.log(P2O5_IN_APATITE / p2o5) + 3.1 + 12.4 * (s - 0.5)
            t_k = np.where(denom > 0, num / denom, np.nan)
        ok = (s >= self.s_range[0]) & (s <= self.s_range[1])
        return self._result(data.index, t_k - self.kelvin_offset, None, extra_ok=ok)

    def p2o5_at(self, t_c: Values, sio2_frac: Values) -> np.ndarray:
        """P2O5 (wt%) of a melt saturated in apatite at ``t_c`` (°C); the forward direction."""
        t, s = np.broadcast_arrays(
            np.asarray(t_c, dtype=float) + self.kelvin_offset,
            np.asarray(sio2_frac, dtype=float),
        )
        ln_d = (8400.0 + (s - 0.5) * 2.64e4) / t - (3.1 + 12.4 * (s - 0.5))
        return P2O5_IN_APATITE / np.exp(ln_d)


WatsonHarrison1983 = ZirconSaturation(
    "WatsonHarrison1983",
    "Zrn-saturation",
    "Watson and Harrison 1983, Earth Planet. Sci. Lett. 64, 295-304, eq. 2",
    (750.0, 1020.0),
    b=12900.0,
    c0=-3.80,
    c1=-0.85,
    m_range=(0.9, 1.7),
    uncertainty="no coefficient errors printed; underpredicts Zr in 25 of 28 runs (rms 0.29 in ln)",
)
Boehnke2013 = ZirconSaturation(
    "Boehnke2013",
    "Zrn-saturation",
    "Boehnke, Watson, Trail, Harrison and Schmitt 2013, Chem. Geol. 351, 324-334, eq. 2",
    (750.0, 1225.0),
    b=10108.0,
    c0=-1.48,
    c1=-1.16,
    m_range=(0.88, 2.1),
    uncertainty="1 sigma of the coefficients: 32 K, 0.09, 0.15; rms 34 C against the experiments",
)
HarrisonWatson1984 = ApatiteSaturation(
    "HarrisonWatson1984",
    "Ap-saturation",
    "Harrison and Watson 1984, Geochim. Cosmochim. Acta 48, 1467-1477, eq. 7",
    (850.0, 1500.0),
    uncertainty="not printed; the 16 runs scatter by rms 0.24 in ln P2O5",
)

CALIBRATIONS = (WatsonHarrison1983, Boehnke2013, HarrisonWatson1984)

__all__ = [
    "AP_COLUMNS",
    "CALIBRATIONS",
    "ZRN_COLUMNS",
    "ApatiteSaturation",
    "Boehnke2013",
    "HarrisonWatson1984",
    "WatsonHarrison1983",
    "ZirconSaturation",
]
