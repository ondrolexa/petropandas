"""Zr-in-titanite thermobarometer of Hayden, Watson and Wark (2008).

``log Zr(ppm) = 10.52 - 7708/T - 960 P/T - log a_TiO2 - log a_SiO2`` (T in K, P in GPa),
for titanite that coexists with zircon (``a_ZrSiO4 = 1``). The paper's equation 7 subtracts 273
to give °C, so ``kelvin_offset`` is 273. Pressure is taken in kbar here, like every other
calibration of the package, and converted to GPa inside.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from petropandas.thermobaro._base import (
    Calibration,
    MethodSpec,
    Role,
    Values,
    index_of,
    resolve,
)

_A, _B, _C = 10.52, 7708.0, 960.0


@dataclass(frozen=True)
class ZrInTitanite(Calibration):
    """Zr-in-titanite: temperature (``pressure_kbar`` needed) or pressure (``pressure`` with a temperature)."""

    spec: ClassVar[MethodSpec | None] = MethodSpec(
        roles=(Role("ttn", kind="trace", element="Zr"),)
    )
    accepts_sio2: ClassVar[bool] = True
    accepts_tio2: ClassVar[bool] = True

    @property
    def accepts_pressure(self) -> bool:
        return True

    @property
    def needs_pressure(self) -> bool:
        return True

    def _temperature_c(
        self,
        x: np.ndarray,
        p: np.ndarray | None,
        a_sio2: np.ndarray,
        a_tio2: np.ndarray,
        **options: Any,
    ) -> np.ndarray:
        assert p is not None
        p_gpa = p / 10.0
        with np.errstate(divide="ignore", invalid="ignore"):
            denom = _A - np.log10(a_tio2) - np.log10(a_sio2) - np.log10(x)
            t_k = np.where(denom > 0, (_B + _C * p_gpa) / denom, np.nan)
        return t_k - self.kelvin_offset

    def zr_at(
        self,
        t_c: Values,
        *,
        pressure_kbar: Values,
        a_sio2: Values = 1.0,
        a_tio2: Values = 1.0,
    ) -> np.ndarray:
        """Zr content (ppm) of zircon-saturated titanite at ``t_c`` (°C); the forward direction."""
        t = np.atleast_1d(np.asarray(t_c, dtype=float)) + self.kelvin_offset
        p = np.broadcast_to(np.asarray(pressure_kbar, dtype=float), t.shape) / 10.0
        log_zr = (
            _A
            - (_B + _C * p) / t
            - np.log10(np.asarray(a_tio2, dtype=float))
            - np.log10(np.asarray(a_sio2, dtype=float))
        )
        return 10**log_zr

    def pressure(  # type: ignore[override]
        self,
        x: Values,
        temperature_c: Values,
        *,
        data: pd.DataFrame | None = None,
        a_sio2: Values = 1.0,
        a_tio2: Values = 1.0,
    ) -> pd.DataFrame:
        """Pressure in kbar from Zr (ppm) of titanite and an independent temperature (°C)."""
        index = index_of(x, data)
        xv = resolve(x, data, index)
        t_c = resolve(temperature_c, data, index)
        a_s, a_t = resolve(a_sio2, data, index), resolve(a_tio2, data, index)
        with np.errstate(divide="ignore", invalid="ignore"):
            log_zr = np.log10(xv)
            p_gpa = (
                (_A - np.log10(a_t) - np.log10(a_s) - log_zr)
                * (t_c + self.kelvin_offset)
                - _B
            ) / _C
        out = self._result(index, t_c, p_gpa * 10.0)
        return out[["T_C", "P_kbar", "in_range"]]


Hayden2008 = ZrInTitanite(
    "Hayden2008",
    "Zr-in-titanite",
    "Hayden, Watson and Wark 2008, Contrib. Mineral. Petrol. 155, 529-540, eq. 6-7",
    (600.0, 1000.0),
    p_range_kbar=(1.0, 25.0),
    kelvin_offset=273.0,
    uncertainty="about +-20 C (p. 540); coefficients 10.52+-0.10, 7708+-101, 960+-10 (2 sigma)",
)

CALIBRATIONS = (Hayden2008,)

__all__ = ["CALIBRATIONS", "Hayden2008", "ZrInTitanite"]
