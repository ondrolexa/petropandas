"""Ti-in-quartz thermometers and barometers (TitaniQ).

Contents are Ti in quartz, ppm by weight; ``a_tio2`` is the TiO2 activity
relative to rutile. All calibrations are offered; none is the default.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from petropandas.thermobaro._base import (
    R_J,
    Calibration,
    MethodSpec,
    Role,
    Values,
    index_of,
    resolve,
)


def ti_ppm_to_mole_fraction(ti_ppm: Values) -> np.ndarray:
    """Mole fraction of TiO2 in quartz from Ti (ppm), Thomas et al. (2010), Appendix p. 757 as printed."""
    n = np.asarray(ti_ppm, dtype=float) / (1e4 * 0.599 * 79.87)
    return n / (n + (100.0 - n) / 60.09)


def mole_fraction_to_ti_ppm(x: Values) -> np.ndarray:
    """Exact inverse of [`ti_ppm_to_mole_fraction`][petropandas.thermobaro.quartz.ti_ppm_to_mole_fraction]."""
    x = np.asarray(x, dtype=float)
    n = (100.0 * x / 60.09) / (1.0 - x + x / 60.09)
    return n * 1e4 * 0.599 * 79.87


@dataclass(frozen=True)
class TiInQuartz(Calibration):
    """Base of the Ti-in-quartz calibrations: adds the pressure solution and the forward direction."""

    accepts_tio2 = True
    spec: ClassVar[MethodSpec | None] = MethodSpec(
        roles=(Role("qz", kind="trace", element="Ti"),)
    )

    def ti_at(
        self, t_c: Values, *, pressure_kbar: Values = None, a_tio2: Values = 1.0
    ) -> np.ndarray:
        """Ti content (ppm) of quartz at temperature ``t_c`` (°C); the forward direction."""
        t = np.atleast_1d(np.asarray(t_c, dtype=float)) + self.kelvin_offset
        p = (
            None
            if pressure_kbar is None
            else np.broadcast_to(np.asarray(pressure_kbar, dtype=float), t.shape)
        )
        return self._ti_forward(t, p, np.asarray(a_tio2, dtype=float))

    def _ti_forward(
        self, t_k: np.ndarray, p: np.ndarray | None, a: np.ndarray
    ) -> np.ndarray:
        raise NotImplementedError

    def _pressure_from(
        self, x: np.ndarray, t_k: np.ndarray, a: np.ndarray
    ) -> np.ndarray:
        raise NotImplementedError

    def pressure(
        self,
        x: Values,
        temperature_c: Values,
        *,
        data: pd.DataFrame | None = None,
        a_tio2: Values = 1.0,
    ) -> pd.DataFrame:
        """Pressure in kbar from Ti content (ppm) and temperature (°C)."""
        index = index_of(x, data)
        xv, a = resolve(x, data, index), resolve(a_tio2, data, index)
        t_c = resolve(temperature_c, data, index)
        p = self._pressure_from(xv, t_c + self.kelvin_offset, a)
        out = self._result(index, t_c, p)
        return out[["T_C", "P_kbar", "in_range"]]


@dataclass(frozen=True)
class _WarkWatson(TiInQuartz):
    """``log10(Ti/a_TiO2) = 5.69 - 3765/T(K)`` (eq. 6-8); no pressure term (calibrated at 10 kbar)."""

    def _temperature_c(
        self,
        x: np.ndarray,
        p: np.ndarray | None,
        a_sio2: np.ndarray,
        a_tio2: np.ndarray,
        **options: Any,
    ) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            return 3765.0 / (5.69 - np.log10(x / a_tio2)) - self.kelvin_offset

    def _ti_forward(
        self, t_k: np.ndarray, p: np.ndarray | None, a: np.ndarray
    ) -> np.ndarray:
        return a * 10 ** (5.69 - 3765.0 / t_k)

    def pressure(self, x: Values, temperature_c: Values, **kwargs: Any) -> pd.DataFrame:
        msg = f"{self.name} has no pressure term"
        raise ValueError(msg)


@dataclass(frozen=True)
class _ThomasEtAl(TiInQuartz):
    """``R T ln X = -a + b T - c P + R T ln a_TiO2`` (eq. 9-12) with X from the Appendix conversion; P in kbar."""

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
        lnx = np.log(ti_ppm_to_mole_fraction(x))
        return (60952.0 + 1741.0 * p) / (
            1.520 - R_J * lnx + R_J * np.log(a_tio2)
        ) - self.kelvin_offset

    def _ti_forward(
        self, t_k: np.ndarray, p: np.ndarray | None, a: np.ndarray
    ) -> np.ndarray:
        assert p is not None
        return mole_fraction_to_ti_ppm(
            np.exp(
                (-60952.0 + 1.520 * t_k - 1741.0 * p + R_J * t_k * np.log(a))
                / (R_J * t_k)
            )
        )

    def _pressure_from(
        self, x: np.ndarray, t_k: np.ndarray, a: np.ndarray
    ) -> np.ndarray:
        lnx = np.log(ti_ppm_to_mole_fraction(x))
        return (
            -60952.0 + 1.520 * t_k + R_J * t_k * np.log(a) - R_J * t_k * lnx
        ) / 1741.0


@dataclass(frozen=True)
class _HuangAudetat(TiInQuartz):
    """``log10(Ti/a_TiO2) = -0.27943e4/T - 660.53 P^0.35/T + 5.6459`` (eq. 1); P in kbar.

    The two inversions are derived here from eq. 1.
    """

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
        with np.errstate(divide="ignore", invalid="ignore"):
            return (-0.27943e4 - 660.53 * p**0.35) / (
                np.log10(x / a_tio2) - 5.6459
            ) - self.kelvin_offset

    def _ti_forward(
        self, t_k: np.ndarray, p: np.ndarray | None, a: np.ndarray
    ) -> np.ndarray:
        assert p is not None
        return a * 10 ** (-0.27943e4 / t_k - 660.53 * p**0.35 / t_k + 5.6459)

    def _pressure_from(
        self, x: np.ndarray, t_k: np.ndarray, a: np.ndarray
    ) -> np.ndarray:
        with np.errstate(invalid="ignore"):
            return (-((np.log10(x / a) - 5.6459) * t_k + 0.27943e4) / 660.53) ** (
                1 / 0.35
            )


WarkWatson2006 = _WarkWatson(
    "WarkWatson2006",
    "Ti-in-quartz",
    "Wark and Watson 2006, Contrib. Mineral. Petrol. 152, 743-754, eq. 6-8",
    (600.0, 1000.0),
    kelvin_offset=273.0,
    uncertainty="accuracy about 5 C (2 sigma)",
)
ThomasEtAl2010 = _ThomasEtAl(
    "ThomasEtAl2010",
    "Ti-in-quartz",
    "Thomas, Watson and Spear 2010, Contrib. Mineral. Petrol. 160, 743-759, eq. 9-12",
    (600.0, 1000.0),
    (5.0, 20.0),
    uncertainty="pressure +-200 bar; fit parameters a and c given with errors",
)
HuangAudetat2012 = _HuangAudetat(
    "HuangAudetat2012",
    "Ti-in-quartz",
    "Huang and Audetat 2012, Geochim. Cosmochim. Acta 84, 75-89, eq. 1",
    (600.0, 850.0),
    (1.0, 10.0),
    uncertainty="+-20 C (piston cylinder), +-10 C (cold seal)",
)

CALIBRATIONS = (WarkWatson2006, ThomasEtAl2010, HuangAudetat2012)

__all__ = [
    "CALIBRATIONS",
    "HuangAudetat2012",
    "ThomasEtAl2010",
    "TiInQuartz",
    "WarkWatson2006",
    "mole_fraction_to_ti_ppm",
    "ti_ppm_to_mole_fraction",
]
