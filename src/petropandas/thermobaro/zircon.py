"""Ti-in-zircon thermometers.

Contents are Ti in zircon, ppm by weight. All calibrations of the method are
offered under author-year names; none is marked as the default.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from petropandas.thermobaro._base import R_J, Calibration, MethodSpec, Role, Values


@dataclass(frozen=True)
class TiInZircon(Calibration):
    r"""``log10(Ti) = A - B/T(K) - log10(a_SiO2) + log10(a_TiO2)``.

    ``dV_cm3`` adds the pressure term of Ferry and Watson (2007), eq. 16, with a
    reference pressure of 10 kbar: ``B -> B + dV 1000 (P/10 - 1) / (2.303 R)``.
    """

    spec: ClassVar[MethodSpec | None] = MethodSpec(
        roles=(Role("zrn", kind="trace", element="Ti"),)
    )

    A: float = 0.0
    B: float = 0.0
    dV_cm3: float | None = None
    uses_activities: bool = False
    unc_points: tuple[tuple[float, float], ...] = ()

    @property
    def accepts_sio2(self) -> bool:  # type: ignore[override]
        return self.uses_activities

    @property
    def accepts_tio2(self) -> bool:  # type: ignore[override]
        return self.uses_activities

    @property
    def accepts_pressure(self) -> bool:
        return self.dV_cm3 is not None

    def _b_eff(self, p: np.ndarray | None) -> np.ndarray | float:
        if p is None or self.dV_cm3 is None:
            return self.B
        return self.B + self.dV_cm3 * 1000.0 * (p / 10.0 - 1.0) / (2.303 * R_J)

    def _temperature_c(
        self,
        x: np.ndarray,
        p: np.ndarray | None,
        a_sio2: np.ndarray,
        a_tio2: np.ndarray,
        **options: Any,
    ) -> np.ndarray:
        denom = self.A - np.log10(x) - np.log10(a_sio2) + np.log10(a_tio2)
        with np.errstate(divide="ignore", invalid="ignore"):
            t_k = np.where(denom > 0, self._b_eff(p) / denom, np.nan)
        return t_k - self.kelvin_offset

    def temperature(self, x: Values, **kwargs: Any) -> pd.DataFrame:
        """Temperature in °C; see [`Calibration.temperature`][petropandas.thermobaro._base.Calibration.temperature].

        Calibrations with printed uncertainty points add ``T_unc`` (linear
        interpolation between the printed points, NaN outside the range).
        """
        out = super().temperature(x, **kwargs)
        if self.unc_points:
            xs, ys = zip(*self.unc_points, strict=True)
            out["T_unc"] = np.where(
                out["in_range"], np.interp(out["T_C"], xs, ys), np.nan
            )
        return out

    def ti_at(
        self,
        t_c: Values,
        *,
        pressure_kbar: Values = None,
        a_sio2: Values = 1.0,
        a_tio2: Values = 1.0,
    ) -> np.ndarray:
        """Ti content (ppm) of zircon at temperature ``t_c`` (°C); the forward direction."""
        t = np.atleast_1d(np.asarray(t_c, dtype=float)) + self.kelvin_offset
        p = (
            None
            if pressure_kbar is None
            else np.broadcast_to(np.asarray(pressure_kbar, dtype=float), t.shape)
        )
        return 10 ** (self.A - self._b_eff(p) / t + np.log10(a_tio2) - np.log10(a_sio2))


WatsonHarrison2005 = TiInZircon(
    "WatsonHarrison2005",
    "Ti-in-zircon",
    "Watson and Harrison 2005, Science 308, 841-844, Fig. 1",
    (580.0, 1450.0),
    A=6.01,
    B=5080.0,
    uncertainty="2 sigma; about +-10 C at relevant temperatures (Fig. 1 legend)",
)
WatsonEtAl2006 = TiInZircon(
    "WatsonEtAl2006",
    "Ti-in-zircon",
    "Watson, Wark and Thomas 2006, Contrib. Mineral. Petrol. 151, 413-433, eq. 6-7",
    (580.0, 1450.0),
    kelvin_offset=273.0,
    A=6.01,
    B=5080.0,
    uncertainty="2 sigma",
)
FerryWatson2007 = TiInZircon(
    "FerryWatson2007",
    "Ti-in-zircon",
    "Ferry and Watson 2007, Contrib. Mineral. Petrol. 154, 429-437, eq. 15-16",
    (580.0, 1400.0),
    A=5.711,
    B=4800.0,
    dV_cm3=4.51,
    uses_activities=True,
    uncertainty="95% confidence; +-12, +-11, +-16 C at 600, 750, 1100 C (interpolated)",
    unc_points=((600.0, 12.0), (750.0, 11.0), (1100.0, 16.0)),
)

CALIBRATIONS = (WatsonHarrison2005, WatsonEtAl2006, FerryWatson2007)

__all__ = [
    "CALIBRATIONS",
    "FerryWatson2007",
    "TiInZircon",
    "WatsonEtAl2006",
    "WatsonHarrison2005",
]
