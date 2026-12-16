"""Olivine-saturation thermometers on a liquid (glass) composition, Putirka (2008, Rev. Mineral. Geochem. 69, 61-120, eqs. 13 and 14).

Both equations give the temperature of olivine saturation from the liquid alone, in °C: equation 13 from
MgO (wt%), equation 14 from MgO, FeO, Na2O + K2O (wt%), the molar Mg# of the liquid and H2O (wt%). The inputs are oxide
columns in wt% as printed in the paper (``MgO``, ``FeO`` with total iron as FeO, ``Na2O``, ``K2O``); no pressure term.

Equations 15 and 16 of the same section are not offered: the Table 6 example of the paper reproduces
for the MORB liquid within 1 and 3 C but not for the Hawaiian liquid (10 and 20 C off at the printed pressure).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from petropandas.thermobaro._base import Calibration, MethodSpec, Role, Values, resolve

LIQUID_COLUMNS = ("MgO", "FeO", "Na2O", "K2O")
_MW_MGO = 40.3
_MW_FEO = 71.85
# applicability of equations 13-15, "any olivine-saturated liquid" (p. 73), wt%
_SIO2_RANGE = (31.5, 73.64)
_MAX_ALKALIS = 14.3
_MAX_H2O = 18.6


def _col(data: pd.DataFrame, name: str, required: bool = True) -> np.ndarray:
    if name not in data.columns:
        if required:
            msg = f"data lacks column {name!r} (oxide wt%)"
            raise ValueError(msg)
        return np.zeros(len(data))
    return data[name].to_numpy(dtype=float)


def _composition_ok(data: pd.DataFrame, h2o: np.ndarray) -> np.ndarray:
    """Rows within the composition limits; an oxide that is not given is not tested."""
    ok = np.ones(len(data), dtype=bool) & (h2o <= _MAX_H2O)
    if "SiO2" in data.columns:
        sio2 = _col(data, "SiO2")
        ok &= ~((sio2 < _SIO2_RANGE[0]) | (sio2 > _SIO2_RANGE[1]))
    alkalis = _col(data, "Na2O", required=False) + _col(data, "K2O", required=False)
    return ok & ~(alkalis > _MAX_ALKALIS)


def _eq13(data: pd.DataFrame, h2o: np.ndarray) -> np.ndarray:
    return 26.3 * _col(data, "MgO") + 994.4


def _eq14(data: pd.DataFrame, h2o: np.ndarray) -> np.ndarray:
    mgo, feo = _col(data, "MgO"), _col(data, "FeO")
    alk = _col(data, "Na2O") + _col(data, "K2O")
    mg_number = (mgo / _MW_MGO) / (mgo / _MW_MGO + feo / _MW_FEO)
    return (
        754.0
        + 190.6 * mg_number
        + 25.52 * mgo
        + 9.585 * feo
        + 14.87 * alk
        - 9.176 * h2o
    )


SPEC = MethodSpec(
    roles=(Role("liq", kind="melt"),),
    build=lambda frames, minerals: frames["liq"].oxides(),
)


@dataclass(frozen=True)
class OlLiqCalibration(Calibration):
    """One olivine-saturation equation of Putirka (2008); needs no pressure."""

    options: ClassVar[tuple[str, ...]] = ()
    spec: ClassVar[MethodSpec | None] = SPEC

    @property
    def accepts_pressure(self) -> bool:
        return False

    @property
    def needs_pressure(self) -> bool:
        return False

    def temperature(  # type: ignore[override]
        self,
        data: pd.DataFrame,
        *,
        pressure_kbar: Values = None,
        h2o: Values = 0.0,
        **options: Any,
    ) -> pd.DataFrame:
        """Olivine-saturation temperature in °C of liquids (glasses).

        Args:
            data: Liquid analyses, oxide columns in wt% (``MgO``, ``FeO``, ``Na2O``, ``K2O``).
            pressure_kbar: Not accepted; the equations have no pressure term.
            h2o: H2O of the liquid in wt% (equation 14 only): scalar, array-like, Series or a column name of ``data``.
            **options: None.

        Returns:
            DataFrame with ``T_C`` and ``in_range``; ``attrs`` holds the calibration metadata.
            ``in_range`` is False outside 729-2000 °C, SiO2 31.5-73.64 wt%, Na2O + K2O up to 14.3 wt%
            or H2O up to 18.6 wt% (p. 73); an oxide that is not given is not tested.

        Raises:
            ValueError: If a pressure is given or an oxide column is missing.
            TypeError: For an unknown option.
        """
        if pressure_kbar is not None:
            msg = f"{self.name} has no pressure term"
            raise ValueError(msg)
        if options:
            msg = f"unknown option(s) {sorted(options)}"
            raise TypeError(msg)
        w = np.asarray(resolve(h2o, data, data.index), dtype=float)
        t_c = (_eq13 if self.name == "Putirka2008Eq13" else _eq14)(data, w)
        w_all = np.broadcast_to(w, len(data))
        return self._result(
            data.index, t_c, None, extra_ok=_composition_ok(data, w_all)
        )


_REF = "Putirka 2008, Rev. Mineral. Geochem. 69, 61-120"
Putirka2008Eq13 = OlLiqCalibration(
    name="Putirka2008Eq13",
    method="Ol-Liq",
    reference=f"{_REF}, eq. 13 (p. 73); MgO of the liquid only",
    t_range_c=(729.0, 2000.0),
    p_range_kbar=None,
    kelvin_offset=0.0,
    uncertainty="+-71 C, R2 = 0.83 (pp. 73-74); Fig. 2 gives +-72 C, R2 = 0.84",
)
Putirka2008Eq14 = OlLiqCalibration(
    name="Putirka2008Eq14",
    method="Ol-Liq",
    reference=f"{_REF}, eq. 14 (p. 73); liquid composition and H2O",
    t_range_c=(729.0, 2000.0),
    p_range_kbar=None,
    kelvin_offset=0.0,
    uncertainty="51 C, R2 = 0.92 (pp. 73-74); Fig. 2 gives +-58 C, R2 = 0.90",
)

CALIBRATIONS = (Putirka2008Eq13, Putirka2008Eq14)
