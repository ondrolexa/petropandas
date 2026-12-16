"""Feldspar-liquid thermometers of Putirka (2008, Rev. Mineral. Geochem. 69, 61-120, eqs. 23, 24a, 24b and 26).

Inputs are one row per feldspar-liquid pair: liquid cation fractions (``liq_Si`` ... ``liq_K``, Table 1 of the paper, built by
[`liquid_compositions`][petropandas.thermobaro.pyroxene_liquid.liquid_compositions]) and the mole fractions of the feldspar
(``pl_An`` and ``pl_Ab`` of plagioclase, ``afs_Ab`` of alkali feldspar, cation fractions as printed, i.e. ``Ca/(Ca+Na+K)`` and ``Na/(Ca+Na+K)``).
The H2O of the liquid is in wt%, pressure in kbar, temperature in °C. The equations are written ``10^4/T`` with T in kelvin.

Equation 25a (barometer) and 25b (hygrometer) and the two-feldspar equations 27a and 27b are not offered: the Table 7
example reproduces 25a only at a pressure it does not print (3.89 against 4.03 kbar at the pressure the paper implies) and 25b not at all.
Equation 24c is not offered either (812 against 815 C).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from petropandas.thermobaro._base import Calibration, MethodSpec, Role, Values, resolve

LIQ_COLUMNS = (
    "liq_Si",
    "liq_Al",
    "liq_Ca",
    "liq_Na",
    "liq_K",
)
PL_COLUMNS = ("pl_An", "pl_Ab")
AFS_COLUMNS = ("afs_Ab",)


def _arrays(data: pd.DataFrame, columns: tuple[str, ...]) -> dict[str, np.ndarray]:
    missing = [c for c in columns if c not in data.columns]
    if missing:
        msg = f"data lacks column(s) {missing}; build the liquid with liquid_compositions()"
        raise ValueError(msg)
    return {c: data[c].to_numpy(dtype=float) for c in columns}


def _pl_term(an: np.ndarray, c: dict[str, np.ndarray]) -> np.ndarray:
    return np.log(an / (c["liq_Ca"] * c["liq_Al"] ** 2 * c["liq_Si"] ** 2))


def _eq23(c: dict, f: dict, p: np.ndarray, h2o: np.ndarray) -> np.ndarray:
    return 1e4 / (
        6.12
        + 0.257 * _pl_term(f["pl_An"], c)
        - 3.166 * c["liq_Ca"]
        - 3.137 * c["liq_Al"] / (c["liq_Al"] + c["liq_Si"])
        + 1.216 * f["pl_Ab"] ** 2
        - 2.475e-2 * p
        + 0.2166 * h2o
    )


def _eq24a(c: dict, f: dict, p: np.ndarray, h2o: np.ndarray) -> np.ndarray:
    return 1e4 / (
        6.4706
        + 0.3128 * _pl_term(f["pl_An"], c)
        - 8.103 * c["liq_Si"]
        + 4.872 * c["liq_K"]
        + 1.5346 * f["pl_Ab"] ** 2
        + 8.661 * c["liq_Si"] ** 2
        - 3.341e-2 * p
        + 0.18047 * h2o
    )


def _eq24b(c: dict, f: dict, p: np.ndarray, h2o: np.ndarray) -> np.ndarray:
    return 1e4 / (
        17.3
        - 1.03 * np.log(f["afs_Ab"] / (c["liq_Na"] * c["liq_Al"] * c["liq_Si"] ** 3))
        - 200.0 * c["liq_Ca"]
        - 2.42 * c["liq_Na"]
        - 29.8 * c["liq_K"]
        + 13500.0 * (c["liq_Ca"] - 0.0037) ** 2
        - 550.0 * (c["liq_K"] - 0.056) * (c["liq_Na"] - 0.089)
        - 0.078 * p
    )


def _eq26(c: dict, f: dict, p: np.ndarray, h2o: np.ndarray) -> np.ndarray:
    return 1e4 / (
        10.86
        - 9.7654 * c["liq_Si"]
        + 4.241 * c["liq_Ca"]
        - 55.56 * c["liq_Ca"] * c["liq_Al"]
        + 37.5 * c["liq_K"] * c["liq_Al"]
        + 11.206 * c["liq_Si"] ** 3
        - 3.151e-2 * p
        + 0.1709 * h2o
    )


_EQUATIONS = {
    "Putirka2008Eq23": (_eq23, PL_COLUMNS),
    "Putirka2008Eq24a": (_eq24a, PL_COLUMNS),
    "Putirka2008Eq24b": (_eq24b, AFS_COLUMNS),
    "Putirka2008Eq26": (_eq26, ()),
}


def _fraction_columns(
    frame: pd.DataFrame, mineral: Any, names: dict[str, str]
) -> dict[str, pd.Series]:
    ems = frame.mineral.formula(mineral).end_members() / 100.0
    return {col: ems[em] for col, em in names.items()}


def _build(
    frames: dict[str, pd.DataFrame], minerals: dict[str, Any], role: str
) -> pd.DataFrame:
    from petropandas.thermobaro.pyroxene_liquid import liquid_compositions

    liq = liquid_compositions(frames["liq"])
    if role not in frames:
        return liq
    names = {"pl": {"pl_An": "An", "pl_Ab": "Ab"}, "afs": {"afs_Ab": "Ab"}}[role]
    cols = _fraction_columns(frames[role], minerals[role], names)
    return pd.concat([liq, pd.DataFrame(cols, index=liq.index)], axis=1)


PL_SPEC = MethodSpec(
    roles=(Role("liq", kind="melt"), Role("pl", "Pl", optional=True)),
    build=lambda frames, minerals: _build(frames, minerals, "pl"),
)
AFS_SPEC = MethodSpec(
    roles=(Role("liq", kind="melt"), Role("afs", "Kfs")),
    build=lambda frames, minerals: _build(frames, minerals, "afs"),
)


@dataclass(frozen=True)
class FspLiqCalibration(Calibration):
    """One feldspar-liquid thermometer of Putirka (2008); needs pressure and the H2O of the liquid."""

    options: ClassVar[tuple[str, ...]] = ()

    @property
    def spec(self) -> MethodSpec:  # type: ignore[override]
        return AFS_SPEC if self.method == "Afs-Liq" else PL_SPEC

    @property
    def roles_needed(self) -> tuple[str, ...]:
        fn_cols = _EQUATIONS[self.name][1]
        return (
            "liq",
            *(("afs",) if "afs_Ab" in fn_cols else ("pl",) if fn_cols else ()),
        )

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
        h2o: Values = 0.0,
        **options: Any,
    ) -> pd.DataFrame:
        """Temperature in °C of feldspar-liquid pairs at ``pressure_kbar``.

        Args:
            data: Table with ``liq_*`` cation fractions and the feldspar columns the equation needs
                (``pl_An``, ``pl_Ab`` for 23 and 24a, ``afs_Ab`` for 24b, none for 26).
            pressure_kbar: Pressure in kbar: scalar, array-like, Series or a column name of ``data``. Required.
            h2o: H2O of the liquid in wt% (not used by equation 24b).
            **options: None.

        Returns:
            DataFrame with ``T_C``, ``P_kbar`` and ``in_range``; ``attrs`` holds the calibration metadata.

        Raises:
            ValueError: If a column is missing or pressure is absent.
            TypeError: For an unknown option.
        """
        if options:
            msg = f"unknown option(s) {sorted(options)}"
            raise TypeError(msg)
        if pressure_kbar is None:
            msg = f"{self.name} needs pressure_kbar"
            raise ValueError(msg)
        fn, fsp_cols = _EQUATIONS[self.name]
        c = _arrays(data, LIQ_COLUMNS)
        f = _arrays(data, fsp_cols)
        p = np.asarray(resolve(pressure_kbar, data, data.index), dtype=float)
        w = np.asarray(resolve(h2o, data, data.index), dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            t_c = fn(c, f, p, w) - self.kelvin_offset
        return self._result(data.index, t_c, p)


_REF = "Putirka 2008, Rev. Mineral. Geochem. 69, 61-120"
_NONE = (-np.inf, np.inf)

Putirka2008Eq23 = FspLiqCalibration(
    name="Putirka2008Eq23",
    method="Pl-Liq",
    reference=f"{_REF}, eq. 23 (p. 79); plagioclase-liquid, hydrous",
    t_range_c=_NONE,
    uncertainty="+-43 C, R2 = 0.90, n = 1203 (Fig. 5a, p. 80)",
)
Putirka2008Eq24a = FspLiqCalibration(
    name="Putirka2008Eq24a",
    method="Pl-Liq",
    reference=f"{_REF}, eq. 24a (p. 79); plagioclase-liquid, hydrous",
    t_range_c=_NONE,
    uncertainty="+-36 C, R2 = 0.93, n = 1186 (Fig. 5b, p. 80)",
)
Putirka2008Eq26 = FspLiqCalibration(
    name="Putirka2008Eq26",
    method="Pl-Liq",
    reference=f"{_REF}, eq. 26 (p. 83); plagioclase saturation, liquid composition only",
    t_range_c=_NONE,
    uncertainty="+-37 C, R2 = 0.92, n = 1190 (Fig. 5d, p. 80); the text gives +-48 C for the LEPR set with the 2005 model (p. 83)",
)
Putirka2008Eq24b = FspLiqCalibration(
    name="Putirka2008Eq24b",
    method="Afs-Liq",
    reference=f"{_REF}, eq. 24b (p. 79); alkali feldspar-liquid, T < 1050 C",
    t_range_c=(-np.inf, 1050.0),
    uncertainty="+-23 C (p. 80)",
)

CALIBRATIONS = (Putirka2008Eq23, Putirka2008Eq24a, Putirka2008Eq26, Putirka2008Eq24b)
