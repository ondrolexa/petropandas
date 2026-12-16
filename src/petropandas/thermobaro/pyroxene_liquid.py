"""Clinopyroxene-liquid thermobarometers of Putirka (2008, Rev. Mineral. Geochem. 69, 61-120).

Inputs are one row per clinopyroxene-liquid pair: liquid cation fractions
(``liq_Si`` ... ``liq_K``, Table 1 of the paper) and clinopyroxene cations per 6
oxygens (``cpx_Si`` ... ``cpx_Cr``), see
[`compositions`][petropandas.thermobaro.pyroxene_liquid.compositions]. H2O of the
liquid is in wt%, pressure in kbar, temperature in °C. All calibrations are
offered under their equation number; the barometers need a temperature and the
thermometers a pressure, so
[`putirka_pt`][petropandas.thermobaro.pyroxene_liquid.putirka_pt] iterates a pair.
The clinopyroxene components (Jd, CaTs, CaTi, DiHd, EnFs) follow Table 3 of the paper.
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

LIQ_COLUMNS = (
    "liq_Si",
    "liq_Ti",
    "liq_Al",
    "liq_Fe",
    "liq_Mn",
    "liq_Mg",
    "liq_Ca",
    "liq_Na",
    "liq_K",
)
CPX_COLUMNS = (
    "cpx_Si",
    "cpx_Ti",
    "cpx_Al",
    "cpx_Fe",
    "cpx_Mg",
    "cpx_Ca",
    "cpx_Na",
    "cpx_Cr",
)

# molecular weights and cations per formula unit as used in Table 1 of the paper
_OXIDES = (
    ("SiO2", "Si", 60.08, 1),
    ("TiO2", "Ti", 79.9, 1),
    ("Al2O3", "Al", 101.96, 2),
    ("FeO", "Fe", 71.85, 1),
    ("MnO", "Mn", 70.94, 1),
    ("MgO", "Mg", 40.3, 1),
    ("CaO", "Ca", 56.08, 1),
    ("Na2O", "Na", 61.98, 2),
    ("K2O", "K", 94.2, 2),
    ("Cr2O3", "Cr", 152.0, 2),
)


def liquid_compositions(liq: pd.DataFrame) -> pd.DataFrame:
    """Liquid cation fractions from oxide wt% (anhydrous basis, Table 1 of Putirka 2008).

    The ten oxides SiO2, TiO2, Al2O3, FeO (total iron as FeO), MnO, MgO, CaO,
    Na2O, K2O and Cr2O3 are used; each is divided by its molecular weight per
    cation and the sum is 1. A missing oxide counts as zero.

    Args:
        liq: Liquid or whole-rock analyses, oxide columns in wt%.

    Returns:
        DataFrame with ``liq_Si`` ... ``liq_K`` (and ``liq_Cr``), indexed like ``liq``.
    """
    prop = {
        el: (
            liq[ox].to_numpy(dtype=float) / (mw / n)
            if ox in liq.columns
            else np.zeros(len(liq))
        )
        for ox, el, mw, n in _OXIDES
    }
    total = sum(prop.values())
    return pd.DataFrame(
        {f"liq_{el}": v / total for el, v in prop.items()}, index=liq.index
    )


def cpx_components(
    cpx: pd.DataFrame, mineral: Any | None = None, index: pd.Index | None = None
) -> pd.DataFrame:
    """The ``cpx_*`` cations (6 oxygens, total iron as Fe2+) of the clinopyroxene-liquid models.

    Args:
        cpx: Clinopyroxene analyses, oxide columns in wt%.
        mineral: `Mineral` to calculate with; default ``Cpx``.
        index: Index of the result; default that of ``cpx``.
    """
    mineral = mineral if mineral is not None else SPEC.minerals()["cpx"]
    c = cpx.mineral.formula(mineral).ions_raw

    def col(name: str) -> np.ndarray:
        return c[name].to_numpy(dtype=float) if name in c.columns else np.zeros(len(c))

    return pd.DataFrame(
        {
            "cpx_Si": col("Si{4+}"),
            "cpx_Ti": col("Ti{4+}"),
            "cpx_Al": col("Al{3+}"),
            "cpx_Fe": col("Fe{2+}") + col("Fe{3+}"),
            "cpx_Mg": col("Mg{2+}"),
            "cpx_Ca": col("Ca{2+}"),
            "cpx_Na": col("Na{+}"),
            "cpx_Cr": col("Cr{3+}"),
            "cpx_K": col("K{+}"),
        },
        index=cpx.index if index is None else index,
    )


@deprecated_builder("the phases by role, e.g. temperature(liq=..., cpx=...)")
def compositions(
    liq: pd.DataFrame,
    cpx: pd.DataFrame,
    minerals: Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    """Input table of the clinopyroxene-liquid models from oxide analyses (wt%).

    Deprecated, removed in 0.4.0: give the phases by role (``liq=..., cpx=...``) to the calibration or ``tb.solve_pt``.

    The liquid is converted with
    [`liquid_compositions`][petropandas.thermobaro.pyroxene_liquid.liquid_compositions];
    the clinopyroxene is normalised to the 6 oxygens of ``Cpx`` (``Formula.ions_raw``) and
    total iron is taken as Fe2+ (the component scheme of the paper takes Fe3+ from the
    charge balance itself).

    Args:
        liq: Liquid analyses, oxide columns in wt%; row ``i`` is paired with row ``i`` of ``cpx``.
        cpx: Clinopyroxene analyses, same length as ``liq``.
        minerals: Another `Mineral` for the role ``"cpx"``.

    Returns:
        DataFrame with the columns of ``LIQ_COLUMNS`` plus ``liq_Cr`` and ``CPX_COLUMNS`` plus ``cpx_K``,
        indexed like ``liq``.

    Raises:
        ValueError: If the frames differ in length.
    """
    if len(liq) != len(cpx):
        msg = "liq and cpx must have one row per pair"
        raise ValueError(msg)
    m = SPEC.minerals(minerals)
    out = liquid_compositions(liq)
    return pd.concat([out, cpx_components(cpx, m["cpx"], liq.index)], axis=1)


def _build(
    frames: dict[str, pd.DataFrame], minerals: Mapping[str, Any]
) -> pd.DataFrame:
    liq, cpx = frames.get("liq"), frames.get("cpx")
    if liq is not None and cpx is not None:
        return compositions.__wrapped__(liq, cpx, minerals)
    if liq is not None:
        return liquid_compositions(liq)
    return cpx_components(cpx, minerals["cpx"])


SPEC = MethodSpec(
    roles=(
        Role("liq", kind="melt", optional=True),
        Role("cpx", "Cpx", optional=True),
    ),
    build=_build,
)


def _arrays(data: pd.DataFrame, columns: tuple[str, ...]) -> dict[str, np.ndarray]:
    missing = [c for c in columns if c not in data.columns]
    if missing:
        msg = f"data lacks column(s) {missing}; give the phases by role (liq=..., cpx=...)"
        raise ValueError(msg)
    return {c: data[c].to_numpy(dtype=float) for c in columns}


def _components(data: pd.DataFrame) -> dict[str, np.ndarray]:
    """Clinopyroxene components of Table 3 (Jd, CaTs, CaTi, CrCaTs, DiHd, EnFs) and Al(IV), Al(VI)."""
    c = _arrays(data, CPX_COLUMNS)
    al_iv = 2.0 - c["cpx_Si"]
    al_vi = c["cpx_Al"] - al_iv
    jd = np.minimum(c["cpx_Na"], al_vi)
    cats = np.maximum(al_vi - jd, 0.0)
    cati = (al_iv - cats) / 2.0
    crcats = c["cpx_Cr"] / 2.0
    dihd = c["cpx_Ca"] - cats - cati - crcats
    ensfs = (c["cpx_Fe"] + c["cpx_Mg"] - dihd) / 2.0
    return {
        "alIV": al_iv,
        "alVI": al_vi,
        "jd": jd,
        "cats": cats,
        "cati": cati,
        "crcats": crcats,
        "dihd": dihd,
        "ensfs": ensfs,
    }


def _mg_number(liq: dict[str, np.ndarray]) -> np.ndarray:
    return liq["liq_Mg"] / (liq["liq_Mg"] + liq["liq_Fe"])


def _jd_term(cp: dict[str, np.ndarray], liq: dict[str, np.ndarray]) -> np.ndarray:
    return cp["jd"] / (liq["liq_Na"] * liq["liq_Al"] * liq["liq_Si"] ** 2)


def _p30(L: dict, C: dict, cp: dict, t_k: np.ndarray, h2o: np.ndarray) -> np.ndarray:
    return (
        -48.7
        + 271 * t_k / 1e4
        + 32 * t_k / 1e4 * np.log(_jd_term(cp, L))
        - 8.2 * np.log(L["liq_Fe"])
        + 4.6 * np.log(L["liq_Mg"])
        - 0.96 * np.log(L["liq_K"])
        - 2.2 * np.log(cp["dihd"])
        - 31 * _mg_number(L)
        + 56 * (L["liq_Na"] + L["liq_K"])
        + 0.76 * h2o
    )


def _p31(L: dict, C: dict, cp: dict, t_k: np.ndarray, h2o: np.ndarray) -> np.ndarray:
    x_al = cp["alIV"] + cp["alVI"]
    return (
        -40.73
        + 358 * t_k / 1e4
        + 21.69 * t_k / 1e4 * np.log(_jd_term(cp, L))
        - 105.7 * L["liq_Ca"]
        - 165.5 * (L["liq_Na"] + L["liq_K"]) ** 2
        - 50.15 * L["liq_Si"] * (L["liq_Fe"] + L["liq_Mg"])
        - 3.178 * np.log(cp["dihd"])
        - 2.205 * np.log(cp["ensfs"])
        + 0.864 * np.log(x_al)
        + 0.3962 * h2o
    )


def _p32a(L: dict, C: dict, cp: dict, t_k: np.ndarray, h2o: np.ndarray) -> np.ndarray:
    return (
        3205
        + 0.384 * t_k
        - 518 * np.log(t_k)
        - 5.62 * C["cpx_Mg"]
        + 83.2 * C["cpx_Na"]
        + 68.2 * cp["dihd"]
        + 2.52 * np.log(cp["alVI"])
        - 51.1 * cp["dihd"] ** 2
        + 34.8 * cp["ensfs"] ** 2
    )


def _t33(L: dict, C: dict, cp: dict, p: np.ndarray, h2o: np.ndarray) -> np.ndarray:
    fm = L["liq_Fe"] + L["liq_Mg"]
    ln_k = np.log(
        cp["jd"] * L["liq_Ca"] * fm / (cp["dihd"] * L["liq_Na"] * L["liq_Al"])
    )
    return 1e4 / (
        7.53
        - 0.14 * ln_k
        + 0.07 * h2o
        - 14.9 * (L["liq_Ca"] * L["liq_Si"])
        - 0.08 * np.log(L["liq_Ti"])
        - 3.62 * (L["liq_Na"] + L["liq_K"])
        - 1.1 * _mg_number(L)
        - 0.18 * np.log(cp["ensfs"])
        - 0.027 * p
    )


def _t34(L: dict, C: dict, cp: dict, p: np.ndarray, h2o: np.ndarray) -> np.ndarray:
    return 1e4 / (
        6.39
        + 0.076 * h2o
        - 5.55 * (L["liq_Ca"] * L["liq_Si"])
        - 0.386 * np.log(L["liq_Mg"])
        - 0.046 * p
        + 2.2e-4 * p**2
    )


def _t32d(L: dict, C: dict, cp: dict, p: np.ndarray, h2o: np.ndarray) -> np.ndarray:
    k = C.get("cpx_K", np.zeros_like(p))
    a_en = (1 - C["cpx_Ca"] - C["cpx_Na"] - k) * (
        1 - 0.5 * (C["cpx_Al"] + C["cpx_Cr"] + C["cpx_Na"] + k)
    )
    return (93100 + 544 * p) / (
        61.1
        + 36.6 * C["cpx_Ti"]
        + 10.9 * C["cpx_Fe"]
        - 0.95 * (C["cpx_Al"] + C["cpx_Cr"] - C["cpx_Na"] - k)
        + 0.395 * np.log(a_en) ** 2
    )


@dataclass(frozen=True)
class CpxLiqCalibration(Calibration):
    """One equation of Putirka (2008): a thermometer (``kind="T"``, needs pressure) or a barometer (``kind="P"``, needs temperature).

    ``needs_liquid`` is False for the clinopyroxene-only equations (32a, 32d) and ``needs_cpx`` is False
    for the liquid-only equation 34.
    """

    kind: str = "T"
    needs_liquid: bool = True
    needs_cpx: bool = True
    options: ClassVar[tuple[str, ...]] = ()
    spec: ClassVar[MethodSpec | None] = SPEC

    @property
    def solves_for(self) -> str:  # type: ignore[override]
        return self.kind

    @property
    def roles_needed(self) -> tuple[str, ...]:
        return (
            *(("liq",) if self.needs_liquid else ()),
            *(("cpx",) if self.needs_cpx else ()),
        )

    @property
    def accepts_pressure(self) -> bool:
        return self.kind == "T"

    @property
    def needs_pressure(self) -> bool:
        return self.kind == "T"

    def _prepare(
        self, data: pd.DataFrame, h2o: Values
    ) -> tuple[dict, dict, dict, np.ndarray]:
        liq_cols = LIQ_COLUMNS if self.needs_liquid else ()
        liq = _arrays(data, liq_cols)
        cpx = _arrays(data, CPX_COLUMNS) if self.needs_cpx else {}
        if self.needs_cpx and "cpx_K" in data.columns:
            cpx["cpx_K"] = np.nan_to_num(data["cpx_K"].to_numpy(dtype=float))
        w = np.asarray(resolve(h2o, data, data.index), dtype=float)
        cp = _components(data) if self.needs_cpx else {}
        return liq, cpx, cp, np.nan_to_num(w)

    def temperature(  # type: ignore[override]
        self,
        data: pd.DataFrame,
        *,
        pressure_kbar: Values = None,
        h2o: Values = 0.0,
        **options: Any,
    ) -> pd.DataFrame:
        """Temperature in °C of clinopyroxene-liquid pairs at ``pressure_kbar``.

        Args:
            data: Table with the columns of [`compositions`][petropandas.thermobaro.pyroxene_liquid.compositions].
            pressure_kbar: Pressure in kbar: scalar, array-like, Series or a column name of ``data``. Required.
            h2o: H2O of the liquid in wt% (0 for anhydrous liquids); equations 32d does not use it.
            **options: None.

        Returns:
            DataFrame with ``T_C``, ``P_kbar`` and ``in_range`` (the pressure range of the calibration);
            ``attrs`` holds the calibration metadata.

        Raises:
            ValueError: If this is a barometer, a column is missing, or pressure is absent.
            TypeError: For an unknown option.
        """
        if self.kind != "T":
            msg = f"{self.name} solves for pressure; use pressure(data, temperature_c=...) or putirka_pt()"
            raise ValueError(msg)
        if options:
            msg = f"unknown option(s) {sorted(options)}"
            raise TypeError(msg)
        if pressure_kbar is None:
            msg = f"{self.name} needs pressure_kbar"
            raise ValueError(msg)
        liq, cpx, cp, w = self._prepare(data, h2o)
        p = np.asarray(resolve(pressure_kbar, data, data.index), dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            t_k = _EQUATIONS[self.name](liq, cpx, cp, p, w)
        return self._result(data.index, t_k - self.kelvin_offset, p)

    def pressure(  # type: ignore[override]
        self,
        data: pd.DataFrame,
        *,
        temperature_c: Values = None,
        h2o: Values = 0.0,
    ) -> pd.DataFrame:
        """Pressure in kbar of clinopyroxene-liquid pairs at ``temperature_c`` (°C).

        Args:
            data: Table with the columns of [`compositions`][petropandas.thermobaro.pyroxene_liquid.compositions].
            temperature_c: Temperature in °C: scalar, array-like, Series or a column name of ``data``. Required.
            h2o: H2O of the liquid in wt% (not used by equation 32a).

        Returns:
            DataFrame with ``P_kbar``, ``T_C`` and ``in_range`` (the pressure range of the calibration);
            ``attrs`` holds the calibration metadata.

        Raises:
            ValueError: If this is a thermometer, a column is missing, or the temperature is absent.
        """
        if self.kind != "P":
            msg = f"{self.name} solves for temperature; use temperature(data, pressure_kbar=...)"
            raise ValueError(msg)
        if temperature_c is None:
            msg = f"{self.name} needs temperature_c"
            raise ValueError(msg)
        liq, cpx, cp, w = self._prepare(data, h2o)
        t_c = np.asarray(resolve(temperature_c, data, data.index), dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            p = _EQUATIONS[self.name](liq, cpx, cp, t_c + self.kelvin_offset, w)
        lo, hi = self.p_range_kbar if self.p_range_kbar else (-np.inf, np.inf)
        out = pd.DataFrame(
            {"P_kbar": p, "T_C": t_c, "in_range": (p >= lo) & (p <= hi)},
            index=data.index,
        )
        out.attrs.update(
            calibration=self.name,
            reference=self.reference,
            uncertainty=self.uncertainty,
        )
        return out


_EQUATIONS = {
    "Putirka2008Eq30": _p30,
    "Putirka2008Eq31": _p31,
    "Putirka2008Eq32a": _p32a,
    "Putirka2008Eq32d": _t32d,
    "Putirka2008Eq33": _t33,
    "Putirka2008Eq34": _t34,
}

_REF = "Putirka 2008, Rev. Mineral. Geochem. 69, 61-120"
_NONE = (-np.inf, np.inf)

Putirka2008Eq30 = CpxLiqCalibration(
    name="Putirka2008Eq30",
    method="Cpx-Liq-P",
    reference=f"{_REF}, eq. 30 (p. 91)",
    t_range_c=_NONE,
    uncertainty="+-1.6 kbar calibration (n = 117), +-3.6 kbar all P < 40 kbar (n = 1066) (Fig. 9c, p. 92)",
    kind="P",
)
Putirka2008Eq31 = CpxLiqCalibration(
    name="Putirka2008Eq31",
    method="Cpx-Liq-P",
    reference=f"{_REF}, eq. 31 (p. 91)",
    t_range_c=_NONE,
    p_range_kbar=(0.0, 40.0),
    uncertainty="+-2.9 kbar, n = 1176 (Fig. 9d, p. 92); calibrated without experiments above 40 kbar and at 1 atm (except Grove and Juster 1989)",
    kind="P",
)
Putirka2008Eq32a = CpxLiqCalibration(
    name="Putirka2008Eq32a",
    method="Cpx-Liq-P",
    reference=f"{_REF}, eq. 32a (p. 91); clinopyroxene composition only",
    t_range_c=_NONE,
    p_range_kbar=(0.001, 80.0),
    uncertainty="+-3.1 kbar, anhydrous, n = 854 (Fig. 9g, p. 93)",
    kind="P",
    needs_liquid=False,
)
Putirka2008Eq32d = CpxLiqCalibration(
    name="Putirka2008Eq32d",
    method="Cpx-Liq",
    reference=f"{_REF}, eq. 32d (p. 94); clinopyroxene composition only, after Nimis and Taylor 2000",
    t_range_c=_NONE,
    uncertainty="+-58 C anhydrous (n = 910), +-87 C hydrous (n = 314) (Fig. 9f, p. 93)",
    needs_liquid=False,
)
Putirka2008Eq33 = CpxLiqCalibration(
    name="Putirka2008Eq33",
    method="Cpx-Liq",
    reference=f"{_REF}, eq. 33 (p. 94)",
    t_range_c=_NONE,
    p_range_kbar=(0.0, 70.0),
    uncertainty="+-45 C, all P < 70 kbar, n = 1174 (Fig. 9a, p. 92); the text gives +-52-60 C for earlier Jd-DiHd exchange thermometers and 10-20 C better for global calibrations (p. 94)",
)
Putirka2008Eq34 = CpxLiqCalibration(
    name="Putirka2008Eq34",
    method="Cpx-Liq",
    reference=f"{_REF}, eq. 34 (p. 94); liquid composition only: temperature of clinopyroxene saturation",
    t_range_c=_NONE,
    p_range_kbar=(0.0, 70.0),
    uncertainty="+-45 C, all P < 70 kbar, n = 1186 (Fig. 9b, p. 92)",
    needs_cpx=False,
)

CALIBRATIONS = (
    Putirka2008Eq30,
    Putirka2008Eq31,
    Putirka2008Eq32a,
    Putirka2008Eq32d,
    Putirka2008Eq33,
    Putirka2008Eq34,
)


def putirka_pt(
    data: pd.DataFrame,
    barometer: CpxLiqCalibration = Putirka2008Eq31,
    thermometer: CpxLiqCalibration = Putirka2008Eq33,
    *,
    h2o: Values = 0.0,
    tol: float = 1e-6,
    max_iter: int = 200,
) -> pd.DataFrame:
    """Pressure and temperature of clinopyroxene-liquid pairs from a barometer and a thermometer solved together.

    Starts at 1200 °C and iterates the barometer at the current temperature and the thermometer at the
    current pressure until both change by less than ``tol`` (kbar, °C).

    Args:
        data: Table with the columns of [`compositions`][petropandas.thermobaro.pyroxene_liquid.compositions].
        barometer: A calibration with ``kind="P"`` (default equation 31).
        thermometer: A calibration with ``kind="T"`` (default equation 33).
        h2o: H2O of the liquid in wt%.
        tol: Convergence tolerance.
        max_iter: Maximum number of iterations.

    Returns:
        DataFrame with ``T_C``, ``P_kbar``, ``converged`` and ``in_range`` (both calibrations); NaN where
        the iteration does not converge or ends at a non-positive pressure.
    """
    from petropandas.thermobaro._base import deprecated

    deprecated("putirka_pt", "solve_pt(thermometer, barometer, liq=..., cpx=...)")
    from petropandas.thermobaro._solve import masked, solve_pt

    res = solve_pt(
        thermometer,
        barometer,
        data,
        thermometer_options={"h2o": h2o},
        barometer_options={"h2o": h2o},
        t0_c=1200.0,
        tol=tol,
        max_iter=max_iter,
    )
    return masked(res)
