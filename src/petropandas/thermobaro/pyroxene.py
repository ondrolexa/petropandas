"""Two-pyroxene, Ca-in-orthopyroxene, Na orthopyroxene-clinopyroxene thermometers and the Al-in-orthopyroxene barometer.

All equations are from Brey and Köhler (1990, J. Petrology 31, 1353-1378, Part II): the two-pyroxene
thermometers of eqs. 4, 5, 6 and 9 (``T_BKN``), Ca-in-opx (eq. 10), Na in opx and cpx (eq. 11) and
the Al-in-opx barometer ``P_BKN`` of Table 3 (garnet lherzolite, orthopyroxene with garnet). Two older
calibrations share the method and the input table: the two-pyroxene thermometers of Wood and Banno (1973, eq. 27,
Contrib. Mineral. Petrol. 42, 109-124) and Wells (1977, eq. 5, Contrib. Mineral. Petrol. 62, 129-139), both on the ideal
two-site enstatite activity of Wood and Banno, and the Wood and Banno (1973) garnet-orthopyroxene barometer (eq. 17).
Inputs are one row per sample: cations per formula unit of orthopyroxene and clinopyroxene (6 oxygens)
and of garnet (12 oxygens) in the columns of
[`compositions`][petropandas.thermobaro.pyroxene.compositions]. Pressure is in kbar, temperature in °C.

No temperature range of the Brey and Köhler fits is printed, so only pressure is flagged. The paper analyses all Fe as FeO in its worked example (Appendix, p. 1378); ``compositions`` does the
same by default. The Wood and Banno (1973) activity is "idealized", not a thermodynamic activity; the
two-pyroxene calibrations take it from the ``opx_aEn`` and ``cpx_aEn`` columns, which can also be filled directly
with the activities printed in a paper.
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
from petropandas.thermobaro.pyroxene_sites import mg_on_m1_exchange

OPX_COLUMNS = ("opx_Ca", "opx_Na", "opx_Fe", "opx_Mg")
CPX_COLUMNS = ("cpx_Ca", "cpx_Na", "cpx_Fe", "cpx_Mg")
OPX_BAROMETER_COLUMNS = ("opx_Al", "opx_Cr", "opx_Fe3", "opx_Ti", "opx_Mn")
GRT_COLUMNS = ("grt_Ca", "grt_Fe", "grt_Mg", "grt_Mn", "grt_Al", "grt_Cr")
#: Wood and Banno (1973): tetrahedral Al of orthopyroxene and the ideal two-site activity of Mg2Si2O6 in each pyroxene.
WB_COLUMNS = ("opx_AlIV", "opx_aEn", "cpx_aEn")
COLUMNS = (
    *OPX_COLUMNS,
    *OPX_BAROMETER_COLUMNS,
    *CPX_COLUMNS,
    *GRT_COLUMNS,
    *WB_COLUMNS,
)

_R = 8.3143  # J/(K mol), Brey and Kohler 1990 Table 3
_R_CAL = 1.987  # cal/(K mol), Wood and Banno 1973 do not print R (assumption)
_CC_BAR_PER_CAL = 41.84  # cc bar per cal (standard conversion, not printed)


@deprecated_builder("the phases by role, e.g. temperature(opx=..., cpx=...)")
def compositions(
    opx: pd.DataFrame,
    cpx: pd.DataFrame | None,
    grt: pd.DataFrame | None = None,
    fe: str = "total",
    minerals: Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    """Input table of the Brey and Köhler (1990) geothermobarometers from oxide analyses (wt%).

    Deprecated, removed in 0.4.0: give the phases by role (``opx=..., cpx=...``) to the calibration or ``tb.solve_pt``.

    Orthopyroxene and clinopyroxene are calculated on 6 oxygens and garnet on 12 oxygens through
    `Mineral.formula` (``Formula.apfu()`` of ``Opx``, ``Cpx`` and ``Grt``, or the `Mineral` instances of ``minerals``).
    Rows are paired by position.

    Args:
        opx: Orthopyroxene analyses, oxide columns in wt%.
        cpx: Clinopyroxene analyses, same length as ``opx``; ``None`` (columns NaN) for the barometers that
            do not use it.
        grt: Garnet analyses, same length, or ``None`` for the thermometers only.
        fe: ``"total"`` takes all Fe as Fe2+ and ``opx_Fe3 = 0`` (the worked example of the paper, and what
            it recommends for microprobe analyses; Wood and Banno 1973 do the same), ``"fe2"`` takes Fe2+ of the
            Droop split and puts the Fe3+ of orthopyroxene into ``opx_Fe3`` and onto M1 in the enstatite activity.
        minerals: Other `Mineral` instances for the roles ``"opx"``, ``"cpx"`` and ``"grt"``.

    Returns:
        DataFrame with the columns of ``COLUMNS`` (garnet columns NaN without ``grt``). ``opx_AlIV`` is
        ``2 - Si`` of orthopyroxene, ``opx_aEn`` and ``cpx_aEn`` the Wood and Banno (1973) ideal two-site
        activities ``X_Mg(M1) X_Mg(M2)`` of Mg2Si2O6 (Al on M1 is Al(VI) = Al - (2 - Si)).

    Raises:
        ValueError: If the frames differ in length or ``fe`` is not recognised.
    """
    if fe not in ("total", "fe2"):
        msg = "fe must be 'total' or 'fe2'"
        raise ValueError(msg)
    if (cpx is not None and len(opx) != len(cpx)) or (
        grt is not None and len(grt) != len(opx)
    ):
        msg = "opx, cpx and grt must have one row per sample"
        raise ValueError(msg)
    m = SPEC.minerals(minerals)
    o = opx.mineral.formula(m["opx"]).apfu()
    c = cpx.mineral.formula(m["cpx"]).apfu() if cpx is not None else None
    n = len(opx)

    def col(df: pd.DataFrame | None, name: str) -> np.ndarray:
        if df is None or name not in df.columns:
            return np.full(n, np.nan) if df is None else np.zeros(n)
        return df[name].to_numpy(dtype=float)

    def iron(df: pd.DataFrame) -> np.ndarray:
        return col(df, "Fe{2+}") + (col(df, "Fe{3+}") if fe == "total" else 0.0)

    g = grt.mineral.formula(m["grt"]).apfu() if grt is not None else None

    def al_iv(df: pd.DataFrame) -> np.ndarray:
        return np.clip(2.0 - col(df, "Si{4+}"), 0.0, None)

    def a_en(df: pd.DataFrame) -> np.ndarray:
        """Wood and Banno (1973) eqs. 24-25: Ca, Na, Mn block M2; Al(VI), Cr, Ti, Fe3+ block M1; Fe2+/Mg random."""
        al_vi = np.clip(col(df, "Al{3+}") - al_iv(df), 0.0, None)
        fe3 = np.zeros(n) if fe == "total" else col(df, "Fe{3+}")
        pool2 = 1.0 - col(df, "Ca{2+}") - col(df, "Na{+}") - col(df, "Mn{2+}")
        pool1 = 1.0 - al_vi - col(df, "Cr{3+}") - col(df, "Ti{4+}") - fe3
        mg = col(df, "Mg{2+}")
        return pool1 * pool2 * (mg / (mg + iron(df))) ** 2

    out = {
        "opx_Ca": col(o, "Ca{2+}"),
        "opx_Na": col(o, "Na{+}"),
        "opx_Fe": iron(o),
        "opx_Mg": col(o, "Mg{2+}"),
        "opx_Al": col(o, "Al{3+}"),
        "opx_Cr": col(o, "Cr{3+}"),
        "opx_Fe3": np.zeros(n) if fe == "total" else col(o, "Fe{3+}"),
        "opx_Ti": col(o, "Ti{4+}"),
        "opx_Mn": col(o, "Mn{2+}"),
        "cpx_Ca": col(c, "Ca{2+}"),
        "cpx_Na": col(c, "Na{+}"),
        "cpx_Fe": iron(c),
        "cpx_Mg": col(c, "Mg{2+}"),
        "grt_Ca": col(g, "Ca{2+}"),
        "grt_Fe": iron(g) if g is not None else np.full(n, np.nan),
        "grt_Mg": col(g, "Mg{2+}"),
        "grt_Mn": col(g, "Mn{2+}"),
        "grt_Al": col(g, "Al{3+}"),
        "grt_Cr": col(g, "Cr{3+}"),
        "opx_AlIV": al_iv(o),
        "opx_aEn": a_en(o),
        "cpx_aEn": a_en(c),
    }
    return pd.DataFrame(out, index=opx.index)[list(COLUMNS)]


SPEC = MethodSpec(
    roles=(
        Role("opx", "Opx"),
        Role("cpx", "Cpx", optional=True),
        Role("grt", "Grt", optional=True),
    ),
    build=lambda frames, minerals, fe="total": compositions.__wrapped__(
        frames["opx"], frames.get("cpx"), frames.get("grt"), fe=fe, minerals=minerals
    ),
    options=("fe",),
)


def _check(data: pd.DataFrame, columns: tuple[str, ...]) -> None:
    missing = [c for c in columns if c not in data.columns]
    if missing:
        msg = f"data lacks column(s) {missing}; give the phases by role (opx=..., cpx=...)"
        raise ValueError(msg)


def _arr(data: pd.DataFrame, name: str) -> np.ndarray:
    return data[name].to_numpy(dtype=float)


def _kd_star(data: pd.DataFrame) -> np.ndarray:
    """Eqs. 7-8: ``Ca* = Ca(M2)/(1 - Na(M2))``, ``K_D* = (1 - Ca*)cpx / (1 - Ca*)opx``; Ca and Na lie on M2."""
    ca_c = _arr(data, "cpx_Ca") / (1.0 - _arr(data, "cpx_Na"))
    ca_o = _arr(data, "opx_Ca") / (1.0 - _arr(data, "opx_Na"))
    return (1.0 - ca_c) / (1.0 - ca_o)


def _x_fe(data: pd.DataFrame, phase: str) -> np.ndarray:
    fe, mg = _arr(data, f"{phase}_Fe"), _arr(data, f"{phase}_Mg")
    return fe / (fe + mg)


@dataclass(frozen=True)
class PxCalibration(Calibration):
    """Base of the pyroxene thermometers; ``temperature`` takes a table of samples, not a content."""

    options: ClassVar[tuple[str, ...]] = ()
    columns: ClassVar[tuple[str, ...]] = (*OPX_COLUMNS, *CPX_COLUMNS)
    spec: ClassVar[MethodSpec | None] = SPEC

    @property
    def roles_needed(self) -> tuple[str, ...]:
        return ("opx", "cpx")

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
        """Temperature in °C of pyroxene pairs.

        Args:
            data: Table with the columns of [`compositions`][petropandas.thermobaro.pyroxene.compositions].
            pressure_kbar: Pressure in kbar: scalar, array-like, Series or a column name of ``data``. Required.
            **options: Calibration options (see ``options``).

        Returns:
            DataFrame with ``T_C``, ``P_kbar`` and ``in_range`` (pressure and temperature range of the paper
            where it prints one); ``attrs`` holds the calibration metadata.

        Raises:
            ValueError: If a column is missing or pressure is absent.
            TypeError: For an unknown option.
        """
        _check(data, self.columns)
        unknown = set(options) - set(self.options)
        if unknown:
            msg = f"{self.name} has no option(s) {sorted(unknown)}"
            raise TypeError(msg)
        if pressure_kbar is None:
            msg = f"{self.name} needs pressure_kbar"
            raise ValueError(msg)
        index = data.index
        p = np.asarray(resolve(pressure_kbar, data, index), dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            t_k = self._temperature_k(data, p)
        return self._result(index, t_k - self.kelvin_offset, p)

    def _temperature_k(self, data: pd.DataFrame, p_kbar: np.ndarray) -> np.ndarray:
        raise NotImplementedError


@dataclass(frozen=True)
class _TwoPyroxene(PxCalibration):
    """``T(K) = (a + (b + c X_Fe^cpx) P) / (d + (ln K_D*)^2 + e X_Fe^opx)``; eqs. 4, 5, 6, 9.

    CMS eq. 4 uses ``K_D`` and CMAS eq. 5 uses ``K_D`` too; the natural-system equations 6 and 9 use ``K_D*``
    (Ca on M2 over ``1 - Na(M2)``). In the CMS and CMAS systems Na is absent, so ``K_D* = K_D``.
    """

    a: float = 0.0
    b: float = 0.0
    c: float = 0.0
    d: float = 0.0
    e: float = 0.0

    def _temperature_k(self, data: pd.DataFrame, p_kbar: np.ndarray) -> np.ndarray:
        ln_kd = np.log(_kd_star(data))
        num = self.a + (self.b + self.c * _x_fe(data, "cpx")) * p_kbar
        den = self.d + ln_kd**2 + self.e * _x_fe(data, "opx")
        return num / den


@dataclass(frozen=True)
class _CaInOpx(PxCalibration):
    """Eq. 10: ``T(K) = (6425 + 26.4 P(kb)) / (-ln Ca^opx + 1.843)``; Ca per formula unit (six oxygens, assumed)."""

    columns: ClassVar[tuple[str, ...]] = ("opx_Ca",)

    def _temperature_k(self, data: pd.DataFrame, p_kbar: np.ndarray) -> np.ndarray:
        return (6425.0 + 26.4 * p_kbar) / (-np.log(_arr(data, "opx_Ca")) + 1.843)


@dataclass(frozen=True)
class _NaOpxCpx(PxCalibration):
    """Eq. 11: ``T(K) = (35000 + 61.5 P(kb)) / ((ln D_Na)^2 + 19.8)``, ``D_Na = Na^opx / Na^cpx``."""

    columns: ClassVar[tuple[str, ...]] = ("opx_Na", "cpx_Na")

    def _temperature_k(self, data: pd.DataFrame, p_kbar: np.ndarray) -> np.ndarray:
        d_na = _arr(data, "opx_Na") / _arr(data, "cpx_Na")
        return (35000.0 + 61.5 * p_kbar) / (np.log(d_na) ** 2 + 19.8)


@dataclass(frozen=True)
class _AlInOpx(Calibration):
    """Al-in-orthopyroxene barometer of Brey and Köhler (1990), Table 3, for orthopyroxene coexisting with garnet.

    ``P = (-C2 - sqrt(C2^2 + 4 C3 C1 / 1000)) / (2 C3)``, ``C3 = 16.6e-4``; temperature in K. ``C1`` and ``C2``
    contain the Fe-Mg, Ca-Mg and Cr terms of garnet and the M1 occupancies of orthopyroxene.
    """

    spec: ClassVar[MethodSpec | None] = SPEC

    @property
    def solves_for(self) -> str:  # type: ignore[override]
        return "P"

    @property
    def roles_needed(self) -> tuple[str, ...]:
        return ("opx", "grt")

    @property
    def accepts_pressure(self) -> bool:
        return False

    def temperature(self, *args: Any, **kwargs: Any) -> pd.DataFrame:  # type: ignore[override]
        """Not defined: this calibration solves for pressure; see ``pressure``."""
        msg = f"{self.name} solves for pressure; use pressure(data, temperature_c=...)"
        raise ValueError(msg)

    def pressure(
        self, data: pd.DataFrame, *, temperature_c: Values = None
    ) -> pd.DataFrame:
        """Pressure in kbar from orthopyroxene and garnet at the temperature ``temperature_c`` (°C).

        Args:
            data: Table with the columns of [`compositions`][petropandas.thermobaro.pyroxene.compositions] including garnet.
            temperature_c: Temperature in °C: scalar, array-like, Series or a column name of ``data``.

        Returns:
            DataFrame with ``P_kbar``, ``T_C`` and ``in_range`` (10-60 kbar, the range of the printed fits).

        Raises:
            ValueError: If a column is missing or the temperature is absent.
        """
        columns = (*OPX_COLUMNS, *OPX_BAROMETER_COLUMNS, *GRT_COLUMNS)
        _check(data, columns)
        if temperature_c is None:
            msg = f"{self.name} needs temperature_c"
            raise ValueError(msg)
        index = data.index
        t_c = np.asarray(resolve(temperature_c, data, index), dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            p = self._pressure(data, t_c + self.kelvin_offset)
        lo, hi = (
            self.p_range_kbar if self.p_range_kbar is not None else (-np.inf, np.inf)
        )
        ok = np.isfinite(p) & (p >= lo) & (p <= hi)
        out = pd.DataFrame({"P_kbar": p, "T_C": t_c, "in_range": ok}, index=index)
        out.attrs.update(
            calibration=self.name,
            method=self.method,
            reference=self.reference,
            uncertainty=self.uncertainty,
        )
        return out

    @staticmethod
    def _pressure(data: pd.DataFrame, t_k: np.ndarray) -> np.ndarray:
        a = {
            k: _arr(data, f"opx_{k}")
            for k in ("Al", "Cr", "Fe3", "Ti", "Na", "Ca", "Mn", "Mg", "Fe")
        }
        g = {k: _arr(data, f"grt_{k}") for k in ("Ca", "Fe", "Mg", "Mn", "Al", "Cr")}
        # orthopyroxene site occupancies (Table 3)
        x_al_m1 = (a["Al"] + a["Na"] - a["Cr"] - a["Fe3"] - 2.0 * a["Ti"]) / 2.0
        jd = a["Na"] - a["Cr"] - a["Fe3"] - 2.0 * a["Ti"]
        x_al_ts = np.where(jd < 0.0, (a["Al"] + jd) / 2.0, (a["Al"] - jd) / 2.0)
        x_mf_m1 = 1.0 - x_al_m1 - a["Cr"] - a["Fe3"] - a["Ti"]
        x_mf_m2 = 1.0 - a["Ca"] - a["Na"] - a["Mn"]
        x_mf = a["Mg"] / (a["Mg"] + a["Fe"])
        x_mg_m1, x_fe_m1 = x_mf_m1 * x_mf, x_mf_m1 * (1.0 - x_mf)
        # garnet
        tot = g["Ca"] + g["Mg"] + g["Fe"] + g["Mn"]
        x_ca, x_fe = g["Ca"] / tot, g["Fe"] / tot
        x_al_g, x_cr_g = g["Al"] / (g["Al"] + g["Cr"]), g["Cr"] / (g["Al"] + g["Cr"])
        kd = (1.0 - x_ca) ** 3 * x_al_g**2 / (x_mf_m1 * x_mf_m2**2 * x_al_ts)
        c1 = (
            -_R * t_k * np.log(kd)
            - 5510.0
            + 88.91 * t_k
            - 19.0 * t_k**1.2
            + 3.0 * x_ca**2 * 82458.0
            + x_mg_m1 * x_fe_m1 * (80942.0 - 46.7 * t_k)
            - 3.0 * x_fe * x_ca * 17793.0
            - x_ca * x_cr_g * (1.164e6 - 420.4 * t_k)
            - x_fe * x_cr_g * (-1.25e6 + 565.0 * t_k)
        )
        c2 = (
            -0.832
            - 8.78e-5 * (t_k - 298.0)
            + 3.0 * x_ca**2 * 3.305
            - x_ca * x_cr_g * 13.45
            + x_fe * x_cr_g * 10.5
        )
        c3 = 16.6e-4
        return (-c2 - np.sqrt(c2**2 + 4.0 * c3 * c1 / 1000.0)) / (2.0 * c3)


@dataclass(frozen=True)
class _EnstatiteActivityThermometer(PxCalibration):
    """``T(K) = h / (s + c1 X_Fe^opx + c2 (X_Fe^opx)^2 - ln(a_cpx / a_opx))`` on the Wood and Banno (1973) activities.

    Wood and Banno eq. 27 is ``-10202 / (ln K - 7.65 X + 3.88 X^2 - 4.6)``, which is ``h = 10202``, ``s = 4.6``,
    ``c1 = 7.65``, ``c2 = -3.88``; Wells (1977) eq. 5 is ``7341 / (3.355 + 2.44 X - ln K)``. Pressure plays no part.
    """

    h: float = 0.0
    s: float = 0.0
    c1: float = 0.0
    c2: float = 0.0
    columns: ClassVar[tuple[str, ...]] = ("opx_Fe", "opx_Mg", "opx_aEn", "cpx_aEn")

    @property
    def accepts_pressure(self) -> bool:
        return False

    @property
    def needs_pressure(self) -> bool:
        return False

    def temperature(  # type: ignore[override]
        self, data: pd.DataFrame, *, pressure_kbar: Values = None, **options: Any
    ) -> pd.DataFrame:
        """Temperature in °C of pyroxene pairs from the enstatite activities and ``X_Fe`` of orthopyroxene.

        Args:
            data: Table with ``opx_Fe``, ``opx_Mg``, ``opx_aEn`` and ``cpx_aEn``, e.g. from
                [`compositions`][petropandas.thermobaro.pyroxene.compositions], or built from the activities
                printed in a paper.
            pressure_kbar: Must be ``None``; the calibration has no pressure term.
            **options: None are defined.

        Returns:
            DataFrame with ``T_C`` and ``in_range`` (the temperature range of the experiments); ``attrs`` holds the
            calibration metadata.

        Raises:
            ValueError: If a column is missing or a pressure is given.
            TypeError: For an unknown option.
        """
        if pressure_kbar is not None:
            msg = f"{self.name} has no pressure term"
            raise ValueError(msg)
        if options:
            msg = f"{self.name} has no option(s) {sorted(options)}"
            raise TypeError(msg)
        _check(data, self.columns)
        x = _x_fe(data, "opx")
        ln_k = np.log(_arr(data, "cpx_aEn") / _arr(data, "opx_aEn"))
        with np.errstate(divide="ignore", invalid="ignore"):
            t_k = self.h / (self.s + self.c1 * x + self.c2 * x**2 - ln_k)
        return self._result(data.index, t_k - self.kelvin_offset, None)


#: Table 1 of Wood and Banno (1973): ``V(pyrope) - V(Mg2Si2O6) - V(MgAl2SiO6)`` in cc at 2-30 % Al on M1.
_WB_DV = (
    np.array([2.0, 5.0, 10.0, 15.0, 20.0, 30.0]),
    np.array([-7.9, -8.05, -8.33, -8.57, -8.8, -9.15]),
)


@dataclass(frozen=True)
class _WoodBannoGrtOpx(Calibration):
    """Garnet-orthopyroxene barometer of Wood and Banno (1973), eq. 17 (Al in orthopyroxene).

    ``P = 1 + (R T ln(X_Mg^M1 (X_Mg^M2)^2 X_Al^M1 / (X_Mg^gar)^3) + 4207 - 2.69 T) / dV`` in bar and cal, ``T`` in K,
    ``dV`` from the volumes of Table 1 (interpolated linearly in the percentage of Al on M1). The Fe-Mg
    distribution between M1 and M2 follows the ideal two-site exchange ``dG = 7000 - 2.4 T`` cal (p. 114); Al on
    M1 is the mean of octahedral and tetrahedral Al (p. 115).
    """

    spec: ClassVar[MethodSpec | None] = SPEC

    @property
    def solves_for(self) -> str:  # type: ignore[override]
        return "P"

    @property
    def roles_needed(self) -> tuple[str, ...]:
        return ("opx", "grt")

    @property
    def accepts_pressure(self) -> bool:
        return False

    options: ClassVar[tuple[str, ...]] = ("al_m1",)

    def temperature(self, *args: Any, **kwargs: Any) -> pd.DataFrame:  # type: ignore[override]
        """Not defined: this calibration solves for pressure; see ``pressure``."""
        msg = f"{self.name} solves for pressure; use pressure(data, temperature_c=...)"
        raise ValueError(msg)

    def pressure(  # type: ignore[override]
        self,
        data: pd.DataFrame,
        *,
        temperature_c: Values = None,
        al_m1: str = "mean",
    ) -> pd.DataFrame:
        """Pressure in kbar from garnet and orthopyroxene at the temperature ``temperature_c`` (°C).

        Args:
            data: Table with the columns of [`compositions`][petropandas.thermobaro.pyroxene.compositions] including garnet.
            temperature_c: Temperature in °C: scalar, array-like, Series or a column name of ``data``.
            al_m1: ``"mean"`` (default) takes the mean of octahedral and tetrahedral Al as ``X_Al^M1``, as the paper
                recommends for complex orthopyroxenes (p. 115); ``"octahedral"`` takes Al(VI) only.

        Returns:
            DataFrame with ``P_kbar``, ``T_C`` and ``in_range`` (no pressure range is printed; the temperature range
            of the tested experiments is used).

        Raises:
            ValueError: If a column is missing, the temperature is absent or ``al_m1`` is unknown.
        """
        columns = (
            "opx_Ca", "opx_Na", "opx_Fe", "opx_Mg", "opx_Al", "opx_Cr", "opx_Fe3", "opx_Ti",
            "opx_Mn", "opx_AlIV", *GRT_COLUMNS[:4],
        )  # fmt: skip
        _check(data, columns)
        if temperature_c is None:
            msg = f"{self.name} needs temperature_c"
            raise ValueError(msg)
        if al_m1 not in ("mean", "octahedral"):
            msg = "al_m1 must be 'mean' or 'octahedral'"
            raise ValueError(msg)
        index = data.index
        t_c = np.asarray(resolve(temperature_c, data, index), dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            p = self._pressure(data, t_c + self.kelvin_offset, al_m1)
        lo, hi = self.t_range_c
        ok = np.isfinite(p) & (t_c >= lo) & (t_c <= hi)
        out = pd.DataFrame({"P_kbar": p, "T_C": t_c, "in_range": ok}, index=index)
        out.attrs.update(
            calibration=self.name,
            method=self.method,
            reference=self.reference,
            uncertainty=self.uncertainty,
        )
        return out

    @staticmethod
    def _pressure(data: pd.DataFrame, t_k: np.ndarray, al_m1: str) -> np.ndarray:
        a = {
            k: _arr(data, f"opx_{k}")
            for k in ("Ca", "Na", "Fe", "Mg", "Al", "Cr", "Fe3", "Ti", "Mn", "AlIV")
        }
        al_vi = np.clip(a["Al"] - a["AlIV"], 0.0, None)
        x_al = al_vi if al_m1 == "octahedral" else (al_vi + a["AlIV"]) / 2.0
        pool1 = 1.0 - x_al - a["Cr"] - a["Ti"] - a["Fe3"]
        pool2 = 1.0 - a["Ca"] - a["Na"] - a["Mn"]
        # Mg on the two sites from the ideal two-site Fe-Mg exchange, dG = 7000 - 2.4 T cal (p. 114):
        # (1 - K) x^2 - (A + B + K (C - B)) x + A B = 0 for Mg on M1 = x, A = pool1, B = total Mg, C = pool2
        mg_total = (a["Mg"] / (a["Mg"] + a["Fe"])) * (pool1 + pool2)
        x_m1 = mg_on_m1_exchange(pool1, pool2, mg_total, t_k)
        x_m2 = mg_total - x_m1
        g = {c: _arr(data, f"grt_{c}") for c in ("Ca", "Fe", "Mg", "Mn")}
        x_mg_gt = g["Mg"] / (g["Ca"] + g["Fe"] + g["Mg"] + g["Mn"])
        dv = np.interp(100.0 * x_al, *_WB_DV) / _CC_BAR_PER_CAL  # cal/bar
        arg = x_m1 * x_m2**2 * x_al / x_mg_gt**3
        p_bar = 1.0 + (_R_CAL * t_k * np.log(arg) + 4207.0 - 2.69 * t_k) / dv
        return p_bar / 1000.0


def brey_kohler_pt(
    data: pd.DataFrame, tol: float = 1e-6, max_iter: int = 200
) -> pd.DataFrame:
    """Coupled ``T_BKN`` (eq. 9) and ``P_BKN`` (Al-in-opx, Table 3) of a four-phase lherzolite by fixed-point iteration.

    Each sample is iterated from 30 kbar until the pressure changes by less than ``tol`` kbar. Samples that
    do not converge, or end at a non-positive pressure or temperature (not four-phase garnet peridotite),
    give NaN.

    Args:
        data: Table with the columns of [`compositions`][petropandas.thermobaro.pyroxene.compositions] including garnet.
        tol: Convergence limit in kbar.
        max_iter: Maximum number of iterations.

    Returns:
        DataFrame with ``T_C``, ``P_kbar`` and ``converged``; NaN where the iteration does not converge.
    """
    from petropandas.thermobaro._base import deprecated

    deprecated("brey_kohler_pt", "solve_pt(BreyKohler1990, BreyKohler1990AlInOpx, ...)")
    from petropandas.thermobaro._solve import masked, solve_pt

    res = solve_pt(
        BreyKohler1990,
        BreyKohler1990AlInOpx,
        data,
        p0_kbar=30.0,
        tol=tol,
        max_iter=max_iter,
    )
    return masked(res, keep_in_range=False)


_BK = "Brey and Kohler 1990, J. Petrology 31, 1353-1378"
# the paper prints no temperature range of the fits, so no temperature flag is set
_NO_T_RANGE = (-np.inf, np.inf)

BreyKohler1990 = _TwoPyroxene(
    "BreyKohler1990",
    "Opx-Cpx",
    f"{_BK}, eq. 9 (T_BKN)",
    _NO_T_RANGE,
    p_range_kbar=(10.0, 60.0),
    kelvin_offset=273.15,
    uncertainty="+-15 C (1 sigma) on the natural-system experiments (p. 1363)",
    a=23664.0,
    b=24.9,
    c=126.3,
    d=13.38,
    e=11.59,
)
BreyKohler1990CMS = _TwoPyroxene(
    "BreyKohler1990CMS",
    "Opx-Cpx",
    f"{_BK}, eq. 4 (CMS system, 2-60 kb)",
    _NO_T_RANGE,
    p_range_kbar=(2.0, 60.0),
    kelvin_offset=273.15,
    uncertainty="+-24 C (1 sigma) (p. 1362)",
    a=23664.0,
    b=24.9,
    c=0.0,
    d=13.38,
    e=0.0,
)
BreyKohler1990CMAS = _TwoPyroxene(
    "BreyKohler1990CMAS",
    "Opx-Cpx",
    f"{_BK}, eq. 5 (CMAS system, 10-100 kb)",
    _NO_T_RANGE,
    p_range_kbar=(10.0, 100.0),
    kelvin_offset=273.15,
    uncertainty="+-31 C (1 sigma) (p. 1362)",
    a=26322.0,
    b=61.1,
    c=0.0,
    d=15.88,
    e=0.0,
)
BreyKohler1990Natural = _TwoPyroxene(
    "BreyKohler1990Natural",
    "Opx-Cpx",
    f"{_BK}, eq. 6 (natural system, 10-60 kb)",
    _NO_T_RANGE,
    p_range_kbar=(10.0, 60.0),
    kelvin_offset=273.15,
    uncertainty="+-16 C (1 sigma) (p. 1362)",
    a=23058.0,
    b=38.4,
    c=0.0,
    d=14.12,
    e=0.0,
)
BreyKohler1990CaInOpx = _CaInOpx(
    "BreyKohler1990",
    "Ca-in-Opx",
    f"{_BK}, eq. 10",
    _NO_T_RANGE,
    p_range_kbar=(10.0, 60.0),
    kelvin_offset=273.15,
    uncertainty="+-26 C (CMS) and +-19 C (natural system), 1 sigma (p. 1365)",
)
BreyKohler1990NaOpxCpx = _NaOpxCpx(
    "BreyKohler1990",
    "Na-Opx-Cpx",
    f"{_BK}, eq. 11",
    _NO_T_RANGE,
    kelvin_offset=273.15,
    uncertainty="agrees with T_BKN within +-56 C (p. 1366)",
)
BreyKohler1990AlInOpx = _AlInOpx(
    "BreyKohler1990",
    "Al-in-Opx",
    f"{_BK}, Table 3 (P_BKN)",
    _NO_T_RANGE,
    p_range_kbar=(10.0, 60.0),
    kelvin_offset=273.15,
    uncertainty="CMAS +-1.6, FMAS +-2.2, CFMAS +-0.9, CMASCr +-1.2, natural system +-2.2 kbar (1 sigma, Table 2); with T_BKN +-3 kbar and +-20 C (p. 1374)",
)

WoodBanno1973 = _EnstatiteActivityThermometer(
    "WoodBanno1973",
    "Opx-Cpx",
    "Wood and Banno 1973, Contrib. Mineral. Petrol. 42, 109-124, eq. 27",
    # the authors print no range; this is the range of the experiments in their Table 3
    (785.0, 1500.0),
    kelvin_offset=273.15,
    uncertainty="almost all experimental data within 60 C; about 70 C for natural pairs (pp. 119, 122)",
    h=10202.0,
    s=4.6,
    c1=7.65,
    c2=-3.88,
)
Wells1977 = _EnstatiteActivityThermometer(
    "Wells1977",
    "Opx-Cpx",
    "Wells 1977, Contrib. Mineral. Petrol. 62, 129-139, eq. 5",
    (875.0, 1500.0),
    kelvin_offset=273.15,
    uncertainty="mean deviation 40 C for the calibration runs, 90 % within 70 C (p. 135); X_Fe^opx 0-0.85",
    h=7341.0,
    s=3.355,
    c1=2.44,
    c2=0.0,
)
WoodBanno1973GrtOpx = _WoodBannoGrtOpx(
    "WoodBanno1973GrtOpx",
    "Al-in-Opx",
    "Wood and Banno 1973, Contrib. Mineral. Petrol. 42, 109-124, eq. 17",
    # no range is printed; the tested experiments are 1200-1400 C and 25.9-40.5 kb (Table 2)
    (1200.0, 1400.0),
    kelvin_offset=273.15,
    uncertainty="calculated pressures are probably 3-5 kb too high (p. 116); not otherwise stated",
)

CALIBRATIONS = (
    BreyKohler1990,
    BreyKohler1990CMS,
    BreyKohler1990CMAS,
    BreyKohler1990Natural,
    BreyKohler1990CaInOpx,
    BreyKohler1990NaOpxCpx,
    BreyKohler1990AlInOpx,
    WoodBanno1973,
    Wells1977,
    WoodBanno1973GrtOpx,
)

__all__ = [
    "CALIBRATIONS",
    "COLUMNS",
    "WB_COLUMNS",
    "BreyKohler1990",
    "BreyKohler1990AlInOpx",
    "BreyKohler1990CMAS",
    "BreyKohler1990CMS",
    "BreyKohler1990CaInOpx",
    "BreyKohler1990NaOpxCpx",
    "BreyKohler1990Natural",
    "PxCalibration",
    "Wells1977",
    "WoodBanno1973",
    "WoodBanno1973GrtOpx",
    "brey_kohler_pt",
    "compositions",
]
