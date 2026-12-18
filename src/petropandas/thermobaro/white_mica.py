"""White-mica (phengite) thermometers and barometers.

* **Grt-Phe** (``GreenHellman1982Pelitic``, ``GreenHellman1982PeliticLowMg``, ``GreenHellman1982Basaltic``):
  Fe-Mg exchange between garnet and phengite, T at a given pressure. All Fe of both minerals is Fe²⁺. The three
  forms belong to three bulk-composition classes of the paper; the user chooses the class.
* **Grt-Ms** (``HynesForest1988Eq9``, ``HynesForest1988Eq10``): the empirical garnet-muscovite thermometer of
  Hynes and Forest (1988) for low-grade pelites, a second calibration family of the method of
  ``garnet_muscovite``; all Fe of both minerals is Fe²⁺.
* **Grt-Phe** (``CoggonHolland2002``) and **Grt-Ky-Phe-Qz** (``CoggonHolland2002Fe``, ``CoggonHolland2002Mg``):
  the thermometer and barometers of Coggon and Holland (2002) with their white-mica activity model. All Fe of
  mica is Fe²⁺ by default; ``fe3="ch2002"`` applies their estimate (cation sum 6.05, at most 70% of Fe).
  Garnet activities are chosen with ``garnet_model=``.
* **Si-in-Phe** (``KamzolkinEtAl2016``): empirical pressure from Si, Al, Fe and Mg of phengite, one equation
  below and one above Si = 3.25. The paper prints no sign before the Fe + Mg term of eq. 4; it is plus, which
  reproduces its Table 2.
* **Si-in-Phe** (``MassonneSchreyer1987``): pressure from the Si content of phengite coexisting with K-feldspar,
  phlogopite (biotite) and quartz, at a given temperature. The paper draws this fit as isopleths and prints no
  equation: the plane used here is a refit of its run tables (Tables 2 and 3, 21 runs).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from petropandas.thermobaro._activities import (
    R_KJ,
    garnet_py_alm_ch2002,
    white_mica_activities_ch2002,
    white_mica_site_variables,
)
from petropandas.thermobaro._base import MethodSpec, Role, Values
from petropandas.thermobaro.solution_models import (
    SolutionCalibration,
    _bisect,
    _col,
)

GRT_PHE_COLUMNS = ("grt_Fe", "grt_Mg", "ms_Fe", "ms_Mg")
"""Columns of the Grt-Phe table: Fe and Mg of garnet and of white mica (all Fe as Fe²⁺)."""
GRT_PHE_OPTIONAL_COLUMNS = ("grt_Mn", "grt_Ca")
"""Further garnet cations; with them ``in_range`` also flags spessartine above 5 mol%."""
SI_PHE_COLUMNS = ("ms_Si", "ms_Al", "ms_Fe", "ms_Mg")
"""Columns of the Si-in-Phe table: Si, total Al, Fe and Mg of white mica in atoms per 11 oxygens
(``MassonneSchreyer1987`` takes only ``ms_Si``)."""
CH02_COLUMNS = (
    "grt_Ca",
    "grt_Mg",
    "grt_Fe",
    "grt_Mn",
    "ms_Si",
    "ms_Ti",
    "ms_Al",
    "ms_Fe",
    "ms_Mg",
    "ms_Na",
    "ms_Ca",
    "ms_K",
)
"""Columns of the Coggon and Holland tables: garnet cations and white mica cations per 11 oxygens with all Fe as
Fe²⁺ (``ms_Fe``); the option ``fe3=`` splits it."""
_R_CAL = 1.987  # cal/(mol K), not printed by Hynes and Forest (assumption)


def _minerals() -> dict:
    import petropandas

    return {"ms": petropandas.Ms.variant(n_oxygens=11, fe3="none")}


def _grt_phe_minerals() -> dict:
    import petropandas

    return {"grt": petropandas.Grt.variant(fe3="none"), **_minerals()}


def _grt_phe_table(frames: dict, minerals: dict) -> pd.DataFrame:
    g = frames["grt"].mineral.formula(minerals["grt"]).ions
    m = frames["ms"].mineral.formula(minerals["ms"]).ions
    return pd.DataFrame(
        {
            "grt_Fe": _col(g, "Fe{2+}") + _col(g, "Fe{3+}"),
            "grt_Mg": _col(g, "Mg{2+}"),
            "grt_Mn": _col(g, "Mn{2+}"),
            "grt_Ca": _col(g, "Ca{2+}"),
            "ms_Fe": _col(m, "Fe{2+}") + _col(m, "Fe{3+}"),
            "ms_Mg": _col(m, "Mg{2+}"),
        },
        index=frames["grt"].index,
    )


def _si_phe_table(frames: dict, minerals: dict) -> pd.DataFrame:
    m = frames["ms"].mineral.formula(minerals["ms"]).ions
    return pd.DataFrame(
        {
            "ms_Si": _col(m, "Si{4+}"),
            "ms_Al": _col(m, "Al{3+}"),
            "ms_Fe": _col(m, "Fe{2+}") + _col(m, "Fe{3+}"),
            "ms_Mg": _col(m, "Mg{2+}"),
        },
        index=frames["ms"].index,
    )


GRT_PHE_SPEC = MethodSpec(
    roles=(Role("grt", "Grt"), Role("ms", "Ms")),
    build=_grt_phe_table,
    defaults=_grt_phe_minerals,
)
SI_PHE_SPEC = MethodSpec(
    roles=(Role("ms", "Ms"),), build=_si_phe_table, defaults=_minerals
)


def white_mica_fe3_ch2002(c: dict) -> dict[str, np.ndarray]:
    """The eight white-mica variables with Fe³⁺ estimated after Coggon and Holland (2002, p. 695).

    Args:
        c: ``ms_Si`` ... ``ms_K`` per 11 oxygens with all iron as Fe²⁺.

    Returns:
        As `white_mica_site_variables`. Fe³⁺ makes Si, Ti, Al, Fe and Mg sum to 6.05 but is at most 70% of the
        iron (and not negative); the cations are renormalised to the same 22 charges.
    """
    iron = c["ms_Fe"]
    total = c["ms_Si"] + c["ms_Ti"] + c["ms_Al"] + iron + c["ms_Mg"]
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(iron > 0, 22.0 * (total / 6.05 - 1.0) / iron, 0.0)
    ratio = np.clip(ratio, 0.0, 0.7)
    scale = 22.0 / (22.0 + iron * ratio)
    return _ch02_variables(c, ratio, scale)


def _ch02_variables(
    c: dict, ratio: np.ndarray | float = 0.0, scale: np.ndarray | float = 1.0
) -> dict[str, np.ndarray]:
    iron = c["ms_Fe"]
    return white_mica_site_variables(
        si=scale * c["ms_Si"],
        ti=scale * c["ms_Ti"],
        al=scale * c["ms_Al"],
        fe2=scale * iron * (1.0 - ratio),
        fe3=scale * iron * ratio,
        mg=scale * c["ms_Mg"],
        na=scale * c["ms_Na"],
        ca=scale * c["ms_Ca"],
        k=scale * c["ms_K"],
    )


def _ch02_table(frames: dict, minerals: dict) -> pd.DataFrame:
    g = frames["grt"].mineral.formula(minerals["grt"]).ions
    m = frames["ms"].mineral.formula(minerals["ms"]).ions
    return pd.DataFrame(
        {
            "grt_Ca": _col(g, "Ca{2+}"),
            "grt_Mg": _col(g, "Mg{2+}"),
            "grt_Fe": _col(g, "Fe{2+}") + _col(g, "Fe{3+}"),
            "grt_Mn": _col(g, "Mn{2+}"),
            "ms_Si": _col(m, "Si{4+}"),
            "ms_Ti": _col(m, "Ti{4+}"),
            "ms_Al": _col(m, "Al{3+}"),
            "ms_Fe": _col(m, "Fe{2+}") + _col(m, "Fe{3+}"),
            "ms_Mg": _col(m, "Mg{2+}"),
            "ms_Na": _col(m, "Na{+}"),
            "ms_Ca": _col(m, "Ca{2+}"),
            "ms_K": _col(m, "K{+}"),
        },
        index=frames["grt"].index,
    )


CH02_SPEC = MethodSpec(
    roles=(Role("grt", "Grt"), Role("ms", "Ms")),
    build=_ch02_table,
    defaults=_grt_phe_minerals,
)

# 0 = a + b T + c P + RT ln K (kJ, kbar, K), Coggon and Holland (2002) Table 4, p. 690
_CH02_THERMO = (-70.36, 0.03823, -0.158)  # py + 3 fcel = alm + 3 cel
_CH02_FE = (47.13, 0.06215, -2.393)  # alm + 3 mu + 4 q = 3 fcel + 4 ky
_CH02_MG = (-23.23, 0.10038, -2.552)  # py + 3 mu + 4 q = 3 cel + 4 ky


def _ch02_ln_k(
    c: dict,
    kind: str,
    p_kbar: np.ndarray,
    t_k: np.ndarray,
    garnet_model: str,
    v_k: float,
    fe3: str,
) -> np.ndarray:
    if fe3 not in ("none", "ch2002"):
        msg = f"unknown fe3 {fe3!r}; use 'none' or 'ch2002'"
        raise ValueError(msg)
    g = garnet_py_alm_ch2002(
        c["grt_Ca"], c["grt_Mg"], c["grt_Fe"], c["grt_Mn"], t_k, garnet_model
    )
    v = white_mica_fe3_ch2002(c) if fe3 == "ch2002" else _ch02_variables(c)
    a = white_mica_activities_ch2002(v, p_kbar, t_k, v_k=v_k)
    if kind == "thermo":
        return np.log(g["Alm"] * a["cel"] ** 3 / (g["Py"] * a["fcel"] ** 3))
    product, garnet = (a["cel"], g["Py"]) if kind == "mg" else (a["fcel"], g["Alm"])
    return 3.0 * np.log(product) - np.log(garnet) - 3.0 * np.log(a["mu"])


def _ch02_temperature(
    c: dict,
    p_kbar: np.ndarray,
    garnet_model: str = "ch2002",
    v_k: float = 0.63,
    fe3: str = "none",
) -> np.ndarray:
    a, b, slope = _CH02_THERMO
    p = np.asarray(p_kbar, dtype=float)

    def residual(t: np.ndarray) -> np.ndarray:
        ln_k = _ch02_ln_k(c, "thermo", p, t, garnet_model, v_k, fe3)
        return a + b * t + slope * p + R_KJ * t * ln_k

    return _bisect(residual, 300.0, 2000.0, c["ms_Si"].shape) - 273.15


def _ch02_pressure(
    c: dict,
    t_c: np.ndarray,
    kind: str,
    garnet_model: str = "ch2002",
    v_k: float = 0.63,
    fe3: str = "none",
) -> np.ndarray:
    a, b, slope = _CH02_FE if kind == "fe" else _CH02_MG
    t = np.asarray(t_c, dtype=float) + 273.15

    def residual(p: float) -> np.ndarray:
        ln_k = _ch02_ln_k(c, kind, np.asarray(p), t, garnet_model, v_k, fe3)
        return a + b * t + slope * p + R_KJ * t * ln_k

    # every W is linear in P, so the residual is too
    at_zero = residual(0.0)
    return -at_zero / (residual(1.0) - at_zero)


def _gh82(c: dict, p_kbar: np.ndarray, a: float, b: float) -> np.ndarray:
    kd = (c["grt_Fe"] / c["grt_Mg"]) / (c["ms_Fe"] / c["ms_Mg"])
    return (a + 0.036 * np.asarray(p_kbar, dtype=float) * 1000.0) / (
        np.log(kd) + b
    ) - 273.15


def _low_spessartine(c: dict) -> np.ndarray:
    total = c["grt_Fe"] + c["grt_Mg"] + c["grt_Mn"] + c["grt_Ca"]
    return c["grt_Mn"] / total <= 0.05


def _gh82_cal(name: str, a: float, b: float, label: str, sigma: str = ""):
    return SolutionCalibration(
        name=f"GreenHellman1982{name}",
        method="Grt-Phe",
        reference=f"Green and Hellman 1982, Lithos 15, 253-266, p. 263, {label}",
        uncertainty=sigma,
        t_range_c=(800.0, 1000.0),
        p_range_kbar=(20.0, 35.0),
        kind="T",
        columns=GRT_PHE_COLUMNS,
        optional_columns=GRT_PHE_OPTIONAL_COLUMNS,
        equation=lambda c, x, _a=a, _b=b, **o: _gh82(c, x, _a, _b),
        pressure_use="required",
        valid=_low_spessartine,
        method_spec=GRT_PHE_SPEC,
    )


GreenHellman1982Pelitic = _gh82_cal(
    "Pelitic", 5560.0, 4.65, "pelitic compositions with mg about 67"
)
"""Green and Hellman (1982) garnet-phengite thermometer for pelites with low CaO (at most 2 %) and mg about 67.

Takes ``grt`` and ``ms`` and **needs** ``pressure_kbar``: T(K) = (5560 + 0.036 P[bar]) / (ln K_D + 4.65) with
K_D = (Fe/Mg)garnet / (Fe/Mg)phengite. mg = 100 MgO/(MgO + FeO), molar, of the bulk rock.

The experiments span 20-35 kbar and 800-1000 °C, so results for most natural rocks have ``in_range`` False
(extrapolation). ``in_range`` is also False for garnet with more than 5 mol% spessartine, where ``grt_Mn`` is
known. Fe³⁺ counted as Fe²⁺ makes the temperatures maxima.

Examples:
    >>> from petropandas.thermobaro import white_mica as wm
    >>> wm.GreenHellman1982Pelitic.temperature(grt=grt, ms=ms, pressure_kbar=25)
"""

GreenHellman1982PeliticLowMg = _gh82_cal(
    "PeliticLowMg", 5680.0, 4.48, "pelitic compositions with mg 20-30"
)
"""Green and Hellman (1982) thermometer for pelites with low CaO and mg 20-30 (A = 5680, B = 4.48)."""

GreenHellman1982Basaltic = _gh82_cal(
    "Basaltic", 5170.0, 4.17, "basaltic compositions with mg about 67", "+-50 C"
)
"""Green and Hellman (1982) thermometer for basaltic compositions with mg about 67 (A = 5170, B = 4.17)."""


def _hf88(c: dict, p_kbar: np.ndarray | None, a: float, b: float) -> np.ndarray:
    total = c["grt_Fe"] + c["grt_Mn"] + c["grt_Mg"] + c["grt_Ca"]
    fe, mn, mg, ca = (c[f"grt_{k}"] / total for k in ("Fe", "Mn", "Mg", "Ca"))
    ln_kd = np.log((c["ms_Mg"] / c["ms_Fe"]) / (c["grt_Mg"] / c["grt_Fe"]))
    w = (200.0 * mg + 2500.0 * fe) / (mg + fe)
    if p_kbar is not None:
        a = a + 17.0 * p_kbar

    def residual(t: np.ndarray) -> np.ndarray:
        x_ca = ca * 844.0 / t
        ln_k = (
            ln_kd
            + (0.8 * w - w * (fe - mg) - 3000.0 * mn) / (_R_CAL * t)
            - 2.978 * x_ca
            + 5.906 * x_ca**2
        )
        return t * (ln_k + b) - a

    return _bisect(residual, 400.0, 1500.0, total.shape) - 273.15


_HF_REF = "Hynes and Forest 1988, J. metamorphic Geol. 6, 297-309, eq. {eq}"

HynesForest1988Eq9 = SolutionCalibration(
    name="HynesForest1988Eq9",
    method="Grt-Ms",
    reference=_HF_REF.format(eq=9),
    uncertainty="errors up to 100 C possible (authors)",
    t_range_c=(-np.inf, np.inf),
    p_range_kbar=(3.0, 7.0),
    kind="T",
    columns=GRT_PHE_OPTIONAL_COLUMNS + GRT_PHE_COLUMNS,
    equation=lambda c, x, **o: _hf88(c, None, 4790.0, 4.13),
    method_spec=GRT_PHE_SPEC,
)
"""Hynes and Forest (1988) garnet-muscovite thermometer, eq. 9: T(K) = 4790 / (ln K + 4.13).

Takes ``grt`` and ``ms``; ln K is ln K_D with garnet terms in X_Fe, X_Mg, X_Mn and X_Ca, solved iteratively.
Calibrated against the garnet-biotite thermometer of Ferry and Spear (1978) on low-grade pelites at 3-7 kbar, so
absolute errors of up to 100 °C are possible. The paper prints no temperature range.

Examples:
    >>> from petropandas.thermobaro import white_mica as wm
    >>> wm.HynesForest1988Eq9.temperature(grt=grt, ms=ms)
"""

HynesForest1988Eq10 = SolutionCalibration(
    name="HynesForest1988Eq10",
    method="Grt-Ms",
    reference=_HF_REF.format(eq=10),
    uncertainty="errors up to 100 C possible (authors)",
    t_range_c=(-np.inf, np.inf),
    p_range_kbar=(3.0, 7.0),
    kind="T",
    columns=GRT_PHE_OPTIONAL_COLUMNS + GRT_PHE_COLUMNS,
    equation=lambda c, x, **o: _hf88(c, x, 4726.0, 4.16),
    pressure_use="required",
    method_spec=GRT_PHE_SPEC,
)
"""Hynes and Forest (1988) thermometer with a pressure term, eq. 10: T(K) = (4726 + 17 P[kbar]) / (ln K + 4.16)."""


@dataclass(frozen=True)
class PhengiteBarometer(SolutionCalibration):
    """Phengite barometer: ``in_range`` also checks the temperature, and a calibration with a ``caveat`` (an
    assemblage its pressure depends on) raises it as a ``UserWarning``."""

    caveat: str = ""

    def pressure(  # type: ignore[override]
        self, data: pd.DataFrame, *, temperature_c: Values = None, **options: Any
    ) -> pd.DataFrame:
        """Pressure in kbar of the rows of ``data`` at ``temperature_c`` (°C).

        Args:
            data: Table with ``ms_Si`` (or give the analyses as ``ms=``).
            temperature_c: Temperature in °C.

        Returns:
            DataFrame with ``P_kbar``, ``T_C`` and ``in_range``.

        Raises:
            ValueError: For a missing column or temperature.
        """
        out = super().pressure(data, temperature_c=temperature_c, **options)
        lo, hi = self.t_range_c
        out["in_range"] &= (out["T_C"] >= lo) & (out["T_C"] <= hi)
        if self.caveat:
            warnings.warn(f"{self.name}: {self.caveat}", UserWarning, stacklevel=3)
        return out


def _ms87(c: dict, t_c: np.ndarray) -> np.ndarray:
    return 24.487 * c["ms_Si"] - 78.239 + 0.011641 * np.asarray(t_c, dtype=float)


MassonneSchreyer1987 = PhengiteBarometer(
    name="MassonneSchreyer1987",
    method="Si-in-Phe",
    reference=(
        "Massonne and Schreyer 1987, Contrib. Mineral. Petrol. 96, 212-224; plane refitted from Tables 2 and 3, "
        "not printed in the paper"
    ),
    uncertainty="scatter of the runs 0.028 Si p.f.u.; 0.7 kbar rms of the refit",
    t_range_c=(350.0, 700.0),
    p_range_kbar=(3.0, 24.0),
    kind="P",
    columns=("ms_Si",),
    caveat=(
        "the pressure is a minimum unless K-feldspar, phlogopite/biotite and quartz coexist with the phengite"
    ),
    equation=lambda c, x, **o: _ms87(c, x),
    method_spec=SI_PHE_SPEC,
)
"""Massonne and Schreyer (1987) phengite Si barometer, refitted: P = 24.487 Si - 78.239 + 0.011641 T.

Takes ``ms`` and **needs** ``temperature_c``. P in kbar, T in °C, Si in atoms per 11 oxygens. The paper draws the
fit as straight Si isopleths and prints no equation; this plane is a least-squares refit of 21 runs of its Tables 2
and 3 (KMASH, 3-24 kbar, 350-700 °C), within 0.2 kbar of the two Si = 3.3 points it quotes. It holds for phengite
with K-feldspar, phlogopite and quartz; without that assemblage the pressure is a minimum. Fe lowers the Si
content, and no correction for it is given.

Examples:
    >>> from petropandas.thermobaro import white_mica as wm
    >>> wm.MassonneSchreyer1987.pressure(ms=ms, temperature_c=500)
"""


def _kamzolkin(c: dict, t_c: np.ndarray) -> np.ndarray:
    t = np.asarray(t_c, dtype=float)
    si, al, femg = c["ms_Si"], c["ms_Al"], c["ms_Fe"] + c["ms_Mg"]
    low = 0.023 * t + 5.99 * si + 1.76 * al + 12.89 * femg - 31.91
    high = 0.03 * t + 19.21 * si - 2.91 * al + 2.17 * femg - 57.22
    # the printed equations give GPa / 10 of these sums, i.e. the sums are kbar
    return np.where(si <= 3.25, low, high)


KamzolkinEtAl2016 = PhengiteBarometer(
    name="KamzolkinEtAl2016",
    method="Si-in-Phe",
    reference="Kamzolkin, Ivanov and Konilov 2016, Geol. Ore Deposits 58, 613-622, eqs. 4 and 5",
    uncertainty="95% confidence +-3.4 kbar (Si < 3.25), +-5.6 kbar (Si > 3.25)",
    t_range_c=(-np.inf, 750.0),
    p_range_kbar=(-np.inf, 35.0),
    kind="P",
    columns=SI_PHE_COLUMNS,
    equation=lambda c, x, **o: _kamzolkin(c, x),
    method_spec=SI_PHE_SPEC,
)
"""Kamzolkin et al. (2016) empirical phengite barometer, eqs. 4 and 5.

Takes ``ms`` and **needs** ``temperature_c``. Fitted to published data without a limiting assemblage: eq. 4 for
Si up to 3.25 (the paper says below 3.25; Si exactly 3.25 is put here), eq. 5 above. The sign of the Fe + Mg term
of eq. 4 is missing in print and taken as plus. The authors report failure above 750 °C or 35 kbar, which
``in_range`` flags; the two equations do not join at Si = 3.25.

Examples:
    >>> from petropandas.thermobaro import white_mica as wm
    >>> wm.KamzolkinEtAl2016.pressure(ms=ms, temperature_c=680)
"""


_CH02_REF = "Coggon and Holland 2002, J. metamorphic Geol. 20, 683-696, Table 4"
_CH02_OPTIONS = ("garnet_model", "v_k", "fe3")

CoggonHolland2002 = SolutionCalibration(
    name="CoggonHolland2002",
    method="Grt-Phe",
    reference=_CH02_REF,
    uncertainty="sd(a) 1.18 kJ",
    t_range_c=(-np.inf, np.inf),
    p_range_kbar=(-np.inf, np.inf),
    kind="T",
    columns=CH02_COLUMNS,
    equation=lambda c, x, **o: _ch02_temperature(c, x, **o),
    pressure_use="required",
    option_names=_CH02_OPTIONS,
    method_spec=CH02_SPEC,
)
"""Coggon and Holland (2002) garnet-phengite thermometer, py + 3 fcel = alm + 3 cel.

Takes ``grt`` and ``ms`` and needs ``pressure_kbar``. Options ``garnet_model=`` (see `garnet_py_alm_ch2002`),
``v_k=`` (0.63 or 0.67) and ``fe3=``: ``"none"`` (default, all mica Fe is Fe²⁺) or ``"ch2002"``, the estimate
of their appendix. On ten runs of Green and Hellman (1982), which belong to the calibration data, the default
reads 33 °C low on average (rms 100 °C) and ``"ch2002"`` 207 °C low. No P-T range is printed (their data are
mainly 650-800 °C), and Fe³⁺ makes the ferroceladonite activity, hence the temperature, uncertain for Fe-poor
phengite.

Examples:
    >>> from petropandas.thermobaro import white_mica as wm
    >>> wm.CoggonHolland2002.temperature(grt=grt, ms=ms, pressure_kbar=25)
"""

CoggonHolland2002Fe = SolutionCalibration(
    name="CoggonHolland2002Fe",
    method="Grt-Ky-Phe-Qz",
    reference=_CH02_REF,
    uncertainty="sd(a) 0.91 kJ",
    t_range_c=(-np.inf, np.inf),
    p_range_kbar=(-np.inf, np.inf),
    kind="P",
    columns=CH02_COLUMNS,
    equation=lambda c, x, **o: _ch02_pressure(c, x, "fe", **o),
    option_names=_CH02_OPTIONS,
    method_spec=CH02_SPEC,
)
"""Coggon and Holland (2002) barometer alm + 3 mu + 4 q = 3 fcel + 4 ky.

Takes ``grt`` and ``ms`` with kyanite and quartz present and **needs** ``temperature_c``. The quartz form only:
it does not hold in the coesite field. Options as for `CoggonHolland2002` (``fe3="none"`` by default); same
caution about Fe³⁺. The barometers have not been tested with either choice against experiments.

Examples:
    >>> from petropandas.thermobaro import white_mica as wm
    >>> wm.CoggonHolland2002Fe.pressure(grt=grt, ms=ms, temperature_c=700)
"""

CoggonHolland2002Mg = SolutionCalibration(
    name="CoggonHolland2002Mg",
    method="Grt-Ky-Phe-Qz",
    reference=_CH02_REF,
    uncertainty="sd(a) 0.93 kJ",
    t_range_c=(-np.inf, np.inf),
    p_range_kbar=(-np.inf, np.inf),
    kind="P",
    columns=CH02_COLUMNS,
    equation=lambda c, x, **o: _ch02_pressure(c, x, "mg", **o),
    option_names=_CH02_OPTIONS,
    method_spec=CH02_SPEC,
)
"""Coggon and Holland (2002) barometer py + 3 mu + 4 q = 3 cel + 4 ky; as `CoggonHolland2002Fe`, in Mg."""


CALIBRATIONS = (
    GreenHellman1982Pelitic,
    GreenHellman1982PeliticLowMg,
    GreenHellman1982Basaltic,
    MassonneSchreyer1987,
    KamzolkinEtAl2016,
    HynesForest1988Eq9,
    HynesForest1988Eq10,
    CoggonHolland2002,
    CoggonHolland2002Fe,
    CoggonHolland2002Mg,
)
