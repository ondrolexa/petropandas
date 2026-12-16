"""Amphibole-plagioclase thermometers.

Inputs are one row per amphibole-plagioclase pair: the amphibole cations on 23 oxygens with Fe2+ and
Fe3+ separate (columns ``amp_Si, amp_Al, amp_Ti, amp_Fe3, amp_Fe2, amp_Mg, amp_Mn, amp_Ca, amp_Na,
amp_K``, Al and Na total) and the albite fraction of the plagioclase ``plag_Xab``; see
[`compositions`][petropandas.thermobaro.amphibole_plagioclase.compositions]. Pressure is in kbar and
temperature in °C. The calibrations are drafts: none of the three papers prints an amphibole
composition together with a temperature, so they are checked against an independent
implementation of the printed equations only.

Holland and Blundy (1994) recalculate Fe3+ with their own bracketing scheme (Appendix B) before the
site fractions: [`holland_blundy_fe3`][petropandas.thermobaro.amphibole_plagioclase.holland_blundy_fe3],
the default of ``compositions``. Any Fe3+ method of the ``Amphibole`` mineral object can be chosen instead.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from petropandas import _calc
from petropandas.thermobaro._base import (
    Calibration,
    MethodSpec,
    Role,
    Values,
    deprecated_builder,
    resolve,
)

AMP_COLUMNS = (
    "amp_Si",
    "amp_Al",
    "amp_Ti",
    "amp_Fe3",
    "amp_Fe2",
    "amp_Mg",
    "amp_Mn",
    "amp_Ca",
    "amp_Na",
    "amp_K",
)
PLAG_COLUMNS = ("plag_Xab",)

_R = 0.0083144  # kJ/(K mol), Holland and Blundy 1994 p. 441
_R90 = 0.008314  # kJ/(K mol), Blundy and Holland 1990 p. 216


def holland_blundy_fe3(amp: pd.DataFrame, f9: str = "printed") -> pd.DataFrame:
    """Fe3+ of an amphibole by the bracketing scheme of Holland and Blundy (1994), Appendix B, p. 445.

    The analysis is calculated on 23 oxygens with all Fe as FeO (cation sum ``S``). Ten constraints give
    a factor ``f`` by which all cations are renormalised, ``Fe3+ = 46 (1 - f)``:

    - upper bounds (group A, too little Fe3+ otherwise): ``f1 = 16/S``, ``f2 = 8/Si``,
      ``f3 = 15/(S-Na-K)``, ``f4 = 2/Ca``, ``f5 = 1`` (all Fe2+); a value above 1 is set to 1;
    - lower bounds (group B, too much Fe3+ otherwise): ``f6 = 8/(Si+Al)``, ``f7 = 15/(S-K)``,
      ``f8 = 12.9/(S-Na-K-Ca)``, ``f9 = 36/(46 + Al + Si + Ti)``, ``f10 = 1 - Fe_total/46`` (all Fe3+).

    ``f_A`` is the smallest of group A, ``f_B`` the largest of group B and ``f_av = (f_A + f_B)/2``
    (the paper says only "an average value bracketed by f_A and f_B"; the arithmetic mean is assumed).
    If ``f_B > f_A`` the analysis fails the stoichiometry criteria and ``f_av`` is NaN.

    The printed ``f9`` has ``46 + Al + Si + Ti``; the algebra of its constraint (``Fe3+ <= 2 - Al(VI) - Ti``
    after renormalisation) gives ``46 - Al - Si - Ti``. Both are offered, the printed one is the default.

    Args:
        amp: Amphibole analyses in oxide wt%, total Fe as ``FeO``.
        f9: ``"printed"`` or ``"derived"`` form of ``f9``.

    Returns:
        DataFrame with ``f1 .. f10`` (before clipping), ``f_A``, ``f_B``, ``f_av``, ``Fe3``, ``Fe2``
        (apfu on 23 O after renormalisation) and ``consistent``.

    Raises:
        ValueError: If ``f9`` is not recognised.
    """
    from petropandas.thermobaro._base import deprecated

    deprecated("holland_blundy_fe3", "Amp.variant(fe3_method='holland_blundy')")
    return _calc.holland_blundy_fe3(amp.cations(n_oxygens=23), f9)


def amphibole_components(
    amp: pd.DataFrame,
    fe3_method: str = "holland_blundy1994",
    minerals: Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    """The ``amp_*`` cations of the amphibole thermobarometers from oxide analyses (wt%).

    The amphibole is calculated on 23 oxygens through `Mineral.formula`: with the Holland and Blundy (1994,
    Appendix B) Fe3+ bracket by default, otherwise with the Fe3+ method named by ``fe3_method``
    (see ``Amphibole.fe3_method``). A ``minerals={"amp": ...}`` instance is used as it is.

    Returns:
        DataFrame with the columns ``amp_Si, ..., amp_K``, indexed like ``amp``.
    """
    given = minerals is not None and minerals.get("amp") is not None
    if given:
        a = amp.mineral.formula(minerals["amp"]).apfu()
    else:
        base = SPEC.minerals()["amp"]
        method = "holland_blundy" if fe3_method == "holland_blundy1994" else fe3_method
        variant = base.variant(fe3_method=method)
        f = amp.mineral.formula(variant)
        a = f.ions if method == "holland_blundy" else f.apfu()
    return pd.DataFrame(
        {
            "amp_Si": _calc.ion(a, "Si{4+}"),
            "amp_Al": _calc.ion(a, "Al{3+}"),
            "amp_Ti": _calc.ion(a, "Ti{4+}"),
            "amp_Fe3": _calc.ion(a, "Fe{3+}"),
            "amp_Fe2": _calc.ion(a, "Fe{2+}"),
            "amp_Mg": _calc.ion(a, "Mg{2+}"),
            "amp_Mn": _calc.ion(a, "Mn{2+}"),
            "amp_Ca": _calc.ion(a, "Ca{2+}"),
            "amp_Na": _calc.ion(a, "Na{+}"),
            "amp_K": _calc.ion(a, "K{+}"),
        },
        index=amp.index,
    )


@deprecated_builder("the phases by role, e.g. temperature(amp=..., pl=...)")
def compositions(
    amp: pd.DataFrame,
    plag: pd.DataFrame,
    fe3_method: str = "holland_blundy1994",
    minerals: Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    """Input table of the amphibole-plagioclase thermometers from oxide analyses (wt%).

    Deprecated, removed in 0.4.0: give the phases by role (``amp=..., pl=...``) to the calibration or ``tb.solve_pt``.

    The amphibole is calculated on 23 oxygens, see
    [`amphibole_components`][petropandas.thermobaro.amphibole_plagioclase.amphibole_components], the
    plagioclase on the 8 oxygens of ``Pl`` with ``X_ab = Na/(Na+Ca+K)`` (an assumption: the papers say only
    "X_ab on 8 O").

    Args:
        amp: Amphibole analyses, oxide columns in wt%; row ``i`` is paired with row ``i`` of ``plag``.
        plag: Plagioclase analyses, same length as ``amp`` (the indices may differ; the result takes the index of ``amp``).
        fe3_method: ``"holland_blundy1994"`` (default) for the scheme of Appendix B of Holland and Blundy
            (1994), see [`holland_blundy_fe3`][petropandas.thermobaro.amphibole_plagioclase.holland_blundy_fe3];
            otherwise the Fe3+ method of the ``Amphibole`` mineral object, see ``Amphibole.fe3_method``.
        minerals: Other `Mineral` instances for the roles ``"amp"`` and ``"pl"``.

    Returns:
        DataFrame with the columns ``amp_Si, ..., amp_K`` and ``plag_Xab``.

    Raises:
        ValueError: If the frames differ in length.
    """
    if len(amp) != len(plag):
        msg = "amp and plag must have one row per pair"
        raise ValueError(msg)
    m = SPEC.minerals(minerals)
    p = plag.mineral.formula(m["pl"]).ions_raw
    out = amphibole_components(amp, fe3_method, minerals)
    ca, na, k = (
        _calc.ion(p, n).to_numpy(dtype=float) for n in ("Ca{2+}", "Na{+}", "K{+}")
    )
    out["plag_Xab"] = na / (na + ca + k)
    return out


SPEC = MethodSpec(
    roles=(Role("amp", "Amp"), Role("pl", "Pl")),
    build=lambda frames, minerals, fe3_method="holland_blundy1994": (
        compositions.__wrapped__(
            frames["amp"], frames["pl"], fe3_method=fe3_method, minerals=minerals
        )
    ),
    options=("fe3_method",),
)

AMP_SPEC = MethodSpec(
    roles=(Role("amp", "Amp"),),
    build=lambda frames, minerals, fe3_method="holland_blundy1994": (
        amphibole_components(frames["amp"], fe3_method, minerals)
    ),
    options=("fe3_method",),
)


def site_fractions(data: pd.DataFrame) -> pd.DataFrame:
    """Site fractions of Holland and Blundy (1994), Appendix B, p. 445, from the cations of ``compositions``.

    ``cm = Si + Al + Ti + Fe3 + Fe2 + Mg + Mn - 13`` (Cr is not in the table), then ``X_Si^T1 = (Si-4)/4``,
    ``X_Al^T1 = (8-Si)/4``, ``X_Al^M2 = (Al+Si-8)/2``, ``X_K^A = K``, ``X_vac^A = 3-Ca-Na-K-cm``,
    ``X_Na^A = Ca+Na+cm-2``, ``X_Na^M4 = (2-Ca-cm)/2`` and ``X_Ca^M4 = Ca/2``.

    Returns:
        DataFrame with ``XSiT1, XAlT1, XAlM2, XKA, XvA, XNaA, XNaM4, XCaM4``.
    """
    c = {k: data[f"amp_{k}"].to_numpy(dtype=float) for k in ("Si", "Al", "Ti", "Fe3", "Fe2", "Mg", "Mn", "Ca", "Na", "K")}  # fmt: skip
    cm = c["Si"] + c["Al"] + c["Ti"] + c["Fe3"] + c["Fe2"] + c["Mg"] + c["Mn"] - 13.0
    return pd.DataFrame(
        {
            "XSiT1": (c["Si"] - 4.0) / 4.0,
            "XAlT1": (8.0 - c["Si"]) / 4.0,
            "XAlM2": (c["Al"] + c["Si"] - 8.0) / 2.0,
            "XKA": c["K"],
            "XvA": 3.0 - c["Ca"] - c["Na"] - c["K"] - cm,
            "XNaA": c["Ca"] + c["Na"] + cm - 2.0,
            "XNaM4": (2.0 - c["Ca"] - cm) / 2.0,
            "XCaM4": c["Ca"] / 2.0,
        },
        index=data.index,
    )


@dataclass(frozen=True)
class AmpPlCalibration(Calibration):
    """Base of the amphibole-plagioclase thermometers; ``temperature`` takes a table of pairs, not a content."""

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
        """Temperature in °C of amphibole-plagioclase pairs.

        Args:
            data: Table with the columns of [`compositions`][petropandas.thermobaro.amphibole_plagioclase.compositions].
            pressure_kbar: Pressure in kbar: scalar, array-like, Series or a column name of ``data``. Required.
            **options: Calibration options (see ``options``).

        Returns:
            DataFrame with ``T_C`` and ``in_range`` (temperature range of the paper plus its composition
            limits); ``attrs`` holds the calibration metadata. NaN where the logarithm has no real value.

        Raises:
            ValueError: If a column is missing or pressure is absent.
            TypeError: For an unknown option.
        """
        missing = [c for c in (*AMP_COLUMNS, *PLAG_COLUMNS) if c not in data.columns]
        if missing:
            msg = f"data lacks column(s) {missing}; give the phases by role (amp=..., pl=...)"
            raise ValueError(msg)
        unknown = set(options) - set(self.options)
        if unknown:
            msg = f"{self.name} has no option(s) {sorted(unknown)}"
            raise TypeError(msg)
        if pressure_kbar is None:
            msg = f"{self.name} needs pressure_kbar"
            raise ValueError(msg)
        index = data.index
        p = np.asarray(resolve(pressure_kbar, data, index), dtype=float)
        x_ab = data["plag_Xab"].to_numpy(dtype=float)
        s = site_fractions(data)
        with np.errstate(divide="ignore", invalid="ignore"):
            t_k = self._temperature_k(data, s, x_ab, p, **options)
            ok = self._composition_ok(data, s, x_ab)
        return self._result(index, t_k - self.kelvin_offset, p, extra_ok=ok)

    def _temperature_k(
        self,
        data: pd.DataFrame,
        s: pd.DataFrame,
        x_ab: np.ndarray,
        p_kbar: np.ndarray,
        **options: Any,
    ) -> np.ndarray:
        raise NotImplementedError

    def _composition_ok(
        self, data: pd.DataFrame, s: pd.DataFrame, x_ab: np.ndarray
    ) -> np.ndarray:
        return np.ones(len(data), dtype=bool)


@dataclass(frozen=True)
class _BlundyHolland1990(AmpPlCalibration):
    """Eq. 4b (abstract, p. 217): ``T = (0.677 P - 48.98 + Y) / (-0.0429 - R ln K)``, ``K = (Si-4)/(8-Si) X_ab``.

    Option ``form="4a"``: ``-0.0616`` and ``K1 = 27/256 K``. ``Y = 0`` for ``X_ab > 0.5``, else
    ``-8.06 + 25.5 (1 - X_ab)^2`` kJ. ``Si`` is the amphibole Si on 23 O.
    """

    options: ClassVar[tuple[str, ...]] = ("form",)

    def _temperature_k(
        self,
        data: pd.DataFrame,
        s: pd.DataFrame,
        x_ab: np.ndarray,
        p_kbar: np.ndarray,
        form: str = "4b",
        **options: Any,
    ) -> np.ndarray:
        if form not in ("4a", "4b"):
            msg = "form must be '4a' or '4b'"
            raise ValueError(msg)
        si = data["amp_Si"].to_numpy(dtype=float)
        y = np.where(x_ab > 0.5, 0.0, -8.06 + 25.5 * (1.0 - x_ab) ** 2)
        k = (si - 4.0) / (8.0 - si) * x_ab
        if form == "4a":
            return (0.677 * p_kbar - 48.98 + y) / (
                -0.0616 - _R90 * np.log(27.0 / 256.0 * k)
            )
        return (0.677 * p_kbar - 48.98 + y) / (-0.0429 - _R90 * np.log(k))

    def _composition_ok(
        self, data: pd.DataFrame, s: pd.DataFrame, x_ab: np.ndarray
    ) -> np.ndarray:
        # p. 218: Si < 7.8 pfu, X_An < 0.92
        return (data["amp_Si"].to_numpy(dtype=float) < 7.8) & ((1.0 - x_ab) < 0.92)


@dataclass(frozen=True)
class _HollandBlundy1994A(AmpPlCalibration):
    """Thermometer A (edenite + 4 quartz = tremolite + albite), Conclusions p. 441; needs quartz (a_SiO2 = 1)."""

    def _temperature_k(
        self,
        data: pd.DataFrame,
        s: pd.DataFrame,
        x_ab: np.ndarray,
        p_kbar: np.ndarray,
        **options: Any,
    ) -> np.ndarray:
        y = np.where(x_ab > 0.5, 0.0, 12.0 * (1.0 - x_ab) ** 2 - 3.0)
        num = (
            -76.95
            + 0.79 * p_kbar
            + y
            + 39.4 * s["XNaA"].to_numpy()
            + 22.4 * s["XKA"].to_numpy()
            + (41.5 - 2.89 * p_kbar) * s["XAlM2"].to_numpy()
        )
        den = -0.0650 - _R * np.log(
            27.0
            * s["XvA"].to_numpy()
            * s["XSiT1"].to_numpy()
            * x_ab
            / (256.0 * s["XNaA"].to_numpy() * s["XAlT1"].to_numpy())
        )
        return num / den


@dataclass(frozen=True)
class _HollandBlundy1994B(AmpPlCalibration):
    """Thermometer B (edenite + albite = richterite + anorthite), Conclusions p. 441; silica-free."""

    def _temperature_k(
        self,
        data: pd.DataFrame,
        s: pd.DataFrame,
        x_ab: np.ndarray,
        p_kbar: np.ndarray,
        **options: Any,
    ) -> np.ndarray:
        y = np.where(x_ab > 0.5, 3.0, 12.0 * (2.0 * x_ab - 1.0) + 3.0)
        num = (
            78.44
            + y
            - 33.6 * s["XNaM4"].to_numpy()
            - (66.8 - 2.92 * p_kbar) * s["XAlM2"].to_numpy()
            + 78.5 * s["XAlT1"].to_numpy()
            + 9.4 * s["XNaA"].to_numpy()
        )
        den = 0.0721 - _R * np.log(
            27.0
            * s["XNaM4"].to_numpy()
            * s["XSiT1"].to_numpy()
            * (1.0 - x_ab)
            / (64.0 * s["XCaM4"].to_numpy() * s["XAlT1"].to_numpy() * x_ab)
        )
        return num / den

    def _composition_ok(
        self, data: pd.DataFrame, s: pd.DataFrame, x_ab: np.ndarray
    ) -> np.ndarray:
        # p. 440: 0.1 < X_An < 0.9, X_Na^M4 > 0.03, Al(VI) < 1.8 pfu, Si 6.0-7.7 pfu
        si = data["amp_Si"].to_numpy(dtype=float)
        al_vi = data["amp_Al"].to_numpy(dtype=float) - (8.0 - si)
        x_an = 1.0 - x_ab
        return (
            (x_an > 0.1)
            & (x_an < 0.9)
            & (s["XNaM4"].to_numpy() > 0.03)
            & (al_vi < 1.8)
            & (si >= 6.0)
            & (si <= 7.7)
        )


BlundyHolland1990 = _BlundyHolland1990(
    "BlundyHolland1990",
    "Amp-Pl",
    "Blundy and Holland 1990, Contrib. Mineral. Petrol. 104, 208-224, eq. 4b (4a with form='4a')",
    (500.0, 1100.0),
    kelvin_offset=273.15,
    uncertainty="sigma of the fit 38 C; about +-75 C overall (abstract)",
)
HollandBlundy1994A = _HollandBlundy1994A(
    "HollandBlundy1994A",
    "Amp-Pl",
    "Holland and Blundy 1994, Contrib. Mineral. Petrol. 116, 433-447, thermometer A (edenite-tremolite, with quartz), p. 441",
    (400.0, 1000.0),
    p_range_kbar=(1.0, 15.0),
    kelvin_offset=273.15,
    uncertainty="+-40 C at 400-1000 C, 1-15 kbar (abstract); sigma of the residuals 35 C",
)
HollandBlundy1994B = _HollandBlundy1994B(
    "HollandBlundy1994B",
    "Amp-Pl",
    "Holland and Blundy 1994, Contrib. Mineral. Petrol. 116, 433-447, thermometer B (edenite-richterite, silica-free), p. 441",
    (500.0, 900.0),
    p_range_kbar=(1.0, 15.0),
    kelvin_offset=273.15,
    uncertainty="+-40 C at 400-1000 C (abstract); sigma of the residuals 39 C, 77% within 50 C",
)

CALIBRATIONS = (BlundyHolland1990, HollandBlundy1994A, HollandBlundy1994B)

__all__ = [
    "AMP_COLUMNS",
    "CALIBRATIONS",
    "PLAG_COLUMNS",
    "AmpPlCalibration",
    "BlundyHolland1990",
    "HollandBlundy1994A",
    "HollandBlundy1994B",
    "compositions",
    "holland_blundy_fe3",
    "site_fractions",
]
