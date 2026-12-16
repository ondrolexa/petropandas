"""Fe-Ti oxide thermometers: Spencer and Lindsley (1981) and Andersen and Lindsley (1988).

Inputs are one row per magnetite-ulvospinel / ilmenite-hematite pair, as the mole
fractions ``mt_Xusp`` (X_Usp of the spinel) and ``ilm_Xilm`` (X_Ilm of the
rhombohedral oxide), see [`compositions`][petropandas.thermobaro.fe_ti_oxides.compositions].
Temperature is in °C, oxygen fugacity is ``log10 fO2`` (bar). The model treats
the binary Fe-Ti oxides only (no Mn, Mg, Al, Cr, V). Spencer and Lindsley (1981)
gives T and log fO2; Andersen and Lindsley (1988, Akimoto cation distribution)
gives T only, because the buffer expression for fO2 is not printed. Ghiorso and
Evans (2008) is distributed as software and is not offered.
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
    deprecated_builder,
)

MT_COLUMNS = ("mt_Xusp",)
ILM_COLUMNS = ("ilm_Xilm",)

#: gas constant, J mol-1 K-1; not printed in the paper (assumption)
R = 8.3144


@deprecated_builder("the phases by role, e.g. temperature(mt=..., ilm=...)")
def compositions(mt: pd.DataFrame, ilm: pd.DataFrame) -> pd.DataFrame:
    """Input table from oxide analyses (wt%) of spinel and rhombohedral oxide pairs.

    Deprecated, removed in 0.4.0: give the phases by role (``mt=..., ilm=...``) to the calibration or ``tb.solve_pt``.

    Cations are taken per 4 (spinel) and 3 (rhombohedral oxide) oxygens with
    ``df.cations``. Total iron is projected along constant Fe/Ti onto the
    Mt-Usp and Hem-Ilm joins, which is how the paper treats cation-deficient or
    oxidised grains (p. 1193): ``X_Usp = 3 Ti / (Ti + Fe)`` and
    ``X_Ilm = 2 Ti / (Ti + Fe)`` (the second is derived from the join, not printed).
    Minor elements (Mn, Mg, Al, Cr, V) are ignored, as in the model.

    Args:
        mt: Spinel analyses, oxide columns in wt%; row ``i`` is paired with row ``i`` of ``ilm``.
        ilm: Rhombohedral-oxide analyses, same length as ``mt``.

    Returns:
        DataFrame with ``mt_Xusp`` and ``ilm_Xilm`` indexed like ``mt``.

    Raises:
        ValueError: If the frames differ in length.
    """
    if len(mt) != len(ilm):
        msg = "mt and ilm must have one row per pair"
        raise ValueError(msg)

    def col(df: pd.DataFrame, name: str) -> np.ndarray:
        return (
            df[name].to_numpy(dtype=float) if name in df.columns else np.zeros(len(df))
        )

    m, i = mt.cations(n_oxygens=4), ilm.cations(n_oxygens=3)
    fe_m = col(m, "Fe{2+}") + col(m, "Fe{3+}")
    fe_i = col(i, "Fe{2+}") + col(i, "Fe{3+}")
    ti_m, ti_i = col(m, "Ti{4+}"), col(i, "Ti{4+}")
    with np.errstate(invalid="ignore", divide="ignore"):
        x_usp = 3.0 * ti_m / (ti_m + fe_m)
        x_ilm = 2.0 * ti_i / (ti_i + fe_i)
    return pd.DataFrame({"mt_Xusp": x_usp, "ilm_Xilm": x_ilm}, index=mt.index)


SPEC = MethodSpec(
    roles=(Role("mt"), Role("ilm")),
    build=lambda frames, minerals: compositions.__wrapped__(
        frames["mt"], frames["ilm"]
    ),
)

# Table 2 (J): temperature-independent W_H and temperature-dependent W_S of the
# Margules parameters W_G = W_H - T W_S; Usp and Mt are set to 0 above 800 C.
_WH = {"Usp": 64835.0, "Mt": 20798.0, "Ilm": 102374.0, "Hem": 36818.0}
_WS = {"Usp": 60.296, "Mt": 19.652, "Ilm": 71.095, "Hem": 7.7714}
_DH_EXCH, _DS_EXCH = 27799.0, 4.1920  # Eq. 18


def _temperature_k(xu: np.ndarray, xi: np.ndarray) -> np.ndarray:
    """Eq. 17-18: low-T parameters first, then Mt_ss W_G = 0 if T > 800 C (p. 1196)."""
    a1, a2 = -3 * xu**2 + 4 * xu - 1, 3 * xu**2 - 2 * xu
    a3, a4 = -3 * xi**2 + 4 * xi - 1, 3 * xi**2 - 2 * xi
    with np.errstate(invalid="ignore", divide="ignore"):
        ln_k = np.log(xu * (1 - xi) ** 2 / ((1 - xu) * xi**2))

    def t17(low: bool) -> np.ndarray:
        f = 1.0 if low else 0.0
        wh = (
            -a1 * _WH["Usp"] * f
            - a2 * _WH["Mt"] * f
            + a3 * _WH["Ilm"]
            + a4 * _WH["Hem"]
            + _DH_EXCH
        )
        ws = (
            -a1 * _WS["Usp"] * f
            - a2 * _WS["Mt"] * f
            + a3 * _WS["Ilm"]
            + a4 * _WS["Hem"]
            + _DS_EXCH
            - R * ln_k
        )
        return wh / ws

    t_low = t17(True)
    return np.where(t_low - 273.15 > 800.0, t17(False), t_low)


def _log_fo2(xu: np.ndarray, xi: np.ndarray, t_k: np.ndarray) -> np.ndarray:
    """Eq. 19 with MH = 13.966 - 24634/T (p. 1197)."""
    low = (t_k - 273.15 <= 800.0).astype(float)
    wg = {k: _WH[k] - t_k * _WS[k] for k in _WH}
    with np.errstate(invalid="ignore", divide="ignore"):
        mh = 13.966 - 24634.0 / t_k
        bracket = (
            12 * np.log(1 - xi)
            - 4 * np.log(1 - xu)
            + (
                8 * xu**2 * (xu - 1) * wg["Usp"] * low
                + 4 * xu**2 * (1 - 2 * xu) * wg["Mt"] * low
                + 12 * xi**2 * (1 - xi) * wg["Ilm"]
                - 6 * xi**2 * (1 - 2 * xi) * wg["Hem"]
            )
            / (R * t_k)
        )
    return mh + bracket / 2.303


# Andersen and Lindsley 1988, Table 4 (preferred, Akimoto distribution; J and J/K). The table lists W_H,12,
# W_H,21 and W_S,21 for the spinel and no W_S,12, so W_S,12 = 0 (inferred from the omission).
_AL_DH, _AL_DS = 2.9435300e4, 4.5123500
_AL_W = {
    "hi": (4.4204800e4, 12.274390),
    "ih": (1.2634250e5, 100.60010),
    "s12": (1.5748030e4, 0.0),
    "s21": (4.6175480e4, 23.076500),
}


def _al_residual(xu: np.ndarray, xi: np.ndarray, t: np.ndarray) -> np.ndarray:
    """dH - T dS + R T ln K for the exchange Usp + Hem = Mt + Ilm (eqs. 1, 11, 18 of the paper)."""
    w = {k: h - t * s for k, (h, s) in _AL_W.items()}
    xh = 1 - xi
    rt = R * t
    with np.errstate(invalid="ignore", divide="ignore"):
        ln_il = (
            2 * np.log(xi)
            + (2 * xi * xh**2 * w["hi"] + xh**2 * (1 - 2 * xi) * w["ih"]) / rt
        )
        ln_h = (
            2 * np.log(xh)
            + (xi**2 * (1 - 2 * xh) * w["hi"] + 2 * xi**2 * xh * w["ih"]) / rt
        )
        ln_mt = (
            2 * np.log(1 - xu)
            + (xu**2 * (2 * xu - 1) * w["s12"] + 2 * xu**2 * (1 - xu) * w["s21"]) / rt
        )
        ln_u = (
            2 * np.log(xu)
            + (
                2 * xu * (1 - xu) ** 2 * w["s12"]
                + (1 - 2 * xu) * (1 - xu) ** 2 * w["s21"]
            )
            / rt
        )
        return _AL_DH - t * _AL_DS + rt * (ln_u + ln_h - ln_mt - ln_il)


def _al_temperature_k(xu: np.ndarray, xi: np.ndarray) -> np.ndarray:
    """First root of the residual between 600 and 2000 K on a 1 K grid, refined by bisection; NaN if none."""
    grid = np.linspace(600.0, 2000.0, 1401)
    f = _al_residual(xu[:, None], xi[:, None], grid[None, :])
    s = np.sign(f)
    change = (s[:, :-1] != s[:, 1:]) & np.isfinite(f[:, :-1]) & np.isfinite(f[:, 1:])
    has = change.any(axis=1)
    i = np.argmax(change, axis=1)
    lo, hi = grid[i], grid[i + 1]
    flo = _al_residual(xu, xi, lo)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        fm = _al_residual(xu, xi, mid)
        left = np.sign(fm) != np.sign(flo)
        hi = np.where(left, mid, hi)
        lo = np.where(left, lo, mid)
        flo = np.where(left, flo, fm)
    return np.where(has, 0.5 * (lo + hi), np.nan)


@dataclass(frozen=True)
class MtIlmCalibration(Calibration):
    """Magnetite-ilmenite thermometer and oxybarometer; ``temperature`` takes a table of pairs."""

    options: ClassVar[tuple[str, ...]] = ()
    spec: ClassVar[MethodSpec | None] = SPEC
    #: ``"SL81"`` gives T and log fO2, ``"AL88"`` gives T only
    model: str = "SL81"

    def temperature(  # type: ignore[override]
        self, data: pd.DataFrame, *, pressure_kbar: Any = None, **options: Any
    ) -> pd.DataFrame:
        """Temperature in °C and ``log10 fO2`` of magnetite-ilmenite pairs.

        Args:
            data: Table with the columns of [`compositions`][petropandas.thermobaro.fe_ti_oxides.compositions].
            pressure_kbar: Must be ``None``: the model has no pressure term.
            **options: None.

        Returns:
            DataFrame with ``T_C``, ``log_fO2`` (NaN for Andersen and Lindsley 1988, which has no printed
            buffer expression) and ``in_range`` (the temperature range of the calibration, both mole fractions
            strictly between 0 and 1); ``attrs`` holds the calibration metadata. ``T_C`` is NaN where the
            Andersen and Lindsley residual has no root between 600 and 2000 K.

        Raises:
            ValueError: If a column is missing or a pressure is given.
            TypeError: For an unknown option.
        """
        if pressure_kbar is not None:
            msg = f"{self.name} has no pressure term"
            raise ValueError(msg)
        if options:
            msg = f"unknown option(s) {sorted(options)}"
            raise TypeError(msg)
        missing = [c for c in (*MT_COLUMNS, *ILM_COLUMNS) if c not in data.columns]
        if missing:
            msg = f"data lacks column(s) {missing}; give the phases by role (mt=..., ilm=...)"
            raise ValueError(msg)
        xu = data["mt_Xusp"].to_numpy(dtype=float)
        xi = data["ilm_Xilm"].to_numpy(dtype=float)
        if self.model == "AL88":
            t_k = _al_temperature_k(xu, xi)
            fo2 = np.full(len(xu), np.nan)
        else:
            t_k = _temperature_k(xu, xi)
            fo2 = _log_fo2(xu, xi, t_k)
        t_c = t_k - 273.15
        lo, hi = self.t_range_c
        ok = (t_c >= lo) & (t_c <= hi) & (xu > 0) & (xu < 1) & (xi > 0) & (xi < 1)
        out = pd.DataFrame(
            {"T_C": t_c, "log_fO2": fo2, "in_range": ok}, index=data.index
        )
        out.attrs.update(
            calibration=self.name,
            reference=self.reference,
            uncertainty=self.uncertainty,
        )
        return out

    def pressure(self, *args: Any, **kwargs: Any) -> pd.DataFrame:  # type: ignore[override]
        """Not defined: the model has no pressure term."""
        msg = f"{self.name} has no pressure term"
        raise ValueError(msg)


SpencerLindsley1981 = MtIlmCalibration(
    name="SpencerLindsley1981",
    method="Mt-Ilm",
    reference="Spencer and Lindsley 1981, Am. Mineral. 66, 1189-1201, eqs. 17-19",
    t_range_c=(600.0, 1300.0),
    uncertainty="2 sigma 40-80 C in T and 0.5-1.0 in log fO2 for +-1 mol% in X_Usp and X_Ilm (p. 1198); model range about 600-1300 C, bounded approximately by NNO and WM",
)

AndersenLindsley1988 = MtIlmCalibration(
    name="AndersenLindsley1988",
    method="Mt-Ilm",
    reference="Andersen and Lindsley 1988, Am. Mineral. 73, 714-726, eqs. 1, 11, 18 with the Akimoto parameters of Table 4",
    t_range_c=(600.0, 1200.0),
    uncertainty="none printed for a single analysis pair; Table 4 gives minimum and maximum parameter sets that are correlated and cannot be used to derive an uncertainty",
    model="AL88",
)

CALIBRATIONS = (SpencerLindsley1981, AndersenLindsley1988)
