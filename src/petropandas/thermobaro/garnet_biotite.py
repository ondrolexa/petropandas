"""Garnet-biotite Fe-Mg exchange thermometers.

Inputs are one row per garnet-biotite pair, with cations per formula unit (any
normalisation, only ratios are used) in the columns of
[`compositions`][petropandas.thermobaro.garnet_biotite.compositions]:
``grt_Fe, grt_Mg, grt_Mn, grt_Ca`` and ``bt_Fe, bt_Mg, bt_Ti, bt_AlVI``.
Pressure is in kbar, temperature in °C. All calibrations are offered; none is
the default. Iron is total Fe taken as Fe2+ in all three papers.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from petropandas.thermobaro._activities import (
    holdaway_garnet_polynomials,
    kaneko_miyano_margules,
)
from petropandas.thermobaro._base import (
    Calibration,
    MethodSpec,
    Role,
    Values,
    deprecated_builder,
    resolve,
)

GRT_COLUMNS = ("grt_Fe", "grt_Mg", "grt_Mn", "grt_Ca")
BT_COLUMNS = ("bt_Fe", "bt_Mg", "bt_Ti", "bt_AlVI")


@deprecated_builder("the phases by role, e.g. temperature(grt=..., bt=...)")
def compositions(
    grt: pd.DataFrame,
    bt: pd.DataFrame,
    fe: str = "total",
    minerals: Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    """Input table of the garnet-biotite thermometers from oxide analyses (wt%).

    Deprecated, removed in 0.4.0: give the phases by role (``grt=..., bt=...``) to the calibration or ``tb.solve_pt``.

    Garnet and biotite are normalised on the oxygen basis of their `Mineral` (``Grt`` 12, ``Bt`` 11),
    before any Fe3+ split (``Formula.ions_raw``). Octahedral Al of biotite is the Al left after filling the
    tetrahedral site to 4 (Al(VI) = Al - (4 - Si), at least 0).

    Args:
        grt: Garnet analyses, oxide columns in wt%; row ``i`` is paired with row ``i`` of ``bt``.
        bt: Biotite analyses, same length as ``grt`` (the indices may differ; the result takes the index of ``grt``).
        fe: ``"total"`` takes Fe2+ plus Fe3+ as Fe2+ (what the published calibrations do),
            ``"fe2"`` takes only the Fe2+ column of the cation calculation.
        minerals: Other `Mineral` instances for the roles ``"grt"`` and ``"bt"``.

    Returns:
        DataFrame with the columns ``grt_Fe, grt_Mg, grt_Mn, grt_Ca, bt_Fe, bt_Mg, bt_Ti, bt_AlVI``.

    Raises:
        ValueError: If the frames differ in length or ``fe`` is not recognised.
    """
    if fe not in ("total", "fe2"):
        msg = "fe must be 'total' or 'fe2'"
        raise ValueError(msg)
    if len(grt) != len(bt):
        msg = "grt and bt must have one row per pair"
        raise ValueError(msg)
    m = SPEC.minerals(minerals)
    g = grt.mineral.formula(m["grt"]).ions_raw
    b = bt.mineral.formula(m["bt"]).ions_raw

    # rows are paired by position, so the two frames may have different indices
    def col(df: pd.DataFrame, name: str) -> np.ndarray:
        return (
            df[name].to_numpy(dtype=float) if name in df.columns else np.zeros(len(df))
        )

    def iron(df: pd.DataFrame) -> np.ndarray:
        return col(df, "Fe{2+}") + (col(df, "Fe{3+}") if fe == "total" else 0.0)

    return pd.DataFrame(
        {
            "grt_Fe": iron(g),
            "grt_Mg": col(g, "Mg{2+}"),
            "grt_Mn": col(g, "Mn{2+}"),
            "grt_Ca": col(g, "Ca{2+}"),
            "bt_Fe": iron(b),
            "bt_Mg": col(b, "Mg{2+}"),
            "bt_Ti": col(b, "Ti{4+}"),
            "bt_AlVI": np.clip(col(b, "Al{3+}") - (4.0 - col(b, "Si{4+}")), 0.0, None),
        },
        index=grt.index,
    )


SPEC = MethodSpec(
    roles=(Role("grt", "Grt"), Role("bt", "Bt")),
    build=lambda frames, minerals, fe="total": compositions.__wrapped__(
        frames["grt"], frames["bt"], fe=fe, minerals=minerals
    ),
    options=("fe",),
)


def _bisect(
    func: Any, lo: float, hi: float, shape: tuple[int, ...], n: int = 80
) -> np.ndarray:
    """Vectorised bisection of ``func(T) = 0`` on [lo, hi] (K); NaN where there is no sign change."""
    a, b = np.full(shape, lo), np.full(shape, hi)
    fa, fb = func(a), func(b)
    bad = ~(np.isfinite(fa) & np.isfinite(fb) & (fa * fb <= 0))
    for _ in range(n):
        m = 0.5 * (a + b)
        fm = func(m)
        left = fa * fm <= 0
        b = np.where(left, m, b)
        a = np.where(left, a, m)
        fa = np.where(left, fa, fm)
    t = 0.5 * (a + b)
    return np.where(bad, np.nan, t)


@dataclass(frozen=True)
class GrtBtCalibration(Calibration):
    """Base of the garnet-biotite thermometers; ``temperature`` takes a table of pairs, not a content."""

    options: ClassVar[tuple[str, ...]] = ()
    spec: ClassVar[MethodSpec | None] = SPEC
    default_pressure_kbar: float | None = None

    @property
    def accepts_pressure(self) -> bool:
        return True

    @property
    def needs_pressure(self) -> bool:
        return self.default_pressure_kbar is None

    def temperature(  # type: ignore[override]
        self,
        data: pd.DataFrame,
        *,
        pressure_kbar: Values = None,
        **options: Any,
    ) -> pd.DataFrame:
        """Temperature in °C of garnet-biotite pairs.

        Args:
            data: Table with the columns of [`compositions`][petropandas.thermobaro.garnet_biotite.compositions].
            pressure_kbar: Pressure in kbar: scalar, array-like, Series or a column name of ``data``;
                required except for Ferry and Spear 1978, whose default is its calibration pressure.
            **options: Calibration options (see ``options``).

        Returns:
            DataFrame with ``T_C`` and ``in_range`` (temperature range of the paper where it prints one,
            plus the composition limits of the paper); ``attrs`` holds the calibration metadata.

        Raises:
            ValueError: If a column is missing or pressure is required and absent.
            TypeError: For an unknown option.
        """
        missing = [c for c in (*GRT_COLUMNS, *BT_COLUMNS) if c not in data.columns]
        if missing:
            msg = f"data lacks column(s) {missing}; give the phases by role (grt=..., bt=...)"
            raise ValueError(msg)
        unknown = set(options) - set(self.options)
        if unknown:
            msg = f"{self.name} has no option(s) {sorted(unknown)}"
            raise TypeError(msg)
        index = data.index
        if pressure_kbar is None:
            if self.default_pressure_kbar is None:
                msg = f"{self.name} needs pressure_kbar"
                raise ValueError(msg)
            pressure_kbar = self.default_pressure_kbar
        p = resolve(pressure_kbar, data, index)
        g = {
            k: data[f"grt_{k}"].to_numpy(dtype=float) for k in ("Fe", "Mg", "Mn", "Ca")
        }
        b = {
            k: data[f"bt_{k}"].to_numpy(dtype=float) for k in ("Fe", "Mg", "Ti", "AlVI")
        }
        b[
            "Fe3"
        ] = (  # only Kaneko and Miyano (2004) use it; zero where the table has none
            data["bt_Fe3"].to_numpy(dtype=float)
            if "bt_Fe3" in data.columns
            else np.zeros(len(data))
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            t_k = self._temperature_k(g, b, p, **options)
            ok = self._composition_ok(g, b)
        return self._result(index, t_k - 273.15, None, extra_ok=ok)

    def _temperature_k(
        self,
        g: dict[str, np.ndarray],
        b: dict[str, np.ndarray],
        p_kbar: np.ndarray,
        **options: Any,
    ) -> np.ndarray:
        raise NotImplementedError

    def _composition_ok(
        self, g: dict[str, np.ndarray], b: dict[str, np.ndarray]
    ) -> np.ndarray:
        return np.ones_like(g["Fe"], dtype=bool)


@dataclass(frozen=True)
class _FerrySpear(GrtBtCalibration):
    """``12454 - 4.662 T + 0.057 P + 3 R T ln K = 0`` with ``K = (Mg/Fe)grt / (Mg/Fe)bt`` (eq. 7); P in bar, R = 1.987 cal/(mol K).

    At the calibration pressure of 2.07 kbar this equals ``ln K = -2109/T + 0.782`` (eq. 1).
    """

    def _temperature_k(
        self,
        g: dict[str, np.ndarray],
        b: dict[str, np.ndarray],
        p_kbar: np.ndarray,
        **options: Any,
    ) -> np.ndarray:
        ln_k = np.log((g["Mg"] / g["Fe"]) / (b["Mg"] / b["Fe"]))
        return (12454.0 + 0.057 * p_kbar * 1000.0) / (4.662 - 3.0 * 1.987 * ln_k)

    def _composition_ok(
        self, g: dict[str, np.ndarray], b: dict[str, np.ndarray]
    ) -> np.ndarray:
        # p. 117: (Ca+Mn)/(Ca+Mn+Fe+Mg) of garnet up to about 0.2, (AlVI+Ti)/(AlVI+Ti+Fe+Mg) of biotite up to about 0.15
        x_g = (g["Ca"] + g["Mn"]) / (g["Ca"] + g["Mn"] + g["Fe"] + g["Mg"])
        x_b = (b["AlVI"] + b["Ti"]) / (b["AlVI"] + b["Ti"] + b["Fe"] + b["Mg"])
        return (x_g <= 0.2) & (x_b <= 0.15)


@dataclass(frozen=True)
class _HodgesSpear(GrtBtCalibration):
    """Equilibrium 1* of Hodges and Spear (1982): the Ferry-Spear form with the garnet non-ideality of their eqs. 7-9.

    ``0 = 12454 - 4.662 T + 0.057 P(bar) + R T [ln K1 + 3 ln(gamma_py/gamma_al)]``, K1 the cube of
    ``X_py X_ann / (X_ph X_al)``, ``W_CaMg = 3300 - 1.5 T`` cal, ``W_MgMn`` an option (preferred about 0).
    T enters the activity coefficients, so it is solved by bisection between 400 and 1600 K.
    """

    options: ClassVar[tuple[str, ...]] = ("w_mgmn_cal", "ideal")
    r_cal: float = 1.9872  # not printed, assumption

    def _temperature_k(
        self,
        g: dict[str, np.ndarray],
        b: dict[str, np.ndarray],
        p_kbar: np.ndarray,
        w_mgmn_cal: float = 0.0,
        ideal: bool = False,
        **options: Any,
    ) -> np.ndarray:
        tot = g["Fe"] + g["Mg"] + g["Mn"] + g["Ca"]
        al, py, sp, gr = g["Fe"] / tot, g["Mg"] / tot, g["Mn"] / tot, g["Ca"] / tot
        bt_tot = b["Fe"] + b["Mg"] + b["Ti"] + b["AlVI"]
        ann, ph = b["Fe"] / bt_tot, b["Mg"] / bt_tot
        ln_k1 = 3.0 * np.log(py * ann / (ph * al))
        r = self.r_cal
        p_bar = p_kbar * 1000.0

        def f(t: np.ndarray) -> np.ndarray:
            extra = 0.0
            if not ideal:
                w_camg = 3300.0 - 1.5 * t
                ln_gamma = (
                    w_camg * (gr**2 + al * gr + gr * sp + py * gr)
                    + w_mgmn_cal * (sp**2 + gr * sp + al * sp + py * sp)
                ) / (r * t)
                extra = 3.0 * ln_gamma
            return 12454.0 - 4.662 * t + 0.057 * p_bar + r * t * (ln_k1 + extra)

        return _bisect(f, 400.0, 1600.0, np.shape(ln_k1))


@dataclass(frozen=True)
class _GangulySaxena(GrtBtCalibration):
    """Ganguly and Saxena (1984) eq. 12-14: explicit T with asymmetric Fe-Mg and Ca, Mn terms of garnet, ideal biotite.

    ``T = (A + [W_FeMg (X_Fe - X_Mg) + dW_Ca X_Ca + W_Mn X_Mn]/R) / (ln K_D + 0.782)`` with
    ``A = 2089 - 0.8 W_FeMg/R + 9.45 P(kbar)``, ``K_D = (Fe/Mg)grt / (Fe/Mg)bt``,
    ``W_FeMg = 200 X_Mg' + 2500 X_Fe'`` (primed: over Fe + Mg only), cal; R = 1.9872 cal/(mol K) is not printed.
    """

    options: ClassVar[tuple[str, ...]] = ("dw_ca", "dw_mn", "ideal")
    r_cal: float = 1.9872

    def _temperature_k(
        self,
        g: dict[str, np.ndarray],
        b: dict[str, np.ndarray],
        p_kbar: np.ndarray,
        dw_ca: float = 3000.0,
        dw_mn: float = 3000.0,
        ideal: bool = False,
        **options: Any,
    ) -> np.ndarray:
        tot = g["Fe"] + g["Mg"] + g["Mn"] + g["Ca"]
        x_fe, x_mg, x_mn, x_ca = (
            g["Fe"] / tot,
            g["Mg"] / tot,
            g["Mn"] / tot,
            g["Ca"] / tot,
        )
        fe_mg = g["Fe"] + g["Mg"]
        w = 0.0 if ideal else 200.0 * g["Mg"] / fe_mg + 2500.0 * g["Fe"] / fe_mg
        ln_kd = np.log((g["Fe"] / g["Mg"]) / (b["Fe"] / b["Mg"]))
        r = self.r_cal
        a = 2089.0 - 0.8 * w / r + 9.45 * p_kbar
        num = a + (w * (x_fe - x_mg) + dw_ca * x_ca + dw_mn * x_mn) / r
        return num / (ln_kd + 0.782)

    def _composition_ok(
        self, g: dict[str, np.ndarray], b: dict[str, np.ndarray]
    ) -> np.ndarray:
        # Table 2: X_Ca <= 0.30 and X_Mn <= 0.30
        tot = g["Fe"] + g["Mg"] + g["Mn"] + g["Ca"]
        return (g["Ca"] / tot <= 0.30) & (g["Mn"] / tot <= 0.30)


# ---------------------------------------------------------------------------------------------------------------
# Holdaway et al. 1997
# ---------------------------------------------------------------------------------------------------------------
def _holdaway_minerals() -> dict[str, Any]:
    """Garnet with 3% and biotite with 11.6% of the iron as Fe3+ (p. 584), biotite on 12 oxygens."""
    import petropandas

    return {
        "grt": petropandas.Grt.variant(fe3=0.03),
        "bt": petropandas.Bt.variant(n_oxygens=12, fe3=0.116),
    }


def _holdaway_table(frames: dict, minerals: dict) -> pd.DataFrame:
    """Component table of Holdaway et al. (1997): Fe2+ (after the fixed Fe3+ fractions) of garnet (12 O)
    and biotite (12 O, octahedral ions); Al(VI) of biotite is Al - (4 - Si)."""
    g = frames["grt"].mineral.formula(minerals["grt"]).ions
    b = frames["bt"].mineral.formula(minerals["bt"]).ions

    def col(df: pd.DataFrame, name: str) -> np.ndarray:
        return (
            df[name].to_numpy(dtype=float) if name in df.columns else np.zeros(len(df))
        )

    return pd.DataFrame(
        {
            "grt_Fe": col(g, "Fe{2+}"),
            "grt_Mg": col(g, "Mg{2+}"),
            "grt_Mn": col(g, "Mn{2+}"),
            "grt_Ca": col(g, "Ca{2+}"),
            "bt_Fe": col(b, "Fe{2+}"),
            "bt_Mg": col(b, "Mg{2+}"),
            "bt_Ti": col(b, "Ti{4+}"),
            "bt_AlVI": np.clip(col(b, "Al{3+}") - (4.0 - col(b, "Si{4+}")), 0.0, None),
        },
        index=frames["grt"].index,
    )


HOLDAWAY_SPEC = MethodSpec(
    roles=(Role("grt", "Grt"), Role("bt", "Bt")),
    build=_holdaway_table,
    defaults=_holdaway_minerals,
)

_R_J = 8.31441  # J/(mol K), eq. 10
_W123 = -7110.0  # J, sign as required by the Mukhopadhyay et al. 1997 Table 8 check (Table 7 prints +7110)


def _garnet_margules(t: np.ndarray, p_bar: np.ndarray) -> dict[str, np.ndarray]:
    """Mukhopadhyay et al. 1997 binary Margules parameters, W = W^H - T W^S + P W^V (J, K, bar)."""
    return {
        "FeMg": -24166.0 + 22.09 * t - 0.034 * p_bar,
        "MgFe": 22265.0 - 12.40 * t + 0.050 * p_bar,
        "FeCa": 17526.0 - 14.51 * t + 0.135 * p_bar,
        "CaFe": -18113.0 + 15.51 * t + 0.040 * p_bar,
        "MgCa": 14306.0 - 2.49 * t + 0.140 * p_bar,
        "CaMg": 65182.0 - 20.82 * t + 0.068 * p_bar,
    }


def _garnet_excess(
    n: dict[str, np.ndarray], t: np.ndarray, p_bar: np.ndarray
) -> np.ndarray:
    """Excess Gibbs energy (J) of ``n`` moles of (Ca, Mg, Fe, Mn) garnet: ternary Fe-Mg-Ca of Mukhopadhyay et al.
    plus symmetric Mn binaries (W_MnCa 1425, W_MnFe 1860, W_MnMg 30345 - 15.6 T)."""
    s = n["Ca"] + n["Mg"] + n["Fe"] + n["Mn"]
    x = {k: v / s for k, v in n.items()}
    w = _garnet_margules(t, p_bar)
    names = ("Ca", "Mg", "Fe")
    c = 0.5 * sum(w[a + b] for a in names for b in names if a != b) - _W123
    g = (
        sum(
            x[i] * x[j] * (x[j] * w[i + j] + x[i] * w[j + i])
            for a, i in enumerate(names)
            for j in names[a + 1 :]
        )
        + x["Ca"] * x["Mg"] * x["Fe"] * c
    )
    w_mn = {"Ca": 1425.0, "Fe": 1860.0, "Mg": 30345.0 - 15.6 * t}
    g = g + sum(w_mn[j] * x["Mn"] * x[j] for j in names)
    return s * g


@dataclass(frozen=True)
class _Holdaway(GrtBtCalibration):
    """Holdaway et al. (1997) eq. 10, iterated:

    ``T(K) = (41952 + 0.311 P(bar) + G + B) / (10.35 - 3 R ln K_D)``, ``K_D = (Mg/Fe)grt / (Mg/Fe)bt``, R = 8.31441.

    ``G = 3RT ln(gamma_Mg/gamma_Fe)`` of garnet is the difference of the Mg and Fe chemical potentials of the
    excess energy of the Fe-Mg-Ca model of Mukhopadhyay et al. (1997) with Mn as symmetric binaries (eqs. 4-7,
    pp. 585-586); ``B = W_MgFe (X_Mg - X_Fe) + dW_Al X_Al + dW_Ti X_Ti`` of biotite with X = ion / 3 on 12 oxygens,
    ``W_MgFe = 40719 - 30 T``, ``dW_Al = 210190 - 245.40 T``, ``dW_Ti = 310990 - 370.39 T`` (Tables 3 and 5, preferred
    set). The paper does not print how the Mn terms and the biotite terms combine; this is the reconstruction of
    the vault, which reproduces the 98 Maine temperatures of Table 6 with mean -4.4 and rms 6.6 C (maximum 19 C).
    The iteration averages old and new T from 873.15 K until they differ by 1e-4 K; rows that do not converge are NaN.
    """

    spec: ClassVar[MethodSpec | None] = HOLDAWAY_SPEC
    options: ClassVar[tuple[str, ...]] = ()

    def _g_term(
        self, g: dict[str, np.ndarray], t: np.ndarray, p_bar: np.ndarray
    ) -> np.ndarray:
        eps = 1e-6
        tot = g["Fe"] + g["Mg"] + g["Mn"] + g["Ca"]
        n = {
            "Ca": g["Ca"] / tot,
            "Mg": g["Mg"] / tot,
            "Fe": g["Fe"] / tot,
            "Mn": g["Mn"] / tot,
        }
        mu = []
        for k in ("Mg", "Fe"):
            hi, lo = dict(n), dict(n)
            hi[k] = n[k] + eps
            lo[k] = n[k] - eps
            mu.append(
                (_garnet_excess(hi, t, p_bar) - _garnet_excess(lo, t, p_bar))
                / (2 * eps)
            )
        return mu[0] - mu[1]

    @staticmethod
    def _b_term(b: dict[str, np.ndarray], t: np.ndarray) -> np.ndarray:
        x_fe, x_mg, x_al, x_ti = (
            b["Fe"] / 3.0,
            b["Mg"] / 3.0,
            b["AlVI"] / 3.0,
            b["Ti"] / 3.0,
        )
        return (
            (40719.0 - 30.0 * t) * (x_mg - x_fe)
            + (210190.0 - 245.40 * t) * x_al
            + (310990.0 - 370.39 * t) * x_ti
        )

    def _temperature_k(
        self,
        g: dict[str, np.ndarray],
        b: dict[str, np.ndarray],
        p_kbar: np.ndarray,
        **options: Any,
    ) -> np.ndarray:
        p_bar = np.broadcast_to(np.asarray(p_kbar, dtype=float) * 1000.0, g["Fe"].shape)
        ln_kd = np.log((g["Mg"] / g["Fe"]) / (b["Mg"] / b["Fe"]))
        den = 10.35 - 3.0 * _R_J * ln_kd
        t = np.full(g["Fe"].shape, 873.15)
        done = ~np.isfinite(den)
        out = np.full(g["Fe"].shape, np.nan)
        for _ in range(500):
            new = (
                41952.0 + 0.311 * p_bar + self._g_term(g, t, p_bar) + self._b_term(b, t)
            ) / den
            new = 0.5 * (t + new)
            conv = ~done & (np.abs(new - t) < 1e-4)
            out[conv] = new[conv]
            done |= conv
            t = np.where(done, t, new)
            if done.all():
                break
        return out

    def _composition_ok(
        self, g: dict[str, np.ndarray], b: dict[str, np.ndarray]
    ) -> np.ndarray:
        # experimental Fe/(Fe+Mg): garnet 0.23-0.95, biotite 0.17-0.78 (p. 586)
        xg = g["Fe"] / (g["Fe"] + g["Mg"])
        xb = b["Fe"] / (b["Fe"] + b["Mg"])
        return (xg >= 0.23) & (xg <= 0.95) & (xb >= 0.17) & (xb <= 0.78)


# ---------------------------------------------------------------------------------------------------------------
# Holdaway 2000 and Kaneko and Miyano 2004 (AV garnet model)
# ---------------------------------------------------------------------------------------------------------------
def _av_minerals() -> dict[str, Any]:
    """Garnet with 3 % and biotite with 11.6 % of the iron as Fe3+, biotite on 11 oxygens (the workbook of Wu et al. 2004)."""
    import petropandas

    return {
        "grt": petropandas.Grt.variant(fe3=0.03),
        "bt": petropandas.Bt.variant(n_oxygens=11, fe3=0.116),
    }


def _av_table(frames: dict, minerals: dict) -> pd.DataFrame:
    """Garnet (12 O) and biotite (11 O) cations: Fe2+ after the Fe3+ split, Fe3+ of biotite, Al(VI) = Al - (4 - Si)."""
    g = frames["grt"].mineral.formula(minerals["grt"]).ions
    b = frames["bt"].mineral.formula(minerals["bt"]).ions

    def col(df: pd.DataFrame, name: str) -> np.ndarray:
        return (
            df[name].to_numpy(dtype=float) if name in df.columns else np.zeros(len(df))
        )

    return pd.DataFrame(
        {
            "grt_Fe": col(g, "Fe{2+}"),
            "grt_Mg": col(g, "Mg{2+}"),
            "grt_Mn": col(g, "Mn{2+}"),
            "grt_Ca": col(g, "Ca{2+}"),
            "bt_Fe": col(b, "Fe{2+}"),
            "bt_Mg": col(b, "Mg{2+}"),
            "bt_Ti": col(b, "Ti{4+}"),
            "bt_AlVI": np.clip(col(b, "Al{3+}") - (4.0 - col(b, "Si{4+}")), 0.0, None),
            "bt_Fe3": col(b, "Fe{3+}"),
        },
        index=frames["grt"].index,
    )


AV_SPEC = MethodSpec(
    roles=(Role("grt", "Grt"), Role("bt", "Bt")),
    build=_av_table,
    defaults=_av_minerals,
)


@dataclass(frozen=True)
class _Holdaway2000(GrtBtCalibration):
    """Holdaway (2000) model 5AV, in the closed form of the workbook of Wu et al. (2004), T in K:

    ``T = [40198 + (0.295 - (Fb - Mb)) P - (Fc - Mc) + 22998 (X_Mg - X_Fe) + 245559 X_Al + 310990 X_Ti] /
    [7.802 + 3 R ln K_D + (Fa - Ma) + 17.396 (X_Mg - X_Fe) + dS_Al X_Al + 370.39 X_Ti]``, with P in bar, R = 8.3144,
    ``K_D = (Fe/Mg)grt / (Fe/Mg)bt``, biotite fractions of Fe2+, Mg, Al(VI) and Ti over their sum, and the AV garnet
    polynomials ``F*`` and ``M*`` of ``holdaway_garnet_polynomials``. Table 3 prints ``dS_Al = 280.306`` J/K
    (``entropy_al``, the default); the workbook has 280.396, which moves the temperature by about 0.1 C.
    """

    spec: ClassVar[MethodSpec | None] = AV_SPEC
    options: ClassVar[tuple[str, ...]] = ("entropy_al",)

    def _temperature_k(
        self,
        g: dict[str, np.ndarray],
        b: dict[str, np.ndarray],
        p_kbar: np.ndarray,
        entropy_al: float = 280.306,
        **options: Any,
    ) -> np.ndarray:
        tot = g["Fe"] + g["Mg"] + g["Mn"] + g["Ca"]
        alm, pyr, gro, sps = g["Fe"] / tot, g["Mg"] / tot, g["Ca"] / tot, g["Mn"] / tot
        poly = holdaway_garnet_polynomials(alm, pyr, gro, sps)
        s = b["Fe"] + b["Mg"] + b["AlVI"] + b["Ti"]
        x_fe, x_mg, x_al, x_ti = b["Fe"] / s, b["Mg"] / s, b["AlVI"] / s, b["Ti"] / s
        p_bar = np.asarray(p_kbar, dtype=float) * 1000.0
        num = (
            40198.0
            + (0.295 - (poly["Feb"] - poly["Mgb"])) * p_bar
            - (poly["Fec"] - poly["Mgc"])
            + 22998.0 * (x_mg - x_fe)
            + 245559.0 * x_al
            + 310990.0 * x_ti
        )
        den = (
            7.802
            + 3.0 * 8.3144 * np.log((alm / pyr) / (x_fe / x_mg))
            + (poly["Fea"] - poly["Mga"])
            + 17.396 * (x_mg - x_fe)
            + entropy_al * x_al
            + 370.39 * x_ti
        )
        return num / den


@dataclass(frozen=True)
class _KanekoMiyano(GrtBtCalibration):
    """Kaneko and Miyano (2004) eq. 10a (``case="A"``, Fe2+ of biotite) and 10b (``case="B"``, all Fe of biotite), T in K:

    ``T = [c0 + (-0.295 + 3 W_V)(P - 1) + 3 W_H + c1 (X_Mg - X_Fe) + c2 X_Al - 310990 X_Ti] /
    [c3 - 3 R ln K_D + 3 W_S + c4 (X_Mg - X_Fe) + c5 X_Al - 370.39 X_Ti]``, P in bar, R = 8.31441.

    The garnet terms ``W_H``, ``W_S``, ``W_V`` are the quadratics A5-A7 per cation site, and the factor 3 is
    the erratum (Lithos 86, 347), without which the temperatures are 32-47 C too low. Biotite fractions are
    those of the five components Fe3+, Fe2+, Mg, Al(VI) and Ti over their sum (0.98-1.01 in the paper's
    appendices); case B counts Fe3+ as Fe.
    """

    case: str = "A"
    spec: ClassVar[MethodSpec | None] = AV_SPEC
    options: ClassVar[tuple[str, ...]] = ()

    _CONSTANTS: ClassVar[dict[str, tuple[float, ...]]] = {
        "A": (-37612.9, -16234.6, -262165.9, -5.160, -12.066, -300.664),
        "B": (-38889.9, -15667.5, -256595.2, -7.880, -12.238, -309.871),
    }

    def _temperature_k(
        self,
        g: dict[str, np.ndarray],
        b: dict[str, np.ndarray],
        p_kbar: np.ndarray,
        **options: Any,
    ) -> np.ndarray:
        tot = g["Fe"] + g["Mg"] + g["Mn"] + g["Ca"]
        x_g = {k: g[k] / tot for k in ("Fe", "Mg", "Mn", "Ca")}
        w_h, w_s, w_v = kaneko_miyano_margules(
            x_g["Ca"], x_g["Mg"], x_g["Fe"], x_g["Mn"]
        )
        fe_b = b["Fe"] + (b["Fe3"] if self.case == "B" else 0.0)
        s = b["Fe3"] + b["Fe"] + b["Mg"] + b["AlVI"] + b["Ti"]
        x_fe, x_mg, x_al, x_ti = fe_b / s, b["Mg"] / s, b["AlVI"] / s, b["Ti"] / s
        k_d = (g["Fe"] / g["Mg"]) * (x_mg / x_fe)
        c = self._CONSTANTS[self.case]
        p_bar = np.asarray(p_kbar, dtype=float) * 1000.0
        num = (
            c[0]
            + (-0.295 + 3.0 * w_v) * (p_bar - 1.0)
            + 3.0 * w_h
            + c[1] * (x_mg - x_fe)
            + c[2] * x_al
            - 310990.0 * x_ti
        )
        den = (
            c[3]
            - 3.0 * 8.31441 * np.log(k_d)
            + 3.0 * w_s
            + c[4] * (x_mg - x_fe)
            + c[5] * x_al
            - 370.39 * x_ti
        )
        return num / den

    def _composition_ok(
        self, g: dict[str, np.ndarray], b: dict[str, np.ndarray]
    ) -> np.ndarray:
        tot = g["Fe"] + g["Mg"] + g["Mn"] + g["Ca"]
        return g["Mn"] / tot <= 0.04  # the paper's calibration range of garnet


_NO_LIMIT = (float("-inf"), float("inf"))

FerrySpear1978 = _FerrySpear(
    "FerrySpear1978",
    "Grt-Bt",
    "Ferry and Spear 1978, Contrib. Mineral. Petrol. 66, 113-117, eq. 1 and 7",
    (550.0, 800.0),
    default_pressure_kbar=2.07,
    kelvin_offset=273.15,
    uncertainty="accuracy +-6 C at 2.07 kbar (p. 114, Table 2); about +-50 C from +-0.01 in X_ann (p. 117)",
)
HodgesSpear1982 = _HodgesSpear(
    "HodgesSpear1982",
    "Grt-Bt",
    "Hodges and Spear 1982, Am. Mineral. 67, 1118-1134, equilibrium 1*",
    _NO_LIMIT,
    uncertainty="not stated; calibrated at one point (501 C, 3.76 kbar, Mt. Moosilauke)",
)
GangulySaxena1984 = _GangulySaxena(
    "GangulySaxena1984",
    "Grt-Bt",
    "Ganguly and Saxena 1984, Am. Mineral. 69, 88-97, eq. 12-14",
    _NO_LIMIT,
    uncertainty="about +-75 C for +-500 cal in the W values (text p. 93)",
)

Holdaway1997 = _Holdaway(
    "Holdaway1997",
    "Grt-Bt",
    "Holdaway et al. 1997, Am. Mineral. 82, 582-595, eq. 10 (preferred set of Tables 2, 3 and 5)",
    (575.0, 950.0),
    kelvin_offset=273.15,
    uncertainty="about +-25 C under optimum conditions, about 50 C by error propagation (p. 594)",
)

Holdaway2000 = _Holdaway2000(
    "Holdaway2000",
    "Grt-Bt",
    "Holdaway 2000, Am. Mineral. 85, 881-892, model 5AV (Table 3), closed form of the workbook of Wu et al. 2004",
    _NO_LIMIT,
    uncertainty="+-25 C absolute, +-15 C relative (p. 891)",
)
"""Holdaway (2000) garnet-biotite thermometer, model 5AV (AV garnet Margules model).

Takes ``grt`` and ``bt`` and **needs** ``pressure_kbar``. Option ``entropy_al`` is the entropy of the Al term in
J/K: 280.306 as printed in Table 3 (default) or 280.396 as in the authors' workbook (about 0.1 °C higher). By role
garnet has 3 % and biotite 11.6 % of the iron as Fe³⁺, biotite on 11 oxygens. ±25 °C absolute, ±15 °C relative.

Examples:
    >>> from petropandas.thermobaro import garnet_biotite as gb
    >>> gb.Holdaway2000.temperature(grt=grt, bt=bt, pressure_kbar=5)
"""

_KM_REF = (
    "Kaneko and Miyano 2004, Lithos 73, 255-269 and erratum Lithos 86, 347, eq. {eq}"
)
KanekoMiyano2004A = _KanekoMiyano(
    "KanekoMiyano2004A",
    "Grt-Bt",
    _KM_REF.format(eq="10a (Case A, Fe2+ of biotite)"),
    (550.0, 950.0),
    p_range_kbar=(2.07, 6.0),
    kelvin_offset=273.15,
    uncertainty="1 sigma 15.0 C (2 sigma +-30 C); reproduces the 47 experiments of Appendix B to rms 1.0 C",
    case="A",
)
"""Kaneko and Miyano (2004) garnet-biotite thermometer, eq. 10a (case A: Fe²⁺ of biotite), with the erratum factor 3.

Needs ``pressure_kbar``. Accepts an optional ``bt_Fe3`` column in a ``data=`` table (zero if absent); by role the
Fe³⁺ of biotite is 11.6 % of its iron (an assumption of the package, the paper's recipe is not printed).
Calibrated at 550-950 °C and 2.07-6 kbar; reproduces the 47 experiments of Appendix B to rms 1.0 °C.
"""

KanekoMiyano2004B = _KanekoMiyano(
    "KanekoMiyano2004B",
    "Grt-Bt",
    _KM_REF.format(eq="10b (Case B, Fe2+ + Fe3+ of biotite)"),
    (550.0, 950.0),
    p_range_kbar=(2.07, 6.0),
    kelvin_offset=273.15,
    uncertainty="1 sigma 14.7 C (2 sigma +-30 C); reproduces the 47 experiments of Appendix B to rms 1.0 C",
    case="B",
)
"""Kaneko and Miyano (2004) garnet-biotite thermometer, eq. 10b (case B: all iron of biotite counted as Fe), with the
erratum factor 3; inputs as for [`KanekoMiyano2004A`][petropandas.thermobaro.garnet_biotite.KanekoMiyano2004A].
"""


CALIBRATIONS = (
    FerrySpear1978,
    HodgesSpear1982,
    GangulySaxena1984,
    Holdaway1997,
    Holdaway2000,
    KanekoMiyano2004A,
    KanekoMiyano2004B,
)

__all__ = [
    "BT_COLUMNS",
    "CALIBRATIONS",
    "GRT_COLUMNS",
    "FerrySpear1978",
    "GangulySaxena1984",
    "GrtBtCalibration",
    "HodgesSpear1982",
    "Holdaway1997",
    "Holdaway2000",
    "KanekoMiyano2004A",
    "KanekoMiyano2004B",
    "compositions",
]
