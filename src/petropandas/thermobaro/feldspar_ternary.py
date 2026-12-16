"""Ternary-feldspar two-feldspar thermometers: Fuhrman and Lindsley (1988), Green and Usdansky (1986) and Benisek et al. (2004).

A plagioclase and an alkali feldspar are in equilibrium when the activities of the three components agree,
``a_i(plagioclase) = a_i(alkali feldspar)`` for ``i`` = Ab, Or, An (eqs. 7-9 of Fuhrman and Lindsley). Each
component gives its own temperature, ``T_Ab``, ``T_Or`` and ``T_An``, as the root of that equality; a pair that
is in equilibrium gives three similar temperatures. Every calibration returns all three, their ``spread`` (eq. 14
of Fuhrman and Lindsley, ``|T_Ab - T_Or| + |T_Or - T_An| + |T_An - T_Ab|``) and ``T_C``, chosen by the option
``use`` (``"mean"`` of the three, the default, or ``"Ab"``, ``"Or"``, ``"An"``).

The activity model is the same in all three: the ideal part with Al avoidance (Fuhrman and Lindsley eqs. 11-13) and
the seven Margules parameters of the ternary Wohl form, ``W = W_H - T W_S + P W_V`` (J/mol, K, bar), which differ.
They are the parameters of Table 1 of Fuhrman and Lindsley (1988) (``FuhrmanLindsley1988`` and ``GreenUsdansky1986``)
and Table 1 of Benisek et al. (2004) (``Benisek2004``, the Al-avoidance set). Benisek et al. also take celsian
(``pl_Cn``, ``afs_Cn``, optional) into the Al-avoidance factors and the Or activity; Sr feldspar is not offered.

Notes of the sources, recorded where they matter:

* Eq. 5 of Fuhrman and Lindsley prints ``(1 - X_An)^2`` where eqs. 11-13 need ``(1 + X_An)^2``; the latter is used.
* R (8.3145 J/(mol K)) and the unit of P (bar) are not printed; bar reproduces the Green and Usdansky columns best.
* The composition search of Fuhrman and Lindsley (Appendix 1, hexagons of +-2 mol%) is **not** implemented, so the
  temperatures are those of the compositions given; the "this study" columns of their Tables 3 and 4 come from the
  adjusted compositions and do not reproduce with the Fuhrman and Lindsley parameters. The Green and Usdansky
  columns and the Benisek et al. (2004) Table 4 do.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from petropandas.thermobaro._base import MethodSpec, Role
from petropandas.thermobaro.solution_models import _ANY, SolutionCalibration, _bisect

_R = 8.3145  # J/(mol K), not printed (assumption)

#: (W_H J/mol, W_S J/(mol K), W_V J/(mol bar)); keys follow the order of the Benisek et al. equations
FL88 = {
    "AbOr": (18810.0, 10.3, 0.394),
    "OrAb": (27320.0, 10.3, 0.394),
    "AbAn": (28226.0, 0.0, 0.0),
    "AnAb": (8471.0, 0.0, 0.0),
    "AnOr": (52468.0, 0.0, -0.120),
    "OrAn": (47396.0, 0.0, 0.0),
    "AbOrAn": (8700.0, 0.0, -1.094),
}
GU86 = {
    "AbOr": (18810.0, 10.3, 0.364),
    "OrAb": (27320.0, 10.3, 0.364),
    "AbAn": (28230.0, 0.0, 0.0),
    "AnAb": (8473.0, 0.0, 0.0),
    "AnOr": (-65407.0, -114.104, 2.1121),
    "OrAn": (65305.0, 12.537, 0.0),
    "AbOrAn": (0.0, 0.0, 0.0),
}
B04 = {
    "AbOr": (19550.0, 10.5, 0.327),
    "OrAb": (22820.0, 6.3, 0.461),
    "AbAn": (31000.0, 4.5, 0.069),
    "AnAb": (9800.0, -1.7, -0.049),
    "OrAn": (90600.0, 29.5, -0.257),
    "AnOr": (60300.0, 11.2, -0.210),
    "AbOrAn": (8000.0, 0.0, -0.467),
}

COLUMNS = ("pl_Ab", "pl_Or", "pl_An", "afs_Ab", "afs_Or", "afs_An")
OPTIONAL_COLUMNS = ("pl_Cn", "afs_Cn")


def _table(frames: dict, minerals: dict) -> pd.DataFrame:
    """Ab, Or and An mole fractions (end-members of ``Pl`` and ``Kfs``, % / 100) of both feldspars."""
    a = frames["afs"].mineral.formula(minerals["afs"]).end_members() / 100.0
    p = frames["pl"].mineral.formula(minerals["pl"]).end_members() / 100.0

    def col(df: pd.DataFrame, k: str) -> np.ndarray:
        # an end-member column is absent when the feldspar has none of it (e.g. no CaO)
        return df[k].to_numpy(dtype=float) if k in df.columns else np.zeros(len(df))

    return pd.DataFrame(
        {
            "pl_Ab": col(p, "Ab"),
            "pl_Or": col(p, "Or"),
            "pl_An": col(p, "An"),
            "afs_Ab": col(a, "Ab"),
            "afs_Or": col(a, "Or"),
            "afs_An": col(a, "An"),
        },
        index=frames["afs"].index,
    )


SPEC = MethodSpec(roles=(Role("afs", "Kfs"), Role("pl", "Pl")), build=_table)


def _w(par: dict, t: np.ndarray, p_bar: np.ndarray) -> dict[str, np.ndarray]:
    return {k: h - t * s + p_bar * v for k, (h, s, v) in par.items()}


def _ln_gamma(i: str, ab, orr, an, w: dict, t) -> np.ndarray:
    """Excess part of ln a_i (eqs. 11-13 of Fuhrman and Lindsley; W in J/mol)."""
    wab_or, wor_ab, wab_an, wan_ab = w["AbOr"], w["OrAb"], w["AbAn"], w["AnAb"]
    wor_an, wan_or, wt = w["OrAn"], w["AnOr"], w["AbOrAn"]
    if i == "Ab":
        c = orr * an * (0.5 - ab)
        s = (
            wor_ab * (2 * ab * orr * (1 - ab) + c)
            + wab_or * (orr**2 * (1 - 2 * ab) + c)
            + wab_an * (an**2 * (1 - 2 * ab) + c)
            + wan_ab * (2 * an * ab * (1 - ab) + c)
            + wor_an * orr * an * (0.5 - ab - 2 * an)
            + wan_or * orr * an * (0.5 - ab - 2 * orr)
            + wt * orr * an * (1 - 2 * ab)
        )
    elif i == "Or":
        c = ab * an * (0.5 - orr)
        s = (
            wor_ab * (ab**2 * (1 - 2 * orr) + c)
            + wab_or * (2 * ab * orr * (1 - orr) + c)
            + wab_an * ab * an * (0.5 - orr - 2 * an)
            + wan_ab * ab * an * (0.5 - orr - 2 * ab)
            + wor_an * (an**2 * (1 - 2 * orr) + c)
            + wan_or * (2 * orr * an * (1 - orr) + c)
            + wt * an * ab * (1 - 2 * orr)
        )
    else:
        c = ab * orr * (0.5 - an)
        s = (
            wor_ab * ab * orr * (0.5 - an - 2 * ab)
            + wab_or * ab * orr * (0.5 - an - 2 * orr)
            + wab_an * (2 * ab * an * (1 - an) + c)
            + wan_ab * (ab**2 * (1 - 2 * an) + c)
            + wor_an * (2 * orr * an * (1 - an) + c)
            + wan_or * (orr**2 * (1 - 2 * an) + c)
            + wt * orr * ab * (1 - 2 * an)
        )
    return s / (_R * t)


def _ln_a(i: str, ab, orr, an, cn, t, p_bar, par: dict, with_cn: bool) -> np.ndarray:
    """ln of the activity of component ``i``: Al-avoidance ideal part, ``X_Or + X_Cn`` for Or, plus the excess part."""
    x_or = orr + (cn if with_cn else 0.0)
    a = an + (
        cn if with_cn else 0.0
    )  # eqs. 9-10 of Benisek et al.: X_An + X_SrF + X_Cn in the Al-avoidance factors
    delta = {
        "Ab": (1 + a) * (1 - a),
        "Or": (1 + a) * (1 - a),
        "An": 0.25 * (1 + a) ** 2,
    }[i]
    x = {"Ab": ab, "Or": x_or, "An": an}[i]
    return np.log(x * delta) + _ln_gamma(i, ab, x_or, an, _w(par, t, p_bar), t)


def _make_equation(par: dict, with_cn: bool):
    def equation(c: dict, p_kbar: np.ndarray, use: str = "mean", **_: Any):
        if use not in ("mean", "Ab", "Or", "An"):
            msg = "use must be 'mean', 'Ab', 'Or' or 'An'"
            raise ValueError(msg)
        p_bar = np.broadcast_to(
            np.asarray(p_kbar, dtype=float) * 1000.0, c["pl_Ab"].shape
        )
        shape = c["pl_Ab"].shape
        cn_p, cn_a = c.get("pl_Cn", 0.0), c.get("afs_Cn", 0.0)
        temps = {}
        for i in ("Ab", "Or", "An"):

            def f(t: np.ndarray, i: str = i) -> np.ndarray:
                return _ln_a(
                    i, c["pl_Ab"], c["pl_Or"], c["pl_An"], cn_p, t, p_bar, par, with_cn
                ) - _ln_a(
                    i,
                    c["afs_Ab"],
                    c["afs_Or"],
                    c["afs_An"],
                    cn_a,
                    t,
                    p_bar,
                    par,
                    with_cn,
                )

            temps[i] = _bisect(f, 573.15, 1773.15, shape) - 273.15
        spread = (
            np.abs(temps["Ab"] - temps["Or"])
            + np.abs(temps["Or"] - temps["An"])
            + np.abs(temps["An"] - temps["Ab"])
        )
        t_c = (
            (temps["Ab"] + temps["Or"] + temps["An"]) / 3.0
            if use == "mean"
            else temps[use]
        )
        extra = {
            "T_Ab": temps["Ab"],
            "T_Or": temps["Or"],
            "T_An": temps["An"],
            "spread": spread,
        }
        return t_c, extra

    return equation


def _calibration(
    name: str,
    reference: str,
    par: dict,
    t_range: tuple,
    uncertainty: str,
    with_cn: bool,
):
    return SolutionCalibration(
        name=name,
        method="Two-Feldspar",
        reference=reference,
        t_range_c=t_range,
        kelvin_offset=273.15,
        uncertainty=uncertainty,
        columns=COLUMNS,
        optional_columns=OPTIONAL_COLUMNS if with_cn else (),
        equation=_make_equation(par, with_cn),
        pressure_use="required",
        option_names=("use",),
        method_spec=SPEC,
    )


FuhrmanLindsley1988 = _calibration(
    "FuhrmanLindsley1988",
    "Fuhrman and Lindsley 1988, Am. Mineral. 73, 201-215, eqs. 7-14 and Table 1 (without the composition search)",
    FL88,
    (750.0, 900.0),
    "about +-40 C including analytical uncertainty, concordant pair spread < 80 C (pp. 209, 213)",
    False,
)
GreenUsdansky1986 = _calibration(
    "GreenUsdansky1986",
    "Green and Usdansky 1986 parameters as tabulated in Table 1 of Fuhrman and Lindsley 1988, Am. Mineral. 73, 201-215",
    GU86,
    _ANY,
    "not stated; T_Ab reproduces the Green-Usdansky columns of Tables 3 and 4 of Fuhrman and Lindsley",
    False,
)
Benisek2004 = _calibration(
    "Benisek2004",
    "Benisek et al. 2004, Am. Mineral. 89, 1496-1504, eqs. 1-5, 9-14 and Table 1 (Al-avoidance set)",
    B04,
    (650.0, 950.0),
    "Monte Carlo 915 +- 19 C for sample 391a (p. 1501); T_An needs the An content of the alkali feldspar",
    True,
)

CALIBRATIONS = (FuhrmanLindsley1988, GreenUsdansky1986, Benisek2004)

__all__ = [
    "CALIBRATIONS",
    "COLUMNS",
    "OPTIONAL_COLUMNS",
    "Benisek2004",
    "FuhrmanLindsley1988",
    "GreenUsdansky1986",
]
