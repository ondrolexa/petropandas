"""Garnet-muscovite thermometer and garnet-muscovite-plagioclase-quartz barometers of Wu and Zhao (2006).

* **Grt-Ms** (``WuZhao2006A``, ``WuZhao2006B``): the GM thermometer, eqs. 11a and 11b, at a given pressure.
* **Grt-Ms-Pl-Qz** (``WuZhao2006MgA``, ``WuZhao2006FeA``, ``WuZhao2006MgB``, ``WuZhao2006FeB``): the GMPQ
  barometers, eqs. 12a-12d (Mg and Fe reactions, models A and B), at a given temperature.

Model A takes all Fe of muscovite as Fe²⁺, model B half of it (``fe2`` below is 1.0 and 0.5). Inputs are the
muscovite cations on 11 oxygens (total Fe, Mg and Al(VI) = Al - (4 - Si)), garnet cations (Fe²⁺ after 3 % Fe³⁺)
and, for the barometers, the plagioclase fractions; the equations use the AV garnet polynomials of Holdaway (2000)
and the plagioclase polynomials of ``petropandas.thermobaro._activities``. The equations are those of the authors'
spreadsheet (electronic supplement of the paper), reproduced by the vault to 5e-15 on its 37 filled rows; the paper
prints no composition. The two are solved together with ``solve_pt``.

Temperature and pressure of a pair are interdependent (GM needs P, GMPQ needs T): ``tb.solve_pt(WuZhao2006A,
WuZhao2006MgA, ...)`` iterates them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from petropandas.thermobaro._activities import (
    holdaway_garnet_polynomials,
    holdaway_plagioclase_polynomials,
)
from petropandas.thermobaro._base import MethodSpec, Role
from petropandas.thermobaro.garnet_biotite_barometers import (
    garnet_fractions,
    plagioclase_fractions,
)
from petropandas.thermobaro.solution_models import SolutionCalibration, _col

GM_COLUMNS = ("grt_Fe", "grt_Mg", "grt_Mn", "grt_Ca", "ms_Fe", "ms_Mg", "ms_AlVI")
"""Columns of the Grt-Ms table: garnet cations, muscovite total Fe, Mg and Al(VI) (11 O)."""
GMPQ_COLUMNS = (*GM_COLUMNS, "pl_An", "pl_Ab", "pl_Or")
"""Columns of the Grt-Ms-Pl-Qz table: those of ``GM_COLUMNS`` and the plagioclase fractions."""


def _minerals() -> dict:
    import petropandas

    return {
        "grt": petropandas.Grt.variant(fe3=0.03),
        "ms": petropandas.Ms.variant(n_oxygens=11, fe3="none"),
    }


def _gm_table(frames: dict, minerals: dict) -> pd.DataFrame:
    g = frames["grt"].mineral.formula(minerals["grt"]).ions
    m = frames["ms"].mineral.formula(minerals["ms"]).ions
    return pd.DataFrame(
        {
            "grt_Fe": _col(g, "Fe{2+}"),
            "grt_Mg": _col(g, "Mg{2+}"),
            "grt_Mn": _col(g, "Mn{2+}"),
            "grt_Ca": _col(g, "Ca{2+}"),
            "ms_Fe": _col(m, "Fe{2+}") + _col(m, "Fe{3+}"),
            "ms_Mg": _col(m, "Mg{2+}"),
            "ms_AlVI": np.clip(
                _col(m, "Al{3+}") - (4.0 - _col(m, "Si{4+}")), 0.0, None
            ),
        },
        index=frames["grt"].index,
    )


def _gmpq_table(frames: dict, minerals: dict) -> pd.DataFrame:
    out = _gm_table(frames, minerals)
    p = frames["pl"].mineral.formula(minerals["pl"]).ions
    for k, v in plagioclase_fractions(p).items():
        out[k] = v
    return out


GM_SPEC = MethodSpec(
    roles=(Role("grt", "Grt"), Role("ms", "Ms")),
    build=_gm_table,
    defaults=_minerals,
)
GMPQ_SPEC = MethodSpec(
    roles=(Role("grt", "Grt"), Role("ms", "Ms"), Role("pl", "Pl")),
    build=_gmpq_table,
    defaults=_minerals,
)


def _gm(c: dict, p_kbar: np.ndarray, fe2: float) -> np.ndarray:
    alm, pyr, gro, sps = garnet_fractions(c)
    g = holdaway_garnet_polynomials(alm, pyr, gro, sps)
    fe, mg, al = c["ms_Fe"] * fe2, c["ms_Mg"], c["ms_AlVI"]
    s = fe + mg + al
    a, b, cc, c0, x1, x2 = (
        (2325.8, -0.1, -13.5, 0.0135, 6541.2, 1127.7)
        if fe2 == 1.0
        else (2064.7, -0.7, -9.8, 0.0098, 7077.9, 941.7)
    )
    num = (
        a
        + np.asarray(p_kbar, dtype=float) * (b + cc * (g["Feb"] - g["Mgb"]))
        - c0 * (g["Fec"] - g["Mgc"])
        - x1 * (fe - mg) / s
        - x2 * al / s
    )
    den = 1.0 + c0 * (
        3.0 * 8.3144 * np.log(alm / pyr * mg / fe) + (g["Fea"] - g["Mga"])
    )
    return num / den - 273.15


def _ln_k(c: dict, fe: np.ndarray, kind: str) -> np.ndarray:
    alm, pyr, gro, _ = garnet_fractions(c)
    mg, al = c["ms_Mg"], c["ms_AlVI"]
    s = fe + mg + al
    an = c["pl_An"]
    base = (
        6.0 * np.log(an)
        + 12.0 * np.log(1.0 + an)
        - np.log(64.0)
        - 6.0 * np.log(gro)
        - 3.0 * np.log(al / s)
    )
    if kind == "Mg":
        return base + 3.0 * np.log(mg / s) - 3.0 * np.log(pyr)
    return base + 3.0 * np.log(fe / s) - 3.0 * np.log(alm)


def _gmpq(c: dict, t_c: np.ndarray, fe2: float, which: str) -> np.ndarray:
    alm, pyr, gro, sps = garnet_fractions(c)
    g = holdaway_garnet_polynomials(alm, pyr, gro, sps)
    f_a, f_b, f_c = holdaway_plagioclase_polynomials(c["pl_An"], c["pl_Ab"], c["pl_Or"])
    t = np.asarray(t_c, dtype=float) + 273.15
    fe, mg, al = c["ms_Fe"] * fe2, c["ms_Mg"], c["ms_AlVI"]
    s = fe + mg + al
    if which == "Mg":
        k = _ln_k(c, fe, "Mg")
        co = (
            (13418.8, 17.735, 17999.1, -23800.2)
            if fe2 == 1.0
            else (13256.4, 17.69, 17790.9, -30050.4)
        )
        x_part = (co[2] * (mg - al) + co[3] * fe) / s
        gx = ("Mga", "Mgb", "Mgc")
    else:
        k = _ln_k(c, fe, "Fe")
        co = (
            (7097.2, 20.51, 17165.7, -10308.3)
            if fe2 == 1.0
            else (22397.1, 19.044, 32407.8, -25318.5)
        )
        x_part = (co[2] * (fe - al) + co[3] * mg) / s
        gx = ("Fea", "Feb", "Fec")
    num = (
        co[0]
        + co[1] * t
        + x_part
        + 0.083
        * (
            t * (-8.3144 * k - 6.0 * f_a + g[gx[0]] + 2.0 * g["Caa"])
            - 6.0 * f_c
            + g[gx[2]]
            + 2.0 * g["Cac"]
        )
    )
    den = 1.0 - 0.083 * (-6.0 * f_b + g[gx[1]] + 2.0 * g["Cab"])
    return num / den / 1000.0  # bar -> kbar


_REF = "Wu and Zhao 2006, J. Petrol. 47, 2357-2368, eq. {eq} (closed form of the authors' spreadsheet), model {m}"
_RANGE = {"t_range_c": (450.0, 760.0), "p_range_kbar": (0.8, 11.1)}


def _gm_cal(m: str, fe2: float, eq: str) -> SolutionCalibration:
    return SolutionCalibration(
        name=f"WuZhao2006{m}",
        method="Grt-Ms",
        reference=_REF.format(eq=eq, m=m),
        uncertainty="random error +-16 C",
        kind="T",
        columns=GM_COLUMNS,
        equation=lambda c, x, _f=fe2, **o: _gm(c, x, _f),
        pressure_use="required",
        method_spec=GM_SPEC,
        **_RANGE,
    )


def _gmpq_cal(which: str, m: str, fe2: float, eq: str) -> SolutionCalibration:
    return SolutionCalibration(
        name=f"WuZhao2006{which}{m}",
        method="Grt-Ms-Pl-Qz",
        reference=_REF.format(eq=eq, m=m),
        uncertainty="random error +-1.5 kbar",
        kind="P",
        columns=GMPQ_COLUMNS,
        equation=lambda c, x, _f=fe2, _w=which, **o: _gmpq(c, x, _f, _w),
        method_spec=GMPQ_SPEC,
        **_RANGE,
    )


WuZhao2006A = _gm_cal("A", 1.0, "11a")
"""Wu and Zhao (2006) garnet-muscovite thermometer, eq. 11a (model A: all Fe of muscovite is Fe²⁺).

Takes ``grt`` and ``ms`` and **needs** ``pressure_kbar``. Calibrated at 450-760 °C and 0.8-11.1 kbar (random error
16 °C). Couple it with a GMPQ barometer by ``tb.solve_pt(WuZhao2006A, WuZhao2006MgA, grt=g, ms=m, pl=p)``.

Examples:
    >>> from petropandas.thermobaro import garnet_muscovite as gm
    >>> gm.WuZhao2006A.temperature(grt=grt, ms=ms, pressure_kbar=8)
"""

WuZhao2006B = _gm_cal("B", 0.5, "11b")
"""Wu and Zhao (2006) garnet-muscovite thermometer, eq. 11b (model B: half of the Fe of muscovite is Fe²⁺).
"""

WuZhao2006MgA = _gmpq_cal("Mg", "A", 1.0, "12a (Mg reaction)")
"""Wu and Zhao (2006) GMPQ barometer, eq. 12a: Mg reaction, model A.

Takes ``grt``, ``ms`` and ``pl`` and **needs** ``temperature_c``; random error 1.5 kbar at 0.8-11.1 kbar.

Examples:
    >>> gm.WuZhao2006MgA.pressure(grt=grt, ms=ms, pl=pl, temperature_c=600)
"""

WuZhao2006FeA = _gmpq_cal("Fe", "A", 1.0, "12b (Fe reaction)")
"""Wu and Zhao (2006) GMPQ barometer, eq. 12b: Fe reaction, model A.
"""

WuZhao2006MgB = _gmpq_cal("Mg", "B", 0.5, "12c (Mg reaction)")
"""Wu and Zhao (2006) GMPQ barometer, eq. 12c: Mg reaction, model B (half of the muscovite Fe as Fe²⁺).
"""

WuZhao2006FeB = _gmpq_cal("Fe", "B", 0.5, "12d (Fe reaction)")
"""Wu and Zhao (2006) GMPQ barometer, eq. 12d: Fe reaction, model B.
"""


CALIBRATIONS = (
    WuZhao2006A,
    WuZhao2006B,
    WuZhao2006MgA,
    WuZhao2006FeA,
    WuZhao2006MgB,
    WuZhao2006FeB,
)
