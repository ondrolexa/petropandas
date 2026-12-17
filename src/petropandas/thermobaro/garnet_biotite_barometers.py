"""Garnet-biotite-plagioclase-quartz barometers of Wu, Zhang and Ren (2004).

``P(1)`` (``WuEtAl2004Mg``, the pyrope-anorthite reaction) and ``P(2)`` (``WuEtAl2004Fe``, the almandine reaction)
are empirical calibrations on 224 metapelites (1.0-11.4 kbar, 515-878 C, random error +-1.2 kbar). Both are given
at a temperature and take

* garnet: mole fractions of almandine, pyrope, grossular and spessartine (Fe as Fe²⁺),
* biotite: octahedral Fe²⁺, Mg, Al(VI) and Ti, used as fractions of their sum (11 oxygens),
* plagioclase: mole fractions of anorthite, albite and K-feldspar (``pl_An``, ``pl_Ab``, ``pl_Or``),

with the AV garnet Margules polynomials of Holdaway (2000) and the plagioclase polynomials
(``petropandas.thermobaro._activities``). The equations are those of the authors' spreadsheet (Table S2 of the
paper), which the vault transcribed and reproduced to 1e-10 for its three filled rows; the paper itself prints no
composition. The temperature comes from a garnet-biotite thermometer, ideally ``Holdaway2000``
(``solve_pt(Holdaway2000, WuEtAl2004Mg, ...)``); the workbook closes the pair with the mean of ``P(1)`` and ``P(2)``.

Garnet (3 % of Fe as Fe³⁺, 12 O) and biotite (11.6 % Fe³⁺, 11 O) follow the workbook as method defaults;
``minerals=`` overrides them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from petropandas.thermobaro._activities import (
    holdaway_garnet_polynomials,
    holdaway_plagioclase_polynomials,
)
from petropandas.thermobaro._base import MethodSpec, Role
from petropandas.thermobaro.garnet_biotite import _av_minerals
from petropandas.thermobaro.solution_models import SolutionCalibration, _col

COLUMNS = (
    "grt_Fe",
    "grt_Mg",
    "grt_Mn",
    "grt_Ca",
    "bt_Fe",
    "bt_Mg",
    "bt_Ti",
    "bt_AlVI",
    "pl_An",
    "pl_Ab",
    "pl_Or",
)
"""Columns of the table: garnet cations, biotite Fe²⁺, Mg, Ti and Al(VI), and plagioclase fractions."""


def plagioclase_fractions(p: pd.DataFrame) -> dict[str, np.ndarray]:
    """``pl_An``, ``pl_Ab``, ``pl_Or``: Ca, Na and K of a plagioclase formula as fractions of their sum.

    Args:
        p: Cations of a plagioclase (``Formula.ions``), with ``Ca{2+}``, ``Na{+}`` and ``K{+}`` columns.

    Returns:
        Dict with the three arrays.
    """
    ca, na, k = _col(p, "Ca{2+}"), _col(p, "Na{+}"), _col(p, "K{+}")
    s = ca + na + k
    return {"pl_An": ca / s, "pl_Ab": na / s, "pl_Or": k / s}


def _table(frames: dict, minerals: dict) -> pd.DataFrame:
    from petropandas.thermobaro.garnet_biotite import _av_table

    base = _av_table(frames, minerals)
    p = frames["pl"].mineral.formula(minerals["pl"]).ions
    out = base[
        ["grt_Fe", "grt_Mg", "grt_Mn", "grt_Ca", "bt_Fe", "bt_Mg", "bt_Ti", "bt_AlVI"]
    ].copy()
    for k, v in plagioclase_fractions(p).items():
        out[k] = v
    return out


SPEC = MethodSpec(
    roles=(Role("grt", "Grt"), Role("bt", "Bt"), Role("pl", "Pl")),
    build=_table,
    defaults=_av_minerals,
)


def garnet_fractions(c: dict) -> tuple[np.ndarray, ...]:
    """``(alm, pyr, gro, sps)`` mole fractions of the garnet columns of a component table.

    Args:
        c: Column arrays with ``grt_Fe``, ``grt_Mg``, ``grt_Mn`` and ``grt_Ca``.

    Returns:
        Almandine, pyrope, grossular and spessartine fractions (Fe, Mg, Ca, Mn over their sum).
    """
    tot = c["grt_Fe"] + c["grt_Mg"] + c["grt_Mn"] + c["grt_Ca"]
    return c["grt_Fe"] / tot, c["grt_Mg"] / tot, c["grt_Ca"] / tot, c["grt_Mn"] / tot


def _wu(c: dict, t_c: np.ndarray, which: str) -> np.ndarray:
    alm, pyr, gro, sps = garnet_fractions(c)
    poly = holdaway_garnet_polynomials(alm, pyr, gro, sps)
    f_a, f_b, f_c = holdaway_plagioclase_polynomials(c["pl_An"], c["pl_Ab"], c["pl_Or"])
    s = c["bt_Fe"] + c["bt_Mg"] + c["bt_AlVI"] + c["bt_Ti"]
    x_fe, x_mg, x_al, x_ti = (
        c["bt_Fe"] / s,
        c["bt_Mg"] / s,
        c["bt_AlVI"] / s,
        c["bt_Ti"] / s,
    )
    an = c["pl_An"]
    t = np.asarray(t_c, dtype=float) + 273.15
    base = 6.0 * np.log(an) + 12.0 * np.log(1.0 + an) - np.log(1259712.0)
    cn, co = 3.0 * (x_fe + x_mg - x_al), 3.0 * x_ti
    if which == "Mg":
        ln_k = (
            base
            + 3.0 * np.log(x_mg)
            - 3.0 * np.log(pyr)
            - 6.0 * np.log(gro)
            - 3.0 * np.log(x_al)
        )
        num = (
            -24450.7
            + 40.238 * t
            + 1724.62 * cn
            + 2131.139 * co
            + 0.081
            * (
                t
                * (
                    -8.3144 * ln_k
                    - 6.0 * f_a
                    + poly["Mga"]
                    + 2.0 * poly["Caa"]
                    - 788.73 * x_fe
                )
                - 6.0 * f_c
                + poly["Mgc"]
                + 2.0 * poly["Cac"]
                + 667683.0 * x_fe
            )
        )
        den = 1.0 - 0.081 * (-6.0 * f_b + poly["Mgb"] + 2.0 * poly["Cab"])
    else:
        ln_k = (
            base
            + 3.0 * np.log(x_fe)
            - 3.0 * np.log(alm)
            - 6.0 * np.log(gro)
            - 3.0 * np.log(x_al)
        )
        num = (
            -19871.0
            + 30.75 * t
            + 2317.205 * cn
            + 288.781 * co
            + 0.081
            * (
                t
                * (
                    -8.3144 * ln_k
                    - 6.0 * f_a
                    + poly["Fea"]
                    + 2.0 * poly["Caa"]
                    - 840.918 * x_fe
                    + 52.188 * x_mg
                    + 840.918 * x_al
                    + 1111.17 * x_ti
                )
                - 6.0 * f_c
                + poly["Fec"]
                + 2.0 * poly["Cac"]
                + 736677.0 * x_fe
                - 68994.0 * x_mg
                - 736677.0 * x_al
                - 932970.0 * x_ti
            )
        )
        den = 1.0 - 0.081 * (-6.0 * f_b + poly["Feb"] + 2.0 * poly["Cab"])
    return num / den / 1000.0  # bar -> kbar


_REF = "Wu, Zhang and Ren 2004, J. Metamorph. Geol. 22, 559-573, eq. {eq} (closed form of the authors' spreadsheet)"

WuEtAl2004Mg = SolutionCalibration(
    name="WuEtAl2004Mg",
    method="Grt-Bt-Pl-Qz",
    reference=_REF.format(eq="16, P(1), Mg reaction"),
    t_range_c=(515.0, 878.0),
    p_range_kbar=(1.0, 11.4),
    uncertainty="random error +-1.2 kbar (224 metapelites)",
    kind="P",
    columns=COLUMNS,
    equation=lambda c, x, **o: _wu(c, x, "Mg"),
    method_spec=SPEC,
)
"""Wu, Zhang and Ren (2004) GBPQ barometer ``P(1)``, Mg reaction (pyrope-anorthite).

Takes ``grt``, ``bt`` and ``pl`` and **needs** ``temperature_c`` (for example from
[`Holdaway2000`][petropandas.thermobaro.garnet_biotite.Holdaway2000], coupled with ``tb.solve_pt``). Calibrated on
224 metapelites at 1.0-11.4 kbar and 515-878 °C (random error 1.2 kbar).

Examples:
    >>> from petropandas.thermobaro import garnet_biotite_barometers as gbb
    >>> gbb.WuEtAl2004Mg.pressure(grt=grt, bt=bt, pl=pl, temperature_c=600)
"""


WuEtAl2004Fe = SolutionCalibration(
    name="WuEtAl2004Fe",
    method="Grt-Bt-Pl-Qz",
    reference=_REF.format(eq="17, P(2), Fe reaction"),
    t_range_c=(515.0, 878.0),
    p_range_kbar=(1.0, 11.4),
    uncertainty="random error +-1.2 kbar (224 metapelites)",
    kind="P",
    columns=COLUMNS,
    equation=lambda c, x, **o: _wu(c, x, "Fe"),
    method_spec=SPEC,
)
"""Wu, Zhang and Ren (2004) GBPQ barometer ``P(2)``, Fe reaction (almandine-anorthite); inputs as for
[`WuEtAl2004Mg`][petropandas.thermobaro.garnet_biotite_barometers.WuEtAl2004Mg].
"""


CALIBRATIONS = (WuEtAl2004Mg, WuEtAl2004Fe)
