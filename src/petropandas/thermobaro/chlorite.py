"""Chlorite thermometers (chlorite + quartz + water).

The method ``Chl-Qz`` takes one analysis of chlorite; quartz and water are pure phases.

* ``BourdelleEtAl2013`` (the default): T below 350 °C and P below 4 kbar, all Fe as Fe²⁺.
* ``LanariEtAl2014Chl2``: 100-500 °C and 1-20 kbar, all Fe as Fe²⁺, needs ``pressure_kbar``.
* ``LanariEtAl2014Chl1``: takes Fe³⁺, from an Fe2O3 column of the analyses (or ``chl_Fe3`` of a ``data=``
  table) or from the option ``fe3_fraction``.

Lanari et al. (2014) print their constant with the wrong sign (eqs. 38 and 40,
``T = dH / (-R ln K - c)``); their own Figs. 8a and 9a need ``T = dH / (c - R ln K)``, which is used here.

Examples:
    >>> from petropandas.thermobaro import chlorite
    >>> chlorite.BourdelleEtAl2013.temperature(chl=chl)
    >>> chlorite.LanariEtAl2014Chl2.temperature(chl=chl, pressure_kbar=4)
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

import petropandas
from petropandas.thermobaro._base import MethodSpec, Role, Values
from petropandas.thermobaro.solution_models import SolutionCalibration, _col

CHL_COLUMNS = ("chl_Si", "chl_Al", "chl_Fe", "chl_Mg")
"""Columns of the Chl-Qz table: chlorite on 14 oxygens, ``chl_Fe`` is total iron."""
CHL_OPTIONAL_COLUMNS = ("chl_Ti", "chl_Na", "chl_K", "chl_Fe3")
"""Columns only the Lanari calibrations use (zero if absent). The table is the formula with all Fe as Fe²⁺;
``chl_Fe3`` is the part of ``chl_Fe`` that is Fe³⁺, and ``LanariEtAl2014Chl1`` renormalises with it."""
_R = 8.314  # J/(mol K)


def _minerals() -> dict:
    return {"chl": petropandas.Chl}


def _chl_table(frames: dict, minerals: dict) -> pd.DataFrame:
    m = minerals["chl"].formula(frames["chl"]).ions
    fe3 = _col(m, "Fe{3+}")
    return pd.DataFrame(
        {
            "chl_Si": _col(m, "Si{4+}"),
            "chl_Al": _col(m, "Al{3+}"),
            "chl_Fe": _col(m, "Fe{2+}") + fe3,
            "chl_Mg": _col(m, "Mg{2+}"),
            "chl_Ti": _col(m, "Ti{4+}"),
            "chl_Na": _col(m, "Na{+}"),
            "chl_K": _col(m, "K{+}"),
            "chl_Fe3": fe3,
        },
        index=frames["chl"].index,
    )


CHL_SPEC = MethodSpec(
    roles=(Role("chl", "Chl"),),
    build=_chl_table,
    defaults=_minerals,
)


def _bourdelle(c: dict) -> np.ndarray:
    al4 = 4.0 - c["chl_Si"]
    al6 = c["chl_Al"] - al4
    xmg = c["chl_Mg"] / (c["chl_Mg"] + c["chl_Fe"])
    xsi_t2, xal_t2 = (c["chl_Si"] - 2.0) / 2.0, al4 / 2.0
    al23, al14, vac = al6 - al4, al4, (al6 - al4) / 2.0
    xal23, xmg23 = al23 / 4.0, (4.0 - al23) / 4.0 * xmg
    xal14, xvac, xmg14 = al14 / 2.0, vac / 2.0, (2.0 - al14 - vac) / 2.0 * xmg
    a_chls = xsi_t2**2 * xmg23**4 * xmg14**2
    a_am = xal_t2**2 * xmg23**4 * xal14**2
    a_sud = 256.0 * xsi_t2 * xal_t2 * xal14 * xvac * xmg23**2 * xal23**2
    log_k = 3.0 * np.log10(a_am) - np.log10(a_chls) - 3.0 * np.log10(a_sud)
    return 9400.0 / (23.40 - log_k) - 273.15


def _lanari_ln_k(si, ti, al, fe2, fe3, mg, na, k) -> np.ndarray:
    """ln K = ln(a_ames^4 / (a_clin^2 a_sud^3)), eqs. 13-24 and 34."""
    al4 = 4.0 - si - ti
    al6 = al - al4
    x = fe2 / (fe2 + mg)
    z = (al6 - al4 + fe3 - na - k) / 2.0
    y = al6 - 2.0 * z - (1.0 - fe3)  # Al on M1, Al on M4 = 1 - Fe3+
    mg23, al23 = (1.0 - x) * (1.0 - z / 2.0), z / 2.0
    mg1 = (1.0 - x) * (1.0 - y - z)
    al_t2, si_t2 = 1.0 - (1.0 - y) / 2.0, (1.0 - y) / 2.0
    a_ames = mg23**4 * y * al_t2**2
    a_clin = 4.0 * mg23**4 * mg1 * al_t2 * si_t2
    a_sud = 64.0 * al23**2 * mg23**2 * z * al_t2 * si_t2
    return np.log(a_ames**4 / (a_clin**2 * a_sud**3))


def _chl1(c: dict, fe3_fraction: float | None = None) -> np.ndarray:
    fe, fe3 = c["chl_Fe"], c["chl_Fe3"]
    if fe3_fraction is not None:
        if not 0.0 <= fe3_fraction <= 1.0:
            msg = f"fe3_fraction is Fe3+/Fe(total) in [0, 1], not {fe3_fraction!r}"
            raise ValueError(msg)
        fe3 = fe3_fraction * fe
    elif not np.any(fe3 > 0):
        warnings.warn(
            "LanariEtAl2014Chl1: no Fe3+ given, so all Fe is Fe2+; give Fe2O3 or fe3_fraction, "
            "or use LanariEtAl2014Chl2",
            UserWarning,
            stacklevel=3,
        )
    # the table is the all-Fe2+ formula; with Fe3+ the same 28 charges hold fewer cations
    scale = 28.0 / (28.0 + fe3)
    si, ti, al, fe, fe3, mg, na, k = (
        scale * v
        for v in (
            c["chl_Si"],
            c["chl_Ti"],
            c["chl_Al"],
            fe,
            fe3,
            c["chl_Mg"],
            c["chl_Na"],
            c["chl_K"],
        )
    )
    ln_k = _lanari_ln_k(si, ti, al, fe - fe3, fe3, mg, na, k)
    return 172341.0 / (315.149 - _R * ln_k) - 273.15


def _chl2(c: dict, p_kbar: Values) -> np.ndarray:
    ln_k = _lanari_ln_k(
        c["chl_Si"],
        c["chl_Ti"],
        c["chl_Al"],
        c["chl_Fe"],
        0.0,
        c["chl_Mg"],
        c["chl_Na"],
        c["chl_K"],
    )
    return (203093.0 + 4996.99 * np.asarray(p_kbar)) / (455.782 - _R * ln_k) - 273.15


BourdelleEtAl2013 = SolutionCalibration(
    name="BourdelleEtAl2013",
    method="Chl-Qz",
    reference="Bourdelle et al. 2013, Contrib. Mineral. Petrol. 165, 723-735, eq. 7",
    uncertainty="+-30 C at low T, +-50-60 C above 300 C",
    t_range_c=(-np.inf, 350.0),
    p_range_kbar=(-np.inf, 4.0),
    kind="T",
    columns=CHL_COLUMNS,
    equation=lambda c, x, **o: _bourdelle(c),
    method_spec=CHL_SPEC,
)
"""Bourdelle et al. (2013) chlorite + quartz thermometer for diagenetic to low grade conditions, eq. 7.

Takes ``chl``; all Fe is Fe²⁺ and Ti is neglected. Analyses with Al(VI) below Al(IV), that is without a vacancy,
give no temperature.

Examples:
    >>> from petropandas.thermobaro import chlorite
    >>> chlorite.BourdelleEtAl2013.temperature(chl=chl)
"""

LanariEtAl2014Chl1 = SolutionCalibration(
    name="LanariEtAl2014Chl1",
    method="Chl-Qz",
    reference="Lanari et al. 2014, Contrib. Mineral. Petrol. 167, 968, eq. 38 with the sign corrected",
    uncertainty="not printed (the authors plot +-50 C)",
    t_range_c=(-np.inf, np.inf),
    p_range_kbar=(-np.inf, np.inf),
    kind="T",
    columns=CHL_COLUMNS,
    optional_columns=CHL_OPTIONAL_COLUMNS,
    equation=lambda c, x, **o: _chl1(c, **o),
    option_names=("fe3_fraction",),
    method_spec=CHL_SPEC,
)
"""Lanari et al. (2014) Chl(1) thermometer, which needs the Fe³⁺ content of chlorite; no pressure term.

Fe³⁺ comes from an ``Fe2O3`` column of the analyses (``chl_Fe3`` of a table) or from the option
``fe3_fraction`` (Fe³⁺/Fe total). Either way the formula is renormalised to 28 charges with the Fe³⁺, which
``Chl.formula`` alone does not do. A ``UserWarning`` says when neither is given. The paper prints no range for Chl(1).

Examples:
    >>> from petropandas.thermobaro import chlorite
    >>> chlorite.LanariEtAl2014Chl1.temperature(chl=chl, fe3_fraction=0.2)
"""

LanariEtAl2014Chl2 = SolutionCalibration(
    name="LanariEtAl2014Chl2",
    method="Chl-Qz",
    reference="Lanari et al. 2014, Contrib. Mineral. Petrol. 167, 968, eq. 40 with the sign corrected",
    uncertainty="not printed (the authors plot +-50 C)",
    t_range_c=(100.0, 500.0),
    p_range_kbar=(1.0, 20.0),
    kind="T",
    columns=CHL_COLUMNS,
    optional_columns=CHL_OPTIONAL_COLUMNS,
    equation=lambda c, x, **o: _chl2(c, x),
    pressure_use="required",
    method_spec=CHL_SPEC,
)
"""Lanari et al. (2014) Chl(2) thermometer: all Fe as Fe²⁺, needs ``pressure_kbar``.

Examples:
    >>> from petropandas.thermobaro import chlorite
    >>> chlorite.LanariEtAl2014Chl2.temperature(chl=chl, pressure_kbar=4)
"""


CALIBRATIONS = (BourdelleEtAl2013, LanariEtAl2014Chl1, LanariEtAl2014Chl2)
