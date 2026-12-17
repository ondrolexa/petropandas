"""Garnet-hornblende-plagioclase-quartz barometers of Kohn and Spear (1990).

The Mg and Fe forms of the net-transfer reaction ``6 An + 3 Tr = 2 Grs + Prp + 3 Ts + 6 Qtz`` (the Fe analogue
replaces Prp, Tr and Ts by Alm, ferroactinolite and Fe-tschermakite), ``-RT ln K = A - BT + (P - 1) C`` solved
for P at a given temperature (Kohn and Spear 1990, Table 4):

``P_Mg(bar) = [79507 + T (29.14 + 8.3144 ln K)] / 10.988`` and ``P_Fe(bar) = [35327 + T (56.09 + 8.3144 ln K)] / 11.906``,
with T in K.

The activities (pp. 93-94): garnet ``a_i = (X_i exp[(13800 - 6.28 T)(...) / RT])^3`` (the regular model of Hodges and
Spear 1982 with Mn), plagioclase ``a_An = X_An exp(610.34/T - 0.3837)``, amphibole ``a_Ts = (256/27) X_Al X_Si^3 X_Mg``
and ``a_Tr = X_Si^4 X_Mg^2`` on the T1 sites (``X_Si = (Si - 4)/4``, ``X_Al = (8 - Si)/4``; the Fe forms use
``Fe/(Fe + Mg)``); quartz is pure. R = 8.3144 J/(mol K) is not printed beside the garnet expression (assumption).

The Fe³⁺ of the amphibole follows the minimum estimate (Spear and Kimball 1984, ``Amp.variant(fe3_method="min")``)
and all iron of garnet is Fe²⁺, as in the paper's Table 2; both are the method defaults and ``minerals=`` overrides
them. The paper's Table 3 pressures themselves (from other equilibria) scatter by 0.3-0.4 kbar around the equation,
so the benchmark rows compare with the equation on the printed ``ln K``, not with the printed P.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from petropandas.thermobaro._base import MethodSpec, Role
from petropandas.thermobaro.solution_models import SolutionCalibration, _col

_R = 8.3144  # J/(mol K), assumed (not printed beside the garnet expression)

COLUMNS = (
    "grt_Fe",
    "grt_Mg",
    "grt_Mn",
    "grt_Ca",
    "pl_An",
    "amp_Si",
    "amp_Fe2",
    "amp_Mg",
)
"""Columns of the table: garnet cations, ``pl_An`` (fraction), amphibole Si, Fe²⁺ and Mg (apfu, 23 O)."""


def _minerals() -> dict[str, Any]:
    import petropandas

    return {
        "grt": petropandas.Grt.variant(fe3="none"),
        "amp": petropandas.Amp.variant(fe3_method="min"),
    }


def _table(frames: dict, minerals: dict) -> pd.DataFrame:
    g = frames["grt"].mineral.formula(minerals["grt"]).ions
    a = frames["amp"].mineral.formula(minerals["amp"]).ions
    p = frames["pl"].mineral.formula(minerals["pl"]).end_members() / 100.0
    return pd.DataFrame(
        {
            "grt_Fe": _col(g, "Fe{2+}"),
            "grt_Mg": _col(g, "Mg{2+}"),
            "grt_Mn": _col(g, "Mn{2+}"),
            "grt_Ca": _col(g, "Ca{2+}"),
            "pl_An": p["An"].to_numpy(),
            "amp_Si": _col(a, "Si{4+}"),
            "amp_Fe2": _col(a, "Fe{2+}"),
            "amp_Mg": _col(a, "Mg{2+}"),
        },
        index=frames["grt"].index,
    )


SPEC = MethodSpec(
    roles=(Role("grt", "Grt"), Role("amp", "Amp"), Role("pl", "Pl")),
    build=_table,
    defaults=_minerals,
)


def ln_k(c: dict[str, np.ndarray], t_c: np.ndarray, which: str) -> np.ndarray:
    """``ln K_eq`` of reaction 1a (``"Mg"``) or 1b (``"Fe"``), quartz at unit activity.

    Args:
        c: Column arrays of the table (``COLUMNS``).
        t_c: Temperature in °C.
        which: ``"Mg"`` or ``"Fe"``, the reaction.

    Returns:
        Natural log of the equilibrium constant from the activities of Kohn and Spear (1990, pp. 93-94).
    """
    t = np.asarray(t_c, dtype=float) + 273.15
    tot = c["grt_Fe"] + c["grt_Mg"] + c["grt_Mn"] + c["grt_Ca"]
    alm, prp, sps, grs = (
        c["grt_Fe"] / tot,
        c["grt_Mg"] / tot,
        c["grt_Mn"] / tot,
        c["grt_Ca"] / tot,
    )
    w = 13800.0 - 6.28 * t
    a_grs = (grs * np.exp(w * (prp**2 + alm * prp + prp * sps) / (_R * t))) ** 3
    a_an = c["pl_An"] * np.exp(610.34 / t - 0.3837)
    x_si = (c["amp_Si"] - 4.0) / 4.0
    x_al = (8.0 - c["amp_Si"]) / 4.0
    f_mg = c["amp_Mg"] / (c["amp_Mg"] + c["amp_Fe2"])
    f = f_mg if which == "Mg" else 1.0 - f_mg
    a_ts = (256.0 / 27.0) * x_al * x_si**3 * f
    a_tr = x_si**4 * f**2
    if which == "Mg":
        a_g = (prp * np.exp(w * (grs**2 + alm * grs + grs * sps) / (_R * t))) ** 3
    else:
        a_g = (alm * np.exp(w * (-prp * grs) / (_R * t))) ** 3
    return (
        2.0 * np.log(a_grs)
        + np.log(a_g)
        + 3.0 * np.log(a_ts)
        - 6.0 * np.log(a_an)
        - 3.0 * np.log(a_tr)
    )


def _pressure(c: dict, t_c: np.ndarray, which: str) -> np.ndarray:
    t = np.asarray(t_c, dtype=float) + 273.15
    lnk = ln_k(c, t_c, which)
    if which == "Mg":
        p_bar = (79507.0 + t * (29.14 + _R * lnk)) / 10.988
    else:
        p_bar = (35327.0 + t * (56.09 + _R * lnk)) / 11.906
    return p_bar / 1000.0


_REFERENCE = "Kohn and Spear 1990, Am. Mineral. 75, 89-96, Table 4 ({form} reaction)"

KohnSpear1990Mg = SolutionCalibration(
    name="KohnSpear1990Mg",
    method="Grt-Hbl-Pl-Qz",
    reference=_REFERENCE.format(form="Mg"),
    t_range_c=(500.0, 800.0),
    p_range_kbar=(2.5, 13.0),
    uncertainty="about +-0.4 kbar fit to the calibration data; propagated errors 0.5-2 kbar",
    kind="P",
    columns=COLUMNS,
    equation=lambda c, x, **o: _pressure(c, x, "Mg"),
    method_spec=SPEC,
)
"""Kohn and Spear (1990) Grt-Hbl-Pl-Qz barometer, Mg reaction ``6 An + 3 Tr = 2 Grs + Prp + 3 Ts + 6 Qtz``.

``P(bar) = [79507 + T (29.14 + 8.3144 ln K)] / 10.988`` with T in K. Takes ``grt``, ``amp`` and ``pl`` and **needs**
``temperature_c``. By role the garnet is all Fe²⁺ and the amphibole Fe³⁺ is the minimum estimate; ``minerals=``
overrides both. Calibrated at 500-800 °C and 2.5-13 kbar; fits the calibration data to about 0.4 kbar.

Examples:
    >>> from petropandas.thermobaro import garnet_hornblende_barometers as gh
    >>> gh.KohnSpear1990Mg.pressure(grt=grt, amp=amp, pl=pl, temperature_c=600)
"""


KohnSpear1990Fe = SolutionCalibration(
    name="KohnSpear1990Fe",
    method="Grt-Hbl-Pl-Qz",
    reference=_REFERENCE.format(form="Fe"),
    t_range_c=(500.0, 800.0),
    p_range_kbar=(2.5, 13.0),
    uncertainty="about +-0.4 kbar fit to the calibration data; propagated errors 0.5-2 kbar",
    kind="P",
    columns=COLUMNS,
    equation=lambda c, x, **o: _pressure(c, x, "Fe"),
    method_spec=SPEC,
)
"""Kohn and Spear (1990) Grt-Hbl-Pl-Qz barometer, Fe reaction (almandine, ferro-actinolite, Fe-tschermakite).

``P(bar) = [35327 + T (56.09 + 8.3144 ln K)] / 11.906`` with T in K; inputs, ranges and defaults as for
[`KohnSpear1990Mg`][petropandas.thermobaro.garnet_hornblende_barometers.KohnSpear1990Mg].
"""


CALIBRATIONS = (KohnSpear1990Mg, KohnSpear1990Fe)
