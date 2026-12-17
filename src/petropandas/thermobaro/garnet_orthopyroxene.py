"""Garnet-orthopyroxene thermometer and barometers.

* **Grt-Opx** (``Harley1984``): Fe-Mg exchange, eq. 11 of Harley (1984a), a thermometer with a pressure term.
* **Grt-Opx-Pl-Qz** (``PerkinsChipera1985Mg``, ``PerkinsChipera1985Fe``): the barometers of Perkins and Chipera
  (1985, eqs. 16 and 17) for ``3 En + 3 An = Gr + 2 Py + 3 Qz`` and its Fe analogue, at a given temperature.

Garnet is normalised on 12 oxygens, orthopyroxene on 6 and the Fe of both is taken as Fe²⁺ plus Fe³⁺ of the
mineral's formula (as the other garnet methods do). The barometers take the ideal two-site activities of
enstatite and ferrosilite of Wood and Banno (1973) from the orthopyroxene formula, the garnet activities from
the Wohl model of Ganguly and Saxena (1984) and the plagioclase activity from Newton (1983)
(see ``petropandas.thermobaro._activities``); a table may also give ``opx_aEn`` and ``opx_aFs`` directly,
as Perkins and Chipera print them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from petropandas.thermobaro._activities import (
    R_CAL,
    garnet_activities_gs1984,
    opx_two_site_activities,
    plagioclase_an_newton1983,
)
from petropandas.thermobaro._base import MethodSpec, Role
from petropandas.thermobaro.solution_models import SolutionCalibration, _col

_ANY = (-np.inf, np.inf)

GRT_OPX_COLUMNS = ("grt_Fe", "grt_Mg", "grt_Mn", "grt_Ca", "opx_Fe", "opx_Mg")
"""Columns of the Grt-Opx table: cations of garnet and orthopyroxene (Fe²⁺ + Fe³⁺, Mg, Mn, Ca)."""
GRT_OPX_PL_COLUMNS = (
    "grt_Fe",
    "grt_Mg",
    "grt_Mn",
    "grt_Ca",
    "pl_An",
    "opx_aEn",
    "opx_aFs",
)
"""Columns of the Grt-Opx-Pl-Qz table: garnet cations, ``pl_An`` and the orthopyroxene activities ``opx_aEn``, ``opx_aFs``."""


def _grt_columns(g: pd.DataFrame) -> dict[str, np.ndarray]:
    return {
        "grt_Fe": _col(g, "Fe{2+}") + _col(g, "Fe{3+}"),
        "grt_Mg": _col(g, "Mg{2+}"),
        "grt_Mn": _col(g, "Mn{2+}"),
        "grt_Ca": _col(g, "Ca{2+}"),
    }


def _grt_opx_table(frames: dict, minerals: dict) -> pd.DataFrame:
    g = frames["grt"].mineral.formula(minerals["grt"]).ions_raw
    o = frames["opx"].mineral.formula(minerals["opx"]).ions_raw
    return pd.DataFrame(
        {
            **_grt_columns(g),
            "opx_Fe": _col(o, "Fe{2+}") + _col(o, "Fe{3+}"),
            "opx_Mg": _col(o, "Mg{2+}"),
        },
        index=frames["grt"].index,
    )


def _grt_opx_pl_table(frames: dict, minerals: dict, fe: str = "total") -> pd.DataFrame:
    if fe not in ("total", "fe2"):
        msg = "fe must be 'total' or 'fe2'"
        raise ValueError(msg)
    g = frames["grt"].mineral.formula(minerals["grt"]).ions_raw
    o = frames["opx"].mineral.formula(minerals["opx"]).ions_raw
    p = frames["pl"].mineral.formula(minerals["pl"]).end_members() / 100.0
    n = len(frames["grt"])
    fe3 = _col(o, "Fe{3+}")
    fe2 = _col(o, "Fe{2+}") + (fe3 if fe == "total" else 0.0)
    al_iv = np.clip(2.0 - _col(o, "Si{4+}"), 0.0, None)
    a_en, a_fs = opx_two_site_activities(
        _col(o, "Ca{2+}"),
        _col(o, "Na{+}"),
        _col(o, "Mn{2+}"),
        np.clip(_col(o, "Al{3+}") - al_iv, 0.0, None),
        _col(o, "Cr{3+}"),
        _col(o, "Ti{4+}"),
        np.zeros(n) if fe == "total" else fe3,
        _col(o, "Mg{2+}"),
        fe2,
    )
    return pd.DataFrame(
        {
            **_grt_columns(g),
            "pl_An": p["An"].to_numpy(),
            "opx_aEn": a_en,
            "opx_aFs": a_fs,
        },
        index=frames["grt"].index,
    )


GRT_OPX_SPEC = MethodSpec(
    roles=(Role("grt", "Grt"), Role("opx", "Opx")), build=_grt_opx_table
)
GRT_OPX_PL_SPEC = MethodSpec(
    roles=(Role("grt", "Grt"), Role("opx", "Opx"), Role("pl", "Pl")),
    build=_grt_opx_pl_table,
    options=("fe",),
)


def _harley(c: dict, p_kbar: np.ndarray) -> np.ndarray:
    """Eq. 11: ``T(K) = (3740 + 1400 X_gr + 22.86 P) / (R ln K_D + 1.96)``, returned in °C with the printed 273."""
    tot = c["grt_Fe"] + c["grt_Mg"] + c["grt_Mn"] + c["grt_Ca"]
    x_gr = c["grt_Ca"] / tot
    k_d = (c["grt_Fe"] / c["grt_Mg"]) / (c["opx_Fe"] / c["opx_Mg"])
    return (3740.0 + 1400.0 * x_gr + 22.86 * p_kbar) / (
        R_CAL * np.log(k_d) + 1.96
    ) - 273.0


Harley1984 = SolutionCalibration(
    name="Harley1984",
    method="Grt-Opx",
    reference="Harley 1984, Contrib. Mineral. Petrol. 86, 359-373, eq. 11 (experiments in CFMAS)",
    t_range_c=(800.0, 1200.0),
    p_range_kbar=(5.0, 30.0),
    kelvin_offset=273.0,
    uncertainty="not stated; eq. 11 reproduces the 24 printed T_calc of Table 2 to 0.1 K and the run temperatures within 55 K",
    kind="T",
    columns=GRT_OPX_COLUMNS,
    equation=lambda c, x, **o: _harley(c, x),
    pressure_use="required",
    method_spec=GRT_OPX_SPEC,
)
"""Harley (1984) garnet-orthopyroxene Fe-Mg thermometer, eq. 11.

``T(K) = (3740 + 1400 X_gr + 22.86 P) / (R ln K_D + 1.96)`` with P in kbar, R = 1.9872 cal/(mol K) and the printed 273
in the conversion to °C. Takes the phases ``grt`` and ``opx`` and **needs** ``pressure_kbar``. Calibrated at 800-1200 °C
and 5-30 kbar in CFMAS (``in_range`` flags values outside); reproduces the 24 runs of Table 2 to 0.1 K.

Examples:
    >>> from petropandas.thermobaro import garnet_orthopyroxene as go
    >>> go.Harley1984.temperature(grt=grt, opx=opx, pressure_kbar=10)
"""


def _perkins_chipera(c: dict, t_c: np.ndarray, which: str) -> np.ndarray:
    t_c = np.asarray(t_c, dtype=float)
    t_k = t_c + 273.15
    a = garnet_activities_gs1984(
        c["grt_Ca"], c["grt_Mg"], c["grt_Fe"], c["grt_Mn"], t_k
    )
    a_an = plagioclase_an_newton1983(c["pl_An"], t_k)
    if which == "Mg":  # eq. 16
        ln_k = np.log(c["opx_aEn"] ** 3 * a_an**3 / (a["Gr"] * a["Py"] ** 2))
        return 6.1346 - 0.3471 * ln_k + 0.0136 * t_c - 0.001140 * t_c * ln_k
    ln_k = np.log(c["opx_aFs"] ** 3 * a_an**3 / (a["Gr"] * a["Alm"] ** 2))  # eq. 17
    return 0.0630 - 0.3482 * ln_k + 0.0143 * t_c - 0.000997 * t_c * ln_k


_PC_REFERENCE = (
    "Perkins and Chipera 1985, Contrib. Mineral. Petrol. 89, 69-80, eq. {eq}"
)

PerkinsChipera1985Mg = SolutionCalibration(
    name="PerkinsChipera1985Mg",
    method="Grt-Opx-Pl-Qz",
    reference=_PC_REFERENCE.format(eq="16 (En-Py reaction)"),
    t_range_c=_ANY,
    uncertainty="fit to the thermodynamic solution within 0.05 kbar; the Table 8 pressures are reproduced to 0.09 kbar",
    kind="P",
    columns=GRT_OPX_PL_COLUMNS,
    equation=lambda c, x, **o: _perkins_chipera(c, x, "Mg"),
    method_spec=GRT_OPX_PL_SPEC,
)
"""Perkins and Chipera (1985) barometer for the Mg reaction ``3 En + 3 An = Gr + 2 Py + 3 Qz`` (En = Mg₂Si₂O₆), eq. 16.

``P(kbar) = 6.1346 - 0.3471 ln K + 0.0136 T - 0.001140 T ln K`` with T in °C and
``K = a_En^3 a_An^3 / (a_Gr a_Py^2)``. Takes ``grt``, ``opx`` and ``pl`` and **needs** ``temperature_c``. Garnet
activities come from the Wohl model of Ganguly and Saxena (1984) without ternary terms, plagioclase from Newton (1983),
orthopyroxene from the ideal two-site model (option ``fe="total"`` or ``"fe2"``). Reproduces the 13 pressures of
Table 8 to 0.09 kbar.

Examples:
    >>> go.PerkinsChipera1985Mg.pressure(grt=grt, opx=opx, pl=pl, temperature_c=700)
"""


PerkinsChipera1985Fe = SolutionCalibration(
    name="PerkinsChipera1985Fe",
    method="Grt-Opx-Pl-Qz",
    reference=_PC_REFERENCE.format(eq="17 (Fs-Alm reaction)"),
    t_range_c=_ANY,
    uncertainty="fit to the thermodynamic solution within 0.05 kbar; the Table 8 pressures are reproduced to 0.20 kbar",
    kind="P",
    columns=GRT_OPX_PL_COLUMNS,
    equation=lambda c, x, **o: _perkins_chipera(c, x, "Fe"),
    method_spec=GRT_OPX_PL_SPEC,
)
"""Perkins and Chipera (1985) barometer for the Fe reaction ``3 Fs + 3 An = Gr + 2 Alm + 3 Qz``, eq. 17.

``P(kbar) = 0.0630 - 0.3482 ln K + 0.0143 T - 0.000997 T ln K`` with T in °C and ``K = a_Fs^3 a_An^3 / (a_Gr a_Alm^2)``.
Same inputs and activity models as [`PerkinsChipera1985Mg`][petropandas.thermobaro.garnet_orthopyroxene.PerkinsChipera1985Mg];
reproduces the 13 pressures of Table 8 to 0.20 kbar.
"""


CALIBRATIONS = (Harley1984, PerkinsChipera1985Mg, PerkinsChipera1985Fe)
