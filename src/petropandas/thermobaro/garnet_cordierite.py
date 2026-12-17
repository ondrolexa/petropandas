"""Garnet-cordierite thermometer of Kaneko and Miyano (2004), eq. 13.

``T(K) = [-26144.7 + (-0.122 + W_V)(P - 1) + W_H - 80.44 (X_Mg - X_Fe)] / [-12.7094 - R ln K_D + W_S + 1.642 (X_Mg - X_Fe)]``
with P in bar, R = 8.31441, ``K_D = (Fe/Mg)grt / (Fe/Mg)crd``, ``X_Fe`` and ``X_Mg`` of cordierite as fractions of
Fe + Mg, and ``W_H``, ``W_S``, ``W_V`` the garnet terms A5-A7 per cation site. Unlike eq. 10 of the Grt-Bt
thermometer the garnet terms are used once (with the factor 3 of the erratum the temperatures come out 74-92 C
too high; the printed T_GC of 154 experiments reproduce to rms 1.0 C without it).

By role, 3 % of the iron of garnet and 1.5 % of the iron of cordierite are Fe³⁺ (method defaults;
``minerals=`` overrides them).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from petropandas.thermobaro._activities import kaneko_miyano_margules
from petropandas.thermobaro._base import MethodSpec, Role
from petropandas.thermobaro.solution_models import SolutionCalibration, _col

COLUMNS = ("grt_Fe", "grt_Mg", "grt_Mn", "grt_Ca", "crd_Fe", "crd_Mg")
"""Columns of the table: garnet cations and cordierite Fe²⁺ and Mg."""


def _minerals() -> dict[str, Any]:
    import petropandas

    return {
        "grt": petropandas.Grt.variant(fe3=0.03),
        "crd": petropandas.Crd.variant(fe3=0.015),
    }


def _table(frames: dict, minerals: dict) -> pd.DataFrame:
    g = frames["grt"].mineral.formula(minerals["grt"]).ions
    c = frames["crd"].mineral.formula(minerals["crd"]).ions
    return pd.DataFrame(
        {
            "grt_Fe": _col(g, "Fe{2+}"),
            "grt_Mg": _col(g, "Mg{2+}"),
            "grt_Mn": _col(g, "Mn{2+}"),
            "grt_Ca": _col(g, "Ca{2+}"),
            "crd_Fe": _col(c, "Fe{2+}"),
            "crd_Mg": _col(c, "Mg{2+}"),
        },
        index=frames["grt"].index,
    )


SPEC = MethodSpec(
    roles=(Role("grt", "Grt"), Role("crd", "Crd")),
    build=_table,
    defaults=_minerals,
)


def _kaneko_miyano(c: dict, p_kbar: np.ndarray) -> np.ndarray:
    tot = c["grt_Fe"] + c["grt_Mg"] + c["grt_Mn"] + c["grt_Ca"]
    w_h, w_s, w_v = kaneko_miyano_margules(
        c["grt_Ca"] / tot, c["grt_Mg"] / tot, c["grt_Fe"] / tot, c["grt_Mn"] / tot
    )
    s = c["crd_Fe"] + c["crd_Mg"]
    x_fe, x_mg = c["crd_Fe"] / s, c["crd_Mg"] / s
    k_d = (c["grt_Fe"] / c["grt_Mg"]) * (x_mg / x_fe)
    p_bar = np.asarray(p_kbar, dtype=float) * 1000.0
    num = -26144.7 + (-0.122 + w_v) * (p_bar - 1.0) + w_h - 80.44 * (x_mg - x_fe)
    den = -12.7094 - 8.31441 * np.log(k_d) + w_s + 1.642 * (x_mg - x_fe)
    return num / den - 273.15


KanekoMiyano2004 = SolutionCalibration(
    name="KanekoMiyano2004",
    method="Grt-Crd",
    reference="Kaneko and Miyano 2004, Lithos 73, 255-269, eq. 13 (garnet terms A5-A7 used once)",
    t_range_c=(650.0, 1050.0),
    p_range_kbar=(4.0, 12.0),
    uncertainty="reproduces the 154 experiments of Appendix C to rms 1.0 C and 101 natural rocks of Appendix D to 6.9 C",
    kind="T",
    columns=COLUMNS,
    equation=lambda c, x, **o: _kaneko_miyano(c, x),
    pressure_use="required",
    method_spec=SPEC,
)
"""Kaneko and Miyano (2004) garnet-cordierite thermometer, eq. 13.

Takes ``grt`` and ``crd`` and **needs** ``pressure_kbar``. By role garnet has 3 % and cordierite 1.5 % of the iron as
Fe³⁺ (``minerals=`` overrides). Calibrated at 650-1050 °C and 4-12 kbar; reproduces the printed T of 154 experiments
(Appendix C) to rms 1.0 °C and of 101 natural rocks (Appendix D) to 6.9 °C.

Examples:
    >>> from petropandas.thermobaro import garnet_cordierite as gcr
    >>> gcr.KanekoMiyano2004.temperature(grt=grt, crd=crd, pressure_kbar=5)
"""


CALIBRATIONS = (KanekoMiyano2004,)
