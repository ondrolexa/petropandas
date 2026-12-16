"""Ti-in-biotite thermometer of Henry, Guidotti and Thomson (2005).

``ln Ti = a + b T^3 + c X_Mg^3`` (T in °C, Ti in apfu on 22 oxygens with all iron as Fe2+,
``X_Mg = Mg/(Mg + Fe)``), for biotite in graphitic, peraluminous metapelites that contain ilmenite
or rutile. Equation 2 of the paper inverts it with the exponent printed as 0.333; the exact
inverse has the exponent 1/3 and is the default here (``exponent="printed"`` gives 0.333,
which is 3 to 5 °C lower).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from petropandas import _calc
from petropandas.thermobaro._base import Calibration, MethodSpec, Role, Values

BT_COLUMNS = ("bt_Ti22", "bt_XMg")
_A, _B, _C = -2.3594, 4.6482e-9, -1.7283


def bt_components(
    bt: pd.DataFrame, minerals: Mapping[str, Any] | None = None
) -> pd.DataFrame:
    """``bt_Ti22`` (Ti apfu on 22 O) and ``bt_XMg`` (Mg/(Mg+Fe), all iron as Fe2+) from biotite oxides (wt%).

    Args:
        bt: Biotite analyses, oxide columns in wt%.
        minerals: Another `Mineral` for the role ``"bt"``; default ``Bt`` (11 oxygens, so Ti is doubled).
    """
    mineral = SPEC.minerals(minerals)["bt"]
    ions = bt.mineral.formula(mineral).ions_raw
    scale = 22.0 / float(mineral.n_oxygens)
    fe = _calc.ion(ions, "Fe{2+}") + _calc.ion(ions, "Fe{3+}")
    mg = _calc.ion(ions, "Mg{2+}")
    return pd.DataFrame(
        {
            "bt_Ti22": _calc.ion(ions, "Ti{4+}") * scale,
            "bt_XMg": mg / (mg + fe),
        },
        index=bt.index,
    )


SPEC = MethodSpec(
    roles=(Role("bt", "Bt"),),
    build=lambda frames, minerals: bt_components(frames["bt"], minerals),
)


@dataclass(frozen=True)
class TiInBiotite(Calibration):
    """Ti-in-biotite; ``in_range`` needs T, Ti and X_Mg together inside the calibration."""

    spec: ClassVar[MethodSpec | None] = SPEC
    options: ClassVar[tuple[str, ...]] = ("exponent",)
    ti_range: tuple[float, float] = (0.04, 0.60)
    xmg_range: tuple[float, float] = (0.275, 1.0)

    def temperature(  # type: ignore[override]
        self,
        data: pd.DataFrame,
        *,
        pressure_kbar: Values = None,
        exponent: str = "exact",
    ) -> pd.DataFrame:
        """Temperature in °C of biotite.

        Args:
            data: Table with ``bt_Ti22`` and ``bt_XMg`` (see ``bt_components``), or give ``bt=oxides``.
            pressure_kbar: Not accepted (the equation has no pressure term; 3-6 kbar rocks).
            exponent: ``"exact"`` (1/3, the true inverse of eq. 1) or ``"printed"`` (0.333, as in eq. 2).

        Returns:
            DataFrame with ``T_C`` and ``in_range``; NaN where the equation has no positive root.
        """
        if pressure_kbar is not None:
            msg = f"{self.name} has no pressure term"
            raise ValueError(msg)
        if exponent not in ("exact", "printed"):
            msg = "exponent must be 'exact' (1/3) or 'printed' (0.333)"
            raise ValueError(msg)
        missing = [c for c in BT_COLUMNS if c not in data.columns]
        if missing:
            msg = f"data lacks column(s) {missing}; give the biotite by role, bt=..."
            raise ValueError(msg)
        ti = data["bt_Ti22"].to_numpy(dtype=float)
        y = data["bt_XMg"].to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            cube = (np.log(ti) - _A - _C * y**3) / _B
            root = np.where(cube > 0, cube, np.nan) ** (
                1.0 / 3.0 if exponent == "exact" else 0.333
            )
        ok = (
            (ti >= self.ti_range[0])
            & (ti <= self.ti_range[1])
            & (y >= self.xmg_range[0])
            & (y <= self.xmg_range[1])
        )
        return self._result(data.index, root, None, extra_ok=ok)

    def ti_at(self, t_c: Values, x_mg: Values) -> np.ndarray:
        """Ti (apfu, 22 O) of biotite at ``t_c`` (°C) and ``x_mg``; the forward direction (eq. 1)."""
        t, y = np.broadcast_arrays(
            np.asarray(t_c, dtype=float), np.asarray(x_mg, dtype=float)
        )
        return np.exp(_A + _B * t**3 + _C * y**3)


HenryEtAl2005 = TiInBiotite(
    "HenryEtAl2005",
    "Ti-in-biotite",
    "Henry, Guidotti and Thomson 2005, Am. Mineral. 90, 316-328, eq. 1-2 and Table 2",
    (480.0, 800.0),
    kelvin_offset=0.0,
    uncertainty="+-24 C (480-600 C), +-23 C (600-700 C), +-12 C (700-800 C), the spread about the fitted surface",
)

CALIBRATIONS = (HenryEtAl2005,)

__all__ = [
    "BT_COLUMNS",
    "CALIBRATIONS",
    "HenryEtAl2005",
    "TiInBiotite",
    "bt_components",
]
