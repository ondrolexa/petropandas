"""Olivine-liquid and orthopyroxene-liquid saturation thermometers of Beattie (1993, Contrib. Mineral. Petrol. 115, 103-111).

The temperature at which a liquid (glass) is saturated in an olivine component ``M2SiO4`` or an orthopyroxene
component ``M2Si2O6`` follows from the liquid alone (equations 10 and 11): the partition coefficient of the
component between mineral and liquid is not measured but calculated from the liquid (equations 12 and 13), so no
mineral analysis is needed. ``M`` is Mg by default (the best constrained: 9.8 and 11.2 K average error); ``component``
selects Fe or Mn (and Co, Ni for olivine).

The liquid is a table of oxide columns in wt% (``SiO2``, ``TiO2``, ``Al2O3``, ``FeO`` (all iron as Fe2+), ``MnO``,
``MgO``, ``CaO``, ``Na2O``, ``K2O``; ``CoO`` and ``NiO`` where present; an absent oxide counts as zero). The paper's cation fractions are of single-cation
components (``AlO1.5``, ``NaO0.5``, ``KO0.5``) normalised to one, and are built here. Pressure is in kbar (default 1 atm,
which makes the volume term vanish); a component without a fusion volume in Table 2 (Mn, Co, Ni) takes none.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from petropandas.thermobaro._base import Calibration, MethodSpec, Role, Values, resolve

#: oxide -> (cation, formula weight, cations per formula unit of the single-cation component)
_COMPONENTS = {
    "SiO2": ("Si", 60.08, 1),
    "TiO2": ("Ti", 79.9, 1),
    "Al2O3": ("Al", 101.96, 2),
    "FeO": ("Fe", 71.85, 1),
    "MnO": ("Mn", 70.94, 1),
    "MgO": ("Mg", 40.3, 1),
    "CaO": ("Ca", 56.08, 1),
    "Na2O": ("Na", 61.98, 2),
    "K2O": ("K", 94.2, 2),
    "CoO": ("Co", 74.93, 1),
    "NiO": ("Ni", 74.69, 1),
}
LIQUID_COLUMNS = ("SiO2", "TiO2", "Al2O3", "FeO", "MnO", "MgO", "CaO", "Na2O", "K2O")
_NM = ("Mg", "Fe", "Ca", "Mn", "Co", "Ni")  # the network-modifying components of C_NM

#: Table 1: D_M = A_M * D_Mg + B_M, per mineral
_AB = {
    "Ol": {
        "Mg": (1.000, 0.000),
        "Mn": (0.259, -0.049),
        "Fe": (0.299, 0.027),
        "Co": (0.786, -0.385),
        "Ni": (3.346, -3.665),
    },
    "Opx": {
        "Mg": (1.000, 0.000),
        "Ca": (0.072, -0.089),
        "Mn": (0.352, -0.025),
        "Fe": (0.264, 0.129),
    },
}
#: Table 2: (dH kJ/mol, dS J/(K mol), dV cm3/mol or None, sigma_T K)
_FUSION = {
    "Ol": {
        "Mg": (113.1, 52.05, 4.11, 13.56),
        "Fe": (109.9, 69.60, 4.02, 13.57),
        "Mn": (136.0, 91.43, None, 28.37),
        "Co": (138.0, 76.25, None, 39.60),
        "Ni": (205.8, 98.44, None, 32.87),
    },
    "Opx": {
        "Mg": (125.9, 67.92, 6.50, 15.47),
        "Fe": (103.1, 72.56, 5.83, 19.66),
        "Mn": (119.8, 81.44, None, 32.70),
    },
}
_PSI = {"Ol": 0.666, "Opx": 0.5}
_R = 8.3145  # not printed in the paper; the usual value (vault: assumption)


def liquid_cation_fractions(liq: pd.DataFrame) -> pd.DataFrame:
    """Cation fractions of the single-cation oxide components of the paper (sum 1), columns ``Si`` ... ``K``.

    Args:
        liq: Oxide columns in wt% (see the module docstring); an absent oxide counts as zero.
    """
    prop = {
        cat: (
            liq[ox].to_numpy(dtype=float) / (mw / n)
            if ox in liq.columns
            else np.zeros(len(liq))
        )
        for ox, (cat, mw, n) in _COMPONENTS.items()
    }
    total = sum(prop.values())
    return pd.DataFrame({c: v / total for c, v in prop.items()}, index=liq.index)


def partition_coefficient(
    c: pd.DataFrame, mineral: str, component: str = "Mg"
) -> np.ndarray:
    """``D_M`` of equations 12 and 13: mineral/liquid partition coefficient from the liquid alone."""
    ab = _AB[mineral]
    num = _PSI[mineral] - sum(b * c[m].to_numpy() for m, (_, b) in ab.items())
    den = sum(a * c[m].to_numpy() for m, (a, _) in ab.items())
    a_m, b_m = ab[component]
    return a_m * num / den + b_m


def _temperature_k(
    c: pd.DataFrame, mineral: str, component: str, p_pa: np.ndarray
) -> np.ndarray:
    dh, ds, dv, _ = _FUSION[mineral][component]
    dv_m3 = 0.0 if dv is None else dv * 1e-6
    c_nm = sum(c[m].to_numpy() for m in _NM)
    nf = 3.5 * np.log(1.0 - c["Al"].to_numpy()) + 7.0 * np.log(1.0 - c["Ti"].to_numpy())
    d_m = partition_coefficient(c, mineral, component)
    log_c = (
        2.0 * np.log(1.5 * c_nm) + 2.0 * np.log(3.0 * c["Si"].to_numpy())
        if mineral == "Ol"
        else 2.0 * np.log(2.0 * c_nm)
    )
    num = dh * 1000.0 / _R + (p_pa - 1e5) * dv_m3 / _R
    return num / (ds / _R + 2.0 * np.log(d_m) + log_c - nf)


SPEC = MethodSpec(
    roles=(Role("liq", kind="melt"),),
    build=lambda frames, minerals: frames["liq"].oxides(),
)


@dataclass(frozen=True)
class BeattieCalibration(Calibration):
    """Saturation of a liquid in an olivine (``mineral="Ol"``) or orthopyroxene (``"Opx"``) component."""

    mineral: str = "Ol"
    options: ClassVar[tuple[str, ...]] = ("component",)
    spec: ClassVar[MethodSpec | None] = SPEC

    @property
    def accepts_pressure(self) -> bool:
        return True

    @property
    def needs_pressure(self) -> bool:
        return False

    def temperature(  # type: ignore[override]
        self,
        data: pd.DataFrame,
        *,
        pressure_kbar: Values = None,
        component: str = "Mg",
        **options: Any,
    ) -> pd.DataFrame:
        """Saturation temperature in °C of liquids (glasses).

        Args:
            data: Liquid analyses, oxide columns in wt% (total iron as ``FeO``).
            pressure_kbar: Pressure in kbar; default 1 atm (no volume term). Components without a fusion volume
                (Mn, Co, Ni) do not take one and warn nothing: their pressure effect is simply not modelled.
            component: ``"Mg"`` (default), ``"Fe"``, ``"Mn"`` (olivine also ``"Co"``, ``"Ni"``).
            **options: None.

        Returns:
            DataFrame with ``T_C`` (and ``P_kbar`` when given), ``in_range`` and ``D_M``; ``attrs`` holds the metadata.

        Raises:
            ValueError: For a component the mineral has no constants for, or a missing oxide column.
            TypeError: For an unknown option.
        """
        if options:
            msg = f"unknown option(s) {sorted(options)}"
            raise TypeError(msg)
        if component not in _FUSION[self.mineral]:
            msg = f"{self.name} has no component {component!r}; choose from {list(_FUSION[self.mineral])}"
            raise ValueError(msg)
        if "SiO2" not in data.columns:
            msg = "data lacks column 'SiO2' (oxide wt%)"
            raise ValueError(msg)
        p = (
            None
            if pressure_kbar is None
            else np.asarray(resolve(pressure_kbar, data, data.index), dtype=float)
        )
        c = liquid_cation_fractions(data)
        p_pa = np.zeros(len(data)) + 1e5 if p is None else p * 1e8
        t_k = _temperature_k(c, self.mineral, component, p_pa)
        out = self._result(data.index, t_k - 273.15, p)
        out.insert(
            out.columns.get_loc("in_range"),
            "D_M",
            partition_coefficient(c, self.mineral, component),
        )
        out.attrs["component"] = component
        out.attrs["uncertainty"] = (
            f"sigma_T = {_FUSION[self.mineral][component][3]} K ({component}, Table 2)"
        )
        return out

    def partition_coefficient(
        self, data: pd.DataFrame, component: str = "Mg"
    ) -> pd.Series:
        """``D_M`` (equations 12 and 13) of liquids, from the liquid composition alone."""
        d = partition_coefficient(
            liquid_cation_fractions(data), self.mineral, component
        )
        return pd.Series(d, index=data.index, name=f"D_{component}")


_REF = "Beattie 1993, Contrib. Mineral. Petrol. 115, 103-111"
Beattie1993Ol = BeattieCalibration(
    name="Beattie1993",
    method="Ol-Liq",
    reference=f"{_REF}, eq. 10 (olivine), Tables 1-2",
    t_range_c=(1060.0, 1860.0),
    p_range_kbar=(0.0, 40.0),
    kelvin_offset=273.15,
    uncertainty="sigma_T 13.6 K (Mg), 13.6 (Fe), 28.4 (Mn), 39.6 (Co), 32.9 (Ni) (Table 2)",
    mineral="Ol",
)
Beattie1993Opx = BeattieCalibration(
    name="Beattie1993",
    method="Opx-Liq",
    reference=f"{_REF}, eq. 11 (orthopyroxene), Tables 1-2",
    t_range_c=(1060.0, 1860.0),
    p_range_kbar=(0.0, 40.0),
    kelvin_offset=273.15,
    uncertainty="sigma_T 15.5 K (Mg), 19.7 (Fe), 32.7 (Mn) (Table 2)",
    mineral="Opx",
)

CALIBRATIONS = (Beattie1993Ol, Beattie1993Opx)
