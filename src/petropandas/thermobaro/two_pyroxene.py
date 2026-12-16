"""Two-pyroxene thermometers and barometers of Putirka (2008, Rev. Mineral. Geochem. 69, 61-120, eqs. 36-39).

Inputs are one row per orthopyroxene-clinopyroxene pair: cations per 6 oxygens of both pyroxenes
(``opx_Si`` ... ``opx_Cr`` and ``cpx_Si`` ... ``cpx_Cr``), see
[`compositions`][petropandas.thermobaro.two_pyroxene.compositions]. The components (Jd, CaTs, CaTi, CrCaTs,
DiHd, EnFs of clinopyroxene, Fm2Si2O6, FmTiAlSiO6, FmAl2SiO6, CaFmSi2O6 of orthopyroxene) follow Tables 2
and 3 of the paper, the activities of enstatite and diopside are those printed on p. 96.

Pressure is in kbar, temperature in °C. Equations 36 and 37 are written as ``10^4/T(°C)`` in the paper and
the worked example (Table 5) reproduces when the value of the right-hand side is taken as °C as printed;
they are therefore offered with ``kelvin_offset = 0``. Equations 36 and 37 are thermometers that need a pressure,
equation 38 is a barometer that needs no temperature and equation 39 a barometer that needs one;
[`putirka_two_px_pt`][petropandas.thermobaro.two_pyroxene.putirka_two_px_pt] solves 39 and 36 together.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from petropandas.thermobaro._base import (
    Calibration,
    MethodSpec,
    Role,
    Values,
    deprecated_builder,
    resolve,
)

_ELEMENTS = ("Si", "Ti", "Al", "Fe", "Mn", "Mg", "Ca", "Na", "Cr")
OPX_COLUMNS = tuple(f"opx_{e}" for e in _ELEMENTS)
CPX_COLUMNS = tuple(f"cpx_{e}" for e in _ELEMENTS)
COLUMNS = (*OPX_COLUMNS, *CPX_COLUMNS)
_IONS = {
    "Si": "Si{4+}",
    "Ti": "Ti{4+}",
    "Al": "Al{3+}",
    "Mn": "Mn{2+}",
    "Mg": "Mg{2+}",
    "Ca": "Ca{2+}",
    "Na": "Na{+}",
    "Cr": "Cr{3+}",
}


@deprecated_builder("the phases by role, e.g. temperature(opx=..., cpx=...)")
def compositions(
    opx: pd.DataFrame,
    cpx: pd.DataFrame,
    minerals: Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    """Input table of the two-pyroxene models from oxide analyses (wt%).

    Deprecated, removed in 0.4.0: give the phases by role (``opx=..., cpx=...``) to the calibration or ``tb.solve_pt``.

    Both pyroxenes are normalised on the 6 oxygens of ``Opx`` and ``Cpx`` (``Formula.ions_raw``); total iron is taken as Fe2+ (the component
    scheme of the paper takes Fe3+ from the charge balance itself, Papike et al. 1974).

    Args:
        opx: Orthopyroxene analyses, oxide columns in wt%; row ``i`` is paired with row ``i`` of ``cpx``.
        cpx: Clinopyroxene analyses, same length as ``opx``.
        minerals: Other `Mineral` instances for the roles ``"opx"`` and ``"cpx"``.

    Returns:
        DataFrame with the columns of ``COLUMNS``, indexed like ``opx``.

    Raises:
        ValueError: If the frames differ in length.
    """
    if len(opx) != len(cpx):
        msg = "opx and cpx must have one row per pair"
        raise ValueError(msg)
    out: dict[str, np.ndarray] = {}
    m = SPEC.minerals(minerals)
    for prefix, frame in (("opx", opx), ("cpx", cpx)):
        c = frame.mineral.formula(m[prefix]).ions_raw

        def col(name: str, c: pd.DataFrame = c) -> np.ndarray:
            return (
                c[name].to_numpy(dtype=float) if name in c.columns else np.zeros(len(c))
            )

        for el in _ELEMENTS:
            if el == "Fe":
                out[f"{prefix}_Fe"] = col("Fe{2+}") + col("Fe{3+}")
            else:
                out[f"{prefix}_{el}"] = col(_IONS[el])
    return pd.DataFrame(out, index=opx.index)[list(COLUMNS)]


SPEC = MethodSpec(
    roles=(Role("opx", "Opx"), Role("cpx", "Cpx")),
    build=lambda frames, minerals: compositions.__wrapped__(
        frames["opx"], frames["cpx"], minerals=minerals
    ),
)


def _arrays(data: pd.DataFrame, columns: tuple[str, ...]) -> dict[str, np.ndarray]:
    missing = [c for c in columns if c not in data.columns]
    if missing:
        msg = f"data lacks column(s) {missing}; give the phases by role (opx=..., cpx=...)"
        raise ValueError(msg)
    return {c: data[c].to_numpy(dtype=float) for c in columns}


def _terms(data: pd.DataFrame) -> dict[str, np.ndarray]:
    """Components and activities of Tables 2, 3 and p. 96 (names as in the paper)."""
    d = _arrays(data, COLUMNS)
    o = {e: d[f"opx_{e}"] for e in _ELEMENTS}
    c = {e: d[f"cpx_{e}"] for e in _ELEMENTS}
    # clinopyroxene (Table 3)
    c_al_iv = 2.0 - c["Si"]
    c_al_vi = c["Al"] - c_al_iv
    c_fe3 = c_al_iv + c["Na"] - c_al_vi - c["Cr"] - 2.0 * c["Ti"]
    jd = np.minimum(c["Na"], c_al_vi)
    cats = np.maximum(c_al_vi - jd, 0.0)
    cati = (c_al_iv - cats) / 2.0
    crcats = c["Cr"] / 2.0
    dihd = c["Ca"] - cats - cati - crcats
    ensfs = (c["Fe"] + c["Mg"] - dihd) / 2.0
    # orthopyroxene (Table 2)
    o_al_iv = 2.0 - o["Si"]
    o_al_vi = o["Al"] - o_al_iv
    o_fe3 = o_al_iv + o["Na"] - o_al_vi - o["Cr"] - 2.0 * o["Ti"]
    fmal2 = o_al_vi - o["Na"] - o["Cr"]
    fm = o["Fe"] + o["Mn"] + o["Mg"]
    fm2si2o6 = (fm - o["Ca"] - o["Ti"] - fmal2) / 2.0
    # p. 96
    mg_frac = o["Mg"] / (o["Mg"] + o["Fe"] + o["Mn"])
    x_en = mg_frac * fm2si2o6
    x_di = mg_frac * o["Ca"]
    o_fe2 = o["Fe"] - o_fe3
    a_en = (
        0.5 * o["Mg"] / (o["Ca"] + 0.5 * o["Mg"] + 0.5 * o_fe2 + o["Mn"] + o["Na"])
    ) * (
        0.5
        * o["Mg"]
        / (0.5 * o_fe2 + o_fe3 + o_al_vi + o["Ti"] + o["Cr"] + 0.5 * o["Mg"])
    )
    k_f = o["Ca"] / (1.0 - c["Ca"])
    a_di = c["Ca"] / (
        c["Ca"] + 0.5 * c["Mg"] + 0.5 * (c["Fe"] - c_fe3) + c["Mn"] + c["Na"]
    )
    return {
        "o": o,
        "c": c,
        "ensfs": ensfs,
        "dihd": dihd,
        "crcats": crcats,
        "o_al_vi": o_al_vi,
        "fm2si2o6": fm2si2o6,
        "fmal2": fmal2,
        "x_en": x_en,
        "x_di": x_di,
        "a_en": a_en,
        "a_di": a_di,
        "k_f": k_f,
    }


def _eq36(t: dict, p: np.ndarray) -> np.ndarray:
    o, c = t["o"], t["c"]
    return 1e4 / (
        11.2
        - 1.96 * np.log(t["ensfs"] / t["fm2si2o6"])
        - 3.3 * c["Ca"]
        - 25.8 * t["crcats"]
        + 33.2 * o["Mn"]
        - 23.6 * o["Na"]
        - 2.08 * t["x_en"]
        - 8.33 * t["x_di"]
        - 0.05 * p
    )


def _eq37(t: dict, p: np.ndarray) -> np.ndarray:
    o, c = t["o"], t["c"]
    mg_number_cpx = c["Mg"] / (c["Mg"] + c["Fe"])
    x_di_cpx = c["Mg"] / (c["Mg"] + c["Fe"] + c["Mn"]) * t["dihd"]
    return 1e4 / (
        13.4
        - 3.4 * np.log(t["ensfs"] / t["fm2si2o6"])
        + 5.59 * np.log(c["Mg"])
        - 8.8 * mg_number_cpx
        + 23.85 * o["Mn"]
        + 6.48 * t["fmal2"]
        - 2.38 * x_di_cpx
        - 0.044 * p
    )


def _eq38(t: dict, t_c: np.ndarray | None) -> np.ndarray:
    o = t["o"]
    return (
        -279.8
        + 293.0 * t["o_al_vi"]
        + 455.0 * o["Na"]
        + 229.0 * o["Cr"]
        + 519.0 * t["fm2si2o6"]
        - 563.0 * t["x_en"]
        + 371.0 * t["x_di"]
        + 327.0 * t["a_en"]
        + 1.19 / t["k_f"]
    )


def _eq39(t: dict, t_c: np.ndarray) -> np.ndarray:
    return (
        -94.25
        + 0.045 * t_c
        + 187.7 * t["o_al_vi"]
        + 246.8 * t["fm2si2o6"]
        - 212.5 * t["x_en"]
        + 127.5 * t["a_en"]
        - 1.66 / t["k_f"]
        - 69.4 * t["ensfs"]
        - 133.9 * t["a_di"]
    )


@dataclass(frozen=True)
class TwoPxCalibration(Calibration):
    """One equation of Putirka (2008): a thermometer (``kind="T"``, needs pressure) or a barometer (``kind="P"``)."""

    kind: str = "T"
    needs_temperature: bool = True
    options: ClassVar[tuple[str, ...]] = ()
    spec: ClassVar[MethodSpec | None] = SPEC

    @property
    def solves_for(self) -> str:  # type: ignore[override]
        return self.kind

    @property
    def accepts_pressure(self) -> bool:
        return self.kind == "T"

    @property
    def needs_pressure(self) -> bool:
        return self.kind == "T"

    def temperature(  # type: ignore[override]
        self,
        data: pd.DataFrame,
        *,
        pressure_kbar: Values = None,
        **options: Any,
    ) -> pd.DataFrame:
        """Temperature in °C of orthopyroxene-clinopyroxene pairs at ``pressure_kbar``.

        Args:
            data: Table with the columns of [`compositions`][petropandas.thermobaro.two_pyroxene.compositions].
            pressure_kbar: Pressure in kbar: scalar, array-like, Series or a column name of ``data``. Required.
            **options: None.

        Returns:
            DataFrame with ``T_C``, ``P_kbar`` and ``in_range``; ``attrs`` holds the calibration metadata.

        Raises:
            ValueError: If this is a barometer, a column is missing, or pressure is absent.
            TypeError: For an unknown option.
        """
        if self.kind != "T":
            msg = f"{self.name} solves for pressure; use pressure(data) or putirka_two_px_pt()"
            raise ValueError(msg)
        if options:
            msg = f"unknown option(s) {sorted(options)}"
            raise TypeError(msg)
        if pressure_kbar is None:
            msg = f"{self.name} needs pressure_kbar"
            raise ValueError(msg)
        t = _terms(data)
        p = np.asarray(resolve(pressure_kbar, data, data.index), dtype=float)
        fn = _eq36 if self.name == "Putirka2008Eq36" else _eq37
        with np.errstate(divide="ignore", invalid="ignore"):
            t_c = fn(t, p) - self.kelvin_offset
        return self._result(data.index, t_c, p)

    def pressure(  # type: ignore[override]
        self,
        data: pd.DataFrame,
        *,
        temperature_c: Values = None,
    ) -> pd.DataFrame:
        """Pressure in kbar of orthopyroxene-clinopyroxene pairs, at ``temperature_c`` (°C) for equation 39.

        Args:
            data: Table with the columns of [`compositions`][petropandas.thermobaro.two_pyroxene.compositions].
            temperature_c: Temperature in °C. Required for equation 39, not accepted by the
                temperature-independent equation 38.

        Returns:
            DataFrame with ``P_kbar``, ``T_C`` (NaN for equation 38) and ``in_range``.

        Raises:
            ValueError: If this is a thermometer, a column is missing, or the temperature is missing
                (equation 39) or given (equation 38).
        """
        if self.kind != "P":
            msg = f"{self.name} solves for temperature; use temperature(data, pressure_kbar=...)"
            raise ValueError(msg)
        t = _terms(data)
        if self.needs_temperature:
            if temperature_c is None:
                msg = f"{self.name} needs temperature_c"
                raise ValueError(msg)
            t_c = np.asarray(resolve(temperature_c, data, data.index), dtype=float)
            with np.errstate(divide="ignore", invalid="ignore"):
                p = _eq39(t, t_c)
        else:
            if temperature_c is not None:
                msg = f"{self.name} does not depend on temperature"
                raise ValueError(msg)
            t_c = np.full(len(data), np.nan)
            with np.errstate(divide="ignore", invalid="ignore"):
                p = _eq38(t, None)
        lo, hi = self.p_range_kbar if self.p_range_kbar else (-np.inf, np.inf)
        out = pd.DataFrame(
            {
                "P_kbar": p,
                "T_C": t_c,
                "in_range": np.isfinite(p) & (p >= lo) & (p <= hi),
            },
            index=data.index,
        )
        out.attrs.update(
            calibration=self.name,
            method=self.method,
            reference=self.reference,
            uncertainty=self.uncertainty,
        )
        return out


_REF = "Putirka 2008, Rev. Mineral. Geochem. 69, 61-120"
_NONE = (-np.inf, np.inf)

Putirka2008Eq36 = TwoPxCalibration(
    name="Putirka2008Eq36",
    method="Opx-Cpx",
    reference=f"{_REF}, eq. 36 (p. 96); needs pressure; performs best for Mg# of clinopyroxene > 0.75 (p. 96)",
    t_range_c=_NONE,
    kelvin_offset=0.0,
    uncertainty="+-56 C all data (n = 487), +-45 C for Mg# of clinopyroxene > 0.75 (n = 390) (Fig. 10b, p. 95)",
)
Putirka2008Eq37 = TwoPxCalibration(
    name="Putirka2008Eq37",
    method="Opx-Cpx",
    reference=f"{_REF}, eq. 37 (p. 96); needs pressure; fitted to experiments with Mg# of clinopyroxene > 0.75 only",
    t_range_c=_NONE,
    kelvin_offset=0.0,
    uncertainty="+-38 C for Mg# of clinopyroxene > 0.75 (n = 390), +-60 C all data (n = 487) (Fig. 10c, p. 95)",
)
Putirka2008Eq38 = TwoPxCalibration(
    name="Putirka2008Eq38",
    method="Opx-Cpx-P",
    reference=f"{_REF}, eq. 38 (p. 96); temperature-independent; Mg# restricted like eq. 37",
    t_range_c=_NONE,
    uncertainty="+-3.7 kbar, R2 = 0.68, n = 389 (p. 96)",
    kind="P",
    needs_temperature=False,
)
Putirka2008Eq39 = TwoPxCalibration(
    name="Putirka2008Eq39",
    method="Opx-Cpx-P",
    reference=f"{_REF}, eq. 39 (p. 96); needs temperature",
    t_range_c=_NONE,
    uncertainty="+-2.8 kbar, R2 = 0.82, n = 393 (p. 96)",
    kind="P",
)

CALIBRATIONS = (Putirka2008Eq36, Putirka2008Eq37, Putirka2008Eq38, Putirka2008Eq39)


def putirka_two_px_pt(
    data: pd.DataFrame,
    barometer: TwoPxCalibration = Putirka2008Eq39,
    thermometer: TwoPxCalibration = Putirka2008Eq36,
    *,
    tol: float = 1e-6,
    max_iter: int = 200,
    t_start_c: float = 1000.0,
) -> pd.DataFrame:
    """Pressure and temperature of orthopyroxene-clinopyroxene pairs from a barometer and a thermometer solved together.

    Starts at ``t_start_c`` and iterates the barometer at the current temperature and the thermometer at the
    current pressure until both change by less than ``tol`` (kbar, °C), as Putirka (2008, p. 102) does for Table 5.

    Args:
        data: Table with the columns of [`compositions`][petropandas.thermobaro.two_pyroxene.compositions].
        barometer: A calibration with ``kind="P"`` that needs a temperature (default equation 39).
        thermometer: A calibration with ``kind="T"`` (default equation 36).
        tol: Convergence tolerance.
        max_iter: Maximum number of iterations.
        t_start_c: Starting temperature in °C.

    Returns:
        DataFrame with ``T_C``, ``P_kbar``, ``converged`` and ``in_range``; NaN where the iteration does not converge.
    """
    from petropandas.thermobaro._base import deprecated

    deprecated(
        "putirka_two_px_pt", "solve_pt(thermometer, barometer, opx=..., cpx=...)"
    )
    from petropandas.thermobaro._solve import masked, solve_pt

    res = solve_pt(
        thermometer, barometer, data, t0_c=t_start_c, tol=tol, max_iter=max_iter
    )
    return masked(res)
