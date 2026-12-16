"""Al-in-hornblende barometers: Schmidt (1992), Johnson and Rutherford (1989) and Anderson and Smith (1995).

The three equations are taken from Anderson and Smith (1995, American Mineralogist 80, 549-559, p. 551, p. 554),
who restate the first two and derive the third; Schmidt (1992) and Johnson and Rutherford (1989) are **secondary**
here (their papers are not in the Thermobaro vault).

    Schmidt (1992):                    P (kbar) = 4.76 Al - 3.01
    Johnson and Rutherford (1989):     P (kbar) = 4.23 Al - 3.46
    Anderson and Smith (1995):         P (kbar) = 4.76 Al - 3.01 - [(T - 675) / 85] * [0.530 Al + 0.005294 (T - 675)]

with Al the total Al of the hornblende per 13 cations and T in °C. Anderson and Smith normalise to 13 cations and
take Fe3+ by charge balance (the 13-cation procedure of Cosca et al. 1991); whether Ca, Na and K are excluded from
the 13 is inferred from Cosca et al., so ``basis="13eCNK"`` (13 cations excluding Ca, Na and K) is partly an
assumption, and ``basis="23O"`` takes ``amp_Al`` as given. The temperature of the combined equation comes from
the plagioclase-hornblende thermometer of Blundy and Holland (1990), iterated with the pressure (``anderson_smith_pt``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from petropandas.thermobaro._base import Calibration, MethodSpec, Values, resolve
from petropandas.thermobaro.amphibole_plagioclase import (
    AMP_COLUMNS,
    AMP_SPEC,
    BlundyHolland1990,
    compositions,
)

_BASES = ("13eCNK", "23O")


def al_total(amp: pd.DataFrame, basis: str = "13eCNK") -> np.ndarray:
    """Total Al of the amphibole per 13 cations (``13eCNK``) or per 23 oxygens (``23O``).

    ``13eCNK`` rescales the cations to Si + Ti + Al + Fe + Mg + Mn = 13 (Ca, Na and K excluded). The ratio is
    unchanged by the Fe3+ estimate, so the result does not depend on the Fe3+ method.

    Args:
        amp: Table with the columns ``amp_*`` of [`compositions`][petropandas.thermobaro.amphibole_plagioclase.compositions].
        basis: ``"13eCNK"`` or ``"23O"``.

    Returns:
        Array of Al in apfu.

    Raises:
        ValueError: If ``basis`` is unknown or a column is missing.
    """
    if basis not in _BASES:
        msg = f"basis must be one of {_BASES}"
        raise ValueError(msg)
    missing = [c for c in AMP_COLUMNS if c not in amp.columns]
    if missing:
        msg = (
            f"data lacks column(s) {missing}; give the phases by role (amp=..., pl=...)"
        )
        raise ValueError(msg)
    al = amp["amp_Al"].to_numpy(dtype=float)
    if basis == "23O":
        return al
    fm = sum(
        amp[f"amp_{k}"].to_numpy(dtype=float)
        for k in ("Si", "Ti", "Al", "Fe3", "Fe2", "Mg", "Mn")
    )
    return al * 13.0 / fm


@dataclass(frozen=True)
class AlInHbl(Calibration):
    """Al-in-hornblende barometer: ``P = slope * Al + intercept``, minus the temperature term of Anderson and Smith if ``t_term``.

    ``pressure`` takes a table of amphiboles and, for ``t_term`` calibrations, a temperature.
    """

    spec: ClassVar[MethodSpec | None] = AMP_SPEC

    slope: float = 0.0
    intercept: float = 0.0
    t_term: bool = False
    #: Fe#, Fe3+/(Fe3+ + Fe2+) limits of the hornblendes of the calibrations (Anderson and Smith 1995, p. 557)
    fe_number_range: tuple[float, float] = (0.40, 0.65)
    fe3_ratio_min: float = 0.20

    @property
    def solves_for(self) -> str:  # type: ignore[override]
        return "P"

    @property
    def accepts_pressure(self) -> bool:
        return False

    def temperature(self, *args: Any, **kwargs: Any) -> pd.DataFrame:  # type: ignore[override]
        """Not defined: this calibration solves for pressure; see ``pressure``."""
        msg = f"{self.name} solves for pressure; use pressure(data, temperature_c=...) or anderson_smith_pt()"
        raise ValueError(msg)

    def pressure(  # type: ignore[override]
        self,
        data: pd.DataFrame,
        *,
        temperature_c: Values = None,
        basis: str = "13eCNK",
    ) -> pd.DataFrame:
        """Pressure in kbar of amphiboles, at the temperature ``temperature_c`` (°C) where the equation needs one.

        Args:
            data: Table with the amphibole columns of
                [`compositions`][petropandas.thermobaro.amphibole_plagioclase.compositions].
            temperature_c: Temperature in °C: scalar, array-like, Series or a column name of ``data``. Required for
                ``AndersonSmith1995``; for the others it only sets the range flag.
            basis: ``"13eCNK"`` (default) or ``"23O"``; see the module docstring.

        Returns:
            DataFrame with ``P_kbar``, ``T_C`` (NaN if not given), ``Al`` (apfu used) and ``in_range``: the pressure and
            temperature ranges of the experiments, Fe/(Fe + Mg) within 0.40-0.65 and Fe3+/Fe(total) of at least 0.20
            (Anderson and Smith 1995, p. 557). ``attrs`` holds the calibration metadata.

        Raises:
            ValueError: If a column is missing, the temperature is missing where needed, or ``basis`` is unknown.
        """
        if temperature_c is None and self.t_term:
            msg = f"{self.name} needs temperature_c"
            raise ValueError(msg)
        index = data.index
        t_c = (
            np.full(len(index), np.nan)
            if temperature_c is None
            else np.asarray(resolve(temperature_c, data, index), dtype=float)
        )
        al = al_total(data, basis)
        p = self.slope * al + self.intercept
        if self.t_term:
            dt = t_c - 675.0
            p = p - (dt / 85.0) * (0.530 * al + 0.005294 * dt)
        fe = data["amp_Fe3"].to_numpy(dtype=float) + data["amp_Fe2"].to_numpy(
            dtype=float
        )
        mg = data["amp_Mg"].to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            fe_num = fe / (fe + mg)
            fe3 = data["amp_Fe3"].to_numpy(dtype=float) / fe
        ok = np.isfinite(p) & (p > 0.0)
        ok &= (fe_num >= self.fe_number_range[0]) & (fe_num <= self.fe_number_range[1])
        ok &= fe3 >= self.fe3_ratio_min
        lo, hi = self.t_range_c
        ok &= np.isnan(t_c) | ((t_c >= lo) & (t_c <= hi))
        if self.p_range_kbar is not None:
            ok &= (p >= self.p_range_kbar[0]) & (p <= self.p_range_kbar[1])
        out = pd.DataFrame(
            {"P_kbar": p, "T_C": t_c, "Al": al, "in_range": ok}, index=index
        )
        out.attrs.update(
            calibration=self.name,
            method=self.method,
            reference=self.reference,
            uncertainty=self.uncertainty,
            basis=basis,
        )
        return out


_AS = "Anderson and Smith 1995, Am. Mineral. 80, 549-559"
Schmidt1992 = AlInHbl(
    "Schmidt1992",
    "Al-in-Hbl",
    f"Schmidt 1992 (Contrib. Mineral. Petrol. 110, 304-310) as restated by {_AS}, p. 554 (secondary)",
    (655.0, 700.0),
    p_range_kbar=(2.5, 13.0),
    kelvin_offset=273.15,
    uncertainty="not printed for this equation; experiments at 655-700 C and 2.5-13 kbar (p. 549)",
    slope=4.76,
    intercept=-3.01,
)
JohnsonRutherford1989 = AlInHbl(
    "JohnsonRutherford1989",
    "Al-in-Hbl",
    f"Johnson and Rutherford 1989 (Geology 17, 837-841) as restated by {_AS}, p. 554 (secondary)",
    (720.0, 780.0),
    p_range_kbar=(2.0, 8.0),
    kelvin_offset=273.15,
    uncertainty="not printed for this equation; experiments at 720-780 C and 2-8 kbar, CO2-H2O fluid (p. 549)",
    slope=4.23,
    intercept=-3.46,
)
AndersonSmith1995 = AlInHbl(
    "AndersonSmith1995",
    "Al-in-Hbl",
    f"{_AS}, p. 554 (abstract)",
    (-np.inf, 800.0),
    p_range_kbar=(2.0, 13.0),
    kelvin_offset=273.15,
    uncertainty="+-0.6 kbar (2 sigma regression error of the two data sets; excludes the temperature error, +-50 C adds +-0.8 kbar, and 1% in Al adds +-0.1 kbar)",
    slope=4.76,
    intercept=-3.01,
    t_term=True,
)

CALIBRATIONS = (Schmidt1992, JohnsonRutherford1989, AndersonSmith1995)


def anderson_smith_pt(
    data: pd.DataFrame,
    thermometer: Calibration = BlundyHolland1990,
    thermometer_options: dict[str, Any] | None = None,
    basis: str = "13eCNK",
    tol: float = 1e-6,
    max_iter: int = 200,
) -> pd.DataFrame:
    """Coupled pressure and temperature: Al-in-hornblende (Anderson and Smith 1995) with an amphibole-plagioclase thermometer.

    Starting from 2 kbar, the thermometer gives T at the current P and the barometer gives P at that T, until the
    pressure changes by less than ``tol`` kbar. Anderson and Smith use Blundy and Holland (1990, the default, with
    eq. 4a, which reproduces their Table 1 to 1 C); they found Holland and Blundy (1994) too sensitive to the A-site Na.

    Args:
        data: Table with the columns of [`compositions`][petropandas.thermobaro.amphibole_plagioclase.compositions]
            including ``plag_Xab``.
        thermometer: An amphibole-plagioclase thermometer of ``petropandas.thermobaro.amphibole_plagioclase``.
        thermometer_options: Options of the thermometer; default ``{"form": "4a"}`` for Blundy and Holland (1990).
        basis: Al basis, see ``al_total``.
        tol: Convergence limit in kbar.
        max_iter: Maximum number of iterations.

    Returns:
        DataFrame with ``T_C``, ``P_kbar``, ``converged`` and ``in_range`` (thermometer and barometer ranges; NaN
        rows are False). Rows that do not converge, or end at a non-positive pressure, give NaN.
    """
    from petropandas.thermobaro._base import deprecated

    deprecated(
        "anderson_smith_pt", "solve_pt(thermometer, AndersonSmith1995, amp=..., pl=...)"
    )
    from petropandas.thermobaro._solve import masked, solve_pt

    options = (
        {"form": "4a"}
        if thermometer_options is None and thermometer is BlundyHolland1990
        else (thermometer_options or {})
    )
    res = solve_pt(
        thermometer,
        AndersonSmith1995,
        data,
        thermometer_options=options,
        barometer_options={"basis": basis},
        p0_kbar=2.0,
        tol=tol,
        max_iter=max_iter,
    )
    return masked(res)


__all__ = [
    "CALIBRATIONS",
    "AlInHbl",
    "AndersonSmith1995",
    "JohnsonRutherford1989",
    "Schmidt1992",
    "al_total",
    "anderson_smith_pt",
    "compositions",
]
