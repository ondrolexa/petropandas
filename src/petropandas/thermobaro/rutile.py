"""Zr-in-rutile thermometers.

Contents are Zr in rutile, ppm by weight. All calibrations are offered; none is
the default. Pressure is in kbar for every calibration.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np

from petropandas.thermobaro._base import R_J, Calibration, MethodSpec, Role

SPEC = MethodSpec(roles=(Role("rt", kind="trace", element="Zr"),))

R_KJ = 0.0083144  # kJ K-1 mol-1, printed by Tomkins et al. (2007)


def x_zro2(zr_ppm: Any) -> np.ndarray:
    """Mole fraction of ZrO2 in rutile from Zr (ppm), Kohn (2020) eq. 6."""
    c = np.asarray(zr_ppm, dtype=float)
    return 8768.3 * c / (1e10 - 4739.3 * c)


@dataclass(frozen=True)
class _Zack(Calibration):
    """``T(C) = a ln(Zr) - b`` (eq. 3 and 4); returns °C directly."""

    spec: ClassVar[MethodSpec | None] = SPEC

    a: float = 127.8
    b: float = 10.0

    def _temperature_c(
        self,
        x: np.ndarray,
        p: np.ndarray | None,
        a_sio2: np.ndarray,
        a_tio2: np.ndarray,
        **options: Any,
    ) -> np.ndarray:
        return self.a * np.log(x) - self.b


@dataclass(frozen=True)
class _LogLinear(Calibration):
    """``log10(Zr) = A - B/T(K) - log10(a_SiO2)``, with the pressure term of Ferry and Watson (2007) if ``dV_cm3`` is set."""

    spec: ClassVar[MethodSpec | None] = SPEC

    A: float = 0.0
    B: float = 0.0
    dV_cm3: float | None = None
    accepts_sio2: ClassVar[bool] = False

    @property
    def accepts_pressure(self) -> bool:
        return self.dV_cm3 is not None

    def _temperature_c(
        self,
        x: np.ndarray,
        p: np.ndarray | None,
        a_sio2: np.ndarray,
        a_tio2: np.ndarray,
        **options: Any,
    ) -> np.ndarray:
        b = (
            self.B
            if p is None or self.dV_cm3 is None
            else self.B + self.dV_cm3 * 1000.0 * (p / 10.0 - 1.0) / (2.303 * R_J)
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            return b / (self.A - np.log10(x) - np.log10(a_sio2)) - self.kelvin_offset


@dataclass(frozen=True)
class _LogLinearSio2(_LogLinear):
    accepts_sio2: ClassVar[bool] = True


_TOMKINS = {
    "alpha": (83.9, 0.410, 0.1428),
    "beta": (85.7, 0.473, 0.1453),
    "coesite": (88.1, 0.206, 0.1412),
}


@dataclass(frozen=True)
class _Tomkins(Calibration):
    """``T(C) = (a + b P)/(c - R ln Zr) - 273`` for the alpha-quartz, beta-quartz or coesite field (eq. 8-10)."""

    spec: ClassVar[MethodSpec | None] = SPEC

    options: ClassVar[tuple[str, ...]] = ("polymorph",)

    @property
    def accepts_pressure(self) -> bool:
        return True

    @property
    def needs_pressure(self) -> bool:
        return True

    def _one(self, x: np.ndarray, p: np.ndarray, polymorph: str) -> np.ndarray:
        a, b, c = _TOMKINS[polymorph]
        return (a + b * p) / (c - R_KJ * np.log(x)) - self.kelvin_offset

    def _temperature_c(
        self,
        x: np.ndarray,
        p: np.ndarray | None,
        a_sio2: np.ndarray,
        a_tio2: np.ndarray,
        polymorph: str = "alpha",
        **options: Any,
    ) -> np.ndarray:
        assert p is not None
        if (
            polymorph == "auto"
        ):  # alpha-quartz below T = 430 + 25 P, beta-quartz above (p. 708); the rule is inferred
            t_a = self._one(x, p, "alpha")
            return np.where(t_a <= 430.0 + 25.0 * p, t_a, self._one(x, p, "beta"))
        if polymorph not in _TOMKINS:
            msg = f"polymorph must be one of {sorted(_TOMKINS)} or 'auto'"
            raise ValueError(msg)
        return self._one(x, p, polymorph)


# Kohn (2020) Table 1 and eqs. 8-15: A J/mol, B J/bar, D J/mol, E (X form), G (ppm form), F
_KOHN = {
    ("combined", "alpha"): (71360.0, 0.378, 74100.0, 14.70, 130.66, 0.130),
    ("combined", "coesite"): (73910.0, 0.247, 74100.0, 13.69, 129.65, 0.130),
    ("experimental", "alpha"): (68740.0, 0.441, 65240.0, 13.80, 129.76, 0.114),
    ("experimental", "coesite"): (71290.0, 0.310, 65240.0, 12.79, 128.76, 0.114),
}


@dataclass(frozen=True)
class _Kohn(Calibration):
    """Kohn (2020): ppm form (eqs. 12-15) or X form (eqs. 8-11); P enters in bar, supplied in kbar."""

    spec: ClassVar[MethodSpec | None] = SPEC

    model: str = "combined"
    options: ClassVar[tuple[str, ...]] = ("polymorph", "kohn_form")

    @property
    def accepts_pressure(self) -> bool:
        return True

    @property
    def needs_pressure(self) -> bool:
        return True

    def _temperature_c(
        self,
        x: np.ndarray,
        p: np.ndarray | None,
        a_sio2: np.ndarray,
        a_tio2: np.ndarray,
        polymorph: str = "alpha",
        kohn_form: str = "ppm",
        **options: Any,
    ) -> np.ndarray:
        assert p is not None
        if (self.model, polymorph) not in _KOHN:
            msg = "polymorph must be 'alpha' or 'coesite'"
            raise ValueError(msg)
        a, b, d, e, g, f = _KOHN[(self.model, polymorph)]
        p_bar = p * 1000.0
        if kohn_form == "ppm":
            return (a + b * p_bar - f * x) / (g - R_J * np.log(x)) - self.kelvin_offset
        if kohn_form == "X":
            xz = x_zro2(x)
            return (a + b * (p_bar - 1.0) + d * xz * (xz - 2.0)) / (
                e - R_J * np.log(xz)
            ) - self.kelvin_offset
        msg = "kohn_form must be 'ppm' or 'X'"
        raise ValueError(msg)


ZackEtAl2004 = _Zack(
    "ZackEtAl2004",
    "Zr-in-rutile",
    "Zack, Moraes and Kronz 2004, Contrib. Mineral. Petrol. 148, 471-488, eq. 4 (maximum Zr per sample)",
    (430.0, 1145.0),
    kelvin_offset=0.0,
    uncertainty="+-50 C absolute (inherited from natural samples)",
)
ZackEtAl2004Mean = _Zack(
    "ZackEtAl2004Mean",
    "Zr-in-rutile",
    "Zack, Moraes and Kronz 2004, eq. 3 (all inclusion rutile)",
    (430.0, 1145.0),
    kelvin_offset=0.0,
    a=134.7,
    b=25.0,
)
WatsonEtAl2006 = _LogLinear(
    "WatsonEtAl2006",
    "Zr-in-rutile",
    "Watson, Wark and Thomas 2006, Contrib. Mineral. Petrol. 151, 413-433, eq. 8-9",
    (470.0, 1450.0),
    kelvin_offset=273.0,
    A=7.36,
    B=4470.0,
    uncertainty="2 sigma; about +-20 C over 400-1000 C",
)
FerryWatson2007 = _LogLinearSio2(
    "FerryWatson2007",
    "Zr-in-rutile",
    "Ferry and Watson 2007, Contrib. Mineral. Petrol. 154, 429-437, eq. 14 and 17",
    (470.0, 1400.0),
    A=7.420,
    B=4530.0,
    dV_cm3=6.27,
    uncertainty="95% confidence; +-14 C at 500 C, +-13 C at 750 C, +-30 C at 1100 C",
)
TomkinsEtAl2007 = _Tomkins(
    "TomkinsEtAl2007",
    "Zr-in-rutile",
    "Tomkins, Powell and Ellis 2007, J. Metamorph. Geol. 25, 703-713, eq. 8-10",
    (1000.0, 1500.0),
    kelvin_offset=273.0,
    uncertainty="30 C or half the interquartile range of a sample (proposal); the calibration experiments span only 1000-1500 C",
)
KohnCombined2020 = _Kohn(
    "KohnCombined2020",
    "Zr-in-rutile",
    "Kohn 2020, Am. Mineral. 105, 963-971, eq. 9, 11, 13, 15",
    (480.0, 1400.0),
    (0.001, 31.5),
    uncertainty="2 sigma propagated, +-10 to +-13 C at 15 kbar (Table 2); Zr error not included",
)
KohnExperimental2020 = _Kohn(
    "KohnExperimental2020",
    "Zr-in-rutile",
    "Kohn 2020, Am. Mineral. 105, 963-971, eq. 8, 10, 12, 14",
    (675.0, 1400.0),
    (0.001, 30.0),
    model="experimental",
    uncertainty="2 sigma propagated, +-22 to +-32 C at 15 kbar (Table 2); Zr error not included",
)

CALIBRATIONS = (
    ZackEtAl2004,
    ZackEtAl2004Mean,
    WatsonEtAl2006,
    FerryWatson2007,
    TomkinsEtAl2007,
    KohnCombined2020,
    KohnExperimental2020,
)

__all__ = [
    "CALIBRATIONS",
    "FerryWatson2007",
    "KohnCombined2020",
    "KohnExperimental2020",
    "TomkinsEtAl2007",
    "WatsonEtAl2006",
    "ZackEtAl2004",
    "ZackEtAl2004Mean",
    "x_zro2",
]
