"""Amphibole and amphibole-liquid thermobarometers of Putirka (2016, Am. Mineral. 101, 841-858).

Three groups, each under the equation number of the paper:

* **Amp-T**, from the amphibole alone: ``Putirka2016SiInHbl`` (Si in hornblende, "by no means a recommended
  model"), ``Putirka2016Eq5`` and, with a pressure, ``Putirka2016Eq6`` and ``Putirka2016Eq8``;
* **Amp-Liq**, thermometers from an amphibole and its liquid: ``Putirka2016Eq3``, ``Putirka2016Eq4a``, ``Putirka2016Eq9``;
* **Amp-Liq-P**, barometers: ``Putirka2016Eq7a``, ``Putirka2016Eq7b``, ``Putirka2016Eq7c``. They have no
  temperature term, so they pair with Eq. 6 or 8 in [`solve_pt`][petropandas.thermobaro.solve_pt].

The amphibole is calculated on 23 oxygens with all iron as Fe2+ (``Amp.variant(fe3_method="all_fe2")``, as
the paper uses ``Fe_t``); the liquid gives the *hydrous* mole fractions of its oxides (H2O as a molecule, equations
3, 4a, 7a, 7b, 9) and the anhydrous ones (7c). The H2O of the liquid is its ``H2O`` column in wt%, or the ``h2o=``
option of the front door; without either it is 0 and equations 7a and the hydrous ones are then biased (about
+0.4 kbar per wt% H2O in 7a).

Equation 4b of the paper is not offered: its printed example (927 C) is not reproduced by the printed equation
(651.9 C), and no sign flip or definition of ``D_Ti`` recovers it (vault: Putirka 2016 Eq 4b Example Mismatch).
Equation 10 (SiO2 of the liquid from the amphibole) is not a thermobarometer and not included. Eq. 3 and
4a, 9 of the paper give °C as printed, with no Kelvin conversion.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from petropandas._core import MW
from petropandas.thermobaro._base import Calibration, MethodSpec, Role, Values, resolve

AMP_COLUMNS = ("a_Si", "a_Ti", "a_Al", "a_Fe", "a_Mn", "a_Mg", "a_Ca", "a_Na", "a_K")
_OXIDES = (
    "SiO2",
    "TiO2",
    "Al2O3",
    "FeO",
    "MnO",
    "MgO",
    "CaO",
    "Na2O",
    "K2O",
    "P2O5",
    "H2O",
)
LIQ_COLUMNS = tuple(f"x_{o}" for o in _OXIDES)


def amphibole_cations(amp: pd.DataFrame, mineral: Any | None = None) -> pd.DataFrame:
    """Amphibole cations per 23 oxygens, all iron as Fe2+: columns ``a_Si`` ... ``a_K``."""
    from petropandas import Amp

    mineral = mineral if mineral is not None else Amp.variant(fe3_method="all_fe2")
    c = amp.mineral.formula(mineral).ions_raw

    def col(name: str) -> np.ndarray:
        return c[name].to_numpy(dtype=float) if name in c.columns else np.zeros(len(c))

    return pd.DataFrame(
        {
            "a_Si": col("Si{4+}"),
            "a_Ti": col("Ti{4+}"),
            "a_Al": col("Al{3+}"),
            "a_Fe": col("Fe{2+}") + col("Fe{3+}"),
            "a_Mn": col("Mn{2+}"),
            "a_Mg": col("Mg{2+}"),
            "a_Ca": col("Ca{2+}"),
            "a_Na": col("Na{+}"),
            "a_K": col("K{+}"),
        },
        index=amp.index,
    )


def liquid_mole_fractions(liq: pd.DataFrame, h2o: Values = None) -> pd.DataFrame:
    """Hydrous mole fractions of the oxides of a liquid (wt%), columns ``x_SiO2`` ... ``x_H2O``.

    Every oxide counts as one molecule (Al2O3, Na2O, K2O and P2O5 are not halved); fractions sum to one
    including H2O. ``h2o`` (wt%) is used where the table has no ``H2O`` column.
    """
    ox = liq.oxides() if hasattr(liq, "oxides") else liq
    w = {o: (ox[o].to_numpy(float) if o in ox else np.zeros(len(ox))) for o in _OXIDES}
    if "H2O" not in ox and h2o is not None:
        w["H2O"] = np.asarray(resolve(h2o, liq, liq.index), dtype=float)
    mol = {o: w[o] / MW(o) for o in _OXIDES}
    total = sum(mol.values())
    return pd.DataFrame({f"x_{o}": v / total for o, v in mol.items()}, index=liq.index)


def _build(
    frames: dict[str, pd.DataFrame], minerals: dict[str, Any], h2o: Values = None
) -> pd.DataFrame:
    parts = []
    if "amp" in frames:
        parts.append(amphibole_cations(frames["amp"], minerals.get("amp")))
    if "liq" in frames:
        parts.append(liquid_mole_fractions(frames["liq"], h2o))
    return pd.concat(parts, axis=1)


SPEC = MethodSpec(
    roles=(Role("amp", "Amp", optional=True), Role("liq", kind="melt", optional=True)),
    build=_build,
    options=("h2o",),
)


def _a(d: dict[str, np.ndarray], el: str) -> np.ndarray:
    return d[f"a_{el}"]


def _fm(x: dict[str, np.ndarray]) -> np.ndarray:
    return x["x_FeO"] + x["x_MgO"] + x["x_MnO"]


def _anhydrous(x: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    dry = sum(v for k, v in x.items() if k != "x_H2O")
    return {k: v / dry for k, v in x.items() if k != "x_H2O"}


def _si_in_hbl(a: dict, x: dict, p: np.ndarray) -> np.ndarray:
    return 1977.0 - 165.0 * _a(a, "Si")


def _eq5(a: dict, x: dict, p: np.ndarray) -> np.ndarray:
    return (
        1781.0
        - 132.74 * _a(a, "Si")
        + 116.6 * _a(a, "Ti")
        - 69.41 * _a(a, "Fe")
        + 101.62 * _a(a, "Na")
    )


def _eq6(a: dict, x: dict, p: np.ndarray) -> np.ndarray:
    return (
        1687.0
        - 118.7 * _a(a, "Si")
        + 131.56 * _a(a, "Ti")
        - 71.41 * _a(a, "Fe")
        + 86.13 * _a(a, "Na")
        + 22.44 * p / 10.0
    )


def _eq8(a: dict, x: dict, p: np.ndarray) -> np.ndarray:
    return (
        1201.4
        - 97.93 * _a(a, "Si")
        + 201.82 * _a(a, "Ti")
        + 72.85 * _a(a, "Mg")
        + 88.9 * _a(a, "Na")
        + 40.65 * p / 10.0
    )


def _eq3(a: dict, x: dict, p: np.ndarray) -> np.ndarray:
    return 24429.2 / (
        2.31
        + 42.1 * x["x_FeO"]
        + 32.2 * x["x_CaO"]
        + 2.21 * np.log(x["x_SiO2"])
        - 1.4 * np.log(x["x_TiO2"])
        - 2.666 * np.log(_fm(x) * x["x_Al2O3"])
    )


def _eq4a(a: dict, x: dict, p: np.ndarray) -> np.ndarray:
    d_na = _a(a, "Na") / x["x_Na2O"]
    return 6383.4 / (
        -12.07
        + 45.4 * x["x_Al2O3"]
        + 12.21 * x["x_FeO"]
        - 0.415 * np.log(x["x_TiO2"])
        - 3.555 * np.log(x["x_Al2O3"])
        - 0.832 * np.log(x["x_Na2O"])
        - 0.481 * np.log(_fm(x) * x["x_Al2O3"])
        - 0.679 * np.log(d_na)
    )


def _eq9(a: dict, x: dict, p: np.ndarray) -> np.ndarray:
    d_al = _a(a, "Al") / x["x_Al2O3"]
    kd_na_k = (_a(a, "K") / _a(a, "Na")) / (x["x_K2O"] / x["x_Na2O"])
    return 10073.55 / (
        9.75
        + 0.934 * _a(a, "Si")
        - 1.454 * _a(a, "Ti")
        - 0.882 * _a(a, "Mg")
        - 1.123 * _a(a, "Na")
        - 0.322 * np.log(x["x_FeO"])
        - 0.15 * np.log(kd_na_k)
        - 0.759 * np.log(d_al)
    )


def _eq7a(a: dict, x: dict, t: np.ndarray) -> np.ndarray:
    d_al = _a(a, "Al") / x["x_Al2O3"]
    d_na = _a(a, "Na") / x["x_Na2O"]
    return (
        -30.93
        - 42.74 * np.log(d_al)
        - 42.16 * np.log(x["x_Al2O3"])
        + 633.0 * x["x_P2O5"]
        + 12.64 * x["x_H2O"]
        + 24.57 * _a(a, "Al")
        + 18.6 * _a(a, "K")
        + 4.0 * np.log(d_na)
    )


def _eq7b(a: dict, x: dict, t: np.ndarray) -> np.ndarray:
    d_al = _a(a, "Al") / x["x_Al2O3"]
    return (
        -64.79
        - 6.064 * np.log(d_al)
        + 61.75 * x["x_SiO2"]
        + 682.0 * x["x_P2O5"]
        - 101.9 * x["x_CaO"]
        + 7.85 * _a(a, "Al")
        - 46.46 * np.log(x["x_SiO2"])
        - 4.81 * np.log(x["x_Na2O"] + x["x_K2O"])
    )


def _eq7c(a: dict, x: dict, t: np.ndarray) -> np.ndarray:
    xa = _anhydrous(x)
    d_al = _a(a, "Al") / xa["x_Al2O3"]
    d_na = _a(a, "Na") / xa["x_Na2O"]
    return (
        -45.5
        - 46.3 * np.log(d_al)
        - 51.1 * np.log(xa["x_Al2O3"])
        + 439.0 * xa["x_P2O5"]
        + 26.6 * _a(a, "Al")
        + 22.5 * _a(a, "K")
        + 5.23 * np.log(d_na)
    )


#: name -> (function, kind, needs the liquid, takes a pressure)
_EQUATIONS: dict[str, tuple[Callable, str, bool, bool]] = {
    "Putirka2016SiInHbl": (_si_in_hbl, "T", False, False),
    "Putirka2016Eq5": (_eq5, "T", False, False),
    "Putirka2016Eq6": (_eq6, "T", False, True),
    "Putirka2016Eq8": (_eq8, "T", False, True),
    "Putirka2016Eq3": (_eq3, "T", True, False),
    "Putirka2016Eq4a": (_eq4a, "T", True, False),
    "Putirka2016Eq9": (_eq9, "T", True, False),
    "Putirka2016Eq7a": (_eq7a, "P", True, False),
    "Putirka2016Eq7b": (_eq7b, "P", True, False),
    "Putirka2016Eq7c": (_eq7c, "P", True, False),
}
# the amphibole is needed by all of them; the liquid only where the third entry says so


@dataclass(frozen=True)
class AmpLiqCalibration(Calibration):
    """One equation of Putirka (2016): a thermometer (``T``) or a barometer (``P``, no temperature term)."""

    options: ClassVar[tuple[str, ...]] = ()
    spec: ClassVar[MethodSpec | None] = SPEC
    needs_temperature: ClassVar[bool] = False

    @property
    def solves_for(self) -> str:  # type: ignore[override]
        return _EQUATIONS[self.name][1]

    @property
    def roles_needed(self) -> tuple[str, ...]:
        return ("amp", "liq") if _EQUATIONS[self.name][2] else ("amp",)

    @property
    def accepts_pressure(self) -> bool:
        return _EQUATIONS[self.name][3]

    @property
    def needs_pressure(self) -> bool:
        return _EQUATIONS[self.name][3]

    def _tables(self, data: pd.DataFrame) -> tuple[dict, dict]:
        has_liq = _EQUATIONS[self.name][2]
        need = [*AMP_COLUMNS, *(LIQ_COLUMNS if has_liq else ())]
        missing = [c for c in need if c not in data.columns]
        if missing:
            msg = f"data lacks column(s) {missing}; build them with amphibole_cations() and liquid_mole_fractions()"
            raise ValueError(msg)
        a = {c: data[c].to_numpy(dtype=float) for c in AMP_COLUMNS}
        x = {c: data[c].to_numpy(dtype=float) for c in LIQ_COLUMNS} if has_liq else {}
        return a, x

    def temperature(  # type: ignore[override]
        self, data: pd.DataFrame, *, pressure_kbar: Values = None, **options: Any
    ) -> pd.DataFrame:
        """Temperature in °C of amphiboles (and liquids).

        Args:
            data: Table with the ``a_*`` cations (and the ``x_*`` liquid mole fractions of equations 3, 4a and 9), as
                built by ``amphibole_cations`` and ``liquid_mole_fractions``.
            pressure_kbar: Pressure in kbar (equations 6 and 8 only, required there).
            **options: None.

        Returns:
            DataFrame with ``T_C`` (and ``P_kbar`` when given) and ``in_range``; ``attrs`` holds the metadata.

        Raises:
            ValueError: For a barometer, a missing column, a missing or surplus pressure.
            TypeError: For an unknown option.
        """
        if options:
            msg = f"unknown option(s) {sorted(options)}"
            raise TypeError(msg)
        fn, kind, _, uses_p = _EQUATIONS[self.name]
        if kind != "T":
            msg = f"{self.name} solves for pressure; use pressure(data)"
            raise ValueError(msg)
        if uses_p and pressure_kbar is None:
            msg = f"{self.name} needs pressure_kbar"
            raise ValueError(msg)
        if not uses_p and pressure_kbar is not None:
            msg = f"{self.name} has no pressure term"
            raise ValueError(msg)
        a, x = self._tables(data)
        p = (
            np.asarray(resolve(pressure_kbar, data, data.index), dtype=float)
            if uses_p
            else np.zeros(len(data))
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            t_c = fn(a, x, p)
        return self._result(data.index, t_c, p if uses_p else None)

    def pressure(  # type: ignore[override]
        self, data: pd.DataFrame, *, temperature_c: Values = None
    ) -> pd.DataFrame:
        """Pressure in kbar of amphibole-liquid pairs (equations 7a, 7b, 7c).

        Args:
            data: Table with the ``a_*`` cations and ``x_*`` liquid mole fractions.
            temperature_c: Not accepted: the equations have no temperature term.

        Returns:
            DataFrame with ``P_kbar`` and ``in_range``.
        """
        fn, kind, _, _ = _EQUATIONS[self.name]
        if kind != "P":
            msg = f"{self.name} solves for temperature; use temperature(data)"
            raise ValueError(msg)
        if temperature_c is not None:
            msg = f"{self.name} has no temperature term"
            raise ValueError(msg)
        a, x = self._tables(data)
        with np.errstate(divide="ignore", invalid="ignore"):
            p = fn(a, x, np.zeros(len(data)))
        ok = np.isfinite(p)
        out = pd.DataFrame({"P_kbar": p, "in_range": ok}, index=data.index)
        out.attrs.update(
            calibration=self.name,
            method=self.method,
            reference=self.reference,
            uncertainty=self.uncertainty,
        )
        return out


_REF = "Putirka 2016, Am. Mineral. 101, 841-858"
_ANY = (-np.inf, np.inf)


def _cal(name: str, method: str, where: str, unc: str) -> AmpLiqCalibration:
    return AmpLiqCalibration(
        name=name,
        method=method,
        reference=f"{_REF}, {where}",
        t_range_c=_ANY,
        kelvin_offset=0.0,
        uncertainty=unc,
    )


SiInHbl = _cal(
    "Putirka2016SiInHbl",
    "Amp-T",
    "Si in hornblende (p. 850); 'by no means a recommended model'",
    "+-44 C (0.23 apfu), R2 0.80, n = 161",
)
Eq5 = _cal(
    "Putirka2016Eq5", "Amp-T", "eq. 5 (p. 850)", "+-30 C on the calibration data"
)
Eq6 = _cal("Putirka2016Eq6", "Amp-T", "eq. 6 (p. 850); P in kbar", "+-28 C")
Eq8 = _cal(
    "Putirka2016Eq8",
    "Amp-T",
    "eq. 8 (p. 854); P in kbar; Mg-Fe-Mn-Li amphiboles excluded",
    "+-47 C on DS1 + DS2 (n = 539)",
)
Eq3 = _cal(
    "Putirka2016Eq3",
    "Amp-Liq",
    "eq. 3 (p. 850); 0.5-25 kbar; FmAl is the product Fm * Al2O3",
    "+-33 C, R2 0.91, n = 154",
)
Eq4a = _cal("Putirka2016Eq4a", "Amp-Liq", "eq. 4a (p. 850)", "+-23 C, R2 0.93, n = 155")
Eq9 = _cal(
    "Putirka2016Eq9",
    "Amp-Liq",
    "eq. 9 (p. 854)",
    "+-39 C (n = 549, DS1 + DS2); +-27 C on DS1",
)
Eq7a = _cal(
    "Putirka2016Eq7a",
    "Amp-Liq-P",
    "eq. 7a (p. 850); hydrous liquid, H2O required",
    "SEE 1.6 kbar (R2 0.9, n = 156); single grains of test data 3.6 to 4.3 kbar",
)
Eq7b = _cal(
    "Putirka2016Eq7b",
    "Amp-Liq-P",
    "eq. 7b (p. 850); hydrous liquid",
    "SEE 1.7 kbar (R2 0.9, n = 156); better than 7a for T <= 800 C, Fe#amp < 0.65",
)
Eq7c = _cal(
    "Putirka2016Eq7c",
    "Amp-Liq-P",
    "eq. 7c (p. 851); anhydrous liquid",
    "SEE not read",
)

CALIBRATIONS = (SiInHbl, Eq5, Eq6, Eq8, Eq3, Eq4a, Eq9, Eq7a, Eq7b, Eq7c)
