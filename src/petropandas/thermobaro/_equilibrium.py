"""Mineral-liquid equilibrium tests: boolean masks that flag pairs out of equilibrium, never drop them.

``check_equilibrium(ol=olivine, liq=melt)`` gives the Fe-Mg exchange coefficient
``K_D = (FeO/MgO)^mineral / (FeO/MgO)^liquid`` (molar, all iron as FeO) and whether it lies within the range the
authors accept for a pair in equilibrium; for plagioclase ``K_D(Ab-An)`` of Putirka (2008) at the temperature of the pair.

=============  ==========================  ===================================================================
Mineral        Accepted ``K_D``            Source
=============  ==========================  ===================================================================
``ol``         0.30 +- 0.03                Roeder and Emslie (1970), as used by Putirka (1996, 2008)
``cpx``        0.28 +- 0.08                Putirka (2008)
``opx``        0.29 +- 0.06                Putirka (2008)
``amp``        0.28 +- 0.11                Putirka (2016, eq. 2; 10th-90th percentile 0.13-0.41)
``pl``         0.10 +- 0.05 below 1050 C,  Putirka (2008), eq. 25 and text
               0.27 +- 0.11 at or above
=============  ==========================  ===================================================================

The ranges for ``cpx``, ``opx`` and ``pl`` are the published values quoted from the paper's text; the vault
holds the olivine and amphibole ones. Pass ``tolerance=`` (and ``center=``) to use your own.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from petropandas._core import MW
from petropandas.thermobaro._pairing import align_phases

#: role -> (K_D, tolerance)
RANGES: dict[str, tuple[float, float]] = {
    "ol": (0.30, 0.03),
    "cpx": (0.28, 0.08),
    "opx": (0.29, 0.06),
    "amp": (0.28, 0.11),
}
_PL_LOW = (0.10, 0.05)  # below 1050 C
_PL_HIGH = (0.27, 0.11)
_PL_SPLIT_C = 1050.0
_FE_FROM_FE2O3 = 2.0 * MW("FeO") / MW("Fe2O3")


def _feo_mgo(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Moles of FeO (all iron as FeO) and of MgO per 100 g."""
    ox = df.oxides()
    feo = (ox["FeO"].to_numpy(float) if "FeO" in ox else 0.0) + (
        ox["Fe2O3"].to_numpy(float) * _FE_FROM_FE2O3 if "Fe2O3" in ox else 0.0
    )
    mgo = ox["MgO"].to_numpy(float) if "MgO" in ox else np.zeros(len(ox))
    return np.asarray(feo) / MW("FeO"), mgo / MW("MgO")


def fe_mg_kd(mineral: pd.DataFrame, liq: pd.DataFrame) -> np.ndarray:
    """Molar ``(FeO/MgO)^mineral / (FeO/MgO)^liquid`` of paired rows (all iron as FeO)."""
    fm, mm = _feo_mgo(mineral)
    fl, ml = _feo_mgo(liq)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (fm / mm) / (fl / ml)


def ab_an_kd(pl: pd.DataFrame, liq: pd.DataFrame) -> np.ndarray:
    """``K_D(Ab-An) = (X_Ab X_CaO X_AlO1.5) / (X_An X_NaO0.5 X_SiO2)`` of plagioclase and liquid cation fractions."""
    from petropandas import Pl
    from petropandas.thermobaro.pyroxene_liquid import liquid_compositions

    em = pl.mineral.end_members(Pl)  # percent; only the ratio Ab/An enters
    c = liquid_compositions(liq)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (
            em["Ab"].to_numpy(float)
            * c["liq_Ca"].to_numpy()
            * c["liq_Al"].to_numpy()
            / (
                em["An"].to_numpy(float)
                * c["liq_Na"].to_numpy()
                * c["liq_Si"].to_numpy()
            )
        )


def check_equilibrium(
    *,
    liq: pd.DataFrame,
    pair_on: str | None = None,
    align: str | None = None,
    temperature_c: Any = None,
    center: float | None = None,
    tolerance: float | None = None,
    **mineral: pd.DataFrame,
) -> pd.DataFrame:
    """Test whether mineral-liquid pairs are in Fe-Mg (or Ab-An) equilibrium.

    Args:
        liq: Liquid analyses, oxide columns in wt%.
        pair_on: Column or index level pairing the rows (see ``align_phases``).
        align: ``"index"`` or ``"position"`` when no key is given.
        temperature_c: Temperature in °C of the pairs (scalar, array-like or Series); only plagioclase needs it
            (the accepted ``K_D(Ab-An)`` changes at 1050 °C).
        center: Your own ``K_D`` (replaces the published one).
        tolerance: Your own half-width (replaces the published one).
        **mineral: Exactly one mineral by role: ``ol=``, ``cpx=``, ``opx=``, ``amp=`` or ``pl=``,
            oxide analyses in wt%.

    Returns:
        DataFrame with ``K_D``, ``K_D_expected``, ``tolerance`` and the boolean ``in_equilibrium``,
        one row per pair; ``attrs["test"]`` names the exchange tested.

    Raises:
        TypeError: Unless exactly one known mineral role is given.
        ValueError: For a plagioclase test without a temperature.
    """
    unknown = set(mineral) - {*RANGES, "pl"}
    if unknown or len(mineral) != 1:
        msg = (
            f"give exactly one of ol=, cpx=, opx=, amp= or pl= (got {sorted(mineral)})"
        )
        raise TypeError(msg)
    (role, phase), *_ = mineral.items()
    aligned, info = align_phases(
        {"liq": liq, role: phase}, pair_on=pair_on, align=align
    )
    if role == "pl":
        if temperature_c is None:
            msg = "the plagioclase test needs temperature_c (the accepted K_D(Ab-An) changes at 1050 C)"
            raise ValueError(msg)
        t = np.broadcast_to(
            np.asarray(temperature_c, dtype=float), (len(aligned["liq"]),)
        )
        kd = ab_an_kd(aligned["pl"], aligned["liq"])
        hot = t >= _PL_SPLIT_C
        exp = np.where(hot, _PL_HIGH[0], _PL_LOW[0])
        tol = np.where(hot, _PL_HIGH[1], _PL_LOW[1])
        test = "K_D(Ab-An)"
    else:
        kd = fe_mg_kd(aligned[role], aligned["liq"])
        exp0, tol0 = RANGES[role]
        exp = np.full(len(kd), exp0)
        tol = np.full(len(kd), tol0)
        test = "K_D(Fe-Mg)"
    if center is not None:
        exp = np.full(len(kd), float(center))
    if tolerance is not None:
        tol = np.full(len(kd), float(tolerance))
    ok = np.isfinite(kd) & (np.abs(kd - exp) <= tol)
    out = pd.DataFrame(
        {"K_D": kd, "K_D_expected": exp, "tolerance": tol, "in_equilibrium": ok},
        index=aligned["liq"].index,
    )
    out.attrs.update(test=test, mineral=role, pairing=info)
    return out
