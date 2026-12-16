"""M1 and M2 site fractions of clino- and orthopyroxene for the thermobarometers.

``Mineral.site_allocations`` (``df.mineral.site_allocations(Cpx)``) fills the sites by a fixed priority list, so
all Mg goes to M1 first and Fe²⁺ to M2: the fully *ordered* limit. The pyroxene thermobarometers need other
distributions of Mg and Fe²⁺: Wood and Banno (1973, eqs. 24-25) take Fe²⁺ and Mg as randomly mixed on the
sites that the other cations leave free, and their garnet-orthopyroxene barometer (eq. 17) takes the Fe-Mg
distribution of orthopyroxene from an ideal two-site exchange, ``dG = 7000 - 2.4 T`` cal (p. 114).
[`site_fractions`][petropandas.thermobaro.pyroxene_sites.site_fractions] returns the occupancy of T, M1 and M2
for these schemes, with the cations that no scheme moves fixed: Si, Al(IV) on T; Al(VI), Ti, Cr, Fe³⁺ on M1;
Ca, Na, Mn on M2.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from petropandas._calc import (
    mg_on_m1_exchange,  # noqa: F401  (kept importable from here)
)

_SITES = {
    "T": (2.0, ("Si{4+}", "Al{3+}")),
    "M1": (1.0, ("Al{3+}", "Ti{4+}", "Cr{3+}", "Fe{3+}", "Mg{2+}", "Fe{2+}")),
    "M2": (1.0, ("Ca{2+}", "Na{+}", "Mn{2+}", "Mg{2+}", "Fe{2+}")),
}
FE3_METHODS = ("charge_balance", "droop", "none")
MG_FE_SCHEMES = ("random", "exchange", "ordered")


def site_fractions(
    data: pd.DataFrame,
    mineral: object = "Opx",
    *,
    fe3: str = "charge_balance",
    mg_fe: str = "random",
    temperature_c: float | np.ndarray | pd.Series | None = None,
) -> pd.DataFrame:
    """Occupancy of the T, M1 and M2 sites of a pyroxene from an oxide analysis.

    The analysis is normalised to 6 oxygens. Si and then Al(IV) fill T; Al(VI), Ti, Cr and Fe³⁺ go to M1;
    Ca, Na and Mn to M2 (Wood and Banno 1973, eqs. 24-25); Mg and Fe²⁺ fill what is left of M1 and M2 at the Mg# of
    the analysis, distributed as ``mg_fe`` says. Occupancies are in formula units; M1 and M2 hold 1.0 each, T 2.0, so an M1 or M2 occupancy is also a site
    fraction.

    Args:
        data: Pyroxene analyses, oxide columns in wt%.
        mineral: ``"Opx"`` or ``"Cpx"`` (or the ``Opx``, ``Cpx`` instance).
        fe3: ``"charge_balance"`` (default) takes Fe³⁺ = Al(IV) + Na - Al(VI) - Cr - 2 Ti (Papike et al. 1974, as
            Putirka 2008 p. 96), limited to 0 and the total Fe; ``"droop"`` takes the Droop (1987) split of
            ``df.mineral.apfu``; ``"none"`` takes all Fe as Fe²⁺.
        mg_fe: ``"random"`` (default) gives Mg and Fe²⁺ the same Mg/(Mg + Fe²⁺) on both sites, the ideal
            assumption of Wood and Banno (1973); ``"exchange"`` puts them in the ideal two-site equilibrium of
            Wood and Banno (1973, p. 114), ``dG = 7000 - 2.4 T`` cal (orthopyroxene only; needs
            ``temperature_c``); ``"ordered"`` fills M1 with Mg first and M2 with Fe²⁺ first, as
            ``Mineral.site_allocations`` does.
        temperature_c: Temperature in °C for ``mg_fe="exchange"``: scalar, array-like or Series.

    Returns:
        DataFrame with ``(site, cation)`` columns in ion notation, e.g. ``("M1", "Mg{2+}")``, plus a
        ``(site, "_vacancy")`` column per site: capacity minus the occupied amount (positive for vacancies, negative
        for an excess that the cations cannot fit).

    Raises:
        ValueError: If ``mineral``, ``fe3`` or ``mg_fe`` is unknown, ``mg_fe="exchange"`` is asked for clinopyroxene or
            without a temperature.
    """
    from petropandas.thermobaro._base import deprecated

    deprecated("site_fractions", "Formula.site_fractions() of an Opx/Cpx variant")
    from petropandas import Cpx, Opx

    name = getattr(mineral, "abbreviation", mineral)
    if name not in ("Opx", "Cpx"):
        msg = f"mineral must be 'Opx' or 'Cpx', not {mineral!r}"
        raise ValueError(msg)
    if fe3 not in FE3_METHODS:
        msg = f"fe3 must be one of {FE3_METHODS}"
        raise ValueError(msg)
    if mg_fe not in MG_FE_SCHEMES:
        msg = f"mg_fe must be one of {MG_FE_SCHEMES}"
        raise ValueError(msg)
    base = Opx if name == "Opx" else Cpx
    variant = base.variant(fe3=fe3, occupancy=mg_fe)
    return data.mineral.formula(variant).site_fractions(temperature_c=temperature_c)


def enstatite_activity(sites: pd.DataFrame) -> np.ndarray:
    """Ideal two-site activity of Mg₂Si₂O₆, ``X_Mg(M1) X_Mg(M2)``, from [`site_fractions`][petropandas.thermobaro.pyroxene_sites.site_fractions].

    This is the "idealized" activity of Wood and Banno (1973, eqs. 24-25), not a thermodynamic activity.

    Args:
        sites: Output of ``site_fractions``.

    Returns:
        The product of the Mg occupancies of M1 and M2.
    """
    return sites[("M1", "Mg{2+}")].to_numpy() * sites[("M2", "Mg{2+}")].to_numpy()
