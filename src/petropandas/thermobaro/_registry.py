"""Registry of all calibrations, looked up by method or by name."""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import pandas as pd

from petropandas.thermobaro import (
    amphibole_barometer,
    amphibole_liquid,
    amphibole_plagioclase,
    beattie,
    biotite,
    chlorite,
    fe_ti_oxides,
    feldspar_liquid,
    feldspar_ternary,
    garnet_biotite,
    garnet_biotite_barometers,
    garnet_clinopyroxene,
    garnet_cordierite,
    garnet_hornblende_barometers,
    garnet_muscovite,
    garnet_orthopyroxene,
    olivine_liquid,
    plagioclase_liquid,
    pyroxene,
    pyroxene_liquid,
    quartz,
    rutile,
    saturation,
    solution_models,
    titanite,
    two_pyroxene,
    white_mica,
    zircon,
)
from petropandas.thermobaro._base import Calibration

#: Default calibration of each method: the most-cited paper that contains a
#: calibration of the method, by the number of citing works Crossref lists
#: (``is-referenced-by-count``, 2026-12-11; Crossref counts only citing works
#: with registered references, so they are lower than Scopus or Google Scholar).
#: Counts: Ti-in-zircon Ferry and Watson 2007 2182, Watson et al. 2006 1692,
#: Watson and Harrison 2005 834; Zr-in-rutile Ferry and Watson 2007 2182 and
#: Watson et al. 2006 1692 (both papers also hold the zircon calibration, so
#: the counts cannot be split by method), Tomkins et al. 2007 673, Zack et al.
#: 2004 497, Kohn 2020 136; Ti-in-quartz Wark and Watson 2006 655, Thomas et al.
#: 2010 457, Huang and Audetat 2012 390; Grt-Bt Ferry and Spear 1978 1197 (the
#: other two have no DOI in Crossref); Grt-Cpx Ellis and Green 1979 1287, Krogh Ravna
#: 2000 646, Krogh 1988 601, Powell 1985 520; Amp-Pl Holland and Blundy 1994 1943 (two
#: calibrations in one paper: thermometer A, which needs quartz, is chosen here by the
#: package, not by the counts), Blundy and Holland 1990 759; Opx-Cpx, Ca-in-Opx, Na-Opx-Cpx and Al-in-Opx
#: Brey and Kohler 1990 1928, Wells 1977 1294 and Wood and Banno 1973 894 (the last two are two-pyroxene thermometers; Wood and Banno also holds a Grt-Opx barometer; Brey and Kohler holds all of the others; for the two-pyroxene thermometer the package picks
#: eq. 9, the T_BKN the paper recommends); Al-in-Hbl Schmidt 1992 1192, Anderson and Smith 1995 1040, Johnson and Rutherford 1989 13 (the three equations are all secondary or restated in Anderson and Smith). Mt-Ilm Spencer and Lindsley 1981 is the default by choice of the package: neither it nor Andersen and Lindsley 1988 has a Crossref record with a citation count, and it is the only one that also gives log fO2. Cpx-Liq and Cpx-Liq-P: all equations are in one paper (Putirka 2008), so the defaults are the package's choice: eq. 33 (Jd-DiHd exchange) and eq. 31 (global calibration, liquid composition and temperature). Opx-Cpx-P (two-pyroxene barometers, equations 38 and 39 of Putirka 2008): eq. 39, the one with the smaller printed error that uses a temperature; the Putirka thermometers 36 and 37 are registered under Opx-Cpx next to the Brey and Kohler forms and do not change its default. Opx-Liq has only Beattie 1993; Ol-Liq (eqs. 13 and 14, and Beattie 1993), Pl-Liq (eqs. 23, 24a, 26) and Afs-Liq (eq. 24b) are all in Putirka 2008, so the package picks: eq. 14 (smaller printed error than eq. 13: 51 against 71 C), eq. 23 (first of the hydrous plagioclase-liquid forms) and eq. 24b (the only one). A default says what is cited most, not what
#: is best: calibrations differ by tens of degrees, so name the one you use. Zr-in-titanite (Hayden 2008), Ap-saturation (Harrison and Watson 1984) and Ti-in-biotite (Henry et al. 2005) each have one calibration; Zrn-saturation has two and the default is the package's choice, Boehnke et al. 2013, which re-fits Watson and Harrison 1983 and removes the underprediction of Zr that the 1983 form shows in 25 of 28 runs.
DEFAULTS: dict[str, str] = {
    "Ti-in-zircon": "FerryWatson2007",
    "Ti-in-quartz": "WarkWatson2006",
    "Zr-in-rutile": "FerryWatson2007",
    "Grt-Bt": "FerrySpear1978",
    "Grt-Cpx": "EllisGreen1979",
    "Amp-Pl": "HollandBlundy1994A",
    "Opx-Cpx": "BreyKohler1990",
    "Ca-in-Opx": "BreyKohler1990",
    "Na-Opx-Cpx": "BreyKohler1990",
    "Al-in-Opx": "BreyKohler1990",
    "Al-in-Hbl": "Schmidt1992",
    "Mt-Ilm": "SpencerLindsley1981",
    "Cpx-Liq": "Putirka2008Eq33",
    "Cpx-Liq-P": "Putirka2008Eq31",
    "Opx-Cpx-P": "Putirka2008Eq39",
    "Ol-Liq": "Putirka2008Eq14",
    "Opx-Liq": "Beattie1993",
    "Pl-Liq-P": "Putirka2005C",
    "Amp-T": "Putirka2016Eq5",
    "Grt-Hbl": "GrahamPowell1984",
    "Grt-Opx": "Harley1984",
    "Grt-Crd": "KanekoMiyano2004",
    "Grt-Ms": "WuZhao2006A",
    "Grt-Bt-Pl-Qz": "WuEtAl2004Mg",
    "Grt-Ms-Pl-Qz": "WuZhao2006MgA",
    "Grt-Opx-Pl-Qz": "PerkinsChipera1985Mg",
    "Grt-Hbl-Pl-Qz": "KohnSpear1990Mg",
    "Ol-Sp": "Fabries1979",
    "Cc-Dol": "AnovitzEssene1987",
    "Sd-Ank": "AnovitzEssene1987SdAnk",
    "Two-Feldspar": "Stormer1975",
    "GASP": "HodgesSpear1982",
    "Amp-Liq": "Putirka2016Eq4a",
    "Amp-Liq-P": "Putirka2016Eq7b",
    "Pl-Liq": "Putirka2008Eq23",
    "Afs-Liq": "Putirka2008Eq24b",
    "Zr-in-titanite": "Hayden2008",
    "Zrn-saturation": "Boehnke2013",
    "Ap-saturation": "HarrisonWatson1984",
    "Ti-in-biotite": "HenryEtAl2005",
    # the three forms of one paper are bulk-composition classes; the package picks the pelitic one
    "Grt-Phe": "GreenHellman1982Pelitic",
    "Si-in-Phe": "MassonneSchreyer1987",
    "Chl-Qz": "BourdelleEtAl2013",
    "Grt-Ky-Phe-Qz": "CoggonHolland2002Fe",
}

#: Category of each method, as grouped in the documentation (see ``CATEGORY_ORDER``).
CATEGORIES: dict[str, str] = {
    "Ti-in-zircon": "Trace-element thermometers",
    "Ti-in-quartz": "Trace-element thermometers",
    "Zr-in-rutile": "Trace-element thermometers",
    "Zr-in-titanite": "Trace-element thermometers",
    "Ti-in-biotite": "Trace-element thermometers",
    "Zrn-saturation": "Accessory-mineral saturation thermometers",
    "Ap-saturation": "Accessory-mineral saturation thermometers",
    "Grt-Bt": "Exchange thermometers",
    "Grt-Cpx": "Exchange thermometers",
    "Grt-Hbl": "Exchange thermometers",
    "Grt-Opx": "Exchange thermometers",
    "Grt-Crd": "Exchange thermometers",
    "Grt-Ms": "Exchange thermometers",
    "Grt-Phe": "Exchange thermometers",
    "Si-in-Phe": "Single-phase thermobarometers",
    "Chl-Qz": "Single-phase thermobarometers",
    "Grt-Ky-Phe-Qz": "Net-transfer barometers",
    "Grt-Bt-Pl-Qz": "Net-transfer barometers",
    "Grt-Ms-Pl-Qz": "Net-transfer barometers",
    "Ol-Sp": "Exchange thermometers",
    "Mt-Ilm": "Exchange thermometers",
    "Amp-Pl": "Exchange thermometers",
    "Opx-Cpx": "Solvus thermometers",
    "Ca-in-Opx": "Solvus thermometers",
    "Na-Opx-Cpx": "Solvus thermometers",
    "Two-Feldspar": "Solvus thermometers",
    "Cc-Dol": "Solvus thermometers",
    "Sd-Ank": "Exchange thermometers",
    "GASP": "Net-transfer barometers",
    "Grt-Opx-Pl-Qz": "Net-transfer barometers",
    "Grt-Hbl-Pl-Qz": "Net-transfer barometers",
    "Opx-Cpx-P": "Net-transfer barometers",
    "Al-in-Opx": "Single-phase thermobarometers",
    "Al-in-Hbl": "Single-phase thermobarometers",
    "Amp-T": "Single-phase thermobarometers",
    "Cpx-Liq": "Mineral-liquid thermobarometers",
    "Cpx-Liq-P": "Mineral-liquid thermobarometers",
    "Ol-Liq": "Mineral-liquid thermobarometers",
    "Opx-Liq": "Mineral-liquid thermobarometers",
    "Pl-Liq": "Mineral-liquid thermobarometers",
    "Pl-Liq-P": "Mineral-liquid thermobarometers",
    "Afs-Liq": "Mineral-liquid thermobarometers",
    "Amp-Liq": "Mineral-liquid thermobarometers",
    "Amp-Liq-P": "Mineral-liquid thermobarometers",
}

#: The categories in the order the documentation lists them.
CATEGORY_ORDER: tuple[str, ...] = (
    "Trace-element thermometers",
    "Accessory-mineral saturation thermometers",
    "Exchange thermometers",
    "Solvus thermometers",
    "Net-transfer barometers",
    "Single-phase thermobarometers",
    "Mineral-liquid thermobarometers",
)


class CalibrationRegistry:
    """All calibrations of all methods, looked up by method and name.

    The instance ``petropandas.thermobaro.registry`` holds every calibration (iterate it, or
    use ``len``). Method names are case-insensitive. Each method has one documented
    *default*, the most-cited calibration, which is a convenience and not a recommendation.
    The list by type is on [Theory → Calibrations](../theory/calibrations.md).

    Examples:
        >>> from petropandas import thermobaro as tb
        >>> tb.registry.methods[:3]
        >>> [c.name for c in tb.registry.by_method("Grt-Bt")]
        >>> cal = tb.registry.get("Grt-Bt", "HodgesSpear1982")
        >>> tb.registry.table().query("method == 'Grt-Bt'")
    """

    def __init__(self, calibrations: Iterable[Calibration]) -> None:
        self._items = tuple(calibrations)
        keys = [f"{c.method}/{c.name}" for c in self._items]
        if len(set(keys)) != len(keys):
            msg = "duplicate calibration key"
            raise ValueError(msg)

    def __iter__(self) -> Iterator[Calibration]:
        return iter(self._items)

    def __len__(self) -> int:
        return len(self._items)

    @property
    def methods(self) -> list[str]:
        """Method names in registration order (``"Ti-in-zircon"``, ``"Grt-Bt"``, ...)."""
        return list(dict.fromkeys(c.method for c in self._items))

    def by_method(self, method: str) -> list[Calibration]:
        """Every calibration of one method.

        Args:
            method: Method name, case-insensitive, e.g. ``"Grt-Bt"``.

        Returns:
            The calibrations in registration order.

        Raises:
            ValueError: If the method is unknown (the message lists the known ones).
        """
        found = [c for c in self._items if c.method.lower() == method.lower()]
        if not found:
            msg = f"unknown method {method!r}; known: {self.methods}"
            raise ValueError(msg)
        return found

    def get(self, method: str, name: str) -> Calibration:
        """One calibration by method and name.

        Args:
            method: Method name, case-insensitive.
            name: Author-year name, case-insensitive, e.g. ``"FerrySpear1978"``.

        Returns:
            The calibration object, ready for ``.temperature()`` or ``.pressure()``.

        Raises:
            ValueError: If the method or the name is unknown.
        """
        for c in self.by_method(method):
            if c.name.lower() == name.lower():
                return c
        msg = f"no calibration {name!r} for {method!r}; known: {[c.name for c in self.by_method(method)]}"
        raise ValueError(msg)

    def default(self, method: str) -> Calibration:
        """The default calibration of ``method``: the most-cited paper containing a calibration of it.

        See ``DEFAULTS`` for the counts and their limits. The default is a convenience,
        not a recommendation; every calibration stays available by name.

        Args:
            method: Method name, case-insensitive.

        Returns:
            The default calibration of the method.

        Raises:
            ValueError: If the method is unknown or has no default.
        """
        found = self.by_method(method)
        name = DEFAULTS.get(found[0].method)
        if name is None:
            msg = f"no default calibration for {found[0].method!r}"
            raise ValueError(msg)
        return self.get(found[0].method, name)

    def methods_for(self, roles: Iterable[str]) -> list[str]:
        """Methods with a calibration that can run with the given phase roles.

        Args:
            roles: Role names (``"grt"``, ``"bt"``, ...) or a mapping keyed by them.

        Returns:
            Method names in registration order.

        Examples:
            >>> tb.registry.methods_for(["grt", "bt"])
        """
        have = set(roles)
        found = []
        for method in self.methods:
            cals = self.by_method(method)
            if any(c.spec is not None and set(c.roles_needed) <= have for c in cals):
                found.append(method)
        return found

    def table(self) -> pd.DataFrame:
        """One row per calibration, as a DataFrame.

        Returns:
            Columns ``category``, ``method``, ``name``, ``t_range_c``, ``p_range_kbar``,
            ``default`` (whether it is the default of its method) and ``reference`` (the full citation).
        """
        return pd.DataFrame(
            [
                {
                    "category": CATEGORIES.get(c.method),
                    "method": c.method,
                    "name": c.name,
                    "t_range_c": c.t_range_c,
                    "p_range_kbar": c.p_range_kbar,
                    "default": DEFAULTS.get(c.method) == c.name,
                    "reference": c.reference,
                }
                for c in self._items
            ]
        )


registry = CalibrationRegistry(
    [
        *zircon.CALIBRATIONS,
        *quartz.CALIBRATIONS,
        *rutile.CALIBRATIONS,
        *garnet_biotite.CALIBRATIONS,
        *garnet_clinopyroxene.CALIBRATIONS,
        *amphibole_plagioclase.CALIBRATIONS,
        *fe_ti_oxides.CALIBRATIONS,
        *pyroxene_liquid.CALIBRATIONS,
        *pyroxene.CALIBRATIONS,
        *two_pyroxene.CALIBRATIONS,
        *olivine_liquid.CALIBRATIONS,
        *beattie.CALIBRATIONS,
        *plagioclase_liquid.CALIBRATIONS,
        *amphibole_liquid.CALIBRATIONS,
        *solution_models.CALIBRATIONS,
        *feldspar_ternary.CALIBRATIONS,
        *feldspar_liquid.CALIBRATIONS,
        *amphibole_barometer.CALIBRATIONS,
        *titanite.CALIBRATIONS,
        *saturation.CALIBRATIONS,
        *biotite.CALIBRATIONS,
        *garnet_orthopyroxene.CALIBRATIONS,
        *garnet_hornblende_barometers.CALIBRATIONS,
        *garnet_cordierite.CALIBRATIONS,
        *garnet_biotite_barometers.CALIBRATIONS,
        *garnet_muscovite.CALIBRATIONS,
        *white_mica.CALIBRATIONS,
        *chlorite.CALIBRATIONS,
    ]
)
