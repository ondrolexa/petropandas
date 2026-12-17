"""The structural formula of a set of analyses, computed once.

`Mineral.formula` turns oxide analyses into a `Formula`: the preprocessed
oxides, the cations normalised on the mineral's basis (``ions_raw``), the
cations after the Fe³⁺ split (``ions``) and the site allocation (``sites``).
Everything else (``apfu``, ``end_members``, stoichiometry QC, hpxeos phases,
the thermobarometer inputs) reads these frames instead of recomputing them,
so all of them see the same numbers. The frames are plain DataFrames; a
`Formula` is a record of one calculation, not a sample object.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import pandas as pd

from petropandas import _calc

if TYPE_CHECKING:
    from petropandas._minerals import Mineral


@dataclass(frozen=True, eq=False)
class Formula:
    """The structural formula of a set of analyses: the one calculation everything reads.

    Returned by `Mineral.formula` (or ``df.mineral.formula(mineral)``). Keep it when you
    want several results, so the normalisation and Fe3+ split are done once: the methods
    below are views of the stored tables. See [Design](../design/minerals.md) for how the
    stages relate and [Theory](../theory/formula-recalculation.md) for the maths.

    Examples:
        >>> f = Grt.formula(grt_oxides)
        >>> f.ions                  # cations on 12 O with Fe3+ split
        >>> f.apfu(), f.end_members(), f.quality()

    Attributes:
        mineral: The (stateless) mineral that produced it.
        oxides: Oxide wt% after the mineral's preprocessing (e.g. FeO moved to
            Fe2O3 for epidote and titanite).
        total: Analytical total, the sum of the oxide columns of the input.
        ions_raw: Cations normalised on the mineral's basis, before the
            valence split (ion-named columns, e.g. ``"Fe{2+}"`` holds all iron).
        ions: ``ions_raw`` after the valence splits (Fe³⁺/Fe²⁺).
        sites: Site allocation, columns ``(site, cation)`` plus
            ``(site, "_unallocated")``.
    """

    mineral: Mineral
    oxides: pd.DataFrame
    total: pd.Series
    ions_raw: pd.DataFrame
    ions: pd.DataFrame
    sites: pd.DataFrame

    @property
    def index(self) -> pd.Index:
        """Row index of the analyses."""
        return self.ions.index

    def apfu(self) -> pd.DataFrame:
        """Atoms per formula unit: the cations assigned to a site, summed over sites.

        Returns:
            DataFrame of ion columns ordered by decreasing charge then increasing ionic
            radius. Cations that fit no site are not included; use ``ions`` for the full sum.
        """
        cols = [c for c in self.sites.columns if c[1] != "_unallocated"]
        if not cols:
            return pd.DataFrame(index=self.index)
        result = self.sites[cols].T.groupby(level=1).sum().T
        return _calc.sort_apfu_columns(result)

    def site_allocations(self) -> pd.DataFrame:
        """Site allocation of the cations.

        Returns:
            DataFrame with ``(site, ion)`` columns plus ``(site, "_unallocated")`` for what
            does not fit.
        """
        return self.sites

    def end_members(self, **kwargs: Any) -> pd.DataFrame:
        """End-member proportions in mol%, from the mineral's own algorithm.

        Args:
            **kwargs: Passed to the mineral, e.g. ``order_parameters`` for hpxeos phases.

        Returns:
            DataFrame with one column per end-member, rows summing to 100.
        """
        return self.mineral._end_members(self, **kwargs)

    def site_fractions(self, **kwargs: Any) -> pd.DataFrame:
        """Occupancy of the sites by the mineral's ``occupancy`` scheme (pyroxenes).

        Args:
            **kwargs: Passed to the mineral, e.g. ``temperature_c`` for ``occupancy="exchange"``.

        Returns:
            DataFrame of site fractions, with a vacancy column per site.
        """
        return self.mineral._site_fractions(self, **kwargs)

    def _cations(self) -> pd.DataFrame:
        """``ions`` without hydrogen, which is on no site and in no cation total."""
        return self.ions.drop(columns="H{+}", errors="ignore")

    def check(self) -> pd.DataFrame:
        """Stoichiometry criteria, each scored 0 (impossible) to 1 (perfect).

        Columns: ``analytical_total``, ``cation_deviation``, ``charge_balance``,
        ``fe3+_validity``, ``site_vacancies``, ``leftover_cations``,
        ``tetrahedral_fill``; criteria the mineral does not define are dropped.
        What each compares is tabulated in
        [Theory](../theory/formula-recalculation.md#6-stoichiometry-scores).

        Returns:
            DataFrame with one column per applicable criterion.
        """
        m = self.mineral
        cations = self._cations()
        total, basis = self.total, m.charge_basis or m.n_oxygens
        charges = self.ions
        if (
            m.n_oxygens_hydrous is not None or m.channel_water
        ) and "H2O" in self.oxides.columns:
            water = pd.to_numeric(self.oxides["H2O"], errors="coerce").fillna(0.0)
            # the ranges of the totals are anhydrous; the charges are not
            total = total - water.clip(lower=0.0)
            if m.channel_water:
                charges = cations  # the channel water is outside the basis
            else:
                ratio = m.n_oxygens_hydrous / m.n_oxygens
                basis = pd.Series(float(basis), index=self.index).where(
                    water <= 0, basis * ratio
                )
        result = pd.DataFrame(
            {
                "analytical_total": _calc.score_analytical_total(
                    total, m.analytical_total_range
                ),
                "cation_deviation": _calc.score_cation_deviation(
                    cations, m.ideal_cations
                ),
                "charge_balance": _calc.score_charge_balance(charges, basis),
                "fe3+_validity": _calc.score_fe3_validity(self.ions, True),
                "site_vacancies": _calc.score_site_vacancies(
                    self.sites, m.site_definitions
                ),
                "leftover_cations": _calc.score_leftover_cations(cations, self.sites),
                "tetrahedral_fill": _calc.score_tetrahedral_fill(
                    self.sites, m.site_definitions
                ),
            },
            index=self.index,
        )
        return result.dropna(axis=1, how="all")

    def quality(self) -> pd.Series:
        """Mean of the ``cation_deviation``, ``site_vacancies`` and ``leftover_cations`` scores.

        Returns:
            Series named ``stoichiometry_quality`` between 0 and 1; a handy filter for poor analyses.
        """
        m = self.mineral
        cations = self._cations()
        result = (
            _calc.score_cation_deviation(cations, m.ideal_cations)
            + _calc.score_site_vacancies(self.sites, m.site_definitions)
            + _calc.score_leftover_cations(cations, self.sites)
        ) / 3.0
        result.name = "stoichiometry_quality"
        return result

    def match(self) -> pd.Series:
        """How likely the analyses are of this mineral, for identification.

        The product of the mean of the ``cation_deviation``, ``site_vacancies`` and
        ``leftover_cations`` scores, the fit of the cations to the mineral's
        ``signature`` and ``0.8 + 0.2 * analytical_total``. See
        [Theory](../theory/formula-recalculation.md#7-mineral-identification).

        Returns:
            Series named ``match`` between 0 and 1; all-NaN for a mineral without
            a ``signature``.
        """
        scores = self.check()
        structure = scores.reindex(
            columns=["cation_deviation", "site_vacancies", "leftover_cations"]
        ).mean(axis=1)
        total = scores.reindex(columns=["analytical_total"]).iloc[:, 0].fillna(0.0)
        result = (
            structure
            * _calc.score_signature(self.ions, self.mineral.signature)
            * (0.8 + 0.2 * total)
        )
        result.name = "match"
        return result
