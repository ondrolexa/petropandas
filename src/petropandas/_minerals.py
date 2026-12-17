"""Mineral classes for structural formulas and end-member calculations.

Mineral instances are configuration objects passed to accessor methods::

    garnet = Garnet()
    df.mineral.apfu(garnet)
    df.mineral.site_allocations(garnet)
    df.mineral.end_members(garnet)
    df.mineral.check_stoichiometry(garnet)

Each mineral defines its oxygen count, ideal cation total, site
occupancy rules, valence-splitting method, and end-member algorithm.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import ClassVar, Self

import numpy as np
import pandas as pd

from petropandas import _calc, _units, ima
from petropandas._calc import _score_trapezoidal  # noqa: F401  (re-exported)
from petropandas._core import MW, _oxide_cols
from petropandas._formula import Formula

# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------


class Mineral:
    """Base class for mineral structural-formula calculations.

    Subclasses must set the following class attributes:
    ``name``, ``abbreviation``, ``n_oxygens``, ``ideal_cations``,
    ``valence_splits``, ``site_definitions``, and
    ``analytical_total_range``.
    """

    name: str = "Unknown"
    abbreviation: str = ""
    n_oxygens: int | float = 0
    #: oxygens against which ``charge_balance`` is scored; ``None`` means ``n_oxygens``
    charge_basis: int | float | None = None
    ideal_cations: int | float | None = None
    #: normalise on this number of cations instead of ``n_oxygens`` (minerals whose oxygens
    #: are not all measured: carbonates, apatite)
    n_cations: int | float | None = None
    #: normalise on this number of positive charges instead of ``n_oxygens`` (chlorite: 28)
    charge_normalisation: int | float | None = None
    #: oxygens of the formula with its water, used instead of ``n_oxygens`` for analyses with
    #: H2O > 0 (hydrous minerals only; ``n_oxygens`` stays the anhydrous basis)
    n_oxygens_hydrous: int | float | None = None
    #: the water sits in channels on top of the formula (cordierite): H2O is left out of the
    #: ``n_oxygens`` basis and only adds ``H{+}``
    channel_water: ClassVar[bool] = False
    valence_splits: ClassVar[list[dict]] = []
    site_definitions: ClassVar[list[dict]] = []
    analytical_total_range: tuple[float, float] = (98.5, 101.5)
    #: the mineral can carry F and Cl on its anion site: ``Formula.total`` then adds them to the
    #: oxide sum and subtracts their oxygen equivalent (O ≡ F,Cl), as microprobe totals are reported
    halogens: bool = False
    #: composition that tells the mineral apart from others, used by ``df.mineral.identify()``:
    #: ``{"Ca{2+}+Na{+}": (low, high)}``, sums of cations (APFU on the mineral's own basis,
    #: after the Fe³⁺ split) and their expected ranges
    signature: ClassVar[dict[str, tuple[float, float]]] = {}

    #: Keyword arguments accepted by ``Mineral(**kwargs)`` — kept in sync
    #: with the class attributes above so a typo raises instead of
    #: silently creating a stray attribute.
    #: Fe³⁺ strategy. ``None`` keeps the mineral's own ``valence_splits`` (Droop or
    #: Schumacher). ``"droop"`` and ``"schumacher"`` choose the estimate, ``"none"``
    #: takes all iron as Fe²⁺ (Fe³⁺ of an analysed Fe2O3 is added to it, as the
    #: published thermobarometers do), a number in [0, 1] fixes Fe³⁺/Fe(total), and
    #: ``"charge_balance"`` (pyroxenes) takes Fe³⁺ from the charge balance of
    #: Al, Na, Cr and Ti (Papike et al. 1974).
    fe3: str | float | None = None

    #: Distribution of Mg and Fe²⁺ over the sites for ``Formula.site_fractions``
    #: (pyroxenes): ``"random"``, ``"exchange"`` or ``"ordered"``.
    occupancy: str | None = None

    _FE3_STRATEGIES: ClassVar = ("droop", "schumacher", "none", "charge_balance")
    _OCCUPANCIES: ClassVar = ("random", "exchange", "ordered")

    #: Keyword arguments accepted by ``Mineral(**kwargs)`` — kept in sync
    #: with the class attributes above so a typo raises instead of
    #: silently creating a stray attribute.
    _FIELDS = frozenset(
        {
            "name",
            "abbreviation",
            "n_oxygens",
            "ideal_cations",
            "n_cations",
            "charge_normalisation",
            "n_oxygens_hydrous",
            "valence_splits",
            "site_definitions",
            "analytical_total_range",
            "halogens",
            "signature",
            "fe3",
            "occupancy",
        }
    )

    def __init__(self, **kwargs: object) -> None:
        unknown = set(kwargs) - self._FIELDS
        if unknown:
            msg = f"Unknown Mineral field(s): {sorted(unknown)}"
            raise TypeError(msg)
        for key, val in kwargs.items():
            setattr(self, key, val)
        self._overrides = dict(kwargs)
        self._validate_strategies()
        self._frozen = True

    def __setattr__(self, key: str, value: object) -> None:
        if self.__dict__.get("_frozen"):
            msg = (
                f"{type(self).__name__} instances are immutable; "
                f"use .variant({key}=...) to get a changed copy"
            )
            raise AttributeError(msg)
        object.__setattr__(self, key, value)

    def _validate_strategies(self) -> None:
        fe3 = self.fe3
        if fe3 is None:
            pass
        elif isinstance(fe3, str):
            if fe3 not in self._FE3_STRATEGIES:
                msg = f"Unknown fe3 {fe3!r} (supported: {', '.join(self._FE3_STRATEGIES)} or a number)"
                raise ValueError(msg)
        elif isinstance(fe3, bool) or not 0.0 <= float(fe3) <= 1.0:
            msg = f"fe3 must be a strategy name or a Fe3+/Fe(total) in [0, 1], not {fe3!r}"
            raise ValueError(msg)
        if self.occupancy is not None and self.occupancy not in self._OCCUPANCIES:
            msg = f"Unknown occupancy {self.occupancy!r} (supported: {', '.join(self._OCCUPANCIES)})"
            raise ValueError(msg)

    def variant(self, **changes: object) -> Self:
        """A copy with the given fields changed, e.g. ``Grt.variant(fe3="none")``.

        Mineral instances are immutable configuration objects: a variant is a
        new instance that differs in the named fields (strategies such as
        ``fe3`` and ``occupancy``, or any other field), so one object fully
        describes a recalculation.

        Args:
            **changes: Fields to change: ``fe3`` (``"droop"``, ``"schumacher"``, ``"none"``,
                ``"charge_balance"`` or a Fe3+/Fe(total) number in [0, 1]), ``occupancy``
                (``"random"``, ``"exchange"``, ``"ordered"``), ``n_oxygens``, ``n_cations``,
                ``ideal_cations``, ``site_definitions``, ... Amphibole takes ``fe3_method``
                instead of ``fe3``.

        Returns:
            A new instance of the same class; the original is unchanged.

        Raises:
            TypeError: For an unknown field.
            ValueError: For an unknown strategy name or a ratio outside [0, 1].

        Examples:
            >>> Grt.variant(fe3="none")          # all iron as Fe2+
            >>> Bt.variant(n_oxygens=12, fe3=0.25)
        """
        if (
            "n_oxygens" in changes
            and "n_oxygens_hydrous" not in changes
            and self.n_oxygens_hydrous is not None
        ):
            # a changed anhydrous basis (e.g. doubled formula) scales the hydrous one
            factor = changes["n_oxygens"] / self.n_oxygens  # type: ignore[operator]
            changes["n_oxygens_hydrous"] = self.n_oxygens_hydrous * factor
        return type(self)(**{**self._overrides, **changes})

    def __eq__(self, other: object) -> bool:
        return (
            type(self) is type(other) and self._overrides == other._overrides  # type: ignore[attr-defined]
        )

    def __hash__(self) -> int:
        return hash((type(self), repr(sorted(self._overrides.items(), key=str))))

    def __str__(self) -> str:
        return self.abbreviation

    def __repr__(self) -> str:
        strategy = "".join(
            f" {k}={self._overrides[k]!r}"
            for k in ("fe3", "fe3_method", "occupancy", "end_member_method")
            if k in self._overrides
        )
        return (
            f"{self.name}[{self.abbreviation}] "
            f"cations={self.ideal_cations} n_oxygens={self.n_oxygens}{strategy}"
        )

    # -- public API ----------------------------------------------------------

    def _preprocess_oxides(self, oxide_df: pd.DataFrame) -> pd.DataFrame:
        """Hook for mineral-specific oxide preprocessing before APFU conversion.

        Default is identity. Override in subclasses that need e.g. FeO/Fe2O3
        forcing (Epidote, Titanite) or Fe2O3-into-FeO merging (Spinel)
        before the standard oxygen-normalised APFU conversion.

        Args:
            oxide_df: DataFrame with oxide columns in wt%.

        Returns:
            Preprocessed copy with oxide columns in wt%.
        """
        return oxide_df

    def _normalise(self, oxides: pd.DataFrame) -> pd.DataFrame:
        """Cations per formula unit on the mineral's basis, before the valence split.

        Hook: the default fixes ``n_oxygens``, ``n_cations`` or, with ``charge_normalisation``,
        the number of positive charges (chlorite: 28). Columns are named by the valence of the
        oxide, so FeO gives ``Fe{2+}`` and Fe2O3 ``Fe{3+}``.
        """
        if self.charge_normalisation is not None:
            moles = _calc.to_apfu_by_charge(
                oxides, target_charges=float(self.charge_normalisation), units="wt%"
            )
            return moles.rename(
                columns={c: _calc._oxide_to_ion_col(c) for c in moles.columns}
            )
        if self.n_cations is not None:
            return _calc.to_apfu(oxides, n_cations=self.n_cations, units="wt%")
        return _calc.to_apfu(oxides, n_oxygens=self.n_oxygens, units="wt%")

    def formula(self, df: pd.DataFrame, units: str | None = None) -> Formula:
        """Compute the structural formula of the analyses in *df* once.

        This is the single place that preprocesses, normalises, splits Fe³⁺
        and allocates sites; ``apfu``, ``site_allocations``, ``end_members``,
        the stoichiometry checks, hpxeos phases and the thermobarometer inputs
        all read the returned `Formula`.

        Args:
            df: DataFrame with oxide columns.
            units: ``"wt%"`` or ``"moles"``; by default ``df.attrs["petro_units"]``,
                else wt%. Columns recorded in ppm or ppb are scaled to wt%.

        Returns:
            [`Formula`][petropandas._formula.Formula] with one row per analysis.
        """
        units = units or df.attrs.get("petro_units", "wt%")
        if units == "wt%":
            df = _units.to_wt(df)
        ox = df if units == "wt%" else _calc.to_oxides(df)
        total = ox[_oxide_cols(ox)].sum(axis=1)
        if self.halogens:
            hal = [c for c in ("F", "Cl") if c in ox.columns]
            if hal:
                total = (
                    total
                    + ox[hal]
                    .apply(pd.to_numeric, errors="coerce")
                    .fillna(0.0)
                    .sum(axis=1)
                    - _calc.oxygen_equivalent(ox)
                )
        work = self._preprocess_oxides(ox)
        hydrous = "H2O" in work.columns and (
            self.n_oxygens_hydrous is not None or self.channel_water
        )
        anhydrous = work.drop(columns="H2O") if hydrous else work
        raw = self._normalise(anhydrous)
        ions = self._apply_valence_splits(raw)
        if hydrous:
            raw, ions = self._add_water(work, raw, ions)
        return Formula(self, work, total, raw, ions, self._allocate_sites(ions))

    def _add_water(
        self, oxides: pd.DataFrame, raw: pd.DataFrame, ions: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Put analyses with H2O > 0 on the hydrous oxygen basis and add ``H{+}``.

        With ``channel_water`` the basis stays as it is and only ``H{+}`` is added.

        The cations (and their valence split) are calculated on the anhydrous basis,
        then scaled by the ratio of the hydrous to the anhydrous normalisation.
        Analyses without water are left unchanged.
        """
        water = (
            pd.to_numeric(oxides["H2O"], errors="coerce").fillna(0.0).clip(lower=0.0)
        )
        others = [c for c in _oxide_cols(oxides) if c != "H2O"]
        moles = _calc._get_moles(oxides[others], "wt%")
        per = pd.Series({c: _calc._oxygens_per(c) for c in others}, dtype=float)
        oxygen = moles[others].mul(per).sum(axis=1)
        h2o = water / MW("H2O")
        if self.channel_water:
            factor = pd.Series(1.0, index=ions.index)
            hydrogen = (2.0 * h2o * self.n_oxygens / oxygen).where(h2o > 0, 0.0)
        else:
            ratio = self.n_oxygens_hydrous / self.n_oxygens
            total = oxygen + h2o
            factor = (ratio * oxygen / total).where(h2o > 0, 1.0)
            hydrogen = (2.0 * h2o * ratio * self.n_oxygens / total).where(h2o > 0, 0.0)
        raw, ions = raw.mul(factor, axis=0), ions.mul(factor, axis=0)
        raw["H{+}"] = hydrogen
        ions["H{+}"] = hydrogen
        return raw, ions

    _col = staticmethod(_calc.ion)

    def apfu(self, df: pd.DataFrame, units: str | None = None) -> pd.DataFrame:
        """Compute element APFU from site allocations, excluding remainder.

        Only cations that were assigned to crystallographic sites are
        included.  Cations not in any site's priority list or in excess
        of site capacity are excluded.

        Use ``df.cations(n_oxygens=...)`` for raw APFU before site filtering.

        Args:
            df: DataFrame with oxide columns.
            units: Current units (``"wt%"`` or ``"moles"``).

        Returns:
            DataFrame with ion-named columns (e.g. ``"Si{4+}"``, ``"Fe{2+}"``),
            ordered by decreasing charge then increasing ionic radius (T-site
            cations first, through M-site, to large A/B/X-site cations last).
        """
        return self.formula(df, units).apfu()

    def site_allocations(
        self, df: pd.DataFrame, units: str | None = None
    ) -> pd.DataFrame:
        """Compute site allocations with hierarchical (site, cation) columns.

        Args:
            df: DataFrame with oxide columns.
            units: Current units (``"wt%"`` or ``"moles"``).

        Returns:
            DataFrame with MultiIndex columns ``(site, cation)`` (e.g.
            ``("Z", "Si{4+}")``, ``("X", "Fe{2+}")``) and
            ``(site, "_unallocated")`` columns.
        """
        return self.formula(df, units).site_allocations()

    def end_members(
        self, df: pd.DataFrame, units: str | None = None, **kwargs: object
    ) -> pd.DataFrame:
        """Compute end-member proportions as percentages.

        Args:
            df: DataFrame with oxide columns.
            units: Current units (``"wt%"`` or ``"moles"``).
            **kwargs: Passed to the mineral's algorithm (e.g. ``order_parameters``
                of hpxeos phases).

        Returns:
            DataFrame of end-member percentages.

        Raises:
            NotImplementedError: If the mineral does not define end-members.
        """
        return self.formula(df, units).end_members(**kwargs)

    def _end_members(self, f: Formula) -> pd.DataFrame:
        """End-member percentages from a computed `Formula`; subclasses override."""
        msg = f"{type(self).__name__} does not define end-member calculations"
        raise NotImplementedError(msg)

    def _site_fractions(self, f: Formula, **kwargs: object) -> pd.DataFrame:
        msg = f"{type(self).__name__} does not define site fractions"
        raise NotImplementedError(msg)

    def check_stoichiometry(
        self, df: pd.DataFrame, units: str | None = None
    ) -> pd.DataFrame:
        """Stoichiometry criteria scored 0 (impossible) to 1 (perfect), see `Formula.check`.

        Args:
            df: DataFrame of oxide analyses of this mineral.
            units: ``"wt%"`` or ``"moles"``; default from ``df.attrs``.

        Returns:
            DataFrame with one column per criterion (``analytical_total``,
            ``cation_deviation``, ``charge_balance``, ``fe3+_validity``,
            ``site_vacancies``, ``leftover_cations``, ``tetrahedral_fill``);
            criteria the mineral does not define are dropped.
        """
        return self.formula(df, units).check()

    def stoichiometry_quality(
        self, df: pd.DataFrame, units: str | None = None
    ) -> pd.Series:
        """Overall stoichiometry quality in [0, 1], see `Formula.quality`.

        Args:
            df: DataFrame of oxide analyses of this mineral.
            units: ``"wt%"`` or ``"moles"``; default from ``df.attrs``.

        Returns:
            Series with the mean of the ``cation_deviation``, ``site_vacancies``
            and ``leftover_cations`` scores, 1 being a perfect analysis.
        """
        return self.formula(df, units).quality()

    # -- internal helpers ----------------------------------------------------

    def _apply_valence_splits(self, apfu: pd.DataFrame) -> pd.DataFrame:
        """Apply the Fe³⁺ strategy, or each of the mineral's own valence splits in sequence."""
        if self.fe3 is not None and "Fe{2+}" in apfu.columns:
            return self._split_fe(apfu)
        result = apfu.copy()
        for split in self.valence_splits:
            element = split["element"]
            method = split["method"]
            n_oxy = split.get("n_oxygens", self.n_oxygens)
            ideal_cat = split.get("ideal_cations", self.ideal_cations)
            if ideal_cat is None:
                msg = (
                    f"ideal_cations must be set on the mineral or in "
                    f"the split dict for element {element!r}"
                )
                raise ValueError(msg)
            try:
                result = _calc.split_valence(
                    result,
                    element=element,
                    method=method,
                    n_oxygens=n_oxy,
                    ideal_cations=ideal_cat,
                )
            except KeyError:
                pass
        return result

    def _split_fe(self, apfu: pd.DataFrame) -> pd.DataFrame:
        """Split iron by the ``fe3`` strategy (all iron is first pooled as Fe²⁺)."""
        fe3 = self.fe3
        if fe3 in ("droop", "schumacher"):
            split = {"element": "Fe", "method": fe3}
            return _calc.split_valence(
                apfu,
                element="Fe",
                method=fe3,
                n_oxygens=split.get("n_oxygens", self.n_oxygens),
                ideal_cations=self.ideal_cations,
            )
        merged = _calc.fe3_merged(apfu)
        if fe3 == "none":
            return merged
        if fe3 == "charge_balance":
            amount = _calc.fe3_charge_balance(merged, self._tetrahedral_capacity())
            out = merged.copy()
            out["Fe{2+}"] = merged["Fe{2+}"] - amount
            out["Fe{3+}"] = amount
            return out
        return _calc.split_valence_by_ratio(merged, float(fe3))

    def _tetrahedral_capacity(self) -> float:
        for site in self.site_definitions:
            if site["name"] in ("T", "Z"):
                return float(site["capacity"])
        return 2.0

    def _allocate_sites(self, elem_apfu: pd.DataFrame) -> pd.DataFrame:
        """Sequentially allocate element APFU to crystallographic sites.

        Sites are processed in declaration order.  Each site consumes from
        a shared pool in the order given by its ``priority`` list.

        Returns:
            DataFrame with MultiIndex columns ``(site, cation)``.
        """
        pool = elem_apfu.copy()
        result_parts: dict[tuple[str, str], pd.Series] = {}

        for site_def in self.site_definitions:
            site_name = site_def["name"]
            capacity = site_def["capacity"]
            site_remaining = pd.Series(capacity, index=pool.index, dtype=float)

            for ion in site_def["priority"]:
                if ion not in pool.columns:
                    continue
                take = pool[ion].clip(upper=site_remaining)
                result_parts[(site_name, ion)] = take
                pool[ion] = pool[ion] - take
                site_remaining = site_remaining - take

            result_parts[(site_name, "_unallocated")] = site_remaining

        return pd.DataFrame(result_parts, index=elem_apfu.index)


# ---------------------------------------------------------------------------
# Garnet — X₃Y₂Z₃O₁₂  (12 oxygens, 8 cations)
# ---------------------------------------------------------------------------


class Garnet(Mineral):
    """Garnet group — 12 oxygens, 8 cations.

    Sites: Z(3.0), Y(2.0), X(3.0). End-members: Pyrope, Almandine, Spessartine,
    Grossular, Andradite, Uvarovite.

    The way the end-members are obtained is the field `end_member_method`:

    * ``"sequential"`` (default): Locock (2008) sequential allocation, Cr and Fe³⁺
      (from the Droop split) first, then Ca, then the X site.
    * ``"matrix"``: all six end-members at once by least-squares matrix inversion on the
      cations with total iron (Walters 2022, Locock 2008), so Andradite (Y = Fe³⁺) and
      Grossular (Y = Al) are told apart without a Fe³⁺ estimate; the Fe³⁺ and Cr³⁺
      end-members can come out differently.

    Change it with ``Grt.variant(end_member_method="matrix")``.
    """

    name = "Garnet"
    abbreviation = "Grt"
    n_oxygens = 12
    ideal_cations = 8
    #: ``"sequential"`` or ``"matrix"``, see the class docstring.
    end_member_method: str = "sequential"

    _FIELDS = Mineral._FIELDS | {"end_member_method"}
    _END_MEMBER_METHODS: ClassVar = ("sequential", "matrix")

    def _validate_strategies(self) -> None:
        super()._validate_strategies()
        if self.end_member_method not in self._END_MEMBER_METHODS:
            msg = (
                f"Unknown end_member_method {self.end_member_method!r} "
                f"(supported: {', '.join(self._END_MEMBER_METHODS)})"
            )
            raise ValueError(msg)

    analytical_total_range = (99.0, 101.0)
    signature: ClassVar = {
        "Si{4+}": (2.85, 3.15),
        "Al{3+}+Fe{3+}+Cr{3+}": (1.6, 2.15),
        "Ca{2+}+Mg{2+}+Fe{2+}+Mn{2+}": (2.7, 3.2),
        "Na{+}+K{+}": (0.0, 0.1),
    }
    valence_splits: ClassVar = [{"element": "Fe", "method": "droop"}]
    site_definitions: ClassVar = [
        {"name": "Z", "capacity": 3.0, "priority": ["Si{4+}", "Al{3+}"]},
        {
            "name": "X",
            "capacity": 3.0,
            "priority": ["Ca{2+}", "Mn{2+}", "Fe{2+}", "Mg{2+}"],
        },
        {
            "name": "Y",
            "capacity": 2.0,
            "priority": ["Al{3+}", "Ti{4+}", "Cr{3+}", "Fe{3+}", "Mg{2+}", "Fe{2+}"],
        },
    ]

    def _end_members(self, f: Formula) -> pd.DataFrame:
        """Garnet end-member proportions (%) by the mineral's `end_member_method`."""
        if self.end_member_method == "matrix":
            return self._end_members_matrix(f)
        return self._end_members_sequential(f)

    def _end_members_sequential(self, f: Formula) -> pd.DataFrame:
        """Garnet end-member proportions via Locock (2008) sequential allocation (%).

        Uses Droop (1987) Fe³⁺ estimate and allocates end-members in order:
        1. Uvarovite — Cr into Y-site, paired with Ca
        2. Andradite — Fe³⁺ into Y-site, paired with Ca
        3. Grossular — remaining Ca into Y-site with Al
        4. Pyrope, Almandine, Spessartine — remaining Mg, Fe²⁺, Mn on X-site

        All fractions normalized to sum to 100%.
        """
        elem_apfu = f.ions
        idx = elem_apfu.index

        ca = self._col(elem_apfu, "Ca{2+}").clip(lower=0)
        mg = self._col(elem_apfu, "Mg{2+}").clip(lower=0)
        fe2 = self._col(elem_apfu, "Fe{2+}").clip(lower=0)
        fe3 = self._col(elem_apfu, "Fe{3+}").clip(lower=0)
        mn = self._col(elem_apfu, "Mn{2+}").clip(lower=0)
        cr = self._col(elem_apfu, "Cr{3+}").clip(lower=0)

        # 1. Uvarovite: Ca₃Cr₂Si₃O₁₂ → Uv = Cr/2
        uvr = (cr / 2.0).clip(upper=ca / 3.0)
        ca_rem = (ca - 3.0 * uvr).clip(lower=0)

        # 2. Andradite: Ca₃Fe³⁺₂Si₃O₁₂ → And = Fe³⁺/2
        adr = (fe3 / 2.0).clip(upper=ca_rem / 3.0)
        ca_rem = (ca_rem - 3.0 * adr).clip(lower=0)

        # 3. Grossular: Ca₃Al₂Si₃O₁₂ → Grs = Ca_rem/3
        grs = (ca_rem / 3.0).clip(lower=0)

        # 4. X-site: Pyrope, Almandine, Spessartine
        prp = (mg / 3.0).clip(lower=0)
        alm = (fe2 / 3.0).clip(lower=0)
        sps = (mn / 3.0).clip(lower=0)

        # Normalize to 100%
        total = uvr + adr + grs + prp + alm + sps
        return _calc.normalize_end_members(
            {"Prp": prp, "Alm": alm, "Sps": sps, "Grs": grs, "Adr": adr, "Uvr": uvr},
            total,
            idx,
        )

    # Ideal moles of each cation per formula unit (7 × 6 matrix).
    _ENDMEMBER_NAMES: ClassVar = ["Prp", "Alm", "Sps", "Grs", "Adr", "Uvr"]
    _IDEAL_MATRIX = np.array(
        [
            # Ca  Mg  Fe   Cr  Mn  Al  Si
            [0, 3, 0, 0, 0, 2, 3],  # Pyrope
            [0, 0, 3, 0, 0, 2, 3],  # Almandine
            [0, 0, 0, 0, 3, 2, 3],  # Spessartine
            [3, 0, 0, 0, 0, 2, 3],  # Grossular
            [3, 0, 2, 0, 0, 0, 3],  # Andradite
            [3, 0, 0, 2, 0, 0, 3],  # Uvarovite
        ],
        dtype=float,
    ).T  # shape (7, 6)

    def _end_members_matrix(self, f: Formula) -> pd.DataFrame:
        """Garnet end-members via matrix inversion (%), `end_member_method="matrix"`.

        Uses bulk Fe (not Fe²⁺/Fe³⁺ split) so the matrix can
        distinguish Andradite (Y=Fe³⁺) from Grossular (Y=Al).
        """
        from petropandas._core import _element_of

        apfu = f.ions_raw

        # Total Fe (FeO in input = all iron as Fe²⁺ equivalent)
        fe_cols = [c for c in apfu.columns if _element_of(c) == "Fe"]
        fe_total = (
            apfu[fe_cols].sum(axis=1) if fe_cols else pd.Series(0.0, index=apfu.index)
        )

        b = np.column_stack(
            [
                self._col(apfu, "Ca{2+}").values,
                self._col(apfu, "Mg{2+}").values,
                fe_total.values,
                self._col(apfu, "Cr{3+}").values,
                self._col(apfu, "Mn{2+}").values,
                self._col(apfu, "Al{3+}").values,
                self._col(apfu, "Si{4+}").values,
            ]
        )  # shape (n, 7)

        # Solve least-squares for each row
        x, *_ = np.linalg.lstsq(self._IDEAL_MATRIX, b.T, rcond=None)  # (6, n)
        x = np.clip(x, 0, None)  # clip negatives
        col_sums = x.sum(axis=0, keepdims=True)
        col_sums[col_sums == 0] = 1.0
        x = x / col_sums * 100.0

        result = pd.DataFrame(
            {name: x[i] for i, name in enumerate(self._ENDMEMBER_NAMES)},
            index=apfu.index,
        )
        return result


Grt = Garnet()


# ---------------------------------------------------------------------------
# Feldspar — T₁M O₈  (8 oxygens)
# ---------------------------------------------------------------------------


class Feldspar(Mineral):
    """Feldspar — 8 oxygens.

    Sites: T(4.0), M(1.0).

    ``Fsp`` is the generic (ternary or unidentified) feldspar; ``Pl`` and ``Kfs`` are
    named instances with identical calculations, so use the one that labels your phase.
    """

    name = "Feldspar"
    abbreviation = "Fsp"
    n_oxygens = 8
    ideal_cations = 5
    analytical_total_range = (99.0, 101.0)
    signature: ClassVar = {
        "Si{4+}+Al{3+}": (3.8, 4.1),
        "Ca{2+}+Na{+}+K{+}": (0.75, 1.1),
        "Mg{2+}+Fe{2+}": (0.0, 0.1),
    }
    valence_splits: ClassVar = []
    site_definitions: ClassVar = [
        {"name": "T", "capacity": 4.0, "priority": ["Si{4+}", "Al{3+}"]},
        {"name": "M", "capacity": 1.0, "priority": ["Ca{2+}", "Na{+}", "K{+}"]},
    ]

    def _end_members(self, f: Formula) -> pd.DataFrame:
        """Feldspar end-member proportions from M-site (%)."""
        sf = f.sites
        m_cols = [c for c in sf.columns if c[0] == "M" and c[1] != "_unallocated"]
        m_total = sf[m_cols].sum(axis=1)

        mapping = {"Ca{2+}": "An", "Na{+}": "Ab", "K{+}": "Or"}
        result = pd.DataFrame(index=sf.index)
        for col in m_cols:
            ion = col[1]
            name = mapping.get(ion, ion)
            result[name] = sf[col] / m_total * 100
        return result


Fsp = Feldspar()


# ---------------------------------------------------------------------------
# Clinopyroxene — T M1 M2 O₆  (6 oxygens, 4 cations)
# ---------------------------------------------------------------------------


_PX_SITES = {
    "T": 2.0,
    "M1": 1.0,
    "M2": 1.0,
}


class _PyroxeneSites:
    """Occupancy of the T, M1 and M2 sites of a pyroxene (mixed into `Cpx` and `Opx`).

    `Mineral.site_allocations` fills the sites by a fixed priority list, the fully
    *ordered* limit. ``Formula.site_fractions`` returns the occupancy by the
    mineral's ``occupancy`` scheme, as the pyroxene thermobarometers need it
    (Wood and Banno 1973, eqs. 24-25): Si and then Al(IV) fill T; Al(VI), Ti, Cr
    and Fe³⁺ go to M1; Ca, Na and Mn to M2; Mg and Fe²⁺ fill what is left of M1
    and M2 at the Mg# of the analysis, distributed as ``occupancy`` says:
    ``"random"`` (same Mg# on both sites, the default), ``"exchange"`` (the ideal
    two-site equilibrium ``dG = 7000 - 2.4 T`` cal of Wood and Banno 1973 p. 114,
    orthopyroxene only, needs a temperature) or ``"ordered"`` (M1 takes Mg first,
    M2 Fe²⁺ first). The Fe³⁺/Fe²⁺ split is the mineral's ``fe3`` strategy.
    """

    def _site_fractions(
        self,
        f: Formula,
        *,
        temperature_c: float | np.ndarray | pd.Series | None = None,
    ) -> pd.DataFrame:
        """Occupancy of T, M1 and M2 in formula units, plus a ``(site, "_vacancy")`` column per site.

        Args:
            f: Formula of this mineral.
            temperature_c: Temperature in °C for ``occupancy="exchange"``: scalar, array-like or Series.
        """
        scheme = self.occupancy or "random"
        if scheme == "exchange":
            if self.abbreviation != "Opx":
                msg = "occupancy='exchange' is the Wood and Banno (1973) orthopyroxene exchange and is not defined for Cpx"
                raise ValueError(msg)
            if temperature_c is None:
                msg = "occupancy='exchange' needs temperature_c"
                raise ValueError(msg)
        c = f.ions
        n = len(c)

        def ion(name: str) -> np.ndarray:
            return _calc.ion(c, name).to_numpy(dtype=float)

        si, al = ion("Si{4+}"), ion("Al{3+}")
        ti, cr = ion("Ti{4+}"), ion("Cr{3+}")
        ca, na, mn = ion("Ca{2+}"), ion("Na{+}"), ion("Mn{2+}")
        mg = ion("Mg{2+}")
        fe3_, fe2 = ion("Fe{3+}"), ion("Fe{2+}")
        al_iv = np.clip(2.0 - si, 0.0, al)
        al_vi = al - al_iv
        free1 = np.clip(1.0 - al_vi - ti - cr - fe3_, 0.0, None)
        free2 = np.clip(1.0 - ca - na - mn, 0.0, None)
        share = mg + fe2
        free = free1 + free2
        with np.errstate(divide="ignore", invalid="ignore"):
            # Mg and Fe2+ fill the room the other cations leave, at the Mg# of the analysis
            # (the filled-site assumption of Wood and Banno 1973); a surplus or shortfall of
            # the other cations shows as a vacancy, not as Mg or Fe2+.
            mgn = np.where(share > 0, mg / share, 0.0)
            mg_eff = mgn * free
            if scheme == "random":
                mg1 = mgn * free1
            elif scheme == "exchange":
                t_k = (
                    np.broadcast_to(np.asarray(temperature_c, dtype=float), n) + 273.15
                )
                mg1 = _calc.mg_on_m1_exchange(free1, free2, mg_eff, t_k)
            else:
                mg1 = np.minimum(mg_eff, free1)
        mg2 = mg_eff - mg1
        cols = {
            ("T", "Si{4+}"): np.minimum(si, 2.0),
            ("T", "Al{3+}"): al_iv,
            ("M1", "Al{3+}"): al_vi,
            ("M1", "Ti{4+}"): ti,
            ("M1", "Cr{3+}"): cr,
            ("M1", "Fe{3+}"): fe3_,
            ("M1", "Mg{2+}"): mg1,
            ("M1", "Fe{2+}"): free1 - mg1,
            ("M2", "Ca{2+}"): ca,
            ("M2", "Na{+}"): na,
            ("M2", "Mn{2+}"): mn,
            ("M2", "Mg{2+}"): mg2,
            ("M2", "Fe{2+}"): free2 - mg2,
        }
        out = pd.DataFrame(cols, index=c.index)
        for site, cap in _PX_SITES.items():
            out[(site, "_vacancy")] = cap - out[site].sum(axis=1)
        out.columns = pd.MultiIndex.from_tuples(out.columns)
        return out


class Clinopyroxene(_PyroxeneSites, Mineral):
    """Clinopyroxene — 6 oxygens, 4 cations.

    Sites: T(2.0), M1(1.0), M2(1.0).
    Fe³⁺ estimated via Droop (1987).

    End-members (IMA sequential allocation):
    Kosmochlor (Cr-Na), Aegirine (Fe³⁺-Na), Jadeite (Al-Na),
    Ca-Tschermak, Wollastonite, Diopside, Hedenbergite,
    Enstatite, Ferrosilite.
    """

    name = "Clinopyroxene"
    abbreviation = "Cpx"
    n_oxygens = 6
    ideal_cations = 4
    analytical_total_range = (99.0, 101.0)
    signature: ClassVar = {
        "Si{4+}": (1.75, 2.05),
        "Ca{2+}": (0.3, 1.05),
        "Ca{2+}+Na{+}": (0.6, 1.1),
        "K{+}": (0.0, 0.05),
        "Mg{2+}+Fe{2+}+Fe{3+}+Mn{2+}": (0.3, 1.8),
    }
    valence_splits: ClassVar = [{"element": "Fe", "method": "droop"}]
    site_definitions: ClassVar = [
        {"name": "T", "capacity": 2.0, "priority": ["Si{4+}", "Al{3+}"]},
        {
            "name": "M1",
            "capacity": 1.0,
            "priority": ["Al{3+}", "Ti{4+}", "Cr{3+}", "Fe{3+}", "Mg{2+}", "Fe{2+}"],
        },
        {
            "name": "M2",
            "capacity": 1.0,
            "priority": ["Ca{2+}", "Na{+}", "K{+}", "Mn{2+}", "Fe{2+}", "Mg{2+}"],
        },
    ]

    def _end_members(self, f: Formula) -> pd.DataFrame:
        """Clinopyroxene end-members via IMA sequential allocation (%).

        Strict allocation hierarchy (Morimoto 1988):
        1. T-site: Si → Al_IV → rest is Al_VI
        2. Sodium: Kosmochlor → Aegirine → Jadeite
        3. Tschermak: CaTs from remaining Al_VI
        4. Quad: Di, Hd, Wo, En, Fs from remaining Ca, Mg, Fe²⁺

        All fractions are normalized to sum to 100%.
        """
        elem_apfu = f.ions
        idx = elem_apfu.index

        si = self._col(elem_apfu, "Si{4+}")
        al = self._col(elem_apfu, "Al{3+}")
        cr = self._col(elem_apfu, "Cr{3+}")
        fe3 = self._col(elem_apfu, "Fe{3+}")
        fe2 = self._col(elem_apfu, "Fe{2+}")
        mg = self._col(elem_apfu, "Mg{2+}")
        ca = self._col(elem_apfu, "Ca{2+}")
        na = self._col(elem_apfu, "Na{+}")

        # --- 1. T-site: Si, then Al to fill to 2.0 ---
        al_iv = ((2.0 - si).clip(lower=0)).clip(upper=al)
        al_vi = (al - al_iv).clip(lower=0)

        # --- 2. Na end-members (IMA order) ---
        krs = na.clip(upper=cr)
        ae = (na - krs).clip(lower=0).clip(upper=fe3)
        jd = (na - krs - ae).clip(lower=0).clip(upper=al_vi)

        # --- 3. Ca-Tschermak (2 Al per formula) ---
        al_vi_rem = (al_vi - jd).clip(lower=0)
        cats = (al_vi_rem / 2.0).clip(upper=ca)
        ca_rem = (ca - cats).clip(lower=0)

        # --- 4. Quad: Di, Hd, Wo, En, Fs ---
        mg_fe_total = (mg + fe2).replace(0, 1)
        di = (ca_rem * mg / mg_fe_total).clip(upper=mg)
        hd = (ca_rem * fe2 / mg_fe_total).clip(upper=fe2)
        wo = (ca_rem - di - hd).clip(lower=0)

        en = ((mg - di).clip(lower=0)) / 2.0
        fs = ((fe2 - hd).clip(lower=0)) / 2.0

        # --- 5. Normalize to 100% ---
        raw = krs + ae + jd + cats + wo + di + hd + en + fs
        return _calc.normalize_end_members(
            {
                "Jd": jd, "Ae": ae, "Di": di, "Hd": hd, "Kosmochlor": krs,
                "CaTs": cats, "Wo": wo, "En": en, "Fs": fs,
            },
            raw,
            idx,
        )  # fmt: skip


Cpx = Clinopyroxene()


# ---------------------------------------------------------------------------
# Orthopyroxene — T M1 M2 O₆  (6 oxygens, 4 cations)
# ---------------------------------------------------------------------------


class Orthopyroxene(_PyroxeneSites, Mineral):
    """Orthopyroxene — 6 oxygens, 4 cations.

    Sites: T(2.0), M1(1.0), M2(1.0).
    End-members: MgTs, Wo, En, Fs.
    """

    name = "Orthopyroxene"
    abbreviation = "Opx"
    n_oxygens = 6
    ideal_cations = 4
    analytical_total_range = (99.0, 101.0)
    signature: ClassVar = {
        "Si{4+}": (1.8, 2.05),
        "Ca{2+}": (0.0, 0.1),
        "Na{+}": (0.0, 0.1),
        "Mg{2+}+Fe{2+}+Mn{2+}": (1.4, 2.05),
    }
    valence_splits: ClassVar = [{"element": "Fe", "method": "droop"}]
    site_definitions: ClassVar = [
        {"name": "T", "capacity": 2.0, "priority": ["Si{4+}", "Al{3+}"]},
        {
            "name": "M1",
            "capacity": 1.0,
            "priority": ["Al{3+}", "Ti{4+}", "Cr{3+}", "Fe{3+}", "Mg{2+}", "Fe{2+}"],
        },
        {
            "name": "M2",
            "capacity": 1.0,
            "priority": ["Ca{2+}", "Na{+}", "K{+}", "Mn{2+}", "Fe{2+}", "Mg{2+}"],
        },
    ]

    def _end_members(self, f: Formula) -> pd.DataFrame:
        """Orthopyroxene end-members via sequential allocation (%)."""
        elem_apfu = f.ions
        result = pd.DataFrame(index=elem_apfu.index)
        pool = elem_apfu.copy()

        # T-site: extract Mg-Tschermak (excess Al beyond Si capacity)
        si = (
            pool["Si{4+}"].clip(lower=0)
            if "Si{4+}" in pool.columns
            else pd.Series(0.0, index=pool.index)
        )
        al = (
            pool["Al{3+}"].clip(lower=0)
            if "Al{3+}" in pool.columns
            else pd.Series(0.0, index=pool.index)
        )

        mgtsermaki = (al - (2.0 - si)).clip(lower=0)
        t_consumed_si = si.clip(upper=2.0)
        t_consumed_al = (al - mgtsermaki).clip(upper=2.0 - t_consumed_si)

        if "Si{4+}" in pool.columns:
            pool["Si{4+}"] = pool["Si{4+}"] - t_consumed_si
        if "Al{3+}" in pool.columns:
            pool["Al{3+}"] = pool["Al{3+}"] - t_consumed_al

        # M1-site
        m1_remaining = pd.Series(1.0, index=pool.index, dtype=float)
        for ion in ["Al{3+}", "Ti{4+}", "Cr{3+}", "Fe{3+}", "Mg{2+}", "Fe{2+}"]:
            if ion not in pool.columns:
                continue
            take = pool[ion].clip(upper=m1_remaining)
            pool[ion] = pool[ion] - take
            m1_remaining = m1_remaining - take

        # M2-site
        ca = pool["Ca{2+}"].clip(lower=0) if "Ca{2+}" in pool.columns else 0.0
        mn = pool["Mn{2+}"].clip(lower=0) if "Mn{2+}" in pool.columns else 0.0
        fe2 = pool["Fe{2+}"].clip(lower=0) if "Fe{2+}" in pool.columns else 0.0
        mg = pool["Mg{2+}"].clip(lower=0) if "Mg{2+}" in pool.columns else 0.0

        wo = ca
        en_fs_cap = (1.0 - wo - mn).clip(lower=0)
        mg_fe_total = (mg + fe2).replace(0, 1)
        en = en_fs_cap * (mg / mg_fe_total)
        fs = en_fs_cap * (fe2 / mg_fe_total)

        result["MgTs"] = mgtsermaki * 100
        result["Wo"] = wo * 100
        result["En"] = en * 100
        result["Fs"] = fs * 100
        return result


Opx = Orthopyroxene()


# ---------------------------------------------------------------------------
# Muscovite — T₂I₁O₅(OH)₂  (11 oxygens)
# ---------------------------------------------------------------------------


class Muscovite(Mineral):
    """Dioctahedral white mica — 11 oxygens (22 positive charges).

    Sites: T(4.0), I(1.0), O(2.0).  Fe is assumed Fe²⁺ (no valence
    split for micas — Walters 2022).

    End-members (MinPlot algorithm, Walters 2022):
    Al-Celadonite, Fe-Al-Celadonite, Pyrophyllite, Margarite,
    Paragonite, Muscovite, Trioctahedral component.
    """

    name = "Muscovite"
    abbreviation = "Ms"
    n_oxygens = 11
    n_oxygens_hydrous = 12
    ideal_cations = 7
    analytical_total_range = (94.0, 98.0)
    signature: ClassVar = {
        "Si{4+}": (2.95, 3.5),
        "Al{3+}": (2.2, 3.05),
        "K{+}+Na{+}": (0.7, 1.05),
        "Ca{2+}": (0.0, 0.1),
        "Mg{2+}+Fe{2+}+Fe{3+}": (0.0, 0.6),
    }
    halogens = True
    valence_splits: ClassVar = []
    site_definitions: ClassVar = [
        {"name": "T", "capacity": 4.0, "priority": ["Si{4+}", "Al{3+}"]},
        {
            "name": "I",
            "capacity": 1.0,
            "priority": ["K{+}", "Na{+}", "Ca{2+}", "Ba{2+}"],
        },
        {
            "name": "O",
            "capacity": 2.0,
            "priority": [
                "Al{3+}",
                "Ti{4+}",
                "Cr{3+}",
                "Fe{3+}",
                "Fe{2+}",
                "Mg{2+}",
                "Mn{2+}",
            ],
        },
    ]

    def _end_members(self, f: Formula) -> pd.DataFrame:
        """Dioctahedral mica end-members via MinPlot algorithm (%).

        Returns Al-Celadonite, Fe-Al-Celadonite, Pyrophyllite,
        Margarite, Paragonite, Muscovite, and Trioctahedral component.
        """
        elem_apfu = f.ions
        idx = elem_apfu.index

        si = self._col(elem_apfu, "Si{4+}")
        al = self._col(elem_apfu, "Al{3+}")
        ti = self._col(elem_apfu, "Ti{4+}")
        cr = self._col(elem_apfu, "Cr{3+}")
        fe = self._col(elem_apfu, "Fe{2+}")
        mn = self._col(elem_apfu, "Mn{2+}")
        mg = self._col(elem_apfu, "Mg{2+}")
        k = self._col(elem_apfu, "K{+}")
        na = self._col(elem_apfu, "Na{+}")
        ca = self._col(elem_apfu, "Ca{2+}")

        # Structural site assignment
        al_iv = (4.0 - si).clip(lower=0).clip(upper=al)
        al_vi = al - al_iv
        m_sum = al_vi + ti + cr + fe + mn + mg

        # Trioctahedral vs dioctahedral
        x_trioct = (m_sum - 2.0).clip(lower=0).clip(upper=1.0)
        x_dioct = 1.0 - x_trioct

        # Tschermak split: muscovite-like (XM) vs celadonite-like
        xm = (al_vi - 1.0).clip(lower=0).clip(upper=1.0)
        x_cel = 1.0 - xm

        # Celadonite split: Mg vs Fe
        mg_fe = mg + fe
        x_mg = (mg / mg_fe.replace(0, 1)).where(mg_fe > 0, 0.0)
        x_mgcel = x_mg * x_cel
        x_fecel = x_cel - x_mgcel

        # Pyrophyllite (interlayer vacancy)
        alkali = k + na + ca
        x_mpm = alkali * xm
        x_prl = xm - x_mpm

        # Muscovite / Paragonite / Margarite
        alkali_safe = alkali.replace(0, 1)
        x_ms = (k / alkali_safe * x_mpm).where(alkali > 0, 0.0)
        x_pg = (na / alkali_safe * x_mpm).where(alkali > 0, 0.0)
        x_mrg = (ca / alkali_safe * x_mpm).where(alkali > 0, 0.0)

        # Scale dioctahedral component
        result = pd.DataFrame(index=idx)
        result["Al-Celadonite"] = x_mgcel * x_dioct * 100
        result["Fe-Al-Celadonite"] = x_fecel * x_dioct * 100
        result["Pyrophyllite"] = x_prl * x_dioct * 100
        result["Margarite"] = x_mrg * x_dioct * 100
        result["Paragonite"] = x_pg * x_dioct * 100
        result["Muscovite"] = x_ms * x_dioct * 100
        result["Trioctahedral"] = x_trioct * 100
        return result


Ms = Muscovite()


# ---------------------------------------------------------------------------
# Biotite — T₂I₁O₅(OH)₂  (11 oxygens)
# ---------------------------------------------------------------------------


class Biotite(Mineral):
    """Trioctahedral mica — 11 oxygens (22 positive charges).

    Sites: T(4.0), I(1.0), O(3.0).  Fe is assumed Fe²⁺ (no valence
    split for micas — Walters 2022).

    End-members (MinPlot algorithm, Walters 2022):
    Phlogopite, Annite, Eastonite, Siderophyllite, Dioctahedral component.
    """

    name = "Biotite"
    abbreviation = "Bt"
    n_oxygens = 11
    n_oxygens_hydrous = 12
    ideal_cations = 7
    analytical_total_range = (94.0, 98.0)
    signature: ClassVar = {
        "Si{4+}": (2.5, 3.25),
        "K{+}+Na{+}": (0.7, 1.05),
        "Ca{2+}": (0.0, 0.1),
        "Mg{2+}+Fe{2+}+Fe{3+}+Mn{2+}": (1.8, 3.05),
    }
    halogens = True
    valence_splits: ClassVar = []
    site_definitions: ClassVar = [
        {"name": "T", "capacity": 4.0, "priority": ["Si{4+}", "Al{3+}"]},
        {"name": "I", "capacity": 1.0, "priority": ["K{+}", "Na{+}", "Ba{2+}"]},
        {
            "name": "O",
            "capacity": 3.0,
            "priority": [
                "Mg{2+}",
                "Fe{2+}",
                "Al{3+}",
                "Ti{4+}",
                "Cr{3+}",
                "Fe{3+}",
                "Mn{2+}",
            ],
        },
    ]

    def _end_members(self, f: Formula) -> pd.DataFrame:
        """Trioctahedral mica end-members via MinPlot algorithm (%).

        Returns Phlogopite, Annite, Eastonite, Siderophyllite,
        and Dioctahedral component.
        """
        elem_apfu = f.ions
        idx = elem_apfu.index

        si = self._col(elem_apfu, "Si{4+}")
        al = self._col(elem_apfu, "Al{3+}")
        ti = self._col(elem_apfu, "Ti{4+}")
        cr = self._col(elem_apfu, "Cr{3+}")
        fe = self._col(elem_apfu, "Fe{2+}")
        mn = self._col(elem_apfu, "Mn{2+}")
        mg = self._col(elem_apfu, "Mg{2+}")

        # Trioctahedral vs dioctahedral (ΣM = octahedral sum)
        al_iv = (4.0 - si).clip(lower=0).clip(upper=al)
        al_vi = al - al_iv
        m_sum = al_vi + ti + cr + fe + mn + mg
        x_trioct = (m_sum - 2.0).clip(lower=0).clip(upper=1.0)
        x_dioct = 1.0 - x_trioct

        # Phlogopite-Annite join (Si = 3) vs Siderophyllite-Eastonite join (Si = 2)
        x_phlann = (si - 2.0).clip(lower=0).clip(upper=1.0)
        x_sideast = 1.0 - x_phlann

        # Mg fraction
        mg_fe = mg + fe
        x_mg = (mg / mg_fe.replace(0, 1)).where(mg_fe > 0, 0.0)

        # End-members scaled by trioctahedral component
        x_phl = x_phlann * x_mg * x_trioct
        x_ann = (x_phlann - x_phlann * x_mg) * x_trioct
        x_eas = x_sideast * x_mg * x_trioct
        x_sid = (x_sideast - x_sideast * x_mg) * x_trioct

        result = pd.DataFrame(index=idx)
        result["Phlogopite"] = x_phl * 100
        result["Annite"] = x_ann * 100
        result["Eastonite"] = x_eas * 100
        result["Siderophyllite"] = x_sid * 100
        result["Dioctahedral"] = x_dioct * 100
        return result


Bt = Biotite()


# ---------------------------------------------------------------------------
# Staurolite — A₂B₄C₁₈D₄T₈O₄₈(OH,Cl)₂  (48 oxygens)
# ---------------------------------------------------------------------------


class Staurolite(Mineral):
    """Staurolite — 46 oxygens (48 with analysed H2O).

    Sites: T(8.0, Si+Al), M(18.0, Al-dominated octahedral: Al/Ti/Cr), Y(4.0,
    divalent-cation "Fe site": Zn/Mn/Fe²⁺/Mg — historically named for its
    tetrahedral-like coordination, typically only ~3 of 4 occupied).
    Fe is assumed Fe²⁺ (no valence split). ``ideal_cations=29.5`` reflects the
    doubled ideal formula Fe₄Al₁₈(SiO₄)₈O₄(OH)₄ (8+18+4=30 theoretical
    maximum) with typical partial vacancy at the Y-site.

    End-members: Fe-Staurolite, Mg-Staurolite, Zn-Staurolite, Mn-Staurolite.
    """

    name = "Staurolite"
    abbreviation = "St"
    n_oxygens = 46
    n_oxygens_hydrous = 48
    ideal_cations = 29.5
    analytical_total_range = (99.0, 101.0)
    signature: ClassVar = {
        "Si{4+}": (7.3, 8.3),
        "Al{3+}": (16.5, 18.5),
        "Ca{2+}+Na{+}+K{+}": (0.0, 0.2),
    }
    valence_splits: ClassVar = []
    site_definitions: ClassVar = [
        {"name": "T", "capacity": 8.0, "priority": ["Si{4+}", "Al{3+}"]},
        {
            "name": "M",
            "capacity": 18.0,
            "priority": ["Al{3+}", "Ti{4+}", "Cr{3+}", "Fe{3+}"],
        },
        {
            "name": "Y",
            "capacity": 4.0,
            "priority": ["Zn{2+}", "Mn{2+}", "Fe{2+}", "Mg{2+}"],
        },
    ]

    def _end_members(self, f: Formula) -> pd.DataFrame:
        """Staurolite end-member proportions from R²⁺ occupancy (%)."""
        elem_apfu = f.ions
        idx = elem_apfu.index

        fe = self._col(elem_apfu, "Fe{2+}")
        mg = self._col(elem_apfu, "Mg{2+}")
        zn = self._col(elem_apfu, "Zn{2+}")
        mn = self._col(elem_apfu, "Mn{2+}")
        r2_total = fe + mg + zn + mn

        return _calc.normalize_end_members(
            {
                "Fe-Staurolite": fe, "Mg-Staurolite": mg,
                "Zn-Staurolite": zn, "Mn-Staurolite": mn,
            },
            r2_total,
            idx,
        )  # fmt: skip


St = Staurolite()


# ---------------------------------------------------------------------------
# Chlorite — (Mg,Fe²⁺,Al)₆(Si,Al)₄O₁₀(OH)₈  (28 charges = ~14 O)
# ---------------------------------------------------------------------------


class Chlorite(Mineral):
    """Chlorite group — 28 positive charges (charge-based normalization).

    Sites: T(4.0), M(6.0).  Fe is assumed Fe²⁺ (Dubacq & Forshaw 2024).
    Uses charge-based APFU normalization (28 charges), not oxygen-based.
    ``ideal_cations=10`` (4 tetrahedral + 6 octahedral).

    End-members (MinPlot algorithm):
    Clinochlore, Chamosite, Mg-Sudoite, Fe-Sudoite.
    """

    name = "Chlorite"
    abbreviation = "Chl"
    n_oxygens = 14
    n_oxygens_hydrous = 18
    #: charges are balanced on the 14-oxygen equivalent of the 28-charge basis
    charge_basis = 14
    charge_normalisation = 28
    ideal_cations = 10
    analytical_total_range = (85.0, 90.0)
    signature: ClassVar = {
        "Si{4+}": (2.4, 3.3),
        "Al{3+}": (1.7, 3.3),
        "Mg{2+}+Fe{2+}+Fe{3+}+Mn{2+}": (3.5, 5.3),
        "Ca{2+}+Na{+}+K{+}": (0.0, 0.15),
    }
    valence_splits: ClassVar = []
    site_definitions: ClassVar = [
        {"name": "T", "capacity": 4.0, "priority": ["Si{4+}", "Al{3+}"]},
        {
            "name": "M",
            "capacity": 6.0,
            "priority": [
                "Al{3+}",
                "Ti{4+}",
                "Cr{3+}",
                "Fe{3+}",
                "Fe{2+}",
                "Mg{2+}",
                "Mn{2+}",
            ],
        },
    ]

    def _end_members(self, f: Formula) -> pd.DataFrame:
        """Chlorite end-members via MinPlot algorithm (%).

        Trioctahedral series, split by dominant divalent cation:
        Clinochlore (Mg), Chamosite (Fe²⁺), Pennantite (Mn²⁺), Nimite (Ni²⁺).
        Dioctahedral/Tschermak (sudoite) series, Mg/Fe²⁺ only — Mn/Ni-sudoite
        are not recognized species: Mg-Sudoite, Fe-Sudoite.
        """
        elem_apfu = f.ions
        idx = elem_apfu.index

        si = self._col(elem_apfu, "Si{4+}")
        fe = self._col(elem_apfu, "Fe{2+}")
        mg = self._col(elem_apfu, "Mg{2+}")
        mn = self._col(elem_apfu, "Mn{2+}")
        ni = self._col(elem_apfu, "Ni{2+}")

        r2_tri = mg + fe + mn + ni
        r2_tri_safe = r2_tri.replace(0, 1)
        x_mg_tri = (mg / r2_tri_safe).where(r2_tri > 0, 0.0)
        x_fe_tri = (fe / r2_tri_safe).where(r2_tri > 0, 0.0)
        x_mn_tri = (mn / r2_tri_safe).where(r2_tri > 0, 0.0)
        x_ni_tri = (ni / r2_tri_safe).where(r2_tri > 0, 0.0)

        r2_di = mg + fe
        x_mg_di = (mg / r2_di.replace(0, 1)).where(r2_di > 0, 0.0)

        x_normal = ((si - 2.0) / 1.0).clip(lower=0).clip(upper=1.0)
        x_tsch = 1.0 - x_normal

        result = pd.DataFrame(index=idx)
        result["Clinochlore"] = x_normal * x_mg_tri * 100
        result["Chamosite"] = x_normal * x_fe_tri * 100
        result["Pennantite"] = x_normal * x_mn_tri * 100
        result["Nimite"] = x_normal * x_ni_tri * 100
        result["Mg-Sudoite"] = x_tsch * x_mg_di * 100
        result["Fe-Sudoite"] = x_tsch * (1.0 - x_mg_di) * 100
        return result


Chl = Chlorite()


# ---------------------------------------------------------------------------
# Epidote — Ca₂(Al,Fe³⁺)₃(SiO₄)(Si₂O₇)O(OH)  (12.5 oxygens, 8 cations)
# ---------------------------------------------------------------------------


class Epidote(Mineral):
    """Epidote group — 12.5 oxygens (8 cations, 25 charges).

    Sites: A(2.0), M(3.0), T(3.0).  All Fe is Fe³⁺ — input FeO is
    internally converted to Fe₂O₃ before normalization.

    End-members: Clinozoisite, Epidote, Piemontite, Mukhinite, Tawmawite.
    """

    name = "Epidote"
    abbreviation = "Ep"
    n_oxygens = 12.5
    n_oxygens_hydrous = 13
    ideal_cations = 8
    analytical_total_range = (99.0, 101.0)
    signature: ClassVar = {
        "Si{4+}": (2.85, 3.15),
        "Ca{2+}": (1.7, 2.1),
        "Al{3+}+Fe{3+}": (2.7, 3.2),
    }
    valence_splits: ClassVar = []
    site_definitions: ClassVar = [
        {
            "name": "A",
            "capacity": 2.0,
            "priority": ["Ca{2+}", "Mn{2+}", "Sr{2+}"],
        },
        {
            "name": "M",
            "capacity": 3.0,
            "priority": [
                "Al{3+}",
                "Fe{3+}",
                "Ti{3+}",
                "V{3+}",
                "Cr{3+}",
                "Mn{3+}",
                "Fe{2+}",
                "Mg{2+}",
            ],
        },
        {"name": "T", "capacity": 3.0, "priority": ["Si{4+}"]},
    ]

    def _preprocess_oxides(self, oxide_df: pd.DataFrame) -> pd.DataFrame:
        """Convert Fe to Fe³⁺ (Fe₂O₃ basis) before APFU normalisation.

        EMPA reports total Fe as FeO, but epidote has Fe³⁺.
        FeO input → Fe₂O₃ internally.
        """
        return _calc.feo_to_fe2o3(oxide_df)

    def _end_members(self, f: Formula) -> pd.DataFrame:
        """Epidote end-members via M-site allocation (%).

        Clinozoisite (Al-M3), Epidote (Fe³⁺-M3), Piemontite (Mn³⁺-M3),
        Mukhinite (V³⁺-M3), Tawmawite (Cr³⁺-M3).
        """
        elem_apfu = f.ions
        idx = elem_apfu.index

        al = self._col(elem_apfu, "Al{3+}")
        fe3 = self._col(elem_apfu, "Fe{3+}")
        mn3 = self._col(elem_apfu, "Mn{3+}")
        v3 = self._col(elem_apfu, "V{3+}")
        cr3 = self._col(elem_apfu, "Cr{3+}")

        m_total = al + fe3 + mn3 + v3 + cr3
        m_safe = m_total.replace(0, 1)

        result = pd.DataFrame(index=idx)
        result["Clinozoisite"] = (al / m_safe * 100).where(m_total > 0, 0.0)
        result["Epidote"] = (fe3 / m_safe * 100).where(m_total > 0, 0.0)
        result["Piemontite"] = (mn3 / m_safe * 100).where(m_total > 0, 0.0)
        result["Mukhinite"] = (v3 / m_safe * 100).where(m_total > 0, 0.0)
        result["Tawmawite"] = (cr3 / m_safe * 100).where(m_total > 0, 0.0)
        return result


Ep = Epidote()


# ---------------------------------------------------------------------------
# Amphibole — A₀₋₁B₂C₅T₈O₂₂(OH)₂  (23 oxygens, ~15 cations)
# ---------------------------------------------------------------------------


class Amphibole(Mineral):
    """Amphibole supergroup — 23 oxygens.

    Sites: A(0–1), B(2), C(5), T(8).
    Fe³⁺ estimated via Schumacher (1991) method.

    Sites are filled in the order T, C, B, A (A takes what is left), so
    tetrahedral Al is assigned before the C site is filled.

    End-members (22):
    Calcic: Tremolite, Actinolite, Edenite, Ferro-Edenite, Pargasite,
    Ferro-Pargasite, Tschermakite.
    Sodic-calcic (IMA 2012 root names and their ferro analogues): Winchite,
    Barroisite, Richterite, Katophorite, Taramite.
    Sodic: Glaucophane, Ferro-Glaucophane, Riebeckite, Magnesio-Riebeckite.

    The group is chosen from the Na share of the B site (Hawthorne et al.
    2012, Am. Mineral. 97, 2031-2048: calcic Na(B)/ΣB ≤ 0.25, sodic-calcic
    between 0.25 and 0.75, sodic ≥ 0.75). The proportions within a group are
    a petropandas approximation, not part of the IMA scheme.
    """

    name = "Amphibole"
    abbreviation = "Amp"
    n_oxygens = 23
    n_oxygens_hydrous = 24
    ideal_cations = 15
    analytical_total_range = (96.0, 99.5)
    signature: ClassVar = {
        "Si{4+}": (5.7, 8.05),
        "Ca{2+}": (0.0, 2.05),
        "Ca{2+}+Na{+}": (1.5, 3.0),
        "Mg{2+}+Fe{2+}+Fe{3+}+Mn{2+}": (2.0, 5.5),
    }
    halogens = True
    valence_splits: ClassVar = [{"element": "Fe", "method": "schumacher"}]

    #: Fe3+ estimate. ``"average"`` (default) is the mean of the lower and upper
    #: bound of Fe3+/Fe(total) given by the stoichiometric constraints of Spear and
    #: Kimball (1984) and Hawthorne et al. (2012), see `fe3_bounds`. ``"schumacher"`` (the
    #: default of petropandas up to 0.2.4) sums *every* cation
    #: including Na and K to 15 and rescales all of them to that sum; it is
    #: not one of the constraints of Spear and Kimball (1984) or Hawthorne et
    #: al. (2012). The others solve one stoichiometric constraint exactly and
    #: rescale all cations to 23 O: ``"all_fe2"``, ``"all_fe3"``, ``"si_8"``,
    #: ``"si_al_8"``, ``"sum_fm"`` (Si..Mg = 13), ``"sum_ca"`` (Si..Ca = 15),
    #: ``"sum_na"`` (Si..Na = 15), ``"sum_k"`` (Si..K = 16), and
    #: ``"min"``, ``"max"`` and ``"average"`` from `fe3_bounds`. ``"holland_blundy"`` is the
    #: bracketing scheme of Holland and Blundy (1994, Appendix B; NaN where the analysis
    #: fails their criteria), and a number in [0, 1] fixes Fe3+/Fe(total).  Change it with
    #: ``Amp.variant(fe3_method="si_8")``.
    fe3_method: str = "average"

    _FIELDS = Mineral._FIELDS | {"fe3_method"}

    #: constraint name -> (elements in the sum, target); Spear and Kimball
    #: (1984, p. 317), Hawthorne et al. (2012, Appendix III)
    _FE3_SUMS: ClassVar = {
        "si_8": (("Si",), 8.0),
        "si_al_8": (("Si", "Al"), 8.0),
        "sum_fm": (("Si", "Al", "Ti", "Cr", "Fe", "Mn", "Mg"), 13.0),
        "sum_ca": (("Si", "Al", "Ti", "Cr", "Fe", "Mn", "Mg", "Ca"), 15.0),
        "sum_na": (("Si", "Al", "Ti", "Cr", "Fe", "Mn", "Mg", "Ca", "Na"), 15.0),
        "sum_k": (("Si", "Al", "Ti", "Cr", "Fe", "Mn", "Mg", "Ca", "Na", "K"), 16.0),
    }
    #: constraints that give a lower and an upper bound of Fe3+ (Hawthorne et al. 2012, p. 2044)
    _FE3_LOWER: ClassVar = ("si_8", "sum_ca", "sum_k")
    _FE3_UPPER: ClassVar = ("si_al_8", "sum_na", "sum_fm")
    _FE3_METHODS: ClassVar = (
        "schumacher",
        "all_fe2",
        "all_fe3",
        "min",
        "max",
        "average",
        "holland_blundy",
        *_FE3_SUMS,
    )

    def _validate_strategies(self) -> None:
        if self.fe3 is not None:
            msg = "Amphibole takes its Fe3+ estimate as fe3_method, not fe3"
            raise ValueError(msg)
        super()._validate_strategies()
        m = self.fe3_method
        if isinstance(m, str):
            if m not in self._FE3_METHODS:
                msg = f"Unknown fe3_method {m!r} (supported: {', '.join(self._FE3_METHODS)} or a number)"
                raise ValueError(msg)
        elif isinstance(m, bool) or not 0.0 <= float(m) <= 1.0:
            msg = f"fe3_method must be a method name or a Fe3+/Fe(total) in [0, 1], not {m!r}"
            raise ValueError(msg)

    def _fe3_ratios(self, apfu: pd.DataFrame) -> pd.DataFrame:
        """Fe3+/Fe(total) for each constraint and the bounds, from APFU with all iron as Fe2+."""
        r = pd.DataFrame(index=apfu.index)
        for key, (elements, target) in self._FE3_SUMS.items():
            r[key] = _calc.fe3_ratio_from_sum(apfu, elements, target)

        def _applicable(keys: tuple[str, ...]) -> pd.DataFrame:
            return r[list(keys)].where(r[list(keys)] > 0.0)

        r["min"] = _applicable(self._FE3_LOWER).max(axis=1).fillna(0.0).clip(0.0, 1.0)
        r["max"] = _applicable(self._FE3_UPPER).min(axis=1).fillna(1.0).clip(0.0, 1.0)
        r["average"] = 0.5 * (r["min"] + r["max"])
        return r

    def _apply_valence_splits(self, apfu: pd.DataFrame) -> pd.DataFrame:
        if self.fe3_method == "schumacher":
            return super()._apply_valence_splits(apfu)
        if self.fe3_method == "holland_blundy" and "Fe{2+}" in apfu.columns:
            # the scheme takes total iron as FeO (Holland and Blundy 1994, Appendix B)
            return self._holland_blundy(_calc.fe3_merged(apfu))
        if "Fe{2+}" not in apfu.columns or "Fe{3+}" in apfu.columns:
            return apfu.copy()
        if not isinstance(self.fe3_method, str):
            ratio = float(self.fe3_method)
        elif self.fe3_method == "all_fe2":
            ratio = 0.0
        elif self.fe3_method == "all_fe3":
            ratio = 1.0
        else:
            ratio = self._fe3_ratios(apfu)[self.fe3_method]
        return _calc.split_valence_by_ratio(apfu, ratio)

    @staticmethod
    def _holland_blundy(apfu: pd.DataFrame) -> pd.DataFrame:
        """Fe3+ by the bracketing scheme of Holland and Blundy (1994); NaN where it fails its criteria."""
        hb = _calc.holland_blundy_fe3(apfu)
        ratio = hb["Fe3"] / (hb["Fe3"] + hb["Fe2"])
        out = _calc.split_valence_by_ratio(apfu, ratio.fillna(0.0))
        out.loc[ratio.isna()] = float("nan")
        return out

    def fe3_bounds(self, df: pd.DataFrame, units: str = "wt%") -> pd.DataFrame:
        """Bounds of Fe3+ from the stoichiometric constraints (Spear and Kimball 1984; Hawthorne et al. 2012).

        All iron is first taken as Fe2+ and the formula normalised to 23 O. The
        lower bound is the largest Fe3+ fraction required by Si <= 8,
        Si..Ca <= 15 and Si..K <= 16; the upper bound is the smallest fraction
        allowed by Si + Al >= 8, Si..Na >= 15 and Si..Mg >= 13 (a constraint
        only counts when the all-Fe2+ sum exceeds its target). The average is
        the mean of the two **ratios**, as in the sample output of RECAMP.

        Args:
            df: DataFrame with oxide columns.
            units: Current units (``"wt%"`` or ``"moles"``).

        Returns:
            DataFrame with ``ratio_min``, ``ratio_max``, ``ratio_avg``
            (Fe3+/Fe total), ``Fe3_min``, ``Fe3_max``, ``Fe3_avg`` (APFU on 23 O
            after rescaling), ``consistent`` (``ratio_min <= ratio_max``) and
            one column ``ratio_<constraint>`` per constraint (unclipped; <= 0
            means the constraint is not met even with all iron as Fe2+).
        """
        oxide_df = df if units == "wt%" else _calc.to_oxides(df)
        apfu = _calc.to_apfu(
            self._preprocess_oxides(oxide_df).drop(columns="H2O", errors="ignore"),
            n_oxygens=self.n_oxygens,
            units="wt%",
        )
        r = self._fe3_ratios(apfu)
        out = pd.DataFrame(index=apfu.index)
        out["ratio_min"], out["ratio_max"], out["ratio_avg"] = (
            r["min"],
            r["max"],
            r["average"],
        )
        for tag, col in (("min", "min"), ("max", "max"), ("avg", "average")):
            split = _calc.split_valence_by_ratio(apfu, r[col])
            out[f"Fe3_{tag}"] = split["Fe{3+}"]
        out["consistent"] = r["min"] <= r["max"]
        for key in self._FE3_SUMS:
            out[f"ratio_{key}"] = r[key]
        return out

    site_definitions: ClassVar = [
        {"name": "T", "capacity": 8.0, "priority": ["Si{4+}", "Al{3+}"]},
        {
            "name": "C",
            "capacity": 5.0,
            "priority": [
                "Al{3+}",
                "Ti{4+}",
                "Cr{3+}",
                "Fe{3+}",
                "Mg{2+}",
                "Fe{2+}",
                "Mn{2+}",
            ],
        },
        {
            "name": "B",
            "capacity": 2.0,
            "priority": ["Mg{2+}", "Fe{2+}", "Mn{2+}", "Ca{2+}", "Na{+}"],
        },
        {"name": "A", "capacity": 1.0, "priority": ["K{+}", "Na{+}"]},
    ]

    def _end_members(self, f: Formula) -> pd.DataFrame:
        """Amphibole end-members via sequential allocation (%).

        Groups: calcic, sodic-calcic, sodic.
        Within each group, binary mixing end-members are computed.
        """
        elem_apfu = f.ions
        idx = elem_apfu.index

        # Site allocation
        sf = f.sites

        def _site_ion(site: str, ion: str) -> pd.Series:
            key = (site, ion)
            return sf[key] if key in sf.columns else pd.Series(0.0, index=idx)

        # A-site
        a_total = _site_ion("A", "K{+}") + _site_ion("A", "Na{+}")

        # B-site
        na_b = _site_ion("B", "Na{+}")
        b_cols = [c for c in sf.columns if c[0] == "B" and c[1] != "_unallocated"]
        sigma_b = sf[b_cols].sum(axis=1) if b_cols else pd.Series(0.0, index=idx)
        na_frac = (na_b / sigma_b.where(sigma_b > 0)).fillna(0.0)

        # C-site
        mg_c = _site_ion("C", "Mg{2+}")
        fe2_c = _site_ion("C", "Fe{2+}")

        # T-site
        al_t = _site_ion("T", "Al{3+}")

        # Group classification from the Na share of the B site
        # (Hawthorne et al. 2012, Am. Mineral. 97, p. 2035: sodium-calcium
        # 0.25 < Na(B)/ΣB < 0.75, sodium Na(B)/ΣB >= 0.75; Li not considered)
        is_sodic = na_frac >= 0.75
        is_sodic_calcic = (na_frac > 0.25) & ~is_sodic
        is_calcic = ~(is_sodic | is_sodic_calcic)

        # --- Calcic end-members ---
        mg_fe_c = (mg_c + fe2_c).replace(0, 1)
        x_mg = mg_c / mg_fe_c
        x_fe = fe2_c / mg_fe_c

        x_al_t_norm = (al_t / 8.0).clip(upper=1.0)
        x_edenite = a_total.clip(upper=1.0)
        x_tschermak = x_al_t_norm

        x_trem = is_calcic * x_mg * (1.0 - x_edenite) * (1.0 - x_tschermak)
        x_act = is_calcic * x_fe * (1.0 - x_edenite) * (1.0 - x_tschermak)
        x_eas = is_calcic * x_mg * x_edenite * (1.0 - x_tschermak)
        x_ferro_eas = is_calcic * x_fe * x_edenite * (1.0 - x_tschermak)
        x_prg = is_calcic * x_mg * x_edenite * x_tschermak
        x_ferro_prg = is_calcic * x_fe * x_edenite * x_tschermak
        x_tsch = is_calcic * (1.0 - x_edenite) * x_tschermak

        # --- Sodic-calcic end-members (IMA 2012 Table 4 root names) ---
        # Root compositions differ in A occupancy (winchite, barroisite: empty;
        # richterite, katophorite, taramite: Na) and in tetrahedral Al
        # (winchite, richterite 0; barroisite, katophorite 1; taramite 2).
        # Proportions follow a piecewise-linear ladder in Al(T): a petropandas
        # approximation. Mg/Fe2+ in C splits each root into the Mg and ferro form.
        a_occ = a_total.clip(upper=1.0)
        u = al_t.clip(lower=0.0, upper=2.0)
        w0 = (1.0 - u).clip(lower=0.0, upper=1.0)  # Al(T) = 0 root
        w1 = 1.0 - (u - 1.0).abs().clip(upper=1.0)  # Al(T) = 1 root (A = Na)
        w2 = (u - 1.0).clip(lower=0.0, upper=1.0)  # Al(T) = 2 root (A = Na)
        sc = is_sodic_calcic
        x_winch = sc * (1.0 - a_occ) * w0
        x_barr = sc * (1.0 - a_occ) * (1.0 - w0)
        x_richt = sc * a_occ * w0
        x_katoph = sc * a_occ * w1
        x_taram = sc * a_occ * w2

        # --- Sodic end-members ---
        # Glaucophane: Mg-dominant, Al in T-site
        x_glau = is_sodic * x_mg * x_tschermak
        x_ferro_glau = is_sodic * x_fe * x_tschermak

        # Riebeckite: Fe-dominant
        x_rieb = is_sodic * x_fe * (1.0 - x_tschermak)
        x_mg_rieb = is_sodic * x_mg * (1.0 - x_tschermak)

        result = pd.DataFrame(index=idx)
        result["Tremolite"] = x_trem * 100
        result["Actinolite"] = x_act * 100
        result["Edenite"] = x_eas * 100
        result["Ferro-Edenite"] = x_ferro_eas * 100
        result["Pargasite"] = x_prg * 100
        result["Ferro-Pargasite"] = x_ferro_prg * 100
        result["Tschermakite"] = x_tsch * 100
        result["Winchite"] = x_mg * x_winch * 100
        result["Ferro-Winchite"] = x_fe * x_winch * 100
        result["Barroisite"] = x_mg * x_barr * 100
        result["Ferro-Barroisite"] = x_fe * x_barr * 100
        result["Richterite"] = x_mg * x_richt * 100
        result["Ferro-Richterite"] = x_fe * x_richt * 100
        result["Katophorite"] = x_mg * x_katoph * 100
        result["Ferro-Katophorite"] = x_fe * x_katoph * 100
        result["Taramite"] = x_mg * x_taram * 100
        result["Ferro-Taramite"] = x_fe * x_taram * 100
        result["Glaucophane"] = x_glau * 100
        result["Ferro-Glaucophane"] = x_ferro_glau * 100
        result["Riebeckite"] = x_rieb * 100
        result["Magnesio-Riebeckite"] = x_mg_rieb * 100
        return result


Amp = Amphibole()


# ---------------------------------------------------------------------------
# Titanite — CaTiSiO₅  (5 oxygens, 3 cations)
# ---------------------------------------------------------------------------


class Titanite(Mineral):
    """Titanite (sphene) — 5 oxygens, 3 cations.

    Ideal formula: CaTi(SiO₄)O

    Sites: A(1.0), B(1.0), T(1.0).
    All Fe is treated as Fe³⁺ — input FeO is internally converted to
    Fe₂O₃ before normalization (Oberti et al. 1991; Enami et al. 1993;
    King et al. 2013).

    End-members (B-site occupancy, %):
    Ttn (Titanite), Al-Ttn (Al-titanite), Fe-Ttn (Ferro-titanite),
    Mal (Malayaite), Other (Nb, Zr, etc.).
    """

    name = "Titanite"
    abbreviation = "Ttn"
    n_oxygens = 5
    ideal_cations = 3
    analytical_total_range = (99.0, 101.0)
    signature: ClassVar = {
        "Si{4+}": (0.9, 1.1),
        "Ca{2+}": (0.85, 1.05),
        "Ti{4+}": (0.7, 1.02),
    }
    valence_splits: ClassVar = []
    site_definitions: ClassVar = [
        {
            "name": "A",
            "capacity": 1.0,
            "priority": ["Ca{2+}", "Sr{2+}", "Mn{2+}", "Na{+}"],
        },
        {
            "name": "B",
            "capacity": 1.0,
            "priority": [
                "Ti{4+}",
                "Al{3+}",
                "Fe{3+}",
                "Sn{4+}",
                "Nb{5+}",
                "Zr{4+}",
                "Cr{3+}",
                "V{3+}",
                "Mg{2+}",
            ],
        },
        {"name": "T", "capacity": 1.0, "priority": ["Si{4+}", "P{5+}"]},
    ]

    def _preprocess_oxides(self, oxide_df: pd.DataFrame) -> pd.DataFrame:
        """Convert Fe to Fe³⁺ (Fe₂O₃ basis) before APFU normalisation.

        EMPA reports total Fe as FeO, but titanite has Fe³⁺.
        FeO input → Fe₂O₃ internally.
        """
        return _calc.feo_to_fe2o3(oxide_df)

    def _end_members(self, f: Formula) -> pd.DataFrame:
        """Titanite end-member proportions from B-site occupancy (%).

        End-members: Ttn (titanite), Al-Ttn (al-titanite),
        Fe-Ttn (ferro-titanite), Mal (malayaite), Other.
        """
        elem_apfu = f.ions
        idx = elem_apfu.index

        # B-site cations (octahedral site)
        ti = self._col(elem_apfu, "Ti{4+}")
        al = self._col(elem_apfu, "Al{3+}")
        fe3 = self._col(elem_apfu, "Fe{3+}")
        sn = self._col(elem_apfu, "Sn{4+}")
        nb = self._col(elem_apfu, "Nb{5+}")
        zr = self._col(elem_apfu, "Zr{4+}")
        cr = self._col(elem_apfu, "Cr{3+}")
        v = self._col(elem_apfu, "V{3+}")
        mg = self._col(elem_apfu, "Mg{2+}")

        b_total = ti + al + fe3 + sn + nb + zr + cr + v + mg
        b_safe = b_total.replace(0, 1)

        result = pd.DataFrame(index=idx)
        result["Ttn"] = (ti / b_safe * 100).where(b_total > 0, 0.0)
        result["Al-Ttn"] = (al / b_safe * 100).where(b_total > 0, 0.0)
        result["Fe-Ttn"] = (fe3 / b_safe * 100).where(b_total > 0, 0.0)
        result["Mal"] = (sn / b_safe * 100).where(b_total > 0, 0.0)
        other = nb + zr + cr + v + mg
        result["Other"] = (other / b_safe * 100).where(b_total > 0, 0.0)
        return result


Ttn = Titanite()


# ---------------------------------------------------------------------------
# Chloritoid — (Fe²⁺,Mg,Mn)Al₂SiO₅(OH)₂  (6 oxygens, 4 cations; 7 oxygens with H₂O)
# ---------------------------------------------------------------------------


class Chloritoid(Mineral):
    """Chloritoid group — 6 oxygens, 4 cations (7 oxygens with analysed H2O).

    Sites: T(1.0), M1(3.0).
    Fe³⁺ estimated via Droop (1987).

    End-members: Cld (ferrochloritoid), Mgcld (magnesiochloritoid),
    Mncld (manganese chloritoid).
    """

    name = "Chloritoid"
    abbreviation = "Cld"
    n_oxygens = 6
    n_oxygens_hydrous = 7
    ideal_cations = 4
    analytical_total_range = (99.0, 101.0)
    signature: ClassVar = {
        "Si{4+}": (0.9, 1.1),
        "Al{3+}": (1.85, 2.1),
        "Mg{2+}+Fe{2+}+Mn{2+}": (0.8, 1.2),
    }
    valence_splits: ClassVar = [{"element": "Fe", "method": "droop"}]
    site_definitions: ClassVar = [
        {"name": "T", "capacity": 1.0, "priority": ["Si{4+}", "Al{3+}"]},
        {
            "name": "M1",
            "capacity": 3.0,
            "priority": [
                "Al{3+}",
                "Ti{4+}",
                "Cr{3+}",
                "Fe{3+}",
                "Fe{2+}",
                "Mg{2+}",
                "Mn{2+}",
            ],
        },
    ]

    def _end_members(self, f: Formula) -> pd.DataFrame:
        """Chloritoid end-member proportions from M1-site R²⁺ occupancy (%).

        End-members: Cld (Fe²⁺-dominant), Mgcld (Mg-dominant),
        Mncld (Mn-dominant).
        """
        elem_apfu = f.ions
        idx = elem_apfu.index

        fe2 = self._col(elem_apfu, "Fe{2+}")
        mg = self._col(elem_apfu, "Mg{2+}")
        mn = self._col(elem_apfu, "Mn{2+}")
        r2_total = fe2 + mg + mn
        r2_safe = r2_total.replace(0, 1)

        result = pd.DataFrame(index=idx)
        result["Cld"] = (fe2 / r2_safe * 100).where(r2_total > 0, 0.0)
        result["Mgcld"] = (mg / r2_safe * 100).where(r2_total > 0, 0.0)
        result["Mncld"] = (mn / r2_safe * 100).where(r2_total > 0, 0.0)
        return result


Cld = Chloritoid()


# ---------------------------------------------------------------------------
# Cordierite — (Mg,Fe)₂Al₄Si₅O₁₈  (18 oxygens, ~11 cations excl. A-site)
# ---------------------------------------------------------------------------


class Cordierite(Mineral):
    """Cordierite group — 18 oxygens, 11 cations (excl. A-site).

    Sites: T1(6.0), T2(3.0), B(2.0), A(0–1.0).
    Fe is assumed Fe²⁺ (no valence split).

    End-members: H₂O-Crd (channel filling), Mg-Crd, Fe-Crd.
    """

    name = "Cordierite"
    abbreviation = "Crd"
    n_oxygens = 18
    channel_water = True
    ideal_cations = 11
    analytical_total_range = (97.0, 99.0)
    signature: ClassVar = {
        "Si{4+}": (4.8, 5.15),
        "Al{3+}": (3.75, 4.2),
        "Mg{2+}+Fe{2+}+Mn{2+}": (1.8, 2.15),
    }
    valence_splits: ClassVar = []
    site_definitions: ClassVar = [
        {"name": "T1", "capacity": 6.0, "priority": ["Si{4+}", "Al{3+}"]},
        {"name": "T2", "capacity": 3.0, "priority": ["Al{3+}", "Ti{4+}", "Fe{3+}"]},
        {"name": "B", "capacity": 2.0, "priority": ["Fe{2+}", "Mg{2+}", "Mn{2+}"]},
        {"name": "A", "capacity": 1.0, "priority": ["Na{+}", "K{+}", "Ca{2+}"]},
    ]

    def _end_members(self, f: Formula) -> pd.DataFrame:
        """Cordierite end-member proportions (%).

        H₂O-Crd from A-site occupancy, Mg-Crd/Fe-Crd/Mn-Crd from B-site
        R²⁺ fractions (excluding A-site component).
        """
        elem_apfu = f.ions
        idx = elem_apfu.index

        fe = self._col(elem_apfu, "Fe{2+}")
        mg = self._col(elem_apfu, "Mg{2+}")
        mn = self._col(elem_apfu, "Mn{2+}")
        na = self._col(elem_apfu, "Na{+}")
        k = self._col(elem_apfu, "K{+}")
        ca = self._col(elem_apfu, "Ca{2+}")

        r2 = fe + mg + mn
        r2_safe = r2.replace(0, 1)
        x_fe = (fe / r2_safe).where(r2 > 0, 0.0)
        x_mg = (mg / r2_safe).where(r2 > 0, 0.0)
        x_mn = (mn / r2_safe).where(r2 > 0, 0.0)

        a_total = (na + k + ca).clip(upper=1.0)
        b_frac = 1.0 - a_total

        result = pd.DataFrame(index=idx)
        result["H₂O-Crd"] = a_total * 100
        result["Mg-Crd"] = x_mg * b_frac * 100
        result["Fe-Crd"] = x_fe * b_frac * 100
        result["Mn-Crd"] = x_mn * b_frac * 100
        return result


Crd = Cordierite()


# ---------------------------------------------------------------------------
# Ilmenite — (Fe²⁺,Mg,Mn)TiO₃  (3 oxygens, 2 cations)
# ---------------------------------------------------------------------------


class Ilmenite(Mineral):
    """Ilmenite group — 3 oxygens, 2 cations.

    Sites: A(1.0), B(1.0).
    Fe³⁺ estimated via Droop (1987).

    End-members: Ilm (FeTiO₃), Gk (MgTiO₃), Pph (MnTiO₃),
    Hem (Fe₂O₃), Chr (FeCr₂O₄).
    """

    name = "Ilmenite"
    abbreviation = "Ilm"
    n_oxygens = 3
    ideal_cations = 2
    analytical_total_range = (93.0, 100.5)
    signature: ClassVar = {
        "Ti{4+}": (0.6, 1.05),
        "Si{4+}": (0.0, 0.05),
        "Ca{2+}": (0.0, 0.05),
    }
    valence_splits: ClassVar = [{"element": "Fe", "method": "droop"}]
    site_definitions: ClassVar = [
        {
            "name": "A",
            "capacity": 1.0,
            "priority": ["Fe{2+}", "Mg{2+}", "Mn{2+}", "Fe{3+}"],
        },
        {
            "name": "B",
            "capacity": 1.0,
            "priority": ["Ti{4+}", "Fe{3+}", "Al{3+}", "Cr{3+}"],
        },
    ]

    def _end_members(self, f: Formula) -> pd.DataFrame:
        """Ilmenite end-member proportions from site-allocated APFU (%).

        Uses structural formula site allocations so fractions are based on
        capacity-clipped site occupancies. Product of A-site and B-site
        fractions for each end-member.
        """
        sf = f.sites
        idx = sf.index

        def _site_ion(site: str, ion: str) -> pd.Series:
            key = (site, ion)
            return sf[key] if key in sf.columns else pd.Series(0.0, index=idx)

        # A-site fractions
        fe2_a = _site_ion("A", "Fe{2+}")
        fe3_a = _site_ion("A", "Fe{3+}")
        mg_a = _site_ion("A", "Mg{2+}")
        mn_a = _site_ion("A", "Mn{2+}")
        a_total = fe2_a + fe3_a + mg_a + mn_a
        a_safe = a_total.replace(0, 1)

        x_fe2_a = (fe2_a / a_safe).where(a_total > 0, 0.0)
        x_mg_a = (mg_a / a_safe).where(a_total > 0, 0.0)
        x_mn_a = (mn_a / a_safe).where(a_total > 0, 0.0)
        x_fe3_a = (fe3_a / a_safe).where(a_total > 0, 0.0)

        # B-site fractions
        ti_b = _site_ion("B", "Ti{4+}")
        fe3_b = _site_ion("B", "Fe{3+}")
        al_b = _site_ion("B", "Al{3+}")
        cr_b = _site_ion("B", "Cr{3+}")
        b_total = ti_b + fe3_b + al_b + cr_b
        b_safe = b_total.replace(0, 1)

        x_ti_b = (ti_b / b_safe).where(b_total > 0, 0.0)
        x_fe3_b = (fe3_b / b_safe).where(b_total > 0, 0.0)
        x_cr_b = (cr_b / b_safe).where(b_total > 0, 0.0)

        # A × B products
        ilm = x_fe2_a * x_ti_b
        gk = x_mg_a * x_ti_b
        pph = x_mn_a * x_ti_b
        hem = x_fe3_a * x_fe3_b
        chr_ = x_fe3_a * x_cr_b

        total = ilm + gk + pph + hem + chr_
        total_safe = total.replace(0, 1)

        result = pd.DataFrame(index=idx)
        result["Ilm"] = (ilm / total_safe * 100).where(total > 0, 0.0)
        result["Gk"] = (gk / total_safe * 100).where(total > 0, 0.0)
        result["Pph"] = (pph / total_safe * 100).where(total > 0, 0.0)
        result["Hem"] = (hem / total_safe * 100).where(total > 0, 0.0)
        result["Chr"] = (chr_ / total_safe * 100).where(total > 0, 0.0)
        return result


Ilm = Ilmenite()


# ---------------------------------------------------------------------------
# Spinel — AB₂O₄  (4 oxygens, 3 cations)
# ---------------------------------------------------------------------------


class Spinel(Mineral):
    """Spinel group — 4 oxygens, 3 cations.

    Sites: T(1.0), M(2.0).  Inverse spinel — T can host divalent
    cations, M hosts trivalent cations.
    Fe³⁺ estimated via Droop (1987).

    End-members (product of site fractions, %):
    Spl (MgAl₂O₄), Herc (FeAl₂O₄), Chrm (FeCr₂O₄),
    Mtc (Fe₃O₄), Gahn (ZnAl₂O₄), Frank (Fe₂TiO₄),
    Jac (MnAl₂O₄), Ulv (Mg₂TiO₄), Spss (Mn₃O₄).
    """

    name = "Spinel"
    abbreviation = "Spl"
    n_oxygens = 4
    ideal_cations = 3
    analytical_total_range = (93.0, 100.5)
    signature: ClassVar = {
        "Al{3+}+Cr{3+}": (1.0, 2.05),
        "Si{4+}": (0.0, 0.05),
    }
    valence_splits: ClassVar = [{"element": "Fe", "method": "droop"}]
    site_definitions: ClassVar = [
        {
            "name": "T",
            "capacity": 1.0,
            "priority": [
                "Mg{2+}",
                "Fe{2+}",
                "Zn{2+}",
                "Mn{2+}",
                "Fe{3+}",
                "Al{3+}",
                "Cr{3+}",
                "Ti{4+}",
            ],
        },
        {
            "name": "M",
            "capacity": 2.0,
            "priority": [
                "Al{3+}",
                "Cr{3+}",
                "Fe{3+}",
                "Ti{4+}",
                "Mg{2+}",
                "Fe{2+}",
                "Mn{2+}",
            ],
        },
    ]

    def _preprocess_oxides(self, oxide_df: pd.DataFrame) -> pd.DataFrame:
        """Merge Fe₂O₃ into FeO before Droop Fe³⁺ split.

        Spinel analyses often report both FeO and Fe₂O₃. Merge Fe₂O₃
        into FeO before normalisation, then apply Droop Fe³⁺ split.
        """
        return _calc.fe2o3_to_feo(oxide_df)

    def _end_members(self, f: Formula) -> pd.DataFrame:
        """Spinel end-member proportions via product of site fractions (%).

        End-members are products of T-site and M-site cation fractions,
        reflecting the inverse spinel disorder model.
        """
        elem_apfu = f.ions
        idx = elem_apfu.index

        mg = self._col(elem_apfu, "Mg{2+}")
        fe2 = self._col(elem_apfu, "Fe{2+}")
        zn = self._col(elem_apfu, "Zn{2+}")
        mn = self._col(elem_apfu, "Mn{2+}")
        fe3 = self._col(elem_apfu, "Fe{3+}")
        al = self._col(elem_apfu, "Al{3+}")
        cr = self._col(elem_apfu, "Cr{3+}")
        ti = self._col(elem_apfu, "Ti{4+}")

        # T-site fractions
        t_total = mg + fe2 + zn + mn + fe3 + al + cr + ti
        t_safe = t_total.replace(0, 1)
        x_mg_t = (mg / t_safe).where(t_total > 0, 0.0)
        x_fe2_t = (fe2 / t_safe).where(t_total > 0, 0.0)
        x_zn_t = (zn / t_safe).where(t_total > 0, 0.0)
        x_mn_t = (mn / t_safe).where(t_total > 0, 0.0)

        # M-site fractions (2 sites)
        m_total = al + cr + fe3 + ti + mg + fe2 + mn
        m_safe = m_total.replace(0, 1)
        x_mg_m = (mg / m_safe).where(m_total > 0, 0.0)
        x_al_m = (al / m_safe).where(m_total > 0, 0.0)
        x_cr_m = (cr / m_safe).where(m_total > 0, 0.0)
        x_fe3_m = (fe3 / m_safe).where(m_total > 0, 0.0)
        x_ti_m = (ti / m_safe).where(m_total > 0, 0.0)
        x_fe2_m = (fe2 / m_safe).where(m_total > 0, 0.0)
        x_mn_m = (mn / m_safe).where(m_total > 0, 0.0)

        # Product-of-site-fractions end-members
        spl = x_mg_t * x_al_m**2
        herc = x_fe2_t * x_al_m**2
        chrm = x_fe2_t * x_cr_m**2
        mtc = x_fe2_t * x_fe3_m**2
        gahn = x_zn_t * x_al_m**2
        frank = x_fe2_t * x_ti_m * x_fe2_m
        jac = x_mn_t * x_al_m**2
        ulv = x_mg_t * x_ti_m * x_mg_m
        spss = x_mn_t * x_mn_m**2

        # Compute total to normalize
        total = spl + herc + chrm + mtc + gahn + frank + jac + ulv + spss
        total_safe = total.replace(0, 1)

        # Normalized percentages (may not sum to 100 due to minor components)
        # Report as fractions of the computed total
        result = pd.DataFrame(index=idx)
        result["Spl"] = (spl / total_safe * 100).where(total > 0, 0.0)
        result["Herc"] = (herc / total_safe * 100).where(total > 0, 0.0)
        result["Chrm"] = (chrm / total_safe * 100).where(total > 0, 0.0)
        result["Mtc"] = (mtc / total_safe * 100).where(total > 0, 0.0)
        result["Gahn"] = (gahn / total_safe * 100).where(total > 0, 0.0)
        result["Frank"] = (frank / total_safe * 100).where(total > 0, 0.0)
        result["Jac"] = (jac / total_safe * 100).where(total > 0, 0.0)
        result["Ulv"] = (ulv / total_safe * 100).where(total > 0, 0.0)
        result["Spss"] = (spss / total_safe * 100).where(total > 0, 0.0)
        return result


Spl = Spinel()


# ---------------------------------------------------------------------------
# Mineral registry
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Accessory and rock-forming minerals of the thermobarometers: Zrn, Rt, Qz, Ap, Ol, Cc, Dol
# ---------------------------------------------------------------------------


def _site_fractions(f: Formula, site: str, ions: dict[str, str]) -> pd.DataFrame:
    """Fractions (%) of the named ions of one site, with the rest as ``"Other"``."""
    sf = f.sites
    cols = [c for c in sf.columns if c[0] == site and c[1] != "_unallocated"]
    total = sf[cols].sum(axis=1) if cols else pd.Series(0.0, index=sf.index)
    safe = total.where(total > 0)
    out = pd.DataFrame(index=sf.index)
    used = pd.Series(0.0, index=sf.index)
    for ion, label in ions.items():
        part = sf[(site, ion)] if (site, ion) in sf.columns else 0.0
        out[label] = (part / safe * 100).fillna(0.0)
        used = used + out[label]
    out["Other"] = (100.0 - used).where(total > 0, 0.0).clip(lower=0.0)
    return out


class Zircon(Mineral):
    """Zircon, ZrSiO₄ — 4 oxygens, 2 cations.

    Sites: A(1.0) Zr, Hf, Y, U, Th; T(1.0) Si, P.
    End-members: Zrn (ZrSiO₄), Hfn (HfSiO₄) as shares of the A site, and the rest.
    """

    name = "Zircon"
    abbreviation = "Zrn"
    n_oxygens = 4
    ideal_cations = 2
    analytical_total_range = (97.0, 101.5)
    signature: ClassVar = {
        "Zr{4+}": (0.9, 1.05),
        "Si{4+}": (0.9, 1.1),
    }
    valence_splits: ClassVar = []
    site_definitions: ClassVar = [
        {
            "name": "A",
            "capacity": 1.0,
            "priority": [
                "Zr{4+}",
                "Hf{4+}",
                "Y{3+}",
                "U{4+}",
                "Th{4+}",
                "Ca{2+}",
                "Fe{2+}",
            ],
        },
        {"name": "T", "capacity": 1.0, "priority": ["Si{4+}", "P{5+}", "Al{3+}"]},
    ]

    def _end_members(self, f: Formula) -> pd.DataFrame:
        return _site_fractions(f, "A", {"Zr{4+}": "Zrn", "Hf{4+}": "Hfn"})


Zrn = Zircon()


class Rutile(Mineral):
    """Rutile, TiO₂ — 2 oxygens, 1 cation.

    Site: M(1.0) Ti, Zr, Sn, Nb, Ta, Fe, Cr, V. Iron is taken as it is analysed.
    End-members: Rt (Ti share of the M site) and the rest.
    """

    name = "Rutile"
    abbreviation = "Rt"
    n_oxygens = 2
    ideal_cations = 1
    analytical_total_range = (97.0, 101.5)
    signature: ClassVar = {
        "Ti{4+}": (0.95, 1.02),
    }
    valence_splits: ClassVar = []
    site_definitions: ClassVar = [
        {
            "name": "M",
            "capacity": 1.0,
            "priority": [
                "Ti{4+}",
                "Zr{4+}",
                "Sn{4+}",
                "Nb{5+}",
                "Ta{5+}",
                "Fe{3+}",
                "Fe{2+}",
                "Cr{3+}",
                "V{3+}",
                "Al{3+}",
            ],
        },
    ]

    def _end_members(self, f: Formula) -> pd.DataFrame:
        return _site_fractions(f, "M", {"Ti{4+}": "Rt"})


Rt = Rutile()


class Quartz(Mineral):
    """Quartz, SiO₂ — 2 oxygens, 1 cation.

    Site: T(1.0) Si, Ti, Al. End-members: Qz (Si share of the site) and the rest.
    """

    name = "Quartz"
    abbreviation = "Qz"
    n_oxygens = 2
    ideal_cations = 1
    analytical_total_range = (98.5, 101.5)
    signature: ClassVar = {
        "Si{4+}": (0.98, 1.01),
    }
    valence_splits: ClassVar = []
    site_definitions: ClassVar = [
        {"name": "T", "capacity": 1.0, "priority": ["Si{4+}", "Ti{4+}", "Al{3+}"]},
    ]

    def _end_members(self, f: Formula) -> pd.DataFrame:
        return _site_fractions(f, "T", {"Si{4+}": "Qz"})


Qz = Quartz()


class Apatite(Mineral):
    """Apatite, Ca₅(PO₄)₃(F,Cl,OH) — normalised to 8 cations (Ca and P sites).

    The anion site is not measured by oxygen, so F and Cl are taken as molar
    proportions on the same basis. Sites: Ca(5.0), P(3.0).
    End-members: Fap, Clap (F and Cl on the anion site) and OHap as the rest.
    """

    name = "Apatite"
    abbreviation = "Ap"
    n_oxygens = 12.5
    n_cations = 8
    ideal_cations = 8
    #: oxides plus F and Cl less O ≡ F,Cl: Fap and Clap total 100, OHap 98.2 (H₂O not measured)
    analytical_total_range = (97.0, 101.0)
    signature: ClassVar = {
        "Ca{2+}": (4.6, 5.2),
        "P{5+}": (2.7, 3.2),
    }
    halogens = True
    valence_splits: ClassVar = []
    site_definitions: ClassVar = [
        {
            "name": "Ca",
            "capacity": 5.0,
            "priority": [
                "Ca{2+}",
                "Sr{2+}",
                "Na{+}",
                "Mn{2+}",
                "Fe{2+}",
                "Mg{2+}",
                "Y{3+}",
                "Ce{3+}",
            ],
        },
        {
            "name": "P",
            "capacity": 3.0,
            "priority": ["P{5+}", "Si{4+}", "S{6+}", "As{5+}"],
        },
    ]

    def _normalise(self, oxides: pd.DataFrame) -> pd.DataFrame:
        """8 cations; F and Cl are scaled by the same factor as the cations."""
        raw = super()._normalise(oxides)
        halogens = [c for c in ("F", "Cl") if c in raw.columns]
        if halogens:
            moles = _calc._get_moles(oxides, "wt%")
            ox = _calc._oxide_cols(oxides)
            per = pd.Series({c: _calc._cations_per(c) for c in ox}, dtype=float)
            factor = float(self.n_cations) / moles[ox].mul(per).sum(axis=1)
            raw[halogens] = moles[halogens].mul(factor, axis=0)
        return raw

    def _end_members(self, f: Formula) -> pd.DataFrame:
        ions = f.ions
        idx = ions.index
        fl = self._col(ions, "F").clip(lower=0.0, upper=1.0)
        cl = self._col(ions, "Cl").clip(lower=0.0, upper=1.0)
        # F and Cl are per 8 cations, one anion site per Ca5(PO4)3
        fap = fl.clip(upper=1.0)
        clap = cl.clip(upper=(1.0 - fap))
        oh = (1.0 - fap - clap).clip(lower=0.0)
        out = pd.DataFrame({"Fap": fap, "Clap": clap, "OHap": oh}, index=idx) * 100.0
        return out


Ap = Apatite()


class Olivine(Mineral):
    """Olivine, (Mg,Fe)₂SiO₄ — 4 oxygens, 3 cations.

    Sites: M(2.0) Mg, Fe²⁺, Mn, Ni, Ca; T(1.0) Si. Iron is Fe²⁺ unless Fe₂O₃ is analysed.
    End-members (shares of the M site): Fo, Fa, Tep (Mn), Ca-Ol, Ni-Ol.
    """

    name = "Olivine"
    abbreviation = "Ol"
    n_oxygens = 4
    ideal_cations = 3
    analytical_total_range = (98.5, 101.5)
    signature: ClassVar = {
        "Si{4+}": (0.95, 1.05),
        "Al{3+}": (0.0, 0.05),
        "Mg{2+}+Fe{2+}+Mn{2+}": (1.85, 2.05),
    }
    valence_splits: ClassVar = []
    site_definitions: ClassVar = [
        {
            "name": "M",
            "capacity": 2.0,
            "priority": [
                "Mg{2+}",
                "Fe{2+}",
                "Mn{2+}",
                "Ni{2+}",
                "Ca{2+}",
                "Co{2+}",
                "Fe{3+}",
            ],
        },
        {"name": "T", "capacity": 1.0, "priority": ["Si{4+}", "Al{3+}"]},
    ]

    def _end_members(self, f: Formula) -> pd.DataFrame:
        out = _site_fractions(
            f,
            "M",
            {
                "Mg{2+}": "Fo",
                "Fe{2+}": "Fa",
                "Mn{2+}": "Tep",
                "Ca{2+}": "Ca-Ol",
                "Ni{2+}": "Ni-Ol",
            },
        )
        return out.drop(columns="Other").pipe(
            lambda d: (
                d.div(d.sum(axis=1).where(d.sum(axis=1) > 0), axis=0).fillna(0.0)
                * 100.0
            )
        )


Ol = Olivine()


class Calcite(Mineral):
    """Calcite group carbonate, (Ca,Mg,Fe,Mn)CO₃ — normalised to 1 cation.

    CO₂ is not measured by the microprobe, so the analytical total is of the oxides only
    (about 56 wt% for calcite). Site: A(1.0).
    End-members (shares of the cations): Cc, Mgs, Sd, Rds.
    """

    name = "Calcite"
    abbreviation = "Cc"
    n_oxygens = 3
    charge_basis = 1
    n_cations = 1
    ideal_cations = 1
    analytical_total_range = (45.0, 65.0)
    signature: ClassVar = {
        "Ca{2+}": (0.85, 1.0),
        "Si{4+}": (0.0, 0.05),
    }
    valence_splits: ClassVar = []
    site_definitions: ClassVar = [
        {
            "name": "A",
            "capacity": 1.0,
            "priority": ["Ca{2+}", "Mg{2+}", "Fe{2+}", "Mn{2+}", "Sr{2+}"],
        },
    ]

    def _end_members(self, f: Formula) -> pd.DataFrame:
        out = _site_fractions(
            f, "A", {"Ca{2+}": "Cc", "Mg{2+}": "Mgs", "Fe{2+}": "Sd", "Mn{2+}": "Rds"}
        )
        return out.drop(columns="Other")


Cc = Calcite()


class Dolomite(Mineral):
    """Dolomite group carbonate, Ca(Mg,Fe,Mn)(CO₃)₂ — normalised to 2 cations.

    CO₂ is not measured (analytical total of the oxides about 52 wt% for dolomite).
    Sites: A(1.0) Ca; B(1.0) Mg, Fe²⁺, Mn.
    End-members (shares of the B site): Dol, Ank, Kut.
    """

    name = "Dolomite"
    abbreviation = "Dol"
    n_oxygens = 6
    charge_basis = 2
    n_cations = 2
    ideal_cations = 2
    analytical_total_range = (45.0, 65.0)
    signature: ClassVar = {
        "Ca{2+}": (0.85, 1.15),
        "Mg{2+}+Fe{2+}+Mn{2+}": (0.85, 1.15),
        "Si{4+}": (0.0, 0.05),
    }
    valence_splits: ClassVar = []
    site_definitions: ClassVar = [
        {"name": "A", "capacity": 1.0, "priority": ["Ca{2+}", "Sr{2+}"]},
        {
            "name": "B",
            "capacity": 1.0,
            "priority": ["Mg{2+}", "Fe{2+}", "Mn{2+}", "Ca{2+}"],
        },
    ]

    def _end_members(self, f: Formula) -> pd.DataFrame:
        out = _site_fractions(
            f, "B", {"Mg{2+}": "Dol", "Fe{2+}": "Ank", "Mn{2+}": "Kut"}
        )
        return out.drop(columns="Other")


Dol = Dolomite()

# magnetite is a spinel, plagioclase and K-feldspar are feldspars: instances of the general classes
Mag = Spinel(
    name="Magnetite",
    abbreviation="Mag",
    signature={
        "Fe{2+}+Fe{3+}+Ti{4+}": (2.0, 3.05),
        "Al{3+}+Cr{3+}": (0.0, 1.0),
        "Ti{4+}": (0.0, 1.05),
        "Si{4+}": (0.0, 0.1),
    },
)
Pl = Feldspar(
    name="Plagioclase",
    abbreviation="Pl",
    signature={**Feldspar.signature, "K{+}": (0.0, 0.3)},
)
Kfs = Feldspar(
    name="K-feldspar",
    abbreviation="Kfs",
    signature={**Feldspar.signature, "K{+}": (0.3, 1.05)},
)


class MineralDatabase:
    """Registry of the built-in ``Mineral`` instances, exposed as ``petropandas.mdb``.

    Add new built-in minerals to the list passed to ``mdb`` below when they're
    defined, alongside the existing ``__init__.py`` export and ``conftest.py``
    fixture steps (see CLAUDE.md "Common pitfalls").
    """

    def __init__(self, minerals: Sequence[Mineral]) -> None:
        self._minerals = tuple(minerals)
        self._by_name = {m.name.casefold(): m for m in self._minerals}
        self._by_abbreviation = {m.abbreviation.casefold(): m for m in self._minerals}

    def all(self):
        """Yield every registered ``Mineral`` instance, in registration order.

        Examples:
            >>> [m.abbreviation for m in mdb.all()][:3]
        """
        yield from self._minerals

    def by_name(self, name: str) -> Mineral:
        """Look up a mineral by its ``.name``, case-insensitively.

        Args:
            name: Mineral name, e.g. ``"garnet"``.

        Returns:
            The registered ``Mineral`` instance.

        Raises:
            ValueError: If no mineral has that name.
        """
        try:
            return self._by_name[name.casefold()]
        except KeyError:
            msg = f"Mineral with name {name!r} not found"
            raise ValueError(msg) from None

    def by_abbreviation(self, abbreviation: str) -> Mineral:
        """Look up a mineral by its ``.abbreviation``, case-insensitively.

        Args:
            abbreviation: IMA symbol or package abbreviation, e.g. ``"Grt"``.

        Returns:
            The registered ``Mineral`` instance.

        Raises:
            ValueError: If no mineral has that abbreviation.
        """
        try:
            return self._by_abbreviation[abbreviation.casefold()]
        except KeyError:
            msg = f"Mineral with abbreviation {abbreviation!r} not found"
            raise ValueError(msg) from None

    def find(self, text: str) -> Mineral:
        """Look up a mineral by any name or abbreviation.

        Takes what [`ima.resolve()`][petropandas.ima.resolve] reads, such as
        ``"garnet"``, ``"g"`` or a misspelled ``"granet"`` (with a warning).

        Args:
            text: A mineral name, abbreviation or close misspelling.

        Returns:
            The registered ``Mineral`` instance.

        Raises:
            ValueError: If the mineral is not known, or has no recalculation.
        """
        folded = text.casefold()
        for registry in (self._by_abbreviation, self._by_name):
            if folded in registry:
                return registry[folded]
        match = ima.resolve(text, fuzzy=True)
        if match.how == "typo":
            warnings.warn(
                f"Mineral {text!r} read as {match.name} ({match.symbol})",
                UserWarning,
                stacklevel=2,
            )
        try:
            return self._by_abbreviation[match.symbol.casefold()]
        except KeyError:
            msg = f"No recalculation for {match.name} ({match.symbol})"
            raise ValueError(msg) from None

    @property
    def names(self) -> list[str]:
        """Names of the registered minerals, in registration order."""
        return [m.name for m in self._minerals]

    @property
    def abbreviations(self) -> list[str]:
        """Abbreviations of the registered minerals, in registration order."""
        return [m.abbreviation for m in self._minerals]

    def __repr__(self) -> str:
        return f"Mineral database ({len(self._minerals)} minerals available)"


mdb = MineralDatabase(
    [
        Grt,
        Fsp,
        Cpx,
        Opx,
        Ms,
        Bt,
        St,
        Chl,
        Ep,
        Amp,
        Ttn,
        Cld,
        Crd,
        Ilm,
        Spl,
        Zrn,
        Rt,
        Qz,
        Ap,
        Ol,
        Mag,
        Pl,
        Kfs,
        Cc,
        Dol,
    ]
)
