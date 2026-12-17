"""DataFrame accessors for petrological microprobe data."""

from __future__ import annotations

import warnings
from collections.abc import Hashable, Sequence
from typing import Literal

import numpy as np
import pandas as pd

from petropandas import _attrs, _calc, _censored, _cipw, _units
from petropandas import _masstransfer as _mt
from petropandas._coda import _CodaMixin, _numeric, _Parts
from petropandas._config import ppconfig
from petropandas._core import ALIASES, MW
from petropandas._core import _formula_cols as _core_formula_cols
from petropandas._core import _is_oxide as _core_is_oxide
from petropandas._core import _oxide_cols as _core_oxide_cols
from petropandas._formula import Formula
from petropandas._minerals import Mineral, mdb
from petropandas.hpxeos.base import Phase

# ---------------------------------------------------------------------------
# Canonical column order
# ---------------------------------------------------------------------------

MAJOR_OXIDES: list[str] = [
    "SiO2",
    "TiO2",
    "Al2O3",
    "FeO",
    "Fe2O3",
    "MnO",
    "MgO",
    "CaO",
    "Na2O",
    "K2O",
    "P2O5",
]

VOLATILES: list[str] = [
    "H2O",
    "CO2",
    "SO3",
]

# ---------------------------------------------------------------------------
# Thermodynamic software bulk-composition column orders
# ---------------------------------------------------------------------------

# fmt: off
_TC_SYSTEMS: dict[str, list[str]] = {
    "MnNCKFMASHTO": ["H2O", "SiO2", "Al2O3", "CaO", "MgO", "FeO", "K2O", "Na2O", "TiO2", "MnO", "O"],
    "NCKFMASHTO":   ["H2O", "SiO2", "Al2O3", "CaO", "MgO", "FeO", "K2O", "Na2O", "TiO2", "O"],
    "KFMASH":       ["H2O", "SiO2", "Al2O3", "MgO", "FeO", "K2O"],
    "NCKFMASHTOCr": ["H2O", "SiO2", "Al2O3", "CaO", "MgO", "FeO", "K2O", "Na2O", "TiO2", "O", "Cr2O3"],
    "NCKFMASTOCr":  ["SiO2", "Al2O3", "CaO", "MgO", "FeO", "K2O", "Na2O", "TiO2", "O", "Cr2O3"],
}

_PERPLEX_SYSTEMS: dict[str, list[str]] = {
    "MnNCKFMASHTO": ["H2O", "SiO2", "Al2O3", "CaO", "MgO", "FeO", "K2O", "Na2O", "TiO2", "MnO", "O2"],
    "NCKFMASHTO":   ["H2O", "SiO2", "Al2O3", "CaO", "MgO", "FeO", "K2O", "Na2O", "TiO2", "O2"],
    "KFMASH":       ["H2O", "SiO2", "Al2O3", "MgO", "FeO", "K2O"],
    "NCKFMASHTOCr": ["H2O", "SiO2", "Al2O3", "CaO", "MgO", "FeO", "K2O", "Na2O", "TiO2", "O2", "Cr2O3"],
    "NCKFMASTOCr":  ["SiO2", "Al2O3", "CaO", "MgO", "FeO", "K2O", "Na2O", "TiO2", "O2", "Cr2O3"],
}

_MAGEMIN_SYSTEMS: dict[str, list[str]] = {
    "ig":  ["SiO2", "Al2O3", "CaO", "MgO", "FeO", "K2O", "Na2O", "TiO2", "O", "Cr2O3", "H2O"],
    "mp":  ["SiO2", "Al2O3", "CaO", "MgO", "FeO", "K2O", "Na2O", "TiO2", "O", "MnO", "H2O"],
    "mb":  ["SiO2", "Al2O3", "CaO", "MgO", "FeO", "K2O", "Na2O", "TiO2", "O", "H2O"],
    "igd":  ["SiO2", "Al2O3", "CaO", "MgO", "FeO", "K2O", "Na2O", "TiO2", "O", "Cr2O3"],
    "igad": ["SiO2", "Al2O3", "CaO", "MgO", "FeO", "K2O", "Na2O", "TiO2", "O", "Cr2O3"],
    "um":  ["SiO2", "Al2O3", "MgO", "FeO", "O", "H2O", "S"],
    "ume": ["SiO2", "Al2O3", "MgO", "FeO", "O", "H2O", "S", "CaO", "Na2O", "Cr2O3", "CO2"],
    "mpe": ["SiO2", "Al2O3", "CaO", "MgO", "FeO", "K2O", "Na2O", "TiO2", "O", "MnO", "H2O", "CO2", "S"],
    "mbe": ["SiO2", "Al2O3", "CaO", "MgO", "FeO", "K2O", "Na2O", "TiO2", "O", "H2O"],
    "mtl": ["SiO2", "Al2O3", "CaO", "MgO", "FeO", "Na2O"],
    "all": ["SiO2", "Al2O3", "CaO", "MgO", "FeO", "K2O", "Na2O", "TiO2", "O", "MnO", "Cr2O3", "H2O", "CO2", "S"],
    "sb11": ["SiO2", "CaO", "Al2O3", "FeO", "MgO", "Na2O"],
    "sb21": ["SiO2", "CaO", "Al2O3", "FeO", "MgO", "Na2O"],
    "sb24": ["SiO2", "CaO", "Al2O3", "MgO", "Na2O", "O", "Cr2O3", "Fe"],
}
# fmt: on


def _sort_oxide_columns(columns: list[str]) -> list[str]:
    """Re-order oxide columns in standard petrological order.

    Major oxides come first in a fixed order, then remaining oxides
    alphabetically, then volatiles, then any non-oxide columns.
    """
    col_set = set(columns)
    major = [c for c in MAJOR_OXIDES if c in col_set]
    volatile = [c for c in VOLATILES if c in col_set]
    oxides = {c for c in columns if _core_is_oxide(c)}
    other_oxides = sorted(oxides - set(major) - set(volatile))
    non_oxides = sorted(col_set - oxides)
    return major + other_oxides + volatile + non_oxides


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _needs_cleanup(obj: pd.DataFrame) -> bool:
    """True when DataFrame is raw user data (no petro_units set)."""
    return "petro_units" not in obj.attrs


def _rename_columns(df: pd.DataFrame, *, parse_units: bool = False) -> pd.DataFrame:
    """Strip whitespace from headers, split unit suffixes, apply ALIASES.

    With *parse_units*, headers such as ``"Rb_ppm"`` or ``"Au [ppb]"`` are
    renamed to the bare part name and the unit is recorded in
    ``attrs["petro_part_units"]`` (used by ``df.bulk``).
    """
    work = df.copy()
    work.columns = [str(c).strip() for c in work.columns]
    if parse_units:
        work = _units.parse_unit_headers(work)
    work = work.rename(columns=ALIASES)
    for key in _units.PER_COLUMN_ATTRS:
        stored = work.attrs.get(key)
        if stored:
            work.attrs[key] = {ALIASES.get(k, k): v for k, v in stored.items()}
    return work


def _clean_values(df: pd.DataFrame) -> pd.DataFrame:
    """Formula columns as numbers: censored strings and NaN -> 0, negatives -> 0."""
    work = df.copy()
    formula_cols = _core_formula_cols(work)
    if formula_cols:
        for col in formula_cols:
            if not pd.api.types.is_numeric_dtype(work[col]):
                work[col] = _censored.to_numeric(work[col])
        work[formula_cols] = work[formula_cols].fillna(0).clip(lower=0)
    return work


def _clean_df(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace, apply ALIASES, fill NaN, clip negatives on formula columns.

    Censored cells written as strings (``"<0.01"``, ``"bdl"``) become 0, the
    value of an absent component in the mineral and oxide calculations.
    """
    return _clean_values(_rename_columns(df))


def _reframe_columns(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Return *df* restricted to *columns*, filling any missing ones with 0.0."""
    return pd.DataFrame(
        {col: df[col] if col in df.columns else 0.0 for col in columns},
        index=df.index,
    )


class _CleaningAccessor:
    """Shared constructor for all petropandas DataFrame accessors.

    Cleans raw user data (strip column names, apply ``ALIASES``, fill/clip
    formula columns) on first access; DataFrames that already carry
    ``petro_units`` are assumed already clean and are just copied.

    The renamed but otherwise untouched input is kept as ``_raw``, so that
    censored-data handling can still tell missing values, ``"<dl"`` strings
    and negative codes apart after cleaning has turned them into zeros.
    """

    _parse_unit_headers = True

    def __init__(self, obj: pd.DataFrame) -> None:
        if _needs_cleanup(obj):
            self._raw = _rename_columns(obj, parse_units=self._parse_unit_headers)
            self._obj = _clean_values(self._raw)
        else:
            self._raw = obj
            self._obj = obj.copy()

    def _units(self) -> str:
        return self._obj.attrs.get("petro_units", "wt%")

    def _wt_obj(self, *, infer: bool = False) -> pd.DataFrame:
        """The data with ppm/ppb columns scaled to wt% (see `_units.to_wt`).

        Data in moles or APFU are returned as they are: their conversions
        already produce wt% oxides.
        """
        if self._units() != "wt%":
            return self._obj
        return _units.to_wt(self._obj, infer=infer)


class _BaseAccessor(_CleaningAccessor):
    """Shared row-wise helpers for the DataFrame-shape accessors.

    Adds ``mean()``, ``sum()``, ``reframe()``, ``normalize()``, and
    ``select()`` on top of ``_CleaningAccessor``'s cleaning constructor.
    Used by ``OxidesAccessor``, ``MolesAccessor``, ``CationsAccessor``,
    and ``BulkAccessor`` — not ``MineralAccessor``, which stays on the
    plain ``_CleaningAccessor`` base.
    """

    def _refuse_elements(self, name: str) -> None:
        """``df.elements()`` results carry no oxygen: oxides and cations are undefined."""
        if self._obj.attrs.get("petro_basis") == "elements":
            msg = (
                f"df.{name}() is not defined for element data (the oxygen of the "
                "oxides is unknown); use df.elements().moles() for moles of elements"
            )
            raise ValueError(msg)

    def _drop_trace_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Drop element columns recorded in a unit other than wt% (traces) with a warning."""
        stored = _units.stored_units(self._obj)
        trace = [
            c
            for c in _core_formula_cols(df)
            if not _core_is_oxide(c)
            and _units.canonical_unit(stored.get(c, "wt%")) != "wt%"
        ]
        if not trace:
            return df
        warnings.warn(
            f"Element columns {trace} are not oxides and have no oxygen to normalise "
            "against; they are left out of the cation calculation",
            UserWarning,
            stacklevel=3,
        )
        return df.drop(columns=trace)

    def normalize(self, to: float = 100.0) -> pd.DataFrame:
        """Normalise formula columns so each row sums to *to*.

        Converts through the accessor's own callable form first (e.g.
        wt% for ``df.oxides``, moles for ``df.moles``) so the result's
        ``petro_units`` always matches what the accessor represents,
        rather than being hardcoded or left stale.

        Args:
            to: Target row sum (default 100).

        Returns:
            Normalised DataFrame, tagged with the resulting
            ``petro_units``.
        """
        converted = self()
        units = converted.attrs.get("petro_units", self._units())
        result = _calc.normalize(converted, to=to)
        result.attrs["petro_units"] = units
        return result

    def reframe(self, columns: list[str]) -> pd.DataFrame:
        """Return a DataFrame with exactly the requested columns.

        Columns present in the underlying data are kept as-is.
        Missing columns are filled with zeros.

        Args:
            columns: Ordered list of column names for the output.

        Returns:
            DataFrame with the same index as the input and columns
            in the requested order, tagged with the accessor's
            current ``petro_units``.
        """
        result = _reframe_columns(self._obj, columns)
        result.attrs["petro_units"] = self._units()
        return result

    def _check_groupby(self, groupby: str | None) -> None:
        if groupby is not None and groupby not in self._obj.columns:
            msg = f"Groupby column {groupby!r} not found in DataFrame"
            raise ValueError(msg)

    def _aggregate(
        self, data: pd.DataFrame, how: str, groupby: str | None
    ) -> pd.DataFrame:
        """``"mean"`` or ``"sum"`` of the formula columns of ``data``, over all rows or per group.

        ``data`` shares the index of the accessor's data, which holds the ``groupby`` column.
        The result is tagged with the accessor's current ``petro_units``.
        """
        cols = _core_formula_cols(self._obj)
        if groupby is not None:
            result = data.groupby(self._obj[groupby])[cols].agg(how)
        else:
            result = pd.DataFrame({col: [data[col].agg(how)] for col in cols})
        result.attrs["petro_units"] = self._units()
        return result

    def mean(
        self,
        *,
        groupby: str | None = None,
        weights: str | Sequence[float] | None = None,
    ) -> pd.DataFrame:
        """Compute the mean across rows in the accessor's current units.

        Operates on ``self._obj`` as-is — it does not force a unit
        conversion, so the result reflects whatever ``petro_units``
        (wt%, moles, or apfu) the accessor's data is currently in.

        Args:
            groupby: Column name to group by. When *None* (default) a
                single-row DataFrame with the overall mean is returned.
                When given, one row per group is returned with the group
                label as index.
            weights: Weights for a weighted mean. Either a column name to
                use as weights (excluded from the result), or an iterable
                of numbers (e.g. a list or `numpy.ndarray`) with one weight
                per row, matched to rows positionally/by order — if a
                `pandas.Series` is passed, its own index is ignored. When
                *None* (default), an unweighted arithmetic mean is computed.

        Returns:
            DataFrame with mean values, tagged with the accessor's
            current ``petro_units``.

        Raises:
            ValueError: If *groupby* or *weights* names a missing column,
                or if an array-like *weights* has a different length than
                the number of rows.
        """
        self._check_groupby(groupby)

        if weights is None:
            return self._aggregate(self._obj, "mean", groupby)

        if isinstance(weights, str):
            if weights not in self._obj.columns:
                msg = f"Weights column {weights!r} not found in DataFrame"
                raise ValueError(msg)
            weight_series = self._obj[weights]
        else:
            weights = list(weights)
            if len(weights) != len(self._obj):
                msg = (
                    f"weights length ({len(weights)}) does not match "
                    f"number of rows ({len(self._obj)})"
                )
                raise ValueError(msg)
            weight_series = pd.Series(weights, index=self._obj.index, dtype=float)

        weighted = self._obj[_core_formula_cols(self._obj)].mul(weight_series, axis=0)
        result = self._aggregate(weighted, "sum", groupby)
        total = (
            weight_series.sum()
            if groupby is None
            else weight_series.groupby(self._obj[groupby]).sum()
        )
        result = result.div(total, axis=0)
        result.attrs["petro_units"] = self._units()
        return result

    def sum(self, *, groupby: str | None = None) -> pd.DataFrame:
        """Compute the sum across rows in the accessor's current units.

        Operates on ``self._obj`` as-is — it does not force a unit
        conversion, so the result reflects whatever ``petro_units``
        (wt%, moles, or apfu) the accessor's data is currently in.

        Args:
            groupby: Column name to group by. When *None* (default) a
                single-row DataFrame with the overall sum is returned.
                When given, one row per group is returned with the group
                label as index.

        Returns:
            DataFrame with summed values, tagged with the accessor's
            current ``petro_units``.

        Raises:
            ValueError: If *groupby* names a missing column.
        """
        self._check_groupby(groupby)
        return self._aggregate(self._obj, "sum", groupby)

    def select(
        self,
        arg: str | list | pd.Series,
        *,
        on: str | None = None,
    ) -> pd.DataFrame:
        """Select rows by index, column values, or boolean mask.

        Args:
            arg: Selection criterion:

                - ``str`` — keep rows where the target *contains* the
                  substring (case-sensitive).
                - ``list`` — keep rows where the target *is in* the list.
                - ``pd.Series`` (bool) — logical row indexing; the Series
                  must have the same index as the DataFrame.

            on: Column whose values are tested against *arg*.  When
                *None* (default), the DataFrame index is tested instead.
                Ignored when *arg* is a boolean Series.

        Returns:
            Filtered copy of the DataFrame with ``petro_units`` preserved.
        """
        if isinstance(arg, pd.Series):
            if not arg.index.equals(self._obj.index):
                msg = (
                    "Boolean Series index does not match DataFrame index; "
                    "reindex before calling select()"
                )
                raise ValueError(msg)
            out = self._obj.loc[arg]
        elif isinstance(arg, str):
            if on is None and self._obj.index.dtype.kind in ("i", "f"):
                warnings.warn(
                    "Index is numeric; select() with a string argument "
                    "may not match as expected",
                    UserWarning,
                    stacklevel=2,
                )
            target = self._obj.index if on is None else self._obj[on]
            mask = target.astype(str).str.contains(arg)
            out = self._obj.loc[mask]
        elif isinstance(arg, list):
            target = self._obj.index if on is None else self._obj[on]
            mask = target.isin(arg)
            out = self._obj.loc[mask]
        else:
            msg = f"arg must be str, list, or Series, got {type(arg).__name__}"
            raise TypeError(msg)
        out = out.copy()
        out.attrs["petro_units"] = self._units()
        return out

    def calc(
        self, new_col: str | dict[str, str], expr: str | None = None
    ) -> pd.DataFrame:
        """Add one or more columns computed from ``pandas.eval()``-style expressions.

        Args:
            new_col: Name of the column to add (overwrites if it already
                exists), or a ``{new_col: expr}`` dict to add several at
                once — evaluated in dict order, so a later expression may
                reference an earlier ``new_col`` in the same call.
            expr: A column name of the DataFrame, or an eval expression —
                see ``petropandas._calc.eval_expr`` for the full syntax
                (ion-notation names like ``"Fe{2+}"`` are auto-quoted;
                other special-character names need backtick-quoting;
                missing names default to 0 in multi-term expressions).
                Required when ``new_col`` is a single column name; must be
                omitted when ``new_col`` is a dict.

        Returns:
            Copy of the DataFrame with the new column(s) added.

        Raises:
            TypeError: If ``new_col`` is a dict and ``expr`` is also given
                (or vice versa), or if an expression doesn't evaluate to a
                ``pandas.Series``.
        """
        if isinstance(new_col, dict):
            if expr is not None:
                raise TypeError(
                    "calc() takes either (new_col, expr) or a single dict, not both"
                )
            mapping = new_col
        else:
            if expr is None:
                raise TypeError("calc() requires expr when new_col is a column name")
            mapping = {new_col: expr}
        result = self._obj.copy()
        for col, col_expr in mapping.items():
            result[col] = _calc.eval_expr(col_expr, result)
        result.attrs["petro_units"] = self._units()
        return result


# ---------------------------------------------------------------------------
# MineralAccessor — general tools + mineral calculations
# ---------------------------------------------------------------------------


@pd.api.extensions.register_dataframe_accessor("mineral")
class MineralAccessor(_CleaningAccessor):
    """Mineral recalculation of oxide analyses (``df.mineral``).

    Every method takes a [`Mineral`][petropandas._minerals.Mineral] instance
    (``Grt``, ``Cpx``, a THERMOCALC ``TC_g``, ...) that says how the analyses are
    normalised, how Fe³⁺ is estimated and how the sites are filled. All methods
    read one structural-formula calculation, see `formula`, so results are
    consistent with one another. The DataFrame should hold the analyses of *one*
    mineral in oxide wt% (or in moles when ``attrs["petro_units"] == "moles"``).

    Examples:
        >>> from petropandas import Grt
        >>> grt = df.oxides.select("Garnet", on="Mineral")
        >>> grt.mineral.apfu(Grt)             # atoms per formula unit
        >>> grt.mineral.end_members(Grt)      # mol% of Prp, Alm, Sps, Grs, ...
        >>> grt.mineral.stoichiometry_quality(Grt).min()
    """

    # -- helpers -------------------------------------------------------------

    def _oxide_cols(self) -> list[str]:
        return _core_oxide_cols(self._wt_obj())

    # -- identification ------------------------------------------------------

    def identify(
        self,
        candidates: Sequence[Mineral | str] | None = None,
        min_score: float = 0.5,
        details: bool = False,
    ) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
        """Identify the mineral of each analysis from its chemistry.

        Every candidate recalculates all analyses and scores them with
        [`Formula.match`][petropandas._formula.Formula.match]; the best score wins.
        It is a heuristic: a mineral that is not among the candidates is labelled
        as its closest relative unless the score falls below *min_score*.

        Args:
            candidates: ``Mineral`` instances or names/symbols known to
                [`mdb.find`][petropandas._minerals.MineralDatabase.find]. By default
                every mineral of ``mdb`` except the generic ``Fsp``. Narrow it down
                when the assemblage is known.
            min_score: Analyses whose best score is lower get no mineral (``NA``).
            details: Also return the scores of all candidates.

        Returns:
            Copy of the data with the columns ``mineral`` (symbol of the best
            candidate), ``mineral_score`` (its score, 0-1), ``mineral_alt``
            (runner-up, ``NA`` if nothing else fits at all) and ``mineral_margin``
            (best minus runner-up score; small values are ambiguous). With
            *details*, a tuple of that and a table of scores, one column per candidate.

        Raises:
            ValueError: If there is no candidate, or one is unknown or has no
                ``signature``.

        Examples:
            >>> df.mineral.identify()
            >>> df.mineral.identify(candidates=[Grt, Bt, "Pl"], min_score=0.7)
        """
        if candidates is None:
            minerals = [m for m in mdb.all() if m.abbreviation != "Fsp"]
        else:
            minerals = [mdb.find(c) if isinstance(c, str) else c for c in candidates]
        if not minerals:
            msg = "No candidate minerals to identify"
            raise ValueError(msg)
        unsigned = [m.abbreviation for m in minerals if not m.signature]
        if unsigned:
            msg = (
                f"Candidates without a signature: {', '.join(unsigned)}; "
                "set one with .variant(signature=...)"
            )
            raise ValueError(msg)

        data, units = self._wt_obj(), self._units()
        columns = {}
        with warnings.catch_warnings():
            # recalculating an analysis as the wrong mineral is expected to complain
            warnings.simplefilter("ignore")
            for m in minerals:
                columns[m.abbreviation] = m.formula(data, units).match()
        scores = pd.DataFrame(columns, index=data.index).fillna(0.0)

        values = scores.to_numpy()
        names = scores.columns.to_numpy()
        order = np.argsort(-values, axis=1, kind="stable")
        rows = np.arange(len(scores))
        best = values[rows, order[:, 0]]
        if len(minerals) > 1:
            second = values[rows, order[:, 1]]
            alt = np.where(second > 0, names[order[:, 1]], None)
        else:
            second = np.zeros(len(scores))
            alt = np.full(len(scores), None)

        result = self._raw.copy()
        result["mineral"] = pd.array(
            np.where((best >= min_score) & (best > 0), names[order[:, 0]], None),
            dtype="string",
        )
        result["mineral_score"] = best
        result["mineral_alt"] = pd.array(alt, dtype="string")
        result["mineral_margin"] = best - second
        return (result, scores) if details else result

    # -- mineral calculations ------------------------------------------------

    def formula(self, mineral: Mineral) -> Formula:
        """The structural `Formula` of the analyses for *mineral*, computed once.

        Holds the preprocessed oxides, the analytical total, the cations before
        (``ions_raw``) and after (``ions``) the Fe3+ split and the site
        allocation (``sites``); ``apfu``, ``end_members`` and the stoichiometry
        checks are all read from it. Keep the object when you need several
        results, so the calculation is not repeated.

        Args:
            mineral: Mineral instance defining normalisation, Fe3+ strategy and sites.

        Returns:
            [`Formula`][petropandas._formula.Formula] with one row per analysis.

        Examples:
            >>> f = grt.mineral.formula(Grt)
            >>> f.ions.head()           # cations after the Fe3+ split
            >>> f.end_members()
        """
        return mineral.formula(self._wt_obj(), self._units())

    def apfu(self, mineral: Mineral) -> pd.DataFrame:
        """Atoms per formula unit of a mineral, with Fe3+ split by the mineral's strategy.

        Args:
            mineral: Mineral instance, e.g. ``Grt``.

        Returns:
            DataFrame of ion columns (``Si{4+}``, ``Fe{2+}``, ``Fe{3+}``, ...), ordered by
            decreasing charge then increasing ionic radius. Only the cations that fit
            the mineral's ideal total are kept; use ``formula(mineral).ions`` for the
            full cation sum.
        """
        return mineral.formula(self._wt_obj(), self._units()).apfu()

    def site_allocations(self, mineral: Mineral) -> pd.DataFrame:
        """Allocate the cations of the formula to the crystallographic sites of a mineral.

        Args:
            mineral: Mineral instance whose ``site_definitions`` give the sites,
                their capacity and the filling priority.

        Returns:
            DataFrame with ``(site, ion)`` tuple columns, e.g. ``("Z", "Si{4+}")``,
            ``("X", "Fe{2+}")``. Cations that do not fit any site are left out.
        """
        return mineral.formula(self._wt_obj(), self._units()).site_allocations()

    def end_members(self, mineral: Mineral, **kwargs: object) -> pd.DataFrame:
        """End-member proportions of a mineral, in mol% summing to 100.

        Args:
            mineral: Mineral instance defining the end-members (``Grt``: Prp, Alm,
                Sps, Grs, Adr, Uvr; an hpxeos ``TC_*`` phase: its thermodynamic
                end-members).
            **kwargs: Forwarded to the mineral's own ``end_members`` method, e.g.
                ``order_parameters={"Q": 0.2}`` for hpxeos phases with order-disorder
                variables (not declared ones default to fully disordered, 0).

        Returns:
            DataFrame with one column per end-member. hpxeos phases may give
            negative proportions, as THERMOCALC does.

        Examples:
            >>> grt.mineral.end_members(Grt).round(1)
            >>> bt.mineral.end_members(TC_bi, order_parameters={"Q": 0.2})
        """
        return mineral.formula(self._wt_obj(), self._units()).end_members(**kwargs)

    def variables(self, phase: Phase) -> pd.DataFrame:
        """Compute an hpxeos Phase's site fractions and compositional variables.

        The site-fractions -> compositional-variables stages of the a-x
        pipeline, one step before ``end_members()``'s end-member
        polynomial evaluation: site occupancies (e.g. biotite's ``Fe``,
        ``Mg``, ``AlOct``) followed by the derived independent variables
        (x, y, z, m, Q, ...), in that column order. Useful for inspecting
        a phase's intermediate state (e.g. biotite's ``x = Fe/(Fe+Mg)``)
        directly. Any order-disorder variable (e.g. biotite's ``Q``)
        defaults to ``0.0`` (fully disordered) — call ``phase.variables(...)``
        directly to supply ``order_parameters``.

        Args:
            phase: An ``hpxeos.base.Phase`` instance (e.g. ``TC_bi``).

        Returns:
            DataFrame with the phase's site-fraction columns followed by
            its compositional-variable columns, one row per analysis.
        """
        raw = phase.formula(self._wt_obj(), self._units()).ions
        phase._validate_columns(raw)
        site_fractions = phase.site_fractions(raw)
        variables = phase.variables(site_fractions)
        return pd.concat([site_fractions, variables], axis=1)

    def check_stoichiometry(self, mineral: Mineral) -> pd.DataFrame:
        """Validate analysis against a mineral's ideal stoichiometry.

        Args:
            mineral: Mineral instance providing ideal ranges, sites, and
                valence-split configuration.

        Returns:
            DataFrame with the same index as the input, one column per
            criterion, values between 0 (impossible) and 1 (perfect fit).

        Columns in the returned DataFrame:

        * ``analytical_total`` — Oxide wt% sum vs mineral-specific ideal range; for
          halogen-bearing minerals (``Ap``, ``Bt``, ``Ms``, ``Amp``) F + Cl − O ≡ F,Cl is included.
        * ``cation_deviation`` — Total APFU vs ideal cation count (NaN if
          mineral does not define ``ideal_cations``).
        * ``charge_balance`` — Total positive charge vs expected from oxygen
          count (exponential decay).
        * ``fe3+_validity`` — Binary check that ``Fe{3+}`` and ``Fe{2+}`` are
          non-negative after valence splitting (NaN if no Fe split).
        * ``site_vacancies`` — Mean site occupancy fraction across all sites.
        * ``leftover_cations`` — Fraction of total APFU not assigned to any
          site.
        * ``tetrahedral_fill`` — T-site sum vs T-site capacity (NaN if no
          T-site defined).
        """
        return mineral.formula(self._wt_obj(), self._units()).check()

    def stoichiometry_quality(self, mineral: Mineral) -> pd.Series:
        """Overall stoichiometry quality score for a mineral, in [0, 1].

        Args:
            mineral: Mineral instance providing ideal ranges, sites, and
                valence-split configuration.

        Returns:
            Series with the same index as the input: the mean of the
            ``cation_deviation``, ``site_vacancies``, and
            ``leftover_cations`` scores from `check_stoichiometry`
            (each 0-1, so the mean is too).
        """
        return mineral.formula(self._wt_obj(), self._units()).quality()


# ---------------------------------------------------------------------------
# OxidesAccessor — callable, returns oxide wt% DataFrame
# ---------------------------------------------------------------------------


def _raw_parts(
    accessor: _CleaningAccessor, cols: list[str], scale: pd.Series | None
) -> tuple[pd.DataFrame | None, pd.Series | None]:
    """Raw cells of *cols* and their scale to the accessor's parts, if known."""
    if scale is None or any(c not in accessor._raw.columns for c in cols):
        return None, None
    return accessor._raw[cols], scale


@pd.api.extensions.register_dataframe_accessor("oxides")
class OxidesAccessor(_CodaMixin, _BaseAccessor):
    """Callable accessor (``df.oxides``).

    ``df.oxides()`` returns a copy of the DataFrame containing only
    recognised oxide columns, converted to wt% if necessary. The
    compositional-data methods (``clr()``, ``centre()``, ...) work on these
    oxide wt% values.
    """

    def _coda_parts(self, columns: Sequence[str] | None, units: object) -> _Parts:
        self._bulk_only(columns, units, "oxides")
        data = self()
        cols = list(data.columns)
        ones = pd.Series(1.0, index=cols)
        source = self._units()
        scale = (
            ones
            if source == "wt%"
            else _calc.molecular_weights(cols)
            if source == "moles"
            else None
        )
        raw, raw_scale = _raw_parts(self, cols, scale)
        return _Parts(data, ones, "wt%", data, raw, raw_scale)

    def __call__(self) -> pd.DataFrame:
        """Cleaned copy with only the recognised oxide columns, in wt%.

        Converts from the current unit (``attrs["petro_units"]``, wt% by default);
        columns recorded in ppm or ppb are scaled to wt%. Aliases are renamed
        (``FeOt`` to ``FeO``), missing values become 0 and negatives are clipped.

        Returns:
            DataFrame of oxide columns in wt%, with ``attrs["petro_units"] == "wt%"``.

        Raises:
            ValueError: If the data are element contents (``df.elements()``), which
                carry no oxygen.

        Examples:
            >>> df.oxides().sum(axis=1)     # analytical totals
            >>> df.oxides().moles().oxides()   # round-trip back to wt%
        """
        self._refuse_elements("oxides")
        src = self._wt_obj()
        result = _calc.convert(src, "wt%", from_unit=self._units())
        cols = _core_oxide_cols(result)
        return _attrs.carry(src, result[cols].copy(), units="wt%")

    def sorted(self) -> pd.DataFrame:
        """Return oxide wt% with columns in standard petrological order.

        Major oxides first (SiO2, TiO2, Al2O3, FeO, Fe2O3, MnO,
        MgO, CaO, Na2O, K2O, P2O5), then other oxides alphabetically,
        then volatiles (H2O, CO2, SO3).
        """
        out = self()
        out = out[_sort_oxide_columns(list(out.columns))]
        return out

    def split_valence(
        self,
        element: str,
        method: str,
        n_oxygens: float,
        ideal_cations: float,
    ) -> pd.DataFrame:
        """Split an element into low/high-charge oxide columns.

        Converts to APFU, applies the valence split, then converts
        back to oxide wt%.

        Args:
            element: Element symbol to split (e.g. ``"Fe"``).
            method: Splitting method (``"droop"`` or ``"schumacher"``).
            n_oxygens: Oxygen denominator for APFU normalisation.
            ideal_cations: Ideal cation total for APFU normalisation.

        Returns:
            DataFrame with split oxide columns (e.g. ``"FeO"``, ``"Fe2O3"``).
        """
        units = self._obj.attrs.get("petro_units", "wt%")
        apfu_df = _calc.convert(self._obj, "apfu", from_unit=units, n_oxygens=n_oxygens)
        result_apfu = _calc.split_valence(
            apfu_df,
            element=element,
            method=method,
            n_oxygens=n_oxygens,
            ideal_cations=ideal_cations,
        )
        total = self._obj.attrs.get("petro_total")
        if total is None:
            oxide_cols = _core_oxide_cols(self._obj)
            total = self._obj[oxide_cols].sum(axis=1) if oxide_cols else None
        result = _calc.from_apfu(result_apfu, n_oxygens=n_oxygens, total=total)
        cols = _core_oxide_cols(result)
        out = result[cols].copy()
        out.attrs["petro_units"] = "wt%"
        return out

    def oxidize(self, o_excess: float | pd.Series) -> pd.DataFrame:
        """Split total Fe into FeO and Fe2O3 based on excess oxygen.

        Converts to molar proportions, applies the THERMOCALC
        excess-oxygen split, then converts back to wt%.

        Args:
            o_excess: Mole percent of excess oxygen relative to total
                oxide moles.

        Returns:
            DataFrame with split oxide columns in wt%.
        """
        moles_df = _calc.convert(self(), "moles")
        result_moles = _calc.oxidize_moles(moles_df, o_excess)
        result = _calc.convert(result_moles, "wt%", from_unit="moles")
        result.attrs["petro_units"] = "wt%"
        return result

    def reduce(self) -> pd.DataFrame:
        """Merge Fe₂O₃ into FeO, converting to FeO equivalent.

        If no Fe₂O₃ column exists, returns a copy unchanged.

        Returns:
            DataFrame with all iron as FeO in wt%.
        """
        result = _calc.fe2o3_to_feo(self())
        result.attrs["petro_units"] = "wt%"
        return result

    def oxygen_equivalent(self) -> pd.Series:
        """Oxygen equivalent of F and Cl (O ≡ F,Cl) in wt%.

        Returns:
            Series ``0.421·F + 0.226·Cl`` per row, see
            the Theory page on formula recalculation.
        """
        result = _calc.oxygen_equivalent(self._wt_obj())
        result.name = "O=F,Cl"
        return result

    def total(self, correct_halogens: bool = True) -> pd.Series:
        """Analytical total of oxides, F and Cl.

        Args:
            correct_halogens: Subtract the oxygen equivalent of F and Cl
                (default), as microprobe totals are reported.

        Returns:
            Series of the total in wt% per row.
        """
        wt = self._wt_obj()
        cols = [*_core_oxide_cols(wt), *[c for c in ("F", "Cl") if c in wt.columns]]
        result = wt[cols].sum(axis=1)
        if correct_halogens:
            result = result - _calc.oxygen_equivalent(wt)
        result.name = "total"
        return result

    def apatite_correction(self) -> pd.DataFrame:
        """Remove CaO bound in apatite and zero P₂O₅.

        Uses true fluorapatite stoichiometry Ca₅(PO₄)₃F (Ca:P = 5:3).
        Useful before thermodynamic modelling where P-bearing phases
        are absent or inaccurate.

        Returns:
            Corrected copy with reduced CaO and P₂O₅ = 0.
        """
        result = _calc.apatite_correction(self())
        result.attrs["petro_units"] = "wt%"
        return result


# ---------------------------------------------------------------------------
# MolesAccessor — callable, returns molar-proportions DataFrame
# ---------------------------------------------------------------------------


@pd.api.extensions.register_dataframe_accessor("moles")
class MolesAccessor(_CodaMixin, _BaseAccessor):
    """Callable accessor (``df.moles``).

    ``df.moles()`` returns a copy with oxide columns as molar proportions.
    Auto-converts from the current ``petro_units`` (default: wt%). The
    compositional-data methods work on these moles (molar log-ratios).
    """

    def _coda_parts(self, columns: Sequence[str] | None, units: object) -> _Parts:
        self._bulk_only(columns, units, "moles")
        data = self()
        cols = list(data.columns)
        ones = pd.Series(1.0, index=cols)
        source = self._units()
        scale = (
            1.0 / _calc.molecular_weights(cols)
            if source == "wt%"
            else ones
            if source == "moles"
            else None
        )
        raw, raw_scale = _raw_parts(self, cols, scale)
        return _Parts(data, ones, "moles", data, raw, raw_scale)

    def __call__(self) -> pd.DataFrame:
        """Oxide columns as molar proportions (wt% divided by molecular weight).

        Auto-converts from the current unit, so ``df.cations(n_oxygens=12).moles()`` works.

        Returns:
            DataFrame of oxide columns in moles, with ``attrs["petro_units"] == "moles"``.
        """
        src = self._wt_obj()
        result = _calc.convert(src, "moles", from_unit=self._units())
        cols = _core_formula_cols(result)
        return _attrs.carry(src, result[cols].copy(), units="moles")


# ---------------------------------------------------------------------------
# CationsAccessor — callable, returns APFU DataFrame
# ---------------------------------------------------------------------------


@pd.api.extensions.register_dataframe_accessor("cations")
class CationsAccessor(_CodaMixin, _BaseAccessor):
    """Callable accessor (``df.cations``).

    ``df.cations(n_oxygens=N)`` or ``df.cations(n_cations=N)`` returns atoms
    per formula unit.  Auto-converts from the current ``petro_units``
    (default: wt%). The compositional-data methods work on APFU and need the
    data converted first: ``df.cations(n_oxygens=12).cations.clr()``.
    """

    def _coda_parts(self, columns: Sequence[str] | None, units: object) -> _Parts:
        self._bulk_only(columns, units, "cations")
        if self._units() != "apfu":
            msg = (
                "Compositional methods on df.cations need APFU data; convert "
                "first, e.g. df.cations(n_oxygens=12).cations.clr()"
            )
            raise ValueError(msg)
        cols = _core_formula_cols(self._obj)
        data = self._obj[cols].astype(float)
        ones = pd.Series(1.0, index=cols)
        raw, raw_scale = _raw_parts(self, cols, ones)
        return _Parts(data, ones, "apfu", self._obj, raw, raw_scale)

    def __call__(
        self,
        *,
        n_oxygens: float | None = None,
        n_cations: float | None = None,
    ) -> pd.DataFrame:
        """Convert to atoms per formula unit.

        Args:
            n_oxygens: Fixed oxygen denominator (e.g. 6 for pyroxene).
                Mutually exclusive with *n_cations*.
            n_cations: Fixed cation total (e.g. 4 for feldspar).
                Mutually exclusive with *n_oxygens*.

        Returns:
            DataFrame with ion-named columns (e.g. ``"Si{4+}"``, ``"Fe{2+}"``).
        """
        units = self._units()
        if units == "apfu":
            return self._obj
        self._refuse_elements("cations")
        src = self._drop_trace_columns(self._wt_obj())
        oxide_cols = _core_oxide_cols(src)
        total = src[oxide_cols].sum(axis=1) if oxide_cols else None
        result = _calc.convert(
            src,
            "apfu",
            from_unit=units,
            n_oxygens=n_oxygens,
            n_cations=n_cations,
        )
        # F, Cl and other non-oxide anions are not cations: they stay in
        # ``elements()`` and ``moles()`` but are dropped here.
        ions = {_calc._oxide_to_ion_col(c) for c in oxide_cols}
        result = result[[c for c in result.columns if c in ions]]
        _attrs.carry(src, result, units="apfu")
        result.attrs["petro_n_oxygens"] = n_oxygens
        result.attrs["petro_n_cations"] = n_cations
        result.attrs["petro_total"] = total
        return result

    def total_charge(self) -> pd.Series:
        """Total positive charge summed over ion-named columns.

        Operates on the data as-is in its current ``petro_units`` (no forced
        conversion) — call after ``df.cations(...)`` for a meaningful
        APFU-basis result, mirroring ``mean()``/``sum()``.

        Returns:
            Series of total positive charge per row (e.g. one ``Fe{2+}``
            atom contributes 2).
        """
        result = _calc.total_charge(self._obj)
        result.name = "total_charge"
        return result


# ---------------------------------------------------------------------------
# ElementsAccessor — element mass from oxides and element columns
# ---------------------------------------------------------------------------


@pd.api.extensions.register_dataframe_accessor("elements")
class ElementsAccessor(_BaseAccessor):
    """Callable accessor (``df.elements``): every analyte as its element.

    ``df.elements()`` returns the element content of each row: an oxide gives
    its cation element (K from K2O, Al from Al2O3; FeO and Fe2O3 add up to
    Fe), an element column (``Zr``, ``Rb_ppm``) is scaled from its unit. Use
    it on whole-rock reports that mix wt% oxides with ppm or ppb elements.

    Columns without a recorded unit follow the bulk-rock convention: oxides are
    wt%, single elements ppm (``C``, ``S``, ``F``, ``Cl``, ``H`` and ``N`` warn;
    record their unit with ``df.bulk.set_units``). Oxygen is lost on the way,
    so the result converts to moles (``df.elements().moles()``) but not to
    cations or oxides, which raise ``ValueError``.
    """

    def __call__(self, units: str = "wt%") -> pd.DataFrame:
        """Element contents in *units* (``"wt%"``, ``"ppm"``, ``"ppb"``, ...).

        When an element is given both as an oxide and as an element column
        (``K2O`` and ``K``), the oxide is used and the clash is listed in
        ``attrs["petro_dropped"]``.

        Returns:
            DataFrame of elements, with ``attrs["petro_part_units"]`` naming
            the unit of every column and ``attrs["petro_basis"] == "elements"``.
        """
        target = _units.canonical_unit(units)
        src = self._obj
        if self._units() != "wt%":
            src = _calc.convert(src, "wt%", from_unit=self._units())
        wt = _units.to_wt(src, infer=True)
        elements, dropped = _calc.to_elements(wt, is_element=_units._is_element)
        out = elements / _units.to_wt_factor(target)
        _attrs.carry(
            self._obj,
            out,
            units="wt%",
            drop=("petro_dl", "petro_methods"),
        )
        out.attrs["petro_part_units"] = dict.fromkeys(out.columns, target)
        out.attrs["petro_basis"] = "elements"
        if dropped:
            out.attrs["petro_dropped"] = dropped
        return out

    def select(self, elements: Sequence[str], units: str = "wt%") -> pd.DataFrame:
        """Only the given elements (missing ones are 0), in *units*."""
        out = self(units)
        sel = pd.DataFrame(
            {el: out[el] if el in out.columns else 0.0 for el in elements},
            index=out.index,
        )
        return _attrs.carry(out, sel)


# ---------------------------------------------------------------------------
# BulkAccessor — bulk rock geochemistry
# ---------------------------------------------------------------------------


@pd.api.extensions.register_dataframe_accessor("bulk")
class BulkAccessor(_CodaMixin, _BaseAccessor):
    """Bulk-rock geochemistry (``df.bulk``).

    ``df.bulk()`` returns a cleaned copy of the DataFrame in wt%.
    Provides normative mineralogy, alumina saturation, and oxide
    ratio calculations for whole-rock major-oxide data, mass balance, and
    compositional-data methods over parts in mixed units (wt% oxides, ppm or
    ppb elements; see `set_units`). Unit suffixes in headers (``"Rb_ppm"``,
    ``"Au [ppb]"``) are read on first access.
    """

    def _coda_parts(self, columns: Sequence[str] | None, units: object) -> _Parts:
        extra = list(columns or [])
        extra += [
            c for c in self._obj.attrs.get("petro_extra_parts", []) if c not in extra
        ]
        parts = _mt.part_columns(self._obj, extra)
        unit_map = _units.resolve_units(
            parts, units, self._obj.attrs.get("petro_part_units")
        )
        data = _numeric(self._obj[parts])
        ones = pd.Series(1.0, index=parts)
        raw, raw_scale = _raw_parts(self, parts, ones)
        return _Parts(
            data, _units.factors(unit_map), self._units(), self._obj, raw, raw_scale,
            part_units=unit_map,
        )  # fmt: skip

    def part_units(self, *, columns: Sequence[str] | None = None) -> pd.Series:
        """Unit of every part as `df.bulk` resolves it (see `set_units`)."""
        p = self._coda_parts(columns, None)
        return pd.Series(p.part_units, name="unit")

    def set_units(
        self,
        units: str | dict[str, str],
        *,
        columns: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        """Record the unit of some or all parts in ``attrs["petro_part_units"]``.

        Parts default to wt% for oxides and ppm for single elements;
        record anything else here, e.g. ``{"S": "wt%", "Au": "ppb"}``.
        Supported units: wt% (``%``), ppm (``mg/kg``, ``µg/g``, ``g/t``),
        ppb (``ng/g``), ppt and mass fraction.

        Args:
            units: One unit for every part, or a mapping part -> unit.
            columns: Extra non-formula parts, e.g. ``["LOI"]``.

        Returns:
            A copy of the cleaned data carrying the units.
        """
        parts = _mt.part_columns(self._obj, columns)
        stored = self._obj.attrs.get("petro_part_units")
        resolved = _units.resolve_units(parts, units, stored)
        given = parts if isinstance(units, str) else list(units)
        out = self._obj.copy()
        out.attrs["petro_part_units"] = {
            **dict(stored or {}),
            **{c: resolved[c] for c in given},
        }
        out.attrs.setdefault("petro_units", self._units())
        return out

    def to_units(
        self,
        units: str | dict[str, str] = "wt%",
        *,
        columns: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        """Convert parts to other units, e.g. everything to wt% or to ppm.

        Args:
            units: Target unit for every part, or a mapping part -> unit for
                some parts (the others keep their units).
            columns: Extra non-formula parts, e.g. ``["LOI"]``.
        """
        p = self._coda_parts(columns, None)
        assert p.part_units is not None
        target = _units.resolve_units(p.names, units, p.part_units)
        if not isinstance(units, str):
            target = {**p.part_units, **target}
        factor = _units.factors(p.part_units) / _units.factors(target)
        out = self._with_parts(p, _units.scale(p.data, factor), [])
        stored_dl = out.attrs.get("petro_dl")
        if stored_dl:
            out.attrs["petro_dl"] = {
                c: v * float(factor.get(c, 1.0)) for c, v in stored_dl.items()
            }
        p.part_units = target
        return p.tag(out)

    def use_method(
        self, method: str, *, analytes: Sequence[str] | None = None
    ) -> pd.DataFrame:
        """Take analytes from another analytical method of a lab report.

        Lab-report readers (`petropandas.io`) suffix every column of a
        secondary package with its method (``Ni_AQ200``, ``Au_AQ200``), which
        keeps those columns out of the composition. This promotes the
        *method*'s columns to the plain names: a plain column already there
        is renamed with its own method suffix (``Ni`` -> ``Ni_LF200``), so
        nothing is lost and ``use_method("LF200")`` switches such pairs back
        (a column the other method does not report, e.g. ``Au``, keeps its
        plain name; use ``analytes=`` to promote only some). Units,
        detection limits and methods in ``attrs`` follow their columns, and
        ``"<dl"`` cells are kept.

        Args:
            method: Method code as in ``attrs["petro_methods"]``, e.g.
                ``"AQ200"`` or ``"TD-MS"``.
            analytes: Switch only these analytes (plain names such as
                ``["Ni"]``); all columns of *method* by default.

        Returns:
            A copy with the columns renamed.

        Raises:
            ValueError: If the data carry no ``petro_methods``, *method* is not
                among them, or an analyte is not available from *method*.
        """
        df = self._raw
        methods = df.attrs.get("petro_methods")
        if not methods:
            msg = (
                "use_method() needs attrs['petro_methods'] (column -> method), "
                "as set by the petropandas.io readers"
            )
            raise ValueError(msg)
        available = sorted(set(methods.values()))
        if method not in available:
            msg = f"Method {method!r} not in the data; available: {available}"
            raise ValueError(msg)
        suffix = f"_{method}"
        offered = {
            col.removesuffix(suffix): col
            for col in df.columns
            if methods.get(col) == method and str(col).endswith(suffix)
        }
        if analytes is not None:
            unknown = [a for a in analytes if a not in offered]
            if unknown:
                msg = (
                    f"Analytes {unknown} are not available from {method!r} as "
                    f"suffixed columns; it offers {sorted(offered)}"
                )
                raise ValueError(msg)
            offered = {a: offered[a] for a in analytes}
        rename: dict[str, str] = {}
        for name, col in offered.items():
            if name in df.columns:
                other = methods.get(name)
                if not other:
                    msg = f"Column {name!r} has no recorded method to rename it by"
                    raise ValueError(msg)
                displaced = f"{name}_{other}"
                if displaced in df.columns and displaced not in offered.values():
                    msg = f"Cannot rename {name!r} to {displaced!r}: column exists"
                    raise ValueError(msg)
                rename[name] = displaced
            rename[col] = name
        out = df.rename(columns=rename)
        for key in _units.PER_COLUMN_ATTRS:
            stored = df.attrs.get(key)
            if stored:
                out.attrs[key] = {rename.get(k, k): v for k, v in stored.items()}
        return out

    def __call__(self) -> pd.DataFrame:
        """Cleaned copy with only the oxide and element columns, in wt%.

        Columns in ppm or ppb are scaled to wt%; bare element columns are read
        as ppm, unlike in the other accessors.

        Returns:
            DataFrame in wt%.
        """
        src = self._obj
        if self._units() != "wt%":
            src = _calc.convert(src, "wt%", from_unit=self._units())
        wt = _units.to_wt(src[_core_formula_cols(src)], infer=True)
        wt.attrs["petro_units"] = "wt%"
        return wt

    def fractionate(
        self,
        profile: pd.DataFrame,
        fraction: str | float | Sequence[float],
        *,
        mineral: Mineral | None = None,
        order: str = "core-to-rim",
        n_grid: int = 200,
    ) -> pd.DataFrame:
        """Subtract a fractionating mineral from the bulk composition.

        The mineral's own composition is zoned, so its contribution is the
        volume-weighted average across a spherical grain, obtained by
        integrating a radial EPMA profile with spherical-shell weighting
        (see `references/api_reference.md` /
        `petropandas._calc.integrate_radial_profile`). That single
        integrated composition is then removed from each row of the bulk
        composition via a molar (cation-mole) mass balance, and the result
        is renormalised to each row's original oxide total.

        Args:
            profile: DataFrame of oxide wt% analyses along one radial
                traverse through the mineral grain, indexed by relative
                position along the traverse (any monotonic numeric
                coordinate — only relative ordering/spacing matters).
            fraction: Molar fraction of mineral to remove from each bulk
                row. Either a column name in this DataFrame, a single
                float applied to every row, or an array-like of numbers
                (list, `numpy.ndarray`, `pandas.Series`) with one fraction
                per row, matched positionally.
            mineral: When *None* (default), *fraction* is a plain
                system-oxide (cation-mole) fraction. When a `Mineral`
                instance is given (e.g. `Grt`), *fraction* is instead a
                fraction of that mineral's formula units, scaled via its
                `ideal_cations` (total cations per formula unit) onto the
                same cation-mole basis.
            order: Orientation of *profile*'s rows: ``"core-to-rim"``
                (default), ``"rim-to-core"``, or ``"rim-core-rim"`` (a full
                traverse through the grain, split at its midpoint into two
                core-to-rim halves that are integrated separately and
                averaged).
            n_grid: Number of evenly spaced grid points used for the
                monotone-cubic-spline resampling of *profile* before
                integration.

        Returns:
            New bulk-rock oxide wt% DataFrame, tagged ``"wt%"``, with the
            same index as this accessor's data and each row renormalised to
            its original oxide total.

        Raises:
            ValueError: If *fraction* names a missing column, an array-like
                *fraction* has a different length than the number of bulk
                rows, or *mineral* is given but doesn't define
                `ideal_cations`.
        """
        if isinstance(fraction, str):
            if fraction not in self._obj.columns:
                msg = f"Fraction column {fraction!r} not found in DataFrame"
                raise ValueError(msg)
            fraction_series = self._obj[fraction]
        elif isinstance(fraction, (int, float)):
            fraction_series = pd.Series(
                float(fraction), index=self._obj.index, dtype=float
            )
        else:
            fraction = list(fraction)
            if len(fraction) != len(self._obj):
                msg = (
                    f"fraction length ({len(fraction)}) does not match "
                    f"number of rows ({len(self._obj)})"
                )
                raise ValueError(msg)
            fraction_series = pd.Series(fraction, index=self._obj.index, dtype=float)

        ideal_cations = None
        if mineral is not None:
            ideal_cations = mineral.ideal_cations
            if ideal_cations is None:
                msg = (
                    f"{type(mineral).__name__} does not define ideal_cations, "
                    "required to scale a formula-unit fraction"
                )
                raise ValueError(msg)

        profile_clean = (
            _clean_df(profile) if _needs_cleanup(profile) else profile.copy()
        )
        mineral_wt = _calc.integrate_radial_profile(
            profile_clean, order=order, n_grid=n_grid
        )

        bulk_wt = _calc.convert(self._obj, "wt%", from_unit=self._units())
        result = _calc.fractionate(
            bulk_wt, mineral_wt, fraction_series, ideal_cations=ideal_cations
        )
        result.attrs["petro_units"] = "wt%"
        return result

    def melt_components(self) -> pd.DataFrame:
        """Cation fractions and cation ratio ``M`` of a melt (or glass, or whole rock taken as melt).

        The molar cation fractions of Si, Ti, Al, Fe (total), Mg, Ca, Na and K, renormalised to a sum
        of one, plus ``M`` = (Na + K + 2 Ca)/(Al Si) of Watson and Harrison (1983) and
        ``Mg#`` = Mg/(Mg + Fe). Other oxides are not part of the sum.

        Returns:
            DataFrame with ``Si{4+}``, ..., ``K{+}``, ``M`` and ``Mg#``, indexed like the input.
        """
        return _calc.melt_components(self())

    def cipw(
        self,
        *,
        fe_adjust: Literal["auto", "middlemost", "lemaitre", "ratio", "none"] = "auto",
        rock: str | Sequence[str] = "volcanic",
        fe_ratio: float | Sequence[float] | None = None,
        normalize: bool = True,
        carbonate: str | Sequence[str] = "calcite",
        minor: bool = True,
        group: bool = False,
        details: bool = False,
    ) -> pd.DataFrame:
        """CIPW norm: the Standard Igneous Norm of Verma et al. (2003).

        Oxides in wt% (SiO₂ to P₂O₅; absent ones count as zero) are recalculated to 100 wt%
        anhydrous, the iron is partitioned between FeO and Fe₂O₃ if asked, and the norm is
        allocated in the sequence of the Standard Igneous Norm with molecular weights corrected
        for the merged minor oxides, so that the minerals add up to the adjusted analysis
        (``details=True`` shows the ``Closure``). See the theory page for the equations.
        Minerals are named by their IMA symbols; ``Ns`` and ``Ks`` (Na₂SiO₃, K₂SiO₃) are norm
        components without an IMA symbol. Hypersthene is reported as ``En`` + ``Fs`` (or
        ``Opx`` with ``group=True``).

        Args:
            fe_adjust: Iron oxidation. ``"auto"`` keeps FeO and Fe₂O₃ where both are measured
                and partitions the total iron of the other rows with Middlemost (1989);
                ``"middlemost"``, ``"lemaitre"`` (Le Maitre, 1976) and ``"ratio"`` (a fixed
                *fe_ratio*) partition every row; ``"none"`` uses the analysis as it is.
            rock: ``"volcanic"`` or ``"plutonic"``, a single value or one per row (a column of
                the frame by name), for ``fe_adjust="lemaitre"``.
            fe_ratio: Fe₂O₃/FeO by mass for ``fe_adjust="ratio"``, a number or one per row.
            normalize: Recalculate to 100 wt% before the norm.
            carbonate: ``"calcite"`` (CO₂ as CaCO₃), ``"natrite"`` (Na₂CO₃ first, then calcite)
                or ``"free"`` (CO₂ is left out of the minerals); a single value or one per row
                (a column name).
            minor: Include CO₂, SO₃, F, Cl, S and the trace elements Zr, Ba, Sr, Rb, Cs, Li, Ni,
                Co, Cr and V (Option B of Verma et al.; ppm columns are scaled). ``False``
                uses the major oxides only (Option A). F, Cl and S count as wt% unless a unit
                is recorded.
            group: Report ``Cpx`` (Di + Hd), ``Opx`` (En + Fs) and ``Ol`` (Fo + Fa).
            details: Add ``Fe_ratio``, the free components (``Free_P2O5`` ...), ``Free_O`` (the
                oxygen displaced by F, Cl and S), ``DefSiO2`` (silica deficiency left after all
                undersaturated minerals), ``Sum_adj`` and ``Closure``.

        Returns:
            DataFrame in wt% indexed like the input, one column per norm mineral that occurs
            plus ``Total``. Rows without SiO₂ are NaN; no row is dropped.

        Examples:
            >>> from petropandas.data import cipw_almishwat2015 as df
            >>> norm = df.bulk.cipw(fe_adjust="none")
            >>> {"Qz", "Or", "Ab", "An", "Total"} <= set(norm.columns)
            True
        """
        plain = self._wt_obj() if self._units() == "wt%" else self()
        stored = _units.stored_units(self._obj)
        el = [e for e in _cipw.TRACES if e in plain.columns]
        trace = plain[el].copy()
        for e in el:  # a bare element is ppm; one with a recorded unit is already wt%
            if e not in stored:
                trace[e] = trace[e] * _units.to_wt_factor(_units.infer_unit(e))

        def per_row(value):
            if isinstance(value, str) and value in plain.columns:
                return plain[value].to_numpy()
            return value

        res = _cipw.cipw_norm(
            _cipw.collect_inputs(plain, trace, minor=minor),
            fe_adjust=fe_adjust,
            rock=per_row(rock),
            fe_ratio=fe_ratio,
            normalize=normalize,
            carbonate=per_row(carbonate),
            group=group,
            details=details,
        )
        res.attrs["petro_norm"] = "CIPW (Verma et al., 2003)"
        res.attrs["petro_non_ima"] = list(_cipw.NON_IMA)
        return _attrs.carry(plain, res, units="wt%")

    def alumina_saturation(self, classify: bool = False) -> pd.DataFrame:
        """Compute alumina saturation indices (A/NK, A/CNK).

        Molar ratios based on bulk oxide wt%.

        Args:
            classify: If True, add a ``"shand_class"`` column with
                ``"peraluminous"``, ``"metaluminous"``, or
                ``"peralkaline"``.

        Returns:
            DataFrame with ``A/NK`` and ``A/CNK`` columns.
        """
        result = _calc.alumina_saturation(self._obj)
        if classify:
            a_cnk = result["A/CNK"]
            a_nk = result["A/NK"]
            classes = pd.Series("metaluminous", index=result.index)
            classes[a_cnk >= 1.0] = "peraluminous"
            classes[a_nk < 1.0] = "peralkaline"
            result["shand_class"] = classes
        return result

    def anhydrous(self, to: float = 100.0) -> pd.DataFrame:
        """Drop LOI, H₂O, CO₂, S, F and Cl and renormalise to *to* wt%.

        The usual basis for CIPW norms, TAS and Harker diagrams.

        Args:
            to: Target row sum (default 100).

        Returns:
            Anhydrous oxide wt%.
        """
        result = _calc.anhydrous(self._wt_obj(), to=to)
        result.attrs["petro_units"] = "wt%"
        return result

    def loi_corrected(self) -> pd.Series:
        """LOI plus the oxygen gained by FeO oxidising on ignition (≈ 0.111·FeO).

        Valid for titrated FeO only. Never add LOI to H₂O, CO₂, F or Cl: LOI
        already contains a variable part of them.

        Returns:
            Series of the corrected LOI in wt%.
        """
        result = _calc.loi_corrected(self._wt_obj())
        result.name = "LOI_corrected"
        return result

    def oxide_ratios(self) -> pd.DataFrame:
        """Compute common bulk-rock oxide ratios.

        Returns a DataFrame with derived ratios including Mg#, FeOT,
        total alkalis, and K/Na.  Only ratios whose required oxides
        are all present are computed; missing ratios become NaN.

        Returns:
            DataFrame with ratio columns.
        """
        return _calc.oxide_ratios(self())

    # ------------------------------------------------------------------
    # Mass transfer: isocon (Grant 1986) and Gresens (1967)
    # ------------------------------------------------------------------

    def isocon(
        self,
        ref: Hashable | pd.Series | pd.DataFrame,
        *,
        frame: Literal["mass", "volume", "immobile", "slope"],
        immobile: Sequence[str] | None = None,
        slope: float | None = None,
        fit: Literal["lsq", "sum"] = "lsq",
        density: str | float | None = None,
        ref_density: str | float | None = None,
        columns: Sequence[str] | None = None,
        units: str | dict[str, str] | None = None,
    ) -> _mt.IsoconResult:
        """Isocon mass balance of each row against a reference (Grant 1986).

        Every row of the DataFrame is an altered sample (C^A); *ref* is the
        original rock (C^O). Notation is Grant's throughout: ``O`` original,
        ``A`` altered. With wt% inputs, ``dC`` is in g per 100 g of
        protolith; ppm columns stay in ppm.

        Args:
            ref: The original rock: a row label of this DataFrame (that row
                is then excluded from the altered samples), a Series, or a
                DataFrame. A multi-row DataFrame (a suite) is averaged with
                the compositional centre (Aitchison mean, Ague & van Haren
                1996), closed to 100 with ppm parts scaled to wt%.
            frame: Reference frame, required (no default — a mass-transfer
                number is meaningless without one):

                - ``"mass"``: constant mass, slope 1.
                - ``"volume"``: constant volume, slope rho^O/rho^A; needs
                  both densities.
                - ``"immobile"``: slope from the *immobile* components.
                - ``"slope"``: a slope given by *slope*.
            immobile: Components assumed immobile (``frame="immobile"``).
            slope: Isocon slope M^O/M^A (``frame="slope"``).
            fit: How several immobile components give one slope: ``"lsq"``
                (least squares through the origin — dominated by the largest
                concentrations, so mixing ppm and wt% weights the ppm
                columns heavily) or ``"sum"`` (ratio of summed
                concentrations, Ague & van Haren 1996).
            density: Altered-rock density: a column name or a float. Needed
                for volume change.
            ref_density: Original-rock density: a float, or a column name
                read from the *ref* row/Series/suite (suite: mean). Defaults
                to *density* when that is a column name.
            columns: Extra non-formula columns to include as components,
                e.g. ``["LOI"]``. Formula columns are always included.
            units: Units of the parts, as in `closure`; used to average a
                reference suite. ``dC`` is always in each part's own unit.

        Returns:
            `IsoconResult` with slope, ``dC``, ``rel``, mass and volume
            change; ``.summary()``, ``.plot()`` and ``.barplot()``.

        Raises:
            ValueError: On an unknown frame, a frame lacking its required
                argument, or a reference that cannot be resolved.
        """
        return _mt.isocon(
            self._obj,
            ref,
            frame=frame,
            immobile=immobile,
            slope=slope,
            fit=fit,
            density=density,
            ref_density=ref_density,
            columns=columns,
            units=units,
        )

    def gresens(
        self,
        ref: Hashable | pd.Series | pd.DataFrame,
        *,
        density: str | float,
        ref_density: str | float | None = None,
        columns: Sequence[str] | None = None,
        units: str | dict[str, str] | None = None,
    ) -> _mt.GresensResult:
        """Gresens (1967) composition-volume analysis against a reference.

        Every row is an altered sample. The result gives each component's
        gain/loss as a function of the volume factor f_v = V^A/V^O
        (``.x(fv)``), the f_v at which each component is immobile
        (``fv_at_zero``), and Leitch & Day (1990) log volume factors
        (``.log_fv(immobile)``).

        Args:
            ref: Original rock, as in `isocon`.
            density: Altered-rock density: a column name or a float. Use
                ``1.0`` for both densities to work with mass only, as
                Potdevin (1993) does.
            ref_density: Original-rock density, as in `isocon`.
            columns: Extra non-formula columns, as in `isocon`.
            units: Units of the parts, as in `isocon`.

        Returns:
            `GresensResult`, with ``.plot()`` for the composition-volume
            diagram.
        """
        return _mt.gresens(
            self._obj,
            ref,
            density=density,
            ref_density=ref_density,
            columns=columns,
            units=units,
        )

    # ------------------------------------------------------------------
    # Thermodynamic software bulk formatting
    # ------------------------------------------------------------------

    def _thermo_bulk_prep(
        self,
        system_cols: list[str],
        *,
        oxygen_key: str = "O",
        oxygen_mult: float = 1.0,
        use_molprop: bool = True,
        oxygen: float = 0.01,
        H2O: float = -1.0,
    ) -> pd.DataFrame:
        """Prepare bulk composition for thermodynamic software output.

        Reduces Fe₂O₃ → FeO, applies apatite correction, handles
        optional H₂O, converts to molar proportions (or wt%), and
        scales so the oxide total leaves room for the oxygen column.

        Args:
            system_cols: Ordered list of component names for the target
                software system.
            oxygen_key: Column label for the ferric-oxygen component
                (``"O"`` or ``"O2"``).
            oxygen_mult: Multiplier on the oxygen value (1 for O, 0.5 for O₂).
            use_molprop: When True convert to molar proportions before
                scaling; otherwise scale wt% directly.
            oxygen: Moles of ferric oxygen to add (default 0.01).
            H2O: Water content.  ``-1`` (default) computes the deficit
                as ``max(0, 100 − total)``.  A positive value is treated
                as the target H₂O wt% of the final bulk.

        Returns:
            DataFrame with columns in *system_cols* order.
        """
        # oxides in wt%: trace elements must count neither as wt% nor in the H₂O deficit
        src = self._obj
        if self._units() != "wt%":
            src = _calc.convert(src, "wt%", from_unit=self._units())
        oxides = src[[c for c in _core_formula_cols(src) if _core_is_oxide(c)]]
        work = _calc.apatite_correction(_calc.fe2o3_to_feo(_units.to_wt(oxides)))

        # ---- H₂O handling --------------------------------------------------
        if "H2O" in system_cols and "H2O" not in work.columns:
            total = work.sum(axis=1)
            if H2O == -1:
                h2o = (100.0 - total).clip(lower=0.0)
            else:
                h2o = H2O * total / (100.0 - H2O)
            work["H2O"] = h2o

        # ---- select available columns --------------------------------------
        use = work.columns.intersection(system_cols)
        work = work[list(use)]

        # ---- convert to moles / scale to target ----------------------------
        target = 100.0 - (oxygen * oxygen_mult if oxygen_key in system_cols else 0.0)
        if use_molprop:
            work = _calc.to_moles(work)
        work = work.div(work.sum(axis=1), axis=0) * target

        # ---- oxygen column -------------------------------------------------
        if oxygen_key in system_cols:
            work[oxygen_key] = oxygen * oxygen_mult

        return _reframe_columns(work, system_cols)

    # -- THERMOCALC ----------------------------------------------------------

    def TCbulk(
        self,
        *,
        system: str | None = None,
        oxygen: float | None = None,
        H2O: float | None = None,
        dataframe: bool = False,
    ) -> pd.DataFrame | None:
        """Print oxides formatted as a THERMOCALC bulk script.

        CaO is corrected for apatite (P₂O₅-bound Ca removed, P₂O₅ zeroed).
        Fe₂O₃ is reduced to FeO before formatting.

        Args:
            system: Thermodynamic system.  One of ``"MnNCKFMASHTO"``,
                ``"NCKFMASHTO"``, ``"KFMASH"``, ``"NCKFMASHTOCr"``,
                ``"NCKFMASTOCr"``.  Default ``"MnNCKFMASHTO"``.
            oxygen: Moles of ferric oxygen (default 0.01).
            H2O: Water wt%.  ``-1`` (default) auto-calculates as the
                deficit from 100 wt%.
            dataframe: When True return a DataFrame instead of printing.

        Returns:
            DataFrame when *dataframe* is True, otherwise None (printed).
        """
        system = ppconfig.default_system if system is None else system
        oxygen = ppconfig.default_oxygen if oxygen is None else oxygen
        H2O = ppconfig.default_H2O if H2O is None else H2O
        if system not in _TC_SYSTEMS:
            msg = f"Invalid system: {system!r} (choose from {sorted(_TC_SYSTEMS)})"
            raise ValueError(msg)

        cols = _TC_SYSTEMS[system]
        df = self._thermo_bulk_prep(
            cols,
            oxygen_key="O",
            oxygen_mult=1,
            use_molprop=True,
            oxygen=oxygen,
            H2O=H2O,
        )

        if dataframe:
            return df

        header = "bulk" + "".join(f"{lbl:>7}" for lbl in cols)
        print(header)
        for ix, row in df.iterrows():
            print("bulk" + "".join(f" {v:6.3f}" for v in row.values) + f"  % {ix}")
        return None

    # -- PerpleX -------------------------------------------------------------

    def Perplexbulk(
        self,
        *,
        system: str | None = None,
        oxygen: float | None = None,
        H2O: float | None = None,
        dataframe: bool = False,
    ) -> pd.DataFrame | None:
        """Print oxides formatted as a PerpleX thermodynamic component list.

        CaO is corrected for apatite (P₂O₅-bound Ca removed, P₂O₅ zeroed).
        Fe₂O₃ is reduced to FeO before formatting.

        Args:
            system: Thermodynamic system.  One of ``"MnNCKFMASHTO"``,
                ``"NCKFMASHTO"``, ``"KFMASH"``, ``"NCKFMASHTOCr"``,
                ``"NCKFMASTOCr"``.  Default ``"MnNCKFMASHTO"``.
            oxygen: Moles of ferric oxygen atoms, as in [`TCbulk`][petropandas._accessors.BulkAccessor.TCbulk]
                (default 0.01, written as O₂ = 0.005).
            H2O: Water wt%.  ``-1`` (default) auto-calculates as the
                deficit from 100 wt%.
            dataframe: When True return a DataFrame instead of printing.

        Returns:
            DataFrame when *dataframe* is True, otherwise None (printed).
        """
        system = ppconfig.default_system if system is None else system
        oxygen = ppconfig.default_oxygen if oxygen is None else oxygen
        H2O = ppconfig.default_H2O if H2O is None else H2O
        if system not in _PERPLEX_SYSTEMS:
            msg = f"Invalid system: {system!r} (choose from {sorted(_PERPLEX_SYSTEMS)})"
            raise ValueError(msg)

        cols = _PERPLEX_SYSTEMS[system]
        df = self._thermo_bulk_prep(
            cols,
            oxygen_key="O2",
            oxygen_mult=0.5,
            use_molprop=True,
            oxygen=oxygen,
            H2O=H2O,
        )

        if dataframe:
            return df

        print("begin thermodynamic component list")
        for ox, val in df.iloc[0].items():
            print(f"{ox:6s}1 {val:8.5f}      0.00000      0.00000     molar amount")
        print("end thermodynamic component list")
        return None

    # -- MAGEMin -------------------------------------------------------------

    def MAGEMin(
        self,
        *,
        db: str | None = None,
        sys_in: str | None = None,
        oxygen: float | None = None,
        H2O: float | None = None,
        title: str | None = None,
        comment: str = "petropandas",
        dataframe: bool = False,
    ) -> pd.DataFrame | None:
        """Print oxides formatted as a MAGEMin bulk input file.

        CaO is corrected for apatite (P₂O₅-bound Ca removed, P₂O₅ zeroed).
        Fe₂O₃ is reduced to FeO before formatting.

        Args:
            db: MAGEMin database — ``"ig"`` (igneous), ``"igd"`` (igneous
                dry), ``"igad"`` (igneous alkaline dry), ``"mp"``
                (metapelite), ``"mb"`` (metabasite), ``"um"`` (ultramafic),
                ``"ume"`` (ultramafic ext.), ``"mpe"`` (metapelite ext.),
                ``"mbe"`` (metabasite ext.), ``"mtl"`` (mantle), ``"all"``
                (union of the above), ``"sb11"``/``"sb21"``/``"sb24"``
                (Stixrude & Lithgow-Bertelloni). ``sb24`` has no ``FeO``:
                total iron is given as ``Fe``, and ``O`` is the oxygen bound
                to it (total FeO plus *oxygen*). Default ``"mp"``.
            sys_in: Unit system — ``"mol"`` (molar proportions, default)
                or ``"wt"`` (weight percent).
            oxygen: Moles of ferric oxygen (default 0.01).
            H2O: Water wt%.  ``-1`` (default) auto-calculates as the
                deficit from 100 wt%.
            title: Title string.  Defaults to the DataFrame index label.
            comment: Comment string (default ``"petropandas"``).
            dataframe: When True return a DataFrame instead of printing.

        Returns:
            DataFrame when *dataframe* is True, otherwise None (printed).
        """
        db = ppconfig.default_db if db is None else db
        sys_in = ppconfig.default_sys_in if sys_in is None else sys_in
        oxygen = ppconfig.default_oxygen if oxygen is None else oxygen
        H2O = ppconfig.default_H2O if H2O is None else H2O
        if db not in _MAGEMIN_SYSTEMS:
            msg = f"Invalid database: {db!r} (choose from {sorted(_MAGEMIN_SYSTEMS)})"
            raise ValueError(msg)

        cols = _MAGEMIN_SYSTEMS[db]
        split_fe = db == "sb24"
        df = self._thermo_bulk_prep(
            ["FeO" if c == "Fe" else c for c in cols] if split_fe else cols,
            oxygen_key="O",
            oxygen_mult=1,
            use_molprop=(sys_in == "mol"),
            oxygen=oxygen,
            H2O=H2O,
        )

        if split_fe:
            # FeO -> Fe + O, by moles or by mass depending on the unit system
            feo = df["FeO"]
            fe = feo if sys_in == "mol" else feo * (MW("Fe") / MW("FeO"))
            df["Fe"] = fe
            df["O"] += feo if sys_in == "mol" else feo - fe
            df = df[cols]
            df = df.div(df.sum(axis=1), axis=0) * 100.0

        if dataframe:
            return df

        print("# HEADER")
        print("title; comments; db; sysUnit; oxide; frac; frac2")
        print("# BULK-ROCK COMPOSITION")
        for ix, row in df.iterrows():
            oxides = ", ".join(row.keys())
            values = ", ".join(f"{v:.4f}" for v in row.values)
            lbl = title if title is not None else ix
            print(f"{lbl};{comment};{db};{sys_in};[{oxides}];[{values}];")
        return None
