"""Compositional data analysis shared by the composition accessors.

`_CodaMixin` implements closure, perturbation, log-ratio transforms, centre,
variation matrix, total variance, amalgamation and zero/BDL replacement once.
Each accessor that mixes it in supplies a single hook, ``_coda_parts()``,
saying *which columns are the parts and in which unit*:

- ``df.oxides``: oxide wt%;
- ``df.moles``: oxide moles (molar log-ratios);
- ``df.cations``: atoms per formula unit (after ``df.cations(n_oxygens=...)``);
- ``df.bulk``: mixed wt% / ppm / ppb parts, scaled to wt% by the unit
  registry in `petropandas._units`.

A change of representation (wt% -> moles, ppm -> wt%) is a perturbation, so
distances, the variation matrix and the total variance are the same in every
accessor, while closed values, centres and clr/alr/ilr coordinates differ.
The array math lives in `petropandas._masstransfer`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

from petropandas import _censored, _units
from petropandas import _masstransfer as _mt

Missing = Literal["raise", "drop_rows"]
ZeroMissing = Literal["raise", "drop_rows", "impute"]
Units = str | Mapping[str, str] | None


@dataclass
class _Parts:
    """The parts of a composition as one accessor represents them.

    Attributes:
        data: Numeric parts in the accessor's representation.
        fac: Per-part multipliers from *data* to one additive unit (the
            unit closures and imputation work in).
        unit: ``petro_units`` tag of compositional results.
        template: Frame whose part columns are replaced by
            `replace_zeros`/`amalgamate`/`subcomposition` (keeps other
            columns such as group labels and densities).
        raw: Uncleaned cells of the parts (strings, NaN, negatives), or
            ``None`` when the raw input cannot be mapped linearly to *data*.
        raw_scale: Per-part multipliers from *raw* to *data*.
        part_units: Unit of each part (``df.bulk`` only).
    """

    data: pd.DataFrame
    fac: pd.Series
    unit: str
    template: pd.DataFrame
    raw: pd.DataFrame | None = None
    raw_scale: pd.Series | None = None
    part_units: dict[str, str] | None = None

    @property
    def names(self) -> list[str]:
        return list(self.data.columns)

    @property
    def common(self) -> pd.DataFrame:
        return _units.scale(self.data, self.fac)

    def to_data(self, common: Any) -> Any:
        return _units.scale(common, self.fac, inverse=True)

    def tag(self, df: Any, unit: str | None = None) -> Any:
        df.attrs["petro_units"] = unit or self.unit
        if self.part_units is not None and unit is None:
            df.attrs["petro_part_units"] = {
                c: u for c, u in self.part_units.items() if c in _labels(df)
            }
        if unit is None:
            labels = set(_labels(df))
            for key in ("petro_dl", "petro_methods"):
                if key in df.attrs:
                    df.attrs[key] = {
                        c: v for c, v in df.attrs[key].items() if c in labels
                    }
        return df


def _labels(df: Any) -> list:
    return list(df.columns if isinstance(df, pd.DataFrame) else df.index)


def _describe_bad(raw: pd.DataFrame, bad: pd.DataFrame) -> str:
    """'MnO: 1 zero/BDL, Rb: 2 missing' for the offending cells."""
    pieces = []
    for col in raw.columns[bad.any(axis=0)]:
        counts = {"zero/BDL": 0, "missing": 0, "negative": 0}
        for v in raw.loc[bad[col], col]:
            try:
                val, st, _ = _censored.parse_cell(v)
            except ValueError:
                st, val = _censored.MAR, np.nan
            if st == _censored.MAR:
                counts["missing"] += 1
            elif st == _censored.BDL or val == 0:
                counts["zero/BDL"] += 1
            else:
                counts["negative"] += 1
        what = ", ".join(f"{n} {k}" for k, n in counts.items() if n)
        pieces.append(f"{col}: {what}")
    return "; ".join(pieces)


def _numeric(df: pd.DataFrame) -> pd.DataFrame:
    """Float copy, reading censored strings as 0 and missing tokens as NaN."""
    return df.apply(_censored.to_numeric).astype(float)


class _CodaMixin:
    """CoDa methods for every composition accessor (see module docstring)."""

    _obj: pd.DataFrame
    _raw: pd.DataFrame

    # -- hook ----------------------------------------------------------------

    def _coda_parts(self, columns: Sequence[str] | None, units: Units) -> _Parts:
        raise NotImplementedError

    @staticmethod
    def _bulk_only(columns: Sequence[str] | None, units: Units, name: str) -> None:
        if columns is not None or units is not None:
            msg = (
                f"columns= and units= apply to df.bulk only; df.{name} uses its "
                "own parts and unit"
            )
            raise ValueError(msg)

    # -- helpers -------------------------------------------------------------

    def _positive(self, p: _Parts, missing: Missing) -> pd.DataFrame:
        """Common-unit parts, all strictly positive (or raise / drop rows)."""
        if missing not in ("raise", "drop_rows"):
            msg = f"missing must be 'raise' or 'drop_rows', not {missing!r}"
            raise ValueError(msg)
        common = p.common
        bad = ~(common > 0) | common.isna()
        if not bad.to_numpy().any():
            return common
        if missing == "drop_rows":
            kept = common[~bad.any(axis=1)]
            if kept.empty:
                msg = "No rows left after dropping rows with non-positive parts"
                raise ValueError(msg)
            return kept
        raw = p.raw if p.raw is not None else p.data
        rows = list(common.index[bad.any(axis=1)])[:5]
        msg = (
            "Log-ratio methods need strictly positive parts; found "
            f"{_describe_bad(raw.loc[common.index], bad)} (rows {rows}). Replace "
            "censored values with replace_zeros(dl=...), drop those rows with "
            "missing='drop_rows', or drop/amalgamate the parts."
        )
        raise ValueError(msg)

    def _other(self, other: pd.Series | pd.DataFrame, p: _Parts) -> pd.Series:
        """*other* as a float Series aligned to the parts."""
        if isinstance(other, pd.DataFrame):
            if len(other) != 1:
                msg = "other must be a Series or a single-row DataFrame"
                raise ValueError(msg)
            other = other.iloc[0]
        other = other.rename(_mt._alias)
        missing = [c for c in p.names if c not in other.index]
        if missing:
            msg = f"other is missing parts {missing}"
            raise ValueError(msg)
        return other[p.names].astype(float)

    # -- closure and simplex operations ---------------------------------------

    def closure(
        self,
        kappa: float = 100.0,
        *,
        columns: Sequence[str] | None = None,
        units: Units = None,
    ) -> pd.DataFrame:
        """Close each row to *kappa* (Egozcue & Pawlowsky-Glahn 2019, Def. 2).

        Parts in different units (``df.bulk``) are closed in wt% and
        returned in their own units.

        Args:
            kappa: Closure constant.
            columns: ``df.bulk`` only: extra non-formula parts, e.g.
                ``["LOI"]``.
            units: ``df.bulk`` only: unit of every part (``"ppm"``) or of
                some parts (``{"S": "wt%", "Au": "ppb"}``); see
                `petropandas._units`.

        Returns:
            DataFrame with every row summing to *kappa* (in the data's own units).

        Examples:
            >>> df.bulk.closure()
            >>> df.oxides.closure(kappa=1.0)
        """
        p = self._coda_parts(columns, units)
        return p.tag(p.to_data(_mt.closure(p.common, kappa)))

    def power(
        self,
        alpha: float,
        *,
        kappa: float = 100.0,
        columns: Sequence[str] | None = None,
        units: Units = None,
    ) -> pd.DataFrame:
        """Powering C(x1^alpha, ..., xD^alpha) (E&PG 2019, Def. 5).

        Arguments as in `closure`.
        """
        p = self._coda_parts(columns, units)
        common = self._positive(p, "raise")
        return p.tag(p.to_data(_mt.power(alpha, common, kappa)))

    def perturb(
        self,
        other: pd.Series | pd.DataFrame,
        *,
        kappa: float = 100.0,
        columns: Sequence[str] | None = None,
        units: Units = None,
    ) -> pd.DataFrame:
        """Perturb each row by *other*: C(x1 y1, ..., xD yD) (E&PG 2019, Def. 4).

        *other* is a perturbation — a set of dimensionless factors, such as
        the result of `perturb_diff` — so it is not unit-converted:
        ``ref.perturb(x.perturb_diff(ref))`` gives back the closed ``x``.

        Args:
            other: Perturbation (Series, or single-row DataFrame) over the
                same parts.
            kappa, columns, units: As in `closure`.
        """
        p = self._coda_parts(columns, units)
        y = self._other(other, p).to_numpy()
        return p.tag(p.to_data(_mt.perturb(p.common, y, kappa)))

    def perturb_diff(
        self,
        other: pd.Series | pd.DataFrame,
        *,
        kappa: float = 100.0,
        columns: Sequence[str] | None = None,
        units: Units = None,
    ) -> pd.DataFrame:
        """Perturbation difference C(x1/y1, ..., xD/yD) (E&PG 2019, pp. 604-606).

        The compositional change from *other* (a composition in the same
        units as the rows) to each row. The ratios are dimensionless, so the
        result is tagged ``"closed"`` rather than with a concentration unit;
        its neutral element (no change) is ``kappa / D`` in every part.

        Arguments as in `perturb`.
        """
        p = self._coda_parts(columns, units)
        y = _units.scale(self._other(other, p), p.fac).to_numpy()
        return p.tag(_mt.perturb_diff(p.common, y, kappa), "closed")

    # -- log-ratio transforms --------------------------------------------------

    def clr(
        self,
        *,
        missing: Missing = "raise",
        columns: Sequence[str] | None = None,
        units: Units = None,
    ) -> pd.DataFrame:
        """Centred log-ratio transform (E&PG 2019, Def. 7).

        Parts must be strictly positive (see `replace_zeros`). Invert with
        `petropandas.clr_inv`.

        Args:
            missing: ``"raise"`` (default) on zero, negative or missing
                parts, or ``"drop_rows"`` to leave such rows out.
            columns, units: As in `closure`.

        Returns:
            DataFrame of the D clr coordinates (one per part), each row summing to 0.

        Raises:
            ValueError: If a part is zero, negative or missing and ``missing="raise"``.

        Examples:
            >>> z = df.bulk.clr()
            >>> clr_inv(z)      # back to the closed composition
        """
        p = self._coda_parts(columns, units)
        result = _mt.clr(self._positive(p, missing))
        result.attrs["petro_parts"] = p.names
        return p.tag(result, "clr")

    def alr(
        self,
        ref_part: str | None = None,
        *,
        missing: Missing = "raise",
        columns: Sequence[str] | None = None,
        units: Units = None,
    ) -> pd.DataFrame:
        """Additive log-ratio log(x_j / x_ref) (Greenacre et al. 2023, eq. 3).

        Args:
            ref_part: Denominator part, dropped from the output. Default:
                the last part.
            missing, columns, units: As in `clr`.

        Returns:
            DataFrame of D-1 coordinates ``log(x_j / x_ref)``.
        """
        p = self._coda_parts(columns, units)
        ref = p.names[-1] if ref_part is None else ref_part
        if ref not in p.names:
            msg = f"ref_part {ref!r} is not among the parts {p.names}"
            raise ValueError(msg)
        result = _mt.alr(self._positive(p, missing), ref)
        result.attrs["petro_parts"] = p.names
        result.attrs["petro_alr_ref"] = ref
        return p.tag(result, "alr")

    def ilr(
        self,
        sbp: np.ndarray | pd.DataFrame | None = None,
        *,
        basis: Literal["pivot", "helmert"] = "pivot",
        missing: Missing = "raise",
        columns: Sequence[str] | None = None,
        units: Units = None,
    ) -> pd.DataFrame:
        """Isometric log-ratio coordinates (E&PG 2019, eq. 3).

        The part names and partition are stored in ``attrs`` so that
        `petropandas.ilr_inv` inverts the result without further arguments.

        Args:
            sbp: Sequential binary partition, ``(D-1, D)`` of +1/-1/0 with
                parts in column order (a DataFrame is reindexed to the
                parts). Overrides *basis*.
            basis: Default basis: ``"pivot"`` balances (part j against all
                later parts) or ``"helmert"`` (part j+1 against all earlier
                parts, see `helmert_sbp`). Both are orthonormal, so
                distances and variances agree; the coordinates differ.
            missing, columns, units: As in `clr`.

        Returns:
            DataFrame with columns ``ilr1`` ... ``ilr{D-1}``.
        """
        p = self._coda_parts(columns, units)
        if isinstance(sbp, pd.DataFrame):
            sbp = sbp.reindex(columns=p.names, fill_value=0).to_numpy()
        part = _mt.basis_sbp(basis, len(p.names)) if sbp is None else np.asarray(sbp)
        result = _mt.ilr(self._positive(p, missing), _mt.sbp_contrast(part))
        result.attrs["petro_parts"] = p.names
        result.attrs["petro_sbp"] = part.astype(float).tolist()
        return p.tag(result, "ilr")

    def balance(
        self,
        plus: Sequence[str],
        minus: Sequence[str],
        *,
        missing: Missing = "raise",
        columns: Sequence[str] | None = None,
        units: Units = None,
    ) -> pd.Series:
        """Balance between two groups of parts (E&PG 2019, Def. 9).

        ``sqrt(r s / (r + s)) ln(g(plus) / g(minus))``.

        Args:
            plus: Numerator parts.
            minus: Denominator parts.
            missing, columns, units: As in `clr`.

        Returns:
            Series with one balance per row.
        """
        p = self._coda_parts(columns, units)
        unknown = [c for c in [*plus, *minus] if c not in p.names]
        if unknown:
            msg = f"Parts {unknown} are not among the parts {p.names}"
            raise ValueError(msg)
        result = _mt.balance(self._positive(p, missing), list(plus), list(minus))
        return result.rename("balance")

    # -- descriptive statistics --------------------------------------------------

    def centre(
        self,
        *,
        groupby: str | None = None,
        kappa: float = 100.0,
        missing: Missing = "raise",
        columns: Sequence[str] | None = None,
        units: Units = None,
    ) -> pd.DataFrame:
        """Compositional centre: closed geometric mean (E&PG 2019, p. 618).

        The average to use for compositions instead of the arithmetic mean;
        identical to Ague & van Haren's (1996) Aitchison measure of location
        with ``kappa=100``.

        Args:
            groupby: Column to group by; one row per group.
            kappa: Closure constant.
            missing, columns, units: As in `clr`.

        Returns:
            Single-row DataFrame, or one row per group, in the parts' units.
        """
        p = self._coda_parts(columns, units)
        common = self._positive(p, missing)
        if groupby is None:
            result = _mt.centre(common, kappa).to_frame().T.reset_index(drop=True)
        else:
            if groupby not in self._obj.columns:
                msg = f"Groupby column {groupby!r} not found in DataFrame"
                raise ValueError(msg)
            result = common.groupby(self._obj.loc[common.index, groupby]).apply(
                lambda g: _mt.centre(g, kappa)
            )
        result.columns.name = None
        return p.tag(p.to_data(result))

    def aitchison_distance(
        self,
        other: pd.Series | pd.DataFrame,
        *,
        missing: Missing = "raise",
        columns: Sequence[str] | None = None,
        units: Units = None,
    ) -> pd.Series:
        """Aitchison distance of each row from *other* (E&PG 2019, eq. 1).

        Args:
            other: Composition (Series, or single-row DataFrame) in the same
                units as the rows.
            missing, columns, units: As in `clr`.

        Returns:
            Series of distances, one per row (the norm of the clr difference).
        """
        p = self._coda_parts(columns, units)
        common = self._positive(p, missing)
        y = _units.scale(self._other(other, p), p.fac).to_numpy()
        return _mt.aitchison_distance(common, np.broadcast_to(y, common.shape))

    def variation_matrix(
        self,
        *,
        missing: Missing = "raise",
        columns: Sequence[str] | None = None,
        units: Units = None,
    ) -> pd.DataFrame:
        """Variation matrix t_ij = var[log(x_i/x_j)] (E&PG 2019, p. 618).

        Independent of the units of the parts. Arguments as in `clr`.

        Returns:
            Square DataFrame (parts by parts) of the variances of the pairwise log-ratios;
            small values mark parts that vary together.
        """
        p = self._coda_parts(columns, units)
        return _mt.variation_matrix(self._positive(p, missing))

    def total_variance(
        self,
        *,
        convention: Literal["sum", "mean"],
        missing: Missing = "raise",
        columns: Sequence[str] | None = None,
        units: Units = None,
    ) -> float:
        """Total variance of the rows as a compositional sample.

        Args:
            convention: Required, because the literature uses two
                definitions under one name: ``"sum"`` of clr variances
                (E&PG 2019, eq. 8) or
                ``"mean"`` = sum / D (Greenacre et al. 2023, eqs. 7-8).
            missing, columns, units: As in `clr`.

        Returns:
            The total variance as a float.

        Raises:
            ValueError: If ``convention`` is not ``"sum"`` or ``"mean"``.
        """
        p = self._coda_parts(columns, units)
        return _mt.total_variance(self._positive(p, missing), convention=convention)

    # -- subcompositions ---------------------------------------------------------

    def _with_parts(self, p: _Parts, parts: pd.DataFrame, drop: list[str]) -> Any:
        """Template with *drop* removed and *parts* (data units) written in."""
        out = p.template.loc[parts.index].drop(columns=drop).copy()
        for col in parts.columns:
            out[col] = parts[col]
        return out

    def amalgamate(
        self,
        groups: Mapping[str, Sequence[str]],
        *,
        columns: Sequence[str] | None = None,
        units: Units = None,
    ) -> pd.DataFrame:
        """Replace groups of parts by their sums, e.g. ``{"FeOt": ["FeO", "Fe2O3"]}``.

        The way to deal with structural zeros: parts that are truly absent
        in some rows are summed with related parts. Sums are formed in the
        common unit (wt% for ``df.bulk``); other columns are kept. A new
        name that is not a chemical formula is remembered as a part for
        later ``df.bulk`` calls.

        Args:
            groups: New part name -> parts to sum.
            columns, units: As in `closure`.

        Returns:
            DataFrame with the groups replaced by their sums.
        """
        p = self._coda_parts(columns, units)
        used = [c for parts in groups.values() for c in parts]
        unknown = [c for c in used if c not in p.names]
        if unknown:
            msg = f"Parts {unknown} are not among the parts {p.names}"
            raise ValueError(msg)
        if len(set(used)) != len(used):
            msg = "A part may belong to one amalgamation group only"
            raise ValueError(msg)
        common = p.common
        data = p.data.drop(columns=used)
        for name, parts in groups.items():
            data[name] = common[list(parts)].sum(axis=1)
        out = self._with_parts(p, data, used)
        if p.part_units is not None:
            p.part_units = {
                **{c: u for c, u in p.part_units.items() if c not in used},
                **dict.fromkeys(groups, "wt%"),
            }
            extra = list(self._obj.attrs.get("petro_extra_parts", []))
            out.attrs["petro_extra_parts"] = extra + [
                g for g in groups if g not in extra
            ]
        return p.tag(out)

    def subcomposition(
        self,
        parts: Sequence[str],
        *,
        kappa: float | None = None,
        columns: Sequence[str] | None = None,
        units: Units = None,
    ) -> pd.DataFrame:
        """Keep only *parts* (dropping the other parts), optionally closed.

        Non-part columns (labels, densities) are kept.

        Args:
            parts: Parts to keep, in this order.
            kappa: Close the subcomposition to this constant; ``None``
                (default) keeps the values.
            columns, units: As in `closure`.

        Returns:
            DataFrame with only the requested parts, in the given order.
        """
        p = self._coda_parts(columns, units)
        unknown = [c for c in parts if c not in p.names]
        if unknown:
            msg = f"Parts {unknown} are not among the parts {p.names}"
            raise ValueError(msg)
        data = p.data[list(parts)]
        if kappa is not None:
            sub = _units.scale(data, p.fac)
            data = _units.scale(_mt.closure(sub, kappa), p.fac, inverse=True)
        drop = [c for c in p.names if c not in parts]
        return p.tag(self._with_parts(p, data, drop))

    # -- zeros, detection limits, missing values ------------------------------------

    def censored(
        self,
        *,
        dl: Any = None,
        negative: _censored.Negative = "raise",
        zero: _censored.Zero = "bdl",
        columns: Sequence[str] | None = None,
        units: Units = None,
    ) -> _censored.CensoredData:
        """Classify every part cell as observed, below detection, structural
        zero or missing (see `petropandas._censored.classify`).

        Reads the raw input, before the accessor's cleaning turns missing
        values and negatives into zeros, so ``"<0.01"``, ``"bdl"``,
        ``"n.a."``, ``NaN`` and ``-dl`` are told apart.

        Args:
            dl: Detection limits in the units of the input data: a number,
                a mapping/Series per part, a DataFrame per cell, or ``"min"``.
                Defaults to the limits recorded in ``attrs["petro_dl"]``
                (set by the `petropandas.io` readers), if any.
            negative: ``"raise"`` or ``"bdl"`` (``-x`` means below x).
            zero: ``"bdl"``, ``"structural"`` or ``"raise"``.
            columns, units: As in `closure`.

        Returns:
            `CensoredData` in the accessor's representation (e.g. moles for
            ``df.moles``), detection limits converted along with the values.
        """
        p = self._coda_parts(columns, units)
        if p.raw is None:
            msg = (
                "Censored-data handling needs the input in a unit that maps "
                "linearly to this accessor's parts (wt% or moles, or APFU for "
                "df.cations)"
            )
            raise ValueError(msg)
        if dl is None:
            dl = self._stored_dl(p.raw.columns)
        cd = _censored.classify(p.raw, dl=dl, negative=negative, zero=zero)
        return cd if p.raw_scale is None else cd.scaled(p.raw_scale)

    def _stored_dl(self, parts: Sequence[str]) -> dict[str, float] | None:
        """Detection limits recorded in ``attrs["petro_dl"]`` for *parts*.

        They are in the parts' concentration units, so they apply only while
        the raw input is concentration data (not moles or APFU).
        """
        stored = self._raw.attrs.get("petro_dl")
        if not stored or self._raw.attrs.get("petro_units", "wt%") != "wt%":
            return None
        found = {c: float(stored[c]) for c in parts if c in stored}
        return found or None

    def missing_summary(self, **kwargs: Any) -> pd.DataFrame:
        """Counts of observed / BDL / structural-zero / missing cells per part.

        Keyword arguments as in `censored`.
        """
        return self.censored(**kwargs).summary()

    def replace_zeros(
        self,
        method: _censored.Method = "mult",
        *,
        dl: Any = None,
        frac: float | None = None,
        negative: _censored.Negative = "raise",
        zero: _censored.Zero = "bdl",
        missing: ZeroMissing = "raise",
        return_status: bool = False,
        columns: Sequence[str] | None = None,
        units: Units = None,
        **options: Any,
    ) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
        """Replace zeros and values below detection limit by positive values.

        Imputation works in one additive unit (wt% for ``df.bulk``), with each
        detection limit converted together with its part.

        Args:
            method: ``"mult"`` (default; multiplicative simple
                replacement), ``"lognormal"`` (multiplicative lognormal
                replacement), ``"lrem"`` (log-ratio EM; uses the covariance
                among parts and can also impute missing values), ``"lrda"``
                (log-ratio data augmentation: the geometric mean of ``m``
                draws from a Markov chain; see `multiple_imputation` to keep
                the draws) or ``"additive"`` (ratios not preserved). See `petropandas._censored`.
            dl: Detection limits, as in `censored`. Needed unless every
                censored cell is written as ``"<dl"`` or ``-dl``.
            frac: Fraction of the detection limit (``"mult"`` default 0.65,
                ``"additive"`` default 2/3).
            negative, zero: As in `censored`.
            missing: ``"raise"`` (default) on missing values, or
                ``"drop_rows"`` to leave rows with missing parts out, or
                ``"impute"`` (``method="lrem"`` or ``"lrda"``) to impute them
                together with the censored values.
                Structural zeros always raise.
            return_status: Also return the status mask (``"obs"``,
                ``"bdl"``, ...) of the original cells.
            columns, units: As in `closure`.
            **options: For ``method="lrem"``: ``init`` (``"complete"``
                or ``"mult"``), ``variance`` (``"residual"``, the published
                lrEM, or ``"truncated"``, which removes its downward bias on
                censored values), ``tol``, ``max_iter``
                (see `petropandas._censored.lrem_values`). For
                ``method="lrda"``: ``m`` (default 1), ``init`` (``"lrem"``,
                ``"complete"`` or ``"mult"``), ``burn_in``, ``thin``, ``rng``
                (see `petropandas._censored.lrda_values`).

        Returns:
            The data with the parts replaced (other columns kept), in the
            accessor's units; with *return_status*, ``(data, status)``.
        """
        if missing not in ("raise", "drop_rows", "impute"):
            msg = f"missing must be 'raise', 'drop_rows' or 'impute', not {missing!r}"
            raise ValueError(msg)
        if missing == "impute" and method not in ("lrem", "lrda"):
            msg = "missing='impute' needs method='lrem' or 'lrda'"
            raise ValueError(msg)
        p = self._coda_parts(columns, units)
        cd = self.censored(
            dl=dl, negative=negative, zero=zero, columns=columns, units=units
        )
        if missing == "drop_rows":
            cd = cd.drop_missing()
        filled = _censored.replace_censored(
            cd.scaled(p.fac),
            method,
            frac=frac,
            impute_missing=missing == "impute",
            **options,
        )
        out = p.tag(self._with_parts(p, p.to_data(filled), []))
        return (out, cd.status) if return_status else out

    def multiple_imputation(
        self,
        m: int = 5,
        *,
        dl: Any = None,
        frac: float | None = None,
        negative: _censored.Negative = "raise",
        zero: _censored.Zero = "bdl",
        missing: ZeroMissing = "raise",
        columns: Sequence[str] | None = None,
        units: Units = None,
        **options: Any,
    ) -> list[pd.DataFrame]:
        """*m* completed copies of the data by log-ratio data augmentation.

        The zeros and values below detection limit (and, with
        ``missing="impute"``, missing values) get different plausible values
        in each copy, drawn from a Markov chain (Palarea-Albaladejo &
        Martín-Fernández 2015, §3.2.2). Run the same analysis on every copy and combine the results
        with [`rubin_pool`][petropandas._censored.rubin_pool]: the spread
        among the copies is the uncertainty due to the censored cells.

        Args:
            m: Number of imputed data sets (5-10 usually suffice).
            dl, frac, negative, zero, missing, columns, units: As in
                `replace_zeros`.
            **options: ``init``, ``burn_in``, ``thin``, ``rng`` (seed for
                reproducible draws) of `petropandas._censored.lrda_values`.

        Returns:
            *m* DataFrames in the accessor's units, other columns kept.
        """
        if missing not in ("raise", "drop_rows", "impute"):
            msg = f"missing must be 'raise', 'drop_rows' or 'impute', not {missing!r}"
            raise ValueError(msg)
        p = self._coda_parts(columns, units)
        cd = self.censored(
            dl=dl, negative=negative, zero=zero, columns=columns, units=units
        )
        if missing == "drop_rows":
            cd = cd.drop_missing()
        sets = _censored.multiple_imputation(
            cd.scaled(p.fac),
            m,
            frac=frac,
            impute_missing=missing == "impute",
            **options,
        )
        return [p.tag(self._with_parts(p, p.to_data(s), [])) for s in sets]
