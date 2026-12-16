"""Pairing the analyses of two or more phases into one row per equilibrium assemblage.

A thermobarometer needs row ``i`` of one phase table matched with row ``i`` of
another. The tables of an EPMA session rarely share a clean index, so the
pairing rule is explicit:

* equal indices: rows pair by label;
* ``pair_on="spot"``: rows pair by the values of that column (or index level)
  in every table; keys must be unique within a table, and the numbers of keys
  without a partner are recorded in ``attrs["pairing"]``;
* different indices of equal length: rows pair by position, with a
  ``UserWarning`` (pass ``align="position"`` to say so, ``pair_on=`` to pair by key);
* different lengths and no ``pair_on``: ``ValueError``.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from typing import Any

import pandas as pd

ALIGN = ("index", "position")


def _key(df: pd.DataFrame, pair_on: str) -> pd.Series:
    if pair_on in df.columns:
        return df[pair_on]
    if pair_on in (df.index.names or []):
        return pd.Series(df.index.get_level_values(pair_on), index=df.index)
    msg = f"pair_on={pair_on!r} is neither a column nor an index level of a phase table"
    raise KeyError(msg)


def align_phases(
    frames: Mapping[str, pd.DataFrame],
    *,
    pair_on: str | None = None,
    align: str | None = None,
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Give the phase tables one common index, one row per assemblage.

    Args:
        frames: Role name -> analyses.
        pair_on: Column or index level holding the key that pairs the rows.
        align: ``"index"`` (pair by index label) or ``"position"`` (row ``i`` with row
            ``i``); by default labels when the indices are equal, else position with a warning.

    Returns:
        ``(aligned, info)``: the tables, every one indexed like the first (or by the key),
        and a dict with ``how``, ``n``, ``unmatched`` (role -> rows without a partner).

    Raises:
        ValueError: On duplicate keys, or tables of different lengths paired by position or
            label without a key.
    """
    names = list(frames)
    if not names:
        return {}, {"how": "none", "n": 0, "unmatched": {}}
    if pair_on is not None and align is not None:
        msg = "give pair_on or align, not both"
        raise ValueError(msg)
    if align is not None and align not in ALIGN:
        msg = f"align must be one of {ALIGN}"
        raise ValueError(msg)
    first = frames[names[0]]
    if len(names) == 1:
        return dict(frames), {"how": "single", "n": len(first), "unmatched": {}}

    if pair_on is not None:
        keyed: dict[str, pd.DataFrame] = {}
        for name, df in frames.items():
            key = _key(df, pair_on)
            if key.duplicated().any():
                dup = key[key.duplicated()].unique().tolist()[:5]
                msg = f"{name!r}: duplicate {pair_on!r} keys {dup}"
                raise ValueError(msg)
            out = df.copy()
            out.index = pd.Index(key.to_numpy(), name=pair_on)
            keyed[name] = out
        common = keyed[names[0]].index
        for name in names[1:]:
            common = common.intersection(keyed[name].index, sort=False)
        unmatched = {n: int(len(d) - len(common)) for n, d in keyed.items()}
        aligned = {n: d.loc[common] for n, d in keyed.items()}
        return aligned, {
            "how": f"key:{pair_on}",
            "n": len(common),
            "unmatched": unmatched,
        }

    same_index = all(frames[n].index.equals(first.index) for n in names[1:])
    if not same_index and align is None:
        # the same unique labels in another order still pair by label
        same_set = all(
            frames[n].index.is_unique
            and frames[n].index.sort_values().equals(first.index.sort_values())
            for n in names
        )
        if same_set:
            return (
                {n: frames[n].loc[first.index] for n in names},
                {"how": "index", "n": len(first), "unmatched": {n: 0 for n in names}},
            )
    lengths = {n: len(frames[n]) for n in names}
    if align == "index" or (align is None and same_index):
        if not same_index:
            common = first.index
            for n in names[1:]:
                common = common.intersection(frames[n].index, sort=False)
            unmatched = {n: int(len(frames[n]) - len(common)) for n in names}
            if common.has_duplicates:
                msg = "align='index' needs unique index labels"
                raise ValueError(msg)
            return (
                {n: frames[n].loc[common] for n in names},
                {"how": "index", "n": len(common), "unmatched": unmatched},
            )
        return dict(frames), {"how": "index", "n": len(first), "unmatched": {}}
    if len(set(lengths.values())) != 1:
        msg = f"phase tables differ in length {lengths}; pair them with pair_on=..."
        raise ValueError(msg)
    if align is None:
        warnings.warn(
            "phase tables have different indices and are paired by row position; "
            "pass pair_on='<column>' to pair by key or align='position' to silence this",
            UserWarning,
            stacklevel=4,
        )
    out = {}
    for n in names:
        df = frames[n].copy()
        df.index = first.index
        out[n] = df
    return out, {"how": "position", "n": len(first), "unmatched": {}}
