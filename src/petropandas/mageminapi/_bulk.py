"""Bulk-rock analyses as the molar vectors of a MAGEMin database."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from petropandas._accessors import _MAGEMIN_SYSTEMS


def _one_row(bulk: pd.Series | pd.DataFrame) -> pd.DataFrame:
    if isinstance(bulk, pd.Series):
        frame = bulk.to_frame().T.infer_objects()
        frame.attrs = dict(bulk.attrs)
        return frame
    if not isinstance(bulk, pd.DataFrame) or len(bulk) != 1:
        msg = "bulk must be a Series or a DataFrame with one row"
        raise ValueError(msg)
    return bulk


def mole_vector(
    bulk: pd.Series | pd.DataFrame,
    db: str,
    oxide_names: Sequence[str],
    *,
    oxygen: float | None = None,
    H2O: float | None = None,
) -> tuple[float, ...]:
    """Molar composition of *bulk* in the oxide order of a MAGEMin database.

    Args:
        bulk: One analysis, in any unit petropandas knows (wt%, ppm, moles).
        db: MAGEMin database.
        oxide_names: Oxides of the database, in its order.
        oxygen: As for `df.bulk.MAGEMin`.
        H2O: As for `df.bulk.MAGEMin`.
    """
    if db not in _MAGEMIN_SYSTEMS:
        msg = f"Invalid database: {db!r} (choose from {sorted(_MAGEMIN_SYSTEMS)})"
        raise ValueError(msg)
    mol = _one_row(bulk).bulk.MAGEMin(
        db=db, sys_in="mol", oxygen=oxygen, H2O=H2O, dataframe=True
    )
    row = mol.iloc[0]
    return tuple(float(row[name]) for name in oxide_names)


def mix(a: Sequence[float], b: Sequence[float], x: float) -> tuple[float, ...]:
    """Composition at *x* between *a* (0) and *b* (1), oxide by oxide."""
    if not 0.0 <= x <= 1.0:
        msg = f"X={x:g} is outside 0 - 1"
        raise ValueError(msg)
    return tuple((1 - x) * u + x * v for u, v in zip(a, b, strict=True))
