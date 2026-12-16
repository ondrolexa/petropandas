"""One place that decides which ``attrs`` a result frame inherits.

``petro_units`` (frame state: wt%, moles, apfu) describes the whole frame;
the per-column maps in `petropandas._units.PER_COLUMN_ATTRS` (unit, detection
limit, analytical method) follow their columns; everything else ``petro_*``
(source, n_oxygens, ...) is copied as is.
"""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd

from petropandas._units import PER_COLUMN_ATTRS


def carry(
    src: pd.DataFrame,
    out: pd.DataFrame,
    *,
    units: str | None = None,
    part_units: Mapping[str, str] | None = None,
    rename: Mapping[str, str] | None = None,
    drop: tuple[str, ...] = (),
) -> pd.DataFrame:
    """Copy the ``petro_*`` attrs of *src* onto *out* (in place) and return it.

    Args:
        src: Frame the result was computed from.
        out: Result frame; its own ``petro_*`` attrs are replaced.
        units: New frame state (``petro_units``); kept from *src* when ``None``.
        part_units: Per-column units to set (merged over the carried ones).
        rename: Old column name -> new name, applied to the per-column maps.
        drop: Further ``attrs`` keys not to carry.
    """
    rename = dict(rename or {})
    kept = set(out.columns)
    attrs = {k: v for k, v in src.attrs.items() if k not in drop}
    for key in PER_COLUMN_ATTRS:
        stored = attrs.get(key)
        if stored:
            moved = {rename.get(k, k): v for k, v in stored.items()}
            attrs[key] = {k: v for k, v in moved.items() if k in kept}
    if part_units is not None:
        attrs["petro_part_units"] = {
            **attrs.get("petro_part_units", {}),
            **{k: v for k, v in part_units.items() if k in kept},
        }
    if units is not None:
        attrs["petro_units"] = units
    out.attrs.update(attrs)
    return out
