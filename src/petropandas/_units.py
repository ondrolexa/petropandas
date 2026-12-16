"""Per-part concentration units for whole-rock data (wt%, ppm, ppb, ...).

Whole-rock analyses mix units: major oxides in wt%, trace elements in ppm,
noble metals in ppb. Closures, centres and imputation need every part in one
additive unit, so each part carries a unit and is scaled to wt% (the common
unit, which keeps the closure constant at 100) and back.

A part's unit is resolved, highest priority first, from:

1. an explicit ``units=`` argument (one unit for all parts, or a mapping);
2. ``df.attrs["petro_part_units"]`` (set by `df.bulk.set_units()`, by unit
   suffixes in the column headers such as ``"Rb_ppm"`` or ``"Au [ppb]"``,
   and carried by `df.bulk` results);
3. inference from the column name: oxides are wt%, single-element columns
   (``Zr``, ``Rb``) are ppm, anything else (ions, ``LOI``) is wt%.

Log-ratios are scale-invariant per part only in their differences: a unit
change is a perturbation (Egozcue & Pawlowsky-Glahn 2019, p. 605), so
distances and the variation matrix do not depend on units, but closed
values, centres and clr/alr/ilr coordinates do.
"""

from __future__ import annotations

import re
import warnings
from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

from petropandas._core import _formula_cols, _is_oxide, _safe_formula

#: Mass fraction of one unit of each supported concentration unit.
MASS_FRACTION: dict[str, float] = {
    "wt%": 1e-2,
    "ppm": 1e-6,
    "ppb": 1e-9,
    "ppt": 1e-12,
    "fraction": 1.0,
}

_UNIT_ALIASES: dict[str, str] = {
    "wt%": "wt%",
    "wt.%": "wt%",
    "wt %": "wt%",
    "wt. %": "wt%",
    "%": "wt%",
    "pct": "wt%",
    "mass%": "wt%",
    "ppm": "ppm",
    "mg/kg": "ppm",
    "µg/g": "ppm",
    "μg/g": "ppm",
    "ug/g": "ppm",
    "g/t": "ppm",
    "ppb": "ppb",
    "ng/g": "ppb",
    "µg/kg": "ppb",
    "μg/kg": "ppb",
    "ug/kg": "ppb",
    "mg/t": "ppb",
    "ppt": "ppt",
    "pg/g": "ppt",
    "ng/kg": "ppt",
    "fraction": "fraction",
    "g/g": "fraction",
}

#: ``attrs`` keys holding one entry per column (unit, detection limit and
#: analytical method of each part, e.g. as set by `petropandas.io`).
PER_COLUMN_ATTRS: tuple[str, ...] = ("petro_part_units", "petro_dl", "petro_methods")

# Single-element columns usually reported in wt%, not ppm: inferring ppm for
# them is flagged with a warning.
_AMBIGUOUS_ELEMENTS = {"C", "S", "F", "Cl", "H", "N"}

_UNIT_PATTERN = "|".join(
    re.escape(u) for u in sorted(_UNIT_ALIASES, key=len, reverse=True)
)
# "Rb_ppm", "Rb ppm", "Rb (ppm)", "Rb [ppm]", "SiO2 wt%", "SiO2 (wt.%)"
_HEADER_RE = re.compile(
    rf"^(?P<name>.+?)(?:\s*[_\s]\s*(?P<u1>{_UNIT_PATTERN})"
    rf"|\s*[(\[]\s*(?P<u2>{_UNIT_PATTERN})\s*[)\]])\s*$",
    re.IGNORECASE,
)


def canonical_unit(unit: str) -> str:
    """Canonical name of a concentration unit (``"mg/kg"`` -> ``"ppm"``).

    Raises:
        ValueError: If the unit is not supported.
    """
    key = str(unit).strip().lower()
    if key in _UNIT_ALIASES:
        return _UNIT_ALIASES[key]
    msg = (
        f"Unknown concentration unit {unit!r}; expected one of {sorted(_UNIT_ALIASES)}"
    )
    raise ValueError(msg)


def to_wt_factor(unit: str) -> float:
    """Multiplier taking a value in *unit* to wt% (e.g. ppm -> 1e-4)."""
    return MASS_FRACTION[canonical_unit(unit)] / MASS_FRACTION["wt%"]


def split_unit_header(column: str) -> tuple[str, str | None]:
    """Split a unit suffix off a column header.

    ``"Rb_ppm"`` -> ``("Rb", "ppm")``, ``"Au [ppb]"`` -> ``("Au", "ppb")``,
    ``"SiO2"`` -> ``("SiO2", None)``.
    """
    m = _HEADER_RE.match(str(column).strip())
    if m is None:
        return str(column).strip(), None
    unit = m.group("u1") or m.group("u2")
    return m.group("name").strip(), canonical_unit(unit)


def _is_element(column: str) -> bool:
    """True for a neutral single-element column such as ``Zr`` (not an ion)."""
    f = _safe_formula(column)
    if f is None or f.charge != 0 or len(f.atoms) != 1:
        return False
    return not _is_oxide(column)


def infer_unit(column: str) -> str:
    """Default unit by column name: single elements ppm, everything else wt%."""
    return "ppm" if _is_element(column) else "wt%"


def resolve_units(
    parts: Sequence[str],
    units: str | Mapping[str, str] | None = None,
    stored: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Unit of every part: *units* argument > *stored* attrs > inference.

    Args:
        parts: Part (column) names.
        units: One unit for all parts, or a mapping for some of them.
        stored: Units recorded in ``df.attrs["petro_part_units"]``.

    Raises:
        ValueError: If *units* names a column that is not a part, or an
            unknown unit.
    """
    if isinstance(units, str):
        return {p: canonical_unit(units) for p in parts}
    given = dict(units or {})
    unknown = [c for c in given if c not in parts]
    if unknown:
        msg = f"units given for {unknown}, which are not among the parts {list(parts)}"
        raise ValueError(msg)
    stored = dict(stored or {})
    out: dict[str, str] = {}
    guessed: list[str] = []
    for p in parts:
        if p in given:
            out[p] = canonical_unit(given[p])
        elif p in stored:
            out[p] = canonical_unit(stored[p])
        else:
            out[p] = infer_unit(p)
            if out[p] == "ppm" and p in _AMBIGUOUS_ELEMENTS:
                guessed.append(p)
    if guessed:
        msg = (
            f"Columns {guessed} are assumed to be in ppm; pass units={{...}} or "
            "df.bulk.set_units(...) if they are in wt%"
        )
        warnings.warn(msg, UserWarning, stacklevel=3)
    return out


def factors(unit_map: Mapping[str, str]) -> pd.Series:
    """Per-part multipliers to wt%, as a Series indexed by part."""
    return pd.Series({p: to_wt_factor(u) for p, u in unit_map.items()}, dtype=float)


def parse_unit_headers(df: pd.DataFrame) -> pd.DataFrame:
    """Strip unit suffixes from headers and record them in ``attrs``.

    A header is renamed only when the stripped name does not collide with
    another column. Recorded units are merged into
    ``attrs["petro_part_units"]``.
    """
    names = [str(c) for c in df.columns]
    rename: dict[str, str] = {}
    found: dict[str, str] = {}
    for col in names:
        name, unit = split_unit_header(col)
        if unit is None or name == col:
            continue
        if name in names or name in rename.values():
            continue
        rename[col] = name
        found[name] = unit
    if not found:
        return df
    out = df.rename(columns=rename)
    stored = dict(out.attrs.get("petro_part_units", {}))
    stored.update(found)
    out.attrs["petro_part_units"] = stored
    return out


def scale(df: Any, fac: pd.Series, *, inverse: bool = False) -> Any:
    """Multiply (or divide) the columns / index entries of *df* by *fac*."""
    if isinstance(df, pd.Series):
        f = fac.reindex(df.index).fillna(1.0)
    else:
        f = fac.reindex(df.columns).fillna(1.0)
    if inverse:
        return df / f if isinstance(df, pd.Series) else df.div(f, axis=1)
    return df * f if isinstance(df, pd.Series) else df.mul(f, axis=1)


def stored_units(df: pd.DataFrame) -> dict[str, str]:
    """Per-column units recorded in ``df.attrs["petro_part_units"]`` (may be empty)."""
    return dict(df.attrs.get("petro_part_units") or {})


def to_wt(df: pd.DataFrame, *, infer: bool = False) -> pd.DataFrame:
    """Copy of *df* with every formula column scaled to wt%.

    Units come from ``attrs["petro_part_units"]`` (header suffixes such as
    ``"Rb_ppm"`` are recorded there when the accessor cleans the data). A
    column without a stored unit is wt%, which keeps EPMA data with F or Cl in
    wt% unchanged; with ``infer=True`` the bulk-rock convention applies instead
    (single elements are ppm, see `infer_unit`). The scaled columns are
    recorded as wt% in the result's ``attrs``, so scaling twice is harmless.
    Only meaningful for data whose frame state (``petro_units``) is wt%.
    """
    cols = _formula_cols(df)
    stored = stored_units(df)
    if infer:
        unit_map = resolve_units(cols, None, stored)
    else:
        unit_map = {c: canonical_unit(stored.get(c, "wt%")) for c in cols}
    out = df.copy()
    if any(u != "wt%" for u in unit_map.values()):
        fac = factors(unit_map)
        out[cols] = out[cols].mul(fac, axis=1)
    out.attrs["petro_part_units"] = {**stored, **dict.fromkeys(cols, "wt%")}
    return out
