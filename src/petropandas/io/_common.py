"""Shared machinery for the commercial-lab report readers.

Every reader turns a lab report into a list of `Analyte` records (one per raw
data column) and a grid of sample rows, then hands both to `finalize`, which
builds the DataFrame and records units, detection limits, methods and report
metadata in ``attrs``.
"""

from __future__ import annotations

import math
import re
import warnings
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from petropandas import _censored, _units
from petropandas._core import ALIASES

_LESS_THAN = re.compile(r"^<\s*=?\s*(?P<dl>\S+)$")


@dataclass(frozen=True)
class Analyte:
    """One data column of a lab report.

    Attributes:
        raw: Analyte name as printed in the report (``"Fe2O3(T)"``).
        name: Canonical column name in the returned DataFrame.
        unit: Canonical concentration unit (``"wt%"``, ``"ppm"``, ...), or
            ``None`` when the report gives no (or an unknown) unit.
        dl: Detection limit in *unit*; NaN when not reported.
        method: Analytical method / package code; ``""`` when not reported.
    """

    raw: str
    name: str
    unit: str | None
    dl: float
    method: str


def canonical_name(raw: Any, lab_map: Mapping[str, str] | None = None) -> str:
    """Column name for a raw analyte: lab-specific map, then ``ALIASES``."""
    name = str(raw).strip()
    name = (lab_map or {}).get(name, name)
    return ALIASES.get(name, name)


def parse_unit(raw: Any) -> str | None:
    """Canonical unit (``"%"`` -> ``"wt%"``, ``"PPM"`` -> ``"ppm"``) or None."""
    if raw is None or (isinstance(raw, float) and math.isnan(raw)):
        return None
    text = str(raw).strip().lower()
    if not text:
        return None
    try:
        return _units.canonical_unit(text)
    except ValueError:
        return None


def parse_dl(raw: Any) -> float:
    """Detection limit as a float; blank, unreadable or non-positive -> NaN.

    Labs print sentinel values such as ``-5.1`` (Bureau Veritas LOI) where an
    analyte has no detection limit.
    """
    if raw is None:
        return math.nan
    try:
        v = float(str(raw).strip().lstrip("<").strip())
    except ValueError:
        return math.nan
    return v if v > 0 else math.nan


def normalize_cell(value: Any) -> Any:
    """One raw data cell as a float, a canonical ``"<dl"`` string or NaN.

    Numbers (also numeric strings with padding) become floats, blanks and
    missing tokens NaN, ``"< 2"`` / ``"<0.002"`` the compact ``"<2"`` /
    ``"<0.002"``. Any other string is kept as printed, so that nothing a lab
    reports is lost silently.
    """
    if value is None:
        return math.nan
    if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(
        value, bool
    ):
        return float(value)
    text = str(value).strip()
    m = _LESS_THAN.match(text)
    if m:
        text = f"<{m.group('dl')}"
    try:
        val, status, _ = _censored.parse_cell(text)
    except ValueError:
        return text
    if status == _censored.OBS:
        return val
    if status == _censored.MAR:
        return math.nan
    return text


def secondary_methods(names: Sequence[str], methods: Sequence[str]) -> set[str]:
    """Methods that re-report an analyte already given by an earlier method.

    Such a method is a secondary package (e.g. an aqua-regia or four-acid
    digestion next to the whole-rock fusion): its values are an alternative
    to, not part of, the main composition.
    """
    first: dict[str, str] = {}
    secondary: set[str] = set()
    for name, method in zip(names, methods, strict=True):
        if name in first and first[name] != method:
            secondary.add(method)
        first.setdefault(name, method)
    return secondary


def column_names(names: Sequence[str], methods: Sequence[str]) -> list[str]:
    """Unique column names for the analytes of a report.

    Every analyte of a secondary package (see `secondary_methods`) gets the
    method as a suffix (``"Ni_AQ200"``, ``"Au_AQ200"``), so it is not a
    formula column; analytes of the main methods keep their names. Any name
    still repeated gets a numeric suffix.
    """
    secondary = secondary_methods(names, methods)
    out: list[str] = []
    seen: set[str] = set()
    for name, method in zip(names, methods, strict=True):
        base = f"{name}_{method}" if method in secondary else name
        new, k = base, 1
        while new in seen:
            k += 1
            new = f"{base}_{k}"
        seen.add(new)
        out.append(new)
    return out


def select_methods(
    analytes: Sequence[Analyte], methods: Collection[str] | None
) -> list[int]:
    """Positions of the analytes measured by one of *methods* (all if None)."""
    if methods is None:
        return list(range(len(analytes)))
    if isinstance(methods, str):
        methods = [methods]
    wanted = {str(m).strip().lower() for m in methods}
    keep = [i for i, a in enumerate(analytes) if a.method.lower() in wanted]
    available = sorted({a.method for a in analytes})
    unknown = sorted(m for m in wanted if m not in {a.lower() for a in available})
    if unknown:
        msg = f"Methods {unknown} not in the report; available: {available}"
        raise ValueError(msg)
    return keep


def finalize(
    samples: Sequence[str],
    rows: Sequence[Sequence[Any]],
    analytes: Sequence[Analyte],
    source: Mapping[str, Any],
    methods: Collection[str] | None = None,
) -> pd.DataFrame:
    """Build the samples DataFrame and record the report metadata in ``attrs``.

    Args:
        samples: Sample IDs, one per row.
        rows: Raw data cells per sample, aligned with *analytes*.
        analytes: Column descriptions, in report order.
        source: Report metadata (lab, file, job, ...); empty values dropped.
        methods: Keep only analytes measured by these methods.
    """
    keep = select_methods(analytes, methods)
    kept = [analytes[i] for i in keep]
    names = column_names([a.name for a in kept], [a.method for a in kept])
    data = {}
    for name, i in zip(names, keep, strict=True):
        cells = [normalize_cell(r[i] if i < len(r) else None) for r in rows]
        if all(not isinstance(c, str) for c in cells):
            data[name] = pd.Series(cells, dtype=float)
        else:
            data[name] = pd.Series(cells, dtype=object)
    index = pd.Index([str(s).strip() for s in samples], name="Sample")
    df = pd.DataFrame(data, columns=names)
    df.index = index
    dup = index[index.duplicated()].unique().tolist()
    if dup:
        warnings.warn(f"Duplicated sample IDs {dup}", UserWarning, stacklevel=3)
    df.attrs["petro_part_units"] = {
        n: a.unit for n, a in zip(names, kept, strict=True) if a.unit is not None
    }
    df.attrs["petro_dl"] = {
        n: a.dl for n, a in zip(names, kept, strict=True) if not math.isnan(a.dl)
    }
    df.attrs["petro_methods"] = {
        n: a.method for n, a in zip(names, kept, strict=True) if a.method
    }
    df.attrs["petro_source"] = {
        k: v for k, v in source.items() if v is not None and str(v).strip() != ""
    }
    return df


def is_blank(value: Any) -> bool:
    """True for None, NaN and whitespace-only strings."""
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return str(value).strip() == ""
