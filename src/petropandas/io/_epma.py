"""Electron microprobe (EPMA) analyses exported to Excel.

Reads tables of oxide analyses as microprobe software exports them, e.g. the
JEOL "summary" sheets: a preamble of varying length (``Weight percent``,
``Group : ...``, ``Sample : ...``, ``Page 1``), a header row with padded
names (``"   SiO2  "``), the analyses, possibly further pages that repeat the
preamble and header, and a statistics footer (``Minimum``, ``Maximum``,
``Average``, ``Sigma``, ``No. of data``). Plain tables without any of this
are read too.
"""

from __future__ import annotations

import math
import os
import re
import warnings
from pathlib import Path
from typing import Any

import pandas as pd

from petropandas._core import ALIASES, _is_formula, _is_oxide
from petropandas.io._common import column_names, is_blank, normalize_cell

_FOOTER_LABELS = (
    "minimum",
    "maximum",
    "average",
    "mean",
    "sigma",
    "stdev",
    "std",
    "no. of data",
)
_META = re.compile(r"^\s*(?P<key>group|sample)\s*:\s*(?P<value>.*?)\s*$", re.IGNORECASE)
_MIN_OXIDES = 2


def _text(value: Any) -> str:
    """Cell as stripped text; ``""`` for blanks."""
    return "" if is_blank(value) else str(value).strip()


def _is_oxide_name(text: str) -> bool:
    return bool(text) and _is_oxide(ALIASES.get(text, text))


def _is_numeric(value: Any) -> bool:
    v = normalize_cell(value)
    return isinstance(v, float) and not math.isnan(v)


def _find_header(rows: list[list[Any]]) -> int:
    for i, row in enumerate(rows):
        if sum(_is_oxide_name(_text(c)) for c in row) >= _MIN_OXIDES:
            return i
    msg = "No header row with oxide columns found"
    raise ValueError(msg)


def _is_footer(row: list[Any]) -> bool:
    first = next((_text(c) for c in row if _text(c)), "")
    return first.lower().startswith(_FOOTER_LABELS)


def _column(values: list[Any], formula: bool) -> pd.Series:
    """One column: formula/Total cells normalised, other text stripped."""
    if formula:
        cells = [normalize_cell(v) for v in values]
    else:
        cells = [math.nan if is_blank(v) else v for v in values]
        cells = [c.strip() if isinstance(c, str) else c for c in cells]
        try:
            return pd.Series([float(c) for c in cells], dtype=float)
        except (TypeError, ValueError):
            return pd.Series(cells, dtype=object)
    if any(isinstance(c, str) for c in cells):
        return pd.Series(cells, dtype=object)
    return pd.Series(cells, dtype=float)


def parse_epma(
    grid: pd.DataFrame, *, source: dict[str, Any] | None = None
) -> pd.DataFrame:
    """Parse the cells of one sheet of microprobe analyses.

    See `read_epma`; *grid* is the sheet read without a header
    (``header=None``), *source* extra metadata such as the file name.

    Raises:
        ValueError: If no row has at least two oxide column names.
    """
    rows = grid.to_numpy(dtype=object).tolist()
    h = _find_header(rows)
    meta: dict[str, Any] = dict(source or {})
    for row in rows[:h]:
        texts = [_text(c) for c in row]
        matches = [_META.match(t) for t in texts]
        for m in matches:
            if m:
                meta[m.group("key").lower()] = m.group("value")
        # the line carrying "Group : ..." starts with the quantity ("Weight percent")
        if any(matches) and texts[0] and not matches[0]:
            meta.setdefault("quantity", texts[0])
    header = [_text(c) for c in rows[h]]
    keep = [j for j, name in enumerate(header) if name]
    raw_names = [header[j] for j in keep]
    names = column_names(raw_names, [""] * len(raw_names))
    oxide_pos = [k for k, n in enumerate(raw_names) if _is_oxide_name(n)]
    data: list[list[Any]] = []
    for row in rows[h + 1 :]:
        if _is_footer(row):
            break
        cells = [row[j] if j < len(row) else None for j in keep]
        if all(is_blank(c) for c in cells):
            continue
        if [_text(c) for c in cells] == raw_names:
            continue  # header repeated on a later page
        if not any(_is_numeric(cells[k]) for k in oxide_pos):
            continue  # preamble line of a later page
        data.append(cells)
    columns = {}
    for k, name in enumerate(names):
        formula = name == "Total" or _is_formula(ALIASES.get(name, name))
        columns[name] = _column([r[k] for r in data], formula)
    df = pd.DataFrame(columns, columns=names)
    df.attrs["petro_source"] = {
        k: v for k, v in meta.items() if v is not None and str(v).strip() != ""
    }
    return df


def read_epma(
    path: str | os.PathLike[str], *, sheet: str | int | None = 0
) -> pd.DataFrame:
    """Read microprobe analyses from an Excel workbook.

    The header row is the first row with at least two oxide names, so any
    preamble above it is skipped; its ``Group : ...`` and ``Sample : ...``
    entries and the quantity line (``Weight percent``) are kept in
    ``attrs["petro_source"]``. The analyses end at a statistics footer
    (``Minimum``, ``Maximum``, ``Average``, ``Sigma``, ``No. of data``);
    blank rows and the preamble and header repeated on later pages are
    skipped. Column names and text cells are stripped of padding; oxide
    and ``Total`` columns are float (``"<dl"`` strings are kept).

    Args:
        path: ``.xlsx`` or ``.xls`` workbook.
        sheet: Sheet name or position (first sheet by default), or ``None``
            to read every sheet with analyses and stack them, with a
            ``Sheet`` column naming the source sheet. Sheets without an
            oxide header are then skipped with a warning.

    Returns:
        The analyses with a default ``RangeIndex``, ready for
        ``df.mineral`` and ``df.oxides``.
    """
    path = Path(path)
    if sheet is not None:
        with pd.ExcelFile(path, engine="calamine") as book:
            name = sheet if isinstance(sheet, str) else book.sheet_names[sheet]
            grid = book.parse(name, header=None)
        return parse_epma(grid, source={"file": path.name, "sheet": name})
    grids = pd.read_excel(path, sheet_name=None, header=None, engine="calamine")
    frames = []
    sheets: dict[str, dict[str, Any]] = {}
    for name, grid in grids.items():
        try:
            df = parse_epma(grid)
        except ValueError:
            warnings.warn(
                f"Sheet {name!r} has no oxide header; skipped",
                UserWarning,
                stacklevel=2,
            )
            continue
        sheets[name] = df.attrs["petro_source"]
        df.insert(0, "Sheet", name)
        frames.append(df)
    if not frames:
        msg = f"No sheet of {path.name} has a header row with oxide columns"
        raise ValueError(msg)
    out = pd.concat(frames, ignore_index=True, sort=False)
    out.attrs = {"petro_source": {"file": path.name, "sheets": sheets}}
    return out
