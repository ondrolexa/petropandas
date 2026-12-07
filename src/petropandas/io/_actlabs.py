"""Activation Laboratories (Actlabs) Excel reports (.xlsx and legacy .xls)."""

from __future__ import annotations

import os
import re
from collections.abc import Collection
from pathlib import Path
from typing import Any

import pandas as pd

from petropandas.io._common import (
    Analyte,
    canonical_name,
    finalize,
    is_blank,
    parse_dl,
    parse_unit,
)

#: Actlabs analyte names that differ from petropandas column names.
NAME_MAP: dict[str, str] = {}

_HEADER_LABELS = {
    "analyte symbol": "analyte",
    "unit symbol": "unit",
    "detection limit": "dl",
    "analysis method": "method",
    "package code": "package",
}
_META = re.compile(
    r"^(?P<key>report number|report date)\s*:\s*(?P<value>.*)$", re.IGNORECASE
)


def parse_actlabs(
    grid: pd.DataFrame,
    *,
    methods: Collection[str] | None = None,
    source: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Parse the cells of an Actlabs ``Results`` sheet.

    See `read_actlabs`; *grid* is the sheet read without a header
    (``header=None``), *source* extra metadata such as the file name.
    """
    meta: dict[str, Any] = {"lab": "Actlabs", **(source or {})}
    rows = grid.to_numpy(dtype=object).tolist()
    header: dict[str, int] = {}
    for i, row in enumerate(rows):
        first = "" if is_blank(row[0]) else str(row[0]).strip()
        m = _META.match(first)
        if m:
            key = "job" if m.group("key").lower() == "report number" else "date"
            meta[key] = m.group("value").strip()
            continue
        label = _HEADER_LABELS.get(first.lower())
        if label is not None:
            header[label] = i
        elif header:
            break  # first row after the header block
    if "analyte" not in header:
        msg = "No 'Analyte Symbol' row found; not an Actlabs Results sheet"
        raise ValueError(msg)
    start = max(header.values()) + 1

    def line(key: str) -> list[Any]:
        return rows[header[key]][1:] if key in header else []

    names, units, dls = line("analyte"), line("unit"), line("dl")
    meths, packages = line("method"), line("package")
    analytes = []
    for j, raw in enumerate(names):
        if is_blank(raw):
            continue
        method = meths[j] if j < len(meths) and not is_blank(meths[j]) else ""
        package = packages[j] if j < len(packages) else None
        analytes.append(
            (
                j,
                Analyte(
                    raw=str(raw).strip(),
                    name=canonical_name(raw, NAME_MAP),
                    unit=parse_unit(units[j]) if j < len(units) else None,
                    dl=parse_dl(dls[j]) if j < len(dls) else float("nan"),
                    method=str(method).strip(),
                ),
            )
        )
        if not is_blank(package):
            meta.setdefault("package", str(package).strip())
    samples: list[str] = []
    data: list[list[Any]] = []
    for row in rows[start:]:
        if is_blank(row[0]):
            continue
        cells = row[1:]
        samples.append(str(row[0]).strip())
        data.append([cells[j] if j < len(cells) else None for j, _ in analytes])
    return finalize(samples, data, [a for _, a in analytes], meta, methods)


def read_actlabs(
    path: str | os.PathLike[str],
    *,
    sheet: str | int = "Results",
    methods: Collection[str] | None = None,
) -> pd.DataFrame:
    """Read an Actlabs Excel report (``.xlsx`` or legacy ``.xls``).

    The header block (``Analyte Symbol``, ``Unit Symbol``, ``Detection
    Limit``, ``Analysis Method`` and, in older reports, ``Package Code``) is
    located by its labels, so the different layouts of report vintages are
    read alike. Only the ``Results`` sheet is read; the quality-control sheet
    is ignored.

    Args:
        path: Excel report as issued by Actlabs.
        sheet: Sheet with the sample results.
        methods: Keep only analytes measured by these methods, e.g.
            ``["FUS-ICP", "FUS-MS"]``. All by default.

    Returns:
        Samples indexed by ``"Sample"``, one column per analyte, carrying
        the report metadata in ``attrs`` (see `petropandas.io`).
    """
    path = Path(path)
    grid = pd.read_excel(path, sheet_name=sheet, header=None, engine="calamine")
    return parse_actlabs(grid, methods=methods, source={"file": path.name})
