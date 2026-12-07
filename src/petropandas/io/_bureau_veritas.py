"""Bureau Veritas (formerly ACME Analytical Laboratories) CSV reports."""

from __future__ import annotations

import csv
import os
from collections.abc import Collection, Sequence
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

#: Bureau Veritas analyte names that differ from petropandas column names.
NAME_MAP: dict[str, str] = {
    "TOT/C": "C",
    "TOT/S": "S",
    "Sum": "Total",
}

_HEADER_LABELS = ("method", "analyte", "unit", "mdl")
_QC_TYPES = {"rep", "std", "blk", "dup"}
_META_KEYS = {
    "client": "client",
    "file created": "date",
    "job number": "job",
    "number of samples": "n_samples",
    "project": "project",
    "received": "received",
    "shipment id": "shipment",
    "p.o. number": "po_number",
}


def parse_bureau_veritas(
    grid: Sequence[Sequence[Any]],
    *,
    methods: Collection[str] | None = None,
    source: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Parse the rows of a Bureau Veritas / ACME CSV report.

    See `read_bureau_veritas`; *grid* is the report as a list of rows of
    cells (strings), *source* extra metadata such as the file name.
    """
    rows = [list(r) for r in grid]
    meta: dict[str, Any] = dict(source or {})
    if rows and rows[0] and not is_blank(rows[0][0]):
        meta["lab"] = str(rows[0][0]).strip()
    header: dict[str, int] = {}
    start = None
    for i, row in enumerate(rows):
        first = str(row[0]).strip() if row else ""
        second = str(row[1]).strip().lower() if len(row) > 1 else ""
        if first.endswith(":") and first[:-1].lower() in _META_KEYS:
            value = str(row[1]).strip() if len(row) > 1 else ""
            meta[_META_KEYS[first[:-1].lower()]] = value
        elif first == "" and second in _HEADER_LABELS:
            header[second] = i
        elif first.lower() == "sample" and second == "type":
            start = i + 1
            break
    if "analyte" not in header:
        msg = "No ',Analyte,...' header row found; not a Bureau Veritas CSV report"
        raise ValueError(msg)
    if start is None:
        start = max(header.values()) + 1

    def line(key: str) -> list[Any]:
        return rows[header[key]][2:] if key in header else []

    names, units, dls, meths = (
        line("analyte"),
        line("unit"),
        line("mdl"),
        line("method"),
    )
    analytes = []
    for j, raw in enumerate(names):
        if is_blank(raw):
            continue
        analytes.append(
            (
                j,
                Analyte(
                    raw=str(raw).strip(),
                    name=canonical_name(raw, NAME_MAP),
                    unit=parse_unit(units[j]) if j < len(units) else None,
                    dl=parse_dl(dls[j]) if j < len(dls) else float("nan"),
                    method=str(meths[j]).strip() if j < len(meths) else "",
                ),
            )
        )
    samples: list[str] = []
    data: list[list[Any]] = []
    for row in rows[start:]:
        filled = [c for c in row if not is_blank(c)]
        if not filled:
            continue
        if len(filled) == 1 or is_blank(row[0]):
            break  # section line ("Pulp Duplicates", "Reference Materials")
        kind = str(row[1]).strip().lower() if len(row) > 1 else ""
        if kind in _QC_TYPES:
            continue
        cells = row[2:]
        samples.append(str(row[0]).strip())
        data.append([cells[j] if j < len(cells) else None for j, _ in analytes])
    return finalize(samples, data, [a for _, a in analytes], meta, methods)


def read_bureau_veritas(
    path: str | os.PathLike[str],
    *,
    methods: Collection[str] | None = None,
) -> pd.DataFrame:
    """Read a Bureau Veritas (formerly ACME) CSV report.

    Only the client samples are returned; quality-control rows (pulp
    duplicates, replicates, reference materials and blanks) are skipped.

    Args:
        path: CSV report as exported by Bureau Veritas / ACME.
        methods: Keep only analytes measured by these method codes, e.g.
            ``["LF200", "TC000"]``. All by default.

    Returns:
        Samples indexed by ``"Sample"``, one column per analyte, carrying
        the report metadata in ``attrs`` (see `petropandas.io`).
    """
    path = Path(path)
    with path.open(encoding="utf-8-sig", newline="") as f:
        grid = list(csv.reader(f))
    return parse_bureau_veritas(grid, methods=methods, source={"file": path.name})


read_acme = read_bureau_veritas
