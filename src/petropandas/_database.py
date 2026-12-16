"""Thin REST client for the PetroDB microprobe database.

Provides easy CRUD operations on projects, samples, grains, profiles and
analyses (spots, profile points and bulks) via the PetroDB HTTP API, version 2.

Usage::

    from petropandas import PetroDB

    db = PetroDB("https://petrodb.geoaltay.eu", "user", "password")
    project = db.projects(name="MyProject")
    sample = project.samples(name="DB250")
    df = sample.spots.df(mineral="Grt")
"""

from __future__ import annotations

import json
import logging
import math
import mimetypes
import os
import warnings
from collections.abc import Callable
from functools import cached_property
from importlib.metadata import version
from pathlib import Path
from typing import Any, Self
from urllib.parse import quote, urlencode

import pandas as pd
import requests

from petropandas import ima
from petropandas._core import _is_formula
from petropandas._units import canonical_unit, infer_unit, to_wt_factor

logger = logging.getLogger(__name__)

__all__ = [
    "APIError",
    "Analysis",
    "AnalysisRecords",
    "AnalyticalSession",
    "AuthError",
    "File",
    "Grain",
    "NotFoundError",
    "PermissionDeniedError",
    "PetroDB",
    "PetroDBError",
    "Profile",
    "Project",
    "ReadOnlyError",
    "Sample",
]


# ── exceptions ──────────────────────────────────────────────────────────


class PetroDBError(Exception):
    """Base exception for petrodb operations."""


class AuthError(PetroDBError):
    """Authentication failure."""


class APIError(PetroDBError):
    """API returned an error response."""


class NotFoundError(APIError):
    """Resource not found."""


class PermissionDeniedError(APIError):
    """The user's role does not allow the request."""


class ReadOnlyError(PetroDBError):
    """A mutating request was blocked because the client is read-only."""


# ── helpers ─────────────────────────────────────────────────────────────


# DataFrame columns that describe an analysis instead of measuring something,
# as `df()` writes them
_RECORD_COLUMNS = [
    "sample",
    "label",
    "mineral",
    "index",
    "kind",
    "session",
    "method",
    "grain",
    "setting",
    "pos_x",
    "pos_y",
    "pos_z",
    "distance",
    "point_no",
    "total",
    "quality",
    "comment",
]
# columns of instrument exports, matched regardless of case
_COMMENT_COLUMNS = ("comment", "notes", "note")
_POINT_NUMBER_COLUMNS = ("point_no", "no.")
_TOTAL_COLUMN = "total"
# left over from saving a DataFrame with its index
_JUNK_COLUMNS = ("level_0", "index")
# a column of 1 sigma uncertainties is named after the measured one
_UNCERTAINTY_SUFFIX = "_1s"
# the error correlation of two ratios is in a column "<a>|<b>_rho"
_CORRELATION_SUFFIX = "_rho"
_NOT_DETECTED = ("bdl", "b.d.l.", "n.d.", "<dl")

# record field -> DataFrame column of stage coordinates, in micrometres
_COORDINATES = {"x": "pos_x", "y": "pos_y", "z": "pos_z"}
_TO_MICROMETRES = {"um": 1.0, "µm": 1.0, "mm": 1000.0}

# what a batch upload does with records that already exist
_ON_CONFLICT = ("error", "skip", "overwrite")

# textural positions of grains, as the server names them
_SETTINGS = (
    "inclusion",
    "corona",
    "symplectite",
    "pseudomorph",
    "overgrowth",
    "vein",
    "matrix",
)

# names accepted for the analytical method of a session
_METHODS = {
    "empa": "EMPA",
    "epma": "EMPA",
    "sem": "SEM-EDS",
    "eds": "SEM-EDS",
    "sem-eds": "SEM-EDS",
    "la-icp-ms": "LA-ICP-MS",
    "sims": "SIMS",
    "tims": "TIMS",
    "icp-ms": "ICP-MS",
    "xrf": "XRF",
    "other": "other",
}

# largest page of analyses asked for at once
_PAGE = 5000


def _number(value: Any) -> float | None:
    """A finite number, or None."""
    try:
        number = float(value)
    except TypeError, ValueError:
        return None
    return number if math.isfinite(number) else None


def _split_rows(df: pd.DataFrame) -> list[dict]:
    """The record fields that hold the data and remarks of each row of *df*.

    Numbers go into ``values``, ``"<x"`` into ``below_dl``, ``<name>_1s``
    columns into ``uncertainties`` and comments, point numbers and totals into
    their fields. Other text goes into ``extra``, with a warning. Missing cells
    and negative concentrations are left out; zeros, and negative numbers in
    other columns, are kept.
    """
    df = df.drop(
        columns=[c for c in _RECORD_COLUMNS if c in df.columns]
        + [c for c in df.columns if str(c).lower() in _JUNK_COLUMNS],
        errors="ignore",
    )
    names = {str(c) for c in df.columns}
    uncertainty_of = {
        c: str(c).removesuffix(_UNCERTAINTY_SUFFIX)
        for c in df.columns
        if str(c).endswith(_UNCERTAINTY_SUFFIX)
        and str(c).removesuffix(_UNCERTAINTY_SUFFIX) in names
    }
    rows = []
    unread: set[str] = set()
    for row in df.to_dict(orient="records"):
        out: dict[str, Any] = {"values": {}}
        for column, value in row.items():
            if pd.isna(value) or (isinstance(value, str) and not value.strip()):
                continue
            name = str(column)
            number = _number(value)
            if name.endswith(_CORRELATION_SUFFIX) and "|" in name:
                if number is not None and -1 <= number <= 1:
                    pair = name.removesuffix(_CORRELATION_SUFFIX)
                    out.setdefault("correlations", {})[pair] = number
            elif column in uncertainty_of:
                if number is not None and number >= 0:
                    out.setdefault("uncertainties", {})[uncertainty_of[column]] = number
            elif number is not None:
                if not (number < 0 and _is_formula(name)):
                    out["values"][name] = number
            elif isinstance(value, str):
                text = value.strip()
                limit = _number(text[1:]) if text.startswith("<") else None
                if limit is not None and limit > 0:
                    out.setdefault("below_dl", {})[name] = limit
                elif text.lower() in _NOT_DETECTED:
                    out.setdefault("below_dl", {})[name] = None
                else:
                    out.setdefault("extra", {})[name] = text
                    unread.add(name)
            else:
                out.setdefault("extra", {})[name] = str(value)
                unread.add(name)
        rows.append(out)
    if unread:
        warnings.warn(
            f"Not numbers, stored aside from the values: {sorted(unread)}",
            UserWarning,
            stacklevel=4,
        )
    return rows


def _take_remarks(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Split the comment, point number, total and quality columns off *df*."""
    fields: list[dict] = [{} for _ in range(len(df))]
    used = []
    for column in df.columns:
        lower = str(column).lower()
        if lower in _COMMENT_COLUMNS:
            for field, value in zip(fields, df[column].tolist()):
                if not pd.isna(value) and str(value).strip():
                    text = str(value).strip()
                    old = field.get("comment")
                    field["comment"] = f"{old}; {text}" if old else text
        elif lower in _POINT_NUMBER_COLUMNS:
            for field, value in zip(fields, df[column].tolist()):
                if (number := _number(value)) is not None:
                    field["point_no"] = int(number)
        elif lower == _TOTAL_COLUMN:
            for field, value in zip(fields, df[column].tolist()):
                if (number := _number(value)) is not None:
                    field["reported_total"] = number
        elif lower == "quality":
            for field, value in zip(fields, df[column].tolist()):
                if not pd.isna(value):
                    field["quality"] = str(value)
        else:
            continue
        used.append(column)
    return df.drop(columns=used), fields


def _read_setting(position: str) -> tuple[str, str | None]:
    """Setting and host mineral of a textural position such as
    ``"Inclusion in kyanite"``."""
    text = position.lower()
    setting = next((s for s in _SETTINGS if s in text), "other")
    host = None
    if " in " in text:
        try:
            host = ima.symbol(text.rsplit(" in ", 1)[1].strip())
        except ima.UnknownMineralError:
            pass
    return setting, host


def _text_cells(df: pd.DataFrame, name: str) -> tuple[str | None, list[str | None]]:
    """The column of *df* called *name* in any case, and its cells."""
    column = next((c for c in df.columns if str(c).lower() == name), None)
    if column is None:
        return None, [None] * len(df)
    return column, _text_column(df[column])


def _given_mineral(text: str, stacklevel: int = 3) -> str | None:
    """Symbol of a mineral typed by the user, or None if it is not known.

    A misspelled name is corrected with a warning, attributed `stacklevel`
    frames up.
    """
    try:
        match = ima.resolve(text, fuzzy=True)
    except ima.UnknownMineralError:
        return None
    if match.how == "typo":
        warnings.warn(
            f"Mineral {text!r} read as {match.name} ({match.symbol})",
            UserWarning,
            stacklevel=stacklevel,
        )
    return match.symbol


def _upload_minerals(
    minerals: list[str | None], allow_custom: bool
) -> list[str | None]:
    """Symbols to store for the minerals of an upload.

    Raises:
        ValueError: If a mineral is not known and `allow_custom` is False.
    """
    symbols: dict[str, str] = {}
    unknown = []
    for text in dict.fromkeys(m for m in minerals if m):
        symbol = _given_mineral(text, stacklevel=4)
        if symbol is not None:
            symbols[text] = symbol
        elif allow_custom:
            symbols[text] = text
        else:
            unknown.append(str(ima.UnknownMineralError(text, ima.suggest(text))))
    if unknown:
        raise ValueError(
            "; ".join(unknown)
            + " (allow_custom_mineral=True stores unknown names as typed)"
        )
    return [symbols[m] if m else None for m in minerals]


def _stored_mineral(value: Any) -> Any:
    """Symbol of a stored mineral name; anything unknown is left as it is."""
    if isinstance(value, str):
        try:
            return ima.symbol(value)
        except ima.UnknownMineralError:
            pass
    return value


def _mineral_matcher(mineral: str) -> Callable[[Any], bool]:
    """Test whether a stored mineral is the one the user asks for."""
    wanted = _given_mineral(mineral, stacklevel=4) or mineral
    return lambda stored: _stored_mineral(stored) == wanted


def _text_column(column: pd.Series) -> list[str | None]:
    """Cells of a label or mineral column as stripped strings, empty ones as None."""
    return [None if pd.isna(v) else str(v).strip() for v in column]


# server name of column metadata -> DataFrame.attrs key
_META_ATTRS = {
    "units": "petro_part_units",
    "detection_limits": "petro_dl",
    "methods": "petro_methods",
}


def _upload_positions(df: pd.DataFrame, unit: str) -> list[dict]:
    """Position fields of each row of *df*, in micrometres.

    Raises:
        ValueError: If *unit* is not a supported length unit.
    """
    if unit not in _TO_MICROMETRES:
        raise ValueError(
            f"Unknown position unit {unit!r}; use one of {list(_TO_MICROMETRES)}"
        )
    columns = _COORDINATES | {"distance": "distance"}
    rows: list[dict] = [{} for _ in range(len(df))]
    for field, column in columns.items():
        if column in df.columns:
            for row, value in zip(rows, df[column].tolist()):
                if not pd.isna(value):
                    row[field] = float(value) * _TO_MICROMETRES[unit]
    return rows


def _distances(records: list[dict]) -> list[float | None]:
    """Distance of each profile point along its profile.

    The stored distances of a profile are used if it has any; otherwise they
    are measured along x/y, provided every point has both.
    """
    profiles: dict[int, list[int]] = {}
    for i, record in enumerate(records):
        if record.get("profile_id") is not None:
            profiles.setdefault(record["profile_id"], []).append(i)
    distances: list[float | None] = [record.get("distance") for record in records]
    for members in profiles.values():
        members.sort(key=lambda i: records[i]["point_index"])
        points = [records[i] for i in members]
        if any(p.get("distance") is not None for p in points):
            continue
        if all(p.get("x") is not None and p.get("y") is not None for p in points):
            total = 0.0
            for position, i in enumerate(members):
                if position:
                    a, b = points[position - 1], points[position]
                    total += math.hypot(b["x"] - a["x"], b["y"] - a["y"])
                distances[i] = total
    return distances


def _session_meta(session: dict) -> dict[str, dict]:
    """Units, detection limits and methods of the channels of a session."""
    channels = session.get("channels") or []
    keys = {"units": "unit", "detection_limits": "detection_limit", "methods": "method"}
    return {
        key: {c["name"]: c[field] for c in channels if c.get(field) is not None}
        for key, field in keys.items()
    }


def _upload_meta(attrs: dict, columns: set[str], session: dict) -> dict | None:
    """Column metadata in *attrs* that the session does not already say."""
    said = _session_meta(session)
    given = {
        key: {c: v for c, v in (attrs.get(attr) or {}).items() if c in columns}
        for key, attr in _META_ATTRS.items()
    }
    given["units"] = {c: canonical_unit(u) for c, u in given["units"].items()}
    given["detection_limits"] = {
        c: float(v)
        for c, v in given["detection_limits"].items()
        if math.isfinite(v) and v > 0
    }
    own_unit = {c for c, u in given["units"].items() if said["units"].get(c) != u}
    meta = {}
    for key, values in given.items():
        meta[key] = {
            c: v
            for c, v in values.items()
            # a limit in another unit than the session's must be repeated
            if said[key].get(c) != v or (key == "detection_limits" and c in own_unit)
        }
    return meta if any(meta.values()) else None


def _record_meta(record: dict, session: dict) -> dict[str, dict]:
    """Column metadata of one record: its own on top of the session's."""
    said = _session_meta(session)
    own = record.get("overrides") or {}
    meta = {key: {**said[key], **(own.get(key) or {})} for key in _META_ATTRS}
    # limits taken from the session are in the session's unit
    for column, unit in (own.get("units") or {}).items():
        limit = said["detection_limits"].get(column)
        if limit is not None and column not in (own.get("detection_limits") or {}):
            was = said["units"].get(column) or infer_unit(column)
            meta["detection_limits"][column] = (
                limit * to_wt_factor(was) / to_wt_factor(unit)
            )
    return meta


def _rescale(value: Any, factor: float) -> Any:
    """A number or ``"<x"`` string times *factor*; other values unchanged."""
    if isinstance(value, (int, float)):
        return value * factor
    if isinstance(value, str) and value.startswith("<"):
        try:
            return f"<{float(value[1:]) * factor:.12g}"
        except ValueError:
            return value
    return value


def _unify_meta(
    values: list[dict], metas: list[dict], uncertainties: list[dict]
) -> dict[str, dict]:
    """One unit, limit and method per column, for ``DataFrame.attrs``.

    Values and uncertainties in other units than the first record's are
    converted in place.
    """
    attrs: dict[str, dict] = {attr: {} for attr in _META_ATTRS.values()}
    for column in dict.fromkeys(c for row in values for c in row):
        rows = [i for i, row in enumerate(values) if column in row]
        units = [metas[i]["units"].get(column) for i in rows]
        limits = [metas[i]["detection_limits"].get(column) for i in rows]
        methods = {metas[i]["methods"].get(column) for i in rows}
        if any(units):
            units = [u or infer_unit(column) for u in units]
            target = units[0]
            if len(set(units)) > 1:
                warnings.warn(
                    f"{column} is stored in {sorted(set(units))}, "
                    f"converted to {target}",
                    UserWarning,
                    stacklevel=4,
                )
            for position, (i, unit) in enumerate(zip(rows, units)):
                if unit != target:
                    factor = to_wt_factor(unit) / to_wt_factor(target)
                    values[i][column] = _rescale(values[i][column], factor)
                    if column in uncertainties[i]:
                        uncertainties[i][column] *= factor
                    if limits[position] is not None:
                        limits[position] *= factor
            attrs["petro_part_units"][column] = target
        if any(limit is not None for limit in limits):
            if all(
                limit is not None and math.isclose(limit, limits[0] or 0)
                for limit in limits
            ):
                attrs["petro_dl"][column] = limits[0]
            else:
                warnings.warn(
                    f"{column} has differing detection limits, left out of attrs",
                    UserWarning,
                    stacklevel=4,
                )
        if len(methods) == 1 and None not in methods:
            attrs["petro_methods"][column] = methods.pop()
    return {key: value for key, value in attrs.items() if value}


def _records_frame(
    db: _PetroAPI,
    project_id: int,
    records: list[dict],
    cols: list[str],
) -> pd.DataFrame:
    """DataFrame of analyses, indexed by their IDs, with column metadata.

    `cols` are the record columns always given; others are added when any
    record has something to show in them.
    """
    sessions = [
        db.sessions(project_id)[r["session_id"]]
        if r.get("session_id") is not None
        else {}
        for r in records
    ]
    values = []
    for r in records:
        row = dict(r["values"])
        for name, limit in (r.get("below_dl") or {}).items():
            row[name] = "n.d." if limit is None else f"<{limit:.12g}"
        values.append(row)
    uncertainties = [dict(r.get("uncertainties") or {}) for r in records]
    attrs = _unify_meta(
        values,
        [_record_meta(r, s) for r, s in zip(records, sessions)],
        uncertainties,
    )
    res = pd.DataFrame(dict(enumerate(values))).T.infer_objects()
    res.index = pd.Index([r["id"] for r in records])
    for name in dict.fromkeys(n for row in uncertainties for n in row):
        res[name + _UNCERTAINTY_SUFFIX] = pd.Series(
            [row.get(name) for row in uncertainties], index=res.index, dtype=float
        )

    def column(items: list) -> pd.Series:
        return pd.Series(items, index=res.index)

    correlations = [r.get("correlations") or {} for r in records]
    for pair in dict.fromkeys(p for row in correlations for p in row):
        res[pair + _CORRELATION_SUFFIX] = pd.Series(
            [row.get(pair) for row in correlations], index=res.index, dtype=float
        )

    res["sample"] = column([r.get("sample_name") for r in records])
    for col in cols:
        if col == "session":
            res[col] = [s.get("name") for s in sessions]
        elif col == "method":
            res[col] = [s.get("method") for s in sessions]
        elif col == "label":
            # a profile point is known by the label of its profile
            res[col] = [r.get("profile_label") or r.get("label") for r in records]
        elif col == "index":
            res[col] = [r.get("point_index") for r in records]
        else:
            res[col] = [r.get(col) for r in records]

    grain_ids = [r.get("grain_id") for r in records]
    if any(g is not None for g in grain_ids):
        grains = db.grains(
            project_id, {r["sample_id"] for r in records if r.get("grain_id")}
        )
        res["grain"] = [grains.get(g, {}).get("label") for g in grain_ids]
        res["setting"] = [grains.get(g, {}).get("setting") for g in grain_ids]
    for field, name in (
        ("comment", "comment"),
        ("point_no", "point_no"),
        ("reported_total", "total"),
    ):
        items = [r.get(field) for r in records]
        if any(v is not None for v in items):
            res[name] = column(items)
    if any(r.get("quality", "ok") != "ok" for r in records):
        res["quality"] = [r.get("quality", "ok") for r in records]
    for field, name in _COORDINATES.items():
        if any(r.get(field) is not None for r in records):
            res[name] = pd.Series(
                [r.get(field) for r in records], index=res.index, dtype=float
            )
    distances = _distances(records)
    if any(d is not None for d in distances):
        res["distance"] = pd.Series(distances, index=res.index, dtype=float)

    res.attrs.update(attrs)
    imports = {r.get("import_id") for r in records}
    if len(imports) == 1 and None not in imports:
        source = db.imports(project_id).get(imports.pop(), {}).get("source")
        if source:
            res.attrs["petro_source"] = source
    return res


def _session_data(
    db: _PetroAPI, project_id: int, session: AnalyticalSession | int | None
) -> tuple[int | None, dict]:
    """ID and attributes of a session given as an object or an ID."""
    if session is None:
        return None, {}
    if isinstance(session, AnalyticalSession):
        return session.id, session.data
    return session, db.sessions(project_id).get(session, {})


def _search_path(base: str, parameter: str, value: str) -> str:
    """Path that searches *base* for a name or label.

    A value containing ``/`` cannot be a path segment, so it is passed as the
    query *parameter* instead.
    """
    if "/" in value:
        return f"{base}?{urlencode({parameter: value})}"
    return f"{base}/{quote(value, safe='')}"


def _upload_query(on_conflict: str, allow_custom_mineral: bool) -> str:
    """Query string of an upload.

    Raises:
        ValueError: If *on_conflict* is not a supported mode.
    """
    if on_conflict not in _ON_CONFLICT:
        raise ValueError(
            f"Unknown on_conflict {on_conflict!r}; use one of {list(_ON_CONFLICT)}"
        )
    query = {} if on_conflict == "error" else {"on_conflict": on_conflict}
    if allow_custom_mineral:
        query["allow_custom_mineral"] = "true"
    return f"?{urlencode(query)}" if query else ""


def _query_analyses(db: _PetroAPI, project_id: int, **filters: Any) -> list[dict]:
    """All analyses of a project that pass the filters, page by page."""
    query = {k: v for k, v in filters.items() if v is not None}
    query["limit"] = _PAGE
    records: list[dict] = []
    while True:
        page = db._check(
            db.get(f"/analyses/{project_id}?{urlencode(query, doseq=True)}"),
            "Analyses not found",
        )
        records += page["items"]
        if not page["next"]:
            return records
        query["after"] = page["next"]


def _read_dotenv(path: Path) -> dict[str, str]:
    """Parse a simple KEY=VALUE .env file.

    Blank lines and lines starting with ``#`` are ignored.

    Args:
        path: Path to the .env file.

    Returns:
        Mapping of variable name to value, or empty if *path* doesn't exist.
    """
    if not path.is_file():
        return {}
    values = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        values[key.strip()] = val.strip().strip("'\"")
    return values


def _resolve_setting(
    value: str | None, env_var: str, dotenv: dict[str, str]
) -> str | None:
    """Fill in a missing setting from an env var, then a parsed .env file."""
    return (
        value if value is not None else os.environ.get(env_var) or dotenv.get(env_var)
    )


def _resolve_connection(
    api_url: str | None, username: str | None, password: str | None
) -> tuple[str | None, str | None, str | None]:
    """Fill in missing connection settings from env vars, then a .env file.

    Checks (in order) the given value, the ``PETRODBAPI``/``PETRODBUSER``/
    ``PETRODBPASSWORD`` environment variables, then a ``.env`` file in the
    current working directory.

    Args:
        api_url: Base URL of the PetroDB server, or None to resolve it.
        username: Auth username, or None to resolve it.
        password: Auth password, or None to resolve it.

    Returns:
        Tuple of (api_url, username, password), each possibly still None if
        unresolved.
    """
    if api_url is not None and username is not None and password is not None:
        return api_url, username, password
    dotenv = _read_dotenv(Path(".env"))
    return (
        _resolve_setting(api_url, "PETRODBAPI", dotenv),
        _resolve_setting(username, "PETRODBUSER", dotenv),
        _resolve_setting(password, "PETRODBPASSWORD", dotenv),
    )


# ── low-level HTTP transport ────────────────────────────────────────────


_MUTATING_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})


class _PetroAPI:
    """Low-level HTTP client for the PetroDB REST API.

    Args:
        api_url: Base URL of the PetroDB server. If None, resolved from the
            ``PETRODBAPI`` environment variable, then a ``.env`` file in the
            current working directory.
        username: Auth username. If None, resolved from the ``PETRODBUSER``
            environment variable, then a ``.env`` file in the current
            working directory.
        password: Auth password. If None, resolved from the
            ``PETRODBPASSWORD`` environment variable, then a ``.env`` file
            in the current working directory.
        timeout: Request timeout in seconds.
        read_only: If True (default), block any POST/PUT/PATCH/DELETE request with
            [`ReadOnlyError`][petropandas._database.ReadOnlyError] before it reaches the network. Authentication
            (login/re-login) is unaffected.

    Raises:
        AuthError: If api_url/username/password can't be resolved, or if
            authentication fails.
    """

    def __init__(
        self,
        api_url: str | None = None,
        username: str | None = None,
        password: str | None = None,
        timeout: int = 30,
        read_only: bool = True,
    ):
        api_url, username, password = _resolve_connection(api_url, username, password)
        if api_url is None or username is None or password is None:
            raise AuthError(
                "api_url/username/password not given and none found in "
                "PETRODBAPI/PETRODBUSER/PETRODBPASSWORD environment "
                "variables or a .env file"
            )
        self._session = requests.Session()
        self._api_url = api_url.rstrip("/")
        self._username = username
        self._password = password
        self._timeout = timeout
        self._read_only = read_only
        self._token: str | None = None
        self._login()

    def _login(self) -> None:
        response = self._session.post(
            f"{self._api_url}/token",
            data={"username": self._username, "password": self._password},
            timeout=self._timeout,
        )
        if response.ok:
            self._token = response.json().get("access_token")
            logger.info("Authenticated to petrodb at %s", self._api_url)
        else:
            raise AuthError(f"Authentication failed (HTTP {response.status_code})")

    def _reauthenticate(self) -> bool:
        """Attempt to refresh the JWT token."""
        try:
            self._login()
            return True
        except AuthError:
            return False

    def _authorize(self) -> dict[str, str]:
        if self._token is None:
            raise AuthError("Not logged in")
        return {"Authorization": f"Bearer {self._token}"}

    def _request(
        self,
        method: str,
        path: str,
        json_data: dict | list | None = None,
        **options: Any,
    ) -> requests.Response:
        if self._read_only and method.upper() in _MUTATING_METHODS:
            msg = (
                f"Cannot {method.upper()} {path} — client is read-only (read_only=True)"
            )
            raise ReadOnlyError(msg)
        if method.upper() in _MUTATING_METHODS:
            self.forget_cache()
        headers = self._authorize()
        url = f"{self._api_url}/api/v2{path}"
        kwargs: dict = {"headers": headers, "timeout": self._timeout}
        if json_data is not None:
            kwargs["json"] = json_data
        kwargs.update(options)

        http_method = getattr(self._session, method.lower())
        response = http_method(url, **kwargs)

        if response.status_code == 401:
            logger.info("Token expired, re-authenticating...")
            if not self._reauthenticate():
                raise AuthError("Token expired and re-authentication failed")
            headers = self._authorize()
            kwargs["headers"] = headers
            for _, stream, *_ in kwargs.get("files", {}).values():
                stream.seek(0)
            response = http_method(url, **kwargs)

        return response

    def _cached(self, key: tuple, path: str, message: str) -> dict[int, dict]:
        """Records at *path* by ID, fetched once until something is changed."""
        cache = self.__dict__.setdefault("_cache", {})
        if key not in cache:
            cache[key] = {
                record["id"]: record for record in self._check(self.get(path), message)
            }
        return cache[key]

    def sessions(self, project_id: int) -> dict[int, dict]:
        """Analytical sessions of a project by ID."""
        return self._cached(
            ("sessions", project_id), f"/sessions/{project_id}", "Sessions not found"
        )

    def imports(self, project_id: int) -> dict[int, dict]:
        """Imports of a project by ID."""
        return self._cached(
            ("imports", project_id), f"/imports/{project_id}", "Imports not found"
        )

    def grains(self, project_id: int, sample_ids: set[int]) -> dict[int, dict]:
        """Grains of the samples by ID."""
        grains: dict[int, dict] = {}
        for sample_id in sorted(sample_ids):
            grains |= self._cached(
                ("grains", sample_id),
                f"/grains/{project_id}/{sample_id}",
                "Grains not found",
            )
        return grains

    def forget_cache(self) -> None:
        self.__dict__.pop("_cache", None)

    def get(self, path: str, **options: Any) -> requests.Response:
        """Send an authenticated GET request."""
        return self._request("GET", path, **options)

    def upload(self, path: str, fields: dict, file: Path) -> requests.Response:
        """Send an authenticated multipart POST request with a file."""
        media_type = mimetypes.guess_type(file.name)[0] or "application/octet-stream"
        with file.open("rb") as stream:
            return self._request(
                "POST",
                path,
                data=fields,
                files={"file": (file.name, stream, media_type)},
            )

    def post(self, path: str, data: dict | list) -> requests.Response:
        """Send an authenticated POST request with JSON body."""
        return self._request("POST", path, json_data=data)

    def put(self, path: str, data: dict) -> requests.Response:
        """Send an authenticated PUT request with JSON body."""
        return self._request("PUT", path, json_data=data)

    def patch(self, path: str, data: dict) -> requests.Response:
        """Send an authenticated PATCH request with JSON body."""
        return self._request("PATCH", path, json_data=data)

    def delete(self, path: str) -> requests.Response:
        """Send an authenticated DELETE request."""
        return self._request("DELETE", path)

    def _check(
        self, response: requests.Response, default_msg: str = "Unknown error"
    ) -> Any:
        """Validate a response and return its JSON body.

        Returns None for ``204 No Content``, the server's reply to a delete.

        Raises:
            NotFoundError: If the server answers 404 with a JSON body.
            PermissionDeniedError: If the server answers 403 with a JSON body.
            APIError: If the response is not successful.
        """
        status, url = response.status_code, response.url
        if status == 204:
            return None
        try:
            body = response.json()
        except requests.JSONDecodeError:
            text = response.text.strip()[:200] or "<empty body>"
            msg = f"{default_msg}: non-JSON response (HTTP {status}) from {url}: {text}"
            logger.error("API error: %s", msg)
            raise APIError(msg) from None
        if response.ok:
            return body
        detail = (
            body.get("detail", default_msg) if isinstance(body, dict) else default_msg
        )
        logger.error("API error: %s (status %s, %s)", detail, status, url)
        errors = {403: PermissionDeniedError, 404: NotFoundError}
        error = errors.get(status, APIError)
        raise error(detail)


# ── high-level facade ───────────────────────────────────────────────────


class PetroDB:
    """High-level access to an online PetroDB instance.

    Args:
        api_url: Base URL of the PetroDB server. If None, resolved from the
            ``PETRODBAPI`` environment variable, then a ``.env`` file in the
            current working directory.
        username: Auth username. If None, resolved from the ``PETRODBUSER``
            environment variable, then a ``.env`` file in the current
            working directory.
        password: Auth password. If None, resolved from the
            ``PETRODBPASSWORD`` environment variable, then a ``.env`` file
            in the current working directory.
        timeout: Request timeout in seconds.
        read_only: If True (default), any create/update/delete call raises
            [`ReadOnlyError`][petropandas._database.ReadOnlyError] instead of reaching the network. Pass
            ``read_only=False`` to allow database mutations.

    Raises:
        AuthError: If api_url/username/password can't be resolved, or if
            authentication fails.

    Example::

        with PetroDB("https://petrodb.geoaltay.eu", "user", "pass") as db:
            for project in db.projects():
                print(project.name)

        # allow writes
        with PetroDB(url, user, pw, read_only=False) as db:
            db.create_project("New project")

        # resolved from PETRODBAPI/PETRODBUSER/PETRODBPASSWORD env vars or .env
        with PetroDB() as db:
            ...
    """

    def __init__(
        self,
        api_url: str | None = None,
        username: str | None = None,
        password: str | None = None,
        timeout: int = 30,
        read_only: bool = True,
    ):
        self._db = _PetroAPI(api_url, username, password, timeout, read_only=read_only)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self._db._session.close()

    def __repr__(self) -> str:
        return "PetroDB"

    def _check(
        self, response: requests.Response, default_msg: str = "Unknown error"
    ) -> Any:
        return self._db._check(response, default_msg)

    def projects(self, name: str | None = None) -> Project | list[Project]:
        """List or search projects.

        Args:
            name: If given, search for a project by name.

        Returns:
            A single [`Project`][petropandas._database.Project] if *name* is given, otherwise a list.

        Raises:
            NotFoundError: If no matching project was found.
        """
        if name is not None:
            return Project(
                self._db,
                project=self._check(
                    self._db.get(_search_path("/search/project", "name", name)),
                    "Project not found",
                ),
            )
        return [
            Project(self._db, project=p)
            for p in self._check(self._db.get("/projects/"), "Projects not found")
        ]

    def change_password(self, current_password: str, new_password: str) -> None:
        """Change the password of the logged-in user.

        Args:
            current_password: The password in use now.
            new_password: The new one, at least 12 characters.

        Raises:
            APIError: If the server rejects the change.
        """
        self._check(
            self._db.put(
                "/user/me/password",
                {
                    "current_password": current_password,
                    "new_password": new_password,
                },
            ),
            "Password not changed",
        )
        self._db._password = new_password  # used to log in again

    def create_project(self, name: str, description: str = "") -> Project:
        """Create a new project.

        Args:
            name: Project name.
            description: Optional description.

        Returns:
            The created [`Project`][petropandas._database.Project].

        Raises:
            APIError: If creation failed.
        """
        return Project(
            self._db,
            project=self._check(
                self._db.post("/project/", {"name": name, "description": description}),
                "Project not created",
            ),
        )


# ── entity classes ──────────────────────────────────────────────────────


class _Entity:
    """Shared id/payload/CRUD boilerplate for PetroDB entity wrappers.

    Subclasses set ``_resource_name`` (used in default error messages) and
    override the ``_url`` property with this entity's API path.
    """

    _db: _PetroAPI
    data: dict[str, Any]
    _resource_name: str = "Resource"

    @property
    def id(self) -> int:
        """Entity ID."""
        return self.data["id"]

    @property
    def _payload(self) -> dict:
        """Entity data excluding the ID field."""
        return {k: v for k, v in self.data.items() if k != "id"}

    @property
    def _url(self) -> str:
        """API path for this entity instance. Overridden by subclasses."""
        raise NotImplementedError

    def _check(self, response: requests.Response, default_msg: str) -> Any:
        return self._db._check(response, default_msg)

    def delete(self) -> None:
        """Delete this entity."""
        self._check(self._db.delete(self._url), f"{self._resource_name} not deleted")

    def update(self) -> dict:
        """Update this entity in the database."""
        return self._check(
            self._db.put(self._url, self._payload), f"{self._resource_name} not updated"
        )


class AnalyticalSession(_Entity):
    """How a set of analyses was made: date, instrument, channels and so on.

    Edit `data` and call `update()` to change it.

    Attributes:
        data: Raw session attributes from the API.
    """

    _resource_name = "Session"

    def __init__(self, db: _PetroAPI, project_id: int, session: dict):
        self._db = db
        self._project_id = project_id
        self.data = dict(session)

    def __repr__(self) -> str:
        return f"{self.name}"

    @property
    def _url(self) -> str:
        return f"/session/{self._project_id}/{self.id}"

    @property
    def name(self) -> str:
        """Session name."""
        return self.data["name"]


class Project(_Entity):
    """A PetroDB project.

    Attributes:
        data: Raw project attributes from the API.
    """

    _resource_name = "Project"

    def __init__(self, db: _PetroAPI, project: dict):
        self._db = db
        self.data = dict(project)
        self._project_id: int = self.data["id"]

    def __repr__(self) -> str:
        return f"{self.name}"

    @property
    def _url(self) -> str:
        return f"/project/{self._project_id}"

    @property
    def name(self) -> str:
        """Project name."""
        return self.data["name"]

    @name.setter
    def name(self, name: str) -> None:
        self.data["name"] = name

    @property
    def description(self) -> str | None:
        """Project description."""
        return self.data["description"]

    @description.setter
    def description(self, desc: str | None) -> None:
        self.data["description"] = desc

    def samples(self, name: str | None = None) -> Sample | list[Sample]:
        """List or search samples within this project.

        Args:
            name: If given, search for a sample by name.

        Returns:
            A single [`Sample`][petropandas._database.Sample] if *name* is given, otherwise a list.
        """
        if name is not None:
            return Sample(
                self._db,
                self._project_id,
                sample=self._check(
                    self._db.get(
                        _search_path(f"/search/sample/{self._project_id}", "name", name)
                    ),
                    "Sample not found",
                ),
            )
        return [
            Sample(self._db, self._project_id, sample=s)
            for s in self._check(
                self._db.get(f"/samples/{self._project_id}"), "Samples not found"
            )
        ]

    def create_sample(
        self,
        name: str,
        description: str = "",
        latitude: float | None = None,
        longitude: float | None = None,
        locality: str | None = None,
        lithology: str | None = None,
        igsn: str | None = None,
        **info: Any,
    ) -> Sample:
        """Create a new sample in this project.

        Args:
            name: Sample name, unique in the project.
            description: Free text.
            latitude: WGS84 latitude in degrees.
            longitude: WGS84 longitude in degrees.
            locality: Where the sample was taken.
            lithology: Rock type.
            igsn: International Generic Sample Number or another identifier.
            **info: Further fields: ``elevation_m``, ``unit``,
                ``collected_on`` (``"YYYY-MM-DD"``), ``collector``,
                ``is_reference`` (a reference material) and ``extra``.
        """
        info |= {
            "latitude": latitude,
            "longitude": longitude,
            "locality": locality,
            "lithology": lithology,
            "igsn": igsn,
        }
        return Sample(
            self._db,
            self._project_id,
            sample=self._check(
                self._db.post(
                    f"/sample/{self._project_id}",
                    {"name": name, "description": description}
                    | {k: v for k, v in info.items() if v is not None},
                ),
                "Sample not created",
            ),
        )

    def analyses(
        self,
        kind: str | None = None,
        mineral: str | None = None,
        setting: str | None = None,
        session: AnalyticalSession | int | None = None,
        quality: str | None = None,
        where: list[str] | None = None,
    ) -> AnalysisRecords:
        """Analyses of the project that pass all the filters given.

        Args:
            kind: ``"spot"``, ``"profile"`` or ``"bulk"``.
            mineral: Mineral name or abbreviation.
            setting: Textural setting of the grain, e.g. ``"inclusion"``.
            session: Analytical session.
            quality: ``"ok"``, ``"suspect"`` or ``"rejected"``.
            where: Conditions on measured values, such as ``"SiO2:gt:45"``,
                with ``gt``, ``ge``, ``lt``, ``le`` or ``eq``.

        Examples:
            >>> project.analyses(mineral="Grt", setting="inclusion").df()  # doctest: +SKIP
        """
        if mineral is not None:
            mineral = _given_mineral(mineral) or mineral
        if isinstance(session, AnalyticalSession):
            session = session.id
        return _records(
            self._db,
            self._project_id,
            kind=kind,
            mineral=mineral,
            setting=setting,
            session_id=session,
            quality=quality,
            where=where,
        )

    @cached_property
    def spots(self) -> AnalysisRecords:
        """All spots of the project."""
        return _records(
            self._db, self._project_id, ["label", "mineral", "session"], kind="spot"
        )

    @cached_property
    def bulks(self) -> AnalysisRecords:
        """All bulk analyses of the project."""
        return _records(
            self._db, self._project_id, ["label", "session", "method"], kind="bulk"
        )

    def reset(self) -> None:
        """Reset cached properties to access updated data."""
        self._db.forget_cache()
        self.__dict__.pop("spots", None)
        self.__dict__.pop("bulks", None)

    def sessions(
        self, name: str | None = None
    ) -> AnalyticalSession | list[AnalyticalSession]:
        """List the analytical sessions of this project, or find one by name.

        Raises:
            NotFoundError: If there is no session called *name*.
        """
        found = [
            AnalyticalSession(self._db, self._project_id, s)
            for s in self._check(
                self._db.get(f"/sessions/{self._project_id}"), "Sessions not found"
            )
            if name is None or s["name"] == name
        ]
        if name is None:
            return found
        if not found:
            raise NotFoundError(f"Session {name!r} not found")
        return found[0]

    def create_session(
        self,
        name: str,
        analysis_date: str | None = None,
        method: str | None = None,
        instrument: str | None = None,
        analyst: str | None = None,
        comment: str | None = None,
        units: dict[str, str] | None = None,
        detection_limits: dict[str, float] | None = None,
        methods: dict[str, str] | None = None,
        laboratory: str | None = None,
        conditions: dict | None = None,
        channels: list[dict] | None = None,
    ) -> AnalyticalSession:
        """Create an analytical session that analyses can point to.

        Args:
            name: Session name, unique in the project.
            analysis_date: Date as ``"YYYY-MM-DD"``.
            method: ``"EMPA"``, ``"SEM-EDS"``, ``"LA-ICP-MS"``, ``"SIMS"``,
                ``"TIMS"``, ``"ICP-MS"``, ``"XRF"`` or ``"other"``.
            instrument: Instrument used.
            analyst: Who measured.
            comment: Free text.
            units: Unit of columns: wt%, ppm, ppb, ppt or fraction.
            detection_limits: Detection limit of columns, in their unit.
            methods: Method code of columns.
            laboratory: Where the analyses were made.
            conditions: Instrument settings, e.g.
                ``{"accelerating_voltage_kV": 15, "beam_current_nA": 20}``.
            channels: Columns described in full, with ``name`` and any of
                ``quantity`` (``"concentration"``, ``"ratio"``, ``"age"``,
                ``"other"``), ``unit``, ``detection_limit``, ``method``,
                ``standard`` and ``isotope``. They go before `units`,
                `detection_limits` and `methods`.

        Raises:
            ValueError: If the method is not known.
        """
        if method is not None:
            if method.lower() not in _METHODS:
                raise ValueError(
                    f"Unknown method {method!r}; use one of "
                    f"{sorted(set(_METHODS.values()))}"
                )
            method = _METHODS[method.lower()]
        described = {c["name"]: dict(c) for c in channels or []}
        for field, given in (
            ("unit", units),
            ("detection_limit", detection_limits),
            ("method", methods),
        ):
            for column, value in (given or {}).items():
                described.setdefault(column, {"name": column}).setdefault(field, value)
        data = {
            "name": name,
            "analysis_date": analysis_date,
            "method": method,
            "instrument": instrument,
            "laboratory": laboratory,
            "analyst": analyst,
            "comment": comment,
            "conditions": conditions,
            "channels": list(described.values()),
        }
        return AnalyticalSession(
            self._db,
            self._project_id,
            self._check(
                self._db.post(f"/session/{self._project_id}", data),
                "Session not created",
            ),
        )

    def mineral_data(self, mineral: str) -> pd.DataFrame:
        """Return spots and profile points of a given mineral as a DataFrame."""
        return _mineral_frame(self._db, self._project_id, mineral)

    def files(self, sample: Sample | int | None = None, kind: str | None = None):
        """Images, maps and reports of the project.

        Args:
            sample: Only those of this sample.
            kind: ``"bse"``, ``"xray_map"``, ``"photomicrograph"``, ``"scan"``
                or ``"report"``.

        Returns:
            A list of [`File`][petropandas._database.File].
        """
        query = {
            "sample_id": sample.id if isinstance(sample, Sample) else sample,
            "kind": kind,
        }
        query = {k: v for k, v in query.items() if v is not None}
        path = f"/files/{self._project_id}"
        if query:
            path += f"?{urlencode(query)}"
        return [
            File(self._db, self._project_id, f)
            for f in self._check(self._db.get(path), "Files not found")
        ]

    def upload_file(
        self,
        path: str | Path,
        kind: str,
        sample: Sample | int | None = None,
        session: AnalyticalSession | int | None = None,
        element: str | None = None,
        pixel_size_um: float | None = None,
        origin_um: tuple[float, float] | None = None,
        rotation_deg: float | None = None,
        comment: str | None = None,
    ) -> File:
        """Upload an image, map or report.

        Args:
            path: The file to upload.
            kind: ``"bse"``, ``"xray_map"``, ``"photomicrograph"``, ``"scan"``
                or ``"report"``.
            sample: The sample it shows.
            session: The analytical session it was made in.
            element: The element of an X-ray map.
            pixel_size_um: Size of a pixel in µm.
            origin_um: Stage position ``(x, y)`` of the top-left pixel, in µm.
            rotation_deg: Anticlockwise rotation of the image on the stage.
            comment: Free text.
        """
        fields = {
            "kind": kind,
            "sample_id": sample.id if isinstance(sample, Sample) else sample,
            "session_id": (
                session.id if isinstance(session, AnalyticalSession) else session
            ),
            "element": element,
            "pixel_size_um": pixel_size_um,
            "rotation_deg": rotation_deg,
            "comment": comment,
        }
        if origin_um is not None:
            fields["origin_x_um"], fields["origin_y_um"] = origin_um
        return File(
            self._db,
            self._project_id,
            self._check(
                self._db.upload(
                    f"/file/{self._project_id}",
                    {k: v for k, v in fields.items() if v is not None},
                    Path(path),
                ),
                "File not uploaded",
            ),
        )

    def members(self) -> pd.DataFrame:
        """Members of this project and their roles."""
        members = self._check(
            self._db.get(f"/project/{self._project_id}/members"),
            "Members not found",
        )
        return pd.DataFrame(members, columns=["username", "role"])

    def add_user(self, username: str, role: str = "viewer") -> dict:
        """Add user access to this project.

        Args:
            username: Who to add.
            role: ``"viewer"`` reads, ``"editor"`` also changes data and
                ``"owner"`` also manages the project and its members.
        """
        return self._check(
            self._db.put(
                f"/project/{self._project_id}/adduser",
                {"username": username, "role": role},
            ),
            "User not added",
        )

    def set_role(self, username: str, role: str) -> dict:
        """Change the role of a member, see `add_user` for the roles."""
        return self._check(
            self._db.put(
                f"/project/{self._project_id}/setrole",
                {"username": username, "role": role},
            ),
            "Role not changed",
        )

    def remove_user(self, username: str) -> dict:
        """Remove user access from this project."""
        return self._check(
            self._db.put(
                f"/project/{self._project_id}/removeuser",
                {"username": username},
            ),
            "User not removed",
        )


class Sample(_Entity):
    """A PetroDB sample within a project.

    Attributes:
        data: Raw sample attributes from the API.
    """

    _resource_name = "Sample"

    def __init__(self, db: _PetroAPI, project_id: int, sample: dict):
        self._db = db
        self._project_id = project_id
        self.data = dict(sample)
        self._sample_id: int = self.data["id"]

    def __repr__(self) -> str:
        return f"{self.name}"

    @property
    def _url(self) -> str:
        return f"/sample/{self._project_id}/{self._sample_id}"

    @property
    def _path(self) -> str:
        return f"{self._project_id}/{self._sample_id}"

    @property
    def name(self) -> str:
        """Sample name."""
        return self.data["name"]

    @name.setter
    def name(self, name: str) -> None:
        self.data["name"] = name

    @property
    def description(self) -> str | None:
        """Sample description."""
        return self.data["description"]

    @description.setter
    def description(self, desc: str | None) -> None:
        self.data["description"] = desc

    def _records(self, cols: list[str], kind: str) -> AnalysisRecords:
        return _records(
            self._db,
            self._project_id,
            cols,
            sample_id=self._sample_id,
            kind=kind,
        )

    @cached_property
    def spots(self) -> AnalysisRecords:
        """All spots in this sample."""
        return self._records(["label", "mineral", "session"], "spot")

    @cached_property
    def bulks(self) -> AnalysisRecords:
        """All bulk analyses in this sample."""
        return self._records(["label", "session", "method"], "bulk")

    @cached_property
    def profilespots(self) -> AnalysisRecords:
        """The points of all profiles in this sample."""
        return self._records(["label", "mineral", "index", "session"], "profile")

    def analysis(self, analysis_id: int) -> Analysis:
        """Get a single spot, bulk analysis or profile point by ID."""
        return Analysis(
            self._db,
            self._project_id,
            self._check(
                self._db.get(f"/analysis/{self._path}/{analysis_id}"),
                "Analysis not found",
            ),
        )

    def create_spot(
        self,
        label: str,
        mineral: str | None,
        values: dict,
        allow_custom_mineral: bool = False,
        **fields: Any,
    ) -> Analysis:
        """Create a single spot in this sample.

        Args:
            label: Spot label.
            mineral: Mineral name or abbreviation, stored as its IMA symbol
                (see [`ima`][petropandas.ima]).
            values: Measured numbers, e.g. oxide wt%.
            allow_custom_mineral: Store an unknown mineral name as typed
                instead of raising.
            **fields: Further fields of the analysis, such as ``session``,
                ``grain``, ``comment``, ``below_dl``, ``uncertainties``,
                ``point_no``, ``quality``, ``x``, ``y`` and ``z``.

        Raises:
            ValueError: If the mineral is not known.
        """
        mineral = _upload_minerals([mineral], allow_custom_mineral)[0]
        record = {"kind": "spot", "label": label, "mineral": mineral, "values": values}
        return self._create_one(record | fields, allow_custom_mineral)

    def create_bulk(self, label: str, values: dict, **fields: Any) -> Analysis:
        """Create a single bulk analysis, see `create_spot()` for the fields."""
        record = {"kind": "bulk", "label": label, "values": values}
        return self._create_one(record | fields, False)

    def _create_one(self, record: dict, allow_custom_mineral: bool) -> Analysis:
        session = record.pop("session", None)
        if session is not None:
            record["session_id"] = _session_data(self._db, self._project_id, session)[0]
        grain = record.pop("grain", None)
        if grain is not None:
            record["grain_id"] = grain.id if isinstance(grain, Grain) else grain
        records = self._upload([record], "error", allow_custom_mineral)
        return next(iter(records.records.values()))

    def _upload(
        self, records: list[dict], on_conflict: str, allow_custom_mineral: bool
    ) -> AnalysisRecords:
        written = self._check(
            self._db.post(
                f"/analyses/{self._path}"
                + _upload_query(on_conflict, allow_custom_mineral),
                records,
            ),
            "Analyses not created",
        )
        cols = ["label", "mineral", "session"]
        if any(r.get("point_index") is not None for r in written):
            cols.insert(2, "index")
        return AnalysisRecords(
            {r["id"]: Analysis(self._db, self._project_id, r) for r in written}, cols
        )

    def create_spots(
        self,
        df: pd.DataFrame,
        label_col: str | None = None,
        mineral_col: str | None = None,
        session: AnalyticalSession | int | None = None,
        position_unit: str = "um",
        on_conflict: str = "error",
        allow_custom_mineral: bool = False,
    ) -> AnalysisRecords:
        """Create multiple spots from a DataFrame.

        Columns that describe an analysis are stored as such, not as values:
        ``Comment``/``Notes``, ``No.``/``point_no``, ``Total``, ``quality``,
        stage coordinates ``pos_x``, ``pos_y``, ``pos_z``, and ``grain`` (grain
        label), ``setting`` or ``Position`` (e.g. ``"Inclusion in kyanite"``).
        Grains that are not there yet are created. Numbers are values,
        ``"<x"`` is kept as a detection limit, ``<name>_1s`` columns are
        uncertainties, ``<a>|<b>_rho`` columns error correlations and other text is put aside with a warning. A file
        recorded in ``df.attrs["petro_source"]`` is remembered.

        Args:
            df: DataFrame with measured values.
            label_col: Column to use as spot label.  If *None*, uses the
                ``label`` column if there is one, otherwise the index.
            mineral_col: Column to use as mineral name.  If *None*, uses the
                ``mineral`` column if there is one, otherwise spots have no mineral.
            session: Analytical session of the spots.  Units, detection limits
                and methods in ``df.attrs`` are stored with the spots where they
                differ from the session's.
            position_unit: Unit of the ``pos_x``, ``pos_y`` and ``pos_z``
                columns: ``"um"`` or ``"mm"``.
            on_conflict: What to do with labels that already exist:
                ``"error"`` uploads nothing, ``"skip"`` leaves them as they are
                and ``"overwrite"`` replaces what is given.
            allow_custom_mineral: Store unknown mineral names as typed instead
                of raising.

        Raises:
            ValueError: If a mineral is not known.  Nothing is uploaded.
        """
        records = self._records_to_upload(
            df,
            "spot",
            label_col,
            mineral_col,
            session,
            position_unit,
            on_conflict,
            allow_custom_mineral,
        )
        return self._upload(records, on_conflict, allow_custom_mineral)

    def create_bulks(
        self,
        df: pd.DataFrame,
        label_col: str | None = None,
        session: AnalyticalSession | int | None = None,
        on_conflict: str = "error",
    ) -> AnalysisRecords:
        """Create multiple bulk analyses from a DataFrame.

        The columns are read as in `create_spots()`.
        """
        records = self._records_to_upload(
            df, "bulk", label_col, None, session, "um", on_conflict, False
        )
        return self._upload(records, on_conflict, False)

    def _records_to_upload(
        self,
        df: pd.DataFrame,
        kind: str,
        label_col: str | None,
        mineral_col: str | None,
        session: AnalyticalSession | int | None,
        position_unit: str,
        on_conflict: str,
        allow_custom_mineral: bool,
        profile: Profile | None = None,
        mineral: str | None = None,
    ) -> list[dict]:
        """Records for the server from a DataFrame."""
        _upload_query(on_conflict, False)  # refuse a bad mode before any request
        attrs = df.attrs
        labels: list = [None] * len(df)
        indexes: list = [None] * len(df)
        if kind == "profile":
            indexes = (df["index"] if "index" in df.columns else df.index).tolist()
        else:
            if label_col is None and "label" in df.columns:
                label_col = "label"
            if label_col is None:
                labels = df.index.astype(str).tolist()
            else:
                labels = _text_column(df[label_col])
        minerals: list = [None] * len(df)
        if kind != "bulk":
            if mineral_col is None and "mineral" in df.columns:
                mineral_col = "mineral"
            if mineral_col is not None:
                minerals = _upload_minerals(
                    _text_column(df[mineral_col]), allow_custom_mineral
                )
            elif mineral is not None:
                minerals = _upload_minerals([mineral], allow_custom_mineral) * len(df)
        positions = _upload_positions(df, position_unit)

        data = df.drop(columns=[c for c in (label_col, mineral_col) if c in df.columns])
        data, remarks = _take_remarks(data)
        grain_col, grain_labels = _text_cells(data, "grain")
        setting_col, settings = _text_cells(data, "setting")
        position_col, textures = _text_cells(data, "position")
        data = data.drop(
            columns=[c for c in (grain_col, setting_col, position_col) if c is not None]
        )
        rows = _split_rows(data)
        session_id, shared = _session_data(self._db, self._project_id, session)
        overrides = _upload_meta(
            attrs,
            {c for r in rows for c in [*r["values"], *r.get("below_dl", {})]},
            shared,
        )
        # everything is checked, so grains and the import can be recorded
        grain_ids = self._grain_ids(
            minerals, grain_labels, settings, textures, allow_custom_mineral
        )
        common = {"session_id": session_id, "overrides": overrides}
        common["import_id"] = self._record_import(attrs, session_id)

        records = []
        for i, row in enumerate(rows):
            record = {"kind": kind} | row | remarks[i] | positions[i]
            record |= {k: v for k, v in common.items() if v is not None}
            if kind == "profile":
                record |= {"profile_id": profile.id, "point_index": indexes[i]}
            else:
                record["label"] = labels[i]
            # left out, an overwritten record keeps its mineral and grain
            if mineral_col is not None or minerals[i] is not None:
                record["mineral"] = minerals[i]
            elif on_conflict != "overwrite":
                record["mineral"] = None
            if kind == "bulk":
                record.pop("mineral", None)
            if grain_ids[i] is not None:
                record["grain_id"] = grain_ids[i]
            records.append(record)
        return records

    def _grain_ids(
        self,
        minerals: list[str | None],
        labels: list[str | None],
        settings: list[str | None],
        textures: list[str | None],
        allow_custom_mineral: bool,
    ) -> list[int | None]:
        """The grain of each row, creating those that are missing.

        A row names its grain, or describes its textural position, and then one
        grain stands for all analyses of a mineral there.
        """
        wanted: list[tuple[str, dict] | None] = []
        for mineral, label, setting, texture in zip(
            minerals, labels, settings, textures
        ):
            if not (label or setting or texture):
                wanted.append(None)
                continue
            fields: dict[str, Any] = {"mineral": mineral}
            position = texture or setting
            if position:
                fields["setting"], fields["host_mineral"] = _read_setting(position)
            if not label:
                label = f"{mineral or 'unknown'} {position}"[:64]
                fields["description"] = (
                    f"Analyses with position {position!r}, not a single grain"
                )
            wanted.append((label, fields))
        if not any(wanted):
            return [None] * len(wanted)

        known = {g.label: g.id for g in self.grains()}
        for item in wanted:
            if item and item[0] not in known:
                label, fields = item
                known[label] = self.create_grain(
                    label,
                    allow_custom_mineral=allow_custom_mineral,
                    **{k: v for k, v in fields.items() if v is not None},
                ).id
        return [known[item[0]] if item else None for item in wanted]

    def _record_import(self, attrs: dict, session_id: int | None) -> int | None:
        """Remember the file the data came from."""
        source = attrs.get("petro_source")
        if not source:
            return None
        data = {
            "session_id": session_id,
            "filename": source.get("file"),
            "reader": "petropandas",
            "reader_version": version("petropandas"),
            # dates and the like become strings
            "source": json.loads(json.dumps(source, default=str)),
        }
        record = self._check(
            self._db.post(f"/import/{self._project_id}", data), "Import not created"
        )
        return record["id"]

    def grains(self) -> list[Grain]:
        """The grains of this sample."""
        return [
            Grain(self._db, self._project_id, self._sample_id, g)
            for g in self._check(
                self._db.get(f"/grains/{self._path}"), "Grains not found"
            )
        ]

    def create_grain(
        self,
        label: str,
        mineral: str | None = None,
        setting: str | None = None,
        host: Grain | int | None = None,
        host_mineral: str | None = None,
        generation: str | None = None,
        description: str | None = None,
        allow_custom_mineral: bool = False,
    ) -> Grain:
        """Create a grain that analyses can point to.

        Args:
            label: Grain label, unique in the sample.
            mineral: Mineral name or abbreviation.
            setting: ``"matrix"``, ``"inclusion"``, ``"corona"``,
                ``"symplectite"``, ``"pseudomorph"``, ``"overgrowth"``,
                ``"vein"`` or ``"other"``.
            host: The grain it sits in.
            host_mineral: The mineral it sits in, if the grain is not recorded.
            generation: Growth generation, e.g. ``"Grt II"``.
            description: Free text.
            allow_custom_mineral: Store unknown mineral names as typed.
        """
        mineral, host_mineral = _upload_minerals(
            [mineral, host_mineral], allow_custom_mineral
        )
        data = {
            "label": label,
            "mineral": mineral,
            "setting": setting,
            "host_grain_id": host.id if isinstance(host, Grain) else host,
            "host_mineral": host_mineral,
            "generation": generation,
            "description": description,
        }
        return Grain(
            self._db,
            self._project_id,
            self._sample_id,
            self._check(
                self._db.post(
                    f"/grain/{self._path}"
                    + _upload_query("error", allow_custom_mineral),
                    {k: v for k, v in data.items() if v is not None},
                ),
                "Grain not created",
            ),
        )

    def profiles(
        self, label: str | None = None, mineral: str | None = None
    ) -> Profile | list[Profile]:
        """List or search profiles within this sample.

        Args:
            label: If given, search for a profile by label.
            mineral: If given, keep profiles with points of this mineral.
        """
        matches = None if mineral is None else _mineral_matcher(mineral)

        def has(data: dict) -> bool:
            return matches is None or any(map(matches, data.get("minerals") or []))

        if label is not None:
            data = self._check(
                self._db.get(
                    _search_path(f"/search/profile/{self._path}", "label", label)
                ),
                "Profile not found",
            )
            if not has(data):
                raise NotFoundError(f"Profile with {label=} and {mineral=} not found.")
            return Profile(self, data)
        return [
            Profile(self, p)
            for p in self._check(
                self._db.get(f"/profiles/{self._path}"), "Profiles not found"
            )
            if has(p)
        ]

    def create_profile(
        self,
        label: str,
        grain: Grain | int | None = None,
        comment: str | None = None,
    ) -> Profile:
        """Create a new profile in this sample.

        Args:
            label: Profile label, unique in the sample.
            grain: The grain it crosses.
            comment: Free text.
        """
        data = {
            "label": label,
            "grain_id": grain.id if isinstance(grain, Grain) else grain,
            "comment": comment,
        }
        return Profile(
            self,
            self._check(
                self._db.post(
                    f"/profile/{self._path}",
                    {k: v for k, v in data.items() if v is not None},
                ),
                "Profile not created",
            ),
        )

    def reset(self) -> None:
        """Reset cached properties to access updated data."""
        self._db.forget_cache()
        self.__dict__.pop("spots", None)
        self.__dict__.pop("bulks", None)
        self.__dict__.pop("profilespots", None)

    def mineral_data(self, mineral: str) -> pd.DataFrame:
        """Return spots and profile points of a given mineral as a DataFrame."""
        return _mineral_frame(
            self._db, self._project_id, mineral, sample_id=self._sample_id
        )

    def files(self, kind: str | None = None) -> list[File]:
        """Images, maps and reports of this sample, see `Project.files()`."""
        return Project(self._db, {"id": self._project_id}).files(self, kind)

    def upload_file(self, path: str | Path, kind: str, **fields: Any) -> File:
        """Upload an image, map or report of this sample, see
        `Project.upload_file()` for the fields."""
        return Project(self._db, {"id": self._project_id}).upload_file(
            path, kind, sample=self, **fields
        )


class Grain(_Entity):
    """A grain and its textural position.

    Edit `data` and call `update()` to change it.

    Attributes:
        data: Raw grain attributes from the API.
    """

    _resource_name = "Grain"

    def __init__(self, db: _PetroAPI, project_id: int, sample_id: int, grain: dict):
        self._db = db
        self._project_id = project_id
        self._sample_id = sample_id
        self.data = dict(grain)

    def __repr__(self) -> str:
        return f"{self.label}"

    @property
    def _url(self) -> str:
        return f"/grain/{self._project_id}/{self._sample_id}/{self.id}"

    @property
    def label(self) -> str:
        """Grain label."""
        return self.data["label"]


class File(_Entity):
    """An image, map or report.

    Edit `data` and call `update()` to change what is said about it.

    Attributes:
        data: Raw attributes from the API, with the georeference of an image.
    """

    _resource_name = "File"

    # what `update()` sends
    _FIELDS = (
        "kind",
        "sample_id",
        "session_id",
        "element",
        "pixel_size_um",
        "origin_x_um",
        "origin_y_um",
        "rotation_deg",
        "comment",
    )

    def __init__(self, db: _PetroAPI, project_id: int, file: dict):
        self._db = db
        self._project_id = project_id
        self.data = dict(file)

    def __repr__(self) -> str:
        return f"{self.name} ({self.data['kind']})"

    @property
    def _url(self) -> str:
        return f"/file/{self._project_id}/{self.id}"

    @property
    def name(self) -> str:
        """File name."""
        return self.data["filename"]

    def update(self) -> dict:
        """Update what is said about this file in the database."""
        return self._check(
            self._db.patch(
                self._url, {k: self.data[k] for k in self._FIELDS if k in self.data}
            ),
            "File not updated",
        )

    def download(self, to: str | Path = ".") -> Path:
        """Save the file.

        Args:
            to: A directory, which keeps the file name, or a new file.

        Returns:
            Where it was saved.

        Raises:
            FileExistsError: If there is a file there already.
        """
        target = Path(to)
        if target.is_dir():
            # the name comes from the server, keep it inside the directory
            target /= Path(self.name).name
        if target.exists():
            raise FileExistsError(target)
        response = self._db.get(f"{self._url}/content", stream=True)
        if not response.ok:
            self._check(response, "File not downloaded")
        with target.open("wb") as out:
            for chunk in response.iter_content(1024 * 1024):
                out.write(chunk)
        return target


class Profile(_Entity):
    """A PetroDB profile within a sample.

    Attributes:
        data: Raw profile attributes from the API.
    """

    _resource_name = "Profile"

    def __init__(self, sample: Sample, profile: dict):
        self._sample = sample
        self._db = sample._db
        self.data = dict(profile)

    def __repr__(self) -> str:
        return f"{self.label} ({', '.join(self.minerals)})"

    @property
    def _url(self) -> str:
        return f"/profile/{self._sample._path}/{self.id}"

    @property
    def label(self) -> str:
        """Profile label."""
        return self.data["label"]

    @label.setter
    def label(self, lbl: str) -> None:
        self.data["label"] = lbl

    @property
    def minerals(self) -> list[str]:
        """The minerals of its points."""
        return self.data.get("minerals") or []

    @cached_property
    def spots(self) -> AnalysisRecords:
        """All points of this profile."""
        return _records(
            self._db,
            self._sample._project_id,
            ["label", "mineral", "index", "session"],
            sample_id=self._sample._sample_id,
            profile_id=self.id,
        )

    def create_spot(
        self,
        index: int,
        values: dict,
        mineral: str | None = None,
        allow_custom_mineral: bool = False,
        **fields: Any,
    ) -> Analysis:
        """Create a single profile point.

        Args:
            index: Position order on the profile.
            values: Measured numbers, e.g. oxide wt%.
            mineral: Mineral name or abbreviation.
            allow_custom_mineral: Store an unknown mineral name as typed.
            **fields: Further fields, see `Sample.create_spot()`, and
                ``distance``.
        """
        mineral = _upload_minerals([mineral], allow_custom_mineral)[0]
        record = {
            "kind": "profile",
            "profile_id": self.id,
            "point_index": index,
            "mineral": mineral,
            "values": values,
        }
        return self._sample._create_one(record | fields, allow_custom_mineral)

    def create_spots(
        self,
        df: pd.DataFrame,
        mineral: str | None = None,
        session: AnalyticalSession | int | None = None,
        position_unit: str = "um",
        on_conflict: str = "error",
        allow_custom_mineral: bool = False,
    ) -> AnalysisRecords:
        """Create multiple profile points from a DataFrame.

        The columns are read as in `Sample.create_spots()`.

        Args:
            df: DataFrame with measured values.  The ``index`` column gives the
                order on the profile; without it the DataFrame index does.
            mineral: Mineral of all points, unless there is a ``mineral`` column.
            session: Analytical session of the points.
            position_unit: Unit of the ``pos_x``, ``pos_y``, ``pos_z`` and
                ``distance`` columns: ``"um"`` or ``"mm"``.
            on_conflict: What to do with positions that already exist:
                ``"error"`` uploads nothing, ``"skip"`` leaves them as they are
                and ``"overwrite"`` replaces what is given.
            allow_custom_mineral: Store unknown mineral names as typed.
        """
        records = self._sample._records_to_upload(
            df,
            "profile",
            None,
            None,
            session,
            position_unit,
            on_conflict,
            allow_custom_mineral,
            profile=self,
            mineral=mineral,
        )
        return self._sample._upload(records, on_conflict, allow_custom_mineral)

    def reset(self) -> None:
        """Reset cached property spots to access updated data."""
        self.__dict__.pop("spots", None)


# fields of an analysis that `Analysis.update()` sends
_UPDATABLE = (
    "label",
    "mineral",
    "grain_id",
    "point_index",
    "distance",
    "x",
    "y",
    "z",
    "session_id",
    "import_id",
    "point_no",
    "analysed_at",
    "quality",
    "comment",
    "values",
    "uncertainties",
    "below_dl",
    "correlations",
    "reported_total",
    "overrides",
    "extra",
)


class Analysis(_Entity):
    """A spot, a profile point or a bulk analysis.

    Edit `data` and call `update()` to change it.

    Attributes:
        data: Raw attributes from the API.
    """

    _resource_name = "Analysis"

    def __init__(self, db: _PetroAPI, project_id: int, analysis: dict):
        self._db = db
        self._project_id = project_id
        self.data = dict(analysis)

    def __repr__(self) -> str:
        if self.kind == "profile":
            return f"Point {self.index} ({self.mineral})"
        if self.kind == "bulk":
            return f"{self.label}"
        return f"{self.label} ({self.mineral})"

    @property
    def _url(self) -> str:
        return f"/analysis/{self._project_id}/{self.data['sample_id']}/{self.id}"

    def update(self, allow_custom_mineral: bool = False) -> dict:
        """Update this analysis in the database.

        The server stores a known mineral as its IMA symbol and rejects a new
        unknown one.

        Args:
            allow_custom_mineral: Store an unknown mineral name as typed.
        """
        return self._check(
            self._db.patch(
                self._url + _upload_query("error", allow_custom_mineral),
                {k: self.data[k] for k in _UPDATABLE if k in self.data},
            ),
            "Analysis not updated",
        )

    @property
    def kind(self) -> str:
        """``"spot"``, ``"profile"`` or ``"bulk"``."""
        return self.data["kind"]

    @property
    def label(self) -> str | None:
        """Label of a spot or bulk analysis."""
        return self.data.get("label")

    @label.setter
    def label(self, lbl: str) -> None:
        self.data["label"] = lbl

    @property
    def mineral(self) -> str | None:
        """Mineral name."""
        return self.data.get("mineral")

    @mineral.setter
    def mineral(self, m: str | None) -> None:
        self.data["mineral"] = m

    @property
    def index(self) -> int | None:
        """Position of a point on its profile."""
        return self.data.get("point_index")

    @index.setter
    def index(self, idx: int) -> None:
        self.data["point_index"] = idx


# ── records collections ─────────────────────────────────────────────────


class AnalysisRecords:
    """A collection of analyses with DataFrame export."""

    def __init__(self, records: dict[int, Analysis], cols: list[str]):
        self.records = records
        self.cols = cols

    def __getitem__(self, key: int) -> Analysis:
        return self.records[key]

    def __len__(self) -> int:
        return len(self.records)

    def __repr__(self) -> str:
        return f"{len(self.records)} analyses"

    def df(self, **kwargs: Any) -> pd.DataFrame:
        """Convert records to a DataFrame.

        Next to the measured values come the record columns: ``sample`` and
        those in `cols`, and, where there is something to show, ``grain``,
        ``setting``, ``comment``, ``point_no``, ``total``, ``quality``, stage
        coordinates, ``distance``, ``<name>_1s`` uncertainties and
        ``<a>|<b>_rho`` error correlations. Values below
        detection are ``"<x"`` strings.

        Keyword arguments ``col=val`` filter rows where *col* equals *val*.

        Returns:
            DataFrame sorted by sample and record ID, profile points by their
            position on the profile.

        Raises:
            ValueError: If a keyword is not a filterable column.
        """
        filterable = ["sample", *self.cols, "grain", "setting", "quality"]
        unknown = [k for k in kwargs if k not in filterable]
        if unknown:
            raise ValueError(f"Cannot filter by {unknown}; use one of {filterable}")
        records = sorted(
            self.records.values(),
            key=lambda r: (
                r.data.get("sample_id", 0),
                r.data.get("profile_id") or 0,
                r.data.get("point_index") or 0,
                r.id,
            ),
        )
        if not records:
            return pd.DataFrame(columns=["sample", *self.cols])
        res = _records_frame(
            self._db, self._project_id, [r.data for r in records], self.cols
        )
        for col, val in kwargs.items():
            if col not in res.columns:
                res = res.iloc[:0]
            elif col == "mineral" and isinstance(val, str):
                res = res[res[col].map(_mineral_matcher(val)).astype(bool)]
            else:
                res = res[res[col] == val]
        return res.copy()

    @property
    def _db(self) -> _PetroAPI:
        return next(iter(self.records.values()))._db

    @property
    def _project_id(self) -> int:
        return next(iter(self.records.values()))._project_id


def _records(
    db: _PetroAPI,
    project_id: int,
    cols: list[str] | None = None,
    **filters: Any,
) -> AnalysisRecords:
    """The analyses that pass the filters, as a collection."""
    records = {
        r["id"]: Analysis(db, project_id, r)
        for r in _query_analyses(db, project_id, **filters)
    }
    if cols is None:
        cols = ["label", "mineral", "session", "kind"]
        if any(r.kind == "profile" for r in records.values()):
            cols.insert(2, "index")
    return AnalysisRecords(records, cols)


def _mineral_frame(
    db: _PetroAPI, project_id: int, mineral: str, sample_id: int | None = None
) -> pd.DataFrame:
    """Spots and profile points of a mineral, marked in a ``kind`` column."""
    records = _records(
        db,
        project_id,
        mineral=_given_mineral(mineral, stacklevel=4) or mineral,
        sample_id=sample_id,
        kind=["spot", "profile"],
    )
    if not records:
        raise NotFoundError("No data found.")
    return records.df()
