"""Tests for petropandas.io.read_epma — microprobe analyses from Excel."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import petropandas as pp
from petropandas.io import parse_epma, read_epma

nan = np.nan
REAL = Path.home() / "Downloads" / "microprobe_data"

_HEADER = ["   No. ", "   SiO2  ", "   Al2O3 ", "   FeO   ", "  Total  ", "Comment  "]
_ROWS = [
    [1, 38.1, 21.1, 24.7, 83.9, "grt-01 "],
    [2, 37.9, 20.7, 25.3, 83.9, "grt-02 "],
    [3, 38.0, 20.9, 22.7, 81.6, "grt-03 "],
]
_PREAMBLE = [
    [" ", nan, nan, nan, nan, nan],
    [
        "Weight percent  ",
        "   Group : demo   ",
        "  Sample : demo_0001_QNT  ",
        " Page ",
        1,
        " ",
    ],
    [" ", nan, nan, nan, nan, nan],
]
_FOOTER = [
    [" ", nan, nan, nan, nan, nan],
    ["Minimum", 37.9, 20.7, 22.7, 81.6, nan],
    ["Maximum", 38.1, 21.1, 25.3, 83.9, nan],
    ["Average", 38.0, 20.9, 24.2, 83.1, nan],
    ["Sigma  ", 0.1, 0.2, 1.4, 1.3, nan],
    ["No. of data   3 ", nan, nan, nan, nan, nan],
]


def _grid(*blocks: list[list]) -> pd.DataFrame:
    return pd.DataFrame([row for block in blocks for row in block], dtype=object)


def _check(df: pd.DataFrame, n: int = 3) -> None:
    assert list(df.columns) == ["No.", "SiO2", "Al2O3", "FeO", "Total", "Comment"]
    assert len(df) == n
    assert isinstance(df.index, pd.RangeIndex)
    assert df["SiO2"].dtype == float
    assert df["No."].dtype == float
    assert df["Comment"].iloc[0] == "grt-01"


def test_bare_table():
    df = parse_epma(_grid([_HEADER], _ROWS))
    _check(df)
    assert df.attrs["petro_source"] == {}


def test_jeol_summary_with_footer():
    df = parse_epma(_grid(_PREAMBLE, [_HEADER], _ROWS, _FOOTER), source={"file": "x"})
    _check(df)
    src = df.attrs["petro_source"]
    assert src == {
        "file": "x",
        "group": "demo",
        "sample": "demo_0001_QNT",
        "quantity": "Weight percent",
    }


def test_multipage_summary():
    page2 = [[4, 38.2, 21.0, 24.0, 83.2, "grt-04 "]]
    df = parse_epma(
        _grid(_PREAMBLE, [_HEADER], _ROWS, _PREAMBLE, [_HEADER], page2, _FOOTER)
    )
    _check(df, n=4)
    assert df["Comment"].tolist()[-1] == "grt-04"


def test_blank_rows_inside_data_skipped():
    blank = [[nan] * 6, [" "] * 6]
    df = parse_epma(_grid([_HEADER], _ROWS[:1], blank, _ROWS[1:]))
    _check(df)


def test_censored_and_numeric_strings():
    rows = [[1, " 38.1 ", "<0.01", 24.7, 62.8, "a"]]
    df = parse_epma(_grid([_HEADER], rows))
    assert df.loc[0, "SiO2"] == 38.1
    assert df.loc[0, "Al2O3"] == "<0.01"
    assert df.oxides().loc[0, "Al2O3"] == 0.0


def test_duplicate_and_blank_header_cells():
    header = ["SiO2", "FeO", nan, "FeO", "Comment"]
    df = parse_epma(_grid([header], [[38.0, 20.0, "junk", 1.0, "a"]]))
    assert list(df.columns) == ["SiO2", "FeO", "FeO_2", "Comment"]


def test_no_oxide_header():
    with pytest.raises(ValueError, match="No header row"):
        parse_epma(_grid([["a", "b"], [1, 2]]))


def test_accessors_work():
    df = parse_epma(_grid(_PREAMBLE, [_HEADER], _ROWS, _FOOTER))
    apfu = df.mineral.apfu(pp.Grt)
    assert len(apfu) == 3


# ---------------------------------------------------------------------------
# Real exports (local only)
# ---------------------------------------------------------------------------

_EXPECTED = {
    "230130.xlsx": 5,
    "240216-SX288E-grt-profily.xlsx": 45,
    "240227-SX-grt.xlsx": 29,
    "260605-profiles.xlsx": 60,
}
_REAL = [REAL / n for n in _EXPECTED if (REAL / n).exists()]


@pytest.mark.skipif(not _REAL, reason="real microprobe exports not available")
@pytest.mark.parametrize("path", _REAL, ids=lambda p: p.name)
def test_real_exports(path):
    df = read_epma(path)
    assert len(df) == _EXPECTED[path.name]
    assert all(c == c.strip() for c in df.columns)
    assert "Total" in df.columns
    assert df.attrs["petro_source"]["file"] == path.name
    if "grt" in path.name:
        assert df.mineral.apfu(pp.Grt).notna().all().all()


@pytest.mark.skipif(
    not (REAL / "230130.xlsx").exists(), reason="real microprobe exports not available"
)
def test_real_all_sheets():
    df = read_epma(REAL / "230130.xlsx", sheet=None)
    assert len(df) == 9
    assert df["Sheet"].unique().tolist() == ["Epidote", "Garnet"]
    assert df.loc[df["Sheet"] == "Epidote", "Na2O"].isna().all()
    assert set(df.attrs["petro_source"]["sheets"]) == {"Epidote", "Garnet"}
    garnet = read_epma(REAL / "230130.xlsx", sheet="Garnet")
    assert len(garnet) == 4
    assert garnet.attrs["petro_source"]["sheet"] == "Garnet"
