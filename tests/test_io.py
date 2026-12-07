"""Tests for petropandas.io — commercial-lab report readers."""

from __future__ import annotations

import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import petropandas as pp
from petropandas.data import reports
from petropandas.io import (
    parse_actlabs,
    parse_bureau_veritas,
    read_acme,
    read_actlabs,
    read_bureau_veritas,
)
from petropandas.io._common import (
    column_names,
    normalize_cell,
    parse_dl,
    secondary_methods,
)

REAL = Path.home() / "Downloads" / "gch_data"

nan = np.nan


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (" 73.91", 73.91),
        (12, 12.0),
        ("< 2", "<2"),
        ("<0.002", "<0.002"),
        ("", None),
        (None, None),
        ("n.a.", None),
        ("bdl", "bdl"),
        ("IS", "IS"),
    ],
)
def test_normalize_cell(raw, expected):
    out = normalize_cell(raw)
    if expected is None:
        assert isinstance(out, float) and math.isnan(out)
    else:
        assert out == expected


@pytest.mark.parametrize(
    ("raw", "expected"), [("0.01", 0.01), (5, 5.0), ("-5.1", nan), (nan, nan)]
)
def test_parse_dl(raw, expected):
    out = parse_dl(raw)
    assert (math.isnan(out) and math.isnan(expected)) or out == expected


def test_secondary_methods():
    names = ["SiO2", "Ni", "C", "Ni", "Au"]
    methods = ["F", "F", "L", "A", "A"]
    assert secondary_methods(names, methods) == {"A"}
    assert column_names(names, methods) == ["SiO2", "Ni", "C", "Ni_A", "Au_A"]


def test_column_names_repeat_within_method():
    assert column_names(["Ni", "Ni"], ["A", "A"]) == ["Ni", "Ni_2"]


# ---------------------------------------------------------------------------
# Bureau Veritas / ACME
# ---------------------------------------------------------------------------


def _aq(df: pd.DataFrame) -> str:
    """Aqua-regia method code: AQ200 (Bureau Veritas) or 1DX (ACME)."""
    return "AQ200" if df.attrs["petro_methods"]["SiO2"] == "LF200" else "1DX"


@pytest.fixture(params=["acme_report.csv", "bureau_veritas_report.csv"])
def bv(request) -> pd.DataFrame:
    return read_bureau_veritas(reports[request.param])


def test_bv_samples_only(bv):
    assert list(bv.index) == ["G-1", "B-2"]
    assert bv.index.name == "Sample"
    assert bv.attrs["petro_source"]["n_samples"] == "2"


def test_bv_columns(bv):
    aq = _aq(bv)
    assert list(bv.columns) == [
        "SiO2", "Al2O3", "Fe2O3", "MgO", "CaO", "Na2O", "K2O", "Cr2O3", "Ni",
        "LOI", "Total", "Rb", "Zr", "C", "S", f"Ni_{aq}", f"Au_{aq}",
    ]  # fmt: skip
    assert bv["SiO2"].dtype == float
    assert bv.loc["G-1", "Cr2O3"] == "<0.002"
    assert bv.loc["B-2", "Cr2O3"] == 0.045


def test_bv_attrs(bv):
    units = bv.attrs["petro_part_units"]
    assert units["SiO2"] == "wt%"
    assert units["Rb"] == "ppm"
    assert units[f"Au_{_aq(bv)}"] == "ppb"
    assert units["S"] == "wt%"
    dl = bv.attrs["petro_dl"]
    assert dl["Cr2O3"] == 0.002
    assert dl[f"Au_{_aq(bv)}"] == 0.5
    assert "LOI" not in dl  # -5.1 sentinel
    assert bv.attrs["petro_source"]["job"] == "VAN00000001"


def test_acme_metadata():
    df = read_acme(reports["acme_report.csv"])
    assert df.attrs["petro_source"]["lab"].startswith("ACME")
    assert df.attrs["petro_methods"]["SiO2"] == "4A-4B"
    assert {"Ni_1DX", "Au_1DX"} <= set(df.columns)
    assert df.attrs["petro_methods"]["C"] == "2A Leco"  # not secondary: plain C


def test_bv_methods_filter():
    df = read_bureau_veritas(reports["bureau_veritas_report.csv"], methods=["AQ200"])
    assert list(df.columns) == ["Ni", "Au"]  # read alone: plain names
    assert df.loc["B-2", "Ni"] == 118.0
    with pytest.raises(ValueError, match="not in the report"):
        read_bureau_veritas(reports["bureau_veritas_report.csv"], methods=["XX"])


def test_bv_not_a_report():
    with pytest.raises(ValueError, match="Analyte"):
        parse_bureau_veritas([["a", "b"], ["1", "2"]])


# ---------------------------------------------------------------------------
# Actlabs
# ---------------------------------------------------------------------------

_NAMES = ["SiO2", "Fe2O3(T)", "MnO", "LOI", "Total", "Rb", "Mo"]
_UNITS = ["%", "%", "%", "%", "%", "ppm", "ppm"]
_DLS = [0.01, 0.01, 0.001, nan, 0.01, 1, 2]
_METHODS = ["FUS-ICP"] * 5 + ["FUS-MS"] * 2
_ROWS = [
    ["S1 ", 61.39, 4.66, 0.071, 0.98, 99.09, 39, "< 2"],
    ["S2", 44.41, 14.78, "< 0.001", 1.81, 100.7, 22, 24],
]


def _grid(header: list[list]) -> pd.DataFrame:
    meta = [
        ["Report Number: A00-00001", *[nan] * 7],
        ["Report Date: 1/2/2020", *[nan] * 7],
    ]
    return pd.DataFrame(meta + header + _ROWS, dtype=object)


_A16 = [
    ["Analyte Symbol", *_NAMES],
    ["Unit Symbol", *_UNITS],
    ["Detection Limit", *_DLS],
    ["Analysis Method", *_METHODS],
]
_U12 = [
    ["Analyte Symbol", *_NAMES],
    ["Package Code", *["4LITHORES"] * 7],
    ["Detection Limit", *[str(d) for d in _DLS]],
    ["Unit Symbol", *_UNITS],
    ["Analysis Method", *_METHODS],
]
_U14 = [[nan] * 8, *_U12[:2], ["Detection limit", *_DLS], *_U12[3:]]


@pytest.mark.parametrize("header", [_A16, _U12, _U14], ids=["A16", "U12", "U14"])
def test_actlabs_layouts(header):
    df = parse_actlabs(_grid(header))
    assert list(df.index) == ["S1", "S2"]
    assert list(df.columns) == ["SiO2", "Fe2O3", "MnO", "LOI", "Total", "Rb", "Mo"]
    assert df.loc["S1", "Mo"] == "<2"
    assert df.loc["S2", "MnO"] == "<0.001"
    assert df["SiO2"].dtype == float
    assert df.attrs["petro_dl"]["Mo"] == 2.0
    assert "LOI" not in df.attrs["petro_dl"]
    assert df.attrs["petro_part_units"]["Fe2O3"] == "wt%"
    assert df.attrs["petro_methods"]["Rb"] == "FUS-MS"
    assert df.attrs["petro_source"]["job"] == "A00-00001"


def test_actlabs_duplicate_methods():
    header = [
        ["Analyte Symbol", *_NAMES[:-1], "Rb", "Al"],
        ["Unit Symbol", *_UNITS[:-1], "ppm", "%"],
        ["Detection Limit", *_DLS[:-1], 0.1, 0.01],
        ["Analysis Method", *_METHODS[:-1], "TD-MS", "TD-MS"],
    ]
    df = parse_actlabs(_grid(header))
    assert df.loc["S1", "Rb"] == 39.0  # main package keeps the name
    assert {"Rb_TD-MS", "Al_TD-MS"} <= set(df.columns)
    assert "Al" not in df.columns  # whole secondary package suffixed
    assert "Al_TD-MS" not in df.bulk.part_units()
    assert df.attrs["petro_methods"]["Rb_TD-MS"] == "TD-MS"
    assert df.attrs["petro_dl"]["Rb_TD-MS"] == 0.1
    only = parse_actlabs(_grid(header), methods=["FUS-ICP", "FUS-MS"])
    assert "Rb_TD-MS" not in only.columns


def test_actlabs_not_a_report():
    with pytest.raises(ValueError, match="Analyte Symbol"):
        parse_actlabs(pd.DataFrame([["x", 1], ["y", 2]]))


# ---------------------------------------------------------------------------
# Integration with the accessors
# ---------------------------------------------------------------------------


def test_oxides_accessor(bv):
    ox = bv.oxides()
    assert "Fe2O3" in ox.columns
    assert ox.loc["G-1", "Cr2O3"] == 0.0


def test_actlabs_total_iron_alias():
    df = parse_actlabs(_grid(_A16))
    assert df.oxides().loc["S2", "Fe2O3"] == 14.78


def test_bulk_units_from_attrs(bv):
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no "assumed ppm" warning for S, C
        units = bv.bulk.part_units()
    assert units["S"] == "wt%"
    assert f"Au_{_aq(bv)}" not in units  # secondary package: not a part


def test_bulk_censored_uses_lab_dl(bv):
    cd = bv.bulk.censored()
    assert cd.status.loc["G-1", "Cr2O3"] == "bdl"
    assert cd.dl.loc["G-1", "Cr2O3"] == 0.002
    assert cd.dl.loc["G-1", "S"] == 0.02
    assert cd.status.loc["G-1", "Ni"] == "bdl"


def test_bulk_censored_explicit_dl_wins(bv):
    cd = bv.bulk.censored(dl={"Rb": 10.0})
    assert cd.status.loc["B-2", "Rb"] == "bdl"  # 5.2 < 10, lab DL is 0.1


def test_bulk_replace_zeros_uses_lab_dl(bv):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = bv.bulk.replace_zeros()
    assert 0 < out.loc["G-1", "Cr2O3"] < 0.002
    assert 0 < out.loc["G-1", "S"] < 0.02
    assert out.attrs["petro_dl"]["S"] == 0.02
    assert out.attrs["petro_methods"]["SiO2"] in {"LF200", "4A-4B"}


def test_bulk_to_units_rescales_dl(bv):
    out = bv.bulk.to_units("wt%")
    assert out.attrs["petro_part_units"]["Rb"] == "wt%"
    assert out.attrs["petro_dl"]["Rb"] == pytest.approx(0.1e-4)
    assert out.attrs["petro_dl"]["SiO2"] == pytest.approx(0.01)


def test_stored_dl_ignored_for_moles(bv):
    moles = bv.moles()
    cd = moles.oxides.censored()
    assert cd.dl.isna().all().all()


def test_io_exported():
    assert pp.io.read_actlabs is read_actlabs


# ---------------------------------------------------------------------------
# Real lab reports (local only)
# ---------------------------------------------------------------------------

_REAL = sorted(REAL.glob("*/*")) if REAL.is_dir() else []


@pytest.mark.skipif(not _REAL, reason="real lab reports not available")
@pytest.mark.parametrize("path", _REAL, ids=lambda p: p.name)
def test_real_reports(path):
    if path.suffix.lower() == ".csv":
        df = read_bureau_veritas(path)
        assert len(df) == int(df.attrs["petro_source"]["n_samples"])
    else:
        df = read_actlabs(path)
        assert len(df) > 0
    assert "SiO2" in df.columns
    assert df.attrs["petro_dl"]
    assert not df.index.duplicated().any()


# ---------------------------------------------------------------------------
# Switching methods: df.bulk.use_method
# ---------------------------------------------------------------------------


def test_use_method_swaps_and_promotes(bv):
    aq = _aq(bv)
    main = bv.attrs["petro_methods"]["Ni"]
    out = bv.bulk.use_method(aq)
    assert f"Ni_{main}" in out.columns and f"Ni_{aq}" not in out.columns
    assert out.loc["B-2", "Ni"] == 118.0
    assert out.loc["G-1", f"Ni_{main}"] == "<20"
    assert out.attrs["petro_dl"]["Ni"] == 0.1
    assert out.attrs["petro_dl"][f"Ni_{main}"] == 20.0
    assert out.attrs["petro_methods"]["Ni"] == aq
    assert out.loc["G-1", "Au"] == "<0.5"
    assert out.bulk.part_units()["Au"] == "ppb"
    assert list(out.columns).index("Ni") == list(bv.columns).index(f"Ni_{aq}")


def test_use_method_round_trip(bv):
    main = bv.attrs["petro_methods"]["Ni"]
    out = bv.bulk.use_method(_aq(bv), analytes=["Ni"]).bulk.use_method(main)
    assert out.equals(bv)
    assert out.attrs == bv.attrs


def test_use_method_analytes(bv):
    aq = _aq(bv)
    out = bv.bulk.use_method(aq, analytes=["Ni"])
    assert f"Au_{aq}" in out.columns and "Au" not in out.columns


def test_use_method_censored_follows(bv):
    cd = bv.bulk.use_method(_aq(bv)).bulk.censored()
    assert cd.dl.loc["G-1", "Au"] == 0.5
    assert cd.status.loc["G-1", "Ni"] == "obs"  # 0.5 ppm by aqua regia


def test_use_method_actlabs():
    header = [
        ["Analyte Symbol", *_NAMES[:-1], "Rb"],
        ["Unit Symbol", *_UNITS[:-1], "ppm"],
        ["Detection Limit", *_DLS[:-1], 0.1],
        ["Analysis Method", *_METHODS[:-1], "TD-MS"],
    ]
    df = parse_actlabs(_grid(header)).bulk.use_method("TD-MS", analytes=["Rb"])
    assert {"Rb", "Rb_FUS-MS"} <= set(df.columns)
    assert df.attrs["petro_dl"]["Rb"] == 0.1


def test_use_method_errors(bv):
    with pytest.raises(ValueError, match="available"):
        bv.bulk.use_method("XX")
    with pytest.raises(ValueError, match="not available"):
        bv.bulk.use_method(_aq(bv), analytes=["Zr"])
    with pytest.raises(ValueError, match="petro_methods"):
        pd.DataFrame({"SiO2": [50.0], "Ni_A": [1.0]}).bulk.use_method("A")


def test_use_method_noop(bv):
    main = bv.attrs["petro_methods"]["Ni"]
    out = bv.bulk.use_method(main)  # main package: nothing suffixed
    assert out.equals(bv)
