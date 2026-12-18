"""Chlorite thermometers: Bourdelle et al. (2013) and Lanari et al. (2014)."""

import warnings

import numpy as np
import pandas as pd
import pytest

from petropandas import thermobaro as tb
from petropandas.thermobaro import chlorite as ch


@pytest.fixture
def table() -> pd.DataFrame:
    return pd.DataFrame(
        {"chl_Si": [2.98], "chl_Al": [2.76], "chl_Fe": [2.18], "chl_Mg": [1.65]}
    )


@pytest.fixture
def analyses() -> pd.DataFrame:
    return pd.DataFrame(
        [{"SiO2": 26.0, "Al2O3": 20.0, "FeO": 24.0, "MgO": 15.0, "Fe2O3": 3.0}]
    )


def test_lanari_published_order_of_magnitude(table: pd.DataFrame) -> None:
    out = ch.LanariEtAl2014Chl2.temperature(table, pressure_kbar=4)
    assert out["T_C"].iloc[0] == pytest.approx(108.75, abs=0.01)
    assert out["in_range"].iloc[0]


def test_bourdelle_no_vacancy_gives_no_result(table: pd.DataFrame) -> None:
    table["chl_Al"] = 1.9
    out = ch.BourdelleEtAl2013.temperature(table)
    assert np.isnan(out["T_C"].iloc[0])
    assert not out["in_range"].iloc[0]


def test_chl1_fraction_matches_measured_fe3(analyses: pd.DataFrame) -> None:
    measured = ch.LanariEtAl2014Chl1.temperature(chl=analyses)["T_C"]
    ions = ch.CHL_SPEC.build({"chl": analyses}, ch.CHL_SPEC.defaults())
    fraction = float(ions["chl_Fe3"].iloc[0] / ions["chl_Fe"].iloc[0])
    ferrous = analyses.assign(FeO=24.0 + 3.0 * 2 * 71.844 / 159.688, Fe2O3=0.0)
    given = ch.LanariEtAl2014Chl1.temperature(chl=ferrous, fe3_fraction=fraction)
    assert given["T_C"].to_numpy() == pytest.approx(measured.to_numpy(), abs=0.05)


def test_chl1_warns_without_fe3(table: pd.DataFrame) -> None:
    with pytest.warns(UserWarning, match="no Fe3"):
        ch.LanariEtAl2014Chl1.temperature(table)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ch.LanariEtAl2014Chl1.temperature(table, fe3_fraction=0.1)
    with pytest.raises(ValueError, match="fe3_fraction"):
        ch.LanariEtAl2014Chl1.temperature(table, fe3_fraction=1.5)


def test_compare_chl(analyses: pd.DataFrame) -> None:
    out = tb.compare("Chl-Qz", {"chl": analyses}, pressure_kbar=4.0)
    assert set(out.columns.get_level_values(0)) >= {c.name for c in ch.CALIBRATIONS}
