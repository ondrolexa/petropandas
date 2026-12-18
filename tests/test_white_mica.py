"""White-mica calibrations: Green and Hellman (1982), Hynes and Forest (1988), Massonne and Schreyer (1987) and
Kamzolkin et al. (2016)."""

import warnings

import numpy as np
import pandas as pd
import pytest

from petropandas import Grt, Ms
from petropandas import thermobaro as tb
from petropandas.thermobaro import white_mica as wm
from petropandas.thermobaro._activities import (
    white_mica_activities_ch2002,
    white_mica_site_variables,
)

OXIDES = ["Na2O", "MgO", "SiO2", "Al2O3", "K2O", "CaO", "TiO2", "FeO", "MnO", "Cr2O3"]


@pytest.fixture
def phengite() -> pd.DataFrame:
    """The four white micas of Brouwer et al. (2002), Table 2a."""
    rows = [
        [0.41, 5.15, 53.22, 23.54, 9.05, 0.08, 0.20, 1.77, 0.00, 0.00],
        [1.03, 1.49, 48.33, 34.22, 9.21, 0.00, 0.25, 2.07, 0.00, 0.00],
        [0.29, 3.16, 49.06, 28.68, 9.58, 0.04, 0.21, 2.74, 0.04, 0.05],
        [0.55, 2.53, 48.41, 31.34, 9.06, 0.01, 0.31, 2.56, 0.02, 0.06],
    ]
    return pd.DataFrame(rows, columns=OXIDES)


@pytest.fixture
def garnet() -> pd.DataFrame:
    rows = [[37.5, 21.3, 32.0, 3.0, 5.5, 0.5]] * 4
    return pd.DataFrame(rows, columns=["SiO2", "Al2O3", "FeO", "MgO", "CaO", "MnO"])


def test_si_of_the_printed_micas(phengite: pd.DataFrame) -> None:
    with pytest.warns(UserWarning, match="minimum"):
        out = wm.MassonneSchreyer1987.pressure(ms=phengite, temperature_c=500)
    si = Ms.formula(phengite).ions["Si{4+}"]
    assert si.to_numpy() == pytest.approx([3.575, 3.157, 3.318, 3.227], abs=0.002)
    assert out["P_kbar"].to_numpy() == pytest.approx(
        24.487 * si.to_numpy() - 78.239 + 0.011641 * 500
    )


def test_barometer_range_includes_temperature() -> None:
    data = pd.DataFrame({"ms_Si": [3.3, 3.3, 3.0]})
    with pytest.warns(UserWarning):
        out = wm.MassonneSchreyer1987.pressure(data, temperature_c=[500, 800, 500])
    assert out["in_range"].tolist() == [True, False, False]


def test_thermometer_from_analyses(
    garnet: pd.DataFrame, phengite: pd.DataFrame
) -> None:
    with pytest.warns(UserWarning, match="outside"):
        out = wm.GreenHellman1982Pelitic.temperature(
            grt=garnet, ms=phengite, pressure_kbar=10
        )
    g = Grt.variant(fe3="none").formula(garnet).ions
    m = Ms.formula(phengite).ions
    kd = (g["Fe{2+}"] / g["Mg{2+}"]) / (m["Fe{2+}"] / m["Mg{2+}"])
    expected = (5560 + 0.036 * 10000) / (np.log(kd) + 4.65) - 273.15
    assert out["T_C"].to_numpy() == pytest.approx(expected.to_numpy())
    assert not out["in_range"].any()


def test_spessartine_is_out_of_range() -> None:
    data = pd.DataFrame(
        {
            "grt_Fe": [1.0, 1.0],
            "grt_Mg": [1.0, 1.0],
            "grt_Mn": [0.0, 0.4],
            "grt_Ca": [0.3, 0.3],
            "ms_Fe": [0.1, 0.1],
            "ms_Mg": [0.3, 0.3],
        }
    )
    with pytest.warns(UserWarning):
        out = wm.GreenHellman1982Pelitic.temperature(data, pressure_kbar=25)
    t = out["T_C"].iloc[0]
    assert 800 < t < 1000
    assert out["in_range"].tolist() == [True, False]


def test_registry_and_solve_pt(garnet: pd.DataFrame, phengite: pd.DataFrame) -> None:
    assert tb.registry.default("Grt-Phe") is wm.GreenHellman1982Pelitic
    assert tb.registry.default("Si-in-Phe") is wm.MassonneSchreyer1987
    out = tb.solve_pt(
        wm.GreenHellman1982Pelitic,
        wm.MassonneSchreyer1987,
        phases={"grt": garnet, "ms": phengite},
    )
    assert out["converged"].all()


def test_pressure_is_required(garnet: pd.DataFrame, phengite: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="needs pressure_kbar"):
        wm.GreenHellman1982Basaltic.temperature(grt=garnet, ms=phengite)


def test_kamzolkin_switches_equation_at_si_325() -> None:
    data = pd.DataFrame(
        {
            "ms_Si": [3.25, 3.26],
            "ms_Al": [2.3, 2.3],
            "ms_Fe": [0.2, 0.2],
            "ms_Mg": [0.3, 0.3],
        }
    )
    out = wm.KamzolkinEtAl2016.pressure(data, temperature_c=600)
    low = 0.023 * 600 + 5.99 * 3.25 + 1.76 * 2.3 + 12.89 * 0.5 - 31.91
    high = 0.03 * 600 + 19.21 * 3.26 - 2.91 * 2.3 + 2.17 * 0.5 - 57.22
    assert out["P_kbar"].to_numpy() == pytest.approx([low, high])


def test_kamzolkin_from_analyses_without_warning(phengite: pd.DataFrame) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = wm.KamzolkinEtAl2016.pressure(ms=phengite, temperature_c=600)
    assert out["P_kbar"].notna().all()


def test_compare_runs_hynes_forest_on_analyses(
    garnet: pd.DataFrame, phengite: pd.DataFrame
) -> None:
    out = tb.compare("Grt-Ms", {"grt": garnet, "ms": phengite}, pressure_kbar=5.0)
    alone = wm.HynesForest1988Eq9.temperature(grt=garnet, ms=phengite)
    assert out["HynesForest1988Eq9", "T_C"].to_numpy() == pytest.approx(
        alone["T_C"].to_numpy()
    )
    assert np.isfinite(out["HynesForest1988Eq10", "T_C"]).all()


def test_ch02_activities_reproduce_table_5() -> None:
    # Table 5 of Coggon and Holland (2002), rock 2-39 at 33.2 kbar and 721 C
    variables = {
        "x": 0.010 / 0.555,
        "y": 0.225,
        "z": 0.018,
        "na": 0.024,
        "ca": 0.004,
        "t": 0.012,
        "f": 0.0,
        "p": 0.006,
    }
    a = white_mica_activities_ch2002(variables, 33.2, 994.15)
    assert a["mu"] == pytest.approx(0.350, rel=0.05)
    assert a["cel"] == pytest.approx(0.360, rel=0.05)
    assert a["fcel"] == pytest.approx(0.00680, rel=0.05)


def test_ch02_site_variables() -> None:
    v = white_mica_site_variables(3.3, 0.01, 2.4, 0.1, 0.02, 0.25, 0.05, 0.0, 0.9)
    assert v["y"] == pytest.approx(0.35)
    assert v["z"] == pytest.approx(0.05)
    assert v["x"] == pytest.approx(0.1 / 0.35)
    assert v["p"] == pytest.approx(3.3 + 0.01 + 2.4 + 0.1 + 0.02 + 0.25 - 6.0)


def test_ch02_fe3_rule() -> None:
    c = {
        k: np.array([v, w])
        for k, v, w in (
            ("ms_Si", 3.45, 3.30),
            ("ms_Ti", 0.01, 0.02),
            ("ms_Al", 2.11, 2.38),
            ("ms_Fe", 0.15, 0.10),
            ("ms_Mg", 0.35, 0.22),
            ("ms_Na", 0.03, 0.05),
            ("ms_Ca", 0.0, 0.0),
            ("ms_K", 0.92, 0.90),
        )
    }
    v = wm.white_mica_fe3_ch2002(c)
    # sum 6.07: Fe3+ brings it to 6.05 after renormalisation; sum 6.02: no Fe3+
    assert v["p"][0] == pytest.approx(0.05)
    assert v["f"][0] > 0
    assert v["f"][1] == 0


def test_ch02_fe3_option(garnet: pd.DataFrame, phengite: pd.DataFrame) -> None:
    def t(ms: pd.DataFrame, **options: str) -> np.ndarray:
        out = wm.CoggonHolland2002.temperature(
            grt=garnet, ms=ms, pressure_kbar=25, **options
        )
        return out["T_C"].to_numpy()

    assert t(phengite) == pytest.approx(t(phengite, fe3="none"))
    assert (t(phengite, fe3="ch2002") < t(phengite)).any()
    with pytest.raises(ValueError, match="fe3"):
        t(phengite, fe3="droop")


@pytest.mark.parametrize("model", ["ch2002", "gs1984", "ideal"])
def test_ch02_garnet_models_on_analyses(
    garnet: pd.DataFrame, phengite: pd.DataFrame, model: str
) -> None:
    t = wm.CoggonHolland2002.temperature(
        grt=garnet, ms=phengite, pressure_kbar=25, garnet_model=model
    )["T_C"]
    p = wm.CoggonHolland2002Mg.pressure(
        grt=garnet, ms=phengite, temperature_c=700, garnet_model=model
    )["P_kbar"]
    assert np.isfinite(t).all()
    assert np.isfinite(p).all()


def test_ch02_unknown_garnet_model(
    garnet: pd.DataFrame, phengite: pd.DataFrame
) -> None:
    with pytest.raises(ValueError, match="garnet model"):
        wm.CoggonHolland2002Fe.pressure(
            grt=garnet, ms=phengite, temperature_c=700, garnet_model="x"
        )


def test_ch02_compare(garnet: pd.DataFrame, phengite: pd.DataFrame) -> None:
    out = tb.compare(
        "Grt-Ky-Phe-Qz", {"grt": garnet, "ms": phengite}, temperature_c=700.0
    )
    assert np.isfinite(out["CoggonHolland2002Fe", "P_kbar"]).all()
    assert np.isfinite(out["CoggonHolland2002Mg", "P_kbar"]).all()
    out = tb.compare("Grt-Phe", {"grt": garnet, "ms": phengite}, pressure_kbar=25.0)
    assert np.isfinite(out["CoggonHolland2002", "T_C"]).all()
