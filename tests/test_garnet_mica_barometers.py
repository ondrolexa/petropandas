"""Wu et al. (2004) GBPQ and Wu and Zhao (2006) GM / GMPQ, from the oxides of the authors' spreadsheets."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from petropandas import thermobaro as tb
from petropandas.thermobaro import garnet_biotite_barometers as gbb
from petropandas.thermobaro import garnet_muscovite as gm

OXIDES = ["SiO2", "TiO2", "Al2O3", "FeO", "MnO", "MgO", "CaO", "Na2O", "K2O"]

# Wu and Zhao 2006 spreadsheet, rows 1-4: muscovite, plagioclase, garnet (wt%), input T (C) and P (bar) of model A,
# and the cached results T(GM a) (C), P(Mg a), P(Fe a) (bar)
WZ = {
    "mus": [
        [46.18, 0.33, 36.35, 1.08, 0.0, 0.48, 0.01, 1.42, 9.1],
        [46.21, 0.34, 35.63, 1.12, 0.0, 0.49, 0.01, 1.39, 9.24],
        [45.53, 0.41, 36.41, 1.04, 0.0, 0.57, 0.01, 1.25, 9.4],
        [44.89, 0.35, 34.43, 2.5, 0.0, 0.56, 0.03, 1.09, 10.13],
    ],
    "pl": [
        [61.96, 0.0, 23.65, 0.0, 0.0, 0.0, 5.34, 8.78, 0.05],
        [61.89, 0.0, 23.6, 0.0, 0.0, 0.0, 5.14, 8.83, 0.1],
        [60.6, 0.0, 24.91, 0.0, 0.0, 0.0, 6.36, 8.11, 0.05],
        [56.55, 0.0, 27.61, 0.0, 0.0, 0.0, 9.33, 6.19, 0.18],
    ],
    "grt": [
        [36.72, 0.03, 21.08, 36.7, 2.21, 2.21, 1.27, 0.0, 0.0],
        [36.74, 0.03, 20.36, 36.8, 2.17, 2.26, 1.23, 0.0, 0.0],
        [36.99, 0.03, 20.78, 36.56, 1.45, 2.73, 1.43, 0.0, 0.0],
        [36.97, 0.03, 20.74, 32.21, 4.91, 2.9, 2.18, 0.0, 0.0],
    ],
    "T": [509.0, 512.0, 528.0, 591.0],
    "P": [2257.0, 2301.0, 2432.0, 3507.0],
    "TGMa": [508.607681818282, 512.301157202729, 528.209332195196, 591.04373579221],
    "Pmga": [2321.32769152276, 2361.82218398816, 2494.26621250282, 3531.37494883],
    "Pfea": [2192.16767108717, 2239.66193376133, 2370.02691714924, 3482.77620735194],
}
FRAMES = {k: pd.DataFrame(WZ[k], columns=OXIDES) for k in ("mus", "pl", "grt")}
P_KBAR = np.array(WZ["P"]) / 1000.0
T_C = np.array(WZ["T"])


def test_gm_thermometer_from_oxides_matches_the_workbook() -> None:
    res = gm.WuZhao2006A.temperature(
        grt=FRAMES["grt"], ms=FRAMES["mus"], pressure_kbar=P_KBAR
    )
    assert np.allclose(res["T_C"], WZ["TGMa"], atol=0.05)


@pytest.mark.parametrize(
    ("cal", "key"), [(gm.WuZhao2006MgA, "Pmga"), (gm.WuZhao2006FeA, "Pfea")]
)
def test_gmpq_barometer_from_oxides_matches_the_workbook(cal, key) -> None:
    res = cal.pressure(
        grt=FRAMES["grt"], ms=FRAMES["mus"], pl=FRAMES["pl"], temperature_c=T_C
    )
    assert np.allclose(res["P_kbar"], np.array(WZ[key]) / 1000.0, atol=0.002)


def test_gm_and_gmpq_close_to_the_stored_iteration_pair() -> None:
    res = tb.solve_pt(
        gm.WuZhao2006A,
        gm.WuZhao2006MgA,
        grt=FRAMES["grt"],
        ms=FRAMES["mus"],
        pl=FRAMES["pl"],
    )
    assert res["converged"].all()
    # the workbook closes T with the mean of the Mg and Fe pressures; the Mg barometer alone is within 0.1 kbar
    assert np.allclose(res["T_C"], T_C, atol=2.0)
    assert np.allclose(res["P_kbar"], P_KBAR, atol=0.15)


def test_model_b_differs_from_model_a() -> None:
    a = gm.WuZhao2006A.temperature(
        grt=FRAMES["grt"], ms=FRAMES["mus"], pressure_kbar=P_KBAR
    )["T_C"]
    b = gm.WuZhao2006B.temperature(
        grt=FRAMES["grt"], ms=FRAMES["mus"], pressure_kbar=P_KBAR
    )["T_C"]
    assert (a - b).abs().max() > 1.0


def test_wu2004_on_the_workbook_rows() -> None:
    # sample BK2 of the Wu et al. 2004 workbook: P(1) 10100.96 bar and P(2) 10271.42 bar at 595 C
    bt = pd.DataFrame(
        [[36.96, 1.5, 18.28, 17.21, 0.06, 11.9, 0.02, 0.25, 8.53]], columns=OXIDES
    )
    pl = pd.DataFrame([[62.39, 0, 23.24, 0.09, 0, 0, 4.62, 8.9, 0.05]], columns=OXIDES)
    grt = pd.DataFrame(
        [[37.43, 0.05, 21.05, 31.93, 0.86, 3.05, 6.52, 0, 0]], columns=OXIDES
    )
    for cal, ref in ((gbb.WuEtAl2004Mg, 10.10096), (gbb.WuEtAl2004Fe, 10.27142)):
        p = cal.pressure(grt=grt, bt=bt, pl=pl, temperature_c=595.0)["P_kbar"].iloc[0]
        assert p == pytest.approx(ref, abs=0.2)


def test_benchmarks_pass() -> None:
    for method, n in (("Grt-Bt-Pl-Qz", 6), ("Grt-Ms", 84), ("Grt-Ms-Pl-Qz", 148)):
        r = tb.benchmark(method=method)
        assert len(r) == n
        assert r["passed"].all()
