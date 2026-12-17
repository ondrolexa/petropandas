"""Holdaway (2000) 5AV and Kaneko and Miyano (2004) garnet-biotite and garnet-cordierite thermometers."""

from __future__ import annotations

import numpy as np
import pandas as pd

from petropandas import thermobaro as tb
from petropandas.thermobaro import _activities as act
from petropandas.thermobaro import garnet_biotite as gb
from petropandas.thermobaro import garnet_cordierite as gcr

OXIDES = ["SiO2", "TiO2", "Al2O3", "FeO", "MnO", "MgO", "CaO", "Na2O", "K2O"]
# the three samples of the workbook of Wu et al. (2004), Table S2: oxides wt%, T (C), P (bar), workbook T(Grt-Bt)
BT = [
    [36.96, 1.5, 18.28, 17.21, 0.06, 11.9, 0.02, 0.25, 8.53],
    [36.1, 1.33, 17.99, 18.88, 0.07, 11.45, 0.02, 0.17, 8.35],
    [34.24, 1.09, 19.5, 25.29, 0.12, 6.49, 0.06, 0.04, 9.77],
]
GRT = [
    [37.43, 0.05, 21.05, 31.93, 0.86, 3.05, 6.52, 0, 0],
    [37.14, 0.07, 20.88, 30.37, 1.09, 2.36, 8.25, 0, 0],
    [37.18, 0, 21.13, 29.3, 5.63, 0.65, 6.7, 0, 0],
]
P_BAR = np.array([10186.0, 11293.0, 7449.47448614927])
T_WORKBOOK = np.array([594.569068494096, 587.594562234548, 504.782862839885])


def test_garnet_polynomials_are_arrays_and_symmetric_in_form() -> None:
    a = np.array([0.6, 0.5])
    p = act.holdaway_garnet_polynomials(
        a, np.array([0.2, 0.3]), np.array([0.15, 0.15]), np.array([0.05, 0.05])
    )
    assert set(p) == {"Fea", "Feb", "Fec", "Mga", "Mgb", "Mgc", "Caa", "Cab", "Cac"}
    assert all(v.shape == (2,) for v in p.values())


def test_km_margules_endmember_limits() -> None:
    # pure pyrope: only the Mg2 term of A5-A7 is left
    z, o = np.zeros(1), np.ones(1)
    w_h, w_s, w_v = act.kaneko_miyano_margules(z, o, z, z)
    assert (w_h[0], w_s[0], w_v[0]) == (-1891, -2.00, 0.000)


def test_holdaway2000_from_oxides_reproduces_the_workbook() -> None:
    grt = pd.DataFrame(GRT, columns=OXIDES)
    bt = pd.DataFrame(BT, columns=OXIDES)
    res = tb.registry.get("Grt-Bt", "Holdaway2000").temperature(
        grt=grt, bt=bt, pressure_kbar=P_BAR / 1000.0, entropy_al=280.396
    )
    # the workbook normalises biotite to 11 O on total FeO and then splits off Fe3+; the package re-normalises with
    # Fe3+ (more oxygen per cation), which moves Al(VI) and so T by up to 2.6 C on the Fe-rich sample 85-144.
    # The equation itself is pinned to the workbook to 0.05 C by the benchmark rows (data= table).
    assert np.allclose(res["T_C"], T_WORKBOOK, atol=3.0), (
        res["T_C"].to_numpy() - T_WORKBOOK
    )
    paper = tb.registry.get("Grt-Bt", "Holdaway2000").temperature(
        grt=grt, bt=bt, pressure_kbar=P_BAR / 1000.0
    )
    # Table 3 prints 280.306: the temperature is a little higher than with the workbook digit
    assert (paper["T_C"] - res["T_C"]).between(0.0, 0.2).all()


def test_kaneko_miyano_runs_from_oxides_and_case_b_adds_fe3() -> None:
    grt = pd.DataFrame(GRT, columns=OXIDES)
    bt = pd.DataFrame(BT, columns=OXIDES)
    a = gb.KanekoMiyano2004A.temperature(grt=grt, bt=bt, pressure_kbar=5.0)
    b = gb.KanekoMiyano2004B.temperature(grt=grt, bt=bt, pressure_kbar=5.0)
    assert np.isfinite(a["T_C"]).all() and np.isfinite(b["T_C"]).all()
    assert not np.allclose(a["T_C"], b["T_C"])
    # the temperatures are in the neighbourhood of the Holdaway (2000) ones (within the paper's 2 sigma of 30 C, +- the Fe3+ recipe)
    assert np.all(np.abs(a["T_C"].to_numpy() - T_WORKBOOK) < 60.0)


def test_garnet_cordierite_roles() -> None:
    grt = pd.DataFrame(GRT, columns=OXIDES)
    crd = pd.DataFrame(
        {
            "SiO2": [48.5] * 3,
            "Al2O3": [32.5] * 3,
            "FeO": [8.0, 9.0, 10.0],
            "MnO": [0.1] * 3,
            "MgO": [8.0, 7.0, 6.0],
        }
    )
    res = gcr.KanekoMiyano2004.temperature(grt=grt, crd=crd, pressure_kbar=6.0)
    assert np.isfinite(res["T_C"]).all()


def test_benchmarks_pass() -> None:
    for method in ("Grt-Bt", "Grt-Crd"):
        r = tb.benchmark(method=method)
        assert r["passed"].all(), r.loc[~r["passed"], ["case_id", "diff_C"]]
    assert len(tb.benchmark(calibration="KanekoMiyano2004A")) == 47
    assert len(tb.benchmark(method="Grt-Crd")) == 154
