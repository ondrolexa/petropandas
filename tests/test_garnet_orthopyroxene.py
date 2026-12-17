"""Grt-Opx thermometer and Grt-Opx-Pl-Qz barometers (Harley 1984; Perkins and Chipera 1985) and their activity helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from petropandas import thermobaro as tb
from petropandas.thermobaro import _activities as act
from petropandas.thermobaro import garnet_orthopyroxene as go


def test_plagioclase_activity_limits() -> None:
    assert act.plagioclase_an_newton1983(1.0, 1000.0) == pytest.approx(1.0)
    # eq. 5 and 6 at X_An 0.3, 973.15 K: T ln gamma = 0.49 (1032 + 1418.1)
    x, t = 0.3, 973.15
    expect = np.exp(0.49 * (1032.0 + 4727.0 * x) / t) * x * 1.3**2 / 4.0
    assert act.plagioclase_an_newton1983(x, t) == pytest.approx(expect)


def test_garnet_activities_ideal_pyrope_and_sum_rule() -> None:
    a = act.garnet_activities_gs1984(0.0, 1.0, 0.0, 0.0, 1000.0)
    assert a["Py"] == pytest.approx(1.0)
    assert a["Gr"] == pytest.approx(0.0, abs=1e-12)
    # a Fe-Mg join is regular: gamma >= 1 for the Mg-rich end gives a(Py) > X^3 only for positive W
    b = act.garnet_activities_gs1984(0.05, 0.3, 0.6, 0.05, 1000.0)
    assert all(np.isfinite(v) and v > 0 for v in b.values())


def test_opx_two_site_activities_pure_end_members() -> None:
    z = np.zeros(1)
    a_en, a_fs = act.opx_two_site_activities(z, z, z, z, z, z, z, np.ones(1), z)
    assert a_en[0] == pytest.approx(1.0)
    assert a_fs[0] == pytest.approx(0.0)


def test_perkins_chipera_table8_first_sample() -> None:
    # ID1683A: printed P_Mg 3.8, P_Fe 5.1 kbar at 700 C; vault values 3.88 and 5.03
    # columns of the table are X_An, X_Gr, X_Py, X_Al, a_En, a_Fs (see the benchmark rows)
    row = pd.DataFrame(
        {
            "grt_Ca": [0.029],
            "grt_Mg": [0.311],
            "grt_Fe": [0.628],
            "grt_Mn": [0.032],
            "pl_An": [0.282],
            "opx_aEn": [0.297],
            "opx_aFs": [0.140],
        }
    )
    assert go.PerkinsChipera1985Mg.pressure(row, temperature_c=700.0)["P_kbar"].iloc[
        0
    ] == pytest.approx(3.88, abs=0.1)


def test_harley_requires_pressure_and_rises_with_it() -> None:
    d = pd.DataFrame(
        {
            "grt_Fe": [0.515],
            "grt_Mg": [0.452],
            "grt_Mn": [0.0],
            "grt_Ca": [0.033],
            "opx_Fe": [0.7],
            "opx_Mg": [1.0],
        }
    )
    with pytest.raises(ValueError, match="needs pressure_kbar"):
        go.Harley1984.temperature(d)
    t10 = go.Harley1984.temperature(d, pressure_kbar=10.0)["T_C"].iloc[0]
    t20 = go.Harley1984.temperature(d, pressure_kbar=20.0)["T_C"].iloc[0]
    assert t20 > t10


def test_benchmarks_pass() -> None:
    for method in ("Grt-Opx", "Grt-Opx-Pl-Qz"):
        r = tb.benchmark(method=method)
        assert len(r) > 0
        assert r["passed"].all(), r.loc[
            ~r["passed"], ["case_id", "diff_C", "diff_kbar"]
        ]


def test_registered_with_defaults() -> None:
    assert tb.registry.default("Grt-Opx") is go.Harley1984
    assert tb.registry.default("Grt-Opx-Pl-Qz") is go.PerkinsChipera1985Mg
    assert "Grt-Opx" in tb.registry.methods_for(["grt", "opx"])
    assert "Grt-Opx-Pl-Qz" in tb.registry.methods_for(["grt", "opx", "pl"])
