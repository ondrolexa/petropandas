"""Kohn and Spear (1990) Grt-Hbl-Pl-Qz barometers, from the printed Table 2 oxides to pressure."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from petropandas import thermobaro as tb
from petropandas.thermobaro import garnet_hornblende_barometers as gh

NAMES = ["CD-301G", "BP-3A", "CD-303N", "VI-1U", "71-49H"]
AMP = pd.DataFrame(
    {
        "SiO2": [42.44, 43.82, 41.98, 42.99, 42.20],
        "Al2O3": [19.48, 14.98, 17.67, 17.79, 17.61],
        "TiO2": [0.42, 0.70, 0.52, 0.63, 0.30],
        "MgO": [8.94, 9.03, 9.09, 9.17, 7.01],
        "FeO": [13.99, 16.84, 14.23, 13.94, 17.37],
        "MnO": [0.30, 0.26, 0.10, 0.19, 0.29],
        "CaO": [10.66, 11.25, 11.27, 11.01, 11.05],
        "Na2O": [2.10, 1.25, 1.90, 1.90, 1.25],
        "K2O": [0.35, 0.64, 0.41, 0.45, 0.29],
    },
    index=NAMES,
)
GRT = pd.DataFrame(
    {
        "SiO2": [38.42, 38.34, 37.77, 38.52, 37.75],
        "Al2O3": [21.93, 22.02, 21.60, 22.25, 21.17],
        "MgO": [4.35, 3.30, 3.76, 3.56, 2.35],
        "FeO": [28.75, 28.84, 29.29, 29.43, 30.44],
        "MnO": [3.38, 2.83, 2.31, 3.29, 3.37],
        "CaO": [4.78, 7.03, 6.08, 5.92, 4.48],
    },
    index=NAMES,
)
AN = np.array([34.5, 26.8, 30.2, 33.9, 59.8]) / 100.0
T_C = pd.Series([575.0, 600.0, 565.0, 565.0, 520.0], index=NAMES)
# printed Table 3 ln K_eq (Fe, Mg) of the same samples, and the equation applied to them (kbar)
LN_K = {
    "Fe": [0.42, 2.76, 2.33, 1.18, -4.38],
    "Mg": [-3.42, -1.20, -1.87, -3.30, -8.82],
}


def _plagioclase() -> pd.DataFrame:
    # mixtures of anorthite and albite by mole fraction (wt% oxides), enough for X_An
    an = {"SiO2": 43.19, "Al2O3": 36.65, "CaO": 20.16, "Na2O": 0.0}
    ab = {"SiO2": 68.74, "Al2O3": 19.44, "CaO": 0.0, "Na2O": 11.82}
    w = AN * 278.21 / (AN * 278.21 + (1 - AN) * 262.22)  # weight fraction of anorthite
    return pd.DataFrame({k: w * an[k] + (1 - w) * ab[k] for k in an}, index=NAMES)


def test_pressure_from_oxides_matches_equation_on_printed_ln_k() -> None:
    pl = _plagioclase()
    for form, cal in (("Mg", gh.KohnSpear1990Mg), ("Fe", gh.KohnSpear1990Fe)):
        res = cal.pressure(grt=GRT, amp=AMP, pl=pl, temperature_c=T_C)
        t = T_C.to_numpy() + 273.15
        lnk = np.array(LN_K[form])
        a, b, c = (79507.0, 29.14, 10.988) if form == "Mg" else (35327.0, 56.09, 11.906)
        expect = (a + t * (b + 8.3144 * lnk)) / c / 1000.0
        assert np.allclose(res["P_kbar"], expect, atol=0.15), res["P_kbar"] - expect


def test_ln_k_matches_printed_table3() -> None:
    pl = _plagioclase()
    cols = gh._table(
        {"grt": GRT, "amp": AMP, "pl": pl},
        gh.SPEC.minerals(),
    )
    c = {k: cols[k].to_numpy() for k in cols}
    for form in ("Fe", "Mg"):
        got = gh.ln_k(c, T_C.to_numpy(), form)
        assert np.allclose(got, LN_K[form], atol=0.06), (form, got)


def test_benchmarks_pass() -> None:
    r = tb.benchmark(method="Grt-Hbl-Pl-Qz")
    assert len(r) == 10
    assert r["passed"].all()


def test_pressure_needs_temperature() -> None:
    with pytest.raises(ValueError, match="needs temperature_c"):
        gh.KohnSpear1990Mg.pressure(
            pd.DataFrame(np.ones((1, len(gh.COLUMNS))), columns=list(gh.COLUMNS))
        )
