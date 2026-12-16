"""Holdaway et al. (1997) garnet-biotite thermometer."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from petropandas import Bt, Grt, data
from petropandas import thermobaro as tb
from petropandas.thermobaro import garnet_biotite as gb

M = data.minerals


@pytest.fixture
def pairs() -> dict[str, pd.DataFrame]:
    return {
        "grt": M[M.Mineral == "Garnet"].head(4).reset_index(drop=True),
        "bt": M[M.Mineral == "Biotite"].head(4).reset_index(drop=True),
    }


class TestMaine:
    def test_table_6_pairs(self) -> None:
        r = tb.benchmark(method="Grt-Bt")
        h = r[r["calibration"] == "Holdaway1997"]
        assert len(h) == 98 and h["passed"].all()
        d = h["T_C"] - h["expected_T_C"]
        # the Mn and biotite terms are a reconstruction (vault): mean -4.4, rms 6.6, max 19 C
        assert d.mean() == pytest.approx(-4.41, abs=0.05)
        assert np.sqrt((d**2).mean()) == pytest.approx(6.58, abs=0.05)
        assert d.abs().max() < 19.5

    def test_assemblage_averages_of_table_8(self) -> None:
        r = tb.benchmark(method="Grt-Bt")
        h = r[r["calibration"] == "Holdaway1997"].copy()
        h["assemblage"] = h["locator"].str.extract(r"assemblage (\w)")[0]
        mean = h.groupby("assemblage")["T_C"].mean()
        # Table 8, entry 1: 573.6, 580.9, 600.3, 613.4, 632.6, 639.4; within 10 C
        printed = pd.Series(
            [573.6, 580.9, 600.3, 613.4, 632.6, 639.4], index=list("ABCDEF")
        )
        assert (mean - printed).abs().max() < 10.0

    def test_in_range_follows_the_experimental_range(self) -> None:
        r = tb.benchmark(method="Grt-Bt")
        h = r[(r["calibration"] == "Holdaway1997")]
        assert (h["in_range"] == (h["T_C"] >= 575)).mean() > 0.9


class TestFrontDoor:
    def test_defaults_are_fixed_fraction_variants(self, pairs) -> None:
        r = gb.Holdaway1997.temperature(
            grt=pairs["grt"], bt=pairs["bt"], pressure_kbar=4.0
        )
        assert len(r) == 4 and np.isfinite(r["T_C"]).all()
        mins = r.attrs["minerals"]
        assert (
            "fe3=0.03" in mins["grt"]
            and "fe3=0.116" in mins["bt"]
            and "n_oxygens=12" in mins["bt"]
        )

    def test_minerals_override(self, pairs) -> None:
        kw = {"grt": pairs["grt"], "bt": pairs["bt"], "pressure_kbar": 4.0}
        base = gb.Holdaway1997.temperature(**kw)["T_C"]
        more = gb.Holdaway1997.temperature(
            **kw, minerals={"bt": Bt.variant(n_oxygens=12, fe3=0.25)}
        )["T_C"]
        assert not np.allclose(base, more)
        assert (
            more < base
        ).all()  # more Fe3+ in biotite: less Fe2+, a lower temperature
        # the default is not what the other Grt-Bt calibrations use
        ferry = gb.FerrySpear1978.temperature(
            grt=pairs["grt"], bt=pairs["bt"], pressure_kbar=4.0
        )
        assert not np.allclose(ferry["T_C"], base)

    def test_data_route_equals_role_route(self, pairs) -> None:
        from petropandas.thermobaro.garnet_biotite import _holdaway_table

        mins = {"grt": Grt.variant(fe3=0.03), "bt": Bt.variant(n_oxygens=12, fe3=0.116)}
        table = _holdaway_table(pairs, mins)
        a = gb.Holdaway1997.temperature(table, pressure_kbar=4.0)["T_C"]
        b = gb.Holdaway1997.temperature(
            grt=pairs["grt"], bt=pairs["bt"], pressure_kbar=4.0
        )["T_C"]
        assert np.allclose(a, b)

    def test_needs_pressure_and_compare(self, pairs) -> None:
        with pytest.raises(ValueError, match="needs pressure_kbar"):
            gb.Holdaway1997.temperature(grt=pairs["grt"], bt=pairs["bt"])
        c = tb.compare("Grt-Bt", pairs, pressure_kbar=4.0)
        assert "Holdaway1997" in set(c.columns.get_level_values(0))

    def test_run_includes_it_and_solve_pt_couples_it(self, pairs) -> None:
        run = tb.run(pairs, pressure_kbar=4.0, calibrations="all")
        assert "Holdaway1997" in set(run["calibration"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gasp = tb.registry.get("GASP", "HodgesSpear1982")
            pl = pd.DataFrame(
                [{"SiO2": 56.0, "Al2O3": 27.0, "CaO": 9.5, "Na2O": 6.0, "K2O": 0.2}] * 4
            )
            res = tb.solve_pt(
                gb.Holdaway1997, gasp, grt=pairs["grt"], bt=pairs["bt"], pl=pl
            )
        assert "converged" in res.columns


def test_methodspec_defaults_do_not_change_other_calibrations() -> None:
    assert gb.FerrySpear1978.spec.minerals()["grt"] == Grt
    assert gb.Holdaway1997.spec.minerals()["grt"] == Grt.variant(fe3=0.03)
