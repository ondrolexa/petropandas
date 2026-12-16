"""The thermobarometer front door: phase roles, pairing, solve_pt, run and compare."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from petropandas import Grt, data
from petropandas import thermobaro as tb
from petropandas.thermobaro import (
    amphibole_barometer as ab,
)
from petropandas.thermobaro import (
    garnet_biotite as gb,
)
from petropandas.thermobaro import (
    olivine_liquid as ol,
)
from petropandas.thermobaro import (
    pyroxene as px,
)
from petropandas.thermobaro import (
    pyroxene_liquid as pl,
)
from petropandas.thermobaro import (
    two_pyroxene as tp,
)
from petropandas.thermobaro import (
    zircon,
)

pytestmark = pytest.mark.filterwarnings(
    "ignore:.*compositions\\(\\) is deprecated:DeprecationWarning"
)


_BK_OPX = {"SiO2": 56.99903, "Al2O3": 1.25146, "Cr2O3": 0.26337, "FeO": 6.42004, "MgO": 33.52752, "CaO": 1.53858}  # fmt: skip
_BK_CPX = {"SiO2": 55.56289, "Al2O3": 1.89475, "Cr2O3": 0.52958, "FeO": 4.43318, "MgO": 20.33242, "CaO": 16.15299, "Na2O": 1.09417}  # fmt: skip
_BK_GRT = {"SiO2": 42.25450, "TiO2": 0.28088, "Al2O3": 22.22844, "Cr2O3": 2.22683, "FeO": 7.40843, "MnO": 0.28269, "MgO": 20.73014, "CaO": 4.58810}  # fmt: skip
_P08_WR = {"SiO2": 50.2, "TiO2": 2.83, "Al2O3": 13.74, "FeO": 11.07, "MnO": 0.17, "MgO": 6.6, "CaO": 10.48, "Na2O": 2.49, "K2O": 0.57, "Cr2O3": 0.202}  # fmt: skip
_P08_CPX = {"SiO2": 52.9, "TiO2": 0.7, "Al2O3": 2.1, "FeO": 7.6, "MgO": 17.9, "CaO": 18.7, "Na2O": 0.27, "Cr2O3": 0.2}  # fmt: skip


def _mineral(name: str, n: int = 6) -> pd.DataFrame:
    m = data.minerals
    return m[m.Mineral == name].iloc[:n].reset_index(drop=True)


@pytest.fixture
def grt() -> pd.DataFrame:
    return _mineral("Garnet")


@pytest.fixture
def bt() -> pd.DataFrame:
    return _mineral("Biotite")


# ---------------------------------------------------------------------------
# pairing
# ---------------------------------------------------------------------------


class TestPairing:
    def test_equal_index_pairs_by_label(self) -> None:
        a = pd.DataFrame({"x": [1.0, 2.0, 3.0]}, index=[5, 6, 7])
        b = pd.DataFrame({"y": [10.0, 20.0, 30.0]}, index=[7, 5, 6])
        out, info = tb.align_phases({"a": a, "b": b})
        assert info["how"] == "index"
        assert out["b"]["y"].tolist() == [20.0, 30.0, 10.0]
        assert out["a"].index.equals(out["b"].index)

    def test_different_index_same_length_warns_and_is_positional(self) -> None:
        a = pd.DataFrame({"x": [1.0, 2.0]}, index=[0, 1])
        b = pd.DataFrame({"y": [10.0, 20.0]}, index=[8, 9])
        with pytest.warns(UserWarning, match="pair_on"):
            out, info = tb.align_phases({"a": a, "b": b})
        assert info["how"] == "position"
        assert out["b"]["y"].tolist() == [10.0, 20.0]
        assert out["a"].index.equals(out["b"].index)

    def test_explicit_position_does_not_warn(self) -> None:
        a = pd.DataFrame({"x": [1.0, 2.0]}, index=[0, 1])
        b = pd.DataFrame({"y": [10.0, 20.0]}, index=[8, 9])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _, info = tb.align_phases({"a": a, "b": b}, align="position")
        assert info["how"] == "position"

    def test_different_lengths_need_a_key(self) -> None:
        a = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
        b = pd.DataFrame({"y": [1.0, 2.0]})
        with pytest.raises(ValueError, match="pair_on"):
            tb.align_phases({"a": a, "b": b})

    def test_pair_on_column_keeps_matches_and_counts_the_rest(self) -> None:
        a = pd.DataFrame({"spot": [1, 2, 3, 4], "x": [1.0, 2.0, 3.0, 4.0]})
        b = pd.DataFrame({"spot": [4, 2, 9], "y": [40.0, 20.0, 90.0]})
        out, info = tb.align_phases({"a": a, "b": b}, pair_on="spot")
        assert info["how"] == "key:spot"
        assert info["n"] == 2
        assert info["unmatched"] == {"a": 2, "b": 1}
        assert out["a"]["x"].tolist() == [2.0, 4.0]
        assert out["b"]["y"].tolist() == [20.0, 40.0]

    def test_pair_on_index_level(self) -> None:
        a = pd.DataFrame({"x": [1.0, 2.0]}, index=pd.Index([1, 2], name="spot"))
        b = pd.DataFrame({"y": [20.0, 10.0]}, index=pd.Index([2, 1], name="spot"))
        out, _ = tb.align_phases({"a": a, "b": b}, pair_on="spot")
        assert out["b"]["y"].tolist() == [10.0, 20.0]

    def test_duplicate_keys_raise(self) -> None:
        a = pd.DataFrame({"spot": [1, 1], "x": [1.0, 2.0]})
        b = pd.DataFrame({"spot": [1, 2], "y": [1.0, 2.0]})
        with pytest.raises(ValueError, match="duplicate"):
            tb.align_phases({"a": a, "b": b}, pair_on="spot")

    def test_missing_key_raises(self) -> None:
        a = pd.DataFrame({"x": [1.0]})
        with pytest.raises(KeyError, match="pair_on"):
            tb.align_phases({"a": a, "b": a}, pair_on="nope")

    def test_series_input_is_reindexed_by_label(self) -> None:
        from petropandas.thermobaro._base import resolve

        s = pd.Series([1.0, 2.0, 3.0], index=[2, 0, 1])
        idx = pd.Index([0, 1, 2])
        assert resolve(s, None, idx).tolist() == [2.0, 3.0, 1.0]


# ---------------------------------------------------------------------------
# role front door
# ---------------------------------------------------------------------------


class TestRoles:
    def test_roles_equal_the_data_route(
        self, grt: pd.DataFrame, bt: pd.DataFrame
    ) -> None:
        by_role = gb.FerrySpear1978.temperature(grt=grt, bt=bt)
        table = gb.compositions(grt, bt)
        by_data = gb.FerrySpear1978.temperature(table)
        pd.testing.assert_series_equal(by_role["T_C"], by_data["T_C"])
        assert by_role["in_range"].tolist() == by_data["in_range"].tolist()

    def test_phases_dict_equals_role_keywords(
        self, grt: pd.DataFrame, bt: pd.DataFrame
    ) -> None:
        a = gb.HodgesSpear1982.temperature(grt=grt, bt=bt, pressure_kbar=5.0)
        b = gb.HodgesSpear1982.temperature(
            phases={"grt": grt, "bt": bt}, pressure_kbar=5.0
        )
        pd.testing.assert_frame_equal(a, b)

    def test_attrs_record_minerals_and_pairing(
        self, grt: pd.DataFrame, bt: pd.DataFrame
    ) -> None:
        r = gb.FerrySpear1978.temperature(grt=grt, bt=bt)
        assert set(r.attrs["minerals"]) == {"grt", "bt"}
        assert r.attrs["pairing"]["how"] == "index"
        assert r.attrs["calibration"] == "FerrySpear1978"

    def test_mineral_override_changes_the_result(
        self, grt: pd.DataFrame, bt: pd.DataFrame
    ) -> None:
        base = gb.FerrySpear1978.temperature(grt=grt, bt=bt)
        # a fixed Fe3+ fraction lowers the Fe2+ used in Fe/(Fe+Mg) only through the garnet formula
        alt = gb.FerrySpear1978.temperature(
            grt=grt, bt=bt, minerals={"grt": Grt.variant(fe3=0.5)}
        )
        assert alt.attrs["minerals"]["grt"] != base.attrs["minerals"]["grt"]

    def test_missing_role_is_named(self, grt: pd.DataFrame) -> None:
        with pytest.raises(TypeError, match="bt"):
            gb.FerrySpear1978.temperature(grt=grt)

    def test_role_and_table_together_is_refused(
        self, grt: pd.DataFrame, bt: pd.DataFrame
    ) -> None:
        with pytest.raises(TypeError):
            gb.FerrySpear1978.temperature(gb.compositions(grt, bt), grt=grt, bt=bt)

    def test_unknown_role_is_refused(self, grt: pd.DataFrame, bt: pd.DataFrame) -> None:
        with pytest.raises(TypeError):
            gb.FerrySpear1978.temperature(grt=grt, bt=bt, zzz=grt)

    def test_pair_on_through_the_front_door(
        self, grt: pd.DataFrame, bt: pd.DataFrame
    ) -> None:
        g = grt.assign(spot=range(len(grt)))
        b = bt.assign(spot=range(len(bt))).iloc[::-1]
        r = gb.FerrySpear1978.temperature(grt=g, bt=b, pair_on="spot")
        ref = gb.FerrySpear1978.temperature(grt=grt, bt=bt)
        assert r["T_C"].to_numpy() == pytest.approx(ref["T_C"].to_numpy())
        assert r.attrs["pairing"]["how"] == "key:spot"

    def test_brey_kohler_worked_example(self) -> None:
        opx, cpx, g = (pd.DataFrame([d]) for d in (_BK_OPX, _BK_CPX, _BK_GRT))
        t = px.BreyKohler1990.temperature(opx=opx, cpx=cpx, pressure_kbar=59.1)
        assert t["T_C"].iloc[0] == pytest.approx(1389.0, abs=1.5)
        p = px.BreyKohler1990AlInOpx.pressure(
            opx=opx, cpx=cpx, grt=g, temperature_c=1389.0
        )
        assert p["P_kbar"].iloc[0] == pytest.approx(59.1, abs=0.1)

    def test_putirka_table_4_from_oxides(self) -> None:
        liq, cpx = pd.DataFrame([_P08_WR]), pd.DataFrame([_P08_CPX])
        r = pl.Putirka2008Eq31.pressure(liq=liq, cpx=cpx, temperature_c=1214.0)
        assert r["P_kbar"].iloc[0] == pytest.approx(6.3, abs=0.06)
        r30 = pl.Putirka2008Eq30.pressure(liq=liq, cpx=cpx, temperature_c=1214.0)
        assert r30["P_kbar"].iloc[0] == pytest.approx(4.9, abs=0.06)

    def test_liquid_only_calibration_takes_one_role(self) -> None:
        liq = pd.DataFrame([_P08_WR])
        r = ol.Putirka2008Eq14.temperature(liq=liq)
        table = ol.Putirka2008Eq14.temperature(liq.oxides())
        assert r["T_C"].iloc[0] == pytest.approx(table["T_C"].iloc[0])

    def test_legacy_signatures_still_work(
        self, grt: pd.DataFrame, bt: pd.DataFrame
    ) -> None:
        table = gb.compositions(grt, bt)
        a = gb.FerrySpear1978.temperature(table)
        b = gb.FerrySpear1978.temperature(data=table)
        pd.testing.assert_frame_equal(a, b)

    def test_trace_role_reads_ppm_from_a_mineral_table(self) -> None:
        zrn = pd.DataFrame({"Ti_ppm": [10.0, 20.0]})
        r = zircon.WatsonHarrison2005.temperature(zrn=zrn)
        ref = zircon.WatsonHarrison2005.temperature(np.array([10.0, 20.0]))
        assert r["T_C"].to_numpy() == pytest.approx(ref["T_C"].to_numpy())
        oxide = pd.DataFrame(
            {"TiO2": [10.0 / 5995.1 * 1.0]}
        )  # wt% of TiO2 for ~1 ppm Ti
        r2 = zircon.WatsonHarrison2005.temperature(zrn=oxide.assign(TiO2=0.0016680))
        assert np.isfinite(r2["T_C"].iloc[0])


# ---------------------------------------------------------------------------
# solve_pt
# ---------------------------------------------------------------------------


def _two_px() -> tuple[pd.DataFrame, pd.DataFrame]:
    cpx = (52.3, 0.7, 3, 5.1, 0.11, 16.6, 21.5, 0.33, 0, 0.58)
    opx = (55, 0.34, 1.5, 11.3, 0.24, 30.7, 0.9, 0.01, 0, 0.19)
    cols = ("SiO2", "TiO2", "Al2O3", "FeO", "MnO", "MgO", "CaO", "Na2O", "K2O", "Cr2O3")
    return pd.DataFrame([opx], columns=cols), pd.DataFrame([cpx], columns=cols)


class TestSolvePT:
    def test_two_pyroxene_table_5(self) -> None:
        opx, cpx = _two_px()
        r = tb.solve_pt(tp.Putirka2008Eq36, tp.Putirka2008Eq39, opx=opx, cpx=cpx)
        assert bool(r["converged"].iloc[0])
        assert r["P_kbar"].iloc[0] == pytest.approx(3.4, abs=0.05)
        assert r["T_C"].iloc[0] == pytest.approx(985, abs=1)
        assert set(r.columns) >= {"T_C", "P_kbar", "converged", "n_iter", "in_range"}
        assert r.attrs["thermometer"] == "Putirka2008Eq36"

    def test_equals_the_legacy_loop(self) -> None:
        opx, cpx = _two_px()
        table = tp.compositions(opx, cpx)
        new = tb.solve_pt(tp.Putirka2008Eq36, tp.Putirka2008Eq39, table)
        with pytest.warns(DeprecationWarning):
            old = tp.putirka_two_px_pt(table)
        assert new["T_C"].iloc[0] == pytest.approx(old["T_C"].iloc[0], abs=1e-4)
        assert new["P_kbar"].iloc[0] == pytest.approx(old["P_kbar"].iloc[0], abs=1e-4)

    def test_any_compatible_pair(self) -> None:
        opx, cpx = _two_px()
        r = tb.solve_pt(tp.Putirka2008Eq37, tp.Putirka2008Eq38, opx=opx, cpx=cpx)
        # eq. 38 does not depend on T: the pressure is the printed 2.2 kbar
        assert r["P_kbar"].iloc[0] == pytest.approx(2.2, abs=0.05)
        assert r["T_C"].iloc[0] == pytest.approx(964, abs=1)

    def test_start_temperature_and_start_pressure_agree(self) -> None:
        opx, cpx = _two_px()
        a = tb.solve_pt(
            tp.Putirka2008Eq36, tp.Putirka2008Eq39, opx=opx, cpx=cpx, p0_kbar=5.0
        )
        b = tb.solve_pt(
            tp.Putirka2008Eq36, tp.Putirka2008Eq39, opx=opx, cpx=cpx, t0_c=1000.0
        )
        assert a["T_C"].iloc[0] == pytest.approx(b["T_C"].iloc[0], abs=1e-3)

    def test_both_starts_refused(self) -> None:
        opx, cpx = _two_px()
        with pytest.raises(ValueError, match="not both"):
            tb.solve_pt(
                tp.Putirka2008Eq36,
                tp.Putirka2008Eq39,
                opx=opx,
                cpx=cpx,
                p0_kbar=1.0,
                t0_c=900.0,
            )

    def test_rows_are_never_dropped(self) -> None:
        opx, cpx = _two_px()
        bad_opx = pd.concat(
            [opx, opx.assign(SiO2=0.0, MgO=0.0, FeO=0.0)], ignore_index=True
        )
        bad_cpx = pd.concat([cpx, cpx], ignore_index=True)
        r = tb.solve_pt(
            tp.Putirka2008Eq36, tp.Putirka2008Eq39, opx=bad_opx, cpx=bad_cpx
        )
        assert len(r) == 2
        assert bool(r["converged"].iloc[0])

    def test_data_and_roles_are_exclusive(self) -> None:
        opx, cpx = _two_px()
        table = tp.compositions(opx, cpx)
        with pytest.raises(TypeError, match="not both"):
            tb.solve_pt(tp.Putirka2008Eq36, tp.Putirka2008Eq39, table, opx=opx, cpx=cpx)
        with pytest.raises(TypeError, match="by role"):
            tb.solve_pt(tp.Putirka2008Eq36, tp.Putirka2008Eq39)

    def test_thermometer_without_pressure_is_refused(self) -> None:
        opx, cpx = _two_px()
        with pytest.raises(ValueError, match="pressure"):
            tb.solve_pt(tp.Putirka2008Eq38, tp.Putirka2008Eq39, opx=opx, cpx=cpx)

    def test_cross_method_pair_needs_every_role(self) -> None:
        opx, cpx = _two_px()
        with pytest.raises(TypeError, match="grt"):
            tb.solve_pt(px.BreyKohler1990, px.BreyKohler1990AlInOpx, opx=opx, cpx=cpx)


class TestDeprecations:
    def test_legacy_loops_warn(self) -> None:
        opx, cpx = _two_px()
        with pytest.warns(DeprecationWarning, match="solve_pt"):
            tp.putirka_two_px_pt(tp.compositions(opx, cpx))
        liq, c = pd.DataFrame([_P08_WR]), pd.DataFrame([_P08_CPX])
        with pytest.warns(DeprecationWarning, match="0.4.0"):
            pl.putirka_pt(pl.compositions(liq, c))
        amph = data.minerals.oxides.select("Amphibole", on="Mineral").head(2)
        from petropandas.thermobaro import amphibole_plagioclase as ap

        with pytest.warns(DeprecationWarning):
            ap.holland_blundy_fe3(amph)
        with pytest.warns(DeprecationWarning):
            ab.anderson_smith_pt(
                ab.AndersonSmith1995
                and ap.compositions(amph, _mineral("Plagioclase", 2).iloc[:2])
            )


# ---------------------------------------------------------------------------
# orchestration
# ---------------------------------------------------------------------------


class TestOrchestration:
    def test_methods_for(self) -> None:
        assert tb.methods_for(["grt", "bt"]) == ["Grt-Bt", "Ti-in-biotite"]
        assert "Al-in-Opx" in tb.methods_for({"opx": 1, "grt": 2})
        assert tb.methods_for([]) == []
        both = tb.methods_for(["opx", "cpx"])
        assert {"Opx-Cpx", "Ca-in-Opx", "Na-Opx-Cpx", "Opx-Cpx-P"} <= set(both)

    def test_run_with_a_dict(self, grt: pd.DataFrame, bt: pd.DataFrame) -> None:
        r = tb.run({"grt": grt, "bt": bt}, pressure_kbar=6.0)
        assert list(r.columns[:2]) == ["method", "calibration"]
        assert set(r["method"]) == {"Grt-Bt", "Ti-in-biotite"}
        r = r[r["method"] == "Grt-Bt"]
        assert r.index.name == "pair"
        assert len(r) == len(grt)
        ref = gb.FerrySpear1978.temperature(grt=grt, bt=bt, pressure_kbar=6.0)
        got = r[r["calibration"] == "FerrySpear1978"]["T_C"]
        assert got.to_numpy() == pytest.approx(ref["T_C"].to_numpy())

    def test_run_resolves_mineral_names(
        self, grt: pd.DataFrame, bt: pd.DataFrame
    ) -> None:
        r = tb.run({"Garnet": grt, "Biotite": bt}, pressure_kbar=6.0)
        assert set(r["method"]) == {"Grt-Bt", "Ti-in-biotite"}

    def test_run_with_a_long_table_and_pair_on(self) -> None:
        m = data.minerals
        long = m[m.Mineral.isin(["Garnet", "Biotite"])].copy()
        long["spot"] = long.groupby("Mineral").cumcount()
        r = tb.run(long, pair_on="spot", pressure_kbar=6.0)
        assert set(r["method"]) == {"Grt-Bt", "Ti-in-biotite"}
        assert r.attrs["pairing"]["how"] == "key:spot"
        assert r.attrs["pairing"]["unmatched"] == {"grt": 0, "bt": 0}

    def test_run_skips_what_needs_a_missing_pressure(self) -> None:
        opx, cpx = _two_px()
        r = tb.run({"opx": opx, "cpx": cpx})
        assert "Opx-Cpx-P" not in set(r["method"])
        assert any(s["method"] == "Opx-Cpx-P" for s in r.attrs["skipped"])
        r2 = tb.run({"opx": opx, "cpx": cpx}, pressure_kbar=5.0, temperature_c=1000.0)
        assert "Opx-Cpx-P" in set(r2["method"])

    def test_run_all_calibrations(self, grt: pd.DataFrame, bt: pd.DataFrame) -> None:
        r = tb.run(
            {"grt": grt, "bt": bt},
            calibrations="all",
            pressure_kbar=6.0,
            methods=["Grt-Bt"],
        )
        assert set(r["calibration"]) == {
            c.name for c in tb.registry.by_method("Grt-Bt")
        }

    def test_run_methods_filter_and_errors(
        self, grt: pd.DataFrame, bt: pd.DataFrame
    ) -> None:
        with pytest.raises(ValueError, match="unknown method"):
            tb.run({"grt": grt, "bt": bt}, methods=["nope"])
        with pytest.raises(ValueError, match="phase_col"):
            tb.run(grt.drop(columns="Mineral"))
        with pytest.raises(ValueError, match="no phases"):
            tb.run({})

    def test_compare(self, grt: pd.DataFrame, bt: pd.DataFrame) -> None:
        c = tb.compare("Grt-Bt", {"grt": grt, "bt": bt}, pressure_kbar=6.0)
        names = {c_.name for c_ in tb.registry.by_method("Grt-Bt")}
        assert set(c.columns.get_level_values(0)) == names
        t = c.xs("T_C", axis=1, level=1)
        assert t.shape == (len(grt), len(names))
        ref = gb.FerrySpear1978.temperature(grt=grt, bt=bt, pressure_kbar=6.0)
        assert t["FerrySpear1978"].to_numpy() == pytest.approx(ref["T_C"].to_numpy())

    def test_compare_of_a_barometer(self) -> None:
        amph = _mineral("Amphibole", 3)
        c = tb.compare("Al-in-Hbl", {"amp": amph}, temperature_c=700.0)
        assert "P_kbar" in set(c.columns.get_level_values(1))

    def test_every_pair_calibration_has_roles(self) -> None:
        for cal in tb.registry:
            if cal.method in ("Mt-Ilm",):
                assert cal.roles_needed == ("mt", "ilm")
            if cal.spec is not None:
                assert set(cal.roles_needed) <= set(cal.spec.names)
                assert cal.solves_for in ("T", "P")
