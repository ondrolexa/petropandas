"""Graham-Powell Grt-Hbl, Fabries Ol-Sp, carbonate solvus, Stormer two-feldspar and Hodges-Spear GASP."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from petropandas import data
from petropandas import thermobaro as tb
from petropandas.thermobaro import solution_models as sm

M = data.minerals


def _rows(name: str, n: int = 3) -> pd.DataFrame:
    return M[M.Mineral == name].head(n).reset_index(drop=True)


class TestBenchmarks:
    @pytest.mark.parametrize(
        "method", ["Grt-Hbl", "Ol-Sp", "Cc-Dol", "Two-Feldspar", "GASP"]
    )
    def test_every_case_passes(self, method: str) -> None:
        r = tb.benchmark(method=method)
        assert len(r) > 0
        assert r["passed"].all(), r.loc[~r["passed"], "case_id"].tolist()

    def test_case_counts(self) -> None:
        sizes = {m: len(tb.benchmark(method=m)) for m in ("Grt-Hbl", "GASP")}
        assert sizes == {
            "Grt-Hbl": 47,
            "GASP": 54,
        }  # 21 Hodges-Spear + 33 Newton-Haselton


class TestGrtHbl:
    def test_equation(self) -> None:
        k, x = np.exp(1.316), 0.304  # sample G3 of Table 1: 763 C printed
        d = pd.DataFrame(
            {"grt_Fe": [k], "grt_Mg": [1.0], "grt_Mn": [0.0],
             "grt_Ca": [x * (k + 1) / (1 - x)], "amp_Fe2": [1.0], "amp_Mg": [1.0]}
        )  # fmt: skip
        assert sm.GrahamPowell1984.temperature(d)["T_C"].iloc[0] == pytest.approx(
            763, abs=1.0
        )

    def test_manganese_and_temperature_limits(self) -> None:
        k = np.exp(1.2)
        d = pd.DataFrame(
            {"grt_Fe": [k, k], "grt_Mg": [1.0, 1.0], "grt_Mn": [0.0, 1.0],
             "grt_Ca": [0.3, 0.3], "amp_Fe2": [1.0, 1.0], "amp_Mg": [1.0, 1.0]}
        )  # fmt: skip
        with pytest.warns(UserWarning, match="outside"):
            r = sm.GrahamPowell1984.temperature(d)
        assert r["in_range"].tolist() == [True, False]  # X_Mn > 0.1

    def test_by_role(self) -> None:
        grt, amp = _rows("Garnet"), _rows("Amphibole")
        r = sm.GrahamPowell1984.temperature(grt=grt, amp=amp)
        assert len(r) == 3 and r["T_C"].notna().all()
        assert r.attrs["minerals"]["grt"].startswith("Garnet")
        assert tb.registry.default("Grt-Hbl") is sm.GrahamPowell1984
        with pytest.raises(ValueError, match="no pressure term"):
            sm.GrahamPowell1984.temperature(grt=grt, amp=amp, pressure_kbar=5.0)


class TestOlSp:
    def test_isotherm_round_trip_and_printed_constants(self) -> None:
        # eqs. 15-16 at the isotherms of Fig. 2: ln K3, ln K4 printed 0.81, 2.54 (700 C) and 0.34, 1.06 (1200 C)
        for t_c, k3, k4 in ((700, 0.81, 2.54), (1200, 0.34, 1.06)):
            t = t_c + 273.15
            assert 1343 / t - 0.571 == pytest.approx(k3, abs=0.01)
            assert 4250 / t - 1.825 == pytest.approx(k4, abs=0.01)

    def test_iron_correction(self) -> None:
        kd = np.exp(1343 / 1173.15 - 0.571 + 0.3 * (4250 / 1173.15 - 1.825))
        d = pd.DataFrame(
            {"ol_Fe": [1.0], "ol_Mg": [kd], "sp_Fe2": [1.0], "sp_Mg": [1.0],
             "sp_Cr": [0.3], "sp_Al": [0.7], "sp_Fe3": [0.0]}
        )  # fmt: skip
        assert sm.Fabries1979.temperature(d)["T_C"].iloc[0] == pytest.approx(900.0)
        # the same ln K_D with Fe3+ in the spinel is a higher temperature (ln K_D0 = ln K_D - 4 Y_Fe3)
        fe3 = d.assign(sp_Al=0.6, sp_Fe3=0.1)
        assert sm.Fabries1979.temperature(fe3)["T_C"].iloc[0] > 900.0

    def test_by_role_runs_on_the_bundled_analyses(self) -> None:
        ol = _rows("Olivine", 2)
        sp = _rows("Spinel", 2)
        if len(sp) == 0:
            pytest.skip("no spinel in the bundled analyses")
        r = sm.Fabries1979.temperature(ol=ol, sp=sp)
        assert len(r) == 2


class TestCarbonates:
    def test_bickle_powell_reduces_to_the_solvus_without_iron(self) -> None:
        d = pd.DataFrame({"cc_Mg": [0.0331], "cc_Fe": [0.0]})
        t = sm.BicklePowell1977.temperature(d, pressure_kbar=5.0)["T_C"].iloc[0]
        assert t == pytest.approx(430.1, abs=0.2)  # vault: 430 C at 5 kb
        with_fe = pd.DataFrame({"cc_Mg": [0.0331], "cc_Fe": [0.0226]})
        assert (
            sm.BicklePowell1977.temperature(with_fe, pressure_kbar=5.0)["T_C"].iloc[0]
            > t + 30
        )
        with pytest.raises(ValueError, match="needs pressure_kbar"):
            sm.BicklePowell1977.temperature(d)

    def test_anovitz_essene_values_of_the_vault(self) -> None:
        mg = [0.03, 0.05, 0.08, 0.10, 0.15]
        d = pd.DataFrame({"cc_Mg": mg, "cc_Fe": 0.0})
        t_k = sm.AnovitzEssene1987.temperature(d)["T_C"] + 273.15
        assert t_k.round(1).tolist() == [702.3, 800.3, 897.5, 947.6, 1048.4]
        with pytest.raises(ValueError, match="no pressure term"):
            sm.AnovitzEssene1987.temperature(d, pressure_kbar=1.0)

    def test_calcite_by_role(self, calcite: pd.DataFrame) -> None:
        r = sm.AnovitzEssene1987.temperature(cc=calcite.assign(MgO=2.0))
        assert r["T_C"].notna().all()
        assert tb.registry.default("Cc-Dol") is sm.AnovitzEssene1987


class TestTwoFeldspar:
    def test_stormer_values_of_the_vault_and_pressure_unit(self) -> None:
        d = pd.DataFrame({"afs_Ab": [0.40], "pl_Ab": [0.56]})
        assert sm.Stormer1975.temperature(d, pressure_kbar=1.0)["T_C"].iloc[
            0
        ] == pytest.approx(1006, abs=1.0)
        # pressure enters in bar internally: 10 kbar is far from 1 kbar
        assert sm.Stormer1975.temperature(d, pressure_kbar=10.0)["T_C"].iloc[0] > 1100

    def test_by_role(self) -> None:
        pl = pd.DataFrame(
            [{"SiO2": 60.0, "Al2O3": 25.0, "CaO": 6.0, "Na2O": 7.5, "K2O": 0.3}]
        )
        kf = pd.DataFrame([{"SiO2": 65.0, "Al2O3": 18.5, "Na2O": 3.0, "K2O": 13.0}])
        r = sm.Stormer1975.temperature(afs=kf, pl=pl, pressure_kbar=2.0)
        assert r["T_C"].notna().all() and r["P_kbar"].iloc[0] == 2.0


class TestGasp:
    def test_hodges_spear_table_9_to_a_quarter_kbar(self) -> None:
        r = tb.benchmark(method="GASP", calibration="HodgesSpear1982")
        assert len(r) == 21
        assert (r["P_kbar"] - r["expected_P_kbar"]).abs().max() < 0.25
        assert r["P_kbar"].between(2.5, 6.0).all()

    def test_gamma_and_dv_options(self) -> None:
        d = pd.DataFrame(
            {
                "grt_Fe": [2.224],
                "grt_Mg": [0.270],
                "grt_Mn": [0.324],
                "grt_Ca": [0.074],
                "pl_An": [0.118],
            }
        )
        base = sm.HodgesSpear1982.pressure(d, temperature_c=501.0)["P_kbar"].iloc[0]
        hi = sm.HodgesSpear1982.pressure(d, temperature_c=501.0, gamma_an=2.5)[
            "P_kbar"
        ].iloc[0]
        assert hi < base  # Table 9: 5.5, 4.3, 3.9 kbar for gamma_an 1.276, 1.8, 2.0
        with pytest.raises(TypeError, match="no option"):
            sm.HodgesSpear1982.pressure(d, temperature_c=501.0, foo=1)
        with pytest.raises(ValueError, match="needs temperature_c"):
            sm.HodgesSpear1982.pressure(d)
        with pytest.raises(ValueError, match="solves for pressure"):
            sm.HodgesSpear1982.temperature(d)

    def test_gasp_by_role_and_coupled_with_grt_bt_not_required(self) -> None:
        grt = _rows("Garnet", 2)
        pl = _rows("Plagioclase", 2)
        r = sm.HodgesSpear1982.pressure(grt=grt, pl=pl, temperature_c=600.0)
        assert len(r) == 2 and np.isfinite(r["P_kbar"]).all()
        run = tb.run({"grt": grt, "pl": pl}, temperature_c=600.0)
        assert "GASP" in set(run["method"])


class TestNewtonHaselton:
    def test_table_2_rows(self) -> None:
        r = tb.benchmark(method="GASP")
        nh = r[r["calibration"] == "NewtonHaselton1981"]
        assert len(nh) == 33 and nh["passed"].all()
        assert (
            nh["diff_kbar"].abs().max() < 0.3
        )  # TC 14, T 12A and DR 187 do not reproduce and are left out

    def test_polymorph_is_required_and_changes_the_pressure(self) -> None:
        d = pd.DataFrame(
            {
                "grt_Fe": [0.65],
                "grt_Mg": [0.15],
                "grt_Mn": [0.02],
                "grt_Ca": [0.18],
                "pl_An": [0.35],
            }
        )
        with pytest.raises(ValueError, match="polymorph"):
            sm.NewtonHaselton1981.pressure(d, temperature_c=600.0)
        ky = sm.NewtonHaselton1981.pressure(
            d, temperature_c=600.0, polymorph="kyanite"
        )["P_kbar"].iloc[0]
        sil = sm.NewtonHaselton1981.pressure(
            d, temperature_c=600.0, polymorph="sillimanite"
        )["P_kbar"].iloc[0]
        assert ky != pytest.approx(sil, abs=0.1)

    def test_dv_input_and_by_role(self) -> None:
        d = pd.DataFrame(
            {
                "grt_Fe": [0.65],
                "grt_Mg": [0.15],
                "grt_Mn": [0.02],
                "grt_Ca": [0.18],
                "pl_An": [0.35],
            }
        )
        base = sm.NewtonHaselton1981.pressure(
            d, temperature_c=600.0, polymorph="kyanite"
        )["P_kbar"].iloc[0]
        small = sm.NewtonHaselton1981.pressure(
            d, temperature_c=600.0, polymorph="kyanite", dv_cm3=60.0
        )["P_kbar"].iloc[0]
        assert (
            small > base
        )  # a smaller dV gives a larger pressure for the same activities
        grt, pl = _rows("Garnet", 2), _rows("Plagioclase", 2)
        r = sm.NewtonHaselton1981.pressure(
            grt=grt, pl=pl, temperature_c=600.0, polymorph="sillimanite"
        )
        assert len(r) == 2 and r.attrs["calibration"] == "NewtonHaselton1981"


class TestTernaryFeldspar:
    from petropandas.thermobaro import feldspar_ternary as ft

    BISHOP = pd.DataFrame(
        {"pl_Ab": [0.702], "pl_Or": [0.076], "pl_An": [0.222],
         "afs_Ab": [0.337], "afs_Or": [0.650], "afs_An": [0.013]}
    )  # fmt: skip
    FISH = pd.DataFrame(
        {"pl_Ab": [0.6296], "pl_Or": [0.0473], "pl_An": [0.3221], "pl_Cn": [0.0010],
         "afs_Ab": [0.2598], "afs_Or": [0.6964], "afs_An": [0.0145], "afs_Cn": [0.0293]}
    )  # fmt: skip

    def test_benchmarks(self) -> None:
        r = tb.benchmark(method="Two-Feldspar")
        for cal, n in (
            ("GreenUsdansky1986", 10),
            ("Benisek2004", 9),
            ("FuhrmanLindsley1988", 18),
        ):
            sub = r[r["calibration"] == cal]
            assert len(sub) == n and sub["passed"].all(), cal

    def test_three_temperatures_spread_and_use(self) -> None:
        ft = self.ft
        r = ft.Benisek2004.temperature(self.BISHOP, pressure_kbar=1.0)
        assert r[["T_Ab", "T_Or", "T_An"]].iloc[0].round(0).tolist() == [
            779,
            765,
            669,
        ]  # Table 4: 779, 764, 669
        t = r[["T_Ab", "T_Or", "T_An"]].iloc[0]
        assert r["T_C"].iloc[0] == pytest.approx(t.mean())
        assert r["spread"].iloc[0] == pytest.approx(
            abs(t.T_Ab - t.T_Or) + abs(t.T_Or - t.T_An) + abs(t.T_An - t.T_Ab)
        )
        for k in ("Ab", "Or", "An"):
            u = ft.Benisek2004.temperature(self.BISHOP, pressure_kbar=1.0, use=k)
            assert u["T_C"].iloc[0] == pytest.approx(t[f"T_{k}"])
        with pytest.raises(ValueError, match="use must be"):
            ft.Benisek2004.temperature(self.BISHOP, pressure_kbar=1.0, use="x")

    def test_celsian_enters_the_al_avoidance_factors(self) -> None:
        ft = self.ft
        with_cn = ft.Benisek2004.temperature(self.FISH, pressure_kbar=2.0)["T_An"].iloc[
            0
        ]
        without = ft.Benisek2004.temperature(
            self.FISH.assign(pl_Cn=0.0, afs_Cn=0.0), pressure_kbar=2.0
        )["T_An"].iloc[0]
        assert with_cn == pytest.approx(717, abs=3)  # Table 4: 717
        assert (
            without < with_cn - 8
        )  # the vault's earlier recomputation without Cn was 706

    def test_pressure_required_and_parameter_sets_differ(self) -> None:
        ft = self.ft
        with pytest.raises(ValueError, match="needs pressure_kbar"):
            ft.FuhrmanLindsley1988.temperature(self.BISHOP)
        fl = ft.FuhrmanLindsley1988.temperature(self.BISHOP, pressure_kbar=1.0)[
            "T_Ab"
        ].iloc[0]
        gu = ft.GreenUsdansky1986.temperature(self.BISHOP, pressure_kbar=1.0)[
            "T_Ab"
        ].iloc[0]
        assert (
            gu == pytest.approx(788, abs=2) and abs(fl - gu) > 3
        )  # Table 3, Bishop late, GU: 789

    def test_by_role_and_compare(self) -> None:
        ft = self.ft
        pl = pd.DataFrame(
            [{"SiO2": 60.0, "Al2O3": 25.0, "CaO": 6.0, "Na2O": 7.5, "K2O": 0.3}]
        )
        kf = pd.DataFrame([{"SiO2": 65.0, "Al2O3": 18.5, "Na2O": 3.0, "K2O": 13.0}])
        r = ft.Benisek2004.temperature(afs=kf, pl=pl, pressure_kbar=2.0)
        assert {"T_C", "T_Ab", "T_Or", "T_An", "spread", "in_range"} <= set(r.columns)
        c = tb.compare("Two-Feldspar", {"afs": kf, "pl": pl}, pressure_kbar=2.0)
        names = set(c.columns.get_level_values(0))
        assert {
            "Stormer1975",
            "FuhrmanLindsley1988",
            "GreenUsdansky1986",
            "Benisek2004",
        } <= names
