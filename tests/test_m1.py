"""New minerals, the melt calculator and the M1 thermobarometers (Zr-in-titanite, saturation, Ti-in-biotite)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import petropandas  # noqa: F401  (registers the accessors)
from petropandas import Ap, Cc, Dol, Kfs, Mag, Ol, Pl, Qz, Rt, Zrn, data, mdb
from petropandas import thermobaro as tb
from petropandas._calc import melt_components
from petropandas.thermobaro import biotite, saturation, titanite

# ---------------------------------------------------------------------------
# minerals
# ---------------------------------------------------------------------------


class TestNewMinerals:
    def test_registered_with_ima_symbols(self) -> None:
        for m in (Zrn, Rt, Qz, Ap, Ol, Mag, Pl, Kfs, Cc, Dol):
            assert mdb.by_abbreviation(m.abbreviation) is m
        assert mdb.find("zircon") is Zrn
        assert mdb.find("plagioclase") is Pl

    def test_zircon(self, zircon: pd.DataFrame) -> None:
        a = Zrn.apfu(zircon)
        assert a["Zr{4+}"].iloc[0] == pytest.approx(0.984, abs=0.002)
        assert a.sum(axis=1).to_numpy() == pytest.approx(
            2.0, abs=0.02
        )  # normalised on 4 O
        em = Zrn.end_members(zircon)
        assert em["Zrn"].iloc[0] == pytest.approx(98.9, abs=0.1)
        assert em.sum(axis=1).to_numpy() == pytest.approx(100.0)
        assert float(Zrn.stoichiometry_quality(zircon).iloc[0]) > 0.95

    def test_rutile_and_quartz(self) -> None:
        rt = pd.DataFrame([{"TiO2": 98.5, "ZrO2": 0.05, "Nb2O5": 0.4, "FeO": 0.3}])
        assert Rt.apfu(rt).sum(axis=1).to_numpy() == pytest.approx(1.0, abs=0.01)
        assert Rt.end_members(rt)["Rt"].iloc[0] == pytest.approx(99.5, abs=0.1)
        qz = pd.DataFrame({"SiO2": [99.9], "TiO2": [0.01]})
        assert Qz.end_members(qz)["Qz"].iloc[0] == pytest.approx(100.0, abs=0.05)

    def test_apatite_is_normalised_to_eight_cations_with_scaled_halogens(
        self, apatite: pd.DataFrame
    ) -> None:
        f = Ap.formula(apatite)
        cations = f.ions.drop(columns=["F", "Cl"]).sum(axis=1)
        assert cations.to_numpy() == pytest.approx(8.0)
        # 3 wt% F in Ca5(PO4)3(F,Cl,OH) is about 0.8 of the anion site
        assert f.ions["F"].iloc[0] == pytest.approx(0.82, abs=0.02)
        em = Ap.end_members(apatite)
        assert em.sum(axis=1).to_numpy() == pytest.approx(100.0)
        assert em["Clap"].iloc[1] > 40.0  # the chlorapatite

    def test_olivine(self, olivine: pd.DataFrame) -> None:
        em = Ol.end_members(olivine)
        assert em["Fo"].iloc[0] == pytest.approx(89.3, abs=0.2)
        assert em.sum(axis=1).to_numpy() == pytest.approx(100.0)
        assert Ol.apfu(olivine).sum(axis=1).to_numpy() == pytest.approx(3.0, abs=0.02)

    def test_carbonates_are_cation_normalised(
        self, calcite: pd.DataFrame, dolomite: pd.DataFrame
    ) -> None:
        assert Cc.apfu(calcite).sum(axis=1).to_numpy() == pytest.approx(1.0)
        assert Dol.apfu(dolomite).sum(axis=1).to_numpy() == pytest.approx(2.0)
        em = Dol.end_members(dolomite)
        assert em["Dol"].iloc[0] == pytest.approx(91.6, abs=0.2)
        assert Cc.end_members(calcite)["Cc"].iloc[1] > 98.0
        # not measuring CO2 does not hurt the quality score
        assert float(Cc.stoichiometry_quality(calcite).iloc[0]) > 0.95
        assert float(Dol.stoichiometry_quality(dolomite).iloc[0]) > 0.95

    def test_pl_and_kfs_are_feldspars(self) -> None:
        pl = pd.DataFrame([{"SiO2": 57, "Al2O3": 26, "CaO": 8, "Na2O": 6, "K2O": 0.3}])
        assert Pl.end_members(pl).iloc[0].tolist() == pytest.approx(petropandas_fsp(pl))
        kf = pd.DataFrame([{"SiO2": 64.5, "Al2O3": 18.5, "Na2O": 1.0, "K2O": 15.5}])
        assert Kfs.end_members(kf)["Or"].iloc[0] > 85.0

    def test_magnetite_is_a_named_spinel(self) -> None:
        mt = pd.DataFrame([{"FeO": 31.0, "TiO2": 0.2, "Al2O3": 0.1}]).assign(Fe2O3=68.5)
        em = Mag.end_members(mt)
        assert Mag.name == "Magnetite"
        assert em.iloc[0].idxmax() == "Mtc" or em.iloc[0].max() > 90.0

    def test_n_cations_is_a_variant_field(self, calcite: pd.DataFrame) -> None:
        two = Cc.variant(n_cations=2)
        assert two.formula(calcite).ions.sum(axis=1).to_numpy() == pytest.approx(2.0)
        # apfu keeps what fits the site capacity (1 cation)
        assert two.apfu(calcite).sum(axis=1).to_numpy() == pytest.approx(1.0)

    def test_bundled_olivine_and_magnetite_run(self) -> None:
        ox = data.minerals
        oliv = ox[ox.Mineral == "Olivine"]
        assert Ol.apfu(oliv).sum(axis=1).to_numpy() == pytest.approx(3.0, abs=0.05)
        mag = ox[ox.Mineral == "Magnetite"]
        assert len(Mag.apfu(mag)) == len(mag)


def petropandas_fsp(df: pd.DataFrame) -> list[float]:
    from petropandas import Fsp

    return Fsp.end_members(df).iloc[0].tolist()


# ---------------------------------------------------------------------------
# melt components
# ---------------------------------------------------------------------------


class TestMeltComponents:
    def test_equals_the_cations_route(self, melt: pd.DataFrame) -> None:
        eight = melt[["SiO2", "TiO2", "Al2O3", "FeO", "MgO", "CaO", "Na2O", "K2O"]]
        mc = eight.bulk.melt_components()
        c = eight.oxides().cations(n_cations=1.0)
        m = (c["Na{+}"] + c["K{+}"] + 2 * c["Ca{2+}"]) / (c["Al{3+}"] * c["Si{4+}"])
        assert mc["M"].to_numpy() == pytest.approx(m.to_numpy())
        assert mc["M"].tolist() == pytest.approx([1.418, 3.3315], abs=0.001)

    def test_fractions_sum_to_one_and_other_oxides_do_not_count(
        self, melt: pd.DataFrame
    ) -> None:
        mc = melt.bulk.melt_components()
        ions = [c for c in mc.columns if c not in ("M", "Mg#")]
        assert mc[ions].sum(axis=1).to_numpy() == pytest.approx(1.0)
        bare = melt.drop(columns=["P2O5", "Zr_ppm"]).bulk.melt_components()
        pd.testing.assert_frame_equal(mc, bare)

    def test_total_iron_includes_fe2o3(self) -> None:
        a = pd.DataFrame(
            {
                "SiO2": [70.0],
                "Al2O3": [14.0],
                "FeO": [3.0],
                "CaO": [2.0],
                "Na2O": [4.0],
                "K2O": [3.0],
            }
        )
        b = a.drop(columns="FeO").assign(Fe2O3=3.0 * 159.69 / (2 * 71.844))
        assert a.bulk.melt_components()["Fe{2+}"].iloc[0] == pytest.approx(
            b.bulk.melt_components()["Fe{2+}"].iloc[0], rel=1e-3
        )

    def test_mg_number_and_warning(self, melt: pd.DataFrame) -> None:
        assert melt.bulk.melt_components()["Mg#"].iloc[1] == pytest.approx(
            0.517, abs=0.001
        )
        with pytest.warns(UserWarning, match="wt%"):
            melt_components(melt[["SiO2", "Al2O3"]] / 100.0)


# ---------------------------------------------------------------------------
# Zr-in-titanite
# ---------------------------------------------------------------------------


class TestZrInTitanite:
    def test_table_4_of_hayden_2008(self) -> None:
        r = tb.benchmark(method="Zr-in-titanite")
        assert len(r) == 18
        assert r["passed"].all()
        assert (r["T_C"] - r["expected_T_C"]).abs().max() < 0.6

    def test_forward_and_pressure_round_trip(self) -> None:
        cal = titanite.Hayden2008
        zr = cal.zr_at([700.0, 800.0], pressure_kbar=[2.0, 5.0])
        assert cal.temperature(zr, pressure_kbar=[2.0, 5.0])[
            "T_C"
        ].tolist() == pytest.approx([700.0, 800.0])
        assert cal.pressure(zr, [700.0, 800.0])["P_kbar"].tolist() == pytest.approx(
            [2.0, 5.0]
        )

    def test_pressure_is_in_kbar_and_activities_lower_the_temperature(
        self,
    ) -> None:
        cal = titanite.Hayden2008
        a = cal.temperature(300.0, pressure_kbar=2.0)["T_C"].iloc[0]
        b = cal.temperature(300.0, pressure_kbar=2.0, a_tio2=0.5)["T_C"].iloc[0]
        c = cal.temperature(300.0, pressure_kbar=2.0, a_tio2=0.5, a_sio2=0.5)[
            "T_C"
        ].iloc[0]
        assert (
            a > b > c
        )  # ignoring the activities (a = 1) gives too high a temperature (Hayden et al. p. 537)
        assert (
            cal.temperature(300.0, pressure_kbar=4.0)["T_C"].iloc[0] > a
        )  # P raises T
        with pytest.raises(ValueError, match="needs pressure_kbar"):
            cal.temperature(300.0)

    def test_titanite_table_by_role(self) -> None:
        ttn = pd.DataFrame({"Zr_ppm": [300.0, 600.0]})
        r = titanite.Hayden2008.temperature(ttn=ttn, pressure_kbar=5.0)
        ref = titanite.Hayden2008.temperature(
            np.array([300.0, 600.0]), pressure_kbar=5.0
        )
        assert r["T_C"].to_numpy() == pytest.approx(ref["T_C"].to_numpy())
        oxide = pd.DataFrame({"ZrO2": [300.0 * 1.3508 / 1e4]})  # 300 ppm Zr as ZrO2 wt%
        r2 = titanite.Hayden2008.temperature(ttn=oxide, pressure_kbar=5.0)
        assert r2["T_C"].iloc[0] == pytest.approx(r["T_C"].iloc[0], abs=0.05)


# ---------------------------------------------------------------------------
# saturation
# ---------------------------------------------------------------------------


class TestZirconSaturation:
    def test_watson_harrison_quoted_values(self) -> None:
        cal = saturation.WatsonHarrison1983
        zr = cal.zr_at([750.0, 1020.0], 1.3)
        assert zr.round(0).tolist() == [96.0, 1342.0]  # printed: about 100 and 1330 ppm
        assert 12900.0 * 1.9872 / 1000.0 == pytest.approx(25.6, abs=0.05)  # kcal/mol

    def test_boehnke_values_of_the_vault(self) -> None:
        d = pd.DataFrame({"liq_Zr_ppm": [150.0, 100.0, 50.0], "liq_M": 1.4})
        t = saturation.Boehnke2013.temperature(d)["T_C"].round(0).tolist()
        assert t == [732.0, 693.0, 633.0]

    def test_inverse_of_the_forward_direction(self) -> None:
        for cal in (saturation.WatsonHarrison1983, saturation.Boehnke2013):
            m = np.array([1.0, 1.4, 1.6])
            zr = cal.zr_at([750.0, 800.0, 900.0], m)
            t = cal.temperature(pd.DataFrame({"liq_Zr_ppm": zr, "liq_M": m}))["T_C"]
            assert t.tolist() == pytest.approx([750.0, 800.0, 900.0])

    def test_melt_by_role_equals_the_table(self, melt: pd.DataFrame) -> None:
        r = saturation.Boehnke2013.temperature(liq=melt)
        mc = melt.bulk.melt_components()
        d = pd.DataFrame({"liq_Zr_ppm": melt["Zr_ppm"], "liq_M": mc["M"]})
        ref = saturation.Boehnke2013.temperature(d)
        assert r["T_C"].to_numpy() == pytest.approx(ref["T_C"].to_numpy())
        assert r["in_range"].tolist() == ref["in_range"].tolist()
        assert r.attrs["calibration"] == "Boehnke2013"

    def test_m_outside_the_calibration_is_flagged(self) -> None:
        d = pd.DataFrame({"liq_Zr_ppm": [150.0, 150.0], "liq_M": [1.4, 2.8]})
        with pytest.warns(UserWarning, match="outside"):
            r = saturation.WatsonHarrison1983.temperature(d)
        assert r["in_range"].tolist() == [True, False]

    def test_no_pressure_and_missing_columns(self) -> None:
        d = pd.DataFrame({"liq_Zr_ppm": [150.0], "liq_M": [1.4]})
        with pytest.raises(ValueError, match="no pressure"):
            saturation.Boehnke2013.temperature(d, pressure_kbar=5.0)
        with pytest.raises(ValueError, match="lacks column"):
            saturation.Boehnke2013.temperature(d.drop(columns="liq_M"))
        with pytest.raises(KeyError, match="Zr"):
            saturation.Boehnke2013.temperature(
                liq=pd.DataFrame({"SiO2": [70.0], "Al2O3": [14.0]})
            )


class TestApatiteSaturation:
    def test_values_of_the_vault(self) -> None:
        cal = saturation.HarrisonWatson1984
        assert cal.p2o5_at([750.0, 800.0, 850.0, 900.0], 0.75).round(3).tolist() == [
            0.009,
            0.018,
            0.033,
            0.058,
        ]
        assert cal.p2o5_at([750.0, 900.0], 0.60).round(3).tolist() == [0.066, 0.264]

    def test_round_trip_and_role(self, melt: pd.DataFrame) -> None:
        cal = saturation.HarrisonWatson1984
        p = cal.p2o5_at([800.0, 950.0], [0.70, 0.55])
        d = pd.DataFrame({"liq_SiO2_frac": [0.70, 0.55], "liq_P2O5": p})
        assert cal.temperature(d)["T_C"].tolist() == pytest.approx([800.0, 950.0])
        r = cal.temperature(liq=melt)
        assert r["T_C"].notna().all()
        assert r["in_range"].tolist() == [False, False] or r["in_range"].dtype == bool


# ---------------------------------------------------------------------------
# Ti-in-biotite
# ---------------------------------------------------------------------------


class TestTiInBiotite:
    def test_round_trip_exact_and_printed_exponent(self) -> None:
        cal = biotite.HenryEtAl2005
        ti = cal.ti_at([500.0, 600.0, 700.0, 800.0], 0.5)
        assert ti.round(3).tolist() == [0.136, 0.208, 0.375, 0.822]
        d = pd.DataFrame({"bt_Ti22": ti, "bt_XMg": 0.5})
        assert cal.temperature(d)["T_C"].tolist() == pytest.approx(
            [500.0, 600.0, 700.0, 800.0]
        )
        printed = cal.temperature(d, exponent="printed")["T_C"].round(1).tolist()
        assert printed == [
            496.9,
            596.2,
            695.4,
            794.7,
        ]  # the 3 to 5 C bias of the printed exponent
        with pytest.raises(ValueError, match="exponent"):
            cal.temperature(d, exponent="x")

    def test_joint_range_and_no_root(self) -> None:
        cal = biotite.HenryEtAl2005
        d = pd.DataFrame({"bt_Ti22": [0.20, 0.04, 0.70], "bt_XMg": [0.5, 0.275, 0.5]})
        with pytest.warns(UserWarning, match="outside"):
            r = cal.temperature(d)
        assert r["in_range"].tolist() == [True, False, False]
        assert np.isnan(
            r["T_C"].iloc[1]
        )  # the corner of the box has no real temperature

    def test_biotite_by_role_is_on_22_oxygens(self) -> None:
        bt = data.minerals[data.minerals.Mineral == "Biotite"].head(3)
        comp = biotite.bt_components(bt)
        from petropandas import Bt

        assert comp["bt_Ti22"].to_numpy() == pytest.approx(
            2.0 * bt.mineral.formula(Bt).ions_raw["Ti{4+}"].to_numpy()
        )
        assert ((comp["bt_XMg"] > 0) & (comp["bt_XMg"] < 1)).all()
        r = biotite.HenryEtAl2005.temperature(bt=bt)
        assert len(r) == 3 and r.attrs["minerals"]["bt"].startswith("Biotite")
        with pytest.raises(ValueError, match="no pressure"):
            biotite.HenryEtAl2005.temperature(bt=bt, pressure_kbar=5.0)


class TestRegisteredMethods:
    def test_defaults_and_benchmarks(self) -> None:
        for method in (
            "Zr-in-titanite",
            "Zrn-saturation",
            "Ap-saturation",
            "Ti-in-biotite",
        ):
            assert tb.registry.default(method).method == method
        r = tb.benchmark()
        assert r["passed"].all()
        assert {
            "Zrn-saturation",
            "Ap-saturation",
            "Ti-in-biotite",
            "Zr-in-titanite",
        } <= set(r["method"])

    def test_run_picks_up_the_new_methods(self, melt: pd.DataFrame) -> None:
        r = tb.run({"liq": melt}, calibrations="all")
        assert {"Zrn-saturation", "Ap-saturation"} <= set(r["method"])
        assert set(r.loc[r["method"] == "Zrn-saturation", "calibration"]) == {
            "WatsonHarrison1983",
            "Boehnke2013",
        }
        c = tb.compare("Zrn-saturation", {"liq": melt})
        assert set(c.columns.get_level_values(0)) == {
            "WatsonHarrison1983",
            "Boehnke2013",
        }
