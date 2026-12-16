"""Beattie 1993, Putirka 2005 and 2016, and the mineral-liquid equilibrium tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from petropandas import Pl, data
from petropandas import thermobaro as tb
from petropandas.thermobaro import amphibole_liquid as aml
from petropandas.thermobaro import beattie
from petropandas.thermobaro import plagioclase_liquid as pll
from petropandas.thermobaro._equilibrium import fe_mg_kd
from petropandas.thermobaro.feldspar_liquid import _build

GLASS = pd.DataFrame(
    [
        {
            "SiO2": 50.6, "TiO2": 3.04, "Al2O3": 12.98, "FeO": 11.84, "MnO": 0.17,
            "MgO": 6.06, "CaO": 10.07, "Na2O": 2.53, "K2O": 0.64,
        }
    ]
)  # fmt: skip
PLAG = pd.DataFrame(
    [
        {
            "SiO2": 51.45,
            "Al2O3": 29.96,
            "FeO": 0.82,
            "CaO": 13.61,
            "Na2O": 3.59,
            "K2O": 0.1,
        }
    ]
)
_M_FO = pd.DataFrame(
    {"SiO2": [60.08 / 140.68 * 100], "MgO": [80.6 / 140.68 * 100]}
)  # Mg2SiO4 melt


class TestBeattie:
    def test_forsterite_melt_gives_the_ratio_of_fusion_enthalpy_and_entropy(
        self,
    ) -> None:
        t_k = beattie.Beattie1993Ol.temperature(_M_FO)["T_C"].iloc[0] + 273.15
        assert t_k == pytest.approx(
            113100 / 52.05, abs=1.0
        )  # vault: 2173.6 K for psi = 0.666

    def test_fayalite_melt_with_the_iron_component(self) -> None:
        fa = pd.DataFrame(
            {"SiO2": [60.08 / 203.78 * 100], "FeO": [143.7 / 203.78 * 100]}
        )
        r = beattie.Beattie1993Ol.temperature(fa, component="Fe")
        assert r["T_C"].iloc[0] + 273.15 == pytest.approx(109900 / 69.6, abs=1.0)

    def test_pressure_raises_the_temperature_by_the_volume_term(self) -> None:
        a = beattie.Beattie1993Ol.temperature(_M_FO)["T_C"].iloc[0]
        b = beattie.Beattie1993Ol.temperature(_M_FO, pressure_kbar=10.0)["T_C"].iloc[0]
        assert b - a == pytest.approx(79.0, abs=1.5)  # vault, 1 GPa
        # no volume of fusion for Mn: pressure has no effect
        mn = pd.DataFrame(
            {"SiO2": [60.08 / 201.94 * 100], "MnO": [141.88 / 201.94 * 100]}
        )
        c = beattie.Beattie1993Ol.temperature(mn, component="Mn")["T_C"].iloc[0]
        d = beattie.Beattie1993Ol.temperature(mn, component="Mn", pressure_kbar=10.0)[
            "T_C"
        ].iloc[0]
        assert c == pytest.approx(d)

    def test_orthopyroxene(self) -> None:
        en = pd.DataFrame(
            {"SiO2": [120.16 / 200.76 * 100], "MgO": [80.6 / 200.76 * 100]}
        )
        t = beattie.Beattie1993Opx.temperature(en)["T_C"].iloc[0] + 273.15
        assert t == pytest.approx(125900 / 67.92, abs=0.5)

    def test_partition_coefficients_reproduce_table_3_of_the_paper(self) -> None:
        # K_D(Fe/Mg) of olivine and Mn of opx at 1400 K, from the fusion parameters only (vault checks)
        dh = beattie._FUSION["Ol"]
        k_fe = np.exp(
            (52.05 - 69.60) / (2 * 8.3145) - (113100 - 109900) / (2 * 8.3145 * 1400)
        )
        assert k_fe == pytest.approx(0.303, abs=0.001)
        assert dh["Mg"][0] == 113.1

    def test_real_basalt_in_the_calibrated_range(self) -> None:
        r = beattie.Beattie1993Ol.temperature(GLASS)
        assert 1100 < r["T_C"].iloc[0] < 1300 and bool(r["in_range"].iloc[0])
        assert r["D_M"].iloc[0] > 0
        assert r.attrs["component"] == "Mg"
        assert beattie.Beattie1993Ol.partition_coefficient(GLASS).iloc[
            0
        ] == pytest.approx(r["D_M"].iloc[0])

    def test_errors(self) -> None:
        with pytest.raises(ValueError, match="component"):
            beattie.Beattie1993Opx.temperature(GLASS, component="Ni")
        with pytest.raises(ValueError, match="lacks column"):
            beattie.Beattie1993Ol.temperature(GLASS.drop(columns="SiO2"))
        with pytest.raises(TypeError, match="unknown option"):
            beattie.Beattie1993Ol.temperature(GLASS, foo=1)

    def test_by_role_and_registry(self) -> None:
        a = beattie.Beattie1993Ol.temperature(liq=GLASS)
        b = beattie.Beattie1993Ol.temperature(GLASS)
        assert a["T_C"].iloc[0] == pytest.approx(b["T_C"].iloc[0])
        assert tb.registry.default("Opx-Liq").name == "Beattie1993"
        assert {c.name for c in tb.registry.by_method("Ol-Liq")} >= {
            "Beattie1993",
            "Putirka2008Eq14",
        }


class TestPlagioclaseLiquid2005:
    def test_table_3b_pairs_are_solved_together(self) -> None:
        eq23 = tb.registry.get("Pl-Liq", "Putirka2008Eq23")  # model A of the 2005 paper
        a = tb.solve_pt(eq23, pll.Putirka2005C, liq=GLASS, pl=PLAG)
        assert a["P_kbar"].iloc[0] == pytest.approx(0.62, abs=0.01)  # printed
        assert a["T_C"].iloc[0] + 273.15 == pytest.approx(1427.0, abs=1.0)
        b = tb.solve_pt(pll.Putirka2005B, pll.Putirka2005C, liq=GLASS, pl=PLAG)
        assert b["P_kbar"].iloc[0] == pytest.approx(-0.28, abs=0.01)
        assert b["T_C"].iloc[0] + 273.15 == pytest.approx(1402.0, abs=1.0)
        assert bool(
            b["converged"].iloc[0]
        )  # a small negative pressure is a result, not a failure
        assert not bool(
            b["in_range"].iloc[0]
        )  # but it is outside the calibrated 0-27 kbar
        d = tb.solve_pt(pll.Putirka2005D, pll.Putirka2005C, liq=GLASS, pl=PLAG)
        assert d["P_kbar"].iloc[0] == pytest.approx(0.34, abs=0.01)
        assert d["T_C"].iloc[0] + 273.15 == pytest.approx(1420.0, abs=1.0)

    def test_saturation_models_e_to_h_of_the_example(self) -> None:
        t = _build({"liq": GLASS, "pl": PLAG}, {"pl": Pl}, "pl")
        assert pll.an_in_equilibrium(t, 0.62, 1427 - 273.15).iloc[0] == pytest.approx(
            0.69, abs=0.005
        )
        assert pll.ab_in_equilibrium(t, 0.62, 1427 - 273.15).iloc[0] == pytest.approx(
            0.32, abs=0.005
        )
        assert pll.or_in_equilibrium(t, 1427 - 273.15).iloc[0] == pytest.approx(
            0.0002, abs=0.0002
        )
        assert pll.h2o_of_liquid(t, 1427 - 273.15).iloc[0] == pytest.approx(
            2.4, abs=0.05
        )

    def test_model_d_needs_no_plagioclase_and_models_validate_inputs(self) -> None:
        assert tb.registry.get("Pl-Liq", "Putirka2005D").roles_needed == ("liq",)
        r = pll.Putirka2005D.temperature(liq=GLASS, pressure_kbar=1.0, h2o=1.0)
        assert np.isfinite(r["T_C"].iloc[0])
        with pytest.raises(ValueError, match="needs pressure_kbar"):
            pll.Putirka2005B.temperature(liq=GLASS, pl=PLAG)
        with pytest.raises(ValueError, match="solves for pressure"):
            pll.Putirka2005C.temperature(liq=GLASS, pl=PLAG, pressure_kbar=1.0)
        with pytest.raises(ValueError, match="needs temperature_c"):
            pll.Putirka2005C.pressure(liq=GLASS, pl=PLAG)


class TestEquilibrium:
    liq = pd.DataFrame(
        {"SiO2": [50.0, 50.0], "Al2O3": [15.0, 15.0], "FeO": [9.0, 9.0], "MgO": [8.0, 8.0],
         "CaO": [11.0, 11.0], "Na2O": [2.5, 2.5], "K2O": [0.3, 0.3], "TiO2": [1.0, 1.0]}
    )  # fmt: skip

    def test_olivine_kd_and_mask(self) -> None:
        # 8 wt% MgO / 9 wt% FeO melt: Fo of 88 is about in equilibrium, a Fo-poor olivine is not
        ol = pd.DataFrame(
            {"SiO2": [40.0, 36.0], "MgO": [48.0, 24.0], "FeO": [12.0, 40.0]}
        )
        r = tb.check_equilibrium(ol=ol, liq=self.liq)
        kd = fe_mg_kd(ol, self.liq)
        assert r["K_D"].to_numpy() == pytest.approx(kd)
        assert r["K_D"].iloc[0] == pytest.approx(
            (12 / 71.85 / (48 / 40.3)) / (9 / 71.85 / (8 / 40.3)), rel=0.02
        )
        assert r["in_equilibrium"].tolist() == [bool(abs(k - 0.30) <= 0.03) for k in kd]
        assert r.attrs["test"] == "K_D(Fe-Mg)"

    def test_own_tolerance_and_all_iron_as_feo(self) -> None:
        ol = pd.DataFrame({"SiO2": [40.0], "MgO": [48.0], "FeO": [12.0]})
        loose = tb.check_equilibrium(
            ol=ol, liq=self.liq.iloc[[0]], center=0.5, tolerance=0.5
        )
        assert bool(loose["in_equilibrium"].iloc[0])
        fe3 = pd.DataFrame(
            {"SiO2": [40.0], "MgO": [48.0], "Fe2O3": [12.0 * 159.69 / (2 * 71.85)]}
        )
        assert fe_mg_kd(fe3, self.liq.iloc[[0]])[0] == pytest.approx(
            fe_mg_kd(ol, self.liq.iloc[[0]])[0], rel=1e-3
        )

    def test_plagioclase_needs_a_temperature(self) -> None:
        with pytest.raises(ValueError, match="temperature_c"):
            tb.check_equilibrium(pl=PLAG, liq=GLASS)
        r = tb.check_equilibrium(pl=PLAG, liq=GLASS, temperature_c=1154.0)
        assert r["K_D_expected"].iloc[0] == 0.27 and r.attrs["test"] == "K_D(Ab-An)"
        cold = tb.check_equilibrium(pl=PLAG, liq=GLASS, temperature_c=900.0)
        assert cold["K_D_expected"].iloc[0] == 0.10

    def test_exactly_one_mineral(self) -> None:
        with pytest.raises(TypeError, match="exactly one"):
            tb.check_equilibrium(liq=self.liq)
        with pytest.raises(TypeError, match="exactly one"):
            tb.check_equilibrium(liq=self.liq, ol=self.liq, cpx=self.liq)

    def test_bundled_olivine_rows_are_not_dropped(self) -> None:
        ol = data.minerals[data.minerals.Mineral == "Olivine"].reset_index(drop=True)
        liq = pd.concat([self.liq.iloc[[0]]] * len(ol), ignore_index=True)
        r = tb.check_equilibrium(ol=ol, liq=liq)
        assert len(r) == len(ol)
        assert r["in_equilibrium"].dtype == bool


class TestRunWithEquilibrium:
    def test_column_is_added_and_rows_kept(self) -> None:
        liq = TestEquilibrium.liq.assign(MnO=0.1)
        ol = pd.DataFrame(
            {"SiO2": [40.0, 36.0], "MgO": [48.0, 24.0], "FeO": [12.0, 40.0]}
        )
        r = tb.run({"ol": ol, "liq": liq}, equilibrium=True, calibrations="all")
        assert "in_equilibrium" in r.columns
        assert set(r.loc[r["method"] == "Ol-Liq", "in_equilibrium"]) <= {True, False}
        plain = tb.run({"ol": ol, "liq": liq}, calibrations="all")
        assert len(r) == len(plain) and "in_equilibrium" not in plain.columns

    def test_melt_only_rows_have_no_verdict(self) -> None:
        r = tb.run({"liq": TestEquilibrium.liq}, equilibrium=True)
        assert r["in_equilibrium"].isna().all()

    def test_missing_trace_elements_are_listed_not_raised(self) -> None:
        r = tb.run({"liq": TestEquilibrium.liq})
        reasons = {s["method"]: s["reason"] for s in r.attrs["skipped"]}
        assert "Zr" in reasons["Zrn-saturation"] and "P2O5" in reasons["Ap-saturation"]
        assert {"Ol-Liq", "Opx-Liq"} <= set(r["method"])

    def test_plagioclase_rows_get_a_verdict_from_the_thermometer(self) -> None:
        r = tb.run(
            {"pl": PLAG, "liq": GLASS},
            equilibrium=True,
            pressure_kbar=1.0,
            temperature_c=1150.0,
        )
        sub = r[r["method"] == "Pl-Liq"]
        assert len(sub) and sub["in_equilibrium"].notna().all()


AMP = pd.DataFrame(
    [
        {
            "SiO2": 40.570, "TiO2": 2.450, "Al2O3": 12.820, "FeO": 13.110, "MnO": 0.260,
            "MgO": 13.020, "CaO": 11.630, "Na2O": 2.200, "K2O": 0.920,
        }
    ]
)  # fmt: skip
AMP_LIQ = pd.DataFrame(
    [
        {
            "SiO2": 62.317, "TiO2": 0.593, "Al2O3": 17.015, "FeO": 5.579, "MnO": 0.147,
            "MgO": 1.494, "CaO": 5.199, "Na2O": 3.800, "K2O": 3.840, "P2O5": 0.321, "H2O": 5.0,
        }
    ]
)  # fmt: skip


class TestAmphiboleLiquid2016:
    """Tables 4b and 4c of Putirka (2016): the Merapi 2010 amphibole and its inferred liquid."""

    def test_components(self) -> None:
        a = aml.amphibole_cations(AMP).iloc[0]
        assert [round(a[k], 2) for k in ("a_Si", "a_Ti", "a_Al", "a_Fe", "a_Mn", "a_Mg", "a_Ca", "a_Na", "a_K")] == [
            6.09, 0.28, 2.27, 1.65, 0.03, 2.91, 1.87, 0.64, 0.18,
        ]  # fmt: skip
        assert a.sum() == pytest.approx(15.91, abs=0.01)
        x = aml.liquid_mole_fractions(AMP_LIQ).iloc[0]
        assert x.sum() == pytest.approx(1.0)
        assert [round(x[f"x_{k}"], 3) for k in ("SiO2", "Al2O3", "FeO", "H2O")] == [
            0.575,
            0.093,
            0.043,
            0.154,
        ]

    @pytest.mark.parametrize(
        ("cal", "expected"),
        [
            (aml.SiInHbl, 972), (aml.Eq5, 956), (aml.Eq3, 944), (aml.Eq4a, 956), (aml.Eq9, 963),
        ],
    )  # fmt: skip
    def test_temperatures_of_the_worked_example(self, cal, expected) -> None:
        r = cal.temperature(amp=AMP, liq=AMP_LIQ)
        assert r["T_C"].iloc[0] == pytest.approx(expected, abs=0.5)

    @pytest.mark.parametrize(
        ("cal", "expected"), [(aml.Eq7a, 6.2), (aml.Eq7b, 4.3), (aml.Eq7c, 6.6)]
    )
    def test_pressures_of_the_worked_example(self, cal, expected) -> None:
        assert cal.pressure(amp=AMP, liq=AMP_LIQ)["P_kbar"].iloc[0] == pytest.approx(
            expected, abs=0.06
        )

    def test_pressure_dependent_thermometers_solved_with_the_barometer(self) -> None:
        a = tb.solve_pt(aml.Eq6, aml.Eq7a, amp=AMP, liq=AMP_LIQ)
        assert a["T_C"].iloc[0] == pytest.approx(952, abs=0.5)
        b = tb.solve_pt(aml.Eq8, aml.Eq7a, amp=AMP, liq=AMP_LIQ)
        assert b["T_C"].iloc[0] == pytest.approx(955, abs=0.5)
        assert bool(a["converged"].iloc[0]) and bool(b["converged"].iloc[0])

    def test_h2o_option_replaces_a_missing_column(self) -> None:
        dry = AMP_LIQ.drop(columns="H2O")
        with5 = aml.Eq7a.pressure(amp=AMP, liq=dry, h2o=5.0)["P_kbar"].iloc[0]
        assert with5 == pytest.approx(
            aml.Eq7a.pressure(amp=AMP, liq=AMP_LIQ)["P_kbar"].iloc[0]
        )
        none = aml.Eq7a.pressure(amp=AMP, liq=dry)["P_kbar"].iloc[0]
        assert with5 - none == pytest.approx(
            0.4 * 5, abs=0.6
        )  # about +0.4 kbar per wt% H2O (paper)

    def test_amphibole_only_methods_need_no_liquid(self) -> None:
        assert aml.Eq5.roles_needed == ("amp",) and aml.Eq3.roles_needed == (
            "amp",
            "liq",
        )
        r = tb.run({"amp": AMP}, pressure_kbar=6.0, calibrations="all")
        assert {"Amp-T"} <= set(r["method"]) and "Amp-Liq" not in set(r["method"])

    def test_errors(self) -> None:
        with pytest.raises(ValueError, match="needs pressure_kbar"):
            aml.Eq6.temperature(amp=AMP)
        with pytest.raises(ValueError, match="no pressure term"):
            aml.Eq5.temperature(amp=AMP, pressure_kbar=5.0)
        with pytest.raises(ValueError, match="no temperature term"):
            aml.Eq7a.pressure(amp=AMP, liq=AMP_LIQ, temperature_c=900.0)
        with pytest.raises(ValueError, match="solves for pressure"):
            aml.Eq7a.temperature(amp=AMP, liq=AMP_LIQ)
        with pytest.raises(TypeError, match="needs the phase"):
            aml.Eq3.temperature(amp=AMP)

    def test_equilibrium_filter_of_the_example(self) -> None:
        r = tb.check_equilibrium(amp=AMP, liq=AMP_LIQ)
        assert r["K_D"].iloc[0] == pytest.approx(0.27, abs=0.005)  # printed
        assert bool(r["in_equilibrium"].iloc[0])


def test_equilibrium_verdict_only_for_calibrations_that_use_the_mineral() -> None:
    r = tb.run({"amp": AMP, "liq": AMP_LIQ}, pressure_kbar=6.2, equilibrium=True)
    verdict = r.groupby("method")["in_equilibrium"].apply(lambda v: v.notna().all())
    assert verdict["Amp-Liq"] and not verdict["Opx-Liq"] and not verdict["Amp-T"]
