"""Mineral.formula(), Formula, strategy variants and immutability."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import petropandas as pp
from petropandas import Amp, Bt, Cpx, Grt, Opx
from petropandas.thermobaro import amphibole_plagioclase as ap
from petropandas.thermobaro import pyroxene_sites as ps


@pytest.fixture()
def grt() -> pd.DataFrame:
    return pd.DataFrame(
        {"SiO2": [37.5, 38.0], "Al2O3": [21.0, 21.4], "FeO": [30.0, 28.0],
         "MgO": [5.0, 6.0], "CaO": [2.0, 3.0], "MnO": [3.0, 2.0]}
    )  # fmt: skip


class TestFormula:
    def test_one_calculation_feeds_everything(self, grt):
        f = Grt.formula(grt)
        pd.testing.assert_frame_equal(f.apfu(), Grt.apfu(grt))
        pd.testing.assert_frame_equal(f.site_allocations(), Grt.site_allocations(grt))
        pd.testing.assert_frame_equal(f.end_members(), Grt.end_members(grt))
        pd.testing.assert_frame_equal(f.check(), Grt.check_stoichiometry(grt))
        pd.testing.assert_series_equal(f.quality(), Grt.stoichiometry_quality(grt))

    def test_accessor_delegates(self, grt):
        f = grt.mineral.formula(Grt)
        pd.testing.assert_frame_equal(f.ions, Grt.formula(grt).ions)
        pd.testing.assert_frame_equal(grt.mineral.apfu(Grt), f.apfu())

    def test_ions_raw_before_split(self, grt):
        f = Grt.formula(grt)
        assert "Fe{3+}" not in f.ions_raw.columns
        assert "Fe{3+}" in f.ions.columns
        raw = f.ions_raw["Fe{2+}"]
        assert np.allclose(f.ions["Fe{2+}"] + f.ions["Fe{3+}"], raw)

    def test_total_is_analytical_total(self, grt):
        assert Grt.formula(grt).total.iloc[0] == pytest.approx(grt.iloc[0].sum())

    def test_moles_input(self, grt):
        m = grt.moles()
        a = Grt.formula(grt).ions
        b = Grt.formula(m).ions
        pd.testing.assert_frame_equal(a, b)

    def test_units_from_attrs(self, grt):
        m = grt.moles()
        assert m.attrs["petro_units"] == "moles"
        pd.testing.assert_frame_equal(Grt.apfu(m), Grt.apfu(grt))

    def test_frames_are_frozen_record(self, grt):
        f = Grt.formula(grt)
        with pytest.raises(AttributeError):
            f.ions = f.ions_raw  # type: ignore[misc]


class TestVariants:
    def test_immutable(self):
        with pytest.raises(AttributeError, match="variant"):
            Grt.n_oxygens = 11  # type: ignore[misc]

    def test_variant_copies(self):
        v = Grt.variant(fe3="none")
        assert v is not Grt and Grt.fe3 is None and v.fe3 == "none"
        assert v == Grt.variant(fe3="none") and v != Grt
        assert hash(v) == hash(Grt.variant(fe3="none"))
        assert "fe3='none'" in repr(v)

    def test_unknown_values(self):
        with pytest.raises(ValueError, match="fe3"):
            Grt.variant(fe3="magic")
        with pytest.raises(ValueError, match="fe3"):
            Grt.variant(fe3=1.5)
        with pytest.raises(ValueError, match="occupancy"):
            Opx.variant(occupancy="x")
        with pytest.raises(TypeError):
            Grt.variant(nonsense=1)

    def test_none_is_all_fe2(self, grt):
        a = Grt.variant(fe3="none").formula(grt).ions
        assert "Fe{3+}" not in a.columns
        raw = Grt.formula(grt).ions_raw["Fe{2+}"]
        assert np.allclose(a["Fe{2+}"], raw)

    def test_none_adds_analysed_fe2o3(self):
        df = pd.DataFrame({"SiO2": [38.0], "Al2O3": [21.0], "FeO": [20.0], "Fe2O3": [5.0],
                           "MgO": [5.0], "CaO": [3.0], "MnO": [1.0]})  # fmt: skip
        both = Grt.formula(df).ions
        merged = Grt.variant(fe3="none").formula(df).ions
        assert merged["Fe{2+}"].iloc[0] == pytest.approx(
            both["Fe{2+}"].iloc[0] + both["Fe{3+}"].iloc[0]
        )

    def test_droop_explicit_equals_default(self, grt):
        pd.testing.assert_frame_equal(
            Grt.variant(fe3="droop").formula(grt).ions, Grt.formula(grt).ions
        )

    def test_fixed_fraction(self, grt):
        ions = Grt.variant(fe3=0.1).formula(grt).ions
        ratio = ions["Fe{3+}"] / (ions["Fe{2+}"] + ions["Fe{3+}"])
        assert np.allclose(ratio, 0.1)
        # oxygen basis kept: charge is 24 for 12 oxygens
        assert np.allclose(pp._calc.total_charge(ions), 24.0)

    def test_fixed_fraction_zero_matches_none_charge(self, grt):
        z = Grt.variant(fe3=0.0).formula(grt).ions
        assert np.allclose(z["Fe{3+}"], 0.0)

    def test_hpxeos_phase_variant(self, grt):
        from petropandas.hpxeos.metapelite import TC_g

        v = TC_g.variant(fe3="none")
        assert v is not TC_g
        v.formula(grt)  # constructs and runs


class TestAmphiboleFe3:
    def test_fe3_method_variant(self):
        assert Amp.variant(fe3_method="si_8").fe3_method == "si_8"
        assert Amp.fe3_method == "average"

    def test_fe3_field_is_refused(self):
        with pytest.raises(ValueError, match="fe3_method"):
            Amp.variant(fe3="si_8")

    def test_fixed_ratio(self):
        df = pd.DataFrame(
            {"SiO2": [45.0], "TiO2": [1.0], "Al2O3": [10.0], "FeO": [15.0],
             "MnO": [0.2], "MgO": [12.0], "CaO": [11.0], "Na2O": [1.5], "K2O": [0.5]}
        )  # fmt: skip
        ions = Amp.variant(fe3_method=0.25).formula(df).ions
        assert (ions["Fe{3+}"] / (ions["Fe{2+}"] + ions["Fe{3+}"])).iloc[
            0
        ] == pytest.approx(0.25)

    def test_holland_blundy_matches_function(self):
        df = pd.DataFrame(
            {"SiO2": [43.0, 46.0], "TiO2": [1.5, 0.5], "Al2O3": [11.5, 9.0],
             "FeO": [14.0, 13.0], "MnO": [0.2, 0.3], "MgO": [12.0, 14.5],
             "CaO": [11.5, 11.8], "Na2O": [1.7, 1.2], "K2O": [0.9, 0.4]}
        )  # fmt: skip
        hb = ap.holland_blundy_fe3(df)
        ions = Amp.variant(fe3_method="holland_blundy").formula(df).ions
        ok = hb["consistent"].to_numpy()
        assert ok.any()
        assert np.allclose(ions["Fe{3+}"].to_numpy()[ok], hb["Fe3"].to_numpy()[ok])
        assert np.allclose(ions["Fe{2+}"].to_numpy()[ok], hb["Fe2"].to_numpy()[ok])


class TestPyroxeneOccupancy:
    @pytest.fixture()
    def px(self) -> pd.DataFrame:
        return pd.DataFrame(
            {"SiO2": [54.0], "TiO2": [0.2], "Al2O3": [3.0], "Cr2O3": [0.3], "FeO": [8.0],
             "MnO": [0.2], "MgO": [28.0], "CaO": [1.0], "Na2O": [0.1]}
        )  # fmt: skip

    def test_formula_site_fractions_equals_legacy(self, px):
        legacy = ps.site_fractions(px, "Opx", fe3="charge_balance", mg_fe="random")
        new = px.mineral.formula(
            Opx.variant(fe3="charge_balance", occupancy="random")
        ).site_fractions()
        pd.testing.assert_frame_equal(legacy, new)

    def test_default_occupancy_is_random(self, px):
        a = px.mineral.formula(Opx).site_fractions()
        b = px.mineral.formula(Opx.variant(occupancy="random")).site_fractions()
        pd.testing.assert_frame_equal(a, b)

    def test_exchange_needs_temperature_and_opx(self, px):
        f = px.mineral.formula(Opx.variant(occupancy="exchange"))
        with pytest.raises(ValueError, match="temperature_c"):
            f.site_fractions()
        out = f.site_fractions(temperature_c=900.0)
        assert out[("M1", "Mg{2+}")].iloc[0] > 0
        with pytest.raises(ValueError, match="Cpx"):
            px.mineral.formula(Cpx.variant(occupancy="exchange")).site_fractions(
                temperature_c=900.0
            )

    def test_mineral_without_sites_raises(self, grt):
        with pytest.raises(NotImplementedError):
            Grt.formula(grt).site_fractions()

    def test_charge_balance_amount(self, px):
        v = Opx.variant(fe3="charge_balance").formula(px).ions
        assert 0 <= v["Fe{3+}"].iloc[0] <= v["Fe{2+}"].iloc[0] + v["Fe{3+}"].iloc[0]


class TestSharedHelpers:
    def test_ion_and_iron(self):
        c = pd.DataFrame({"Fe{2+}": [1.0, 2.0], "Fe{3+}": [0.5, 0.0]})
        assert (pp._calc.ion(c, "Mg{2+}") == 0).all()
        assert list(pp._calc.iron(c, "total")) == [1.5, 2.0]
        assert list(pp._calc.iron(c, "fe2")) == [1.0, 2.0]
        with pytest.raises(ValueError):
            pp._calc.iron(c, "x")

    def test_normalize_end_members(self):
        idx = pd.RangeIndex(2)
        total = pd.Series([2.0, 0.0])
        out = pp._calc.normalize_end_members(
            {"a": pd.Series([1.0, 0.0]), "b": pd.Series([1.0, 0.0])}, total, idx
        )
        assert list(out["a"]) == [50.0, 0.0]


def test_biotite_variant_formula_runs():
    df = pd.DataFrame({"SiO2": [36.0], "TiO2": [2.0], "Al2O3": [17.0], "FeO": [20.0],
                       "MgO": [10.0], "K2O": [9.0]})  # fmt: skip
    assert Bt.variant(fe3="none").formula(df).ions["Fe{2+}"].iloc[0] > 0
