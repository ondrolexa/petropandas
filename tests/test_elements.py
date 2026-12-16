"""Mixed per-column units, the ``df.elements`` accessor and call-time ppconfig."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import petropandas as pp
from petropandas import ppconfig


def _mixed() -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "SiO2": [50.0, 60.0],
            "K2O": [2.0, 4.0],
            "FeO": [8.0, 3.0],
            "Zr": [200.0, 400.0],
        }
    )
    df.attrs["petro_part_units"] = {"Zr": "ppm"}
    return df


class TestMixedUnits:
    def test_moles_scale_ppm_to_wt(self):
        m = _mixed().moles()
        assert m["Zr"].iloc[0] == pytest.approx(200e-4 / pp.MW("Zr"))
        assert m["SiO2"].iloc[0] == pytest.approx(50.0 / pp.MW("SiO2"))

    def test_header_suffix_read_by_every_accessor(self):
        df = pd.DataFrame({"SiO2": [50.0], "Zr_ppm": [200.0]})
        assert df.moles()["Zr"].iloc[0] == pytest.approx(200e-4 / pp.MW("Zr"))
        assert "Zr" not in df.oxides().columns

    def test_ppm_oxide_column(self):
        df = pd.DataFrame({"SiO2": [50.0], "P2O5_ppm": [1000.0]})
        assert df.oxides()["P2O5"].iloc[0] == pytest.approx(0.1)

    def test_oxides_roundtrip_through_moles(self):
        back = _mixed().moles().oxides()
        assert back["SiO2"].iloc[0] == pytest.approx(50.0)

    def test_unstored_single_element_stays_wt(self):
        # EPMA F/Cl are wt%: only a recorded unit changes a value
        df = pd.DataFrame({"SiO2": [40.0], "F": [1.0]})
        assert df.moles()["F"].iloc[0] == pytest.approx(1.0 / pp.MW("F"))

    def test_cations_leave_out_trace_elements(self):
        with pytest.warns(UserWarning, match="Zr"):
            c = _mixed().cations(n_oxygens=6)
        assert "Zr" not in c.columns
        assert c["Si{4+}"].notna().all()

    def test_mineral_accessor_ignores_trace_ppm(self):
        df = _mixed()
        base = df.drop(columns="Zr").mineral.apfu(pp.Opx)
        with_zr = df.mineral.apfu(pp.Opx)
        pd.testing.assert_frame_equal(base, with_zr)


class TestElements:
    def test_oxide_to_element(self):
        e = _mixed().elements()
        assert e["K"].iloc[0] == pytest.approx(2.0 * 0.83015, rel=1e-4)
        assert e["Fe"].iloc[0] == pytest.approx(8.0 * 0.77730, rel=1e-4)

    def test_al2o3_factor(self):
        df = pd.DataFrame({"Al2O3": [10.0]})
        assert df.elements()["Al"].iloc[0] == pytest.approx(5.2925, rel=1e-4)

    def test_feo_and_fe2o3_add_up(self):
        df = pd.DataFrame({"FeO": [5.0], "Fe2O3": [2.0]})
        e = df.elements()
        assert list(e.columns) == ["Fe"]
        assert e["Fe"].iloc[0] == pytest.approx(5 * 0.77731 + 2 * 0.69943, rel=1e-4)

    def test_units(self):
        df = _mixed()
        wt, ppm = df.elements(), df.elements("ppm")
        assert wt["Zr"].iloc[0] == pytest.approx(0.02)
        assert ppm["Zr"].iloc[0] == pytest.approx(200.0)
        assert ppm["K"].iloc[0] == pytest.approx(wt["K"].iloc[0] * 1e4)
        assert set(ppm.attrs["petro_part_units"].values()) == {"ppm"}

    def test_clash_keeps_oxide_and_records_drop(self):
        df = pd.DataFrame({"K2O": [2.0], "K": [100.0]})
        df.attrs["petro_part_units"] = {"K": "ppm"}
        e = df.elements()
        assert e["K"].iloc[0] == pytest.approx(2.0 * 0.83015, rel=1e-4)
        assert e.attrs["petro_dropped"]["K"] == {"kept": "K2O", "dropped": "K"}

    def test_moles_of_elements(self):
        m = _mixed().elements().moles()
        assert m["K"].iloc[0] == pytest.approx(2 * 2.0 / pp.MW("K2O"))
        assert m["Zr"].iloc[0] == pytest.approx(200e-4 / pp.MW("Zr"))

    def test_ppm_elements_to_moles_matches_wt(self):
        m = _mixed().elements("ppm").moles()
        assert m["Zr"].iloc[0] == pytest.approx(200e-4 / pp.MW("Zr"))

    @pytest.mark.parametrize("acc", ["cations", "oxides"])
    def test_cations_and_oxides_refused(self, acc):
        e = _mixed().elements()
        with pytest.raises(ValueError, match="element data"):
            (e.cations(n_oxygens=6) if acc == "cations" else e.oxides())

    def test_select_fills_missing(self):
        s = _mixed().elements.select(["K", "Li"])
        assert list(s.columns) == ["K", "Li"]
        assert (s["Li"] == 0).all()

    def test_lab_report(self):
        from importlib import resources

        from petropandas.io import read_bureau_veritas

        path = (
            resources.files("petropandas.data")
            / "reports"
            / "bureau_veritas_report.csv"
        )
        df = read_bureau_veritas(str(path))
        e = df.elements()
        assert (e.attrs["petro_part_units"].get("Si")) == "wt%"
        assert e["Si"].iloc[0] == pytest.approx(df["SiO2"].iloc[0] * 0.46743, rel=1e-3)
        assert np.isfinite(e["Zr"].iloc[0])
        m = e.moles()
        assert m["Si"].iloc[0] == pytest.approx(df["SiO2"].iloc[0] / pp.MW("SiO2"))


class TestSeriesAlias:
    def test_oxide_accessor(self):
        s = pd.Series([1.0], name="SiO2")
        assert s.oxide.is_oxide and s.oxide.element == "Si"
        assert s.mineral.molecular_weight == s.oxide.molecular_weight


class TestPPConfigCallTime:
    def test_default_read_at_call_time(self, capsys):
        df = pd.DataFrame(
            {"SiO2": [50.0], "Al2O3": [15.0], "FeO": [8.0], "MgO": [6.0],
             "CaO": [8.0], "Na2O": [3.0], "K2O": [1.0], "TiO2": [1.0], "MnO": [0.2]}
        )  # fmt: skip
        try:
            ppconfig.default_system = "KFMASH"
            df.bulk.TCbulk()
            kfmash = capsys.readouterr().out
            ppconfig.default_system = "NCKFMASHTO"
            df.bulk.TCbulk()
            nckf = capsys.readouterr().out
        finally:
            ppconfig.reset()
        assert "Na2O" not in kfmash
        assert "Na2O" in nckf
