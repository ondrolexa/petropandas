"""The oxygen basis of hydrous minerals, with and without analysed H2O."""

import pandas as pd
import pytest

from petropandas import Amp, Bt, Chl, Cld, Crd, Ep, Ms, St
from petropandas._core import MW
from petropandas.hpxeos.metabasite import TC_mu as TC_mb_mu
from petropandas.hpxeos.metapelite import TC_bi, TC_ctd, TC_ma, TC_mu, TC_sa, TC_st


def analysis(water=None, **oxides) -> pd.DataFrame:
    """Wt% of a formula given in moles of oxides per formula unit."""
    wt = {ox: n * MW(ox) for ox, n in oxides.items()}
    if water is not None:
        wt["H2O"] = water * MW("H2O")
    total = sum(wt.values())
    return pd.DataFrame({ox: [100 * v / total] for ox, v in wt.items()})


# name: (mineral, oxides per formula unit, H2O per formula unit, expected APFU)
IDEAL = {
    "Ms": (Ms, {"K2O": 0.5, "Al2O3": 1.5, "SiO2": 3}, 1, {"Si{4+}": 3, "K{+}": 1}),
    "Bt": (Bt, {"K2O": 0.5, "MgO": 3, "Al2O3": 0.5, "SiO2": 3}, 1, {"Mg{2+}": 3}),
    "St": (St, {"FeO": 4, "Al2O3": 9, "SiO2": 7.5}, 2, {"Si{4+}": 7.5}),
    "Cld": (Cld, {"FeO": 1, "Al2O3": 1, "SiO2": 1}, 1, {"Si{4+}": 1}),
    "Ep": (Ep, {"CaO": 2, "Al2O3": 1.5, "SiO2": 3}, 0.5, {"Ca{2+}": 2}),
    "Amp": (Amp, {"CaO": 2, "MgO": 5, "SiO2": 8}, 1, {"Si{4+}": 8}),
    "Chl": (Chl, {"MgO": 5, "Al2O3": 1, "SiO2": 3}, 4, {"Mg{2+}": 5}),
}


@pytest.mark.parametrize("name", IDEAL)
def test_water_does_not_change_cations(name):
    mineral, oxides, water, expected = IDEAL[name]
    dry = mineral.formula(analysis(**oxides)).ions
    wet = mineral.formula(analysis(water, **oxides)).ions
    for ion, value in expected.items():
        assert dry[ion].iloc[0] == pytest.approx(value, rel=1e-6)
    pd.testing.assert_frame_equal(wet[dry.columns], dry, check_exact=False)
    assert wet["H{+}"].iloc[0] == pytest.approx(2 * water)


def test_rows_are_treated_separately():
    wet = analysis(1, K2O=0.5, Al2O3=1.5, SiO2=3)
    mixed = pd.concat([wet, wet.assign(H2O=0.0)], ignore_index=True)
    ions = Ms.formula(mixed).ions
    assert ions["H{+}"].tolist() == pytest.approx([2.0, 0.0])
    assert ions["Si{4+}"].tolist() == pytest.approx([3.0, 3.0])


def test_checks_ignore_hydrogen():
    oxides = {"K2O": 0.5, "Al2O3": 1.5, "SiO2": 3}
    dry = Ms.formula(analysis(**oxides)).check()
    wet = Ms.formula(analysis(1, **oxides)).check()
    columns = ["cation_deviation", "charge_balance", "leftover_cations"]
    pd.testing.assert_frame_equal(wet[columns], dry[columns], check_exact=False)


def test_variant_scales_hydrous_basis():
    assert Bt.variant(n_oxygens=22).n_oxygens_hydrous == pytest.approx(24)


def test_cordierite_channel_water():
    oxides = {"MgO": 2, "Al2O3": 2, "SiO2": 5}
    ions = Crd.formula(analysis(0.5, **oxides)).ions
    assert ions["Si{4+}"].iloc[0] == pytest.approx(5.0)
    assert ions["H{+}"].iloc[0] == pytest.approx(1.0)


# microprobe analyses with all iron as FeO
TC = {
    "mu": (TC_mu, {"K2O": 0.5, "Al2O3": 1.4, "FeO": 0.1, "SiO2": 3.1}, 3.1),
    "mu_mb": (TC_mb_mu, {"K2O": 0.5, "Al2O3": 1.4, "FeO": 0.1, "SiO2": 3.1}, 3.1),
    "ma": (TC_ma, {"CaO": 1, "Al2O3": 1.9, "FeO": 0.1, "SiO2": 2.1}, 2.1),
    "bi": (TC_bi, {"K2O": 0.5, "MgO": 2, "FeO": 1, "Al2O3": 0.5, "SiO2": 3}, 3),
    "st": (TC_st, {"FeO": 3, "MgO": 1, "Al2O3": 9, "SiO2": 7.5}, 7.5),
    "ctd": (TC_ctd, {"FeO": 0.8, "MgO": 0.2, "Al2O3": 1, "SiO2": 1}, 1),
    "sa": (TC_sa, {"FeO": 0.5, "MgO": 3.5, "Al2O3": 4, "SiO2": 2}, 2),
}


@pytest.mark.parametrize("name", TC)
def test_tc_phases_on_feo_only_data(name):
    phase, oxides, si = TC[name]
    ions = phase.formula(analysis(**oxides)).ions
    assert ions["Si{4+}"].iloc[0] == pytest.approx(si, rel=0.02)
    fe3 = ions["Fe{3+}"].iloc[0] if "Fe{3+}" in ions else 0.0
    assert fe3 == pytest.approx(0.0, abs=0.05)


@pytest.mark.parametrize("name", ["mu", "mu_mb", "ma", "ctd"])
def test_tc_sites_hold_all_cations(name):
    phase, oxides, _ = TC[name]
    f = phase.formula(analysis(**oxides))
    assert f.apfu().sum(axis=1).iloc[0] == pytest.approx(f.ions.sum(axis=1).iloc[0])


# -- bulk output ---------------------------------------------------------------


@pytest.mark.parametrize("method", ["MAGEMin", "TCbulk", "Perplexbulk"])
def test_bulk_output_ignores_trace_columns(method):
    from petropandas.data import avgpelite

    def out(df):
        return getattr(df.bulk, method)(dataframe=True)

    reference = out(avgpelite)
    for df in (
        avgpelite.assign(Zr=200.0, Sr_ppm=300.0),
        avgpelite.assign(F=0.5),
        avgpelite.moles(),
    ):
        pd.testing.assert_frame_equal(out(df), reference, check_exact=False)


def test_bulk_output_scales_ppm_oxides():
    from petropandas.data import avgpelite

    ppm = avgpelite.assign(Cr2O3_ppm=500.0).bulk.MAGEMin(db="ig", dataframe=True)
    wt = avgpelite.assign(Cr2O3=0.05).bulk.MAGEMin(db="ig", dataframe=True)
    pd.testing.assert_frame_equal(ppm, wt, check_exact=False)


def test_bulk_call_returns_wt():
    df = pd.DataFrame({"SiO2": [50.0], "Cr2O3_ppm": [500.0], "Zr": [200.0]})
    for data in (df, df.bulk()):
        out = data.bulk()
        assert out["Cr2O3"].iloc[0] == pytest.approx(0.05)
        assert out["Zr"].iloc[0] == pytest.approx(0.02)
        assert out["SiO2"].iloc[0] == pytest.approx(50.0)
