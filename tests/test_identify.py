"""Mineral identification (``df.mineral.identify()``)."""

import pandas as pd
import pytest

from petropandas import MW, Bt, Cpx, Grt, Kfs, Pl, mdb
from petropandas.data import minerals
from petropandas.hpxeos.metapelite import TC_g

SYMBOLS = {
    "Garnet": "Grt",
    "Biotite": "Bt",
    "Plagioclase": "Pl",
    "Clinopyroxene": "Cpx",
    "Augite": "Cpx",
    "Omphacite": "Cpx",
    "Amphibole": "Amp",
    "Staurolite": "St",
    "Muscovite": "Ms",
    "Chlorite": "Chl",
    "Orthopyroxene": "Opx",
    "K-feldspar": "Kfs",
    "Epidote": "Ep",
    "Chloritoid": "Cld",
    "Cordierite": "Crd",
    "Ilmenite": "Ilm",
    "Magnetite": "Mag",
    "Spinel": "Spl",
    "Olivine": "Ol",
}


@pytest.fixture(scope="module")
def identified() -> pd.DataFrame:
    return minerals.mineral.identify()


def test_benchmark_has_no_wrong_labels(identified):
    truth = minerals["Mineral"].map(SYMBOLS)
    labelled = identified["mineral"].notna() & truth.notna()
    assert (identified["mineral"][labelled] == truth[labelled]).all()


def test_benchmark_accuracy(identified):
    truth = minerals["Mineral"].map(SYMBOLS)
    known = truth.notna()
    right = identified["mineral"][known].fillna("") == truth[known]
    assert right.mean() >= 0.9
    for name in (
        "Plagioclase",
        "Clinopyroxene",
        "Augite",
        "Omphacite",
        "Orthopyroxene",
    ):
        assert right[minerals["Mineral"][known] == name].all(), name


def test_minerals_outside_the_library_are_not_labelled(identified):
    outside = minerals["Mineral"].isin(["Margarite", "Sapphirine"])
    assert identified["mineral"][outside].isna().all()


@pytest.mark.parametrize(
    ("fixture", "symbol"),
    [
        ("diopside", "Cpx"),
        ("sanidine", "Kfs"),
        ("biotite", "Bt"),
        ("staurolite", "St"),
        ("chlorite", "Chl"),
        ("epidote", "Ep"),
        ("amphibole", "Amp"),
        ("titanite", "Ttn"),
        ("chloritoid", "Cld"),
        ("cordierite", "Crd"),
        ("ilmenite", "Ilm"),
        ("spinel", "Spl"),
        ("zircon", "Zrn"),
        ("apatite", "Ap"),
        ("olivine", "Ol"),
        ("calcite", "Cc"),
        ("dolomite", "Dol"),
    ],
)
def test_fixtures_identify_as_themselves(fixture, symbol, request):
    result = request.getfixturevalue(fixture).mineral.identify()
    assert (result["mineral"] == symbol).all()


def test_appends_columns_without_changing_the_input(biotite):
    before = biotite.copy()
    result = biotite.mineral.identify()
    pd.testing.assert_frame_equal(biotite, before)
    assert list(result.columns) == [
        *before.columns,
        "mineral",
        "mineral_score",
        "mineral_alt",
        "mineral_margin",
    ]


def test_moles_give_the_same_result(diopside):
    moles = diopside.moles()
    result = moles.mineral.identify()
    assert result.attrs["petro_units"] == "moles"
    assert result["mineral"].iloc[0] == "Cpx"


def test_details_returns_all_scores(diopside):
    result, scores = diopside.mineral.identify(candidates=[Cpx, "Grt"], details=True)
    assert list(scores.columns) == ["Cpx", "Grt"]
    assert result["mineral_score"].iloc[0] == scores["Cpx"].iloc[0]
    assert result["mineral_margin"].iloc[0] == pytest.approx(
        scores["Cpx"].iloc[0] - scores["Grt"].iloc[0]
    )


def test_candidates_limit_the_labels(biotite):
    result = biotite.mineral.identify(candidates=[Grt, "Cpx"])
    assert result["mineral"].isna().all()
    assert result["mineral_alt"].isna().all()


def test_single_candidate(biotite):
    result = biotite.mineral.identify(candidates=[Bt])
    assert result["mineral_alt"].isna().all()
    assert (result["mineral_margin"] == result["mineral_score"]).all()


def test_min_score(biotite):
    assert biotite.mineral.identify(min_score=1.0)["mineral"].isna().all()


def test_duplicate_index(biotite):
    doubled = pd.concat([biotite, biotite])
    assert list(doubled.mineral.identify()["mineral"]) == ["Bt", "Bt"]


def test_default_candidates_leave_out_generic_feldspar(sanidine):
    _, scores = sanidine.mineral.identify(details=True)
    assert set(scores.columns) == set(mdb.abbreviations) - {"Fsp"}


def test_signature_can_be_overridden(sanidine):
    strict = Kfs.variant(signature={"K{+}": (2.0, 3.0)})
    assert strict != Kfs
    assert sanidine.mineral.identify(candidates=[strict])["mineral"].isna().all()
    assert Pl.signature != Kfs.signature


@pytest.mark.parametrize(
    ("candidates", "match"),
    [([], "No candidate"), ([TC_g], "without a signature")],
)
def test_bad_candidates(biotite, candidates, match):
    with pytest.raises(ValueError, match=match):
        biotite.mineral.identify(candidates=candidates)


@pytest.mark.parametrize(
    ("symbol", "moles"),
    [  # oxide moles per formula unit, all iron as FeO as in microprobe tables
        # titanomagnetite Fe2.5Ti0.5O4
        ("Mag", {"FeO": 2.5, "TiO2": 0.5}),
        # chromite with some Al and Mg
        ("Spl", {"Cr2O3": 0.7, "Al2O3": 0.2, "FeO": 0.8, "MgO": 0.4}),
        # ilmenite-hematite solid solution Fe1.3Ti0.7O3
        ("Ilm", {"FeO": 1.3, "TiO2": 0.7}),
        # anorthoclase, Or35
        ("Kfs", {"SiO2": 3, "Al2O3": 0.5, "Na2O": 0.325, "K2O": 0.175}),
        # augite, not an amphibole
        ("Cpx", {"SiO2": 2, "CaO": 0.7, "MgO": 0.9, "FeO": 0.4}),
    ],
)
def test_solid_solutions(symbol, moles):
    df = pd.DataFrame({ox: [n * MW(ox)] for ox, n in moles.items()})
    assert df.mineral.identify()["mineral"].iloc[0] == symbol
