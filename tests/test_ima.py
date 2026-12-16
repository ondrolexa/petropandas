"""petropandas.ima and its use by mdb."""

import pytest

from petropandas import ima, mdb


@pytest.mark.parametrize(
    ("text", "symbol", "how"),
    [
        ("Grt", "Grt", "symbol"),
        ("grt", "Grt", "symbol"),
        ("garnet", "Grt", "name"),
        (" GARNET ", "Grt", "name"),
        ("g", "Grt", "code"),
        ("g_W24", "Grt", "code"),
        ("bi", "Bt", "code"),
        ("Bi", "Bi", "symbol"),
        ("Sp", "Sp", "symbol"),
        ("sp", "Spl", "code"),
        ("SP", "Spl", "code"),
        ("dio", "Di", "code"),
        ("liq", "Liq", "code"),
        ("Liq", "Liq", "symbol"),
        ("sphene", "Ttn", "name"),
        ("K feldspar", "Kfs", "name"),
        ("akermanite", "Åk", "name"),
        ("andesine", "Pl", "name"),
        ("monazite-(ce)", "Mnz-Ce", "name"),
        ("Qtz", "Qz", "code"),
        ("Hs", "Hst", "legacy"),
    ],
)
def test_resolve(text, symbol, how):
    match = ima.resolve(text)
    assert (match.symbol, match.how) == (symbol, how)


@pytest.mark.parametrize(
    ("text", "symbol"),
    [
        ("granet", "Grt"),
        ("biotit", "Bt"),
        ("zirkon", "Zrn"),
        ("plagioklase", "Pl"),
        ("haematite", "Hem"),
    ],
)
def test_typo_is_corrected_on_request_only(text, symbol):
    assert ima.resolve(text, fuzzy=True).how == "typo"
    assert ima.symbol(text, fuzzy=True) == symbol
    with pytest.raises(ima.UnknownMineralError):
        ima.symbol(text)


@pytest.mark.parametrize(
    "text",
    [
        "muskovite",  # muscovite or muskoxite
        "allanite-(Cr)",  # another element is another mineral
        "bauxite",  # not vauxite: the first letter is kept
        "Grx",  # too short to correct
        "unknown",
        "",
    ],
)
def test_not_corrected(text):
    with pytest.raises(ima.UnknownMineralError):
        ima.resolve(text, fuzzy=True)


def test_error_suggests_names():
    with pytest.raises(ima.UnknownMineralError, match="Did you mean Garnet") as err:
        ima.symbol("granet")
    assert err.value.suggestions[0] == "Garnet"
    assert isinstance(err.value, ValueError)


def test_every_symbol_and_name_resolves_to_itself():
    tables = ima._core._tables()
    for symbol, (name, _) in tables.symbols.items():
        assert ima.symbol(symbol) == symbol
        assert ima.name(symbol) == name
        # the element tin is spelled like the symbol of tinsleyite
        assert ima.symbol(name) == ("Tin" if name == "Tin" else symbol), name


def test_aliases_point_to_symbols():
    tables = ima._core._tables()
    for table in (tables.codes, tables.names, tables.legacy):
        assert set(table.values()) <= set(tables.symbols)


def test_names_and_non_minerals():
    assert ima.name("sp") == "Spinel"
    assert ima.is_symbol("Grt") and not ima.is_symbol("grt")
    assert not ima.resolve("glass").mineral
    assert ima.resolve("garnet").mineral


def test_mdb_abbreviations_are_symbols():
    for mineral in mdb.all():
        assert ima.is_symbol(mineral.abbreviation), mineral.abbreviation


def test_mdb_find():
    assert mdb.find("g").abbreviation == "Grt"
    assert mdb.find("titanite").abbreviation == "Ttn"
    with pytest.warns(UserWarning, match="read as Garnet"):
        assert mdb.find("granet").abbreviation == "Grt"
    with pytest.raises(ValueError, match="No recalculation for Sphalerite"):
        mdb.find("Sp")
    with pytest.raises(ValueError, match="Unknown mineral"):
        mdb.find("nothing")
