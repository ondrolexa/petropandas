"""Tests for the PetroDB client, without a server."""

import json

import pandas as pd
import pytest
import requests

from petropandas._database import (
    Analysis,
    AnalyticalSession,
    APIError,
    File,
    NotFoundError,
    PermissionDeniedError,
    PetroDB,
    Profile,
    Project,
    Sample,
    _PetroAPI,
)


def _response(status: int, body: object = b"") -> requests.Response:
    response = requests.Response()
    response.status_code = status
    response._content = body if isinstance(body, bytes) else json.dumps(body).encode()
    response.url = "http://test/api/x"
    return response


def _ok(body: object) -> requests.Response:
    return _response(200, body)


class _FakeSession:
    """Returns canned responses and records the requested URLs."""

    def __init__(self, *responses: requests.Response):
        self.responses = list(responses)
        self.urls: list[str] = []
        self.sent: list = []

    def get(self, url, **kwargs):
        self.urls.append(url.removeprefix("http://test/api/v2"))
        return self.responses.pop(0)

    delete = get

    def post(self, url, json=None, **kwargs):
        self.sent.append(json)
        return self.get(url)

    put = patch = post


def _api(*responses: requests.Response) -> _PetroAPI:
    api = object.__new__(_PetroAPI)
    api._session = _FakeSession(*responses)
    api._api_url = "http://test"
    api._timeout = 1
    api._read_only = False
    api._token = "token"
    return api


def _sample(*responses) -> tuple[_PetroAPI, Sample]:
    api = _api(*responses)
    return api, Sample(api, 1, {"id": 2, "name": "s"})


def _analysis(id: int = 1, kind: str = "spot", **fields) -> dict:
    record = {
        "id": id,
        "sample_id": 2,
        "sample_name": "s",
        "kind": kind,
        "label": None if kind == "profile" else f"a{id}",
        "mineral": None if kind == "bulk" else "Grt",
        "values": {"SiO2": 38.0},
    }
    if kind == "profile":
        record |= {"profile_id": 3, "profile_label": "p", "point_index": id}
    return record | fields


def _page(*items, next=None) -> requests.Response:
    return _ok({"items": list(items), "sessions": [], "next": next})


def _written(*items) -> requests.Response:
    return _ok(list(items or [_analysis()]))


_SESSION = {
    "id": 4,
    "name": "run",
    "method": "XRF",
    "channels": [
        {"name": "Cr", "unit": "ppm", "detection_limit": 100, "method": "WDS"}
    ],
}


# ── transport ───────────────────────────────────────────────────────────


def test_delete_no_content():
    project = Project(_api(_response(204)), {"id": 1, "name": "p"})
    assert project.delete() is None


@pytest.mark.parametrize("status", [200, 500])
def test_non_json_response(status):
    with pytest.raises(APIError, match=f"HTTP {status}"):
        _api()._check(_response(status, b"Internal Server Error"))


def test_errors():
    with pytest.raises(NotFoundError, match="Sample not found"):
        _api()._check(_response(404, {"detail": "Sample not found"}))
    with pytest.raises(PermissionDeniedError, match="editor role"):
        _api()._check(_response(403, {"detail": "This needs the editor role"}))
    with pytest.raises(APIError) as error:
        _api()._check(_response(400, {"detail": "Bad"}))
    assert not isinstance(error.value, NotFoundError)


def test_search_name_is_encoded():
    api = _api(_ok({"id": 2, "name": "A#1?"}))
    Project(api, {"id": 1, "name": "p"}).samples(name="A#1?")
    assert api._session.urls == ["/search/sample/1/A%231%3F"]


def test_search_name_with_slash():
    db = object.__new__(PetroDB)
    db._db = _api(_ok({"id": 1, "name": "a/b"}))
    db.projects(name="a/b")
    assert db._db._session.urls == ["/search/project?name=a%2Fb"]


def test_members_and_roles():
    api = _api(_ok([{"username": "a", "role": "owner"}]), _ok({}), _ok({}))
    project = Project(api, {"id": 1, "name": "p"})
    assert project.members().to_dict("records") == [{"username": "a", "role": "owner"}]
    project.add_user("b")
    project.set_role("b", "editor")
    assert api._session.sent == [
        {"username": "b", "role": "viewer"},
        {"username": "b", "role": "editor"},
    ]


def test_change_password_is_used_for_the_next_login():
    api = _api(_response(204))
    db = object.__new__(PetroDB)
    db._db = api
    db.change_password("old-password-123", "new-password-456")
    assert api._password == "new-password-456"


def test_read_only_blocks_every_write():
    api = _api()
    api._read_only = True
    with pytest.raises(Exception, match="read-only"):
        Analysis(api, 1, _analysis()).update()
    assert api._session.urls == []


# ── reading ─────────────────────────────────────────────────────────────


def test_pages_are_followed():
    api, sample = _sample(_page(_analysis(1), next="2:1"), _page(_analysis(2)))
    assert list(sample.spots.df().index) == [1, 2]
    assert api._session.urls == [
        "/analyses/1?sample_id=2&kind=spot&limit=5000",
        "/analyses/1?sample_id=2&kind=spot&limit=5000&after=2%3A1",
    ]


def test_project_spots_are_one_request():
    api = _api(_page(_analysis(1), _analysis(2, sample_id=5, sample_name="t")))
    spots = Project(api, {"id": 1, "name": "p"}).spots
    assert list(spots.df()["sample"]) == ["s", "t"]
    assert list(spots.df(sample="t").index) == [2]
    assert len(api._session.urls) == 1


def test_empty_collection():
    _, sample = _sample(_page())
    assert sample.spots.df(mineral="Grt").empty


def test_unknown_filter_column():
    _, sample = _sample(_page(_analysis()))
    with pytest.raises(ValueError, match="Cannot filter by"):
        sample.spots.df(Mineral="Grt")


@pytest.mark.parametrize("wanted", ["Grt", "garnet", "g"])
def test_filters_accept_any_spelling(wanted):
    records = [
        _analysis(i, mineral=m)
        for i, m in enumerate(["Grt", "garnet", None, "stuff"], start=1)
    ]
    profiles = [
        {"id": 1, "label": "p", "minerals": ["Grt", "Ky"]},
        {"id": 2, "label": "q", "minerals": []},
    ]
    _, sample = _sample(_page(*records), _ok(profiles))
    assert list(sample.spots.df(mineral=wanted).index) == [1, 2]
    assert [p.label for p in sample.profiles(mineral=wanted)] == ["p"]
    assert list(sample.spots.df(mineral="stuff").index) == [4]
    assert sample.spots.df(mineral="Ky").empty


def test_profile_points_in_order_with_their_profile_label():
    points = [
        _analysis(1, "profile", point_index=2),
        _analysis(2, "profile", point_index=0),
    ]
    _, sample = _sample(_ok([{"id": 3, "label": "p"}]), _page(*points))
    (profile,) = sample.profiles()
    df = profile.spots.df()
    assert list(df["index"]) == [0, 2]
    assert list(df["label"]) == ["p", "p"]


def test_distance_along_a_profile():
    points = [
        _analysis(1, "profile", point_index=0, x=0, y=0),
        _analysis(2, "profile", point_index=1, x=3, y=4),
        _analysis(3, "profile", point_index=2, x=3, y=10),
    ]
    stored = [
        _analysis(1, "profile", point_index=0, distance=7, x=0, y=0),
        _analysis(2, "profile", point_index=1, x=3, y=4),
    ]
    _, sample = _sample(_page(*points))
    assert list(Profile(sample, {"id": 3}).spots.df()["distance"]) == [0, 5, 11]
    _, sample = _sample(_page(*stored))
    distance = Profile(sample, {"id": 3}).spots.df()["distance"]
    assert distance[1] == 7 and pd.isna(distance[2])


def test_record_columns_appear_when_there_is_something_to_show():
    record = _analysis(
        grain_id=8,
        comment="rim",
        point_no=4,
        reported_total=99.5,
        quality="suspect",
        x=10.0,
        below_dl={"MnO": 0.02, "BaO": None},
        uncertainties={"SiO2": 0.2},
    )
    grains = [{"id": 8, "label": "g8", "setting": "inclusion"}]
    _, sample = _sample(_page(record), _ok(grains))
    row = sample.spots.df().loc[1]
    assert (row["grain"], row["setting"]) == ("g8", "inclusion")
    assert (row["comment"], row["point_no"], row["total"]) == ("rim", 4, 99.5)
    assert (row["quality"], row["pos_x"]) == ("suspect", 10.0)
    assert (row["MnO"], row["BaO"]) == ("<0.02", "n.d.")
    assert row["SiO2_1s"] == 0.2
    _, sample = _sample(_page(_analysis()))
    assert list(sample.spots.df().columns) == [
        "SiO2",
        "sample",
        "label",
        "mineral",
        "session",
    ]


def test_df_takes_units_from_session_and_converts_other_units():
    records = [
        _analysis(1, values={"Cr": 500}, session_id=4),
        _analysis(
            2,
            values={"Cr": 0.2},
            session_id=4,
            uncertainties={"Cr": 0.01},
            overrides={"units": {"Cr": "wt%"}},
        ),
        _analysis(
            3,
            values={},
            session_id=4,
            below_dl={"Cr": 0.01},
            overrides={"units": {"Cr": "wt%"}},
        ),
    ]
    _, sample = _sample(_page(*records), _ok([_SESSION]))
    with pytest.warns(UserWarning, match="converted to ppm"):
        df = sample.spots.df()
    assert list(df["Cr"]) == [500, 2000, "<100"]
    assert df["Cr_1s"].iloc[1] == 100
    assert df.attrs["petro_part_units"] == {"Cr": "ppm"}
    # the session limit is in ppm for every row
    assert df.attrs["petro_dl"] == {"Cr": 100}
    assert df.attrs["petro_methods"] == {"Cr": "WDS"}
    assert list(df["session"]) == ["run"] * 3


def test_df_leaves_out_differing_detection_limits():
    records = [
        _analysis(
            1, "bulk", values={"Cr": 1}, overrides={"detection_limits": {"Cr": 5}}
        ),
        _analysis(2, "bulk", values={"Cr": 2}),
    ]
    _, sample = _sample(_page(*records))
    with pytest.warns(UserWarning, match="detection limits"):
        df = sample.bulks.df()
    assert "petro_dl" not in df.attrs


def test_df_names_the_file_of_a_single_import():
    records = [_analysis(1, import_id=6), _analysis(2, import_id=6)]
    imports = [{"id": 6, "source": {"file": "run.xlsx"}}]
    _, sample = _sample(_page(*records), _ok(imports))
    assert sample.spots.df().attrs["petro_source"] == {"file": "run.xlsx"}


def test_bulks_df_tells_the_method_of_the_session():
    records = [_analysis(1, "bulk", session_id=4), _analysis(2, "bulk")]
    _, sample = _sample(_page(*records), _ok([_SESSION]))
    bulks = sample.bulks
    df = bulks.df()
    assert df["method"].iloc[0] == "XRF" and pd.isna(df["method"].iloc[1])
    assert list(bulks.df(method="XRF")["label"]) == ["a1"]


def test_mineral_data_is_one_request():
    api, sample = _sample(
        _page(_analysis(1), _analysis(2, "profile")),
        _page(),
    )
    df = sample.mineral_data("garnet")
    assert list(df["kind"]) == ["spot", "profile"]
    assert list(df["label"]) == ["a1", "p"]
    assert api._session.urls == [
        "/analyses/1?mineral=Grt&sample_id=2&kind=spot&kind=profile&limit=5000"
    ]
    with pytest.raises(NotFoundError, match="No data"):
        Project(api, {"id": 1, "name": "p"}).mineral_data("Ky")


# ── uploading ───────────────────────────────────────────────────────────


def test_upload_separates_data_from_remarks():
    api, sample = _sample(_written())
    df = pd.DataFrame(
        {
            "SiO2": [38.0],
            "MgO": [0.0],
            "CaO": [-0.01],
            "X": [-1200],
            "MnO": ["<0.02"],
            "BaO": ["b.d.l."],
            "TiO2": [float("nan")],
            "SiO2_1s": [0.2],
            "Total": [99.1],
            "No.": [7],
            "Comment": ["Line 1"],
            "Notes": ["near rim"],
            "level_0": [3],
            "index": [3],
            "Phase": ["?"],
        }
    )
    with pytest.warns(UserWarning, match="Phase"):
        sample.create_spots(df)
    assert api._session.sent == [
        [
            {
                "kind": "spot",
                "label": "0",
                "mineral": None,
                "values": {"SiO2": 38.0, "MgO": 0.0, "X": -1200},
                "below_dl": {"MnO": 0.02, "BaO": None},
                "uncertainties": {"SiO2": 0.2},
                "extra": {"Phase": "?"},
                "reported_total": 99.1,
                "point_no": 7,
                "comment": "Line 1; near rim",
            }
        ]
    ]


def test_isotope_correlations_round_trip():
    record = _analysis(
        values={"Pb207/U235": 0.5, "Pb206/U238": 0.07},
        uncertainties={"Pb207/U235": 0.01},
        correlations={"Pb207/U235|Pb206/U238": 0.8},
    )
    api, sample = _sample(_page(record), _written())
    df = sample.spots.df()
    assert df["Pb207/U235|Pb206/U238_rho"].iloc[0] == 0.8
    sample.create_spots(df, on_conflict="overwrite")
    (sent,) = api._session.sent[0]
    assert sent["correlations"] == record["correlations"]
    assert sent["values"] == record["values"]
    assert sent["uncertainties"] == record["uncertainties"]


def test_positions_create_grains_once():
    grain = {"id": 8, "label": "Grt Inclusion in kyanite"}
    api, sample = _sample(_ok([]), _ok(grain), _written())
    df = pd.DataFrame(
        {
            "mineral": ["garnet"] * 2,
            "Position": ["Inclusion in kyanite"] * 2,
            "SiO2": 1.0,
        }
    )
    sample.create_spots(df)
    (created, spots) = api._session.sent
    assert created["label"] == "Grt Inclusion in kyanite"
    assert (created["setting"], created["host_mineral"]) == ("inclusion", "Ky")
    assert [s["grain_id"] for s in spots] == [8, 8]
    assert all("extra" not in s for s in spots)


def test_named_grains_are_reused():
    api, sample = _sample(_ok([{"id": 8, "label": "g8"}]), _written())
    sample.create_spots(pd.DataFrame({"grain": ["g8"], "SiO2": [1.0]}))
    assert api._session.sent[0][0]["grain_id"] == 8
    assert api._session.urls == ["/grains/1/2", "/analyses/1/2"]


def test_upload_records_the_source_file():
    api, sample = _sample(_ok({"id": 6}), _written())
    df = pd.DataFrame({"SiO2": [1.0]})
    df.attrs["petro_source"] = {"file": "run.xlsx", "date": pd.Timestamp("2026-03-12")}
    sample.create_spots(df)
    record, (spot,) = api._session.sent
    assert record["filename"] == "run.xlsx"
    assert record["source"]["date"].startswith("2026-03-12")
    assert spot["import_id"] == 6


def test_upload_sends_units_that_the_session_does_not_say():
    api, sample = _sample(_written(), _written())
    session = AnalyticalSession(api, 1, _SESSION)
    df = pd.DataFrame({"Cr": [500.0], "SiO2": [38.0]})
    df.attrs.update(
        petro_part_units={"Cr": "mg/kg", "SiO2": "wt%", "Gone": "ppm"},
        petro_dl={"Cr": 20.0, "SiO2": float("nan")},
    )
    sample.create_spots(df, session=session)
    sample.create_bulks(df)
    (spot,), (bulk,) = api._session.sent
    assert spot["session_id"] == 4
    assert spot["overrides"] == {
        "units": {"SiO2": "wt%"},
        "detection_limits": {"Cr": 20.0},
        "methods": {},
    }
    assert "session_id" not in bulk and "mineral" not in bulk
    assert bulk["overrides"]["units"] == {"Cr": "ppm", "SiO2": "wt%"}


def test_download_can_be_uploaded_again():
    record = _analysis(comment="rim", point_no=4, reported_total=99.5, x=10.0, y=-5.0)
    api, sample = _sample(_page(record), _written(), _written())
    df = sample.spots.df()
    sample.create_spots(df)
    (sent,) = api._session.sent[0]
    assert sent["values"] == {"SiO2": 38.0}
    assert (sent["comment"], sent["point_no"], sent["reported_total"]) == (
        "rim",
        4,
        99.5,
    )
    assert (sent["x"], sent["y"]) == (10.0, -5.0)
    assert "extra" not in sent

    sample.create_spots(df, position_unit="mm")
    assert api._session.sent[1][0]["x"] == 10000.0
    with pytest.raises(ValueError, match="position unit"):
        sample.create_spots(df, position_unit="inch")


def test_profile_points():
    api, sample = _sample(_written(), _written())
    profile = Profile(sample, {"id": 3, "label": "p"})
    profile.create_spots(pd.DataFrame({"SiO2": [1.0, 2.0]}, index=[4, 5]), mineral="g")
    profile.create_spots(pd.DataFrame({"index": [1], "SiO2": [1.0]}))
    first, second = api._session.sent
    assert [(p["point_index"], p["mineral"], p["profile_id"]) for p in first] == [
        (4, "Grt", 3),
        (5, "Grt", 3),
    ]
    assert second[0]["point_index"] == 1 and "label" not in second[0]


def test_on_conflict():
    api, sample = _sample(_written(), _written())
    df = pd.DataFrame({"SiO2": [1.0]})
    sample.create_spots(df, on_conflict="overwrite")
    sample.create_bulks(df, on_conflict="skip")
    assert api._session.urls == [
        "/analyses/1/2?on_conflict=overwrite",
        "/analyses/1/2?on_conflict=skip",
    ]
    # no mineral column, so the stored mineral is left alone
    assert "mineral" not in api._session.sent[0][0]
    with pytest.raises(ValueError, match="on_conflict"):
        sample.create_spots(df, on_conflict="merge")


def test_upload_sends_mineral_symbols():
    api, sample = _sample(_written())
    df = pd.DataFrame({"mineral": ["garnet", "bi", "granet", None], "SiO2": 1.0})
    with pytest.warns(UserWarning, match="'granet' read as Garnet"):
        sample.create_spots(df)
    assert [s["mineral"] for s in api._session.sent[0]] == ["Grt", "Bt", "Grt", None]


def test_upload_of_unknown_mineral_sends_nothing():
    api, sample = _sample()
    df = pd.DataFrame({"mineral": ["Grt", "stuff", "thing"], "SiO2": 1.0})
    with pytest.raises(ValueError, match="'stuff'.*'thing'.*allow_custom_mineral"):
        sample.create_spots(df)
    with pytest.raises(ValueError, match="stuff"):
        sample.create_spot("a", "stuff", {})
    with pytest.raises(ValueError, match="stuff"):
        sample.create_grain("g", mineral="stuff")
    assert api._session.sent == []


def test_upload_of_custom_mineral():
    api, sample = _sample(_written(), _written())
    df = pd.DataFrame({"mineral": ["garnet", "stuff"], "SiO2": 1.0})
    sample.create_spots(df, on_conflict="skip", allow_custom_mineral=True)
    sample.create_spot("a", "stuff", {}, allow_custom_mineral=True)
    assert [s["mineral"] for s in api._session.sent[0]] == ["Grt", "stuff"]
    assert api._session.urls == [
        "/analyses/1/2?on_conflict=skip&allow_custom_mineral=true",
        "/analyses/1/2?allow_custom_mineral=true",
    ]


def test_update_sends_the_fields_that_can_change():
    api = _api(_ok({}), _ok({}))
    record = Analysis(api, 1, _analysis(created_by="x"))
    record.update()
    record.update(allow_custom_mineral=True)
    assert api._session.urls == [
        "/analysis/1/2/1",
        "/analysis/1/2/1?allow_custom_mineral=true",
    ]
    assert sorted(api._session.sent[0]) == ["label", "mineral", "values"]


def test_session_method_and_channels():
    api = _api(_ok(_SESSION))
    project = Project(api, {"id": 1, "name": "p"})
    project.create_session(
        "run",
        method="epma",
        units={"Cr": "ppm"},
        detection_limits={"Cr": 100},
        channels=[{"name": "Pb206/U238", "quantity": "ratio"}],
    )
    (sent,) = api._session.sent
    assert sent["method"] == "EMPA"
    assert sent["channels"] == [
        {"name": "Pb206/U238", "quantity": "ratio"},
        {"name": "Cr", "unit": "ppm", "detection_limit": 100},
    ]
    with pytest.raises(ValueError, match="Unknown method"):
        project.create_session("x", method="magic")


def test_upload_file_sends_the_georeference(tmp_path):
    record = {"id": 9, "kind": "xray_map", "filename": "ca.tif"}
    api, sample = _sample(_ok(record))
    sent = {}

    def post(url, data=None, files=None, **kwargs):
        sent.update(data=data, name=files["file"][0], type=files["file"][2])
        return api._session.responses.pop(0)

    api._session.post = post
    (tmp_path / "ca.tif").write_bytes(b"pixels")
    file = sample.upload_file(
        tmp_path / "ca.tif", "xray_map", element="Ca", origin_um=(1.0, -2.0)
    )
    assert file.name == "ca.tif"
    assert sent == {
        "data": {
            "kind": "xray_map",
            "sample_id": 2,
            "element": "Ca",
            "origin_x_um": 1.0,
            "origin_y_um": -2.0,
        },
        "name": "ca.tif",
        "type": "image/tiff",
    }


def test_download_stays_in_the_directory_and_overwrites_nothing(tmp_path):
    response = _response(200, b"pixels")
    response._content_consumed = True  # as if it had been read from the wire
    api = _api(response)
    api._session.get = lambda url, **kwargs: api._session.responses.pop(0)
    file = File(api, 1, {"id": 9, "kind": "bse", "filename": "../../evil.png"})
    saved = file.download(tmp_path)
    assert saved == tmp_path / "evil.png" and saved.read_bytes() == b"pixels"
    with pytest.raises(FileExistsError):
        file.download(tmp_path)


def test_sample_information_is_sent_when_given():
    api = _api(_ok({"id": 2, "name": "s"}))
    Project(api, {"id": 1, "name": "p"}).create_sample(
        "s", latitude=0.0, lithology="eclogite", is_reference=True
    )
    assert api._session.sent == [
        {
            "name": "s",
            "description": "",
            "latitude": 0.0,
            "lithology": "eclogite",
            "is_reference": True,
        }
    ]
