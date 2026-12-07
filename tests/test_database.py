"""Tests for the PetroDB client, without a server."""

import pytest
import requests

from petropandas._database import (
    APIError,
    PetroDB,
    Project,
    Sample,
    _PetroAPI,
)


def _response(status: int, body: bytes = b"") -> requests.Response:
    response = requests.Response()
    response.status_code = status
    response._content = body
    response.url = "http://test/api/x"
    return response


class _FakeSession:
    """Returns canned responses and records the requested URLs."""

    def __init__(self, *responses: requests.Response):
        self.responses = list(responses)
        self.urls: list[str] = []

    def get(self, url, **kwargs):
        self.urls.append(url)
        return self.responses.pop(0)

    delete = get


def _api(*responses: requests.Response) -> _PetroAPI:
    api = object.__new__(_PetroAPI)
    api._session = _FakeSession(*responses)
    api._api_url = "http://test"
    api._timeout = 1
    api._read_only = False
    api._token = "token"
    return api


def test_delete_no_content():
    project = Project(_api(_response(204)), {"id": 1, "name": "p"})
    assert project.delete() is None


@pytest.mark.parametrize("status", [200, 500])
def test_non_json_response(status):
    api = _api()
    with pytest.raises(APIError, match=f"HTTP {status}"):
        api._check(_response(status, b"Internal Server Error"))


def test_json_error_detail():
    with pytest.raises(APIError, match="Sample not found"):
        _api()._check(_response(404, b'{"detail": "Sample not found"}'))


def test_search_name_is_encoded():
    api = _api(_response(200, b'{"id": 2, "name": "A#1?"}'))
    Project(api, {"id": 1, "name": "p"}).samples(name="A#1?")
    assert api._session.urls == ["http://test/api/search/sample/1/A%231%3F"]


def test_search_name_with_slash():
    db = object.__new__(PetroDB)
    db._db = _api()
    with pytest.raises(ValueError, match="not supported"):
        db.projects(name="a/b")


def test_profile_spots_ordered_by_position():
    api = _api(
        _response(
            200,
            b'[{"id": 10, "label": "a", "mineral": "Grt"},'
            b' {"id": 5, "label": "b", "mineral": "Grt"}]',
        ),
        # server returns spots ordered by index; IDs need not follow
        _response(
            200,
            b'[{"id": 9, "index": 0, "values": {"SiO2": 1.0}},'
            b' {"id": 3, "index": 1, "values": {"SiO2": 2.0}}]',
        ),
        _response(200, b'[{"id": 1, "index": 0, "values": {"SiO2": 3.0}}]'),
    )
    sample = Sample(api, 1, {"id": 2, "name": "s"})
    a, b = sample.profiles()
    assert list(a.spots.df().index) == [9, 3]
    assert list(b.spots.df().index) == [1]
