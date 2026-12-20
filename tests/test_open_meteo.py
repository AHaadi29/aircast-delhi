"""Open-Meteo requests: try again when the server is slow or busy, not when we are wrong."""

import pytest
import requests

from src.config import SETTINGS
from src.ingest import cams, open_meteo

TRIES = SETTINGS["open_meteo"]["tries"]


def _reply(status: int) -> requests.Response:
    response = requests.Response()
    response.status_code = status
    response._content = b'{"hourly": {"time": ["2026-12-19T00:00"], "pm2_5": [50.0]}}'
    return response


@pytest.fixture
def server(monkeypatch):
    """A fake server: give it a list of replies (or errors); it counts the calls and waits."""
    class Server:
        replies, calls, waits = [], 0, []

        def get(self, *args, **kwargs):
            reply = self.replies[self.calls]
            self.calls += 1
            if isinstance(reply, Exception):
                raise reply
            return reply

    fake = Server()
    fake.waits = []
    monkeypatch.setattr(open_meteo.requests, "get", fake.get)
    monkeypatch.setattr(open_meteo.time, "sleep", fake.waits.append)
    return fake


@pytest.mark.parametrize("problem", [requests.ReadTimeout(), requests.ConnectionError(),
                                     _reply(429), _reply(503)])
def test_a_passing_problem_is_retried(server, problem):
    server.replies = [problem, _reply(200)]
    df = cams.fetch_forecast(19.0, 72.8)
    assert df["pm2_5"].tolist() == [50.0]
    assert server.calls == 2 and len(server.waits) == 1


@pytest.mark.parametrize("problem, error", [(requests.ReadTimeout(), requests.ReadTimeout),
                                            (_reply(503), requests.HTTPError)])
def test_gives_up_after_the_last_try(server, problem, error):
    server.replies = [problem] * TRIES
    with pytest.raises(error):
        cams.fetch_forecast(19.0, 72.8)
    assert server.calls == TRIES and len(server.waits) == TRIES - 1


def test_a_bad_request_is_not_retried(server):
    server.replies = [_reply(400)]
    with pytest.raises(requests.HTTPError):
        cams.fetch_forecast(19.0, 72.8)
    assert server.calls == 1
