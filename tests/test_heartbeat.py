import logging

import httpx
import pytest

from monitoring.heartbeat import ping

URL = "https://beat.example/secret-token"


def client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_off_without_url(monkeypatch):
    monkeypatch.delenv("HEARTBEAT_URL", raising=False)

    assert ping(client=client(lambda request: pytest.fail("nothing should be sent"))) is False


def test_sends_one_get_to_the_configured_url(monkeypatch):
    monkeypatch.setenv("HEARTBEAT_URL", URL)
    seen = []

    assert ping(client=client(lambda r: seen.append(str(r.url)) or httpx.Response(200))) is True
    assert seen == [URL]


def refuse(request):
    raise httpx.ConnectError(f"cannot reach {request.url}")


@pytest.mark.parametrize("handler", [lambda request: httpx.Response(500), refuse])
def test_failure_does_not_raise_or_log_the_url(handler, caplog):
    caplog.set_level(logging.DEBUG, logger="monitoring.heartbeat")
    caplog.set_level(logging.INFO)

    assert ping(URL, client(handler)) is False
    assert "secret-token" not in caplog.text
