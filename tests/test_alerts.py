import json
import logging

import httpx
import pytest

from monitoring.alerts import notify

URL = "https://hooks.example/services/secret-webhook"


def client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_off_without_url(monkeypatch):
    monkeypatch.delenv("ALERT_WEBHOOK_URL", raising=False)

    assert notify("ALERT x", client=client(lambda request: pytest.fail("nothing should be sent"))) is False


def test_posts_json_to_configured_url(monkeypatch):
    monkeypatch.setenv("ALERT_WEBHOOK_URL", URL)
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, str(request.url), json.loads(request.content)))
        return httpx.Response(200)

    assert notify("ALERT dag.task failed", client=client(handler)) is True
    assert seen == [("POST", URL, {"text": "ALERT dag.task failed", "content": "ALERT dag.task failed"})]


def refuse(request):
    raise httpx.ConnectError(f"cannot reach {request.url}")


@pytest.mark.parametrize("handler", [lambda request: httpx.Response(500), refuse])
def test_failure_does_not_raise_or_log_the_url(handler, caplog):
    caplog.set_level(logging.DEBUG, logger="monitoring.alerts")
    caplog.set_level(logging.INFO)

    assert notify("ALERT dag.task failed", URL, client(handler)) is False
    assert "secret-webhook" not in caplog.text
