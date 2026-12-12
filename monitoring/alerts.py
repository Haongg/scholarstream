"""Failure alerting via webhook (Slack, Discord, or generic JSON endpoint).

Off unless ALERT_WEBHOOK_URL is set. Only called on final task failures (never on
success, skip, or retry) following "no news is good news" alongside heartbeat.py.
The webhook URL is a secret and is never logged.
"""

import logging
import os

import httpx

log = logging.getLogger("monitoring.alerts")
# httpx logs every request URL at INFO.
logging.getLogger("httpx").setLevel(logging.WARNING)

TIMEOUT_SECONDS = 10


def notify(message: str, url: str | None = None, client: httpx.Client | None = None) -> bool:
    """Send one failure alert. Never raises: an alert service outage must not mask or
    break the failure callback. True if the webhook accepted the payload."""
    url = url if url is not None else os.getenv("ALERT_WEBHOOK_URL", "")
    if not url:
        return False
    payload = {"text": message, "content": message}
    try:
        if client is None:
            response = httpx.post(url, json=payload, timeout=TIMEOUT_SECONDS)
        else:
            response = client.post(url, json=payload)
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        log.warning("Alert webhook rejected: HTTP %d", exc.response.status_code)
        return False
    except Exception as exc:  # noqa: BLE001 -- the message may contain the URL, log only the type
        log.warning("Alert webhook not sent: %s", type(exc).__name__)
        return False
    return True
