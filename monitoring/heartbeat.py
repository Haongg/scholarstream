"""Outside heartbeat (dead man's switch): tell a service outside this stack it is healthy.

pipeline_health runs inside Airflow, so it is silent while the stack is down. When its
checks pass it requests HEARTBEAT_URL; a monitoring service (e.g. a Healthchecks.io check)
alerts when the requests stop. Off unless HEARTBEAT_URL is set. Nothing is sent but the
request itself.

The URL identifies the check and anyone holding it can fake a beat, so it is never logged.
"""

import logging
import os

import httpx

log = logging.getLogger("monitoring.heartbeat")
# httpx logs every request URL at INFO.
logging.getLogger("httpx").setLevel(logging.WARNING)

TIMEOUT_SECONDS = 10


def ping(url: str | None = None, client: httpx.Client | None = None) -> bool:
    """Send one beat. Never raises: a monitoring service being down must not fail the check
    (it will alert on the missing beat itself). True if the beat was accepted."""
    url = url if url is not None else os.getenv("HEARTBEAT_URL", "")
    if not url:
        log.info("Heartbeat off (HEARTBEAT_URL not set)")
        return False
    try:
        if client is None:
            response = httpx.get(url, timeout=TIMEOUT_SECONDS)
        else:
            response = client.get(url)
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        log.warning("Heartbeat rejected: HTTP %d", exc.response.status_code)
        return False
    except Exception as exc:  # noqa: BLE001 -- the message may contain the URL, log only the type
        log.warning("Heartbeat not sent: %s", type(exc).__name__)
        return False
    log.info("Heartbeat sent")
    return True
