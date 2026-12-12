"""Idempotent Metabase setup: database connection, SQL cards, and dashboard."""

import argparse
import logging
import os
import time
from pathlib import Path

import httpx

from dashboard.spec import (
    CARDS,
    COLLECTION_NAME,
    DASHBOARD_DESCRIPTION,
    DASHBOARD_NAME,
    DATABASE_NAME,
    DEFAULT_TOPIC,
    CardSpec,
    init_sql,
)

log = logging.getLogger("dashboard.setup")


def _load_dotenv(env_path: Path = Path(".env")) -> None:
    """Populate missing environment variables from a local .env file if present."""
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def wait_for_health(client: httpx.Client, timeout_seconds: float = 120.0) -> None:
    """Poll Metabase /api/health until it responds with status ok."""
    deadline = time.monotonic() + timeout_seconds
    while True:
        try:
            resp = client.get("/api/health")
            if resp.status_code == 200 and resp.json().get("status") == "ok":
                return
        except httpx.HTTPError:
            pass
        if time.monotonic() >= deadline:
            raise TimeoutError("Metabase did not become healthy in time")
        time.sleep(2.0)


def authenticate(client: httpx.Client, email: str, password: str) -> None:
    """Run first-time Metabase setup if needed, then attach X-Metabase-Session."""
    props = client.get("/api/session/properties")
    props.raise_for_status()
    data = props.json()

    if not data.get("has-user-setup"):
        resp = client.post(
            "/api/setup",
            json={
                "token": data["setup-token"],
                "user": {
                    "first_name": "ScholarStream",
                    "last_name": "Admin",
                    "email": email,
                    "password": password,
                },
                "prefs": {
                    "site_name": "ScholarStream",
                    "site_locale": "en",
                    "allow_tracking": False,
                },
            },
        )
        resp.raise_for_status()
        session_id = resp.json()["id"]
    else:
        resp = client.post(
            "/api/session",
            json={"username": email, "password": password},
        )
        resp.raise_for_status()
        session_id = resp.json()["id"]

    client.headers["X-Metabase-Session"] = session_id


def ensure_database(
    client: httpx.Client,
    access_key: str,
    secret_key: str,
    endpoint: str = "minio:9000",
) -> tuple[int, str]:
    """Create or update the DuckDB gold database and trigger schema sync."""
    resp = client.get("/api/database")
    resp.raise_for_status()
    payload_raw = resp.json()
    existing = payload_raw.get("data", payload_raw) if isinstance(payload_raw, dict) else payload_raw
    match = next((db for db in existing if db.get("name") == DATABASE_NAME), None)

    body = {
        "name": DATABASE_NAME,
        "engine": "duckdb",
        "details": {
            "database_file": ":memory:",
            "read_only": False,
            "init_sql": init_sql(access_key=access_key, secret_key=secret_key, endpoint=endpoint),
        },
        "is_full_sync": True,
        "auto_run_queries": True,
    }
    if match is None:
        saved = client.post("/api/database", json=body)
        action = "created"
    else:
        saved = client.put(f"/api/database/{match['id']}", json=body)
        action = "updated"
    saved.raise_for_status()
    db_id = saved.json()["id"]
    client.post(f"/api/database/{db_id}/sync_schema").raise_for_status()
    return db_id, action


def ensure_collection(client: httpx.Client) -> tuple[int, str]:
    """Create or reuse the ScholarStream collection."""
    resp = client.get("/api/collection")
    resp.raise_for_status()
    existing = resp.json()
    match = next((c for c in existing if c.get("name") == COLLECTION_NAME), None)
    if match is not None:
        return match["id"], "existing"
    created = client.post("/api/collection", json={"name": COLLECTION_NAME})
    created.raise_for_status()
    return created.json()["id"], "created"


def _card_payload(spec: CardSpec, database_id: int, collection_id: int) -> dict:
    native: dict = {"query": spec.sql()}
    if spec.has_topic_filter:
        native["template-tags"] = {
            "topic": {
                "id": "topic-tag",
                "name": "topic",
                "display-name": "Topic",
                "type": "text",
                "required": True,
                "default": DEFAULT_TOPIC,
            }
        }
    return {
        "name": spec.name,
        "description": spec.description,
        "display": spec.display,
        "collection_id": collection_id,
        "dataset_query": {
            "type": "native",
            "database": database_id,
            "native": native,
        },
        "visualization_settings": spec.visualization_settings,
        "cache_ttl": 1,
    }


def ensure_cards(
    client: httpx.Client,
    database_id: int,
    collection_id: int,
) -> tuple[dict[str, int], dict[str, int]]:
    """Create or update every card in CARDS by name inside the collection."""
    resp = client.get("/api/card")
    resp.raise_for_status()
    existing = resp.json()
    by_name = {
        c["name"]: c["id"]
        for c in existing
        if c.get("collection_id") == collection_id and not c.get("archived")
    }

    card_ids: dict[str, int] = {}
    counts = {"created": 0, "updated": 0}
    for spec in CARDS:
        body = _card_payload(spec, database_id, collection_id)
        if spec.name in by_name:
            card_id = by_name[spec.name]
            res = client.put(f"/api/card/{card_id}", json=body)
            counts["updated"] += 1
        else:
            res = client.post("/api/card", json=body)
            counts["created"] += 1
        res.raise_for_status()
        card_ids[spec.key] = res.json()["id"]
    return card_ids, counts


def ensure_dashboard(
    client: httpx.Client,
    collection_id: int,
    card_ids: dict[str, int],
) -> tuple[int, str]:
    """Create or update the dashboard and its card layout."""
    resp = client.get("/api/dashboard")
    resp.raise_for_status()
    existing = resp.json()
    match = next(
        (
            d
            for d in existing
            if d.get("name") == DASHBOARD_NAME
            and d.get("collection_id") == collection_id
            and not d.get("archived")
        ),
        None,
    )

    parameters = [
        {
            "id": "topic-param",
            "name": "Topic",
            "slug": "topic",
            "type": "string/=",
            "default": DEFAULT_TOPIC,
        }
    ]

    if match is None:
        created = client.post(
            "/api/dashboard",
            json={
                "name": DASHBOARD_NAME,
                "description": DASHBOARD_DESCRIPTION,
                "collection_id": collection_id,
                "parameters": parameters,
            },
        )
        created.raise_for_status()
        dash_id = created.json()["id"]
        action = "created"
    else:
        dash_id = match["id"]
        action = "updated"

    dashcards = []
    for idx, spec in enumerate(CARDS, start=1):
        cid = card_ids[spec.key]
        mappings = (
            [
                {
                    "parameter_id": "topic-param",
                    "card_id": cid,
                    "target": ["variable", ["template-tag", "topic"]],
                }
            ]
            if spec.has_topic_filter
            else []
        )
        dashcards.append(
            {
                "id": -idx,
                "card_id": cid,
                "row": spec.row,
                "col": spec.col,
                "size_x": spec.size_x,
                "size_y": spec.size_y,
                "parameter_mappings": mappings,
                "visualization_settings": {},
            }
        )

    updated = client.put(
        f"/api/dashboard/{dash_id}",
        json={
            "name": DASHBOARD_NAME,
            "description": DASHBOARD_DESCRIPTION,
            "collection_id": collection_id,
            "parameters": parameters,
            "dashcards": dashcards,
        },
    )
    updated.raise_for_status()
    return dash_id, action


def setup_dashboard(
    base_url: str = "http://localhost:3000",
    email: str | None = None,
    password: str | None = None,
    access_key: str | None = None,
    secret_key: str | None = None,
    endpoint: str | None = None,
    client: httpx.Client | None = None,
) -> dict:
    """Run the full idempotent Metabase setup and return a summary dict."""
    _load_dotenv()
    admin_email = email or os.environ["METABASE_ADMIN_EMAIL"]
    admin_password = password or os.environ["METABASE_ADMIN_PASSWORD"]
    s3_user = access_key or os.getenv("GOLD_READER_USER", "gold-reader")
    s3_password = secret_key or os.environ["GOLD_READER_PASSWORD"]
    s3_endpoint = endpoint or os.getenv("MINIO_ENDPOINT", "minio:9000")

    own_client = client is None
    http = client or httpx.Client(base_url=base_url.rstrip("/"), timeout=30.0)
    try:
        wait_for_health(http)
        authenticate(http, admin_email, admin_password)
        db_id, db_action = ensure_database(http, s3_user, s3_password, s3_endpoint)
        col_id, col_action = ensure_collection(http)
        card_ids, card_counts = ensure_cards(http, db_id, col_id)
        dash_id, dash_action = ensure_dashboard(http, col_id, card_ids)
        return {
            "database_id": db_id,
            "database_action": db_action,
            "collection_id": col_id,
            "collection_action": col_action,
            "cards": card_counts,
            "dashboard_id": dash_id,
            "dashboard_action": dash_action,
        }
    finally:
        if own_client:
            http.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Set up ScholarStream Metabase dashboard")
    parser.add_argument("--url", default="http://localhost:3000", help="Metabase base URL")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    summary = setup_dashboard(base_url=args.url)
    log.info(
        "Metabase ready: database %s (id=%d), collection %s (id=%d), cards=%s, dashboard %s (id=%d)",
        summary["database_action"],
        summary["database_id"],
        summary["collection_action"],
        summary["collection_id"],
        summary["cards"],
        summary["dashboard_action"],
        summary["dashboard_id"],
    )


if __name__ == "__main__":
    main()
