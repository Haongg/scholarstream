"""Tests for dashboard spec, SQL queries against sample gold, and setup idempotency."""

import json
from pathlib import Path

import duckdb
import httpx

from dashboard.setup import setup_dashboard
from dashboard.spec import CARDS, QUERIES_DIR, gold_model_names, init_sql


def _gold_duckdb(gold: Path) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(":memory:")
    for parquet in sorted(gold.glob("*.parquet")):
        con.execute(f"CREATE VIEW {parquet.stem} AS SELECT * FROM read_parquet('{parquet}')")
    return con


def _bind_topic(sql: str, topic_name: str) -> str:
    quoted = "'" + topic_name.replace("'", "''") + "'"
    return sql.replace("{{topic}}", quoted)


def test_spec_and_query_files_match_one_to_one():
    spec_files = sorted(card.sql_path.name for card in CARDS)
    disk_files = sorted(path.name for path in QUERIES_DIR.glob("*.sql"))
    assert spec_files == disk_files


def test_init_sql_creates_view_for_every_gold_model():
    sql = init_sql(access_key="reader", secret_key="secret")
    for model in gold_model_names():
        assert f"CREATE OR REPLACE VIEW {model} AS SELECT * FROM read_parquet('s3://gold/{model}.parquet');" in sql


def test_dashboard_queries_run_on_sample_gold(gold):
    con = _gold_duckdb(gold)
    topic = con.execute("SELECT topic_name FROM dim_topics WHERE topic_id = 'T2'").fetchone()[0]

    for card in CARDS:
        rows = con.execute(_bind_topic(card.sql(), topic)).fetchall()
        if card.key in ("topic_weekly_share", "topic_top_countries", "daily_works_by_type", "subfield_weekly_share"):
            assert len(rows) > 0, f"{card.key} returned no rows on sample gold"

    # Card #4 sums to the exact row count of dim_works.
    daily_sql = next(c for c in CARDS if c.key == "daily_works_by_type").sql()
    daily_total = sum(row[2] for row in con.execute(daily_sql).fetchall())
    dim_works_count = con.execute("SELECT count(*) FROM dim_works").fetchone()[0]
    assert daily_total == dim_works_count


def test_top_rising_topics_filters_complete_week_and_threshold():
    con = duckdb.connect(":memory:")
    con.execute(
        """
        CREATE TABLE mart_topic_trends AS
        SELECT * FROM (VALUES
            ('Big Topic', 'AI', DATE '2026-10-12', 25, 0.4, 0.2, 20.0, true),
            ('Small Topic', 'AI', DATE '2026-10-12', 5, 0.1, 0.0, 10.0, true),
            ('Incomplete Week Topic', 'AI', DATE '2026-10-19', 50, 0.8, 0.1, 70.0, false)
        ) AS t(topic_name, subfield_name, week_start, works, share, share_prev_week, share_change_pp, is_complete_week)
        """
    )
    rising_sql = next(c for c in CARDS if c.key == "top_rising_topics").sql()
    rows = con.execute(rising_sql).fetchall()
    assert [row[0] for row in rows] == ["Big Topic"]


def test_setup_dashboard_is_idempotent_and_keeps_secrets_out_of_urls():
    state: dict = {
        "has_setup": False,
        "databases": [],
        "collections": [],
        "cards": [],
        "dashboards": [],
        "next_id": 1,
    }
    requests_log: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        requests_log.append((request.method, str(request.url)))

        if path == "/api/health":
            return httpx.Response(200, json={"status": "ok"})
        if path == "/api/session/properties":
            return httpx.Response(200, json={"has-user-setup": state["has_setup"], "setup-token": "tok"})
        if path == "/api/setup":
            state["has_setup"] = True
            return httpx.Response(200, json={"id": "sess-1"})
        if path == "/api/session":
            return httpx.Response(200, json={"id": "sess-2"})

        if path == "/api/database" and request.method == "GET":
            return httpx.Response(200, json={"data": state["databases"]})
        if path == "/api/database" and request.method == "POST":
            body = json.loads(request.content)
            body["id"] = state["next_id"]
            state["next_id"] += 1
            state["databases"].append(body)
            return httpx.Response(200, json=body)
        if path.startswith("/api/database/") and path.endswith("/sync_schema"):
            return httpx.Response(200, json={"status": "ok"})
        if path.startswith("/api/database/") and request.method == "PUT":
            db_id = int(path.rsplit("/", 1)[-1])
            body = json.loads(request.content)
            body["id"] = db_id
            state["databases"] = [body if d["id"] == db_id else d for d in state["databases"]]
            return httpx.Response(200, json=body)

        if path == "/api/collection" and request.method == "GET":
            return httpx.Response(200, json=state["collections"])
        if path == "/api/collection" and request.method == "POST":
            body = json.loads(request.content)
            body["id"] = state["next_id"]
            state["next_id"] += 1
            state["collections"].append(body)
            return httpx.Response(200, json=body)

        if path == "/api/card" and request.method == "GET":
            return httpx.Response(200, json=state["cards"])
        if path == "/api/card" and request.method == "POST":
            body = json.loads(request.content)
            body["id"] = state["next_id"]
            state["next_id"] += 1
            state["cards"].append(body)
            return httpx.Response(200, json=body)
        if path.startswith("/api/card/") and request.method == "PUT":
            cid = int(path.rsplit("/", 1)[-1])
            body = json.loads(request.content)
            body["id"] = cid
            state["cards"] = [body if c["id"] == cid else c for c in state["cards"]]
            return httpx.Response(200, json=body)

        if path == "/api/dashboard" and request.method == "GET":
            return httpx.Response(200, json=state["dashboards"])
        if path == "/api/dashboard" and request.method == "POST":
            body = json.loads(request.content)
            body["id"] = state["next_id"]
            state["next_id"] += 1
            state["dashboards"].append(body)
            return httpx.Response(200, json=body)
        if path.startswith("/api/dashboard/") and request.method == "PUT":
            did = int(path.rsplit("/", 1)[-1])
            body = json.loads(request.content)
            body["id"] = did
            state["dashboards"] = [body if d["id"] == did else d for d in state["dashboards"]]
            return httpx.Response(200, json=body)

        return httpx.Response(404, json={"error": f"unhandled {request.method} {path}"})

    client = httpx.Client(base_url="http://metabase.test", transport=httpx.MockTransport(handler))
    first = setup_dashboard(
        email="admin@example.com",
        password="super-secret-admin-pw",
        access_key="gold-reader",
        secret_key="super-secret-s3-pw",
        client=client,
    )
    assert first["database_action"] == "created"
    assert first["cards"] == {"created": len(CARDS), "updated": 0}
    assert first["dashboard_action"] == "created"

    requests_log.clear()
    second = setup_dashboard(
        email="admin@example.com",
        password="super-secret-admin-pw",
        access_key="gold-reader",
        secret_key="super-secret-s3-pw",
        client=client,
    )
    assert second["database_action"] == "updated"
    assert second["collection_action"] == "existing"
    assert second["cards"] == {"created": 0, "updated": len(CARDS)}
    assert second["dashboard_action"] == "updated"

    post_paths = [url for method, url in requests_log if method == "POST"]
    assert all(
        not url.endswith(("/api/database", "/api/collection", "/api/card", "/api/dashboard"))
        for url in post_paths
    )
    for _, url in requests_log:
        assert "super-secret-admin-pw" not in url
        assert "super-secret-s3-pw" not in url
