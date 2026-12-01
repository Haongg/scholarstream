"""Tests for transform.topic_history against an in-memory fake of the S3 client."""

import io
from datetime import UTC, date, datetime

import polars as pl
import pytest
from botocore.exceptions import ClientError

from transform import topic_history

DAY = date(2026, 10, 1)
LOADED = datetime(2026, 10, 9, 1, tzinfo=UTC)
BUILT = datetime(2026, 10, 9, 2, tzinfo=UTC)


class FakeS3:
    """Objects as {(bucket, key): (bytes, written_at)}."""

    def __init__(self):
        self.objects = {}

    def put(self, bucket, key, body=b"", at=BUILT):
        self.objects[(bucket, key)] = (body, at)

    def put_object(self, Bucket, Key, Body):
        self.put(Bucket, Key, Body)

    def get_object(self, Bucket, Key):
        return {"Body": io.BytesIO(self.objects[(Bucket, Key)][0])}

    def head_object(self, Bucket, Key):
        if (Bucket, Key) not in self.objects:
            raise ClientError({"Error": {"Code": "404"}}, "HeadObject")
        return {"LastModified": self.objects[(Bucket, Key)][1]}

    def get_paginator(self, _name):
        return self

    def paginate(self, Bucket, Prefix, Delimiter):
        keys = [k for b, k in self.objects if b == Bucket and k.startswith(Prefix)]
        yield {"CommonPrefixes": [{"Prefix": k[: k.rindex("/") + 1]} for k in keys]}


def topics(subfield="1702") -> bytes:
    row = {"topic_id": "T1", "topic_name": "A topic", "subfield_id": subfield, "subfield_name": "s",
           "field_id": "17", "field_name": "f", "domain_id": "3", "domain_name": "d"}
    buffer = io.BytesIO()
    pl.DataFrame([row]).write_parquet(buffer)
    return buffer.getvalue()


def load_day(s3, subfield="1702", loaded=LOADED, built=BUILT, checked=True):
    partition = f"publication_date={DAY.isoformat()}"
    s3.put("bronze", f"works/{partition}/_SUCCESS", at=loaded)
    s3.put("silver", f"topics/{partition}/topics.parquet", topics(subfield), at=built)
    s3.put("silver", f"work_topics/{partition}/work_topics.parquet", at=built)
    if checked:
        s3.put("silver", f"works/{partition}/_QUALITY_OK", at=built)


def history(s3) -> list[dict]:
    return topic_history.read_history(s3).sort("first_fetched_at").to_dicts()


def test_observation_time_is_the_bronze_load_and_reruns_add_nothing():
    s3 = FakeS3()
    load_day(s3)

    assert topic_history.record(s3) == 1
    assert topic_history.record(s3) == 1
    assert history(s3)[0]["first_fetched_at"] == LOADED
    assert history(s3)[0]["fetched_date"] == LOADED.date()


def test_a_refetched_day_keeps_the_old_classification_in_history():
    s3 = FakeS3()
    load_day(s3)
    topic_history.record(s3)
    load_day(s3, "1708", loaded=datetime(2026, 11, 1, 1, tzinfo=UTC), built=datetime(2026, 11, 1, 2, tzinfo=UTC))

    topic_history.record(s3)

    assert [row["subfield_id"] for row in history(s3)] == ["1702", "1708"]


@pytest.mark.parametrize(
    "state",
    [{"checked": False}, {"built": datetime(2026, 10, 8, tzinfo=UTC)}],  # unchecked; silver older than bronze
)
def test_unchecked_or_stale_days_are_not_recorded(state):
    s3 = FakeS3()
    load_day(s3, **state)

    assert topic_history.record(s3) == 0
    assert topic_history.read_history(s3) is None


def test_unreadable_history_raises_instead_of_being_overwritten():
    s3 = FakeS3()
    load_day(s3)
    s3.put("silver", topic_history.HISTORY_KEY, b"not parquet")

    with pytest.raises(pl.exceptions.PolarsError):
        topic_history.record(s3)
    assert s3.objects[("silver", topic_history.HISTORY_KEY)][0] == b"not parquet"
