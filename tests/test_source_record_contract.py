"""Tests for the universal MongoDB source-record contract (issue #438).

Synthetic fixtures only: no live MongoDB/Redis/Allas is required. The fake
collection implements the subset of pymongo semantics that
``source_record.py`` uses (``find_one``, ``update_one`` with ``$set``/
``$setOnInsert``/upsert, ``replace_one``, ``find().limit()``, ``aggregate``,
``create_index``).
"""
from __future__ import annotations

import copy
from datetime import datetime, timezone

import pytest

from source_record import (
    SOURCE_RECORD_FIELDS,
    duplicate_source_urls,
    ensure_source_record_index,
    is_ethnography_exempt,
    normalise_source_record,
    normalize_source_record,
    patch_analysis_fields,
    pending_media_query,
    process_pending_media,
    prompt_key_for_project,
    source_record_validator,
    upsert_source_record,
    utc_now,
)


class FakeAggregate:
    def __init__(self, pipeline, doc_source):
        self.pipeline = pipeline
        self._docs = doc_source

    def __iter__(self):
        counts: dict[str, int] = {}
        for doc in self._docs:
            url = doc.get("source_url")
            if not isinstance(url, str) or not url:
                continue
            counts[url] = counts.get(url, 0) + 1
        dups = [(url, n) for url, n in counts.items() if n > 1]
        dups.sort(key=lambda pair: pair[1], reverse=True)
        limit = next(
            (stage["$limit"] for stage in self.pipeline if "$limit" in stage),
            len(dups),
        )
        for url, n in dups[:limit]:
            yield {"_id": url, "n": n}


class FakeCursor:
    def __init__(self, items):
        self._items = items

    def limit(self, value):
        return self._items[:value]


class FakeUpdateResult:
    def __init__(self, matched_count):
        self.matched_count = matched_count


class FakeCollection:
    """Tiny pymongo-like fake supporting the contract's operations."""

    def __init__(self):
        self.docs: dict[str, dict] = {}  # keyed by source_url when present
        self.indexes: list[tuple] = []

    # --- Mongo operations the contract uses ---------------------------------
    def find_one(self, query):
        for doc in self._iter_docs():
            if all(doc.get(k) == v for k, v in query.items()):
                return copy.deepcopy(doc)
        return None

    def find(self, query):
        return FakeCursor([copy.deepcopy(d) for d in self._iter_docs() if self._match(d, query)])

    def aggregate(self, pipeline):
        return FakeAggregate(pipeline, self._iter_docs())

    def create_index(self, key, **kwargs):
        self.indexes.append((key, kwargs))
        return kwargs.get("name", "generated")

    def replace_one(self, query, doc, upsert=False):
        key_doc = self._iter_docs()
        for existing in key_doc:
            if all(existing.get(k) == v for k, v in query.items()):
                self.docs.pop(existing["source_url"], None)
                self.docs[doc["source_url"]] = copy.deepcopy(doc)
                return
        if upsert:
            self.docs[doc["source_url"]] = copy.deepcopy(doc)

    def update_one(self, query, update, upsert=False):
        for doc in self.docs.values():
            if all(doc.get(k) == v for k, v in query.items()):
                for op, fields in update.items():
                    if op == "$set":
                        doc.update(copy.deepcopy(fields))
                    elif op == "$setOnInsert":
                        for k, v in fields.items():
                            doc.setdefault(k, copy.deepcopy(v))
                return FakeUpdateResult(matched_count=1)
        if upsert:
            url = query["source_url"]
            new_doc = {"source_url": url}
            for op, fields in update.items():
                if op == "$set":
                    new_doc.update(copy.deepcopy(fields))
                elif op == "$setOnInsert":
                    for k, v in fields.items():
                        new_doc.setdefault(k, copy.deepcopy(v))
            self.docs[url] = new_doc
        return FakeUpdateResult(matched_count=0)

    # --- internals -----------------------------------------------------------
    def _iter_docs(self):
        for url, doc in list(self.docs.items()):
            yield dict(doc, source_url=doc.get("source_url", url))

    def _match(self, doc, query):
        for key, condition in query.items():
            if isinstance(condition, dict) and set(condition) <= {"$type", "$ne", "$gt"}:
                value = doc.get(key)
                if "$ne" in condition and value == condition["$ne"]:
                    return False
                if "$ne" in condition and isinstance(condition["$ne"], bool):
                    if value is True and condition["$ne"] is True:
                        return False
                if "$type" in condition and not isinstance(value, str):
                    if "$type" in condition and str(condition["$type"]) == "string" and not isinstance(value, str):
                        return False
                if "$gt" in condition and not (isinstance(value, str) and value > condition["$gt"]):
                    if isinstance(value, str) and not value > condition["$gt"]:
                        return False
            elif doc.get(key) != condition:
                return False
        return True


def make_tiktok_payload(post_id: str = "7712212817457188118", url: str = "https://www.tiktok.com/@x/photo/7712212817457188118"):
    return {
        "source_url": url,
        "itemStruct": {
            "id": post_id,
            "desc": "SEND THEM BACK.",
            "createTime": 1795639478,
            "video": {"downloadAddr": "https://example.invalid/video/signed?token=expires"},
            "author": {
                "nickname": "Sebastian Tynkkynen",
                "uniqueId": "sebastiantynkkynen",
                "signature": "🏛️ Member of the European Parliament\n🧜‍♂️ Conservative",
            },
            "extra": {"nested": {"kept": True}, "list": [1, 2, 3]},
        },
    }


# --------------------------------------------------------------------------- #
# Required fields / missing values
# --------------------------------------------------------------------------- #
def test_normalise_builds_all_17_keys():
    record = normalise_source_record(make_tiktok_payload(), project_id="AI26")
    assert set(record.keys()) == set(SOURCE_RECORD_FIELDS)


def test_normalise_missing_values_become_none_not_invented():
    raw = {"source_url": "https://example.org/post/1", "itemStruct": {"id": "1"}}
    record = normalise_source_record(raw, project_id="AI26")
    assert record["source_title"] is None
    assert record["source_author_name"] is None
    assert record["source_author_username"] is None
    assert record["source_multimodal_url"] is None
    assert record["source_multimodal_downloaded"] is None
    assert record["source_text"] is None


def test_normalise_requires_nonempty_source_url():
    with pytest.raises(ValueError):
        normalise_source_record({"itemStruct": {"id": "1"}}, project_id="AI26")


def test_normalise_source_id_kept_as_string():
    record = normalise_source_record(make_tiktok_payload(), project_id="AI26")
    assert record["source_id"] == "7712212817457188118"
    assert isinstance(record["source_id"], str)


def test_normalise_preserves_full_raw_json():
    record = normalise_source_record(make_tiktok_payload(), project_id="AI26")
    assert record["source_json"]["itemStruct"]["extra"]["nested"]["kept"] is True
    assert record["source_json"]["itemStruct"]["extra"]["list"] == [1, 2, 3]


# --------------------------------------------------------------------------- #
# Timestamp mapping
# --------------------------------------------------------------------------- #
def test_unix_timestamp_mapped_to_utc():
    record = normalise_source_record(make_tiktok_payload(), project_id="AI26")
    assert record["source_date"] == datetime.fromtimestamp(1795639478, tz=timezone.utc)


def test_string_number_timestamp_mapped():
    raw = {"source_url": "https://example.org/p", "createTime": "1795639478"}
    record = normalise_source_record(raw, project_id="AI26")
    assert record["source_date"] == datetime.fromtimestamp(1795639478, tz=timezone.utc)


def test_missing_date_falls_back_to_insertion_time():
    raw = {"source_url": "https://example.org/p", "itemStruct": {"id": "1"}}
    fixed = datetime(2026, 12, 5, 12, 0, 0, tzinfo=timezone.utc)
    record = normalise_source_record(raw, project_id="AI26", now=fixed)
    assert record["source_date"] == fixed
    assert record["source_added_date"] == fixed


# --------------------------------------------------------------------------- #
# Idempotent upsert: no duplicates, immutables preserved, notes preserved
# --------------------------------------------------------------------------- #
def test_upsert_is_idempotent_on_url():
    coll = FakeCollection()
    payload = make_tiktok_payload()
    upsert_source_record(coll, normalise_source_record(payload, project_id="AI26"))
    upsert_source_record(coll, normalise_source_record(payload, project_id="AI26"))
    assert len(coll.docs) == 1


def test_upsert_preserves_source_added_date():
    coll = FakeCollection()
    fixed = datetime(2026, 12, 5, 12, 0, 0, tzinfo=timezone.utc)
    first = normalise_source_record(make_tiktok_payload(), project_id="AI26", now=fixed)
    upsert_source_record(coll, first)
    added = coll.docs["https://www.tiktok.com/@x/photo/7712212817457188118"]["source_added_date"]

    second = normalise_source_record(make_tiktok_payload(), project_id="AI26")
    upsert_source_record(coll, second)
    after = coll.docs["https://www.tiktok.com/@x/photo/7712212817457188118"]
    assert after["source_added_date"] == added
    assert after["source_updated_date"] != added


def test_upsert_does_not_erase_researcher_note_with_null():
    coll = FakeCollection()
    first = normalise_source_record(make_tiktok_payload(), project_id="AI26")
    first["source_researcher_note"] = "Finnish researcher note: right-wing populism; public political actor."
    upsert_source_record(coll, first)

    second = normalise_source_record(make_tiktok_payload(), project_id="AI26")
    upsert_source_record(coll, second)
    note = coll.docs["https://www.tiktok.com/@x/photo/7712212817457188118"]["source_researcher_note"]
    assert note == first["source_researcher_note"]


def test_upsert_refreshes_source_fields_on_update():
    coll = FakeCollection()
    upsert_source_record(coll, normalise_source_record(make_tiktok_payload(), project_id="AI26"))
    updated = make_tiktok_payload()
    updated["itemStruct"]["desc"] = "NEW TEXT"
    upsert_source_record(coll, normalise_source_record(updated, project_id="AI26"))
    assert coll.docs["https://www.tiktok.com/@x/photo/7712212817457188118"]["source_text"] == "NEW TEXT"


# --------------------------------------------------------------------------- #
# Additive analysis output
# --------------------------------------------------------------------------- #
def test_patch_analysis_fields_preserves_everything_else():
    coll = FakeCollection()
    url = "https://www.tiktok.com/@x/photo/7712212817457188118"
    upsert_source_record(coll, normalise_source_record(make_tiktok_payload(), project_id="AI26"))
    changed = patch_analysis_fields(coll, url, {"dna_statements": ["a"], "summary_md": "# done", "label": "x"})
    assert changed == 1
    doc = coll.docs[url]
    assert doc["dna_statements"] == ["a"] and doc["summary_md"] == "# done"
    assert doc["source_text"] == "SEND THEM BACK."  # untouched
    assert doc["source_url"] == url


def test_patch_analysis_fields_missing_record_returns_zero():
    coll = FakeCollection()
    assert patch_analysis_fields(coll, "https://example.invalid/missing", {"x": 1}) == 0


# --------------------------------------------------------------------------- #
# Validator and index
# --------------------------------------------------------------------------- #
def test_validator_requires_all_17_keys_and_allows_extras():
    validator = source_record_validator()
    schema = validator["$jsonSchema"]
    assert set(schema["required"]) == set(SOURCE_RECORD_FIELDS)
    assert schema["additionalProperties"] is True
    assert schema["properties"]["source_url"]["minLength"] == 1
    assert schema["properties"]["source_multimodal_downloaded"]["bsonType"] == ["bool", "null"]
    assert schema["properties"]["source_json"]["bsonType"] == ["object", "null"]


def test_unique_index_spec_nonempty_partial():
    coll = FakeCollection()
    name = ensure_source_record_index(coll)
    assert name == "source_url_unique_nonempty"
    key, kwargs = coll.indexes[0]
    assert kwargs["unique"] is True
    assert kwargs["partialFilterExpression"] == {"source_url": {"$type": "string", "$ne": ""}}


# --------------------------------------------------------------------------- #
# Duplicate audit
# --------------------------------------------------------------------------- #
def test_duplicate_source_urls_report_groups():
    coll = FakeCollection()
    # Seed distinct dict keys whose inner source_url duplicates, which is
    # exactly the state a legacy store can be in before a unique index lands.
    coll.docs = {
        "k1": {"source_url": "https://dup.example/1", "source_id": "1"},
        "k2": {"source_url": "https://dup.example/1", "source_id": "2"},
        "k3": {"source_url": "https://unique.example/3", "source_id": "3"},
        "k4": {"source_json": {"no": "url"}},
    }
    dups = duplicate_source_urls(coll)
    assert dups == [("https://dup.example/1", 2)]


def test_prompt_key_for_project_is_stable():
    assert prompt_key_for_project("AI26") == "ai26"
    assert prompt_key_for_project("FI27") == "fi27"
    assert prompt_key_for_project("") == "default"
    assert prompt_key_for_project("EP24") == "ep24"
    assert prompt_key_for_project("FI27-Special") == "fi27_special"


# --------------------------------------------------------------------------- #
# EP24 ethnography exemption
# --------------------------------------------------------------------------- #
def test_ethnography_exempt_collection_names():
    assert is_ethnography_exempt(collection_name="laclaugpt_ep2024_reprocess_finland_dataframe")
    assert is_ethnography_exempt(collection_name="ep2024")
    assert is_ethnography_exempt(collection_name="spectaclePosts")
    assert not is_ethnography_exempt(collection_name="ai26__records")
    assert not is_ethnography_exempt(collection_name="laclaugpt_scraper_url_collection")


def test_ethnography_exempt_manual_record():
    record = {"source_recording": "rec_001.mp4", "allas_filename": "obj", "video_id": "1"}
    assert is_ethnography_exempt(record=record)
    raw = {"itemStruct": {"id": "1"}, "source_recording": "rec"}
    assert not is_ethnography_exempt(record=raw)


# --------------------------------------------------------------------------- #
# Multimedia download workflow -> Allas
# --------------------------------------------------------------------------- #
def test_pending_media_query_only_attachment_not_yet_downloaded():
    query = pending_media_query()
    assert query["source_multimodal_url"] == {"$type": "string", "$ne": ""}
    assert query["source_multimodal_downloaded"] == {"$ne": True}


def test_media_download_success_marks_verified_upload():
    coll = FakeCollection()
    payload = make_tiktok_payload()
    payload["source_url"] = "https://www.tiktok.com/@x/photo/7712212817457188118-2"
    upsert_source_record(coll, normalise_source_record(payload, project_id="AI26"))

    calls = []

    def download(url):
        calls.append(("download", url))
        return b"fake-video-bytes"

    def upload(payload_bytes, record):
        calls.append(("upload", payload_bytes, record["source_url"]))
        return f"allas/TikTok/{record['source_url'].split('/')[-1]}.mp4"

    ok, failed = process_pending_media(coll, download=download, upload_to_allas=upload)
    assert (ok, failed) == (1, 0)
    doc = coll.docs[payload["source_url"]]
    assert doc["source_multimodal_downloaded"] is True
    assert doc["source_multimodal_allas"].endswith(".mp4")


def test_media_download_failure_keeps_record_retryable():
    coll = FakeCollection()
    payload = make_tiktok_payload()
    payload["source_url"] = "https://www.tiktok.com/@x/photo/7712212817457188118-3"
    upsert_source_record(coll, normalise_source_record(payload, project_id="AI26"))

    def download(url):
        raise RuntimeError("network down")

    def upload(payload_bytes, record):
        raise AssertionError("upload must not run after download failure")

    ok, failed = process_pending_media(coll, download=download, upload_to_allas=upload)
    assert (ok, failed) == (0, 1)
    doc = coll.docs[payload["source_url"]]
    assert doc["source_multimodal_downloaded"] is False
    assert doc.get("source_multimodal_allas") is None


def test_media_download_empty_payload_is_failure():
    coll = FakeCollection()
    payload = make_tiktok_payload()
    payload["source_url"] = "https://www.tiktok.com/@x/photo/7712212817457188118-4"
    upsert_source_record(coll, normalise_source_record(payload, project_id="AI26"))

    def download(url):
        return b""

    def upload(payload_bytes, record):
        raise AssertionError("upload must not run for empty download")

    ok, failed = process_pending_media(coll, download=download, upload_to_allas=upload)
    assert (ok, failed) == (0, 1)
    assert coll.docs[payload["source_url"]]["source_multimodal_downloaded"] is False


def test_media_download_skips_records_without_attachment():
    coll = FakeCollection()
    raw = {"source_url": "https://example.org/text-only", "itemStruct": {"id": "1"}}
    upsert_source_record(coll, normalise_source_record(raw, project_id="AI26"))

    def download(url):
        raise AssertionError("no attachment should be downloaded")

    def upload(payload_bytes, record):
        raise AssertionError("no upload without an attachment")

    ok, failed = process_pending_media(coll, download=download, upload_to_allas=upload)
    assert (ok, failed) == (0, 0)


# --------------------------------------------------------------------------- #
# Aliases and clock
# --------------------------------------------------------------------------- #
def test_normalize_alias_is_same_function():
    assert normalize_source_record is normalise_source_record


def test_utc_now_is_timezone_aware():
    now = utc_now()
    offset = now.utcoffset()
    assert offset is not None
    assert offset.total_seconds() == 0.0