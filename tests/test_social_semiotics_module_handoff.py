"""Tests for the module-level MongoDB naming, processing state and handoff (issue #436).

Uses an in-memory fake collection so CI never needs a live mongod. The
contract under test comes from the issue body: module collection naming
(``laclaugpt_<project>_<source_type>_<module>`` per #438), the three
module-local processing fields initialised on entry, and safe idempotent
handoffs between modules.
"""

from __future__ import annotations

import pytest

from social_semiotics import storage


class FakeCollection:
    """Minimal pymongo-compatible in-memory collection for the handoff tests."""

    def __init__(self) -> None:
        self.docs: dict[tuple, dict] = {}

    def _key_tuple(self, filter_dict: dict) -> tuple:
        return (filter_dict.get("source_url"), filter_dict.get("record_id"))

    def find_one(self, filter_dict: dict) -> dict | None:
        return self.docs.get(self._key_tuple(filter_dict))

    def replace_one(self, filter_dict: dict, doc: dict, upsert: bool = False):
        key = self._key_tuple(filter_dict)
        if upsert or key in self.docs:
            self.docs[key] = doc
            return type("R", (), {"modified_count": 1, "upserted_id": None})()
        return type("R", (), {"modified_count": 0, "upserted_id": None})()

    def update_one(self, filter_dict: dict, update: dict):
        key = self._key_tuple(filter_dict)
        existing = self.docs.get(key)
        if existing is None:
            return type("R", (), {"modified_count": 0, "upserted_id": None})()
        for field, value in update["$set"].items():
            existing[field] = value
        return type("R", (), {"modified_count": 1, "upserted_id": None})()

    def find(self, query: dict | None = None):
        query = query or {}
        matched = [doc for doc in self.docs.values()
                   if all(doc.get(key) == value for key, value in query.items())]
        return _Cursor(matched)


class _Cursor:
    def __init__(self, docs: list[dict]) -> None:
        self._docs = docs

    def limit(self, n: int):
        return _Cursor(self._docs[:n])

    def __iter__(self):
        return iter(self._docs)


def _record(**overrides) -> dict:
    record = {
        "source_project": "EP24",
        "source_url": "https://example.org/post/1",
        "source_text": "synthetic text",
        "source_researcher_note": "synthetic note",
    }
    record.update(overrides)
    return record


def _doc(collection: FakeCollection, key: dict) -> dict:
    doc = collection.find_one(key)
    assert doc is not None, key
    return doc


# --- naming (issue #436 body, superseded by #438) ---


def test_module_collection_name_lowercases_project_and_source_type():
    assert storage.module_collection_name("EP24", "TikTok") == "laclaugpt_ep24_tiktok_data_analysis"
    assert storage.module_collection_name("FI27", "rss", module="data_collection") == \
        "laclaugpt_fi27_rss_data_collection"


def test_module_collection_name_uses_neutral_label_for_metadata_free_ethnography():
    # EP24 exception: no platform metadata, so a documented neutral label is used.
    assert storage.module_collection_name("EP24") == "laclaugpt_ep24_ethnography_data_analysis"
    assert storage.module_collection_name("EP24", None, module="data_visualization") == \
        "laclaugpt_ep24_ethnography_data_visualization"


def test_module_collection_name_requires_project_id():
    with pytest.raises(ValueError):
        storage.module_collection_name("")


# --- processing state initialisation ---


def test_upsert_initialises_processing_state_on_first_entry():
    store = storage.ModuleStore(FakeCollection())
    store.upsert(_record())

    doc = _doc(store.collection, {"source_url": "https://example.org/post/1"})
    assert doc["source_processing_status"] == "new"
    assert doc["source_processing_ready"] is False
    assert doc["source_processing_exported"] is False


def test_upsert_keeps_processing_state_on_reentry():
    collection = FakeCollection()
    store = storage.ModuleStore(collection)
    key = store.upsert(_record())
    store.mark_ready(key)
    store.mark_exported(key)

    # Re-importing the same record must not reset module-local progress.
    store.upsert(_record(source_text="updated text"))

    doc = _doc(collection, {"source_url": "https://example.org/post/1"})
    assert doc["source_text"] == "updated text"
    assert doc["source_processing_status"] == "ready"
    assert doc["source_processing_ready"] is True
    assert doc["source_processing_exported"] is True


def test_upsert_accumulates_analysis_results():
    collection = FakeCollection()
    store = storage.ModuleStore(collection)
    store.upsert(_record(), analysis={"step_1": {"transcript": "hello"}})
    store.upsert(_record(), analysis={"step_2": {"chars": 5}})

    doc = _doc(collection, {"source_url": "https://example.org/post/1"})
    assert doc["analysis_results"]["step_1"] == {"transcript": "hello"}
    assert doc["analysis_results"]["step_2"] == {"chars": 5}


def test_ep24_record_without_url_uses_stable_local_identity():
    collection = FakeCollection()
    store = storage.ModuleStore(collection)
    key = store.upsert(_record(source_url=None, record_id="fi-0001"))
    assert key == {"record_id": "fi-0001"}

    doc = _doc(collection, {"record_id": "fi-0001"})
    assert doc["source_processing_status"] == "new"


def test_record_without_stable_identity_raises():
    store = storage.ModuleStore(FakeCollection())
    with pytest.raises(ValueError):
        store.upsert({"source_text": "no identity at all"})


# --- state transitions ---


def test_set_status_and_mark_ready():
    collection = FakeCollection()
    store = storage.ModuleStore(collection)
    key = store.upsert(_record())
    store.set_status(key, "preprocessed")
    store.mark_ready(key)

    doc = _doc(collection, key)
    assert doc["source_processing_status"] == "ready"
    assert doc["source_processing_ready"] is True
    assert doc["source_processing_exported"] is False


# --- handoff ---


def test_handoff_moves_only_ready_not_exported_records():
    source = storage.ModuleStore(FakeCollection())
    dest = storage.ModuleStore(FakeCollection())

    ready_key = source.upsert(_record(source_url="https://example.org/post/1"))
    source.mark_ready(ready_key)
    source.upsert(_record(source_url="https://example.org/post/2"))          # not ready
    source.upsert(_record(source_url="https://example.org/post/3"))          # not ready
    source.mark_ready({"source_url": "https://example.org/post/3"})
    source.mark_exported({"source_url": "https://example.org/post/3"})       # already exported

    transferred, failed = storage.handoff_ready_records(source, dest)

    assert (transferred, failed) == (1, 0)
    assert dest.collection.find_one({"source_url": "https://example.org/post/1"}) is not None
    # The exported record must not move again; the unready record must not move.
    assert dest.collection.find_one({"source_url": "https://example.org/post/2"}) is None
    assert dest.collection.find_one({"source_url": "https://example.org/post/3"}) is None


def test_handoff_marks_source_exported_only_after_destination_write():
    source = storage.ModuleStore(FakeCollection())
    dest = storage.ModuleStore(FakeCollection())

    key = source.upsert(_record())
    source.mark_ready(key)

    transferred, failed = storage.handoff_ready_records(source, dest)

    assert (transferred, failed) == (1, 0)
    doc = _doc(source.collection, key)
    assert doc["source_processing_exported"] is True
    assert doc["source_processing_ready"] is True  # retained source module status


def test_handoff_failure_keeps_source_unexported_and_is_retryable():
    source = storage.ModuleStore(FakeCollection())

    class BrokenDest:
        def __init__(self):
            self.calls = 0

        def upsert(self, record, analysis=None):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("destination down")

    key = source.upsert(_record())
    source.mark_ready(key)

    transferred, failed = storage.handoff_ready_records(source, BrokenDest())
    assert (transferred, failed) == (0, 1)
    doc = _doc(source.collection, key)
    assert doc["source_processing_exported"] is False  # never lied about exporting
    # Still appears in the ready query, so a retry can pick it up again.


def test_handoff_retry_never_resets_destination_progress():
    source = storage.ModuleStore(FakeCollection())
    dest_collection = FakeCollection()
    dest = storage.ModuleStore(dest_collection)

    key = source.upsert(_record())
    source.mark_ready(key)

    # First transfer succeeds.
    storage.handoff_ready_records(source, dest)

    # Destination does its own processing and advances its own state; retrying
    # the source (e.g. after a crash before the export marker) must not reset it.
    dest_doc = _doc(dest_collection, key)
    dest_doc["source_processing_status"] = "summarized"
    dest_doc["source_processing_ready"] = True

    storage.handoff_ready_records(source, dest)

    again = _doc(dest_collection, key)
    assert again["source_processing_status"] == "summarized"
    assert again["source_processing_ready"] is True
    assert again["source_processing_exported"] is False


def test_handoff_preserves_accumulated_analysis():
    source = storage.ModuleStore(FakeCollection())
    dest = storage.ModuleStore(FakeCollection())
    key = source.upsert(_record(), analysis={"step_1": {"ok": True}})
    source.mark_ready(key)

    storage.handoff_ready_records(source, dest)

    doc = _doc(dest.collection, key)
    assert doc["analysis_results"] == {"step_1": {"ok": True}}
    assert doc["source_processing_status"] == "new"  # fresh state in the new module


def test_handoff_limit():
    source = storage.ModuleStore(FakeCollection())
    dest = storage.ModuleStore(FakeCollection())
    for i in range(3):
        key = source.upsert(_record(source_url=f"https://example.org/post/{i}"))
        source.mark_ready(key)

    transferred, failed = storage.handoff_ready_records(source, dest, limit=2)
    assert (transferred, failed) == (2, 0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))