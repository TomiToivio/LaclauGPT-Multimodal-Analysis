"""Tests for the storage layer (issue #436): MongoDB default, SQLite fallback, CSV."""

from __future__ import annotations

import pytest

from social_semiotics import storage


def test_sqlite_roundtrip(tmp_path):
    store = storage.SqliteStore(tmp_path / "results.sqlite3")
    store.save("1", "post-a", {"text": "hello", "n": 3}, readable="# doc")
    store.save("1", "post-b", {"text": "world"}, readable=None)

    assert store.load("1", "post-a") == {"text": "hello", "n": 3}
    assert store.load("1", "post-b") == {"text": "world"}
    assert store.load("1", "missing") is None
    store.close()


def test_sqlite_is_idempotent_per_source(tmp_path):
    store = storage.SqliteStore(tmp_path / "results.sqlite3")
    store.save("2", "same", {"v": 1}, None)
    store.save("2", "same", {"v": 2}, None)
    assert store.load("2", "same") == {"v": 2}
    rows = store.conn.execute("SELECT count(*) FROM step_results").fetchone()[0]
    assert rows == 1
    store.close()


def test_csv_export_and_import_roundtrip(tmp_path):
    rows = [
        {"source_id": "a", "status": "ok", "payload": {"nested": [1, 2]}},
        {"source_id": "b", "status": "error", "error": "boom"},
    ]
    path = storage.export_csv("3", rows, directory=tmp_path)
    assert path.name == "step_3_results.csv"

    back = storage.import_csv(path)
    assert back[0]["source_id"] == "a"
    assert back[0]["payload"] == {"nested": [1, 2]}
    assert back[1]["error"] == "boom"


def test_writer_falls_back_to_sqlite_when_mongo_unavailable(tmp_path, monkeypatch):
    monkeypatch.setenv("LACLAUGPT_SOCIAL_SEMIOTICS_STORAGE", "mongo")
    monkeypatch.setenv("LACLAUGPT_SOCIAL_SEMIOTICS_SQLITE", str(tmp_path / "fallback.sqlite3"))
    monkeypatch.setenv("LACLAUGPT_SOCIAL_SEMIOTICS_OUT", str(tmp_path))

    class BrokenMongo:
        def __init__(self, *args, **kwargs):
            raise ConnectionError("no mongod here")

    monkeypatch.setattr(storage, "MongoStore", BrokenMongo)

    writer = storage.StepResultWriter(step="1")
    assert writer._mongo_failed is True
    writer.save("post", {"ok": True}, readable="doc", csv_row={"status": "ok"})
    csv_path = writer.finish()

    assert csv_path is not None and csv_path.is_file()
    store = storage.SqliteStore(tmp_path / "fallback.sqlite3")
    assert store.load("1", "post") == {"ok": True}
    store.close()


def test_writer_csv_only_mode(tmp_path, monkeypatch):
    monkeypatch.setenv("LACLAUGPT_SOCIAL_SEMIOTICS_STORAGE", "none")
    monkeypatch.setenv("LACLAUGPT_SOCIAL_SEMIOTICS_OUT", str(tmp_path))
    writer = storage.StepResultWriter(step="9")
    writer.save("x", {"a": 1}, csv_row={"status": "ok"})
    path = writer.finish()
    assert path is not None
    assert storage.import_csv(path)[0]["a"] == "1"  # CSV values are strings on read-back


def test_mongo_uri_never_logged(monkeypatch, caplog):
    monkeypatch.setenv("LACLAUGPT_MONGODB_URI", "mongodb://user:secret@example/db")
    with caplog.at_level("DEBUG"):
        assert storage.mongo_uri() == "mongodb://user:secret@example/db"
    assert "secret" not in caplog.text


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

def test_save_step_result_writes_sqlite_and_csv(tmp_path, monkeypatch):
    monkeypatch.setenv("LACLAUGPT_SOCIAL_SEMIOTICS_STORAGE", "sqlite")
    monkeypatch.setenv("LACLAUGPT_SOCIAL_SEMIOTICS_SQLITE", str(tmp_path / "step2.sqlite3"))
    monkeypatch.setenv("LACLAUGPT_SOCIAL_SEMIOTICS_OUT", str(tmp_path))

    path = storage.save_step_result("2", "clip.mp4", {"characters": 12},
                                    readable="doc", csv_row={"status": "ok"})
    assert path is not None and path.is_file()

    store = storage.SqliteStore(tmp_path / "step2.sqlite3")
    assert store.load("2", "clip.mp4") == {"characters": 12}
    store.close()


def test_logging_setup_writes_console_and_file(tmp_path, monkeypatch):
    from social_semiotics.logging_setup import setup_logging

    logger = setup_logging("step_x", "INFO", log_dir=tmp_path)
    logger.info("hello from the pipeline")
    logger.handlers[-1].flush()
    text = (tmp_path / "step_x.log").read_text(encoding="utf-8")
    assert "hello from the pipeline" in text
