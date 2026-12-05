"""Storage backends for the Multimodal Social Semiotics module (issue #436).

One small layer, three storage options, in a deliberate order:

- **MongoDB (default).** Distributed MongoDB is the canonical research database.
  Connection string from ``LACLAUGPT_MONGODB_URI`` (falling back to the local
  default). One collection per step: ``social_semiotics_<step>``.
- **SQLite (backup + fallback).** Always written as a local backup, and used as
  the primary store automatically when MongoDB is unavailable. One table per
  step; a JSON payload column keeps structured results readable.
- **CSV (import/export + intermediate).** Flat files under the output
  directory so a human researcher can open them in Excel/pandas; also the
  import format for feeding one step's results into the next during testing
  and debugging.

Nothing here invents an input schema: payloads are the steps' own result
dictionaries. Secrets are never logged; the MongoDB URI is only ever read from
the environment.
"""

from __future__ import annotations

import csv
import json
import logging
import os
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

LOG = logging.getLogger("social_semiotics.storage")

DEFAULT_MONGO_URI = "mongodb://127.0.0.1:27017/?replicaSet=rs0"
DEFAULT_MONGO_DB = "laclaugpt"
DEFAULT_OUT_DIR = Path("social_semiotics/out")
DEFAULT_SQLITE = Path("social_semiotics/social_semiotics.sqlite3")


def mongo_uri() -> str:
    return os.getenv("LACLAUGPT_MONGODB_URI") or DEFAULT_MONGO_URI


def mongo_db_name() -> str:
    return os.getenv("LACLAUGPT_MONGODB_DB") or DEFAULT_MONGO_DB


def out_dir() -> Path:
    return Path(os.getenv("LACLAUGPT_SOCIAL_SEMIOTICS_OUT") or DEFAULT_OUT_DIR)


def sqlite_path() -> Path:
    return Path(os.getenv("LACLAUGPT_SOCIAL_SEMIOTICS_SQLITE") or DEFAULT_SQLITE)


def storage_mode() -> str:
    """``mongo`` (default), ``sqlite`` (forced), or ``none`` (CSV only)."""
    return (os.getenv("LACLAUGPT_SOCIAL_SEMIOTICS_STORAGE") or "mongo").strip().lower()


# --------------------------------------------------------------------------
# MongoDB


class MongoStore:
    """Canonical distributed MongoDB store. Raises on connection failure."""

    def __init__(self, uri: str | None = None, db_name: str | None = None) -> None:
        from pymongo import MongoClient  # imported here so SQLite-only use never needs it

        self.uri = uri or mongo_uri()
        self.client = MongoClient(self.uri, serverSelectionTimeoutMS=3000)
        # Fail fast: the caller falls back to SQLite when this raises.
        self.client.admin.command("ping")
        self.db = self.client[db_name or mongo_db_name()]

    def save(self, step: str, source_id: str, payload: dict[str, Any], readable: str | None) -> None:
        from datetime import datetime, timezone

        doc = {
            "step": step,
            "source_id": source_id,
            "updated_at": datetime.now(timezone.utc),
            "payload": payload,
            "readable": readable,
        }
        self.db[f"social_semiotics_{step}"].replace_one(
            {"source_id": source_id}, doc, upsert=True
        )

    def load(self, step: str, source_id: str) -> dict[str, Any] | None:
        doc = self.db[f"social_semiotics_{step}"].find_one({"source_id": source_id})
        return (doc or {}).get("payload")

    def close(self) -> None:
        self.client.close()


# --------------------------------------------------------------------------
# SQLite


class SqliteStore:
    """Local backup store; also the automatic fallback when MongoDB is down."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path or sqlite_path())
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path))
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS step_results (
                step TEXT NOT NULL,
                source_id TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                readable TEXT,
                PRIMARY KEY (step, source_id)
            )
            """
        )
        self.conn.commit()

    def save(self, step: str, source_id: str, payload: dict[str, Any], readable: str | None) -> None:
        from datetime import datetime, timezone

        self.conn.execute(
            "INSERT OR REPLACE INTO step_results (step, source_id, updated_at, payload_json, readable)"
            " VALUES (?, ?, ?, ?, ?)",
            (step, source_id, datetime.now(timezone.utc).isoformat(),
             json.dumps(payload, ensure_ascii=False), readable),
        )
        self.conn.commit()

    def load(self, step: str, source_id: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT payload_json FROM step_results WHERE step = ? AND source_id = ?",
            (step, source_id),
        ).fetchone()
        return json.loads(row[0]) if row else None

    def close(self) -> None:
        self.conn.close()


# --------------------------------------------------------------------------
# CSV import / export


def export_csv(step: str, rows: Iterable[dict[str, Any]], directory: Path | None = None) -> Path:
    """Write one step's result rows to ``<out>/step_<n>_results.csv``.

    Columns are the union of the rows' keys in first-seen order, so the file
    stays readable and stable across runs. Nested values are JSON-encoded.
    """
    target_dir = Path(directory or out_dir())
    target_dir.mkdir(parents=True, exist_ok=True)
    path = target_dir / f"step_{step}_results.csv"
    rows = list(rows)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames or ["source_id"])
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: json.dumps(value, ensure_ascii=False)
                if isinstance(value, (dict, list)) else value
                for key, value in row.items()
            })
    LOG.info("exported %d rows to %s", len(rows), path)
    return path


def import_csv(path: Path) -> list[dict[str, Any]]:
    """Read a step-results CSV back into rows (JSON columns decoded)."""
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return [
            {key: _maybe_json(value) for key, value in row.items()}
            for row in csv.DictReader(handle)
        ]


def _maybe_json(value: str) -> Any:
    if isinstance(value, str) and value[:1] in "[{":
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    return value


# --------------------------------------------------------------------------
# Combined writer


@dataclass
class StepResultWriter:
    """Writes every step result to all configured stores.

    MongoDB is attempted first (default). If it is unavailable, the writer logs
    once and continues with SQLite only — the pipeline must not stop because a
    database is down. SQLite is always written as a local backup, and a CSV
    export is maintained alongside so the results are human-readable.
    """

    step: str
    _mongo: MongoStore | None = None
    _sqlite: SqliteStore | None = None
    _mongo_failed: bool = False
    _rows: list[dict[str, Any]] | None = None

    def __post_init__(self) -> None:
        mode = storage_mode()
        self._rows = []
        if mode == "none":
            LOG.warning("storage mode 'none': only CSV output, no MongoDB/SQLite")
            return
        if mode != "sqlite":
            try:
                self._mongo = MongoStore()
                LOG.info("MongoDB store ready (%s)", mongo_db_name())
            except Exception as exc:  # noqa: BLE001 - fallback is the point
                self._mongo_failed = True
                LOG.warning("MongoDB unavailable (%s) — using SQLite fallback", exc)
        if mode == "sqlite" or self._mongo_failed:
            self._sqlite = SqliteStore()
            LOG.info("SQLite store ready (%s)", self._sqlite.path)
        else:
            # Backup even when MongoDB works: cheap insurance for a researcher.
            self._sqlite = SqliteStore()

    def save(self, source_id: str, payload: dict[str, Any], readable: str | None = None,
             csv_row: dict[str, Any] | None = None) -> None:
        if self._mongo is not None:
            try:
                self._mongo.save(self.step, source_id, payload, readable)
            except Exception as exc:  # noqa: BLE001 - degrade, never crash
                LOG.warning("MongoDB write failed (%s) — continuing with SQLite", exc)
        if self._sqlite is not None:
            self._sqlite.save(self.step, source_id, payload, readable)
        if self._rows is not None:
            row = {"source_id": source_id}
            # The human-readable CSV carries the payload's scalar fields plus
            # the caller's explicit csv_row projection (caller wins on conflicts).
            row.update({k: v for k, v in payload.items()
                        if not isinstance(v, (dict, list))})
            row.update(csv_row or {})
            self._rows.append(row)

    def finish(self) -> Path | None:
        """Export accumulated rows to CSV and close stores."""
        path = None
        if self._rows is not None and self._rows:
            path = export_csv(self.step, self._rows)
        if self._mongo is not None:
            self._mongo.close()
        if self._sqlite is not None:
            self._sqlite.close()
        return path


def save_step_result(step: str, source_id: str, payload: dict[str, Any],
                     readable: str | None = None, csv_row: dict[str, Any] | None = None,
                     enabled: bool = True) -> Path | None:
    """One-call convenience: write a single result to MongoDB/SQLite + CSV export.

    Used by steps 2–5 so each step's intermediate result is checkable by a
    human without wiring the writer into every function. Returns the CSV path.
    """
    if not enabled:
        return None
    writer = StepResultWriter(step=step)
    writer.save(source_id, payload, readable, csv_row)
    return writer.finish()