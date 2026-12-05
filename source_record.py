"""Universal minimal MongoDB source-record contract (issue #438).

This module defines the single storage-level source-record contract shared
across the LaclauGPT family (Collection, multimodal analysis, discourse
analysis and visualization). It is a *storage* contract: it does not decide
the standalone module's input/API format (issue #436) and it does not change
any analysis step.

Guarantees:

- Every source record carries the same 17 keys (values may be null).
- ``source_url`` is the unique, stable identity: nonempty, never an expiring
  media URL, indexed uniquely per source collection.
- Ingestion is idempotent: re-inserting the same source does not duplicate
  the record, never overwrites ``source_added_date``, never replaces a
  researcher note with null, and never erases analysis outputs.
- Analysis steps append fields additively (``patch_analysis_fields``).
- Prompt selection happens by project ID only; no RAG, codebooks or
  ontology cleaning enters the core analysis modules through this module.

EP24 digital-ethnography screen recordings are an explicit exception (see
the issue). They were collected manually without platform metadata, so the
mandatory-field contract is not force-applied to them, and missing metadata
is never invented or backfilled just to satisfy the contract.

This module is deliberately simple, readable and dependency-free at import
time. Real MongoDB access is optional and lazy, so CSV-only workflows stay
usable and CI runs on fake collections.
"""
from __future__ import annotations

import copy
import logging
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from typing import Any

LOG = logging.getLogger("source_record")

# --------------------------------------------------------------------------- #
# The 17 mandatory source-record keys
# --------------------------------------------------------------------------- #
#: Every source record must carry all of these keys; values may be null
#: except for the explicit defaults documented in
#: docs/SOURCE_RECORD_CONTRACT.md.
SOURCE_RECORD_FIELDS: tuple[str, ...] = (
    "source_url",                      # unique, stable identity (nonempty)
    "source_project",                  # e.g. EP24, AI26, FI27 (uppercase)
    "source_id",                       # source-native id, kept as a string
    "source_type",                     # web | rss | arxiv | tiktok | ...
    "source_title",                    # page/post title (nullable)
    "source_text",                     # main source text
    "source_date",                     # publication date (UTC) or insertion date
    "source_multimodal_url",           # source download URL (may expire)
    "source_multimodal_allas",         # Allas object path after verified upload
    "source_multimodal_downloaded",    # bool; null when no attachment exists
    "source_author_name",              # display name
    "source_author_username",          # platform handle
    "source_author_description",       # profile description
    "source_json",                     # complete original source JSON (nested)
    "source_added_date",               # first-insert UTC timestamp (never changed)
    "source_updated_date",             # latest-update UTC timestamp
    "source_researcher_note",          # human note, preserved across updates
)

#: Keys that must never be overwritten from null on an idempotent update.
_IMMUTABLE_ON_REINSERT = ("source_added_date",)
#: Keys that are preserved with their existing non-null value when the
#: incoming record does not provide a new value.
_PRESERVED_ON_REINSERT = ("source_researcher_note",)


def utc_now() -> datetime:
    """Timezone-aware UTC now, the timestamp convention for this contract."""
    return datetime.now(timezone.utc)


def _to_utc(value: Any) -> datetime | str | None:
    """Convert a source timestamp into timezone-aware UTC when possible.

    Accepts Unix seconds (int/float or numeric string), ISO 8601 strings and
    datetime objects. Anything unrecognised is returned unchanged so raw
    source representations are never destroyed; the original is always kept
    inside ``source_json``.
    """
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return datetime.fromtimestamp(value, tz=timezone.utc)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            number = float(text)
        except ValueError:
            number = None
        if number is not None and text.replace(".", "", 1).replace("-", "", 1).isdigit():
            return datetime.fromtimestamp(number, tz=timezone.utc)
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
            return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
        except ValueError:
            # Preserve the original representation; it stays available in
            # ``source_json`` as well.
            return str(value)
    return str(value)


def _get_path(document: Mapping[str, Any], dotted_path: str) -> Any:
    """Resolve a dotted path such as ``itemStruct.author.nickname``."""
    current: Any = document
    for part in dotted_path.split("."):
        if not isinstance(current, Mapping) or part not in current:
            return None
        current = current[part]
    return current


#: Default extraction paths, in fallback order, from a complete raw source
#: payload (nested platform JSON or legacy flat dict) to contract fields.
#: Platform-specific canonicalizers (issue #438) may supply richer mappings;
#: these defaults follow the TikTok example in the issue.
DEFAULT_SOURCE_MAPPING: dict[str, tuple[str, ...]] = {
    "source_id": ("itemStruct.id", "id", "post_id", "video_id", "document_id"),
    "source_text": ("itemStruct.desc", "desc", "description", "caption", "text"),
    "source_date": ("itemStruct.createTime", "createTime", "published_at", "created_at", "date"),
    "source_multimodal_url": (
        "itemStruct.video.downloadAddr",
        "video.downloadAddr",
        "downloadAddr",
        "media_url",
        "source_multimodal",
    ),
    "source_title": ("itemStruct.title", "title", "headline"),
    "source_author_name": ("itemStruct.author.nickname", "author.nickname", "author_name", "author"),
    "source_author_username": (
        "itemStruct.author.uniqueId",
        "author.uniqueId",
        "author_username",
        "username",
        "handle",
        "uniqueId",
    ),
    "source_author_description": (
        "itemStruct.author.signature",
        "author.signature",
        "author_description",
        "signature",
    ),
}

#: MongoDB unique index used on ``source_url``. The partial filter enforces
#: nonempty uniqueness: records without a string URL are not indexed, which
#: is required by the EP24 ethnography exemption.
SOURCE_URL_INDEX: dict[str, Any] = {
    "name": "source_url_unique_nonempty",
    "key": [("source_url", 1)],
    "unique": True,
    "partialFilterExpression": {"source_url": {"$type": "string", "$ne": ""}},
}


def source_record_validator() -> dict[str, Any]:
    """Return a MongoDB ``$jsonSchema`` validator for source collections.

    The validator enforces key presence and appropriate nullable types for
    the 17 mandatory keys, while ``additionalProperties: true`` keeps the
    contract extensible for analysis outputs and extra source fields. This
    satisfies the issue's "key presence, nullable types, allowing additional
    fields" requirement. Apply it only to non-exempt collections.
    """
    properties = {}
    for field in SOURCE_RECORD_FIELDS:
        if field == "source_url":
            properties[field] = {"bsonType": "string", "minLength": 1}
            continue
        if field == "source_multimodal_downloaded":
            properties[field] = {"bsonType": ["bool", "null"]}
            continue
        if field in ("source_project", "source_type"):
            properties[field] = {"bsonType": "string"}
            continue
        if field in ("source_json",):
            properties[field] = {"bsonType": ["object", "null"]}
            continue
        properties[field] = {"bsonType": ["string", "null"]}
    return {
        "$jsonSchema": {
            "bsonType": "object",
            "required": list(SOURCE_RECORD_FIELDS),
            "properties": properties,
            "additionalProperties": True,
        }
    }


def ensure_source_record_index(collection: Any) -> str:
    """Create the nonempty-unique ``source_url`` index and return its name.

    ``collection`` is any pymongo-like object exposing ``create_index``;
    callers on non-Mongo fakes may skip the call safely.
    """
    create_index = getattr(collection, "create_index", None)
    if create_index is None:
        LOG.warning("source_record: collection has no create_index; index skipped")
        return str(SOURCE_URL_INDEX["name"])
    kwargs = dict(SOURCE_URL_INDEX)
    key = kwargs.pop("key")
    name = kwargs.pop("name")
    kwargs["name"] = name
    create_index(key, **kwargs)
    return name


def duplicate_source_urls(collection: Any, limit: int = 10) -> list[tuple[str, int]]:
    """Server-side duplicate audit for ``source_url`` before index enforcement.

    Runs a ``$group`` aggregation and returns [(source_url, count)] for
    groups with more than one member, highest count first. Used to satisfy
    the issue's "audit duplicates before claiming global uniqueness".
    """
    aggregate = getattr(collection, "aggregate", None)
    if aggregate is None:
        return []
    pipeline = [
        {"$match": {"source_url": {"$type": "string", "$ne": ""}}},
        {"$group": {"_id": "$source_url", "n": {"$sum": 1}}},
        {"$match": {"n": {"$gt": 1}}},
        {"$sort": {"n": -1}},
        {"$limit": limit},
    ]
    return [(str(item["_id"]), int(item["n"])) for item in aggregate(pipeline)]


def normalise_source_record(
    raw: Mapping[str, Any],
    *,
    project_id: str,
    mapping: Mapping[str, tuple[str, ...]] | None = None,
    defaults: Mapping[str, Any] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Build a contract-compliant source record from a complete raw payload.

    Arguments:
        raw: the complete original source payload/JSON (kept in full inside
            ``source_json``; nothing is reduced).
        project_id: the current project id, e.g. EP24, AI26 or FI27.
        mapping: optional path mapping (field -> candidate dotted paths).
        defaults: optional explicit values that win over extraction.
        now: injected clock for deterministic tests.

    Missing values become ``None`` (never invented facts). When a multimodal
    URL exists, ``source_multimodal_downloaded`` defaults to False (needs
    downloading); with no attachment it stays None (not applicable). Raise
    ``ValueError`` when the record has a nonempty URL requirement (missing
    URL is allowed only for exempt ethnography records; see
    :func:`is_ethnography_exempt`).
    """
    source = copy.deepcopy(dict(raw))
    paths = dict(DEFAULT_SOURCE_MAPPING)
    if mapping:
        paths.update(mapping)
    overrides = dict(defaults or {})
    record: dict[str, Any] = {}
    for field in SOURCE_RECORD_FIELDS:
        if field == "source_url":
            value = overrides.get(field) or _get_path(source, "source_url") or _get_path(source, "url")
        elif field == "source_project":
            value = overrides.get(field, project_id)
        elif field == "source_json":
            value = source
        else:
            value = overrides.get(field)
            if value is None:
                for candidate in paths.get(field, ()):
                    value = _get_path(source, candidate)
                    if value not in (None, ""):
                        break
        record[field] = value

    timestamp = now or utc_now()
    record["source_added_date"] = record.get("source_added_date") or timestamp
    record["source_updated_date"] = record.get("source_updated_date") or timestamp

    record["source_url"] = record.get("source_url") if record.get("source_url") not in (None, "") else None
    record["source_date"] = _to_utc(record.get("source_date")) or timestamp

    if record.get("source_id") is not None and not isinstance(record["source_id"], str):
        # The contract requires string source ids: large numeric-looking ids
        # must not be coerced to numbers.
        record["source_id"] = str(record["source_id"])

    if record.get("source_multimodal_url") not in (None, ""):
        if record.get("source_multimodal_downloaded") is None:
            record["source_multimodal_downloaded"] = False
    else:
        record["source_multimodal_url"] = None
        record["source_multimodal_downloaded"] = None

    if not record.get("source_url"):
        raise ValueError(
            "source_url is required and must be nonempty; exempt ethnography "
            "records must be handled with is_ethnography_exempt() before "
            "normalisation"
        )
    return record


# Kept as an alias for spellings that prefer British English; both names are
# part of the public surface.
normalize_source_record = normalise_source_record


def upsert_source_record(collection: Any, record: Mapping[str, Any]) -> str:
    """Idempotently insert or update one source record keyed by source_url.

    Behaviour on update (the additive/immutability guarantees of #438):
    - ``source_added_date`` is set only on insert and never changed;
    - a researcher note is replaced only when the incoming record carries a
      new nonempty value;
    - all original source fields are refreshed with the incoming values;
    - analysis outputs are untouched (they are outside the 17 keys and are
      only ever added via :func:`patch_analysis_fields`);
    - ``source_updated_date`` is always refreshed.
    """
    url = str(record["source_url"])
    now = utc_now()
    set_fields: dict[str, Any] = {}
    set_on_insert: dict[str, Any] = {}
    for field in SOURCE_RECORD_FIELDS:
        if field == "source_url":
            continue
        value = record.get(field)
        if field in _IMMUTABLE_ON_REINSERT:
            if value is None:
                value = now
            set_on_insert[field] = value
            continue
        if field in _PRESERVED_ON_REINSERT and value in (None, ""):
            set_on_insert[field] = None  # only meaningful on insert
            continue
        set_fields[field] = value
    set_on_insert["source_added_date"] = now
    set_fields["source_updated_date"] = now

    update = getattr(collection, "update_one", None)
    if update is not None:
        update(
            {"source_url": url},
            {"$set": set_fields, "$setOnInsert": set_on_insert},
            upsert=True,
        )
        return "updated"

    # Fallback for minimal fakes: replace semantics on the merged record.
    replace_one = getattr(collection, "replace_one", None)
    if replace_one is None:
        return "updated"
    existing = None
    find_one = getattr(collection, "find_one", None)
    if find_one is not None:
        existing = find_one({"source_url": url})
    merged = dict(record)
    merged["source_url"] = url
    merged["source_added_date"] = (existing or {}).get("source_added_date", now)
    if (existing or {}).get("source_researcher_note") and not record.get("source_researcher_note"):
        merged["source_researcher_note"] = existing["source_researcher_note"]
    merged["source_updated_date"] = now
    replace_one({"source_url": url}, merged, upsert=True)
    return "updated"


def patch_analysis_fields(collection: Any, source_url: str, fields: Mapping[str, Any]) -> int:
    """Additively patch analysis output fields onto an existing source record.

    Only the named ``fields`` are written (``$set``); every other source and
    analysis field is preserved. Returns the number of matching records.
    """
    update = getattr(collection, "update_one", None)
    if update is not None:
        result = update({"source_url": source_url}, {"$set": dict(fields)})
        return int(getattr(result, "matched_count", 1) or 0)
    existing = collection.find_one({"source_url": source_url}) if getattr(collection, "find_one", None) else None
    if existing is None:
        return 0
    merged = dict(existing)
    merged.update(dict(fields))
    collection.replace_one({"source_url": source_url}, merged)
    return 1


def prompt_key_for_project(project_id: str) -> str:
    """Deterministic project-ID -> prompt-selection key.

    This is the only prompt-selection coupling allowed at the storage layer:
    analysis modules select their system prompts from this key. No RAG,
    codebooks or ontology cleaning are introduced here (issue #438 checklist).
    """
    return str(project_id or "default").strip().lower().replace(" ", "_").replace("-", "_")


# --------------------------------------------------------------------------- #
# EP24 digital-ethnography exemption
# --------------------------------------------------------------------------- #
#: Collection-name markers identifying manual digital-ethnography stores that
#: must not be forced through the mandatory source-record contract.
ETHNOGRAPHY_COLLECTION_MARKERS: tuple[str, ...] = (
    "ep2024",
    "ep24_",
    "ep24dataframe",
    "spectacle",
)


def is_ethnography_exempt(collection_name: str | None = None, record: Mapping[str, Any] | None = None) -> bool:
    """Whether a record/collection is an exempt digital-ethnography source.

    EP24 and similar manual screen-recording collections are exempt from the
    mandatory source-record fields, the collection requirements and backfill
    (issue #438 exception). This predicate keeps the contract from being
    force-applied to them; it never invents or backfills missing metadata.
    """
    if collection_name:
        name = collection_name.lower()
        if any(marker in name for marker in ETHNOGRAPHY_COLLECTION_MARKERS):
            return True
        if name.startswith("laclaugpt_ep") and "reprocess" in name:
            return True
    if record:
        keys = set(record)
        if "source_recording" in keys or "allas_filename" in keys or "account_type" in keys:
            if not (keys & {"source_json", "raw_capture", "itemStruct"}):
                return True
    return False


# --------------------------------------------------------------------------- #
# Near-immediate multimedia download to CSC Allas (issue #438)
# --------------------------------------------------------------------------- #
def pending_media_query() -> dict[str, Any]:
    """Mongo query for records whose attachment still needs downloading.

    Attachment present (``source_multimodal_url`` nonempty) and not yet
    verified-uploaded: ``source_multimodal_downloaded != true``. Records with
    no attachment (null) never enter this query.
    """
    return {
        "source_multimodal_url": {"$type": "string", "$ne": ""},
        "source_multimodal_downloaded": {"$ne": True},
    }


def process_pending_media(
    collection: Any,
    *,
    download: Callable[[str], bytes],
    upload_to_allas: Callable[[bytes, Mapping[str, Any]], str],
    limit: int = 50,
) -> tuple[int, int]:
    """Download pending media and mark records only after verified success.

    For every pending record: fetch bytes, verify nonempty, upload to Allas
    (callable returns the Allas object path), then set
    ``source_multimodal_allas`` and ``source_multimodal_downloaded=true``.
    Failures (network errors, expired URLs, empty downloads) leave the record
    retryable: the flag is never set to true and no partial state is written.
    Returns (succeeded, failed).
    """
    find = getattr(collection, "find", None)
    if find is None:
        return (0, 0)
    succeeded = 0
    failed = 0
    for record in find(pending_media_query()).limit(limit):
        url = str(record.get("source_multimodal_url") or "")
        try:
            payload = download(url)
            if not payload:
                raise RuntimeError(f"empty download for {url}")
            allas_path = upload_to_allas(payload, record)
            patch_analysis_fields(
                collection,
                str(record["source_url"]),
                {
                    "source_multimodal_allas": allas_path,
                    "source_multimodal_downloaded": True,
                },
            )
            succeeded += 1
            LOG.info("source_record: media uploaded from %s -> %s", url, allas_path)
        except Exception as exc:  # noqa: BLE001 - every failure must stay retryable
            failed += 1
            LOG.warning(
                "source_record: media download/upload failed url=%s: %s; record remains retryable",
                url, exc,
            )
    return succeeded, failed