"""Read source records at the module boundary; never write to source storage.

CSV screen recordings and flat/nested MongoDB records become the existing v1
handoff. No model calls, media downloads, or changes to processing state.
"""
from __future__ import annotations

import argparse
import csv
import json
import hashlib
import os
from datetime import datetime
from itertools import islice
from pathlib import Path
from urllib.parse import urlsplit


MEDIA_TYPES = {"video", "audio", "image", "pdf"}
SUFFIXES = {".mp4": "video", ".mov": "video", ".webm": "video", ".mkv": "video",
            ".mp3": "audio", ".wav": "audio", ".m4a": "audio", ".ogg": "audio",
            ".png": "image", ".jpg": "image", ".jpeg": "image", ".gif": "image",
            ".webp": "image", ".pdf": "pdf"}


def clean(value):
    """Keep meaningful scalar values and preserve text whitespace/Unicode."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, (str, int, float)):
        text = str(value)
        return text if text.strip() and text.strip().lower() not in {"nan", "nat"} else None
    return None


def first(*values):
    return next((v for value in values if (v := clean(value)) is not None), None)


def selected(**fields):
    return {key: value for key, raw in fields.items() if (value := clean(raw)) is not None}


def attachment(ref, kind=None):
    ref = clean(ref)
    if not ref:
        return None
    kind = (clean(kind) or "").lower()
    if kind.startswith(("image/", "audio/", "video/")):
        kind = kind.split("/")[0]
    if kind == "application/pdf":
        kind = "pdf"
    if kind not in MEDIA_TYPES:
        kind = SUFFIXES.get(Path(urlsplit(ref).path).suffix.lower())
    if kind not in MEDIA_TYPES:
        raise ValueError("unsupported or unknown attachment type; supply known modality")
    return {"type": kind, "ref": ref}


def finish(record, metadata, attachments):
    if metadata:
        record["metadata"] = metadata
    if attachments:
        record["attachments"] = list({(a["type"], a["ref"]): a for a in attachments if a}.values())
    if not record.get("source_text") and not record.get("attachments"):
        raise ValueError("source has neither usable text nor a supported attachment")
    return record


def normalize_ep24(row, *, project="EP24", country=None):
    """Project a legacy recording row, without inventing platform metadata."""
    if clean(row.get("source_project")) and clean(row["source_project"]).casefold() != project.casefold():
        raise ValueError("source project does not match configured project")
    row_country = first(row.get("country"), row.get("scrapedCountry"), country)
    if country and row_country and country.casefold() != row_country.casefold():
        raise ValueError("recording country does not match configured country")
    ref = first(row.get("allas_filename"), row.get("video_filename"), row.get("video_url"), row.get("media_url"))
    identity = first(row.get("video_id"), row.get("videoId"), row.get("new_id"), row.get("video_file"), row.get("allas_filename"), row.get("video_filename"))
    if not identity:
        raise ValueError("recording has no stable existing identifier")
    # JSON array encoding avoids delimiter collisions and preserves provenance.
    local_id = json.dumps([row_country, clean(row.get("source_recording")), identity], ensure_ascii=False, separators=(",", ":"))
    record = selected(source_project=project, record_id=local_id,
                      source_type=row.get("source_type"), source_text=first(row.get("source_text"), row.get("whisper_transcript")),
                      source_researcher_note=first(row.get("researcher_note"), row.get("source_researcher_note")))
    metadata = selected(country=row_country, source_recording=row.get("source_recording"),
                        sequence_number=row.get("sequence_number"), video_duration=first(row.get("video_duration"), row.get("videoDuration")),
                        author_username=first(row.get("author_username"), row.get("authorUniqueId")))
    annotations = selected(entities=row.get("entities"), themes=row.get("themes"),
                           political_preference=row.get("political_preference"), account_type=row.get("account_type"))
    if annotations:
        metadata["researcher_annotations"] = annotations
    return finish(record, metadata, [attachment(ref, "video")] if ref else [])


def normalize_collection(row, *, project=None):
    """Read both deployed nested canonical and flat storage records."""
    source = row.get("source") or {}
    content = row.get("content") or {}
    actual_project = first(row.get("source_project"), row.get("project_id"))
    if project and actual_project and project.casefold() != actual_project.casefold():
        raise ValueError("source project does not match configured project")
    native = row.get("source_native_ids") or {}
    source_type = first(row.get("source_type"), source.get("platform"), source.get("source_type"))
    native_id = first(row.get("source_id"), native.get(source_type), native.get("post_id"), native.get("video_id"), native.get("id"))
    record = selected(source_project=project or actual_project, source_type=source_type,
                      source_url=row.get("source_url"), source_id=native_id,
                      record_id=row.get("record_id"), source_text=first(row.get("source_text"), content.get("text")),
                      source_researcher_note=first(row.get("source_researcher_note"), row.get("researcher_note")))
    if not record.get("source_url") and not record.get("record_id"):
        raise ValueError("collection record has no stable source locator or local identifier")
    # Flat source_date may be an insertion fallback; don't call it publication.
    metadata = selected(title=first(row.get("source_title"), content.get("title")),
                        language=first(row.get("source_language"), content.get("language"), source.get("language")),
                        author_name=first(row.get("source_author_name"), source.get("author_fullname")),
                        author_username=row.get("source_author_username"),
                        author=first(row.get("source_author"), source.get("author")),
                        author_description=row.get("source_author_description"),
                        published_at=first(row.get("published_at"), source.get("published_at")),
                        created_at=source.get("created_at"), source_date=row.get("source_date"),
                        collected_at=first(source.get("collected_at"), row.get("source_added_date")))
    media = []
    for item in [*(content.get("media_references") or []), *(content.get("file_references") or []), *(row.get("attachments") or [])]:
        ref = first(item.get("object_ref"), item.get("ref"), item.get("local_ref"), item.get("url"))
        if ref:
            media.append(attachment(ref, first(item.get("type"), item.get("kind"), item.get("media_type"))))
    ref = first(row.get("source_multimodal_allas"), row.get("source_multimodal_url"))
    if ref and not media:
        media.append(attachment(ref, row.get("source_multimodal_type")))
    return finish(record, metadata, media)


def identity(record):
    """Project-scoped source identity; never confuse native and local IDs."""
    return [record.get("source_project"), record.get("source_type"),
            "local" if record.get("record_id") else "source",
            record.get("record_id") or record.get("source_url")]


def unique(records):
    seen = {}
    for record in records:
        key = tuple(identity(record))
        if key in seen and seen[key] != record:
            raise ValueError("conflicting duplicate source identity")
        seen[key] = record
    return list(seen.values())


def semantic_graph(records):
    """Experimental local source-only JSON-LD profile v1; no remote context."""
    graph = []
    for record in unique(records):
        key = json.dumps(identity(record), ensure_ascii=False, separators=(",", ":"))
        uri = "urn:sha256:" + hashlib.sha256(key.encode()).hexdigest()
        metadata = record.get("metadata", {})
        types = ["prov:Entity", "schema:CreativeWork"]
        if record.get("record_id") and record.get("source_project", "").casefold() == "ep24":
            types = ["prov:Entity", "schema:VideoObject"]
        elif record.get("source_type", "").lower() in {"tiktok", "x", "twitter", "instagram", "facebook"}:
            types = ["prov:Entity", "schema:SocialMediaPosting"]
        node = {"@id": uri, "@type": types}
        for field, predicate in (("source_project", "dcterms:isPartOf"),
                                 ("source_id", "dcterms:identifier"),
                                 ("source_text", "schema:text"),
                                 ("source_type", "dcterms:source")):
            if record.get(field):
                node[predicate] = record[field]
        if record.get("source_url"):
            node["schema:url"] = record["source_url"]
        for field, predicate in (("title", "schema:name"), ("language", "schema:inLanguage"),
                                 ("published_at", "schema:datePublished"), ("created_at", "schema:dateCreated")):
            if metadata.get(field):
                node[predicate] = metadata[field]
        media_types = {"video": "VideoObject", "audio": "AudioObject", "image": "ImageObject", "pdf": "MediaObject"}
        for item in record.get("attachments", []):
            media_id = uri + ":" + hashlib.sha256(json.dumps(item, sort_keys=True).encode()).hexdigest()
            node.setdefault("schema:associatedMedia", []).append({"@id": media_id, "@type": "schema:" + media_types[item["type"]]})
        graph.append(node)
    return {"@context": {"schema": "https://schema.org/", "dcterms": "http://purl.org/dc/terms/",
                         "prov": "http://www.w3.org/ns/prov#"}, "@graph": graph}


def import_csv(path, *, project="EP24", country=None, limit=None):
    """Read strings directly from a pandas-compatible CSV; preserve leading zeros."""
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        rows = csv.DictReader(handle)
        return unique(normalize_ep24(row, project=project, country=country) for row in islice(rows, limit))


def import_mongo(collection, *, project, limit):
    """Read an explicitly selected Mongo collection, never perform writes."""
    if limit <= 0:
        raise ValueError("limit must be positive")
    return unique(normalize_collection(row, project=project) for row in collection.find({}).limit(limit))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--csv", type=Path)
    mode.add_argument("--mongo-collection")
    parser.add_argument("--project", required=True)
    parser.add_argument("--country")
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--output", type=Path, default=Path("data/normalized_sources.json"))
    parser.add_argument("--jsonld-output", type=Path, help="Optional protected local graph export")
    args = parser.parse_args(argv)
    if args.limit <= 0:
        parser.error("--limit must be positive")
    # Restrict generated research output to the ignored runtime directory.
    root = Path(__file__).resolve().parents[1] / "data"
    output = args.output.resolve()
    if not output.is_relative_to(root.resolve()) or output == root.resolve():
        parser.error("output must be inside repository data/ (gitignored)")
    graph_output = args.jsonld_output.resolve() if args.jsonld_output else None
    if graph_output and (not graph_output.is_relative_to(root.resolve()) or graph_output in {root.resolve(), output}):
        parser.error("JSON-LD output must be a distinct file inside data/")
    if any(path.exists() for path in (output, graph_output) if path):
        parser.error("output already exists; choose a fresh path")
    if args.csv and output == args.csv.resolve():
        parser.error("output must not overwrite input CSV")
    if args.csv:
        records = import_csv(args.csv, project=args.project, country=args.country, limit=args.limit)
    else:
        from pymongo import MongoClient
        uri = os.environ.get("LACLAUGPT_MONGODB_URI")
        db = os.environ.get("LACLAUGPT_MONGODB_DB")
        if not uri or not db:
            parser.error("set LACLAUGPT_MONGODB_URI and LACLAUGPT_MONGODB_DB explicitly")
        with MongoClient(uri, serverSelectionTimeoutMS=3000) as client:
            records = import_mongo(client[db][args.mongo_collection], project=args.project, limit=args.limit)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Create only; retries cannot overwrite a working input or prior results.
    with output.open("x", encoding="utf-8") as handle:
        json.dump(records, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    if graph_output:
        graph_output.parent.mkdir(parents=True, exist_ok=True)
        with graph_output.open("x", encoding="utf-8") as handle:
            json.dump(semantic_graph(records), handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    print(f"Normalized {len(records)} source record(s); original storage unchanged.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
