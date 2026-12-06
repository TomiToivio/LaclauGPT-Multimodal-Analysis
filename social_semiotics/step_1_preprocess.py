"""Step 1: extract PDF text and timestamped audio/video transcripts.

Issue #436 — Step 1 of the standalone Multimodal Social Semiotics module.
A post or web page arrives as a collection of attachments in any
combination: video (MP4/...), audio (MP3/...), images (JPG/PNG/...), PDFs,
main text and arbitrary JSON metadata.

Two Qwen Cloud ASR backends are supported:

- ``sync`` (default): DashScope-native synchronous generation endpoint with
  base64 audio (``LACLAUGPT_QWENCLOUD_ASR_MODEL``, default
  ``qwen-audio-3.0-asr-flash``), verified live on the Token Plan workspace;
  returns sentence/word timestamps normalized to seconds.
- ``async``: Fun-ASR uses the native Qwen Cloud async API and temporary
  private uploads (``QWEN_ASR_MODEL``, default ``fun-asr``) for workspaces
  that expose that model.

Select with ``QWEN_ASR_BACKEND=sync|async``. Only send public or synthetic
test media to the cloud. Credentials come from the environment
(``DASHSCOPE_API_KEY`` / ``LACLAUGPT_QWENCLOUD_API_KEY``); nothing
machine-specific is hardcoded.

Usage — local test interface (not the future post schema)::

    python social_semiotics/step_1_preprocess.py --text 'Example post' \\
        --pdf example.pdf --metadata metadata.json --media example.mp3

Or directory/free-file mode, which preprocesses only attachments that exist
and writes one readable markdown document::

    python social_semiotics/step_1_preprocess.py --input post_dir/ \\
        --output preprocessed.md --text "main text" --metadata post.json
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    # Allow the documented local invocation `python social_semiotics/step_1_preprocess.py`
    # from the repository root without PYTHONPATH (issue #436 local-test interface).
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:  # optional dependency: only the async Fun-ASR backend needs httpx
    import httpx
except ImportError:  # pragma: no cover - environment dependent
    httpx = None

from social_semiotics import allas as allas_media
from social_semiotics.logging_setup import setup_logging
from social_semiotics.qwencloud import QwenCloudError, Transcription, transcribe_audio
from social_semiotics.storage import StepResultWriter, out_dir

LOG = logging.getLogger("social_semiotics.step_1")


# --------------------------------------------------------------------------
# Attachment classification


PDF_SUFFIXES = {".pdf"}
VIDEO_SUFFIXES = {".mp4", ".mov", ".webm", ".mkv", ".m4v", ".avi", ".flv", ".wmv", ".mpeg", ".mpg"}
AUDIO_SUFFIXES = {".mp3", ".m4a", ".wav", ".ogg", ".opus", ".flac", ".aac", ".wma", ".amr"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp", ".tiff", ".heic"}


def kind_of(path: Path) -> str:
    """Classify one attachment by suffix.

    Returns one of ``pdf``, ``video``, ``audio``, ``image``, ``text`` or
    ``unsupported``. The step treats ``text`` as main-text material and
    ``unsupported`` by skipping it (reported, not fatal).
    """
    suffix = path.suffix.lower()
    if suffix in PDF_SUFFIXES:
        return "pdf"
    if suffix in VIDEO_SUFFIXES:
        return "video"
    if suffix in AUDIO_SUFFIXES:
        return "audio"
    if suffix in IMAGE_SUFFIXES:
        return "image"
    if suffix in {".txt", ".md", ".markdown", ".text"}:
        return "text"
    return "unsupported"


# --------------------------------------------------------------------------
# PDF and metadata helpers


def extract_pdf_text(path):
    """Extract the existing text layer, keeping page order (no OCR)."""
    try:
        from pypdf import PdfReader  # optional dependency, only needed for PDFs
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("PDF text extraction needs the 'pypdf' package; "
                           "install it (pip install pypdf) before running Step 1 on PDFs.") from exc
    return "\n\n".join(page.extract_text() or "" for page in PdfReader(path).pages)


def extract_text_with_pdf_library(path: Path) -> str:
    """Alias of :func:`extract_pdf_text` kept for test compatibility."""
    return extract_pdf_text(path)


def readable_metadata(metadata):
    """Retain arbitrary metadata, including nested fields and Unicode."""
    return json.dumps(metadata, ensure_ascii=False, indent=2)


def render_metadata(metadata: Any, indent: int = 0) -> str:
    """Render arbitrary JSON metadata as readable lines.

    The input schema is deliberately not fixed; any JSON value is accepted.
    Nested objects are flattened with indentation and lists are enumerated.
    """
    pad = "  " * indent
    if isinstance(metadata, dict):
        lines = []
        for key, value in metadata.items():
            rendered = render_metadata(value, indent + 1)
            if "\n" in rendered:
                lines.append(f"{pad}{key}:")
                lines.append(rendered)
            else:
                lines.append(f"{pad}{key}: {rendered}" if rendered else f"{pad}{key}:")
        return "\n".join(lines)
    if isinstance(metadata, list):
        return "\n".join(f"{pad}- {render_metadata(item, indent + 1)}" for item in metadata)
    if metadata is None:
        return ""
    if isinstance(metadata, bool):
        return "true" if metadata else "false"
    return str(metadata)


# --------------------------------------------------------------------------
# Qwen Cloud ASR: async Fun-ASR (native file API + private model-bound upload)


def upload_media(client, path, api_url, headers, model):
    # Fun-ASR cannot read a localhost path. Qwen Cloud offers private,
    # model-bound temporary storage (48 hours); no public bucket is needed.
    response = client.get(
        api_url + "/uploads", headers=headers,
        params={"action": "getPolicy", "model": model},
    )
    response.raise_for_status()
    policy = response.json()["data"]
    if policy["x_oss_object_acl"] != "private":
        raise RuntimeError("Refusing non-private temporary upload")
    key = f"{policy['upload_dir']}/{path.name}"
    fields = {
        "OSSAccessKeyId": policy["oss_access_key_id"],
        "Signature": policy["signature"],
        "policy": policy["policy"],
        "x-oss-object-acl": policy["x_oss_object_acl"],
        "x-oss-forbid-overwrite": policy["x_oss_forbid_overwrite"],
        "key": key,
        "success_action_status": "200",
    }
    with path.open("rb") as media:
        response = client.post(policy["upload_host"], data=fields,
                               files={"file": (path.name, media)})
        response.raise_for_status()
    return f"oss://{key}"


def _api_base_from_env() -> str | None:
    """Derive ``https://<host>/api/v1`` from the configured workspace base URL.

    ``DASHSCOPE_BASE_URL``/``LACLAUGPT_QWENCLOUD_BASE_URL`` point at the
    OpenAI-compatible ``/compatible-mode/v1`` path; the native asynchronous ASR
    API of the same workspace lives at ``/api/v1``. Returns ``None`` when no
    base URL is configured, so the documented public default still applies.
    """
    base = (os.environ.get("LACLAUGPT_QWENCLOUD_BASE_URL")
            or os.environ.get("DASHSCOPE_BASE_URL") or "")
    if not base:
        return None
    from urllib.parse import urlsplit

    parts = urlsplit(base)
    if not parts.scheme or not parts.netloc:
        return None
    return f"{parts.scheme}://{parts.netloc}/api/v1"


def transcribe_media(source, timeout_seconds=3600):
    """Return original ASR JSON including sentence/word timestamps.

    Accept a local MP3/MP4 (or other supported media) or an existing HTTPS URL.
    Do not send API credentials to the upload host or transcript download URL.
    """
    import httpx  # local binding keeps the module-level import optional

    api_key = (os.environ.get("LACLAUGPT_QWENCLOUD_API_KEY")
               or os.environ.get("DASHSCOPE_API_KEY"))
    if not api_key:
        raise RuntimeError("Set DASHSCOPE_API_KEY (or LACLAUGPT_QWENCLOUD_API_KEY) "
                           "before transcribing media")
    # Derive the API host from the configured workspace base URL when set, so a
    # Token Plan workspace is not silently sent to the public ap-southeast-1
    # host (which answers 401). Explicit QWEN_ASR_API_URL still wins.
    api_url = os.environ.get("QWEN_ASR_API_URL") or _api_base_from_env() or (
        "https://ap-southeast-1.maas.qwencloudapi.com/api/v1"
    )
    api_url = api_url.rstrip("/")
    model = os.environ.get("QWEN_ASR_MODEL", "fun-asr")
    headers = {"Authorization": f"Bearer {api_key}"}
    source = str(source)
    with httpx.Client(timeout=120) as client:
        if source.startswith("https://"):
            file_url = source
        else:
            file_url = upload_media(client, Path(source), api_url, headers, model)

        submit_headers = {**headers, "X-DashScope-Async": "enable"}
        if file_url.startswith("oss://"):
            submit_headers["X-DashScope-OssResourceResolve"] = "enable"
        response = client.post(
            api_url + "/services/audio/asr/transcription",
            headers=submit_headers,
            json={"model": model, "input": {"file_urls": [file_url]}, "parameters": {}},
        )
        response.raise_for_status()
        task_id = response.json()["output"]["task_id"]

        deadline = time.monotonic() + timeout_seconds
        while time.monotonic() < deadline:
            response = client.get(api_url + "/tasks/" + task_id, headers=headers)
            response.raise_for_status()
            output = response.json()["output"]
            status = output["task_status"]
            if status == "SUCCEEDED":
                break
            if status not in ("PENDING", "RUNNING"):
                raise RuntimeError(f"ASR task {task_id}: {status}")
            time.sleep(3)
        else:
            raise TimeoutError(f"ASR task {task_id} did not finish in time")

        results = output["results"]
        if len(results) != 1 or results[0]["subtask_status"] != "SUCCEEDED":
            raise RuntimeError(f"ASR task {task_id}: transcription failed")
        response = client.get(results[0]["transcription_url"])
        response.raise_for_status()
        return response.json()


def transcribe_media_any(source, timeout_seconds=3600):
    """Dispatch between the async Fun-ASR path and the verified sync path.

    The default ``sync`` path (``social_semiotics.qwencloud.transcribe_audio``)
    is the one verified live on the Token Plan workspace, where the only
    available ASR model is ``qwen-audio-3.0-asr-flash``. ``QWEN_ASR_BACKEND=async``
    selects the issue's named Fun-ASR flow for workspaces that expose it.
    """
    if os.environ.get("QWEN_ASR_BACKEND", "sync").lower() != "async":
        return {"transcripts": transcribe_audio(source).as_readable_text()}
    return transcribe_media(source, timeout_seconds=timeout_seconds)


# --------------------------------------------------------------------------
# Directory mode: preprocess only the attachments that exist, write one
# readable markdown document for the later analysis steps.


def preprocess_one(
    path: Path,
    *,
    output: Path,
    metadata: Any = None,
    main_text: str | None = None,
    transcribe: Any = transcribe_media_any,
) -> dict[str, Any]:
    """Preprocess one post's attachments into a readable markdown document.

    Returns a small result summary. ``transcribe`` is injectable so tests can
    substitute a fake ASR without network access. ``metadata`` may be any JSON
    value; ``main_text`` is the post's own text content when the caller has it.
    Missing modalities are skipped rather than treated as errors.
    """
    if not path.is_dir():
        raise ValueError(f"Expected a directory of attachments, got: {path}")

    section_lines: list[str] = []
    results: dict[str, Any] = {
        "source_dir": str(path),
        "attachments": {},
        "transcripts": [],
        "pdf_texts": [],
    }

    attachments = sorted(
        p for p in path.iterdir() if p.is_file() and not p.name.startswith(".")
    )
    if not attachments:
        LOG.warning("No attachments found in %s", path)

    for attachment in attachments:
        kind = kind_of(attachment)
        results["attachments"][attachment.name] = kind
        section_lines.append(f"\n## {attachment.name} ({kind})")

        if kind == "pdf":
            try:
                pdf_text = extract_pdf_text(attachment)
            except Exception as exc:  # noqa: BLE001 - report, do not crash the post
                LOG.error("PDF extraction failed for %s: %s", attachment.name, exc)
                pdf_text = ""
                results["pdf_texts"].append({"file": attachment.name, "error": str(exc)})
            results["pdf_texts"].append({"file": attachment.name, "text": pdf_text})
            section_lines.append(pdf_text or "_no extractable text_")

        elif kind in {"video", "audio"}:
            if transcribe is None:
                section_lines.append("_transcription skipped: no approved ASR configured_")
                LOG.info("Skipping transcription of %s: no approved ASR configured",
                         attachment.name)
                continue
            try:
                tr = transcribe(attachment)
            except (QwenCloudError, RuntimeError, TimeoutError) as exc:
                LOG.error("Transcription failed for %s: %s", attachment.name, exc)
                section_lines.append(f"_transcription error: {exc}_")
                results["transcripts"].append({"file": attachment.name, "error": str(exc)})
                continue
            results["transcripts"].append(
                {
                    "file": attachment.name,
                    "text": getattr(tr, "text", None),
                    "model": getattr(tr, "model", None),
                    "request_id": getattr(tr, "request_id", None),
                    "sentences": [
                        {
                            "text": s.text,
                            "begin_s": s.begin_s,
                            "end_s": s.end_s,
                            "words": [{"text": w.text, "start_s": w.start_s, "end_s": w.end_s} for w in s.words],
                        }
                        for s in getattr(tr, "sentences", [])
                    ],
                }
            )
            if results["transcripts"][-1]["text"] is None and isinstance(tr, dict):
                # sync backend returns a {"transcripts": readable text} wrapper;
                # expose the readable text in the result dict as well.
                results["transcripts"][-1]["text"] = tr.get("transcripts")
            if isinstance(tr, Transcription):
                section_lines.append(tr.as_readable_text() or "_no speech detected_")
            elif isinstance(tr, dict):
                section_lines.append(str(tr.get("transcripts") or "_no speech detected_"))
            else:
                section_lines.append(str(tr) or "_no speech detected_")

        elif kind == "image":
            # Step 3 analyses images/frames; Step 1 only notes their presence.
            section_lines.append("_image attachment (analyzed in a later step)_")

        elif kind == "text":
            try:
                section_lines.append(attachment.read_text(encoding="utf-8", errors="replace").strip())
            except OSError as exc:  # pragma: no cover - defensive
                LOG.warning("Could not read text attachment %s: %s", attachment.name, exc)

        else:
            section_lines.append("_unsupported attachment, skipped_")

    document = [
        "# Multimodal social semiotics — Step 1 preprocessing",
        "",
        f"- Source: `{path}`",
    ]
    if main_text:
        document += ["", "## Main text", "", main_text]
    if metadata not in (None, {}):
        rendered = render_metadata(metadata)
        document += ["", "## Metadata", "", rendered]
    document += section_lines
    document += [""]

    output.write_text("\n".join(document), encoding="utf-8")
    results["output"] = str(output)
    return results


# --------------------------------------------------------------------------
# EP24 country-dataset mode: one CSV row = one post.
#
# Legacy EP24 dataframes (mobile_graph_<cc>.csv) carry one recorded post per
# row: the media path, the Whisper transcript already produced by the legacy
# pipeline, and all prior analysis columns. This mode turns selected rows into
# Step 1 posts so the new module can be tested on real samples without
# re-inventing an input schema: the row itself is the metadata.

#: Columns used, in order of preference, to locate the media for a row.
MEDIA_COLUMN_CANDIDATES = ("allas_filename", "video_filename", "video_url", "media_url")


def row_media_key(row: dict[str, Any]) -> str:
    """First non-empty media reference in a legacy EP24 row."""
    for column in MEDIA_COLUMN_CANDIDATES:
        value = str(row.get(column, "") or "").strip()
        if value:
            return value
    return ""


def row_source_id(row: dict[str, Any], fallback_index: int) -> str:
    """Stable identifier for one EP24 row (never invented from content)."""
    for column in ("video_file", "video_id", "allas_filename", "video_filename"):
        value = str(row.get(column, "") or "").strip()
        if value:
            return Path(value).name if "/" in value else value
    return f"row_{fallback_index:05d}"


def run_dataset(
    csv_path: Path,
    *,
    output_dir: Path,
    limit: int | None = None,
    fetch_media: bool = True,
    save: bool = True,
    metadata_columns: list[str] | None = None,
    transcribe: Any = None,
    allow_cloud: bool = False,
) -> dict[str, Any]:
    """Preprocess an EP24 country CSV, one row per post.

    Each row becomes a post directory containing the downloaded media (when
    available) and a metadata JSON built from the row's own columns. The
    readable markdown document is written per post; a summary CSV and the
    SQLite/MongoDB stores record the outcome.

    Restricted EP24 rows are never sent to an external model API unless the
    researcher explicitly passes ``allow_cloud``; the legacy CSV already
    carries the Whisper transcript, which is used as the main text instead.
    """
    import csv as csv_mod

    from social_semiotics.researcher import is_restricted_ep24

    if not csv_path.is_file():
        raise FileNotFoundError(f"dataset CSV not found: {csv_path}")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    writer = StepResultWriter(step="1") if save else None
    # No default transcription: the dataset importer preserves the legacy
    # Whisper transcript and only transcribes when the caller explicitly
    # supplies an approved ASR function (e.g. --allow-cloud). Sending EP24
    # media to an external API must never be the implicit behaviour (#436/#448).
    transcription_fn = transcribe

    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv_mod.DictReader(handle))
    if limit is not None:
        rows = rows[:limit]
    LOG.info("dataset %s: %d row(s), output %s", csv_path, len(rows), output_dir)

    summary: dict[str, Any] = {"csv": str(csv_path), "rows": len(rows),
                               "processed": 0, "media_missing": 0, "failed": 0,
                               "restricted_gated": 0, "allow_cloud": allow_cloud}

    for index, row in enumerate(rows, start=1):
        source_id = row_source_id(row, index)
        post_dir = output_dir / source_id.replace("/", "_")
        post_dir.mkdir(parents=True, exist_ok=True)
        LOG.info("[%d/%d] %s", index, len(rows), source_id)

        restricted = is_restricted_ep24(row)
        if restricted and not allow_cloud:
            summary["restricted_gated"] += 1
            LOG.warning(
                "[%d/%d] restricted EP24 row — cloud transcription gated; "
                "using the legacy Whisper transcript from the CSV", index, len(rows)
            )
            (post_dir / "CLOUD_GATED.txt").write_text(
                "Restricted EP24 research data: cloud ASR/analysis blocked by default.\n",
                encoding="utf-8",
            )

        media_key = row_media_key(row)
        media_local: Path | None = None
        if media_key and fetch_media:
            media_local = allas_media.fetch(media_key)
            if media_local is None:
                summary["media_missing"] += 1
                LOG.warning("[%d/%d] media unavailable: %s", index, len(rows), media_key)
        elif media_key:
            LOG.info("[%d/%d] media fetch disabled (%s)", index, len(rows), media_key)

        # Restricted rows: keep media cached locally but do not stage it into
        # the post directory, so preprocess_one never sends it to the cloud.
        if media_local is not None and media_local.is_file() and not (restricted and not allow_cloud):
            shutil.copy2(media_local, post_dir / media_local.name)
        elif restricted and not allow_cloud and media_local is not None:
            LOG.info("[%d/%d] media cached locally, not staged (cloud gated): %s",
                     index, len(rows), media_local)

        metadata = {key: value for key, value in row.items() if str(value or "").strip()}
        if metadata_columns:
            metadata = {k: metadata[k] for k in metadata_columns if k in metadata}
        metadata_path = post_dir / "metadata.json"
        metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2),
                                 encoding="utf-8")

        main_text = str(row.get("whisper_transcript", "") or "").strip() or None
        document = post_dir / "preprocessed.md"
        try:
            result = preprocess_one(post_dir, output=document, metadata=metadata,
                                    main_text=main_text, transcribe=transcription_fn)
            summary["processed"] += 1
        except Exception as exc:  # noqa: BLE001 - one bad row must not kill the run
            summary["failed"] += 1
            LOG.error("[%d/%d] preprocessing failed for %s: %s", index, len(rows), source_id, exc)
            if writer is not None:
                writer.save(source_id, {"error": str(exc)},
                            readable=None, csv_row={"status": "error", "error": str(exc)})
            continue

        if writer is not None:
            writer.save(source_id,
                        {"attachments": result["attachments"],
                         "transcripts": result["transcripts"],
                         "document": str(document)},
                        readable=document.read_text(encoding="utf-8"),
                        csv_row={"status": "ok",
                                 "media": media_key,
                                 "document": str(document)})

    if writer is not None:
        summary["csv_results"] = str(writer.finish() or "")
    LOG.info("dataset done: %s", summary)
    return summary


# --------------------------------------------------------------------------
# CLI


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", nargs="+",
                        help="Directory or files containing the post's attachments")
    parser.add_argument("--csv", type=Path,
                        help="EP24 country dataset CSV (one row per post); enables dataset mode")
    parser.add_argument("--limit", type=int, default=None,
                        help="Dataset mode: process only the first N rows")
    parser.add_argument("--no-fetch-media", action="store_true",
                        help="Dataset mode: do not download media from CSC Allas")
    parser.add_argument("--allow-cloud", action="store_true",
                        help="Dataset mode: allow sending media to external model APIs "
                             "(restricted EP24 rows stay gated by default)")
    parser.add_argument("--no-save", action="store_true",
                        help="Dataset mode: skip MongoDB/SQLite/CSV result stores")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Directory for per-post outputs (default: social_semiotics/out)")
    parser.add_argument("--output", default="preprocessed.md", help="Output readable document path")
    parser.add_argument("--metadata", help="Path to a JSON file with arbitrary post metadata")
    parser.add_argument("--text", help="The post's main text content, passed verbatim")
    parser.add_argument("--pdf", type=Path, action="append", default=[],
                        help="Legacy test interface: an explicit PDF attachment")
    parser.add_argument("--media", action="append", default=[],
                        help="Legacy test interface: an explicit media attachment")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)

    setup_logging("step_1", args.log_level)

    if args.csv:
        output_dir = Path(args.output_dir or out_dir()) / "dataset"
        summary = run_dataset(
            args.csv,
            output_dir=output_dir,
            limit=args.limit,
            fetch_media=not args.no_fetch_media,
            save=not args.no_save,
            allow_cloud=args.allow_cloud,
            transcribe=transcribe_media_any if args.allow_cloud else None,
        )
        print("Dataset summary:", json.dumps(summary, ensure_ascii=False, indent=2))
        return 0 if summary["failed"] == 0 else 1

    if not args.input and not (args.text or args.metadata or args.pdf or args.media):
        parser.error("nothing to do; pass --csv, --input, or the legacy --text/--metadata/--pdf/--media flags")

    metadata: Any = None
    if args.metadata:
        metadata = json.loads(Path(args.metadata).read_text(encoding="utf-8"))

    # Legacy test interface: print each modality to stdout.
    if not args.input:
        if args.text is not None:
            print("Source text:\n" + args.text)
        if args.metadata is not None:
            metadata = json.loads(Path(args.metadata).read_text(encoding="utf-8"))
            print("Metadata:\n" + readable_metadata(metadata))
        for pdf in args.pdf:
            print(f"PDF: {pdf.name}\n" + extract_pdf_text(pdf))
        for source in args.media:
            print("Transcript:\n" + json.dumps(transcribe_media_any(source),
                                               ensure_ascii=False, indent=2))
        return 0

    entries = []
    for raw in args.input:
        p = Path(raw)
        if p.is_dir() or p.is_file():
            entries.append(p)
        else:
            LOG.warning("Input not found, skipping: %s", raw)

    canon_output = Path(args.output)

    files = [p for p in entries if p.is_file()]
    dirs = [p for p in entries if p.is_dir()]

    if files and dirs:
        LOG.error("Mix of files and directories in --input is ambiguous; "
                  "use all files for one post or one directory per post.")
        return 2

    # Files-only: one post, any combination of attachments, copied into a
    # scratch directory so the preprocessor sees a uniform layout.
    if files:
        import tempfile

        with tempfile.TemporaryDirectory(prefix="social_semiotics_") as tmp:
            tmp_dir = Path(tmp)
            for f in files:
                shutil.copy2(f, tmp_dir / f.name)
            results = preprocess_one(
                tmp_dir, output=canon_output, metadata=metadata, main_text=args.text,
            )
        print(f"Wrote {results['output']}")
        return 0

    # Directory mode: each directory is one post.
    if not dirs:
        LOG.error("No existing inputs to preprocess.")
        return 2
    out = canon_output
    for entry in dirs:
        result = preprocess_one(entry, output=out, metadata=metadata, main_text=args.text)
        print(f"Wrote {result['output']}")
        out = canon_output.parent / f"{entry.name}.preprocessed.md"  # avoid overwrite
    return 0


if __name__ == "__main__":
    sys.exit(main())