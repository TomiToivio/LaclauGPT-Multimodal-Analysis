"""Step 1: extract PDF text and timestamped audio/video transcripts.

Issue #436 — Step 1 of the standalone Multimodal Social Semiotics module.
A post or web page arrives as a collection of attachments in any
combination: video (MP4/...), audio (MP3/...), images (JPG/PNG/...), PDFs,
main text and arbitrary JSON metadata.

Two Qwen Cloud ASR backends are supported:

- ``async`` (default): Fun-ASR uses the native Qwen Cloud async API and
  temporary private uploads (``QWEN_ASR_MODEL``, default ``fun-asr``).
  The issue names Fun-ASR as the transcription model.
- ``sync``: DashScope-native synchronous generation endpoint with base64
  audio (``LACLAUGPT_QWENCLOUD_ASR_MODEL``, default
  ``qwen-audio-3.0-asr-flash``), verified live 2026-12-05 on the Token Plan
  workspace; returns sentence/word timestamps normalized to seconds.

Select with ``QWEN_ASR_BACKEND=async|sync``. Only send public or synthetic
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

import httpx
from pypdf import PdfReader

from social_semiotics.qwencloud import QwenCloudError, Transcription, transcribe_audio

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


def transcribe_media(source, timeout_seconds=3600):
    """Return original ASR JSON including sentence/word timestamps.

    Accept a local MP3/MP4 (or other supported media) or an existing HTTPS URL.
    Do not send API credentials to the upload host or transcript download URL.
    """
    api_key = os.environ.get("DASHSCOPE_API_KEY")
    if not api_key:
        raise RuntimeError("Set DASHSCOPE_API_KEY before transcribing media")
    api_url = os.environ.get(
        "QWEN_ASR_API_URL", "https://ap-southeast-1.maas.qwencloudapi.com/api/v1"
    ).rstrip("/")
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

    ``QWEN_ASR_BACKEND=sync`` selects the DashScope-native synchronous
    endpoint (``social_semiotics.qwencloud.transcribe_audio``), which was
    verified live 2026-12-05 on the Token Plan workspace and returns a parsed
    :class:`~social_semiotics.qwencloud.Transcription`. The default ``async``
    path keeps the issue's named Fun-ASR flow.
    """
    if os.environ.get("QWEN_ASR_BACKEND", "async").lower() == "sync":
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
# CLI


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", nargs="+",
                        help="Directory or files containing the post's attachments")
    parser.add_argument("--output", default="preprocessed.md", help="Output readable document path")
    parser.add_argument("--metadata", help="Path to a JSON file with arbitrary post metadata")
    parser.add_argument("--text", help="The post's main text content, passed verbatim")
    parser.add_argument("--pdf", type=Path, action="append", default=[],
                        help="Legacy test interface: an explicit PDF attachment")
    parser.add_argument("--media", action="append", default=[],
                        help="Legacy test interface: an explicit media attachment")
    parser.add_argument("--log-level", default="WARNING")
    args = parser.parse_args(argv)

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.WARNING))

    if not args.input and not (args.text or args.metadata or args.pdf or args.media):
        parser.error("nothing to do; pass --input, or the legacy --text/--metadata/--pdf/--media flags")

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