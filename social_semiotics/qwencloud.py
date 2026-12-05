"""Qwen Cloud client for the social semiotics module (issue #436).

Only what Step 1 needs: non-real-time speech recognition through the DashScope
native interface. Credentials, endpoint and model names are read from the
environment so nothing machine-specific is hardcoded:

- ``LACLAUGPT_QWENCLOUD_API_KEY`` (falls back to ``DASHSCOPE_API_KEY``)
- ``LACLAUGPT_QWENCLOUD_BASE_URL`` (falls back to ``DASHSCOPE_BASE_URL``;
  expected to end with ``/compatible-mode/v1`` like the OpenAI-compatible path)
- ``LACLAUGPT_QWENCLOUD_ASR_MODEL`` (default ``qwen-audio-3.0-asr-flash``)

Verified 2026-12-05 against the live Token Plan workspace (``token-plan.maas.
qwencloudapi.com``): ``Authorization: Bearer`` auth works, ``qwen3.8-flash``
chat works via the OpenAI-compatible endpoint, and the DashScope native
``aigc/multimodal-generation`` endpoint accepts base64 audio and returns the
documented ``sentence``/``words`` structure with timestamps. The ASR engine on
that workspace returned empty transcription for a synthetic probe, so callers
must treat an empty result as *reported by the service*, never as success.

The data URI form is used for local files; recordings longer than ~5 minutes
and OSS-only access are out of scope for Step 1 (documented in the issue).
"""

from __future__ import annotations

import base64
import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_ASR_MODEL = "qwen-audio-3.0-asr-flash"
DEFAULT_CHAT_MODEL = "qwen3.8-flash"
DEFAULT_BASE_URL = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"


def _base_url() -> str:
    """Resolve the Qwen Cloud base URL from the environment."""
    return (
        os.getenv("LACLAUGPT_QWENCLOUD_BASE_URL")
        or os.getenv("DASHSCOPE_BASE_URL")
        or DEFAULT_BASE_URL
    ).rstrip("/")


def _api_key() -> str:
    key = os.getenv("LACLAUGPT_QWENCLOUD_API_KEY") or os.getenv("DASHSCOPE_API_KEY") or ""
    if not key:
        raise QwenCloudError(
            "No Qwen Cloud API key: set LACLAUGPT_QWENCLOUD_API_KEY or DASHSCOPE_API_KEY."
        )
    return key


class QwenCloudError(RuntimeError):
    """Raised when a Qwen Cloud call fails or returns an unusable result."""


@dataclass
class Word:
    """One recognised word with its position inside the audio."""

    text: str
    start_s: float | None = None
    end_s: float | None = None


@dataclass
class Sentence:
    """One recognised sentence with optional timing."""

    text: str
    begin_s: float | None = None
    end_s: float | None = None
    words: list[Word] = field(default_factory=list)


@dataclass
class Transcription:
    """Parsed ASR result: full text plus sentence/word structure."""

    text: str
    sentences: list[Sentence] = field(default_factory=list)
    model: str = ""
    request_id: str = ""

    def as_readable_text(self) -> str:
        """Human-readable transcript, with timestamps where the model gave them."""
        if not self.sentences:
            return self.text or ""
        lines = []
        for sent in self.sentences:
            stamp = ""
            if sent.begin_s is not None and sent.end_s is not None:
                stamp = f"[{sent.begin_s:7.2f}s -> {sent.end_s:7.2f}s] "
            elif sent.begin_s is not None:
                stamp = f"[{sent.begin_s:7.2f}s] "
            lines.append(f"{stamp}{sent.text}")
        return "\n".join(lines)


def _as_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _time_scale(values: list[Any]) -> float:
    """Infer the timestamp unit from the response's raw times.

    The DashScope-native ASR models return ``begin_time``/``end_time`` in
    **milliseconds** (verified live 2026-12-05: an 8.31 s clip produced
    ``begin_time: 1240``), while some other backends return seconds. Seconds
    for a <=5-minute clip stay below 1000; milliseconds reach thousands, so a
    threshold heuristic is safe for the Step 1 scope and documented here.
    ``None`` and non-numeric values are ignored.
    """
    times = [t for t in (_as_float(v) for v in values) if t is not None]
    return 0.001 if (times and max(times) >= 1000.0) else 1.0


def _parse_response(payload: dict[str, Any], model: str) -> Transcription:
    """Parse the DashScope-native ASR response into a :class:`Transcription`.

    The service returns the same structure at the top level and under
    ``output``. Sentence-level timing lives in ``sentence`` (single) or
    ``sentences`` (list) with ``begin_time``/``end_time`` and optional
    ``words[].start``/``end``.
    """
    output_node = payload.get("output")
    node: dict[str, Any] = output_node if isinstance(output_node, dict) else payload
    text = str(node.get("text") or payload.get("text") or "")
    request_id = str(payload.get("request_id") or node.get("request_id") or "")

    sentences: list[Sentence] = []
    raw_sentences: list[Any] | None = node.get("sentences") or payload.get("sentences")
    single = node.get("sentence")
    if raw_sentences is None and isinstance(single, dict):
        # Single-sentence shape.
        raw_sentences = [single]

    for raw in raw_sentences or []:
        if not isinstance(raw, dict):
            continue
        raw_words = raw.get("words") or []
        scale = _time_scale(
            [raw.get("begin_time"), raw.get("end_time")]
            + [w.get("start") or w.get("begin_time") for w in raw_words if isinstance(w, dict)]
            + [w.get("end") or w.get("end_time") for w in raw_words if isinstance(w, dict)]
        )
        words = [
            Word(
                text=str(w.get("text") or w.get("word") or ""),
                start_s=_as_float(w.get("start") or w.get("begin_time")),
                end_s=_as_float(w.get("end") or w.get("end_time")),
            )
            for w in raw_words
            if isinstance(w, dict)
        ]
        for word in words:
            if word.start_s is not None:
                word.start_s *= scale
            if word.end_s is not None:
                word.end_s *= scale
        begin_s = _as_float(raw.get("begin_time"))
        end_s = _as_float(raw.get("end_time"))
        sentences.append(
            Sentence(
                text=str(raw.get("text") or ""),
                begin_s=begin_s * scale if begin_s is not None else None,
                end_s=end_s * scale if end_s is not None else None,
                words=words,
            )
        )

    if not sentences and text:
        sentences.append(Sentence(text=text))
    return Transcription(text=text, sentences=sentences, model=model, request_id=request_id)


def transcribe_audio(path: str | Path) -> Transcription:
    """Transcribe one local audio/video file through Qwen Cloud.

    The audio bytes are sent as a base64 data URI (DashScope native format).
    Raises :class:`QwenCloudError` on auth/transport errors or when the service
    returns an error payload; an *empty* transcript from the service is passed
    through as an empty :class:`Transcription` and callers may decide whether
    it is legitimate (silence) or suspect.
    """
    audio_path = Path(path)
    key = _api_key()  # config errors first: auth is more fundamental than a missing file
    if not audio_path.is_file():
        raise QwenCloudError(f"Audio file not found: {audio_path}")

    base = _base_url()
    model = os.getenv("LACLAUGPT_QWENCLOUD_ASR_MODEL") or DEFAULT_ASR_MODEL
    # The DashScope native generation endpoint lives on the host, not under the
    # OpenAI-compatible /compatible-mode/v1 suffix.
    host = base.rsplit("/compatible-mode", 1)[0]
    endpoint = host + "/api/v1/services/aigc/multimodal-generation/generation"

    audio_b64 = base64.b64encode(audio_path.read_bytes()).decode("ascii")
    body = {
        "model": model,
        "input": {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_audio", "audio": f"data:audio/x-wav;base64,{audio_b64}"}
                    ],
                }
            ]
        },
        "parameters": {"format": "wav", "sample_rate": 16000},
    }
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(body).encode("utf-8"),
        method="POST",
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "X-DashScope-SSE": "disable",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=int(os.getenv("LACLAUGPT_QWENCLOUD_TIMEOUT", "120"))) as resp:
            payload: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", "replace")
        raise QwenCloudError(f"Qwen Cloud ASR HTTP {exc.code}: {raw[:500]}") from exc
    except urllib.error.URLError as exc:
        raise QwenCloudError(f"Qwen Cloud ASR transport error: {exc}") from exc

    if isinstance(payload, dict) and payload.get("code"):
        raise QwenCloudError(
            f"Qwen Cloud ASR error {payload.get('code')}: {payload.get('message', '')[:500]}"
        )
    return _parse_response(payload, model)


# --------------------------------------------------------------------------
# OpenAI-compatible multimodal chat (Step 2: whole-video analysis)


def chat_video(
    video_path: str | Path,
    *,
    system_prompt: str,
    user_prompt: str,
    model: str | None = None,
    fps: int = 2,
    max_tokens: int | None = None,
) -> str:
    """Analyse one whole video through the OpenAI-compatible chat endpoint.

    The video is sent as a base64 ``video_url`` data URI (the format the Qwen
    Cloud OpenAI-compatible endpoint accepts; verified live 2026-12-05 with a
    synthetic MP4 on ``qwen3.8-flash``). ``system_prompt`` carries the
    human-written methodological prompt; ``user_prompt`` carries the readable
    preprocessing context (transcript, metadata, main text). Returns the
    assistant's text. Raises :class:`QwenCloudError` on config/transport/
    service errors.

    Model resolution: ``model`` argument, else ``LACLAUGPT_QWENCLOUD_CHAT_MODEL``,
    else ``qwen3.8-flash``. If ``enable_thinking`` is not explicitly disabled
    through ``LACLAUGPT_QWENCLOUD_ENABLE_THINKING``, thinking is kept off for
    readable step output (mirrors the human ``laclaugpt_multimodal.py`` probe).
    """
    video_path = Path(video_path)
    key = _api_key()  # config errors first (documented in transcribe_audio)
    if not video_path.is_file():
        raise QwenCloudError(f"Video file not found: {video_path}")

    base = _base_url()
    resolved_model = model or os.getenv("LACLAUGPT_QWENCLOUD_CHAT_MODEL") or DEFAULT_CHAT_MODEL
    endpoint = base + "/chat/completions"

    video_b64 = base64.b64encode(video_path.read_bytes()).decode("ascii")
    content: list[dict[str, Any]] = [
        {
            "type": "video_url",
            "video_url": {"url": f"data:video/mp4;base64,{video_b64}"},
            "fps": fps,
        },
        {"type": "text", "text": user_prompt},
    ]
    body: dict[str, Any] = {
        "model": resolved_model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content},
        ],
    }
    if max_tokens is not None:
        body["max_tokens"] = max_tokens
    if os.getenv("LACLAUGPT_QWENCLOUD_ENABLE_THINKING", "").lower() not in ("1", "true", "yes"):
        body["extra_body"] = {"enable_thinking": False}

    req = urllib.request.Request(
        endpoint,
        data=json.dumps(body).encode("utf-8"),
        method="POST",
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=int(os.getenv("LACLAUGPT_QWENCLOUD_TIMEOUT", "300"))) as resp:
            payload: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", "replace")
        raise QwenCloudError(f"Qwen Cloud chat HTTP {exc.code}: {raw[:500]}") from exc
    except urllib.error.URLError as exc:
        raise QwenCloudError(f"Qwen Cloud chat transport error: {exc}") from exc

    if isinstance(payload, dict) and payload.get("error"):
        raise QwenCloudError(
            f"Qwen Cloud chat error {payload['error'].get('code', '')}: "
            f"{payload['error'].get('message', '')[:500]}"
        )
    try:
        return payload["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise QwenCloudError(f"Unexpected chat response shape: {str(payload)[:300]}") from exc


def chat_image(
    image_path: str | Path,
    *,
    system_prompt: str,
    user_prompt: str,
    model: str | None = None,
    max_tokens: int | None = None,
) -> str:
    """Analyse one image through the OpenAI-compatible chat endpoint.

    The image is sent as a base64 ``image_url`` data URI (Step 3: individual
    image attachments and video frames). ``system_prompt`` carries the
    human-written methodological prompt; ``user_prompt`` carries the supplied
    context. Returns the assistant's text.

    Model resolution matches :func:`chat_video` (``model`` argument, else
    ``LACLAUGPT_QWENCLOUD_CHAT_MODEL``, else ``qwen3.8-flash``).
    """
    image_path = Path(image_path)
    key = _api_key()  # config errors first (documented in transcribe_audio)
    if not image_path.is_file():
        raise QwenCloudError(f"Image file not found: {image_path}")

    base = _base_url()
    resolved_model = model or os.getenv("LACLAUGPT_QWENCLOUD_CHAT_MODEL") or DEFAULT_CHAT_MODEL
    endpoint = base + "/chat/completions"

    image_b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    content: list[dict[str, Any]] = [
        {
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"},
        },
        {"type": "text", "text": user_prompt},
    ]
    body: dict[str, Any] = {
        "model": resolved_model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content},
        ],
    }
    if max_tokens is not None:
        body["max_tokens"] = max_tokens
    if os.getenv("LACLAUGPT_QWENCLOUD_ENABLE_THINKING", "").lower() not in ("1", "true", "yes"):
        body["extra_body"] = {"enable_thinking": False}

    req = urllib.request.Request(
        endpoint,
        data=json.dumps(body).encode("utf-8"),
        method="POST",
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=int(os.getenv("LACLAUGPT_QWENCLOUD_TIMEOUT", "300"))) as resp:
            payload: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", "replace")
        raise QwenCloudError(f"Qwen Cloud chat HTTP {exc.code}: {raw[:500]}") from exc
    except urllib.error.URLError as exc:
        raise QwenCloudError(f"Qwen Cloud chat transport error: {exc}") from exc

    if isinstance(payload, dict) and payload.get("error"):
        raise QwenCloudError(
            f"Qwen Cloud chat error {payload['error'].get('code', '')}: "
            f"{payload['error'].get('message', '')[:500]}"
        )
    try:
        return payload["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise QwenCloudError(f"Unexpected chat response shape: {str(payload)[:300]}") from exc