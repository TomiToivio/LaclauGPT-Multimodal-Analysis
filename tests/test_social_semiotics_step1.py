"""Functionality tests for the standalone social semiotics Step 1 (issue #436).

Tests cover *functionality*, not issue numbers: attachment classification,
metadata rendering, PDF text extraction (with a tiny synthetic PDF), the
ASR response parser, transport error handling, and the end-to-end
``preprocess_one`` flow with an injectable fake transcriber. No network
access, no real credentials, no private material.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import pytest

from social_semiotics import qwencloud
from social_semiotics.qwencloud import (
    QwenCloudError,
    Sentence,
    Transcription,
    _parse_response,
    transcribe_audio,
)
from social_semiotics.step_1_preprocess import (
    extract_text_with_pdf_library,
    kind_of,
    main,
    preprocess_one,
    render_metadata,
)

# ---------------------------------------------------------------- fixtures


def make_tiny_pdf(path: Path, text: str = "Hello social semiotics fixture") -> Path:
    """Write a minimal single-page PDF whose visible text is ``text``.

    Hand-rolled so the test has no dependency besides pypdf itself: a tiny
    content stream draws the text and a small xref table keeps pypdf happy.
    """
    content = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode("ascii")
    objects = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Contents 5 0 R /Resources << /Font << /F1 4 0 R >> >> >> endobj\n",
        b"4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
        b"5 0 obj << /Length %d >> stream\n" % len(content) + content + b"\nendstream endobj\n",
    ]
    bytes_ = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(bytes_))
        bytes_ += obj
    xref_pos = len(bytes_)
    bytes_ += b"xref\n0 6\n0000000000 65535 f \n"
    for off in offsets[1:]:
        bytes_ += f"{off:010d} 00000 n \n".encode("ascii")
    bytes_ += (
        b"trailer << /Size 6 /Root 1 0 R >>\nstartxref\n" + str(xref_pos).encode("ascii") + b"\n%%EOF\n"
    )
    path.write_bytes(bytes_)
    return path


@pytest.fixture()
def pdf_fixture(tmp_path: Path) -> Path:
    return make_tiny_pdf(tmp_path / "note.pdf")


# ------------------------------------------------- classification


def test_kind_of_classifies_common_attachments():
    assert kind_of(Path("a.mp4")) == "video"
    assert kind_of(Path("a.MP4")) == "video"
    assert kind_of(Path("a.mp3")) == "audio"
    assert kind_of(Path("a.wav")) == "audio"
    assert kind_of(Path("a.png")) == "image"
    assert kind_of(Path("a.JPG")) == "image"
    assert kind_of(Path("a.pdf")) == "pdf"
    assert kind_of(Path("a.txt")) == "text"
    assert kind_of(Path("a.xyz")) == "unsupported"


def test_kind_of_is_case_insensitive():
    assert kind_of(Path("CLIP.MP4")) == "video"
    assert kind_of(Path("CLIP.MP3")) == "audio"


# ------------------------------------------------- metadata rendering


def test_render_metadata_flattens_nested_dict():
    rendered = render_metadata({"author": "synthetic@example.com", "views": 12, "nested": {"a": 1}})
    assert "author: synthetic@example.com" in rendered
    assert "views: 12" in rendered
    assert "nested:" in rendered
    assert "a: 1" in rendered


def test_render_metadata_enumerates_lists():
    rendered = render_metadata({"tags": ["freedom", "democracy"]})
    assert "- freedom" in rendered
    assert "- democracy" in rendered


def test_render_metadata_handles_primitive_top_level():
    assert render_metadata("just text") == "just text"
    assert render_metadata(True) == "true"
    assert render_metadata(None) == ""


# ------------------------------------------------- PDF extraction


def test_extract_pdf_text_reads_synthetic_pdf(pdf_fixture: Path):
    assert "Hello social semiotics fixture" in extract_text_with_pdf_library(pdf_fixture)


def test_extract_pdf_text_empty_page(tmp_path: Path):
    # A PDF with no text stream should return empty rather than raise.
    pdf = make_tiny_pdf(tmp_path / "empty.pdf", text="")
    extracted = extract_text_with_pdf_library(pdf)
    assert isinstance(extracted, str)


# ------------------------------------------------- ASR response parsing


def test_parse_response_single_sentence_shape():
    payload = {
        "request_id": "req-1",
        "output": {
            "sentence": {"sentence_id": 0, "begin_time": 0.0, "end_time": 2.5,
                         "text": "hello there", "words": [
                             {"text": "hello", "start": 0.0, "end": 0.4},
                             {"text": "there", "start": 0.5, "end": 1.0},
                         ]},
            "text": "hello there",
        },
    }
    tr = _parse_response(payload, "probe-model")
    assert tr.text == "hello there"
    assert tr.model == "probe-model"
    assert tr.request_id == "req-1"
    assert len(tr.sentences) == 1
    assert tr.sentences[0].begin_s == 0.0
    assert tr.sentences[0].end_s == 2.5
    assert [w.text for w in tr.sentences[0].words] == ["hello", "there"]
    assert "hello there" in tr.as_readable_text()
    assert "0.00" in tr.as_readable_text()


def test_parse_response_sentences_list_shape():
    payload = {
        "output": {
            "sentences": [
                {"text": "first", "begin_time": 0.0, "end_time": 1.0},
                {"text": "second", "begin_time": 1.2, "end_time": 2.0},
            ],
        },
    }
    tr = _parse_response(payload, "m")
    assert [s.text for s in tr.sentences] == ["first", "second"]
    assert "first" in tr.as_readable_text()
    assert "second" in tr.as_readable_text()


def test_parse_response_error_code_returns_empty():
    payload = {"code": "InvalidParameter", "message": "boom"}
    tr = _parse_response(payload, "m")
    assert tr.text == ""


def test_parse_response_millisecond_timestamps_normalized_to_seconds():
    # Verified live 2026-12-05: DashScope-native ASR returns ms timestamps.
    payload = {
        "output": {
            "sentence": {
                "begin_time": 1240,
                "end_time": 8240,
                "text": "100019021001803",
                "words": [
                    {"text": "1", "begin_time": 1240, "end_time": 1840, "fixed": True},
                ],
            },
            "text": "100019021001803",
        },
    }
    tr = _parse_response(payload, "m")
    assert tr.sentences[0].begin_s == pytest.approx(1.24)
    assert tr.sentences[0].end_s == pytest.approx(8.24)
    assert tr.sentences[0].words[0].start_s == pytest.approx(1.24)
    assert tr.sentences[0].words[0].end_s == pytest.approx(1.84)
    assert "[   1.24s" in tr.as_readable_text()


def test_parse_response_seconds_timestamps_untouched():
    payload = {
        "output": {
            "sentence": {"begin_time": 0.5, "end_time": 2.0, "text": "ok"},
        },
    }
    tr = _parse_response(payload, "m")
    assert tr.sentences[0].begin_s == pytest.approx(0.5)
    assert tr.sentences[0].end_s == pytest.approx(2.0)


def test_transcription_readable_falls_back_to_plain_text():
    tr = Transcription(text="plain", sentences=[])
    assert tr.as_readable_text() == "plain"


# ------------------------------------------------- ASR transport


def test_transcribe_audio_missing_file(tmp_path, monkeypatch):
    # Auth is checked first by design; give the test a key so the file check
    # is what fires (works in key-less CI).
    monkeypatch.setenv("DASHSCOPE_API_KEY", "sk-test")
    with pytest.raises(QwenCloudError, match="not found"):
        transcribe_audio(tmp_path / "nope.wav")


def test_transcribe_audio_requires_key(monkeypatch):
    monkeypatch.delenv("LACLAUGPT_QWENCLOUD_API_KEY", raising=False)
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    with pytest.raises(QwenCloudError, match="API key"):
        transcribe_audio(Path("/tmp/probe-unused.wav"))


class _FakeResponse:
    def __init__(self, payload: dict):
        self._payload = payload

    def read(self) -> bytes:
        return json.dumps(self._payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _FakeUrlopen:
    """Replaces urllib.request.urlopen for ASR transport tests."""

    def __init__(self, payload: dict | None = None, status: int = 200, message: str = ""):
        self._payload = payload
        self._status = status
        self._message = message
        self.calls: list[tuple[str, dict]] = []

    def __call__(self, request, timeout=None):
        self.calls.append((request.full_url, json.loads(request.data)))
        if self._payload is not None:
            return _FakeResponse(self._payload)
        err = qwencloud.urllib.error.HTTPError(
            request.full_url, self._status, self._message, None, None
        )
        raise err


def test_transcribe_audio_builds_dashscope_request_and_parses(monkeypatch, tmp_path):
    wav = tmp_path / "clip.wav"
    wav.write_bytes(b"\x00\x01\x02\x03")
    fake = _FakeUrlopen({"output": {"sentence": {"text": "ok", "begin_time": 0.0, "end_time": 1.0},
                                    "text": "ok"}})
    monkeypatch.setattr(qwencloud.urllib.request, "urlopen", fake)
    monkeypatch.setenv("DASHSCOPE_API_KEY", "sk-test")
    monkeypatch.setenv("DASHSCOPE_BASE_URL", "https://example.maas.qwencloudapi.com/compatible-mode/v1")

    tr = transcribe_audio(wav)

    assert tr.text == "ok"
    assert len(fake.calls) == 1
    url, body = fake.calls[0]
    assert url == "https://example.maas.qwencloudapi.com/api/v1/services/aigc/multimodal-generation/generation"
    assert body["model"] == qwencloud.DEFAULT_ASR_MODEL
    assert body["input"]["messages"][0]["content"][0]["type"] == "input_audio"
    # audio must be a base64 data URI (no bare local path crossing the wire)
    assert body["input"]["messages"][0]["content"][0]["audio"].startswith("data:audio/x-wav;base64,")
    assert base64.b64decode(body["input"]["messages"][0]["content"][0]["audio"].split(",", 1)[1]) == b"\x00\x01\x02\x03"


def test_transcribe_audio_http_error_raises(monkeypatch, tmp_path):
    wav = tmp_path / "clip.wav"
    wav.write_bytes(b"abc")
    fake = _FakeUrlopen(status=401, message="Unauthorized")
    monkeypatch.setattr(qwencloud.urllib.request, "urlopen", fake)
    monkeypatch.setenv("DASHSCOPE_API_KEY", "sk-test")

    with pytest.raises(QwenCloudError, match="401"):
        transcribe_audio(wav)


# ------------------------------------------------- end-to-end preprocess_one


def _fake_transcriber(path: Path) -> Transcription:
    return Transcription(
        text="synthetic transcript",
        model="fake-asr",
        sentences=[Sentence(text="synthetic transcript", begin_s=0.0, end_s=3.0)],
    )


def test_preprocess_one_sync_backend_dict_wrapper_carries_text(tmp_path):
    # The sync backend (QWEN_ASR_BACKEND=sync) returns a {"transcripts": ...}
    # wrapper; the result dict must expose the readable text too.
    post = tmp_path / "post"
    post.mkdir()
    (post / "voice.mp3").write_bytes(b"fake-mp3")

    out = tmp_path / "out.md"
    results = preprocess_one(
        post,
        output=out,
        transcribe=lambda path: {"transcripts": "[   0.84s ->   11.98s] okay"},
    )
    assert results["transcripts"][0]["text"] == "[   0.84s ->   11.98s] okay"
    assert "okay" in out.read_text(encoding="utf-8")


def test_preprocess_one_handles_present_and_absent_modalities(tmp_path):
    post = tmp_path / "post"
    post.mkdir()
    make_tiny_pdf(post / "note.pdf")
    (post / "voice.mp3").write_bytes(b"fake-mp3")
    (post / "img.png").write_bytes(b"fake-png")
    (post / "caption.txt").write_text("a caption", encoding="utf-8")
    # deliberately absent attachment type: no video file exists

    out = tmp_path / "out.md"
    results = preprocess_one(
        post,
        output=out,
        metadata={"author": "synthetic@example.com"},
        main_text="the post's own text",
        transcribe=_fake_transcriber,
    )

    assert results["attachments"]["note.pdf"] == "pdf"
    assert results["attachments"]["voice.mp3"] == "audio"
    assert results["attachments"]["img.png"] == "image"
    assert results["attachments"]["caption.txt"] == "text"
    assert out.exists()
    text = out.read_text(encoding="utf-8")
    assert "Hello social semiotics fixture" in text
    assert "synthetic transcript" in text
    assert "the post's own text" in text
    assert "author: synthetic@example.com" in text
    assert "voice.mp3" in text


def test_preprocess_one_transcription_error_is_reported_not_fatal(tmp_path):
    post = tmp_path / "post"
    post.mkdir()
    (post / "noise.mp3").write_bytes(b"x")

    def broken(path):
        raise QwenCloudError("service said no")

    out = tmp_path / "out.md"
    results = preprocess_one(post, output=out, transcribe=broken)
    text = out.read_text(encoding="utf-8")
    assert "transcription error: service said no" in text
    assert "error" in results["transcripts"][0]


def test_preprocess_one_empty_dir_ok(tmp_path):
    post = tmp_path / "empty"
    post.mkdir()
    out = tmp_path / "out.md"
    results = preprocess_one(post, output=out, transcribe=_fake_transcriber)
    assert results["attachments"] == {}
    assert out.exists()


def test_render_metadata_does_not_invent_schema_for_arbitrary_json(tmp_path):
    # Arbitrary JSON value (list of objects) must render without crashing.
    rendered = render_metadata([{"k": 1}, {"k": 2}])
    assert "k: 1" in rendered
    assert "k: 2" in rendered


def test_legacy_cli_metadata_pdf_text(tmp_path, capsys):
    """The documented local invocation — ``--text --pdf --metadata`` with no key — works.

    Regression for issue #436: ``main()`` read ``args.metadata.read_text`` while
    argparse hands out a ``str``, so every metadata-flag run crashed after the PDFs.
    """
    pdf = make_tiny_pdf(tmp_path / "note.pdf", text="The panel says no.")
    meta = tmp_path / "meta.json"
    meta.write_text(json.dumps({"author": "synthetic@example.com", "nested": {"a": 1}}),
                    encoding="utf-8")
    rc = main(["--text", "Main post text.", "--pdf", str(pdf), "--metadata", str(meta)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "Source text:\nMain post text." in out
    assert '"author": "synthetic@example.com"' in out
    assert "The panel says no." in out