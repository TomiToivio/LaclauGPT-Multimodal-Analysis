"""Functionality tests for the standalone social semiotics Step 2 (issue #436).

Tests cover *functionality*, not issue numbers: prompt loading preserves the
human-written methodological text, user-prompt assembly renders metadata and
transcript without inventing a schema, the whole-video analyser builds the
Qwen Cloud chat request (base64 video_url data URI), error handling, and the
skip-without-video behaviour. No network access, no real credentials, no
private material.
"""

from __future__ import annotations

import json

import pytest

from social_semiotics import qwencloud
from social_semiotics.qwencloud import QwenCloudError, chat_video
from social_semiotics.step_2_video_analysis import (
    analyze_video,
    build_user_prompt,
    load_system_prompt,
)

# ------------------------------------------------- fixtures / fakes


def _fake_analyser(*, returns: str = "fake analysis text", error: Exception | None = None):
    """Return an injectable analyser that records the call it received."""

    def analyser(video_path, *, system_prompt, user_prompt, model=None):
        analyser.calls.append(
            {"video": str(video_path), "system_prompt": system_prompt, "user_prompt": user_prompt, "model": model}
        )
        if error is not None:
            raise error
        return returns

    analyser.calls = []  # type: ignore[attr-defined]
    return analyser


def _fake_urlopen(payload: dict, status: int = 200, message: str = ""):
    """Capture the request and return a canned JSON response body."""

    class _FakeResponse:
        def __init__(self, payload):
            self._payload = payload

        def read(self) -> bytes:
            return json.dumps(self._payload).encode("utf-8")

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    class _FakeUrlopen:
        def __init__(self):
            self.calls: list[tuple[str, str]] = []

        def __call__(self, request, timeout=None):
            self.calls.append((request.full_url, json.dumps(json.loads(request.data))))
            if status != 200:
                err = qwencloud.urllib.error.HTTPError(
                    request.full_url, status, message, None, None
                )
                raise err
            return _FakeResponse(payload)

    return _FakeUrlopen()


# ------------------------------------------------- prompt preservation


def test_system_prompt_matches_human_markdown():
    """The module must load the human-written prompt verbatim from the repo."""
    prompt = load_system_prompt()
    assert prompt.startswith("### System Prompt")
    assert "Gunther Kress's Multimodality (2010)" in prompt
    assert "Moreno Barreneche" in prompt
    assert "Do not conduct a comprehensive Laclauian discourse analysis" in prompt


def test_system_prompt_falls_back_when_file_missing(tmp_path, monkeypatch):
    import social_semiotics.step_2_video_analysis as mod

    monkeypatch.setattr(mod, "PROMPT_PATH", tmp_path / "nope.md")
    prompt = load_system_prompt()
    assert "### System Prompt" in prompt
    assert "multimodal social semiotics" in prompt


# ------------------------------------------------- user prompt assembly


def test_build_user_prompt_renders_metadata_and_transcript():
    prompt = build_user_prompt(
        transcript="[0.00s -> 2.00s] hello",
        main_text="the post's own text",
        metadata={"author": "synthetic@example.com", "nested": {"a": 1}},
    )
    assert "Main text of the post" in prompt
    assert "the post's own text" in prompt
    assert "Timestamped transcript" in prompt
    assert "[0.00s -> 2.00s] hello" in prompt
    assert "author: synthetic@example.com" in prompt
    assert "nested:" in prompt
    assert "a: 1" in prompt


def test_build_user_prompt_omits_absent_materials():
    prompt = build_user_prompt()
    assert "No additional source material" in prompt


def test_build_user_prompt_metadata_rendered_without_schema():
    prompt = build_user_prompt(metadata=[{"k": 1}, {"k": 2}])
    assert "k: 1" in prompt
    assert "k: 2" in prompt


# ------------------------------------------------- whole-video analyser


def test_analyze_video_missing_file_reports(monkeypatch):
    monkeypatch.setenv("DASHSCOPE_API_KEY", "sk-test")
    with pytest.raises(QwenCloudError, match="not found"):
        analyze_video("/nonexistent/nope.mp4", analyser=_fake_analyser())


def test_analyze_video_injects_prompt_and_context(tmp_path):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake-video-bytes")
    analyser = _fake_analyser(returns="analysis")
    out = analyze_video(
        video,
        transcript="[0s] hello",
        main_text="caption",
        metadata={"views": 3},
        system_prompt="HUMAN PROMPT",
        analyser=analyser,
    )
    assert out == "analysis"
    call = analyser.calls[0]
    assert call["system_prompt"] == "HUMAN PROMPT"
    assert "hello" in call["user_prompt"]
    assert "caption" in call["user_prompt"]
    assert str(video) == call["video"]


def test_chat_video_builds_openai_compatible_request(monkeypatch, tmp_path):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"\x00\x01\x02\x03")
    fake = _fake_urlopen({"choices": [{"message": {"content": "the analysis"}}]})
    monkeypatch.setattr(qwencloud.urllib.request, "urlopen", fake)
    monkeypatch.setenv("DASHSCOPE_API_KEY", "sk-test")
    monkeypatch.setenv("DASHSCOPE_BASE_URL", "https://example.maas.qwencloudapi.com/compatible-mode/v1")

    result = chat_video(video, system_prompt="SYS", user_prompt="USER", fps=3)

    assert result == "the analysis"
    assert len(fake.calls) == 1
    url, raw = fake.calls[0]
    assert url.endswith("/chat/completions")
    body = json.loads(raw)
    assert body["model"] == qwencloud.DEFAULT_CHAT_MODEL
    assert body["messages"][0] == {"role": "system", "content": "SYS"}
    user_content = body["messages"][1]["content"]
    assert user_content[0]["type"] == "video_url"
    assert user_content[0]["fps"] == 3
    assert user_content[0]["video_url"]["url"].startswith("data:video/mp4;base64,")
    assert user_content[1] == {"type": "text", "text": "USER"}
    # no bare local path crosses the wire
    assert "clip.mp4" not in user_content[0]["video_url"]["url"]


def test_chat_video_model_override(monkeypatch, tmp_path):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"abc")
    fake = _fake_urlopen({"choices": [{"message": {"content": "x"}}]})
    monkeypatch.setattr(qwencloud.urllib.request, "urlopen", fake)
    monkeypatch.setenv("DASHSCOPE_API_KEY", "sk-test")
    monkeypatch.setenv("DASHSCOPE_BASE_URL", "https://example.maas.qwencloudapi.com/compatible-mode/v1")

    chat_video(video, system_prompt="S", user_prompt="U", model="custom-model")
    body = json.loads(fake.calls[0][1])
    assert body["model"] == "custom-model"


def test_chat_video_http_error_raises(monkeypatch, tmp_path):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"abc")
    fake = _fake_urlopen({}, status=401, message="Unauthorized")
    monkeypatch.setattr(qwencloud.urllib.request, "urlopen", fake)
    monkeypatch.setenv("DASHSCOPE_API_KEY", "sk-test")

    with pytest.raises(QwenCloudError, match="401"):
        chat_video(video, system_prompt="S", user_prompt="U")


def test_chat_video_service_error_raises(monkeypatch, tmp_path):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"abc")
    fake = _fake_urlopen({"error": {"code": "InvalidParameter", "message": "boom"}})
    monkeypatch.setattr(qwencloud.urllib.request, "urlopen", fake)
    monkeypatch.setenv("DASHSCOPE_API_KEY", "sk-test")

    with pytest.raises(QwenCloudError, match="boom"):
        chat_video(video, system_prompt="S", user_prompt="U")


def test_chat_video_unexpected_shape_raises(monkeypatch, tmp_path):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"abc")
    fake = _fake_urlopen({"choices": []})
    monkeypatch.setattr(qwencloud.urllib.request, "urlopen", fake)
    monkeypatch.setenv("DASHSCOPE_API_KEY", "sk-test")

    with pytest.raises(QwenCloudError, match="Unexpected chat response"):
        chat_video(video, system_prompt="S", user_prompt="U")


# ------------------------------------------------- CLI skip behaviour


def test_main_skips_without_video(tmp_path, capsys):
    from social_semiotics.step_2_video_analysis import main

    rc = main(["--output", str(tmp_path / "out.md")])
    assert rc == 0
    assert "skipped" in capsys.readouterr().out.lower()
    assert not (tmp_path / "out.md").exists()


def test_main_skips_missing_video_file(tmp_path, capsys):
    from social_semiotics.step_2_video_analysis import main

    rc = main(["--video", str(tmp_path / "nope.mp4"), "--output", str(tmp_path / "out.md")])
    assert rc == 0
    assert "skipped" in capsys.readouterr().out.lower()


def test_main_writes_analysis_with_fake_transport(monkeypatch, tmp_path):
    from social_semiotics.step_2_video_analysis import main

    video = tmp_path / "clip.mp4"
    video.write_bytes(b"abc")
    out = tmp_path / "analysis.md"
    transcript = tmp_path / "preprocessed.md"
    transcript.write_text("[0.00s] synthetic spoken text", encoding="utf-8")
    metadata = tmp_path / "post.json"
    metadata.write_text(json.dumps({"author": "syntehtic@example.com"}), encoding="utf-8")

    fake = _fake_urlopen({"choices": [{"message": {"content": "A chronological analysis."}}]})
    monkeypatch.setattr(qwencloud.urllib.request, "urlopen", fake)
    monkeypatch.setenv("DASHSCOPE_API_KEY", "sk-test")
    monkeypatch.setenv("DASHSCOPE_BASE_URL", "https://example.maas.qwencloudapi.com/compatible-mode/v1")

    rc = main(["--video", str(video), "--transcript", str(transcript),
               "--metadata", str(metadata), "--output", str(out)])
    assert rc == 0
    text = out.read_text(encoding="utf-8")
    assert "A chronological analysis." in text
    assert "Source video" in text
    # metadata and transcript are context for the model, captured on the wire,
    # not duplicated into the analysis document
    body = json.loads(fake.calls[0][1])
    sent_context = " ".join(
        part.get("text", "") for part in body["messages"][1]["content"] if part["type"] == "text"
    )
    assert "syntehtic@example.com" in sent_context
    assert "synthetic spoken text" in sent_context