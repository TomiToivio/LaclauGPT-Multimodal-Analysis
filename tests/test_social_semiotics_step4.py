"""Functionality tests for the standalone social semiotics Step 4 (issue #436).

Tests cover *functionality*, not issue numbers: prompt preservation, source
material assembly (including text-only support), the synthesizer, the
text-only chat request shape, error handling. No network access, no real
credentials, no private material.
"""

from __future__ import annotations

import json

import pytest

from social_semiotics import qwencloud
from social_semiotics.qwencloud import QwenCloudError, chat_text
from social_semiotics.step_4_social_semiotics import (
    build_user_prompt,
    load_system_prompt,
    synthesize,
)


def _fake_analyser(*, returns: str = "synthesis", error: Exception | None = None):
    def analyser(system_prompt, user_prompt, *, model=None):
        analyser.calls.append({"system_prompt": system_prompt, "user_prompt": user_prompt, "model": model})
        if error is not None:
            raise error
        return returns

    analyser.calls = []  # type: ignore[attr-defined]
    return analyser


def _fake_urlopen(payload: dict, status: int = 200, message: str = ""):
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
    prompt = load_system_prompt()
    assert prompt.startswith("### System Prompt")
    assert "Multimodal Social Semiotic Analysis of Populism" in prompt
    assert "Ernesto Laclau's discourse-theoretical understanding" in prompt
    assert "TikTok-specific conventions" in prompt


def test_system_prompt_falls_back_when_file_missing(tmp_path, monkeypatch):
    import social_semiotics.step_4_social_semiotics as mod

    monkeypatch.setattr(mod, "PROMPT_PATH", tmp_path / "nope.md")
    prompt = load_system_prompt()
    assert "### System Prompt" in prompt
    assert "Populism is not synonymous with nationalism" in prompt


# ------------------------------------------------- user prompt assembly


def test_build_user_prompt_includes_all_materials():
    prompt = build_user_prompt(
        main_text="caption",
        metadata={"author": "synthetic@example.com"},
        transcript="[0.00s] hello",
        video_analysis="chronological analysis",
        frame_analyses=["frame one", "frame two"],
    )
    assert "MAIN TEXT" in prompt and "caption" in prompt
    assert "METADATA" in prompt and "author: synthetic@example.com" in prompt
    assert "TIMESTAMPED TRANSCRIPT" in prompt and "[0.00s] hello" in prompt
    assert "CHRONOLOGICAL VIDEO ANALYSIS" in prompt
    assert "FRAME ANALYSES" in prompt
    assert "frame one" in prompt and "frame two" in prompt


def test_build_user_prompt_text_only():
    # The issue: support text-only and other non-video material as well.
    prompt = build_user_prompt(main_text="just text", metadata={"views": 1})
    assert "just text" in prompt
    assert "views: 1" in prompt
    assert "TRANSCRIPT" not in prompt
    assert "VIDEO" not in prompt
    assert "FRAME" not in prompt


def test_build_user_prompt_omits_all_empty():
    assert build_user_prompt() == "No source material was supplied."


# ------------------------------------------------- synthesizer


def test_synthesize_passes_human_prompt_and_materials():
    analyser = _fake_analyser(returns="the synthesis")
    out = synthesize(
        main_text="caption",
        transcript="[0.00s] hello",
        system_prompt="HUMAN PROMPT",
        analyser=analyser,
    )
    assert out == "the synthesis"
    call = analyser.calls[0]
    assert call["system_prompt"] == "HUMAN PROMPT"
    assert "caption" in call["user_prompt"]
    assert "[0.00s] hello" in call["user_prompt"]


def test_synthesize_text_only_without_media():
    analyser = _fake_analyser(returns="text-only synthesis")
    out = synthesize(main_text="one post, no media at all", analyser=analyser)
    assert out == "text-only synthesis"
    call = analyser.calls[0]
    assert "one post, no media at all" in call["user_prompt"]
    assert "FRAME" not in call["user_prompt"]


# ------------------------------------------------- text chat transport


def test_chat_text_builds_plain_text_request(monkeypatch):
    fake = _fake_urlopen({"choices": [{"message": {"content": "synthesis"}}]})
    monkeypatch.setattr(qwencloud.urllib.request, "urlopen", fake)
    monkeypatch.setenv("DASHSCOPE_API_KEY", "sk-test")
    monkeypatch.setenv("DASHSCOPE_BASE_URL", "https://example.maas.qwencloudapi.com/compatible-mode/v1")

    result = chat_text("SYS", "USER")

    assert result == "synthesis"
    assert len(fake.calls) == 1
    url, raw = fake.calls[0]
    assert url.endswith("/chat/completions")
    body = json.loads(raw)
    assert body["model"] == qwencloud.DEFAULT_CHAT_MODEL
    assert body["messages"][0] == {"role": "system", "content": "SYS"}
    assert body["messages"][1] == {"role": "user", "content": "USER"}


def test_chat_text_http_error_raises(monkeypatch):
    fake = _fake_urlopen({}, status=401, message="Unauthorized")
    monkeypatch.setattr(qwencloud.urllib.request, "urlopen", fake)
    monkeypatch.setenv("DASHSCOPE_API_KEY", "sk-test")

    with pytest.raises(QwenCloudError, match="401"):
        chat_text("S", "U")


def test_chat_text_service_error_raises(monkeypatch):
    fake = _fake_urlopen({"error": {"code": "InvalidParameter", "message": "boom"}})
    monkeypatch.setattr(qwencloud.urllib.request, "urlopen", fake)
    monkeypatch.setenv("DASHSCOPE_API_KEY", "sk-test")

    with pytest.raises(QwenCloudError, match="boom"):
        chat_text("S", "U")


# ------------------------------------------------- CLI


def test_main_writes_synthesis_with_fake_transport(monkeypatch, tmp_path):
    from social_semiotics.step_4_social_semiotics import main

    out = tmp_path / "out.md"
    meta = tmp_path / "post.json"
    meta.write_text(json.dumps({"author": "syntehtic@example.com"}), encoding="utf-8")
    transcript = tmp_path / "preprocessed.md"
    transcript.write_text("[0.00s] synthetic spoken text", encoding="utf-8")

    fake = _fake_urlopen({"choices": [{"message": {"content": "The synthesis."}}]})
    monkeypatch.setattr(qwencloud.urllib.request, "urlopen", fake)
    monkeypatch.setenv("DASHSCOPE_API_KEY", "sk-test")
    monkeypatch.setenv("DASHSCOPE_BASE_URL", "https://example.maas.qwencloudapi.com/compatible-mode/v1")

    rc = main(["--text", "caption", "--metadata", str(meta),
               "--transcript", str(transcript), "--output", str(out)])
    assert rc == 0
    text = out.read_text(encoding="utf-8")
    assert "The synthesis." in text
    assert "Step 4" in text

    body = json.loads(fake.calls[0][1])
    sent = body["messages"][1]["content"]
    assert "caption" in sent
    assert "syntehtic@example.com" in sent
    assert "synthetic spoken text" in sent