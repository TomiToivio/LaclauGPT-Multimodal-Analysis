"""Functionality tests for the standalone social semiotics Step 3 (issue #436).

Tests cover *functionality*, not issue numbers: prompt preservation, per-image
analysis with an injectable analyser, the OpenAI-compatible image request
shape (base64 image_url data URI), error handling, and skip-without-image
behaviour. No network access, no real credentials, no private material.
"""

from __future__ import annotations

import json

import pytest

from social_semiotics import qwencloud
from social_semiotics.qwencloud import QwenCloudError, chat_image
from social_semiotics.step_3_frame_analysis import (
    analyze_frame,
    build_user_prompt,
    load_system_prompt,
)


def _fake_analyser(*, returns: str = "frame analysis", error: Exception | None = None):
    def analyser(image_path, *, system_prompt, user_prompt, model=None):
        analyser.calls.append(
            {"image": str(image_path), "system_prompt": system_prompt, "user_prompt": user_prompt, "model": model}
        )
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
    assert "Gunther Kress's social semiotic approach" in prompt
    assert "Analyze only the supplied frame" in prompt


def test_system_prompt_falls_back_when_file_missing(tmp_path, monkeypatch):
    import social_semiotics.step_3_frame_analysis as mod

    monkeypatch.setattr(mod, "PROMPT_PATH", tmp_path / "nope.md")
    prompt = load_system_prompt()
    assert "### System Prompt" in prompt
    assert "Frame timestamp" in prompt


# ------------------------------------------------- user prompt assembly


def test_build_user_prompt_includes_timestamp_and_metadata():
    prompt = build_user_prompt(timestamp="00:00:01.200", metadata={"author": "synthetic@example.com"})
    assert "Frame timestamp: 00:00:01.200" in prompt
    assert "author: synthetic@example.com" in prompt


def test_build_user_prompt_defaults_to_plain_instruction():
    assert build_user_prompt() == "Analyze the supplied frame."


# ------------------------------------------------- per-frame analysis


def test_analyze_frame_missing_file_reports():
    with pytest.raises(QwenCloudError, match="not found"):
        analyze_frame("/nonexistent/nope.png", analyser=_fake_analyser())


def test_analyze_frame_passes_context(tmp_path):
    image = tmp_path / "frame.png"
    image.write_bytes(b"fake-png")
    analyser = _fake_analyser(returns="visual description")
    out = analyze_frame(
        image,
        timestamp="00:00:01.200",
        metadata={"views": 3},
        system_prompt="HUMAN PROMPT",
        analyser=analyser,
    )
    assert out == "visual description"
    call = analyser.calls[0]
    assert call["system_prompt"] == "HUMAN PROMPT"
    assert "00:00:01.200" in call["user_prompt"]
    assert str(image) == call["image"]


def test_chat_image_builds_openai_compatible_request(monkeypatch, tmp_path):
    image = tmp_path / "frame.png"
    image.write_bytes(b"\x00\x01\x02\x03")
    fake = _fake_urlopen({"choices": [{"message": {"content": "the analysis"}}]})
    monkeypatch.setattr(qwencloud.urllib.request, "urlopen", fake)
    monkeypatch.setenv("DASHSCOPE_API_KEY", "sk-test")
    monkeypatch.setenv("DASHSCOPE_BASE_URL", "https://example.maas.qwencloudapi.com/compatible-mode/v1")

    result = chat_image(image, system_prompt="SYS", user_prompt="USER")

    assert result == "the analysis"
    assert len(fake.calls) == 1
    url, raw = fake.calls[0]
    assert url.endswith("/chat/completions")
    body = json.loads(raw)
    assert body["model"] == qwencloud.DEFAULT_CHAT_MODEL
    user_content = body["messages"][1]["content"]
    assert user_content[0]["type"] == "image_url"
    assert user_content[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert user_content[1] == {"type": "text", "text": "USER"}
    assert "frame.png" not in user_content[0]["image_url"]["url"]


def test_chat_image_http_error_raises(monkeypatch, tmp_path):
    image = tmp_path / "frame.png"
    image.write_bytes(b"abc")
    fake = _fake_urlopen({}, status=401, message="Unauthorized")
    monkeypatch.setattr(qwencloud.urllib.request, "urlopen", fake)
    monkeypatch.setenv("DASHSCOPE_API_KEY", "sk-test")

    with pytest.raises(QwenCloudError, match="401"):
        chat_image(image, system_prompt="S", user_prompt="U")


def test_chat_image_service_error_raises(monkeypatch, tmp_path):
    image = tmp_path / "frame.png"
    image.write_bytes(b"abc")
    fake = _fake_urlopen({"error": {"code": "InvalidParameter", "message": "boom"}})
    monkeypatch.setattr(qwencloud.urllib.request, "urlopen", fake)
    monkeypatch.setenv("DASHSCOPE_API_KEY", "sk-test")

    with pytest.raises(QwenCloudError, match="boom"):
        chat_image(image, system_prompt="S", user_prompt="U")


# ------------------------------------------------- CLI behaviour


def test_main_skips_without_images(tmp_path, capsys):
    from social_semiotics.step_3_frame_analysis import main

    rc = main(["--output", str(tmp_path / "out.md")])
    assert rc == 0
    assert "skipped" in capsys.readouterr().out.lower()
    assert not (tmp_path / "out.md").exists()


def test_main_skips_all_missing_images(tmp_path, capsys):
    from social_semiotics.step_3_frame_analysis import main

    rc = main(["--image", str(tmp_path / "nope.png"), "--output", str(tmp_path / "out.md")])
    assert rc == 0
    assert "skipped" in capsys.readouterr().out.lower()


def test_main_analyzes_multiple_images_with_fake_transport(monkeypatch, tmp_path):
    from social_semiotics.step_3_frame_analysis import main

    img1 = tmp_path / "a.png"
    img2 = tmp_path / "b.jpg"
    img1.write_bytes(b"a")
    img2.write_bytes(b"b")
    out = tmp_path / "frames.md"

    fake = _fake_urlopen({"choices": [{"message": {"content": "Visual description."}}]})
    monkeypatch.setattr(qwencloud.urllib.request, "urlopen", fake)
    monkeypatch.setenv("DASHSCOPE_API_KEY", "sk-test")
    monkeypatch.setenv("DASHSCOPE_BASE_URL", "https://example.maas.qwencloudapi.com/compatible-mode/v1")

    rc = main(["--image", str(img1), "--image", str(img2),
               "--timestamp", "00:00:01.000", "--timestamp", "00:00:02.000",
               "--output", str(out)])
    assert rc == 0
    text = out.read_text(encoding="utf-8")
    assert "## a.png (00:00:01.000)" in text
    assert "## b.jpg (00:00:02.000)" in text
    assert text.count("Visual description.") == 2
    assert len(fake.calls) == 2