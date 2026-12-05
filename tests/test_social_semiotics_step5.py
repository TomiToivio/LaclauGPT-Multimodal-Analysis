"""Functionality tests for the standalone social semiotics Step 5 (issue #436).

Tests cover *functionality*, not issue numbers: prompt preservation, minimal
schema assembly, JSON parsing (incl. fence tolerance), the smaller-model
default resolution, and CLI behaviour. No network access, no real credentials,
no private material.
"""

from __future__ import annotations

import json

import pytest

from social_semiotics.qwencloud import QwenCloudError
from social_semiotics.step_5_postprocess import (
    DEFAULT_POSTPROCESS_MODEL,
    build_user_prompt,
    load_system_prompt,
    parse_json,
    postprocess,
)


def _fake_analyser(*, returns: str = '{"analysis": "the analysis"}', error: Exception | None = None):
    def analyser(system_prompt, user_prompt, *, model=None):
        analyser.calls.append({"system_prompt": system_prompt, "user_prompt": user_prompt, "model": model})
        if error is not None:
            raise error
        return returns

    analyser.calls = []  # type: ignore[attr-defined]
    return analyser


# ------------------------------------------------- prompt preservation


def test_system_prompt_matches_human_markdown():
    prompt = load_system_prompt()
    assert prompt.startswith("## System Prompt")
    assert "You are a data formatting assistant" in prompt
    assert "Do not perform any new analysis" in prompt
    assert "Return only valid JSON" in prompt


def test_system_prompt_falls_back_when_file_missing(tmp_path, monkeypatch):
    import social_semiotics.step_5_postprocess as mod

    monkeypatch.setattr(mod, "PROMPT_PATH", tmp_path / "nope.md")
    prompt = load_system_prompt()
    assert "data formatting assistant" in prompt


# ------------------------------------------------- user prompt assembly


def test_build_user_prompt_includes_analysis_and_minimal_schema():
    prompt = build_user_prompt("# The analysis\n\nbody")
    assert "# The analysis\n\nbody" in prompt
    assert '"analysis"' in prompt
    assert "verbatim" in prompt


# ------------------------------------------------- JSON parsing


def test_parse_json_plain_object():
    assert parse_json('{"analysis": "x"}') == {"analysis": "x"}


def test_parse_json_tolerates_code_fence():
    assert parse_json('```json\n{"analysis": "x"}\n```') == {"analysis": "x"}


def test_parse_json_invalid_raises():
    with pytest.raises(QwenCloudError, match="invalid JSON"):
        parse_json("not json at all")


def test_parse_json_non_object_raises():
    with pytest.raises(QwenCloudError, match="JSON object"):
        parse_json("[1, 2]")


# ------------------------------------------------- postprocess


def test_postprocess_preserves_analysis_verbatim():
    analyser = _fake_analyser(returns=json.dumps({"analysis": "keep me exactly"}))
    out = postprocess("keep me exactly", analyser=analyser)
    assert out == {"analysis": "keep me exactly"}
    call = analyser.calls[0]
    assert "data formatting assistant" in call["system_prompt"]
    assert "keep me exactly" in call["user_prompt"]


def test_postprocess_uses_smaller_model_by_default():
    analyser = _fake_analyser()
    postprocess("body", analyser=analyser)
    assert analyser.calls[0]["model"] == DEFAULT_POSTPROCESS_MODEL


def test_postprocess_model_env_override(monkeypatch):
    monkeypatch.setenv("LACLAUGPT_QWENCLOUD_POSTPROCESS_MODEL", "tiny-model")
    analyser = _fake_analyser()
    postprocess("body", analyser=analyser)
    assert analyser.calls[0]["model"] == "tiny-model"


def test_postprocess_model_argument_wins(monkeypatch):
    monkeypatch.setenv("LACLAUGPT_QWENCLOUD_POSTPROCESS_MODEL", "tiny-model")
    analyser = _fake_analyser()
    postprocess("body", analyser=analyser, model="cli-model")
    assert analyser.calls[0]["model"] == "cli-model"


def test_postprocess_analyser_error_propagates():
    with pytest.raises(RuntimeError):
        postprocess("body", analyser=_fake_analyser(error=RuntimeError("nope")))


# ------------------------------------------------- CLI


def test_main_missing_analysis_fails(tmp_path, capsys):
    from social_semiotics.step_5_postprocess import main

    rc = main(["--analysis", str(tmp_path / "nope.md")])
    assert rc == 1
    assert "not found" in capsys.readouterr().err


def test_main_writes_structured_json_with_fake_transport(monkeypatch, tmp_path):
    from social_semiotics.step_5_postprocess import main

    analysis = tmp_path / "analysis.md"
    analysis_text = "# Readable analysis\n\nobservation"
    analysis.write_text(analysis_text, encoding="utf-8")
    out = tmp_path / "out.json"

    # Replace the URL-opening chat transport with a fake returning valid JSON.
    from social_semiotics import qwencloud

    class _FakeResponse:
        def read(self) -> bytes:
            return json.dumps(
                {"choices": [{"message": {"content": json.dumps({"analysis": analysis_text})}}]}
            ).encode("utf-8")

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    class _FakeUrlopen:
        def __call__(self, request, timeout=None):
            return _FakeResponse()

    monkeypatch.setattr(qwencloud.urllib.request, "urlopen", _FakeUrlopen())
    monkeypatch.setenv("DASHSCOPE_API_KEY", "sk-test")
    monkeypatch.setenv("DASHSCOPE_BASE_URL", "https://example.maas.qwencloudapi.com/compatible-mode/v1")

    rc = main(["--analysis", str(analysis), "--output", str(out)])
    assert rc == 0
    structured = json.loads(out.read_text(encoding="utf-8"))
    assert structured == {"analysis": analysis_text}