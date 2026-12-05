"""Tests for CSC Allas media resolution and download (issue #436)."""

from __future__ import annotations

import pytest

from social_semiotics import allas


def test_object_key_maps_legacy_scratch_path():
    ref = ("/scratch/project_2009497/MobileBackup/Finland/FI3/Synthetic/"
           "Tiktok/az_recorder_20240609_094353/part_14.mp4")
    assert allas.object_key(ref) == (
        "Finland/FI3/Synthetic/Tiktok/az_recorder_20240609_094353/part_14.mp4"
    )


def test_object_key_accepts_scheme_and_bucket():
    assert allas.object_key("allas://EP2024_Mobile/Finland/x.mp4") == "Finland/x.mp4"
    assert allas.object_key("s3://EP2024_Mobile/Finland/x.mp4") == "Finland/x.mp4"
    assert allas.object_key("Finland/x.mp4") == "Finland/x.mp4"
    assert allas.object_key("") == ""


def test_cached_path_is_deterministic_and_keeps_filename(tmp_path):
    a = allas.cached_path("Finland/x.mp4", root=tmp_path)
    b = allas.cached_path("Finland/x.mp4", root=tmp_path)
    assert a == b
    assert a.name == "x.mp4"
    assert a.parent.parent.name == "_cache"


def test_fetch_uses_existing_local_file(tmp_path):
    media = tmp_path / "clip.mp4"
    media.write_bytes(b"video-bytes")
    assert allas.fetch(str(media)) == media


def test_fetch_uses_custom_command(tmp_path, monkeypatch):
    source = tmp_path / "source.bin"
    source.write_bytes(b"from-allas")
    target = tmp_path / "cache" / "object.bin"
    monkeypatch.setenv(
        "LACLAUGPT_ALLAS_FETCH_COMMAND",
        f"cp {source} {{destination}}",
    )
    monkeypatch.setenv("LACLAUGPT_ALLAS_LOCAL_ROOT", str(tmp_path / "cache-root"))
    result = allas.fetch("Finland/whatever.bin", destination=target)
    assert result == target
    assert target.read_bytes() == b"from-allas"


def test_fetch_failure_returns_none(tmp_path, monkeypatch):
    monkeypatch.setenv("LACLAUGPT_ALLAS_FETCH_COMMAND", "false")
    monkeypatch.setenv("LACLAUGPT_ALLAS_LOCAL_ROOT", str(tmp_path))
    assert allas.fetch("Finland/missing.mp4") is None


def test_fetch_empty_reference_returns_none():
    assert allas.fetch("") is None


def test_cache_hit_short_circuits(tmp_path, monkeypatch):
    monkeypatch.setenv("LACLAUGPT_ALLAS_LOCAL_ROOT", str(tmp_path))
    cached = allas.cached_path("Finland/cached.mp4", root=tmp_path)
    cached.parent.mkdir(parents=True)
    cached.write_bytes(b"already-here")
    # A failing command must not run: the cache hit returns first.
    monkeypatch.setenv("LACLAUGPT_ALLAS_FETCH_COMMAND", "false")
    assert allas.fetch("Finland/cached.mp4") == cached


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))