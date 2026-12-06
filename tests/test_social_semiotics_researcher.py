"""Tests for the shared researcher workflow layer (issue #436 milestone)."""

from __future__ import annotations

import csv

from social_semiotics import researcher


def _write(path, rows, fieldnames=None):
    fieldnames = fieldnames or list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def test_iter_dataset_filters_country_and_limit(tmp_path):
    csv_path = tmp_path / "dataset.csv"
    _write(csv_path, [
        {"country": "Finland", "video_file": "a.mp4"},
        {"country": "Finland", "video_file": "b.mp4"},
        {"country": "Sweden", "video_file": "c.mp4"},
    ])
    rows = researcher.iter_dataset(csv_path, country="fi", limit=1)
    assert len(rows) == 1
    assert rows[0]["video_file"] == "a.mp4"
    # No country column: all rows pass, limit applies.
    csv_path2 = tmp_path / "plain.csv"
    _write(csv_path2, [{"x": "1"}, {"x": "2"}, {"x": "3"}])
    assert len(researcher.iter_dataset(csv_path2, country="xx", limit=2)) == 2


def test_is_restricted_ep24():
    assert researcher.is_restricted_ep24({"country": "Finland"})
    assert researcher.is_restricted_ep24({"video_filename": "/scratch/project_2009497/MobileBackup/File.mp4"})
    assert researcher.is_restricted_ep24({"country": "DE"})
    # Public/synthetic rows are not restricted.
    assert not researcher.is_restricted_ep24({"country": "", "video_filename": "/tmp/public.mp4"})
    assert not researcher.is_restricted_ep24({})


def test_run_step_gates_restricted_rows(tmp_path, monkeypatch):
    monkeypatch.setenv("LACLAUGPT_SOCIAL_SEMIOTICS_STORAGE", "none")
    monkeypatch.setenv("LACLAUGPT_SOCIAL_SEMIOTICS_OUT", str(tmp_path))

    rows = [{"source_id": "fi-1", "country": "Finland"},
            {"source_id": "pub-1", "country": ""}]
    calls = []

    def process(row):
        calls.append(row["source_id"])
        return row["source_id"], {"ok": True}, "readable", {"status": "ok"}

    summary = researcher.run_step("9", rows, process)
    assert summary["processed"] == 1
    assert summary["skipped_restricted"] == 1
    assert calls == ["pub-1"]

    # allow_cloud lifts the gate.
    summary2 = researcher.run_step("9", rows, process, allow_cloud=True)
    assert summary2["processed"] == 2
    # First run processed pub-1 only; second run processed both rows.
    assert calls.count("fi-1") == 1
    assert calls.count("pub-1") == 2


def test_run_step_survives_failures(tmp_path, monkeypatch):
    monkeypatch.setenv("LACLAUGPT_SOCIAL_SEMIOTICS_STORAGE", "none")
    monkeypatch.setenv("LACLAUGPT_SOCIAL_SEMIOTICS_OUT", str(tmp_path))
    rows = [{"source_id": "a", "country": ""}, {"source_id": "b", "country": ""}]

    def process(row):
        if row["source_id"] == "a":
            raise RuntimeError("boom")
        return row["source_id"], {"ok": True}, "doc", {"status": "ok"}

    summary = researcher.run_step("9", rows, process)
    assert summary["processed"] == 1
    assert summary["failed"] == 1
    assert "step_9_results.csv" in summary["csv_results"]


def test_run_dataset_missing_csv_raises(tmp_path):
    try:
        researcher.iter_dataset(tmp_path / "missing.csv")
    except FileNotFoundError:
        assert True
    else:
        raise AssertionError("expected FileNotFoundError")


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__, "-v"]))