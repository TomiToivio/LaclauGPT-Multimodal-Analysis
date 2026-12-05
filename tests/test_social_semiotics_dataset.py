"""Tests for the EP24 country-dataset mode of Step 1 (issue #436)."""

from __future__ import annotations

import csv
import sqlite3

import pytest

from social_semiotics import step_1_preprocess as step1


def _write_dataset(path, rows):
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _rows(n=2):
    return [
        {"country": "Finland", "author_username": "FI3", "video_file": f"part_{i}.mp4",
         "video_filename": f"/scratch/project_2009497/MobileBackup/Finland/FI3/part_{i}.mp4",
         "whisper_transcript": f"transcript {i}"}
        for i in range(n)
    ]


def test_row_media_key_prefers_allas_column():
    row = {"allas_filename": "allas://b/x.mp4", "video_filename": "/scratch/y.mp4"}
    assert step1.row_media_key(row) == "allas://b/x.mp4"
    assert step1.row_media_key({"video_filename": "/scratch/y.mp4"}) == "/scratch/y.mp4"
    assert step1.row_media_key({}) == ""


def test_row_source_id_is_stable():
    assert step1.row_source_id({"video_file": "part_14.mp4"}, 3) == "part_14.mp4"
    assert step1.row_source_id({"video_filename": "/a/b/part_2.mp4"}, 3) == "part_2.mp4"
    assert step1.row_source_id({}, 7) == "row_00007"


def test_run_dataset_without_media_writes_documents_and_stores(tmp_path, monkeypatch):
    dataset = tmp_path / "fi_sample.csv"
    _write_dataset(dataset, _rows(2))
    monkeypatch.setenv("LACLAUGPT_SOCIAL_SEMIOTICS_STORAGE", "sqlite")
    monkeypatch.setenv("LACLAUGPT_SOCIAL_SEMIOTICS_SQLITE", str(tmp_path / "out.sqlite3"))
    monkeypatch.setenv("LACLAUGPT_SOCIAL_SEMIOTICS_OUT", str(tmp_path))

    summary = step1.run_dataset(dataset, output_dir=tmp_path / "dataset", fetch_media=False)

    assert summary["rows"] == 2
    assert summary["processed"] == 2
    assert summary["failed"] == 0
    assert (tmp_path / "dataset" / "part_0.mp4" / "preprocessed.md").is_file()
    assert (tmp_path / "dataset" / "part_1.mp4" / "metadata.json").is_file()

    # CSV export and SQLite backup both carry the rows.
    exported = list(csv.DictReader((tmp_path / "step_1_results.csv").open(encoding="utf-8")))
    assert [row["source_id"] for row in exported] == ["part_0.mp4", "part_1.mp4"]

    conn = sqlite3.connect(tmp_path / "out.sqlite3")
    count = conn.execute("SELECT count(*) FROM step_results WHERE step='1'").fetchone()[0]
    conn.close()
    assert count == 2


def test_run_dataset_limit(tmp_path, monkeypatch):
    dataset = tmp_path / "fi_sample.csv"
    _write_dataset(dataset, _rows(5))
    monkeypatch.setenv("LACLAUGPT_SOCIAL_SEMIOTICS_STORAGE", "none")
    monkeypatch.setenv("LACLAUGPT_SOCIAL_SEMIOTICS_OUT", str(tmp_path))

    summary = step1.run_dataset(dataset, output_dir=tmp_path / "ds", limit=2, fetch_media=False)
    assert summary["rows"] == 2
    assert summary["processed"] == 2


def test_run_dataset_one_bad_row_does_not_kill_run(tmp_path, monkeypatch):
    dataset = tmp_path / "fi_sample.csv"
    _write_dataset(dataset, _rows(2))
    monkeypatch.setenv("LACLAUGPT_SOCIAL_SEMIOTICS_STORAGE", "none")
    monkeypatch.setenv("LACLAUGPT_SOCIAL_SEMIOTICS_OUT", str(tmp_path))

    # Make the first post's output document unwritable by occupying the path
    # with a directory: preprocess_one then raises, and the run must continue.
    broken = tmp_path / "ds" / "part_0.mp4" / "preprocessed.md"
    broken.mkdir(parents=True)

    summary = step1.run_dataset(dataset, output_dir=tmp_path / "ds", fetch_media=False)
    assert summary["rows"] == 2
    assert summary["failed"] >= 1
    assert summary["processed"] + summary["failed"] == 2
    assert (tmp_path / "ds" / "part_1.mp4" / "preprocessed.md").is_file()


def test_run_dataset_missing_csv_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        step1.run_dataset(tmp_path / "nope.csv", output_dir=tmp_path / "ds")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))