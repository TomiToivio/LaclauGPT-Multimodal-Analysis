"""End-to-end dataset continuation test: Step 1 results CSV -> Steps 2-5.

Uses synthetic (non-restricted) fixtures and faked model analysers, so no
cloud call ever leaves the machine. Verifies the researcher workflow promised
by the issue milestone: each step reads the previous output, processes the
applicable records, logs/progresses, and writes its own CSV/SQLite results.
"""

from __future__ import annotations

import csv
import sqlite3

from social_semiotics import (
    step_2_video_analysis as step2,
)
from social_semiotics import (
    step_3_frame_analysis as step3,
)
from social_semiotics import (
    step_4_social_semiotics as step4,
)
from social_semiotics import (
    step_5_postprocess as step5,
)


def _make_post(posts_dir, source_id, *, video=True, image=True):
    post = posts_dir / source_id
    post.mkdir(parents=True, exist_ok=True)
    (post / "preprocessed.md").write_text("# Step 1\n\nTranscript text.\n", encoding="utf-8")
    (post / "metadata.json").write_text('{"country": "", "public": true}', encoding="utf-8")
    if video:
        (post / "part_1.mp4").write_bytes(b"fake-video")
    if image:
        (post / "frame_1.jpg").write_bytes(b"fake-image")


def _step1_results_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["source_id", "status", "media", "document"])
        writer.writeheader()
        writer.writerows(rows)


def test_dataset_continuation_steps_2_to_5(tmp_path, monkeypatch):
    posts = tmp_path / "dataset"
    _make_post(posts, "pub-1")
    results = tmp_path / "step_1_results.csv"
    _step1_results_csv(results, [
        {"source_id": "pub-1", "status": "ok", "media": "", "document": str(posts / "pub-1" / "preprocessed.md")},
    ])

    # Fake the cloud models: deterministic, no network.
    monkeypatch.setenv("LACLAUGPT_SOCIAL_SEMIOTICS_STORAGE", "sqlite")
    monkeypatch.setenv("LACLAUGPT_SOCIAL_SEMIOTICS_SQLITE", str(tmp_path / "steps.sqlite3"))
    monkeypatch.setenv("LACLAUGPT_SOCIAL_SEMIOTICS_OUT", str(tmp_path))

    monkeypatch.setattr(step2, "analyze_video", lambda *a, **k: "VIDEO ANALYSIS")
    monkeypatch.setattr(step3, "analyze_frame", lambda *a, **k: "FRAME ANALYSIS")
    monkeypatch.setattr(step4, "synthesize", lambda **k: "SYNTHESIS")
    monkeypatch.setattr(step5, "postprocess", lambda *a, **k: {"label": "populist", "conf": 0.9})

    # Step 2
    rc = step2.main(["--dataset", str(results), "--posts-dir", str(posts), "--limit", "1",
                     "--allow-cloud"])
    assert rc == 0
    assert (posts / "pub-1" / "video-analysis.md").is_file()

    # Step 3
    rc = step3.main(["--dataset", str(results), "--posts-dir", str(posts), "--limit", "1",
                     "--allow-cloud"])
    assert rc == 0
    assert (posts / "pub-1" / "frame-analysis.md").is_file()

    # Step 4 reads Step 2 + Step 3 outputs from the post dir.
    rc = step4.main(["--dataset", str(results), "--posts-dir", str(posts), "--limit", "1",
                     "--allow-cloud"])
    assert rc == 0
    social = posts / "pub-1" / "social-semiotics.md"
    assert social.is_file() and "SYNTHESIS" in social.read_text(encoding="utf-8")

    # Step 5 postprocesses Step 4 output into structured JSON.
    rc = step5.main(["--dataset", str(results), "--posts-dir", str(posts), "--limit", "1",
                     "--allow-cloud"])
    assert rc == 0
    structured = posts / "pub-1" / "postprocessed.json"
    assert structured.is_file()
    assert "populist" in structured.read_text(encoding="utf-8")

    # Every step wrote its results to the shared SQLite store.
    conn = sqlite3.connect(tmp_path / "steps.sqlite3")
    steps = sorted(row[0] for row in conn.execute(
        "SELECT DISTINCT step FROM step_results WHERE source_id='pub-1'"))
    conn.close()
    assert steps == ["2", "3", "4", "5"]


def test_dataset_mode_skips_when_inputs_missing(tmp_path, monkeypatch):
    posts = tmp_path / "dataset"
    (posts / "empty-1").mkdir(parents=True)
    (posts / "empty-1" / "preprocessed.md").write_text("x", encoding="utf-8")
    results = tmp_path / "step_1_results.csv"
    _step1_results_csv(results, [
        {"source_id": "empty-1", "status": "ok", "media": "", "document": str(posts / "empty-1" / "preprocessed.md")},
    ])
    monkeypatch.setenv("LACLAUGPT_SOCIAL_SEMIOTICS_STORAGE", "none")
    monkeypatch.setenv("LACLAUGPT_SOCIAL_SEMIOTICS_OUT", str(tmp_path))

    rc = step2.main(["--dataset", str(results), "--posts-dir", str(posts), "--limit", "1",
                     "--allow-cloud"])
    assert rc == 0  # skipped rows are not failures


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__, "-v"]))