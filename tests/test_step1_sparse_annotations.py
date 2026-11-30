"""Mongo batches with no human annotations must still satisfy Step 1's CSV contract."""
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

import ep24_stage_orchestrator as stage
import roihu_preprocess as preprocess


@pytest.mark.parametrize("annotations", [
    {},
    {"entities": "Human entity"},
    {"themes": "Human theme"},
    {"entities": "Human entity", "themes": "Human theme"},
])
def test_sparse_mongo_annotations_at_step1_boundary(tmp_path, monkeypatch, annotations):
    docs = [
        {"_storage_id": str(i), "video_id": f"v{i}", "allas_filename": f"v{i}.mp4",
         "postprocess_entities": "Machine entity", "postprocess_themes": "Machine theme",
         "postprocess_summary_md": "Machine summary", **(annotations if i == 0 else {})}
        for i in range(25)
    ]
    before = stage.flat_rows(docs)
    monkeypatch.setattr(stage, "stage_media", lambda frame: 0)

    def run(command, *, env, check):
        frame = preprocess.read_materialized_csv(Path(env["LACLAUGPT_INPUT_CSV"]))
        assert len(frame) == 25
        for col in ("entities", "themes"):
            assert frame[col].tolist() == [annotations.get(col, "")] + [""] * 24
        assert frame["postprocess_entities"].tolist() == ["Machine entity"] * 25
        assert frame["postprocess_themes"].tolist() == ["Machine theme"] * 25
        frame["preprocess_status"] = "ok"
        frame.to_csv(env["LACLAUGPT_OUTPUT_CSV"], index=False)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(stage.subprocess, "run", run)
    after = stage.run_legacy_batch(country="finland", step=1, script=Path("step1.py"),
                                   before=before, output_root=tmp_path, run_id="test")
    assert after["_storage_id"].tolist() == [str(i) for i in range(25)]
    assert set(before.columns) <= set(after.columns)


def test_direct_csv_remains_strict(tmp_path):
    path = tmp_path / "input.csv"
    pd.DataFrame([{"video_id": "v", "allas_filename": "v.mp4"}]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="Required canonical columns missing"):
        preprocess.read_materialized_csv(path)
