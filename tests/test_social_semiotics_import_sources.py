"""Synthetic source-boundary tests; no research data or network."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

from social_semiotics.import_sources import (
    import_csv,
    import_mongo,
    normalize_collection,
    normalize_ep24,
    semantic_graph,
    unique,
)


class SourceImportTests(unittest.TestCase):
    def test_ep24_csv(self):
        row = {"video_id": "001", "allas_filename": "synthetic.mp4", "country": "FI",
               "whisper_transcript": "Hei\nmaailma", "researcher_note": "Synthetic note"}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fi.csv"
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=row)
                writer.writeheader()
                writer.writerows([row, row])
            records = import_csv(path, country="FI")
        self.assertEqual(len(records), 1)
        record = records[0]
        self.assertEqual(record["source_text"], "Hei\nmaailma")
        self.assertEqual(json.loads(record["record_id"])[-1], "001")
        self.assertEqual(record["source_researcher_note"], "Synthetic note")
        self.assertNotIn("source_id", record)
        self.assertNotIn("source_url", record)
        self.assertNotIn("published_at", record["metadata"])
        self.assertEqual(record["attachments"], [{"type": "video", "ref": "synthetic.mp4"}])

    def test_flat_and_nested(self):
        flat = {"source_project": "FI27", "source_type": "tiktok", "source_id": "123",
                "source_url": "https://example.org/post/123", "source_text": "Caption",
                "source_multimodal_allas": "synthetic.mp4", "source_multimodal_type": "video"}
        nested = {"project_id": "FI27", "source_url": flat["source_url"],
                  "source": {"platform": "tiktok"}, "source_native_ids": {"post_id": "123"},
                  "content": {"text": "Caption", "media_references": [{"object_ref": "synthetic.mp4", "kind": "video"}]}}
        self.assertEqual(normalize_collection(flat), normalize_collection(nested))
        self.assertEqual(len(unique([normalize_collection(flat), normalize_collection(nested)])), 1)
        flat["source_date"] = "2026-01-01"
        self.assertNotIn("published_at", normalize_collection(flat)["metadata"])

    def test_read_only_mongo(self):
        class ReadOnly:
            def find(self, query):
                self.query = query
                return self

            def limit(self, number):
                self.number = number
                return [{"record_id": "1", "source_text": "Synthetic"}]

        collection = ReadOnly()
        self.assertEqual(import_mongo(collection, project="test", limit=1)[0]["source_project"], "test")
        self.assertEqual(collection.query, {})
        self.assertEqual(collection.number, 1)

    def test_graph(self):
        source = normalize_ep24({"video_id": "1", "allas_filename": "private.mp4"})
        graph = semantic_graph([source])
        self.assertEqual(graph, semantic_graph([source]))
        self.assertIn("schema:VideoObject", graph["@graph"][0]["@type"])
        self.assertNotIn("schema:SocialMediaPosting", graph["@graph"][0]["@type"])
        self.assertNotIn("private.mp4", json.dumps(graph))
        self.assertNotIn("schema:datePublished", graph["@graph"][0])
        self.assertNotEqual(graph, semantic_graph([normalize_ep24({"video_id": "2", "allas_filename": "private.mp4"})]))

    def test_invalid_and_conflicting(self):
        with self.assertRaises(ValueError):
            normalize_ep24({"video_url": "https://example.org/expiring.mp4"})
        with self.assertRaises(ValueError):
            normalize_collection({"record_id": "1"})
        a = normalize_collection({"record_id": "1", "source_text": "one"}, project="test")
        b = dict(a, source_text="two")
        with self.assertRaises(ValueError):
            unique([a, b])

    def test_preprocess_handoff(self):
        from social_semiotics.step_1_preprocess import preprocess_one
        record = normalize_collection({"record_id": "2", "source_text": "Synthetic caption"}, project="test")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            attachments = path / "attachments"
            attachments.mkdir()
            output = path / "out.md"
            preprocess_one(attachments, output=output, main_text=record["source_text"],
                           metadata=record.get("metadata"))
            self.assertIn("Synthetic caption", output.read_text())

    def test_schema(self):
        import jsonschema
        schema = json.loads(Path("social_semiotics/input.schema.json").read_text())
        for record in [normalize_ep24({"video_id": "1", "allas_filename": "1.mp4"}),
                       normalize_collection({"record_id": "2", "source_text": "text"}, project="test")]:
            jsonschema.validate(record, schema)


if __name__ == "__main__":
    unittest.main()
