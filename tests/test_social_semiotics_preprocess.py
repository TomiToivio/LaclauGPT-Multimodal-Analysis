"""Local Step 1 tests; cloud transport is mocked, no research data is sent."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from reportlab.pdfgen import canvas

from social_semiotics import step_1_preprocess as step


class PreprocessTests(unittest.TestCase):
    def test_pdf_text_order(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.pdf"
            pdf = canvas.Canvas(str(path))
            pdf.drawString(20, 700, "First page")
            pdf.showPage()
            pdf.drawString(20, 700, "Second page")
            pdf.save()
            text = step.extract_pdf_text(path)
            self.assertLess(text.index("First page"), text.index("Second page"))

    def test_metadata(self):
        self.assertIn('ä', step.readable_metadata({"nested": ["ä", 3]}))
        self.assertIn('"nested"', step.readable_metadata({"nested": ["ä", 3]}))

    def test_no_media_no_key(self):
        with patch.dict(os.environ, {}, clear=True), patch("sys.argv", ["step", "--text", "Hello"]), patch("builtins.print") as printed:
            step.main()
            printed.assert_called_once_with("Source text:\nHello")

    def test_missing_key(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "DASHSCOPE_API_KEY"):
                step.transcribe_media("sample.mp3")

    def test_local_media_upload_and_transcription(self):
        for suffix in (".mp3", ".mp4"):
            with self.subTest(suffix=suffix), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / ("sample" + suffix)
                path.write_bytes(b"synthetic test bytes")
                transcript = {"transcripts": [{"sentences": [{"text": "Test", "begin_time": 0, "end_time": 1000}]}]}
                calls = []
                def handler(request):
                    calls.append(request)
                    if request.url.path.endswith("/uploads"):
                        self.assertEqual(request.url.params["model"], "fun-asr")
                        return httpx.Response(200, json={"data": {
                            "upload_dir": "test", "upload_host": "https://upload.example",
                            "oss_access_key_id": "fake", "signature": "fake", "policy": "fake",
                            "x_oss_object_acl": "private", "x_oss_forbid_overwrite": "true",
                        }})
                    if request.url.host == "upload.example":
                        self.assertNotIn("authorization", request.headers)
                        self.assertIn(b"synthetic test bytes", request.read())
                        return httpx.Response(200)
                    if request.url.path.endswith("/transcription"):
                        self.assertEqual(request.headers["X-DashScope-OssResourceResolve"], "enable")
                        self.assertIn(("oss://test/sample" + suffix).encode(), request.read())
                        return httpx.Response(200, json={"output": {"task_id": "abc"}})
                    if request.url.path.endswith("/tasks/abc"):
                        return httpx.Response(200, json={"output": {"task_status": "SUCCEEDED", "results": [
                            {"subtask_status": "SUCCEEDED", "transcription_url": "https://result.example/transcript"}
                        ]}})
                    self.assertEqual(request.url.host, "result.example")
                    self.assertNotIn("authorization", request.headers)
                    return httpx.Response(200, json=transcript)

                client = httpx.Client(transport=httpx.MockTransport(handler))
                with patch.dict(os.environ, {"DASHSCOPE_API_KEY": "fake"}, clear=True), patch.object(step.httpx, "Client", return_value=client):
                    self.assertEqual(step.transcribe_media(path), transcript)
                self.assertEqual(len(calls), 5)

    def test_failed_task(self):
        def handler(request):
            if request.method == "POST":
                self.assertNotIn("X-DashScope-OssResourceResolve", request.headers)
                return httpx.Response(200, json={"output": {"task_id": "abc"}})
            return httpx.Response(200, json={"output": {"task_status": "FAILED"}})
        client = httpx.Client(transport=httpx.MockTransport(handler))
        with patch.dict(os.environ, {"DASHSCOPE_API_KEY": "fake"}, clear=True), patch.object(step.httpx, "Client", return_value=client):
            with self.assertRaisesRegex(RuntimeError, "FAILED"):
                step.transcribe_media("https://example.com/audio.mp3")


if __name__ == "__main__":
    unittest.main()
