"""Step 1: extract PDF text and timestamped audio/video transcripts.

Independent local test entry point, not the future post input format.
Fun-ASR uses the native Qwen Cloud async API and temporary private uploads.
Only send public or synthetic test media to the cloud.
"""
import argparse
import json
import os
from pathlib import Path
import time

import httpx
from pypdf import PdfReader


def extract_pdf_text(path):
    """Extract the existing text layer, keeping page order (no OCR)."""
    return "\n\n".join(page.extract_text() or "" for page in PdfReader(path).pages)


def readable_metadata(metadata):
    """Retain arbitrary metadata, including nested fields and Unicode."""
    return json.dumps(metadata, ensure_ascii=False, indent=2)


def upload_media(client, path, api_url, headers, model):
    # Fun-ASR cannot read a localhost path. Qwen Cloud offers private,
    # model-bound temporary storage (48 hours); no public bucket is needed.
    response = client.get(
        api_url + "/uploads", headers=headers,
        params={"action": "getPolicy", "model": model},
    )
    response.raise_for_status()
    policy = response.json()["data"]
    if policy["x_oss_object_acl"] != "private":
        raise RuntimeError("Refusing non-private temporary upload")
    key = f"{policy['upload_dir']}/{path.name}"
    fields = {
        "OSSAccessKeyId": policy["oss_access_key_id"],
        "Signature": policy["signature"],
        "policy": policy["policy"],
        "x-oss-object-acl": policy["x_oss_object_acl"],
        "x-oss-forbid-overwrite": policy["x_oss_forbid_overwrite"],
        "key": key,
        "success_action_status": "200",
    }
    with path.open("rb") as media:
        response = client.post(policy["upload_host"], data=fields,
                               files={"file": (path.name, media)})
        response.raise_for_status()
    return f"oss://{key}"


def transcribe_media(source, timeout_seconds=3600):
    """Return original ASR JSON including sentence/word timestamps.

    Accept a local MP3/MP4 (or other supported media) or an existing HTTPS URL.
    Do not send API credentials to the upload host or transcript download URL.
    """
    api_key = os.environ.get("DASHSCOPE_API_KEY")
    if not api_key:
        raise RuntimeError("Set DASHSCOPE_API_KEY before transcribing media")
    api_url = os.environ.get(
        "QWEN_ASR_API_URL", "https://ap-southeast-1.maas.qwencloudapi.com/api/v1"
    ).rstrip("/")
    model = os.environ.get("QWEN_ASR_MODEL", "fun-asr")
    headers = {"Authorization": f"Bearer {api_key}"}
    source = str(source)
    with httpx.Client(timeout=120) as client:
        if source.startswith("https://"):
            file_url = source
        else:
            file_url = upload_media(client, Path(source), api_url, headers, model)

        submit_headers = {**headers, "X-DashScope-Async": "enable"}
        if file_url.startswith("oss://"):
            submit_headers["X-DashScope-OssResourceResolve"] = "enable"
        response = client.post(
            api_url + "/services/audio/asr/transcription",
            headers=submit_headers,
            json={"model": model, "input": {"file_urls": [file_url]}, "parameters": {}},
        )
        response.raise_for_status()
        task_id = response.json()["output"]["task_id"]

        deadline = time.monotonic() + timeout_seconds
        while time.monotonic() < deadline:
            response = client.get(api_url + "/tasks/" + task_id, headers=headers)
            response.raise_for_status()
            output = response.json()["output"]
            status = output["task_status"]
            if status == "SUCCEEDED":
                break
            if status not in ("PENDING", "RUNNING"):
                raise RuntimeError(f"ASR task {task_id}: {status}")
            time.sleep(3)
        else:
            raise TimeoutError(f"ASR task {task_id} did not finish in time")

        results = output["results"]
        if len(results) != 1 or results[0]["subtask_status"] != "SUCCEEDED":
            raise RuntimeError(f"ASR task {task_id}: transcription failed")
        response = client.get(results[0]["transcription_url"])
        response.raise_for_status()
        return response.json()


def main():
    # These independent test options do not define a post schema.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, action="append", default=[])
    parser.add_argument("--media", action="append", default=[])
    parser.add_argument("--text")
    parser.add_argument("--metadata", type=Path)
    args = parser.parse_args()
    if args.text is not None:
        print("Source text:\n" + args.text)
    if args.metadata is not None:
        metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
        print("Metadata:\n" + readable_metadata(metadata))
    for pdf in args.pdf:
        print(f"PDF: {pdf.name}\n" + extract_pdf_text(pdf))
    for source in args.media:
        print("Transcript:\n" + json.dumps(transcribe_media(source),
                                             ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
