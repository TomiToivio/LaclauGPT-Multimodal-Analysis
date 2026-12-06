# Multimodal Social Semiotics

* Step 1 creates a transcript of the video with timestamps.
* Step 2 analyzes the entire video. Also provides timestamps.
* Step 3 analyzes frames extracted from the key timestamps.
* Step 4 summarizes the results of steps 1-3 and creates the final analysis.
* Step 5 converts the output to machine-readable JSON.

## Multimodal Social Semiotics

Multimodal analysis is based on these sources.

Kress, G. (2010). Multimodality: A Social Semiotic Approach to Contemporary Communication. Routledge. Particularly Chapters 4–7 on social semiotic theory, modes, meaning-making and design.

Moreno Barreneche, S. (2023). The Social Semiotics of Populism. Bloomsbury Academic. Particularly Chapters 3–6 on socio-semiotic methodology, political meaning, collective identities and populist leadership.


## Incoming data format

See [INPUT_FORMAT.md](INPUT_FORMAT.md) and [input.schema.json](input.schema.json) for the minimal incoming handoff specification (#438). Existing CLI flags and EP24 pipelines are unchanged; adapters are future work.

## Step 1: local testing

Install just the Step 1 dependencies: `python -m pip install -r social_semiotics/requirements.txt`.

From the repository root, test text/PDF/metadata without a cloud key:

```sh
python social_semiotics/step_1_preprocess.py --text 'Example post' --pdf example.pdf --metadata metadata.json
```

All flags are optional and only provided modalities are processed. Images pass
through to the later image-analysis step; Step 1 does not analyze their contents.
These flags remain the local test interface; the incoming handoff is documented separately.

For public or synthetic media only, configure `DASHSCOPE_API_KEY` in your
environment, then run:

```sh
python social_semiotics/step_1_preprocess.py --media example.mp3
python social_semiotics/step_1_preprocess.py --media example.mp4
```

The native Fun-ASR file API accepts a reachable URL, not a local path. Local
media is uploaded to Qwen Cloud's model-bound temporary storage (48-hour
retention); an existing HTTPS URL can also be supplied. The original transcript
JSON is retained, including timestamps. No private EP24 material may be sent.
Set `QWEN_ASR_API_URL` to the regional native API base (defaults to Singapore)
and `QWEN_ASR_MODEL` to override the default `fun-asr`.

The default `sync` backend uses the DashScope-native synchronous endpoint
(`qwen-audio-3.0-asr-flash`), verified live on the Token Plan workspace with
speech-carrying WAV/MP3/MP4 media; media with no detectable speech is rejected
by the service with HTTP 400 and reported rather than treated as success.
`QWEN_ASR_BACKEND=async` selects the Fun-ASR flow named in the issue for
workspaces that expose `fun-asr`; the async API host is derived from the
configured workspace base URL unless `QWEN_ASR_API_URL` is set explicitly.

References: [Fun-ASR file transcription](https://docs.qwencloud.com/api-reference/speech-recognition/fun-asr-recording/restful-api/query-result),
[temporary upload API](https://docs.qwencloud.com/api-reference/more/upload-file-get-temporary-url).
PDF extraction uses the existing text layer only (no OCR).

The markdown document written by Step 1 (`--output preprocessed.md`) is the
readable input for the later steps; the incoming handoff schema is defined separately in [INPUT_FORMAT.md](INPUT_FORMAT.md).

## Running the pipeline as a human researcher

Every step is a standalone script run from its own directory or from the
repository root, and logs to **both** the console and a per-step file under
`social_semiotics/out/`:

```sh
cd social_semiotics
python step_1_preprocess.py --text "Example post"
```

Verbosity is `--log-level INFO` by default (raise it with `DEBUG`). The log
file is re-readable after the run, so a researcher can audit exactly what
happened without re-running anything.

### EP24 country datasets (one CSV row = one post)

Legacy EP24 dataframes are backed up under `data/ep24/` (gitignored, never
committed). They are one row per recorded post and are the test input for the
new module:

```sh
python step_1_preprocess.py --csv data/ep24/fi_sample.csv --limit 5
```

The row's own columns become the post metadata and its `whisper_transcript`
becomes the main text; `--limit` keeps runs small. Media is resolved from the
legacy scratch path and downloaded from CSC Allas (bucket `EP2024_Mobile`,
see below). Use `--no-fetch-media` to skip downloads, `--no-save` to skip the
result stores, and `--output-dir` to redirect per-post outputs.

## Data storage, backup and output options

The pipeline supports three storage layers, in this order:

1. **MongoDB (default).** Distributed MongoDB is the canonical research store.
   Set `LACLAUGPT_MONGODB_URI` (and optionally `LACLAUGPT_MONGODB_DB`); one
   collection per step (`social_semiotics_<step>`).
2. **SQLite3 (backup + fallback).** Always written as a local backup; used
   automatically as the primary store when MongoDB is unreachable. One table,
   `step_results`, keyed by `(step, source_id)`. Default file:
   `social_semiotics/social_semiotics.sqlite3` (gitignored).
3. **CSV (import/export and intermediate).** Every step exports
   `social_semiotics/out/step_<n>_results.csv`, readable in Excel/pandas and
   re-importable for testing or to feed one step's output into the next.

Select the mode with `LACLAUGPT_SOCIAL_SEMIOTICS_STORAGE=mongo|sqlite|none`
(`none` = CSV only). Paths are configurable via
`LACLAUGPT_SOCIAL_SEMIOTICS_SQLITE` and `LACLAUGPT_SOCIAL_SEMIOTICS_OUT`.
A database failure degrades to SQLite; it never stops the pipeline.

### Module-level MongoDB naming, processing state and handoff (issue #436)

Beyond the per-step working records above, the module provides the cross-module
record contract asked for by the issue: one collection per project, source type
and module, named per the shared source-record contract in #438:

```text
laclaugpt_<project_id>_<source_type>_<module>
```

Project IDs and source types are lowercased even when the record carries an
uppercase project id (`EP24` → `ep24`). Metadata-free digital ethnography
recordings (the EP24 exception) have no known platform, so they use the
documented neutral routing label `ethnography` instead of invented metadata.
The module name for this pipeline is `data_analysis`; the handoff target is
`data_visualization`.

Every record entering a module's collection is initialised with:

| Field | Initial value |
|---|---|
| `source_processing_status` | `"new"` |
| `source_processing_ready` | `false` |
| `source_processing_exported` | `false` |

Records move to the next module only when `ready` is true and not yet
`exported`. The transfer (`storage.handoff_ready_records`, built on
`storage.ModuleStore`) is idempotent: upserts key on `source_url` (or the
stable local identity when a metadata-free recording has no URL), preserves
source fields, researcher notes and accumulated analysis results, gives the
destination a fresh module-local processing state only when it has never seen
the record, and marks the source exported only after the destination write
succeeded. A failed transfer leaves the source unexported and retryable, and
retrying never resets progress already made in the destination. Data
Visualization is the final module and is not marked exported merely because it
is displayed. Unit tests for the contract live in
`tests/test_social_semiotics_module_handoff.py` and run without a live MongoDB
(fake collection), so CI never depends on a mongod.

## Media download from CSC Allas

Legacy rows carry scratch paths such as
`/scratch/project_2009497/MobileBackup/Finland/FI3/.../part_14.mp4`. The archive
copy lives in Allas bucket `EP2024_Mobile` with the `MobileBackup/` prefix
dropped. Downloads use `rclone copyto` through the `s3allas` remote
(configured via `RCLONE_CONFIG`, default `~/rclone-visible.conf` when present,
because the snap build cannot read hidden files). Override the remote and
bucket with `LACLAUGPT_ALLAS_REMOTE` and `LACLAUGPT_ALLAS_BUCKET`; a custom
`LACLAUGPT_ALLAS_FETCH_COMMAND` with `{object}`/`{destination}` is still
supported. Files are cached under `Allas/_cache/` by a hash of the object key,
so re-runs do not download twice.

## Researcher workflow — one script per step, data gated

Each step is a standalone script you run directly from `social_semiotics/`
against the previous step's saved results. Step 1 converts a dataset CSV into
per-post directories; Steps 2–5 read those directories and write their own
documents plus `step_<n>_results.csv` and SQLite rows:

```sh
python step_1_preprocess.py --csv ../data/ep24/fi_sample.csv --limit 5
python step_2_video_analysis.py --dataset ../social_semiotics/out/step_1_results.csv
python step_3_frame_analysis.py   --dataset ../social_semiotics/out/step_1_results.csv
python step_4_social_semiotics.py --dataset ../social_semiotics/out/step_1_results.csv
python step_5_postprocess.py      --dataset ../social_semiotics/out/step_4_results.csv
```

`--dataset` defaults are inferred (`social_semiotics/out/step_…_results.csv`);
`--posts-dir`, `--limit` and all earlier flags remain as overrides. From inside
`social_semiotics/`, simply:

```sh
python step_1_preprocess.py --csv ../data/ep24/fi_sample.csv --limit 5
python step_2_video_analysis.py
python step_3_frame_analysis.py
python step_4_social_semiotics.py
python step_5_postprocess.py
```

**Restricted data gate.** EP24 research material must not leave the protected
environment for external model APIs. By default the dataset mode never calls an
external ASR: Step 1 preserves the CSV's legacy Whisper transcript and Steps 2–5
skip restricted rows (logged and counted as `skipped_restricted`). Pass
`--allow-cloud` only when you run on approved infrastructure with
public/synthetic material. Skips are never silent.

Environment defaults: `LACLAUGPT_SOCSEM_DATASET_CSV` (default
`data/ep24/fi_sample.csv`), `LACLAUGPT_SOCSEM_COUNTRY`, `LACLAUGPT_SOCSEM_LIMIT`.

## Research data is never committed

`data/` (legacy EP24 country dataframes), `Allas/` (downloaded media),
`social_semiotics/out/` (per-post documents, logs, CSV exports) and the SQLite
file are all in `.gitignore`. The public repository contains code and
documentation only.

## Step 2: whole-video analysis (local testing)

```sh
python social_semiotics/step_2_video_analysis.py --video clip.mp4 \
    --transcript preprocessed.md --metadata post.json --text "main text" \
    --output video-analysis.md
```

Sends the video to Qwen Cloud as a base64 `video_url` data URI (model default
`qwen3.8-flash`, override with `LACLAUGPT_QWENCLOUD_CHAT_MODEL` or `--model`),
using the human-written Step 2 system prompt verbatim. Skipped cleanly when no
video is supplied.

## Step 3: image/frame analysis (local testing)

```sh
python social_semiotics/step_3_frame_analysis.py \
    --image frame1.png --image frame2.jpg \
    --timestamp 00:00:01.000 --timestamp 00:00:02.000 \
    --metadata post.json --output frame-analysis.md
```

Each image is analysed individually with the human-written Step 3 system
prompt. Skipped cleanly when no images are supplied.

## Step 4: social semiotics synthesis (local testing)

```sh
python social_semiotics/step_4_social_semiotics.py \
    --text "main text" --metadata post.json --transcript preprocessed.md \
    --video-analysis video-analysis.md --frame-analysis frame-analysis.md \
    --output social-semiotics.md
```

Synthesizes the applicable preceding results into a readable Multimodal Social
Semiotic Analysis of Populism, preserving the human-written Step 4 system
prompt verbatim. Text-only material is fully supported.

## Step 5: postprocess to structured output (local testing)

```sh
python social_semiotics/step_5_postprocess.py \
    --analysis social-semiotics.md --output postprocessed.json
```

Uses a smaller model (default `qwen3.6-flash`; override with
`LACLAUGPT_QWENCLOUD_POSTPROCESS_MODEL`; the exact model is selectable later
per the issue) to convert the readable analysis into a minimal JSON envelope
holding the full analysis verbatim under `analysis`. No analytical categories
or formal input schema are invented; the structure stays minimal per the issue.
