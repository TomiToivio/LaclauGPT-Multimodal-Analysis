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

Set `QWEN_ASR_BACKEND=sync` to use the DashScope-native synchronous endpoint
(`qwen-audio-3.0-asr-flash` by default), which is the backend verified live on
the Token Plan workspace; the default `async` path is the Fun-ASR flow named in
the issue and needs a workspace where `fun-asr` is exposed. The sync backend
was verified live with speech-carrying WAV/MP3/MP4 media; media with no
detectable speech (e.g. a silent or tone-only probe) is rejected by the
service with HTTP 400 and is reported rather than treated as success.

References: [Fun-ASR file transcription](https://docs.qwencloud.com/api-reference/speech-recognition/fun-asr-recording/restful-api/query-result),
[temporary upload API](https://docs.qwencloud.com/api-reference/more/upload-file-get-temporary-url).
PDF extraction uses the existing text layer only (no OCR).

The markdown document written by Step 1 (`--output preprocessed.md`) is the
readable input for the later steps; the incoming handoff schema is defined separately in [INPUT_FORMAT.md](INPUT_FORMAT.md).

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
