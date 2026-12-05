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


## Step 1: local testing

Install just the Step 1 dependencies: `python -m pip install -r social_semiotics/requirements.txt`.

From the repository root, test text/PDF/metadata without a cloud key:

```sh
python social_semiotics/step_1_preprocess.py --text 'Example post' --pdf example.pdf --metadata metadata.json
```

All flags are optional and only provided modalities are processed. Images pass
through to the later image-analysis step; Step 1 does not analyze their contents.
These flags are a temporary test interface, not the future post input format.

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

References: [Fun-ASR file transcription](https://docs.qwencloud.com/api-reference/speech-recognition/fun-asr-recording/restful-api/query-result),
[temporary upload API](https://docs.qwencloud.com/api-reference/more/upload-file-get-temporary-url).
PDF extraction uses the existing text layer only (no OCR).
