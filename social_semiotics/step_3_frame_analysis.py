"""Step 3: individual image / video-frame analysis (issue #436).

Analyse one image attachment or video frame with the Qwen Cloud
OpenAI-compatible endpoint (Qwen3.8-Flash by default). Multiple images are
supported by processing each individually. The human-written methodological
system prompt from ``system_prompts/step_3_frame_analysis.md`` is preserved
verbatim.

Skip this step cleanly when there are no images or frames — missing material
is not an error. Only public or synthetic test media may be sent to the cloud.

Usage — local test interface (not the future post schema):::

    python social_semiotics/step_3_frame_analysis.py \\
        --image frame1.png --image frame2.jpg --metadata post.json \\
        --output frame-analysis.md
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

if __package__ in (None, ""):
    # Allow the documented local invocation from the repository root (issue #436).
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from social_semiotics.logging_setup import setup_logging
from social_semiotics.qwencloud import QwenCloudError, chat_image
from social_semiotics.step_1_preprocess import render_metadata
from social_semiotics.storage import save_step_result

LOG = logging.getLogger("social_semiotics.step_3")

PROMPT_PATH = Path(__file__).parent / "system_prompts" / "step_3_frame_analysis.md"
FALLBACK_SYSTEM_PROMPT = """### System Prompt

You are a political scientist specializing in Ernesto Laclau's theory of populism and multimodal social semiotics.

Analyze the supplied individual frame from a Finnish political TikTok video.

Apply Gunther Kress's social semiotic approach to multimodality and Sebastián Moreno Barreneche's social semiotic approach to populism.

1. VISUAL DESCRIPTION

Describe precisely what is visible:
- People and their observable actions.
- Objects, clothing and physical appearance.
- Setting and spatial environment.
- Political symbols, flags, logos and images.
- Written text and graphic elements.

Transcribe visible text in its original language.

2. COMPOSITION AND VISUAL DESIGN

Analyze:
- Foreground and background.
- Placement and relative prominence of elements.
- Camera angle and distance.
- Gaze and orientation.
- Colour, lighting and contrast.
- Framing, layout and typography.

Explain how the visual arrangement directs attention.

3. EMBODIED COMMUNICATION

Describe:
- Facial expressions.
- Gestures.
- Posture.
- Relationships between depicted participants.

Distinguish observable expressions from interpretations of emotional states.

4. SOCIAL AND SEMIOTIC MEANING

Explain how the visible semiotic resources may construct:
- Social identities and distinctions.
- Familiarity or distance.
- Authority or informality.
- Authenticity or theatricality.
- Solidarity, inclusion or exclusion.
- Emotional and political associations.

Consider the social and cultural context of contemporary Finnish politics.

Do not treat visual signs as having universal or fixed meanings.

5. POPULIST MEANING-MAKING

Identify visual evidence potentially relevant to:
- The construction of the people.
- The construction of political others.
- Political boundaries and conflict.
- Leadership and representation.
- Claims to ordinariness, authenticity or belonging.
- Positive or negative representations of political groups.

Do not infer political affiliation, ideology or populism from appearance alone.

6. OUTPUT

Provide:
- Frame timestamp.
- Detailed visual description.
- Visible written text.
- Social semiotic interpretation.
- Political and potentially populist significance.
- Uncertainties.

Use human-readable Markdown.

Analyze only the supplied frame. Do not invent preceding or subsequent events, speech or movement."""


def load_system_prompt() -> str:
    """Return the human-written Step 3 methodological prompt (verbatim)."""
    if PROMPT_PATH.exists():
        return PROMPT_PATH.read_text(encoding="utf-8").strip()
    LOG.warning("system_prompts/step_3_frame_analysis.md not found; using embedded copy")
    return FALLBACK_SYSTEM_PROMPT.strip()


def build_user_prompt(*, timestamp: str = "", metadata=None) -> str:
    """Assemble the readable context block for the model (no schema)."""
    parts: list[str] = []
    if timestamp:
        parts.append(f"Frame timestamp: {timestamp}")
    if metadata not in (None, {}):
        parts.append(f"Metadata:\n{render_metadata(metadata)}")
    if not parts:
        parts.append("Analyze the supplied frame.")
    return "\n\n".join(parts)


def analyze_frame(
    image_path,
    *,
    timestamp: str = "",
    metadata=None,
    system_prompt: str | None = None,
    model: str | None = None,
    analyser=chat_image,
) -> str:
    """Analyse one image/frame; return the readable Markdown analysis."""
    image = Path(image_path)
    if not image.is_file():
        raise QwenCloudError(f"Image file not found: {image}")

    prompt = system_prompt if system_prompt is not None else load_system_prompt()
    user_prompt = build_user_prompt(timestamp=timestamp, metadata=metadata)
    return analyser(
        image,
        system_prompt=prompt,
        user_prompt=user_prompt,
        model=model,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", action="append", default=[],
                        help="Image/frame path; repeat for multiple images")
    parser.add_argument("--timestamp", action="append", default=[],
                        help="Optional timestamp label per image (matched by order)")
    parser.add_argument("--metadata", help="Path to a JSON file with arbitrary post metadata")
    parser.add_argument("--output", default="frame-analysis.md", help="Output readable analysis path")
    parser.add_argument("--model", help="Override the Qwen Cloud chat model (default: qwen3.8-flash)")
    parser.add_argument("--log-level", default="INFO")
    parser.add_argument("--no-save", action="store_true",
                        help="Skip MongoDB/SQLite/CSV result storage for this run")
    args = parser.parse_args(argv)

    setup_logging("step_3", args.log_level)

    if not args.image:
        print("No images supplied; Step 3 (image/frame analysis) skipped.")
        return 0

    metadata = None
    if args.metadata:
        metadata = json.loads(Path(args.metadata).read_text(encoding="utf-8"))

    timestamps = args.timestamp or [""] * len(args.image)

    sections: list[str] = ["# Multimodal social semiotics — Step 3 frame analysis", ""]
    for i, raw in enumerate(args.image):
        image = Path(raw)
        if not image.is_file():
            print(f"Image file not found: {image}; skipped.")
            continue
        stamp = timestamps[i] if i < len(timestamps) else ""
        try:
            analysis = analyze_frame(image, timestamp=stamp, metadata=metadata, model=args.model)
        except QwenCloudError as exc:
            print(f"Step 3 failed on {image.name}: {exc}", file=sys.stderr)
            return 1
        heading = f"## {image.name}"
        if stamp:
            heading += f" ({stamp})"
        sections += [heading, "", analysis, ""]

    if len(sections) == 3:  # header only: every image missing
        print("No readable images supplied; Step 3 skipped.")
        return 0

    Path(args.output).write_text("\n".join(sections), encoding="utf-8")
    print(f"Wrote {args.output}")
    if not args.no_save:
        for image in args.image:
            save_step_result(
                "3",
                source_id=Path(image).name,
                payload={"image": image, "model": args.model},
                readable="\n".join(sections),
                csv_row={"image": image, "output": args.output},
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())