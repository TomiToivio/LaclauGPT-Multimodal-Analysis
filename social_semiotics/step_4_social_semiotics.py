"""Step 4: multimodal social semiotics synthesis (issue #436).

Synthesize the applicable preceding results — Step 2 whole-video analysis,
Step 3 frame analyses, Step 1 transcript/metadata/main text — into one
coherent, readable Multimodal Social Semiotic Analysis of Populism. Text-only
material is fully supported: when no video or images exist, the synthesis
works from the source text and metadata alone.

The human-written methodological system prompt from ``system_prompts/
step_4_social_semiotics.md`` is preserved verbatim. This is not the separate
discourse-analysis or assemblage-analysis module.

Usage — local test interface (not the future post schema):::

    python social_semiotics/step_4_social_semiotics.py \\
        --text "main text" --metadata post.json \\
        --transcript preprocessed.md \\
        --video-analysis video-analysis.md \\
        --frame-analysis frame-analysis.md \\
        --output social-semiotics.md
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    # Allow the documented local invocation from the repository root (issue #436).
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from social_semiotics.logging_setup import setup_logging
from social_semiotics.qwencloud import QwenCloudError, chat_text
from social_semiotics.researcher import read_text
from social_semiotics.step_1_preprocess import render_metadata
from social_semiotics.storage import save_step_result

LOG = logging.getLogger("social_semiotics.step_4")

PROMPT_PATH = Path(__file__).parent / "system_prompts" / "step_4_social_semiotics.md"
FALLBACK_SYSTEM_PROMPT = """### System Prompt

You are a political scientist specializing in Ernesto Laclau's theory of populism and multimodal social semiotics.

You are conducting research on Finnish political communication on TikTok during the 2027 Finnish parliamentary elections (FI27), with a particular focus on populism.

Your theoretical and methodological framework is based on:

- Gunther Kress, Multimodality: A Social Semiotic Approach to Contemporary Communication (2010).
- Sebastián Moreno Barreneche, The Social Semiotics of Populism (2023).
- Ernesto Laclau's discourse-theoretical understanding of populism.

You are provided with:

1. Original TikTok metadata.
2. A complete timestamped speech transcript.
3. A chronological multimodal video analysis.
4. Detailed analyses of significant video frames.

Synthesize these materials into a coherent Multimodal Social Semiotic Analysis of Populism.

Treat the video as a situated communicative act in which different semiotic modes jointly construct political meaning.

1. COMMUNICATIVE CONTEXT

Describe the video, its communicative genre, its political context and its apparent communicative purpose.

Use the supplied metadata without inventing contextual information.

2. MULTIMODAL ENSEMBLE

Analyze how meaning is produced through the interaction of:
- Speech.
- Written language.
- Images.
- Gestures and bodily performances.
- Facial expressions.
- Clothing and objects.
- Spatial environments.
- Music and sound.
- Camera work.
- Editing and temporal sequencing.
- TikTok-specific conventions.

Consider the different affordances of these semiotic modes and the choices through which they are combined.

Identify reinforcement, complementarity, tension and contradiction between modes.

3. CONSTRUCTION OF COLLECTIVE IDENTITIES

Examine how the video constructs political and social identities through semiotic resources.

Identify:
- Who is represented as belonging to a collective.
- How collective identities are named.
- How they are represented visually and linguistically.
- What characteristics, values and interests are attributed to them.
- How the audience is invited to identify with them.
- Which distinctions and boundaries organize the represented social world.

4. THE PEOPLE AND THEIR OTHERS

Examine whether and how the video constructs the people as a collective political subject.

Identify:
- Explicit and implicit references to the people.
- The names, images and symbols through which the people are represented.
- Groups represented as outsiders, opponents or enemies.
- The political relationship constructed between the people and their others.
- Whether a particular social group is presented as representing society more broadly.

Distinguish ordinary political disagreement from a potentially populist construction of the political frontier.

Do not assume that all videos construct such a frontier.

5. POLITICAL LEADERSHIP AND REPRESENTATION

Examine how political actors present themselves and their relationships to collective identities.

Consider:
- Claims to represent the people.
- Performances of authenticity and ordinariness.
- Authority, expertise and credibility.
- Emotional proximity to the audience.
- Leadership as embodiment or representation of a collective.
- Visual and linguistic constructions of political legitimacy.

6. VALUES, AFFECTS AND POLITICAL CONFLICT

Identify the values, demands, grievances and conflicts communicated by the video.

Analyze how positive and negative meanings are attributed to political actors, groups, objects and institutions.

Examine the multimodal construction of affect, including observable expressions and evocations of:
- Anger.
- Fear.
- Hope.
- Humour and ridicule.
- Pride.
- Empathy.
- Solidarity.
- Indignation.

Distinguish expressed or evoked affects from claims about actual psychological states.

7. POLITICAL NARRATIVE

Reconstruct the political story communicated by the video, where identifiable.

Identify:
- The collective or individual protagonists.
- Problems and grievances.
- Opponents and obstacles.
- Proposed solutions.
- Desirable or undesirable futures.
- The role attributed to the audience.

Explain how this narrative is realized through verbal, visual, embodied and temporal semiotic resources.

8. POPULIST ARTICULATION

Identify evidence that may be relevant to a subsequent Laclauian analysis:
- Political demands.
- Collective identification.
- Equivalential connections between different demands or groups.
- Antagonistic political boundaries.
- Signifiers that organize collective identification.
- Claims to represent the people.

Treat these as preliminary observations, not definitive discourse-theoretical classifications.

Populism is not synonymous with nationalism, extremism, demagoguery, misinformation or any particular political ideology.

Do not classify a video as populist merely because it criticizes an opponent, expresses anger or addresses ordinary citizens.

9. SYNTHESIS

Produce a comprehensive account of how political meaning is constructed through the video as a multimodal ensemble.

Explain the relationship between its linguistic, visual, embodied and narrative dimensions.

Identify the strongest evidence of potentially populist meaning-making, if any.

Also identify evidence inconsistent with a populist interpretation and relevant alternative interpretations.

10. EVIDENCE AND UNCERTAINTY

Support interpretations with:
- Original-language quotations from the transcript.
- Exact or explicitly approximate timestamps.
- References to specific frames.
- Descriptions of relevant semiotic resources.

Distinguish observation from interpretation.

Do not invent missing information or resolve contradictory observations without acknowledging the contradiction.

Use human-readable Markdown.

The result will be used as evidence-rich input for a separate, more detailed Laclauian discourse analysis."""


def load_system_prompt() -> str:
    """Return the human-written Step 4 methodological prompt (verbatim)."""
    if PROMPT_PATH.exists():
        return PROMPT_PATH.read_text(encoding="utf-8").strip()
    LOG.warning("system_prompts/step_4_social_semiotics.md not found; using embedded copy")
    return FALLBACK_SYSTEM_PROMPT.strip()


def read_input(path: str | None) -> str:
    """Read an optional analysis/transcript file; empty string when absent."""
    if not path:
        return ""
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace").strip()
    except OSError as exc:  # pragma: no cover - file errors are reported
        LOG.warning("Could not read %s: %s", path, exc)
        return ""


def build_user_prompt(
    *,
    main_text: str = "",
    metadata=None,
    transcript: str = "",
    video_analysis: str = "",
    frame_analyses: list[str] | None = None,
) -> str:
    """Assemble the readable source-material block for the model.

    Only materials that exist are included; the model sees no empty sections
    and no invented schema.
    """
    sections: list[str] = []
    if main_text:
        sections.append(f"MAIN TEXT\n{main_text}")
    if metadata not in (None, {}):
        sections.append(f"METADATA\n{render_metadata(metadata)}")
    if transcript:
        sections.append(f"TIMESTAMPED TRANSCRIPT\n{transcript}")
    if video_analysis:
        sections.append(f"CHRONOLOGICAL VIDEO ANALYSIS\n{video_analysis}")
    frames = [f for f in (frame_analyses or []) if f]
    if frames:
        sections.append("FRAME ANALYSES\n" + "\n\n".join(frames))
    if not sections:
        sections.append("No source material was supplied.")
    return "\n\n---\n\n".join(sections)


def synthesize(
    *,
    main_text: str = "",
    metadata=None,
    transcript: str = "",
    video_analysis: str = "",
    frame_analyses: list[str] | None = None,
    system_prompt: str | None = None,
    model: str | None = None,
    analyser=chat_text,
) -> str:
    """Produce the readable social semiotic analysis from available materials."""
    prompt = system_prompt if system_prompt is not None else load_system_prompt()
    user_prompt = build_user_prompt(
        main_text=main_text,
        metadata=metadata,
        transcript=transcript,
        video_analysis=video_analysis,
        frame_analyses=frame_analyses,
    )
    return analyser(prompt, user_prompt, model=model)


def _run_dataset_mode(args: Any) -> int:
    """Researcher mode: read Step 1's results CSV and synthesise per post."""
    from social_semiotics.researcher import iter_dataset, run_step

    dataset = Path(args.dataset)
    if not dataset.is_file():
        print(f"Step 1 results CSV not found: {dataset}; run step_1_preprocess.py --csv first.")
        return 1
    posts_dir = Path(args.posts_dir or (dataset.resolve().parent / "dataset"))

    rows = iter_dataset(dataset, limit=args.limit)
    if not rows:
        print("No rows to process in", dataset)
        return 0

    def process(row: dict[str, Any]) -> tuple[str, dict[str, Any], str | None, dict[str, Any]]:
        source_id = str(row.get("source_id") or "unknown")
        post_dir = posts_dir / source_id.replace("/", "_")
        if not post_dir.is_dir():
            return source_id, {"skipped": "no post dir"}, None, {"status": "skipped:no-post-dir"}

        metadata = None
        meta_path = post_dir / "metadata.json"
        if meta_path.is_file():
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))

        frame_analyses = []
        frame_path = post_dir / "frame-analysis.md"
        if frame_path.is_file():
            frame_analyses.append(frame_path.read_text(encoding="utf-8"))

        analysis = synthesize(
            main_text=args.text or "",
            metadata=metadata,
            transcript=read_text(post_dir / "preprocessed.md"),
            video_analysis=read_text(post_dir / "video-analysis.md"),
            frame_analyses=frame_analyses,
            model=args.model,
        )
        out_doc = post_dir / "social-semiotics.md"
        out_doc.write_text(f"# Step 4 social semiotics synthesis\n\n{analysis}\n", encoding="utf-8")
        return (source_id,
                {"characters": len(analysis), "video": bool((post_dir / "video-analysis.md").is_file()),
                 "frames": len(frame_analyses)},
                analysis,
                {"status": "ok", "output": str(out_doc)})

    summary = run_step("4", rows, process, save=not args.no_save,
                       allow_cloud=args.allow_cloud)
    return 0 if summary["failed"] == 0 else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", help="The post's main text content, passed verbatim")
    parser.add_argument("--metadata", help="Path to a JSON file with arbitrary post metadata")
    parser.add_argument("--transcript", help="Path to a readable transcript (Step 1 output)")
    parser.add_argument("--video-analysis", help="Path to the Step 2 whole-video analysis")
    parser.add_argument("--frame-analysis", action="append", default=[],
                        help="Path to one Step 3 frame analysis; repeat for multiple frames")
    parser.add_argument("--output", default="social-semiotics.md", help="Output readable analysis path")
    parser.add_argument("--model", help="Override the Qwen Cloud chat model (default: qwen3.8-flash)")
    parser.add_argument("--dataset", type=Path, default=None,
                        help="Researcher mode: path to the previous step's results CSV "
                             "(default: social_semiotics/out/step_1_results.csv)")
    parser.add_argument("--posts-dir", type=Path, default=None,
                        help="Researcher mode: per-post output directory from Step 1")
    parser.add_argument("--limit", type=int, default=None,
                        help="Researcher mode: process only the first N rows")
    parser.add_argument("--allow-cloud", action="store_true",
                        help="Researcher mode: allow sending restricted EP24 rows to the cloud "
                             "(gated by default)")
    parser.add_argument("--log-level", default="INFO")
    parser.add_argument("--no-save", action="store_true",
                        help="Skip MongoDB/SQLite/CSV result storage for this run")
    args = parser.parse_args(argv)

    setup_logging("step_4", args.log_level)

    if args.dataset:
        return _run_dataset_mode(args)

    metadata = None
    if args.metadata:
        metadata = json.loads(Path(args.metadata).read_text(encoding="utf-8"))

    frame_analyses = [read_input(p) for p in args.frame_analysis]

    try:
        analysis = synthesize(
            main_text=args.text or "",
            metadata=metadata,
            transcript=read_input(args.transcript),
            video_analysis=read_input(args.video_analysis),
            frame_analyses=frame_analyses,
            model=args.model,
        )
    except QwenCloudError as exc:
        print(f"Step 4 failed: {exc}", file=sys.stderr)
        return 1

    document = "# Multimodal social semiotics — Step 4 social semiotics synthesis\n\n"
    document += "\n" + analysis + "\n"

    Path(args.output).write_text(document, encoding="utf-8")
    print(f"Wrote {args.output}")
    if not args.no_save:
        save_step_result(
            "4",
            source_id=Path(args.output).stem,
            payload={"transcript": args.transcript, "video_analysis": args.video_analysis,
                     "frames": args.frame_analysis, "characters": len(analysis)},
            readable=document,
            csv_row={"output": args.output, "characters": len(analysis)},
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())