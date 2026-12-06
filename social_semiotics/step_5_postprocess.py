"""Step 5: postprocess — structured output from the readable analysis (#436).

Use a smaller model (default ``qwen3.6-flash``; exact model selectable later
per the issue, override with ``LACLAUGPT_QWENCLOUD_POSTPROCESS_MODEL``) to
convert the Step 4 readable analysis into a minimal JSON envelope *without
adding interpretations or replacing the original readable analysis*.

The human-written system prompt from ``system_prompts/step_5_postprocess.md``
is preserved verbatim. Per the issue the structure stays minimal: the JSON
holds the full readable analysis verbatim under ``analysis``. No analytical
categories, codebooks or formal input schema are invented here; a downstream
cleaning process (outside this module) may structure the content further.

Usage — local test interface (not the future post schema):::

    python social_semiotics/step_5_postprocess.py \\
        --analysis social-semiotics.md --output postprocessed.json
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
from social_semiotics.storage import save_step_result

LOG = logging.getLogger("social_semiotics.step_5")

PROMPT_PATH = Path(__file__).parent / "system_prompts" / "step_5_postprocess.md"
FALLBACK_SYSTEM_PROMPT = """## System Prompt

You are a data formatting assistant.

Convert the supplied Multimodal Social Semiotic Analysis of Populism into valid JSON according to the supplied schema.

Do not perform any new analysis.

Do not add, remove, reinterpret or modify scientific observations or interpretations.

Preserve:
- Original-language quotations.
- Timestamps.
- References to evidence.
- Distinctions between observations and interpretations.
- Uncertainties and alternative interpretations.

Use null for missing scalar values and empty arrays for missing lists.

Return only valid JSON.

Do not include Markdown, explanatory text or code fences."""

# Minimal structured envelope: the complete readable analysis, verbatim.
SCHEMA_DESCRIPTION = """{
  "analysis": "the complete readable analysis, verbatim, as a single JSON string"
}"""

DEFAULT_POSTPROCESS_MODEL = "qwen3.6-flash"


def load_system_prompt() -> str:
    """Return the human-written Step 5 formatting prompt (verbatim)."""
    if PROMPT_PATH.exists():
        return PROMPT_PATH.read_text(encoding="utf-8").strip()
    LOG.warning("system_prompts/step_5_postprocess.md not found; using embedded copy")
    return FALLBACK_SYSTEM_PROMPT.strip()


def build_user_prompt(analysis: str) -> str:
    """Supply the analysis and the minimal schema to the formatting model."""
    return (
        "Multimodal Social Semiotic Analysis of Populism:\n\n"
        f"{analysis}\n\n"
        "Schema:\n"
        f"{SCHEMA_DESCRIPTION}\n"
    )


def postprocess(
    analysis: str,
    *,
    system_prompt: str | None = None,
    model: str | None = None,
    analyser=chat_text,
) -> dict:
    """Convert the readable analysis into the minimal structured output.

    ``analyser`` is injectable for tests. The returned dict is parsed from
    the model's JSON; the analysis text is preserved verbatim inside it.
    """
    prompt = system_prompt if system_prompt is not None else load_system_prompt()
    resolved_model = (
        model
        or os_getenv("LACLAUGPT_QWENCLOUD_POSTPROCESS_MODEL")
        or DEFAULT_POSTPROCESS_MODEL
    )
    raw = analyser(prompt, build_user_prompt(analysis), model=resolved_model)
    return parse_json(raw)


def os_getenv(name: str) -> str | None:
    """Small indirection so tests can monkeypatch the model resolution."""
    import os

    return os.getenv(name)


def parse_json(raw: str) -> dict:
    """Parse the model's JSON, tolerating accidental code fences."""
    text = raw.strip()
    if text.startswith("```"):
        # A formatting model may still wrap; strip one fenced block.
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise QwenCloudError(f"Step 5 model returned invalid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise QwenCloudError("Step 5 structured output must be a JSON object")
    return parsed


def _run_dataset_mode(args: Any) -> int:
    """Researcher mode: read Step 4's results CSV and postprocess per post."""
    from social_semiotics.researcher import iter_dataset, run_step

    dataset = Path(args.dataset)
    if not dataset.is_file():
        print(f"Step 4 results CSV not found: {dataset}; run step_4_social_semiotics.py first.")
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
        analysis_path = post_dir / "social-semiotics.md"
        if not analysis_path.is_file():
            return source_id, {"skipped": "no Step 4 analysis"}, None, {"status": "skipped:no-step4"}

        structured = postprocess(analysis_path.read_text(encoding="utf-8"), model=args.model)
        out_json = post_dir / "postprocessed.json"
        out_json.write_text(json.dumps(structured, ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8")
        return (source_id,
                {"structured": structured},
                json.dumps(structured, ensure_ascii=False, indent=2),
                {"status": "ok", "output": str(out_json)})

    summary = run_step("5", rows, process, save=not args.no_save,
                       allow_cloud=args.allow_cloud)
    return 0 if summary["failed"] == 0 else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", help="Path to the readable analysis (Step 4 output)")
    parser.add_argument("--output", default="postprocessed.json", help="Output structured JSON path")
    parser.add_argument("--model", help="Override the smaller postprocess model (default: qwen3.6-flash)")
    parser.add_argument("--dataset", type=Path, default=None,
                        help="Researcher mode: path to the previous step's results CSV "
                             "(default: social_semiotics/out/step_4_results.csv)")
    parser.add_argument("--posts-dir", type=Path, default=None,
                        help="Researcher mode: per-post output directory from the earlier steps")
    parser.add_argument("--limit", type=int, default=None,
                        help="Researcher mode: process only the first N rows")
    parser.add_argument("--allow-cloud", action="store_true",
                        help="Researcher mode: allow sending restricted EP24 rows to the cloud "
                             "(gated by default)")
    parser.add_argument("--log-level", default="INFO")
    parser.add_argument("--no-save", action="store_true",
                        help="Skip MongoDB/SQLite/CSV result storage for this run")
    args = parser.parse_args(argv)

    setup_logging("step_5", args.log_level)

    if args.dataset:
        return _run_dataset_mode(args)

    if not args.analysis:
        parser.error("nothing to do; pass --analysis or --dataset")

    analysis_path = Path(args.analysis)
    if not analysis_path.is_file():
        print(f"Analysis file not found: {analysis_path}", file=sys.stderr)
        return 1
    analysis = analysis_path.read_text(encoding="utf-8")

    try:
        structured = postprocess(analysis, model=args.model)
    except QwenCloudError as exc:
        print(f"Step 5 failed: {exc}", file=sys.stderr)
        return 1

    Path(args.output).write_text(
        json.dumps(structured, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote {args.output}")
    if not args.no_save:
        save_step_result(
            "5",
            source_id=Path(args.output).stem,
            payload={"analysis": args.analysis, "structured": structured},
            readable=analysis,
            csv_row={"analysis": args.analysis, "output": args.output},
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())