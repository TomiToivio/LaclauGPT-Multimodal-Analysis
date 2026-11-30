#!/usr/bin/env python3
"""Step 8: basic evidence-backed Social Network Analysis for EP24.

The model extracts explicit relations. Deterministic code then constructs stable
Node-Edge-Node tables, calculates a deliberately small set of transparent SNA
metrics, persists additive outputs, and writes a human-readable descriptive SNA report.
"""
from __future__ import annotations

import json
import logging
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from ep24_cli import configure_step_cli
from ep24_entities import fold_key, resolution_lookup
from ep24_models import stage_model
from ep24_pipeline import (
    load_cumulative_csv,
    write_cumulative_csv,
)
from ep24_prompt_contract import effective_prompt_fingerprint
from ep24_sna import (
    SNA_SCHEMA_VERSION,
    apply_reconciliation_metrics,
    basic_metrics,
    extended_metrics,
    graph_from_edges,
    reconcile_actor_nodes,
    render_markdown_report,
)

logging.basicConfig(level=logging.DEBUG, format="%(asctime)s %(levelname)s %(message)s")
LOG = logging.getLogger("step_8_roihu_social_network_analysis")

PROMPT_VERSION = "ep24-sna-extraction/4.1-textbook-descriptive"

EXTRACTION_SYSTEM = """Extract only empirical actor-to-actor communication or institutional
relations from this EP24 record. One source video produces evidence-backed EVENTS,
not a complete social network. Return structured JSON with verbatim quotes.

STRICT NETWORK LAYER SEPARATION:
- Disagreement with an actor's policy is DNA, NOT social opposition.
- Endorsing EU membership is NOT a communication/support edge to the EU.
- A topical reference to Ukraine, NATO, the EU or a government does NOT by
  itself demonstrate an interaction. A news organization's authored mention
  of a named person can be a communication_mention event, but NOT direct contact.
- Generic audiences ('voters', 'citizens', 'people') are NOT identifiable actor
  nodes. Calls to vote may be documented in narrative but create no SNA edge.
- A social-media 'Followed by X' interface screenshot is a platform observation,
  NOT evidence of message transmission. Do not extract it as social contact.
- Do not infer committee membership from someone mentioning work in a committee;
  require explicit evidence of membership or confirmed employment.
- A publisher reporting or quoting a third party is a mediated quotation event,
  not a reply or direct communication with that speaker.
- A generic office ('Finland's defence minister') is a provisional role, not a
  verified person. Do not conflate roles, organizations, accounts and individuals.
- Explicitly distinguish relation families: communication_mention, reply,
  quotation, repost, direct_interaction, and institutional_affiliation.
  Never use 'support', 'opposition', 'advocacy', 'topic' as social ties.
- Prefer ZERO edges to a speculative or weakly inferred edge.
- Every edge requires two identifiable actors/organizations, a verbatim quote
  from original-source evidence (not DNA/model interpretation), and appropriate
  relation type. No inferred coordination, influence, motives or hidden ties.
- Keep single-video results descriptive; network power, hubs, programmer and
  switcher roles require aggregated longitudinal observations.
Use only standard Social Network Analysis: clearly defined actors, ties, direction,
evidence, sampling boundaries, and missingness. No additional political or
sociological interpretive theories. Return only descriptive SNA.
"""


# Output discipline is operational, not a change to the evidence or relation rules.
COMPACT_RETRY = (
    "\n\nRETRY: Previous output was incomplete or invalid. Return COMPLETE, MINIMAL JSON. "
    "Keep analysis_markdown below 250 characters. Use the shortest verbatim source quote "
    "that is sufficient to support each distinct relation; do not repeat words, quotes, "
    "or duplicate edges. Preserve every distinct supported relation; never invent an edge "
    "or return an empty list merely to fit the budget. Close all JSON strings, arrays and objects."
)


def _generation_options(evidence: str, system_prompt: str, budget: int) -> dict:
    """Reserve prompt capacity separately from the generated JSON budget.

    The evidence packet is bounded in characters, not tokenizer tokens. Reserve
    at least 16k input tokens (as Step 7 does), and more for unusual long or
    multilingual inputs. The configured context is a floor, never a cap on
    the room needed by the requested generation budget.
    """
    input_reserve = max(16384, len((evidence + system_prompt).encode("utf-8")) + 1024)
    return {
        "temperature": 0.0,
        "num_ctx": max(int(os.getenv("LACLAUGPT_STEP8_NUM_CTX", "16384")), input_reserve + budget),
        "num_predict": budget,
    }

def _models():
    """Import runtime-only dependencies after CLI parsing."""
    from pydantic import BaseModel, Field

    class SNAEdge(BaseModel):
        source_actor: str
        target_actor: str
        relation_type: str
        directed: bool = True
        evidence_quote: str
        confidence: float = Field(ge=0.0, le=1.0)

    class SNAResult(BaseModel):
        analysis_markdown: str
        edges: list[SNAEdge]

    return SNAResult


def source(lang: str) -> Path | None:
    explicit = os.getenv("LACLAUGPT_INPUT_CSV")
    if explicit:
        path = Path(explicit)
        return path if path.exists() else None
    for path in (Path(f"ep24_{lang}.csv"), Path(f"csv/tiktok_{lang}.csv")):
        if path.exists():
            return path
    return None


def _output_path(input_path: Path) -> Path:
    return Path(os.getenv("LACLAUGPT_OUTPUT_CSV") or input_path)



def extract_with_retries(ollama, *, model, evidence, base_budget, max_attempts, validate,
                         system_prompt: str, schema: dict):
    """Ask for structured SNA output, retrying with a larger budget before giving up (#405).

    The output budget doubles per attempt with context reserved for the full
    packet. A compact retry instruction also stops repetitive answers from
    consuming the larger budget. Never accept partial JSON as a successful row.
    """
    last_error: Exception | None = None
    last_reason = ""
    raw = ""
    attempts = max(1, max_attempts)
    for attempt in range(attempts):
        budget = max(1, base_budget) * (2 ** attempt)
        prompt = system_prompt + (COMPACT_RETRY if attempt else "")
        options = _generation_options(evidence, prompt, budget)
        response = ollama.chat(
            model=model,
            messages=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": evidence},
            ],
            format=schema,
            think=False,
            options=options,
        )
        raw = (response.get("message") or {}).get("content") or ""
        last_reason = str(response.get("done_reason") or "")
        try:
            return validate(raw)
        except Exception as exc:  # noqa: BLE001 - any invalid answer is retryable
            last_error = exc
            LOG.warning(
                "Step 8 invalid structured response attempt=%s/%s num_ctx=%s num_predict=%s "
                "response_chars=%s done_reason=%s error=%s",
                attempt + 1, attempts, options["num_ctx"], budget, len(raw), last_reason, exc,
            )
    truncated = last_reason == "length" or "EOF while parsing" in str(last_error)
    hint = (
        "response was truncated before the JSON closed (done_reason=length): raise "
        "LACLAUGPT_STEP8_NUM_PREDICT / LACLAUGPT_STEP8_NUM_CTX or inspect repetitive output"
        if truncated
        else "the model returned content that is not schema-valid"
    )
    raise ValueError(
        f"Step 8 structured JSON validation failed after {attempts} attempts "
        f"[{hint}]: {last_error}"
    ) from last_error

def _enrich_edges(edges, row) -> list[dict]:
    lookup = resolution_lookup(row.get("ep24_entity_resolution_json"))
    enriched: list[dict] = []
    for edge in edges:
        item = edge.model_dump()
        item["network_layer"] = (
            "institutional" if str(edge.relation_type).casefold() in
            {"institutional_affiliation", "affiliation"} else "communication"
        )
        item["evidence_modality"] = "source_packet"
        item["model_confidence"] = item.get("confidence")
        source_hit = lookup.get(fold_key(edge.source_actor))
        target_hit = lookup.get(fold_key(edge.target_actor))
        if source_hit:
            item["source_actor_id"] = source_hit["entity_id"]
            item["source_actor_canonical_name"] = source_hit["canonical_name"]
        if target_hit:
            item["target_actor_id"] = target_hit["entity_id"]
            item["target_actor_canonical_name"] = target_hit["canonical_name"]
        enriched.append(item)
    return enriched


def sna_evidence_report(row, *, model: str | None = None) -> tuple[str, dict, str]:
    """Current Step 8 evidence plus field-level visibility audit and prompt fingerprint.

    The packet and its per-field accounting come from the shared contract
    (``ep24_prompt_contract``), which is the single bounded, provenance-labelled builder
    Steps 4-8 use (#241). Its labelled sections identify which source/derived fields the
    model actually sees; fields that do not fit the budget are reported as dropped,
    without changing the authoritative input row.
    """
    from ep24_prompt_contract import build_stage_packet

    packet = build_stage_packet(8, row)
    by_field = {
        r.name: {
            "chars_available": r.original_chars,
            "chars_included": r.kept_chars,
            "truncated": r.kept_chars < r.original_chars,
            "dropped": r.omitted,
        }
        for r in packet.report
        if r.original_chars
    }
    report = {
        "fields_included": sum(not x["dropped"] for x in by_field.values()),
        "fields_truncated": sum(x["truncated"] for x in by_field.values()),
        "characters_lost": sum(x["chars_available"] - x["chars_included"] for x in by_field.values()),
        "by_field": by_field,
        "packet_chars": packet.used,
        "estimated_tokens": packet.token_estimate,
        "model_visible_chars": packet.model_visible_chars,
    }
    digest = effective_prompt_fingerprint(
        EXTRACTION_SYSTEM,
        f"{PROMPT_VERSION}\n{packet.text}",
        model or stage_model(8).name,
        {**_generation_options(packet.text, EXTRACTION_SYSTEM,
                               max(1, int(os.getenv("LACLAUGPT_STEP8_NUM_PREDICT", "2048")))),
         "retry_instruction": COMPACT_RETRY,
         "parse_attempts": max(1, int(os.getenv("LACLAUGPT_STEP8_PARSE_ATTEMPTS", "3")))},
    )
    return packet.text, report, digest


def _grounded_edge_candidates(edges, evidence: str):
    """Drop model-proposed relationships without a verbatim, visible quotation.

    Only quotes appearing inside the supplied bounded packet can support an
    edge; unrelated memory/RAG is not in that packet. This is a necessary, not
    sufficient, condition for a real-world relation.
    """
    # Only original-source fields can substantiate a quotation. The Step 8 packet
    # also contains DNA/model-derived statements and normalization metadata;
    # searching the entire packet would launder those into apparent source proof.
    source_fields = {"asr_transcript", "asr_translation", "ocr_1"}
    # Accept the real packet heading ("[field | label]") and the bare "[field]"
    # form, and a heading that opens the evidence string.
    sections = re.split(r"(?:^|\n)\[([^|\]]+?)(?: \| [^\]]+)?\]\n", evidence)
    original_spans = [
        sections[i + 1].removesuffix(" [TRUNCATED]")
        for i in range(1, len(sections) - 1, 2)
        if sections[i].strip() in source_fields
    ]
    normalized = [re.sub(r"\s+", " ", span).casefold() for span in original_spans]
    accepted = []
    for edge in edges:
        quote = re.sub(r"\s+", " ", str(edge.evidence_quote or "")).strip()
        if (len(quote) < 12 or not any(quote.casefold() in span for span in normalized)
                or not str(edge.source_actor).strip()
                or not str(edge.target_actor).strip()
                or fold_key(edge.source_actor) == fold_key(edge.target_actor)):
            LOG.warning(
                "sna_unsubstantiated_edge source=%s target=%s quote_chars=%d",
                edge.source_actor, edge.target_actor, len(quote),
            )
            continue
        accepted.append(edge)
    return accepted


# Only relation families supported by this empirical communication/affiliation layer.
_ALLOWED_RELATIONS = {
    "communication_mention", "mention", "reply", "quotation", "repost",
    "direct_interaction", "institutional_affiliation", "affiliation", "reported_statement",
}
_FORBIDDEN_NODE_LABELS = {
    "voters", "the voters", "general electorate", "citizens", "people",
    "audience", "the public", "european union membership", "eu membership",
}
def _network_relation_gate(edges):
    """Fail closed on ideological edges and generic-audience endpoints."""
    accepted = []
    for edge in edges:
        relation = str(edge.relation_type).strip().casefold()
        source = str(edge.source_actor).strip().casefold()
        target = str(edge.target_actor).strip().casefold()
        if relation == "quotation":
            # Attribution ("X said that") alone is reported speech, not verbatim quoting.
            quote = str(edge.evidence_quote).casefold()
            if any(marker in quote for marker in ("sanoi, että", "said that", "reported that")):
                edge.relation_type = "reported_statement"
                relation = "reported_statement"
        if relation not in _ALLOWED_RELATIONS:
            LOG.warning("sna_non_social_relation relation=%s", relation)
            continue
        if (source in _FORBIDDEN_NODE_LABELS or target in _FORBIDDEN_NODE_LABELS
            or "electorate" in target or "voters" in target):
            LOG.warning("sna_generic_actor relation=%s target=%s", relation, target)
            continue
        if relation in {"mention", "communication_mention", "reported_statement", "quotation"}:
            # A mention alone is not evidence of reciprocal interaction.
            # The downstream graph records directed source-authored reference only.
            pass
        if relation in {"affiliation", "institutional_affiliation"}:
            # A weak topical mention does not prove membership.
            q = str(edge.evidence_quote).casefold()
            if not any(token in q for token in (
                "member of", "member", "jäsen", "edustaja", "elected",
                "työskentelen", "työskennellyt", "employee", "works for",
                # First-person service wording is explicit membership evidence too:
                # "I have worked in Parliament" asserts the affiliation the gate
                # exists to verify, so refusing it is a false negative (#238).
                "worked in", "worked for", "have worked",
                "minister", "ministeri", "puolueen",
            )):
                LOG.warning("sna_affiliation_unverified target=%s", target)
                continue
        accepted.append(edge)
    return accepted

def build_sna_evidence(row) -> str:
    """Backward-compatible interface for source-grounded Step 8 evidence."""
    from ep24_prompt_contract import build_stage_packet

    return build_stage_packet(8, row).text


def _write_graph_exports(output_path: Path, all_nodes: list[dict], all_edges: list[dict]) -> None:
    base = output_path.with_suffix("")
    nodes_path = Path(str(base) + ".sna_nodes.csv")
    edges_path = Path(str(base) + ".sna_edges.csv")
    nodes_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(all_nodes).to_csv(nodes_path, index=False)
    pd.DataFrame(all_edges).to_csv(edges_path, index=False)
    LOG.info("SNA graph exports nodes=%s edges=%s", nodes_path, edges_path)


def _persist_mongo(df: pd.DataFrame, all_nodes: list[dict], all_edges: list[dict], source_path: Path, model: str) -> None:
    from roihu_storage import MongoStorage, StorageConfig, dataframe_to_documents

    config = StorageConfig.from_env()
    if not config.mongo_enabled:
        return
    storage = MongoStorage(config)
    run_id = os.getenv("SLURM_JOB_ID", "local-step8")
    try:
        cumulative = dataframe_to_documents(
            df,
            config=config,
            stage="sna",
            run_id=run_id,
            source_hint=str(source_path),
            model=model,
        )
        storage.patch_documents("dataframe", cumulative)
        graph_docs = []
        for kind, rows in (("node", all_nodes), ("edge", all_edges)):
            for raw in rows:
                doc = dict(raw)
                graph_id = str(doc.get(f"{kind}_id") or "")
                if not graph_id:
                    continue
                item_id = str(doc.get("canonical_item_id") or "")
                doc["_storage_id"] = f"sna:{kind}:{graph_id}:{item_id}" if item_id else f"sna:{kind}:{graph_id}"
                doc["graph_record_type"] = kind
                doc["sna_schema_version"] = SNA_SCHEMA_VERSION
                graph_docs.append(doc)
        storage.upsert_documents("sna", graph_docs)
        LOG.info("Mongo SNA persistence cumulative=%s graph=%s", len(cumulative), len(graph_docs))
    finally:
        storage.close()


def run_language(lang: str) -> Path | None:
    import ollama

    SNAResult = _models()
    input_path = source(lang)
    if input_path is None:
        LOG.warning("No CSV for %s", lang)
        return None
    output_path = _output_path(input_path)

    original = load_cumulative_csv(
        input_path, require_canonical=bool(os.getenv("LACLAUGPT_INPUT_CSV"))
    )
    limit = int(os.getenv("LACLAUGPT_MAX_ROWS", "100") or 100)
    df = original.copy()
    selected = df.head(limit) if limit > 0 else df
    output_columns = (
        "sna_analysis_markdown",
        "sna_report_markdown",
        "sna_castells_interpretation_markdown",
        "sna_nodes_json",
        "sna_edges_json",
        "sna_metrics_json",
        "sna_schema_version",
        "sna_prompt_version",
        "sna_castells_prompt_version",
        "sna_context_sha256",
        "sna_context_truncated",
        "sna_generated_at",
        "sna_status",
        "sna_error",
    )
    for column in output_columns:
        if column not in df.columns:
            df[column] = ""

    model = stage_model(8).name
    LOG.info("model=%s model_source=%s", model, stage_model(8).source)
    all_nodes: list[dict] = []
    all_edges: list[dict] = []

    for index, row in selected.iterrows():
        # An earlier attempt can already have populated these columns. If this
        # retry abstains or fails, do not ship stale successful SNA findings.
        # Clearing is restricted to Step 8-owned fields; all source and upstream
        # columns remain immutable under write_cumulative_csv's contract.
        for column in output_columns:
            df.at[index, column] = ""
        evidence, truncation, context_hash = sna_evidence_report(row, model=model)
        LOG.info("step8 row=%s context_sha256=%s packet_chars=%d tokens_est=%d fields_truncated=%d characters_lost=%d",
                 index, context_hash, len(evidence), truncation["estimated_tokens"],
                 truncation["fields_truncated"], truncation["characters_lost"])
        if not any(
            str(row.get(name) or "").strip().lower() not in ("", "[]", "{}", "null", "none", "nan")
            for name in ("asr_transcript", "asr_translation", "ocr_1", "dna_statements_json")
        ):
            df.at[index, "sna_status"] = "no_evidence"
            df.at[index, "sna_error"] = ""
            df.at[index, "sna_nodes_json"] = "[]"
            df.at[index, "sna_edges_json"] = "[]"
            df.at[index, "sna_metrics_json"] = json.dumps(
                {**basic_metrics([], []), "empty_reason": "no_source_evidence"},
                ensure_ascii=False, sort_keys=True,
            )
            continue

        try:
            # #405: step 8 had no output budget and no retry, so a truncated response became a
            # permanent row error (one real Finland row: "Invalid JSON: EOF").
            extracted = extract_with_retries(
                ollama,
                model=model,
                evidence=evidence,
                base_budget=int(os.getenv("LACLAUGPT_STEP8_NUM_PREDICT", "2048")),
                max_attempts=max(1, int(os.getenv("LACLAUGPT_STEP8_PARSE_ATTEMPTS", "3"))),
                validate=SNAResult.model_validate_json,
                system_prompt=EXTRACTION_SYSTEM,
                schema=SNAResult.model_json_schema(),
            )
            raw_edges = _enrich_edges(_network_relation_gate(_grounded_edge_candidates(extracted.edges, evidence)), row)
            nodes, edges = graph_from_edges(raw_edges, row)
            # Issue #197: enrichment only supplies a canonical id when the mention
            # matches a resolved label exactly, so a bare surname, a title-prefixed
            # form or an inflected form becomes its own actor:<hash> node even though
            # the row resolved that person. Reconcile conservatively BEFORE the
            # metrics, so node_count/density/degree are not inflated by the split.
            nodes, edges, reconciliation = reconcile_actor_nodes(nodes, edges, row)
            metrics = basic_metrics(nodes, edges)
            metrics["empty_reason"] = (
                "no_supported_actor_relation" if not edges else ""
            )
            metrics = apply_reconciliation_metrics(metrics, reconciliation)
            # #380 bullet 4: textbook measures, each carrying its own applicability statement.
            metrics["extended"] = extended_metrics(nodes, edges)
            if reconciliation["merged_count"] or reconciliation["ambiguous_count"]:
                LOG.info(
                    "identity reconciliation row=%s merged=%d ambiguous=%d unresolved=%d",
                    index, reconciliation["merged_count"],
                    reconciliation["ambiguous_count"], reconciliation["unresolved_count"],
                )
            report = render_markdown_report(
                row,
                nodes,
                edges,
                metrics,
                extracted.analysis_markdown,
            )

            # Preserve the historical Step 8 field meaning for legacy callers.
            df.at[index, "sna_analysis_markdown"] = extracted.analysis_markdown
            df.at[index, "sna_report_markdown"] = report
            df.at[index, "sna_castells_interpretation_markdown"] = ""  # retired compatibility field
            df.at[index, "sna_nodes_json"] = json.dumps(nodes, ensure_ascii=False, sort_keys=True)
            df.at[index, "sna_edges_json"] = json.dumps(edges, ensure_ascii=False, sort_keys=True)
            df.at[index, "sna_metrics_json"] = json.dumps(metrics, ensure_ascii=False, sort_keys=True)
            df.at[index, "sna_schema_version"] = SNA_SCHEMA_VERSION
            df.at[index, "sna_prompt_version"] = PROMPT_VERSION
            df.at[index, "sna_context_sha256"] = context_hash
            df.at[index, "sna_context_truncated"] = json.dumps(truncation, ensure_ascii=False, sort_keys=True)
            df.at[index, "sna_castells_prompt_version"] = ""  # retired compatibility field
            df.at[index, "sna_generated_at"] = datetime.now(timezone.utc).isoformat()
            df.at[index, "sna_status"] = "ok"
            df.at[index, "sna_error"] = ""
            all_nodes.extend(nodes)
            all_edges.extend(edges)
        except Exception as exc:
            df.at[index, "sna_status"] = "error"
            df.at[index, "sna_error"] = f"{type(exc).__name__}: {exc}"
            LOG.error("STEP8_ROW_ERROR item=%s type=%s retryable=true detail=%s",
                      row.get("_storage_id", ""), type(exc).__name__, exc)
            LOG.exception("SNA failed row=%s file=%s", index, input_path)

    # Mongo-derived cumulative rows can already contain Step 8 results from an
    # earlier attempt. Refresh only fields explicitly owned by this stage while
    # keeping source metadata and every upstream stage immutable.
    write_cumulative_csv(original, df, output_path, mutable_columns=output_columns)
    _write_graph_exports(output_path, all_nodes, all_edges)
    try:
        _persist_mongo(df, all_nodes, all_edges, output_path, model)
    except Exception:
        LOG.exception("Mongo SNA persistence failed; CSV graph artifacts remain authoritative compatibility outputs")
    LOG.info("Step 8 complete input=%s output=%s rows=%s nodes=%s edges=%s",
             input_path, output_path, len(df), len(all_nodes), len(all_edges))
    return output_path


if __name__ == "__main__":
    selection = configure_step_cli(8, sys.argv[1:])
    if selection.remaining_argv:
        raise SystemExit(f"unrecognized arguments: {' '.join(selection.remaining_argv)}")
    if os.getenv("LACLAUGPT_INPUT_CSV"):
        run_language("")
    else:
        for language in os.getenv(
            "LACLAUGPT_LANGUAGES", "fi,sv,pl,pt,de,es,hu,hr,fr,bg,en"
        ).split(","):
            run_language(language.strip())
