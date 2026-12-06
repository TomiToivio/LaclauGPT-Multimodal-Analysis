"""Shared researcher workflow helpers for the five-step pipeline (issue #436).

The milestone asks for a workflow where a configured researcher can run each
script directly from ``social_semiotics/``:

    python step_1_preprocess.py
    python step_2_video_analysis.py
    ...
    python step_5_postprocess.py

and each step reads the previous step's saved results, processes the
applicable records, prints/logs progress and writes its own intermediate
results. This module provides the shared pieces:

- ``iter_dataset`` — read a dataset/results CSV, with country and limit filters;
- ``run_step``    — the per-step loop: log every record, call a row processor,
  persist via the storage layer, survive per-record failures, print a summary;
- ``is_restricted_ep24`` — recognise restricted EP24 research rows so cloud
  calls can be gated (see the issue's data-protection boundary).

Defaults come from the environment so the plain invocations above work:

- ``LACLAUGPT_SOCSEM_DATASET_CSV``  (default ``data/ep24/fi_sample.csv``)
- ``LACLAUGPT_SOCSEM_COUNTRY``      (e.g. ``Finland``)
- ``LACLAUGPT_SOCSEM_LIMIT``        (e.g. ``10``)
"""

from __future__ import annotations

import csv
import json
import logging
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

from social_semiotics.storage import StepResultWriter

LOG = logging.getLogger("social_semiotics.researcher")

DEFAULT_DATASET_CSV = Path("data/ep24/fi_sample.csv")

#: Restricted EP24 research data must never reach an external model API unless
#: the researcher explicitly opts in for approved infrastructure. This is the
#: issue's data-protection boundary, not a gitignore concern.
RESTRICTED_EP24_MARKERS = (
    "/scratch/project_2009497/",
    "MobileBackup/",
    "alls://EP2024",
    "s3allas:EP2024",
)


def dataset_csv() -> Path:
    return Path(os.getenv("LACLAUGPT_SOCSEM_DATASET_CSV") or DEFAULT_DATASET_CSV)


def dataset_country() -> str | None:
    value = os.getenv("LACLAUGPT_SOCSEM_COUNTRY", "").strip()
    return value or None


def dataset_limit() -> int | None:
    value = os.getenv("LACLAUGPT_SOCSEM_LIMIT", "").strip()
    return int(value) if value.isdigit() else None


def iter_dataset(
    path: Path | None = None,
    *,
    country: str | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Read a dataset (or previous-step results) CSV into rows.

    ``country`` filters on any of the common country columns
    (``country``, ``Country``, ``country_name``) with a case-insensitive
    substring match, so ``fi``, ``Finland`` and ``SUOMI`` all work.
    """
    source = Path(path or dataset_csv())
    if not source.is_file():
        raise FileNotFoundError(f"dataset CSV not found: {source}")

    with source.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    if country:
        country_cols = [c for c in (rows[0].keys() if rows else [])
                        if c.lower() in ("country", "country_name")]
        wanted = country.strip().lower()
        if country_cols:
            rows = [r for r in rows
                    if wanted in str(r.get(country_cols[0], "") or "").lower()]
        else:
            LOG.warning("country filter '%s' ignored: no country column in %s",
                        country, source)

    if limit is not None and limit >= 0:
        rows = rows[:limit]
    return rows


def is_restricted_ep24(row: dict[str, Any]) -> bool:
    """True when a row references restricted EP24 research material.

    A row is restricted when its media/path fields carry the EP24 research
    markers, or when it advertises a country in the 2024 EP24 country set.
    Restriction is about the data, not about whether the current machine is
    allowed to read it: the rule is that it must not leave the protected
    environment for external model APIs.
    """
    joined = " ".join(
        str(v or "") for k, v in row.items()
        if k.lower() in ("video_filename", "allas_filename", "video_url", "frames", "media")
    )
    if any(marker in joined for marker in RESTRICTED_EP24_MARKERS):
        return True
    country = str(row.get("country", "") or "").lower()
    return country in ("bg", "bulgaria", "de", "germany", "es", "spain",
                       "fi", "finland", "fr", "france", "hr", "croatia",
                       "hu", "hungary", "pl", "poland", "pt", "portugal",
                       "sv", "sweden")


def run_step(
    step: str,
    rows: list[dict[str, Any]],
    process_row: Callable[[dict[str, Any]], tuple[str, dict[str, Any], str | None, dict[str, Any]]],
    *,
    save: bool = True,
    allow_cloud: bool = False,
    gate_cloud: bool = True,
) -> dict[str, Any]:
    """Run one step over dataset rows with logging and per-row persistence.

    ``process_row`` receives one row and returns
    ``(source_id, payload, readable, csv_row)``. The step calls the same
    processor for every row and the caller supplies overrides from the CLI;
    no new framework is introduced.

    When ``gate_cloud`` is true (the default), restricted EP24 rows are
    skipped unless ``allow_cloud`` is set — the issue forbids sending
    restricted research data to external models. Skips are counted and logged,
    never silently dropped.
    """
    writer = StepResultWriter(step=step) if save else None
    summary: dict[str, Any] = {"rows": len(rows), "processed": 0,
                               "skipped_restricted": 0, "failed": 0}
    LOG.info("step %s: %d record(s)", step, len(rows))

    for index, row in enumerate(rows, start=1):
        if gate_cloud and not allow_cloud and is_restricted_ep24(row):
            summary["skipped_restricted"] += 1
            LOG.info("[%d/%d] skipped: restricted EP24 row (cloud call gated)", index, len(rows))
            if writer is not None:
                writer.save(next(iter(row.values()), f"row_{index:05d}") or f"row_{index:05d}",
                            {"skipped": "restricted EP24 (cloud gated)"},
                            csv_row={"status": "skipped:restricted"})
            continue

        try:
            source_id, payload, readable, csv_row = process_row(row)
        except Exception as exc:  # noqa: BLE001 - one bad record must not kill the run
            summary["failed"] += 1
            LOG.error("[%d/%d] failed: %s", index, len(rows), exc)
            if writer is not None:
                writer.save(row.get("source_id") or f"row_{index:05d}",
                            {"error": str(exc)},
                            readable=None,
                            csv_row={"status": "error", "error": str(exc)})
            continue

        summary["processed"] += 1
        LOG.info("[%d/%d] processed %s", index, len(rows), source_id)
        if writer is not None:
            writer.save(source_id, payload, readable, csv_row)

    if writer is not None:
        summary["csv_results"] = str(writer.finish() or "")
    LOG.info("step %s done: %s", step, summary)
    print(f"Step {step} summary: {json.dumps(summary, ensure_ascii=False)}")
    return summary


def read_text(path: str | Path | None) -> str:
    if not path:
        return ""
    return Path(path).read_text(encoding="utf-8", errors="replace")