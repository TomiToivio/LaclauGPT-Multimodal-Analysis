"""Run one numbered EP24 stage on only Mongo-eligible cumulative records.

The numbered analysis scripts remain simple and legacy-compatible. This wrapper
owns country ordering, partial-pipeline eligibility, small durable batches,
checkpointing, atomic Mongo claims and optional Redis coordination.
"""
from __future__ import annotations

import argparse
import logging
import os
import subprocess
import sys
import tempfile
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from ep24_allas import stage_media
from ep24_pipeline import recover_allas_filename, recover_media_identity
from ep24_backups import write_checkpoint
from ep24_context import enrich_dataframe, update_retrieval
from ep24_redis import RedisCoordinator
from ep24_cli import normalize_country
from roihu_storage import MongoStorage, StorageConfig
import ep24_logs

LOG = logging.getLogger("ep24_stage")
PRIORITY = ("finland", "poland", "portugal")


def countries() -> list[str]:
    explicit = os.getenv("LACLAUGPT_COUNTRIES", "").strip()
    if explicit:
        raw = [x.strip().casefold() for x in explicit.split(",") if x.strip()]
    else:
        root = Path(os.getenv(
            "LACLAUGPT_EP24_INPUT_ROOT",
            "/scratch/project_2009497/LaclauGPT-Private/analysis/ep24_reprocess/data/to_reprocess",
        ))
        raw = [p.stem.removeprefix("ep24_").casefold() for p in root.glob("ep24_*.csv")]
    return sorted(
        set(raw),
        key=lambda c: ((PRIORITY.index(c) if c in PRIORITY else len(PRIORITY)), c),
    )


def status_path(step: int) -> str:
    return f"_pipeline.step_{step:02d}"


def eligible_query(step: int, *, retry_errors: bool, force: bool) -> dict:
    # Opt-in non-blocking gate (#342). Off by default so existing runs keep their exact behaviour;
    # when enabled, a stage is prefiltered on the data it consumes rather than on a predecessor's
    # "complete" status, and the row-level assessment in ep24_eligibility decides the rest.
    if os.environ.get("LACLAUGPT_EP24_NONBLOCKING") == "1" and not force:
        from ep24_eligibility import nonblocking_query
        return nonblocking_query(step, retry_errors=retry_errors)
    query: dict = {}
    if step > 1:
        query[f"{status_path(step - 1)}.status"] = "complete"
    # Step 5 preserves every claimed row in Mongo. Only quality-OK rows
    # proceed to Step 6 and beyond; REPROCESS/DELETE remain auditable.
    if step >= 6:
        query["processing_status"] = {"$in": ["OK", "ok"]}
    if step == 2:
        query["preprocess_status"] = {"$in": ["ok", "cached"]}
        query["frame_file"] = {"$exists": True, "$nin": ["", None]}
        query["frame_timestamp_seconds"] = {"$exists": True, "$nin": ["", None]}
    elif step == 3:
        query["frame_analysis_status"] = {"$in": ["ok", "cached"]}
    if not force:
        allowed = ["pending", "retry"]
        if retry_errors:
            allowed.append("error")
        query["$or"] = [
            {f"{status_path(step)}.status": {"$exists": False}},
            {f"{status_path(step)}.status": {"$in": allowed}},
        ]
    return query


def claim_batch(
    storage: MongoStorage,
    step: int,
    run_id: str,
    *,
    batch_size: int,
    retry_errors: bool,
    force: bool,
    stale_hours: int = 6,
) -> list[dict]:
    from pymongo import ReturnDocument

    collection = storage.db[storage.collection_name("dataframe")]
    now = datetime.now(timezone.utc)
    stale = now - timedelta(hours=stale_hours)
    try:
        collection.update_many(
            {
                f"{status_path(step)}.status": "claimed",
                f"{status_path(step)}.claimed_at": {"$lt": stale.isoformat()},
            },
            {
                "$set": {
                    f"{status_path(step)}.status": "retry",
                    f"{status_path(step)}.recovered_at": now.isoformat(),
                }
            },
        )
    except Exception as exc:
        # A MongoDB ping can succeed even when this identity has no collection
        # write privileges. Explain the failed permission without logging the URI.
        from pymongo.errors import OperationFailure
        if isinstance(exc, OperationFailure) and exc.code == 13:
            raise RuntimeError(
                "EP24 MongoDB write authorization failed for "
                f"database={storage.config.mongo_database!r}, "
                f"collection={storage.collection_name('dataframe')!r}. "
                "Check LACLAUGPT_MONGO_URI credentials and authSource, "
                "and grant the service user readWrite on this database "
                "(or equivalent least-privilege collection write permissions). "
                "MongoDB ping only checks connectivity, not write access. "
                "Do not expose credentials in logs."
            ) from exc
        raise

    claimed: list[dict] = []
    query = eligible_query(step, retry_errors=retry_errors, force=force)
    sample_file = os.getenv("LACLAUGPT_SAMPLE_IDS_FILE", "").strip()
    if sample_file:
        sample_path = Path(sample_file)
        if not sample_path.is_file():
            raise FileNotFoundError(f"sample IDs file missing: {sample_path}")
        sample_ids = [line.strip() for line in sample_path.read_text().splitlines() if line.strip()]
        if not sample_ids or len(set(sample_ids)) != len(sample_ids):
            raise ValueError("sample IDs file must contain unique nonempty _storage_id values")
        query = {"$and": [query, {"_storage_id": {"$in": sample_ids}}]}
    while len(claimed) < batch_size:
        doc = collection.find_one_and_update(
            query,
            {
                "$set": {
                    f"{status_path(step)}.status": "claimed",
                    f"{status_path(step)}.run_id": run_id,
                    f"{status_path(step)}.claimed_at": now.isoformat(),
                }
            },
            sort=[("_storage_id", 1)],
            return_document=ReturnDocument.AFTER,
        )
        if not doc:
            break
        claimed.append(doc)
        query = {
            "$and": [
                query,
                {"_storage_id": {"$nin": [d["_storage_id"] for d in claimed]}},
            ]
        }
    return claimed


def valid_media_identity(doc: dict) -> bool:
    """Step 1 requires both a resolvable video ID and an Allas object key."""
    from ep24_schema import value

    video_id, _ = recover_media_identity(doc)
    try:
        filename = recover_allas_filename(doc)
    except ValueError:
        return False
    return bool(video_id.strip() and filename.strip())


def exclude_unidentifiable_media(storage: MongoStorage, claimed: list[dict],
                                 *, run_id: str, country: str) -> list[dict]:
    """Move unprocessable records out of the active dataframe without losing audit data.

    Exclusion happens before stage subprocess/persistence so claim identity
    accounting remains exact. The original documents are copied to a dedicated
    collection before they are removed from the active dataframe collection.
    """
    source = storage.db[storage.collection_name("dataframe")]
    excluded = storage.db[storage.collection_name("dataframe_excluded")]
    retained = []
    for doc in claimed:
        if valid_media_identity(doc):
            retained.append(doc)
            continue
        identity = doc.get("_storage_id")
        if not identity:
            raise ValueError("Cannot safely exclude a record without _storage_id")
        # Audit first. Failed audit writes must not remove the source record.
        audit = {k: v for k, v in doc.items() if k != "_id"}
        audit["_exclusion"] = {
            "reason": "missing_video_id_or_allas_filename",
            "country": country,
            "run_id": run_id,
            "excluded_at": datetime.now(timezone.utc).isoformat(),
        }
        excluded.replace_one({"_storage_id": identity}, audit, upsert=True)
        removed = source.delete_one({
            "_id": doc["_id"],
            f"{status_path(1)}.run_id": run_id,
            f"{status_path(1)}.status": "claimed",
        })
        if removed.deleted_count != 1:
            raise RuntimeError(
                f"Could not remove excluded record {identity!r} from active dataframe"
            )
        LOG.warning(
            "STEP_1_EXCLUDED_INVALID_MEDIA country=%s storage_id=%s "
            "video_id=%r allas_filename=%r audit_collection=%s",
            country, identity, doc.get("video_id", ""),
            doc.get("allas_filename", ""), storage.collection_name("dataframe_excluded"),
        )
    return retained


def flat_rows(docs: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                key: value
                for key, value in doc.items()
                if key not in {"_id", "_pipeline", "_provenance"}
            }
            for doc in docs
        ]
    )


def persist_batch(
    storage: MongoStorage,
    step: int,
    run_id: str,
    output: pd.DataFrame,
    *,
    source_ids: set[str],
) -> None:
    if "_storage_id" not in output.columns:
        raise RuntimeError(f"step {step} output dropped _storage_id")
    output_ids = set(output["_storage_id"].astype(str))
    if output_ids != source_ids:
        raise RuntimeError(
            f"step {step} changed the claimed record set: "
            f"claimed={len(source_ids)} output={len(output_ids)}"
        )

    collection = storage.db[storage.collection_name("dataframe")]
    completed_at = datetime.now(timezone.utc).isoformat()
    status_fields = {1: "preprocess_status", 2: "frame_analysis_status",
                     3: "vllm_video_status", 6: "laclau_status", 7: "dna_status", 8: "sna_status"}
    result_field = status_fields.get(step)
    failures = 0
    for _, row in output.iterrows():
        rid = str(row["_storage_id"])
        fields = {str(k): v for k, v in row.to_dict().items()}
        result = str(row.get(result_field, "")).strip().lower() if result_field else ""
        accepted = {"ok", "cached", "no_evidence"} if step == 8 else {"ok", "cached"}
        failed = bool(result_field and result not in accepted)
        pipeline_status = "error" if failed else "complete"
        fields.update(
            {
                f"{status_path(step)}.status": pipeline_status,
                f"{status_path(step)}.run_id": run_id,
                f"{status_path(step)}.completed_at": completed_at,
            }
        )
        if failed:
            failures += 1
            fields[f"{status_path(step)}.error_type"] = "StageRowFailed"
        collection.update_one({"_storage_id": rid}, {"$set": fields}, upsert=False)
    if failures:
        bad = output.loc[~output[result_field].astype(str).str.strip().str.lower().isin(accepted)] if result_field else output.iloc[0:0]
        detail_columns = [col for col in ("_storage_id", "video_id", result_field,
                          "preprocess_note", "frame_analysis_error", "vllm_video_error",
                          "dna_error", "sna_error") if col and col in bad.columns]
        # Preserve a durable failure report instead of relying on the
        # temporary per-batch CSV (deleted by TemporaryDirectory on exit).
        report_dir = Path(os.getenv("LACLAUGPT_EP24_OUTPUT_ROOT",
            "/scratch/project_2009497/LaclauGPT-Private/analysis/ep24_reprocess/outputs"))
        report_country = os.getenv("LACLAUGPT_COUNTRY", "unknown").strip().casefold()
        report = report_dir / report_country / f"step_{step:02d}_failed_batch.csv"
        report.parent.mkdir(parents=True, exist_ok=True)
        bad.to_csv(report, index=False, encoding="utf-8")
        LOG.error("STEP_ROW_FAILURE_REPORT path=%s rows=%d", report, len(bad))
        LOG.error(
            "STEP_ROW_FAILURES step=%d failures=%d total=%d failed_rows=%s; "
            "inspect step_%02d_failed_batch.csv under country output and retry with --retry-errors",
            step, failures, len(output),
            bad[detail_columns].head(10).to_dict(orient="records"), step,
        )
        raise RuntimeError(f"Step {step}: {failures}/{len(output)} rows failed; kept as retryable Mongo errors")


def mark_claimed_error(storage: MongoStorage, step: int, run_id: str, exc: Exception) -> None:
    storage.db[storage.collection_name("dataframe")].update_many(
        {
            f"{status_path(step)}.run_id": run_id,
            f"{status_path(step)}.status": "claimed",
        },
        {
            "$set": {
                f"{status_path(step)}.status": "error",
                f"{status_path(step)}.error_at": datetime.now(timezone.utc).isoformat(),
                f"{status_path(step)}.error_type": type(exc).__name__,
            }
        },
    )


def completed_dataframe(storage: MongoStorage, step: int) -> pd.DataFrame:
    docs = list(
        storage.db[storage.collection_name("dataframe")]
        .find({f"{status_path(step)}.status": "complete"})
        .sort("_storage_id", 1)
    )
    return flat_rows(docs)


def run_legacy_batch(
    *,
    country: str,
    step: int,
    script: Path,
    before: pd.DataFrame,
    output_root: Path,
    run_id: str,
) -> pd.DataFrame:
    if step == 1:
        # Mongo documents are sparse: a batch may have no researcher annotation
        # keys at all. Restore the CSV contract without inventing annotations
        # from the separate machine-generated postprocess fields.
        missing_annotations = [c for c in ("entities", "themes") if c not in before.columns]
        for column in missing_annotations:
            before[column] = ""
        if missing_annotations:
            LOG.info("country=%s step=1 restored_empty_annotation_columns=%s",
                     country, missing_annotations)
        staged = stage_media(before)
        LOG.info("country=%s step=1 Allas staged=%d", country, staged)

    country_root = output_root / country
    country_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f"ep24_s{step}_{country}_", dir=country_root
    ) as tmpdir:
        input_csv = Path(tmpdir) / "input.csv"
        output_csv = Path(tmpdir) / "output.csv"
        before.to_csv(input_csv, index=False, encoding="utf-8")

        env = os.environ.copy()
        env["LACLAUGPT_INPUT_CSV"] = str(input_csv)
        env["LACLAUGPT_OUTPUT_CSV"] = str(output_csv)
        env["LACLAUGPT_MAX_ROWS"] = "0"
        env["PYTHONUNBUFFERED"] = "1"
        env["LACLAUGPT_STAGE_RUN_ID"] = run_id
        env["LACLAUGPT_ORCHESTRATED_BATCH"] = "1"
        LOG.debug(
            "exec country=%s step=%d script=%s rows=%d input_columns=%d",
            country,
            step,
            script,
            len(before),
            len(before.columns),
        )
        LOG.info("stage_subprocess_start step=%d country=%s rows=%d", step, country, len(before))
        result = subprocess.run([sys.executable, "-u", str(script)], env=env, check=False)
        LOG.info("stage_subprocess_end step=%d country=%s returncode=%d", step, country, result.returncode)
        if result.returncode != 0:
            raise RuntimeError(
                f"step {step} command failed with exit code {result.returncode}"
            )

        actual_output = output_csv if output_csv.exists() else input_csv
        after = pd.read_csv(actual_output, dtype=str, keep_default_na=False)
        missing = [column for column in before.columns if column not in after.columns]
        if missing:
            raise RuntimeError(f"step {step} dropped cumulative columns: {missing}")
        return after



def export_completed_monday500(storage: MongoStorage, country: str, output_root: Path) -> Path | None:
    """Emit one cumulative, lossless 500-record CSV when Step 7 is finished.

    Opt-in to avoid exporting a full non-sample corpus. The source documents are
    read from the country-scoped Mongo dataframe collection; no stage reruns or
    database mutations occur. Refuse partial/error datasets instead of silently
    declaring an incomplete country finished.
    """
    if os.getenv("LACLAUGPT_MONDAY500_AUTO_EXPORT", "0") != "1":
        return None
    collection = storage.db[storage.collection_name("dataframe")]
    total = collection.count_documents({})
    completed = collection.count_documents({f"{status_path(7)}.status": "complete"})
    if total != 500 or completed != 500:
        LOG.info(
            "MONDAY500_EXPORT_DEFERRED country=%s complete=%d total=%d expected=500",
            country, completed, total,
        )
        return None
    documents = list(collection.find({f"{status_path(7)}.status": "complete"}))
    # Stable ordering makes exports reproducible and keeps the source IDs visible.
    documents.sort(key=lambda doc: str(doc.get("_storage_id", "")))
    frame = flat_rows(documents)
    destination = output_root / "monday500_exports" / f"{country}_steps_1_7.csv"
    manifest = write_checkpoint(
        frame, destination, stage="step_07_final_dataframe", country=country,
    )
    LOG.info(
        "MONDAY500_EXPORT_COMPLETE country=%s rows=%d path=%s sha256=%s",
        country, len(frame), destination, manifest["csv_sha256"],
    )
    return destination


def run_country(
    country: str,
    *,
    step: int,
    script: Path,
    limit: int,
    retry_errors: bool,
    force: bool,
    dry_run: bool,
    requeue_failed_results: bool = False,
) -> int:
    old_country = os.environ.get("LACLAUGPT_COUNTRY")
    os.environ["LACLAUGPT_COUNTRY"] = country
    storage = MongoStorage(StorageConfig.from_env())
    redis = RedisCoordinator(country, step)
    output_root = Path(
        os.getenv(
            "LACLAUGPT_EP24_OUTPUT_ROOT",
            "/scratch/project_2009497/LaclauGPT-Private/analysis/ep24_reprocess/outputs",
        )
    )
    batch_size = max(1, int(os.getenv("LACLAUGPT_STAGE_BATCH_SIZE", "25")))
    soft_seconds = int(os.getenv("LACLAUGPT_STAGE_SOFT_DEADLINE_SECONDS", "126000"))
    started = time.monotonic()
    processed = 0
    excluded_this_run = 0

    try:
        collection = storage.db[storage.collection_name("dataframe")]
        if dry_run:
            query = eligible_query(step, retry_errors=retry_errors, force=force)
            sample_file = os.getenv("LACLAUGPT_SAMPLE_IDS_FILE", "").strip()
            if sample_file:
                sample_ids = [line.strip() for line in Path(sample_file).read_text().splitlines() if line.strip()]
                query = {"$and": [query, {"_storage_id": {"$in": sample_ids}}]}
            count = collection.count_documents(query)
            if limit > 0:
                count = min(count, limit)
            LOG.info("country=%s step=%d dry-run eligible=%d", country, step, count)
            return count

        if requeue_failed_results:
            if step == 1:
                historical = {
                    f"{status_path(step)}.status": "complete",
                    "preprocess_status": {"$nin": ["ok", "cached"]},
                }
                reason = "HistoricalPreprocessFailure"
            elif step == 2:
                historical = {
                    f"{status_path(step)}.status": "complete",
                    "frame_analysis_status": {"$nin": ["ok", "cached"]},
                }
                reason = "HistoricalFrameFailure"
            elif step == 3:
                from experiments.vllm_video_test import validate_video_analysis

                repaired = 0
                for doc in collection.find(
                    {f"{status_path(step)}.status": "complete"},
                    {"_storage_id": 1, "vllm_video_analysis": 1},
                ):
                    ok, reason = validate_video_analysis(
                        str(doc.get("vllm_video_analysis", "") or "")
                    )
                    if not ok:
                        result = collection.update_one(
                            {"_storage_id": doc["_storage_id"],
                             f"{status_path(step)}.status": "complete"},
                            {"$set": {
                                f"{status_path(step)}.status": "error",
                                f"{status_path(step)}.error_type": "HistoricalDegenerateVideo",
                                "vllm_video_status": "error",
                                "vllm_video_error": reason,
                            }},
                        )
                        repaired += result.modified_count
                LOG.warning("Requeued %d historical degenerate Step 3 analyses", repaired)
                retry_errors = True
                historical = None
            else:
                raise ValueError("--requeue-failed-results supports Steps 1-3")
            if historical is not None:
                result = collection.update_many(
                    historical,
                    {"$set": {f"{status_path(step)}.status": "error",
                              f"{status_path(step)}.error_type": reason}},
                )
                LOG.warning("Requeued %d historical Step %d failures in %s",
                            result.modified_count, step, storage.collection_name("dataframe"))
            retry_errors = True

        if force:
            # Reset this stage ONCE for the eligible upstream subset. Claims then
            # use normal pending semantics so completed rows cannot be reclaimed forever.
            base = {}
            if step > 1:
                base[f"{status_path(step - 1)}.status"] = "complete"
            collection.update_many(base, {"$unset": {status_path(step): ""}})
            force = False

        while True:
            if soft_seconds > 0 and time.monotonic() - started >= soft_seconds:
                LOG.info(
                    "country=%s step=%d soft deadline reached after %d rows",
                    country,
                    step,
                    processed,
                )
                break
            if limit > 0 and processed >= limit:
                break

            wanted = batch_size if limit <= 0 else min(batch_size, limit - processed)
            run_id = f"{os.getenv('SLURM_JOB_ID') or uuid.uuid4()}-{processed}"
            claimed = claim_batch(
                storage,
                step,
                run_id,
                batch_size=wanted,
                retry_errors=retry_errors,
                force=force,
            )
            if not claimed:
                # An empty claim can mean no import, a namespace mismatch,
                # completed/error rows, or a pending upstream stage.
                # Log counts without exposing private record data or Mongo URI.
                stage_key = status_path(step)
                total_rows = collection.count_documents({})
                stage_counts = {
                    state: collection.count_documents({f"{stage_key}.status": state})
                    for state in ("complete", "claimed", "error", "pending", "retry")
                }
                unstarted = collection.count_documents({stage_key: {"$exists": False}})
                upstream = (collection.count_documents(
                    {f"{status_path(step - 1)}.status": "complete"}
                ) if step > 1 else total_rows)
                ready_query = eligible_query(step, retry_errors=True, force=True)
                ready_total = collection.count_documents(ready_query)
                remaining_upstream = max(0, total_rows - upstream)
                if total_rows > 0 and ready_total == stage_counts["complete"] and not (
                    stage_counts["error"] or stage_counts["claimed"]
                    or stage_counts["pending"] or stage_counts["retry"]
                ):
                    LOG.info(
                        "STAGE_COMPLETE country=%s step=%d upstream_complete=%d "
                        "stage_complete=%d awaiting_upstream=%d total=%d; "
                        "nothing eligible to retry",
                        country, step, upstream, stage_counts["complete"],
                        remaining_upstream, total_rows,
                    )
                else:
                    LOG.warning(
                        "NO_ELIGIBLE_ROWS country=%s step=%d database=%s "
                        "collection=%s total=%d upstream_complete=%d "
                        "ready_input=%d awaiting_upstream=%d stage_not_started=%d "
                        "stage_counts=%s retry_errors=%s. "
                        "Check upstream stage completion and eligibility filters.",
                        country, step, storage.config.mongo_database,
                        storage.collection_name("dataframe"), total_rows, upstream,
                        ready_total, remaining_upstream, unstarted, stage_counts,
                        retry_errors,
                    )
                if total_rows == 0:
                    try:
                        alternatives = [
                            name for name in collection.database.list_collection_names()
                            if name.endswith(f"_{country}_dataframe")
                            and name != storage.collection_name("dataframe")
                        ]
                    except Exception:
                        # Some Mongo identities may read their collection but
                        # lack permission to enumerate the database.
                        alternatives = ["<collection listing unavailable>"]
                    LOG.error(
                        "STEP_%d_EMPTY_INPUT database=%s expected_collection=%s "
                        "dataset=%s other_country_collections=%s. "
                        "Run Step 0 WITHOUT --dry-run against the same private "
                        ".env, and check inserted count before resubmitting.",
                        step, storage.config.mongo_database,
                        storage.collection_name("dataframe"),
                        storage.config.dataset, alternatives,
                    )
                if step == 9 and upstream == 0:
                    raise RuntimeError(
                        f"Step 9 cannot run for country={country}: zero Step 8 "
                        "completed records. Inspect Step 8 statuses in this exact "
                        "MongoDB database/collection, then complete Step 8 for "
                        "this country before retrying Step 9. --force on Step 9 "
                        "cannot generate missing Step 8 results."
                    )
                if total_rows == 0 and step == 1 and excluded_this_run:
                    LOG.info(
                        "country=%s step=1 excluded=%d invalid media rows; "
                        "active dataframe now empty", country, excluded_this_run,
                    )
                    break
                if total_rows == 0:
                    raise RuntimeError(
                        f"Step {step} input collection is empty: "
                        f"{storage.config.mongo_database}."
                        f"{storage.collection_name('dataframe')}. "
                        "Run Step 0 without --dry-run with matching dataset "
                        "and database before requesting a GPU job."
                    )
                LOG.info("country=%s step=%d nothing else eligible", country, step)
                break

            if step == 1:
                claimed_count = len(claimed)
                claimed = exclude_unidentifiable_media(
                    storage, claimed, run_id=run_id, country=country
                )
                excluded_this_run += claimed_count - len(claimed)
                if not claimed:
                    LOG.info(
                        "country=%s step=1 batch contained only excluded invalid media; "
                        "continuing to next eligible batch", country,
                    )
                    continue

            before = enrich_dataframe(storage, flat_rows(claimed))
            source_ids = set(before["_storage_id"].astype(str))
            LOG.info(
                "country=%s step=%d batch_claimed=%d total_before=%d run_id=%s",
                country,
                step,
                len(before),
                processed,
                run_id,
            )
            after = None
            try:
                after = run_legacy_batch(
                    country=country,
                    step=step,
                    script=script,
                    before=before,
                    output_root=output_root,
                    run_id=run_id,
                )
                persist_batch(
                    storage,
                    step,
                    run_id,
                    after,
                    source_ids=source_ids,
                )
                update_retrieval(storage, after, stage=f"step_{step:02d}")
            except Exception as exc:
                if after is not None:
                    try:
                        from ep24_result_reporting import report_stage_rows
                        report_stage_rows(
                            step, country, after,
                            output_root / country / f"step_{step:02d}_failed_batch.csv",
                        )
                    except Exception:
                        LOG.exception("Unable to emit failed batch review")
                mark_claimed_error(storage, step, run_id, exc)
                raise

            processed += len(after)
            for rid in source_ids:
                redis.mark(rid, "complete")

            # Backup the COMPLETE cumulative subset after every durable batch.
            cumulative = completed_dataframe(storage, step)
            checkpoint = (
                output_root
                / country
                / f"step_{step:02d}_{script.stem.removeprefix(f'step_{step}_roihu_')}.csv"
            )
            manifest = write_checkpoint(
                cumulative,
                checkpoint,
                stage=f"step_{step:02d}",
                country=country,
            )
            try:
                from ep24_result_reporting import report_stage_rows
                report_stage_rows(step, country, after, checkpoint)
            except Exception:
                LOG.exception("analysis result reporting failed after durable checkpoint; data is safe")
            LOG.info(
                "country=%s step=%d durable_batch=%d cumulative=%d backup=%s sha256=%s",
                country,
                step,
                len(after),
                len(cumulative),
                checkpoint,
                manifest["csv_sha256"],
            )
        if step == 7:
            export_completed_monday500(storage, country, output_root)
        return processed
    finally:
        storage.close()
        if old_country is None:
            os.environ.pop("LACLAUGPT_COUNTRY", None)
        else:
            os.environ["LACLAUGPT_COUNTRY"] = old_country


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    args, _unknown = parser.parse_known_args(argv)
    # #324: orchestrator logs land in the one canonical directory, named step-country.
    ep24_logs.configure_logging(
        "stage_orchestrator", os.environ.get("EP24_LOG_COUNTRY", "all"))

    parser.add_argument("--step", type=int, required=True, choices=range(1, 10))
    parser.add_argument("--script", type=Path, required=True)
    parser.add_argument("-c", "--country")
    parser.add_argument("-n", "--limit", type=int)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--retry-errors", action="store_true")
    parser.add_argument("--requeue-failed-results", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    try:
        if args.country is not None:
            selected_country = normalize_country(args.country)
            country_source = "cli"
        elif os.getenv("LACLAUGPT_COUNTRY"):
            selected_country = normalize_country(os.environ["LACLAUGPT_COUNTRY"])
            country_source = "environment"
        else:
            selected_country = None
            country_source = "default"

        if args.limit is not None:
            if args.limit < 0:
                raise ValueError("--limit must be >= 0")
            resolved_limit = args.limit
            limit_source = "cli"
        elif os.getenv("LACLAUGPT_MAX_ROWS") not in (None, ""):
            resolved_limit = int(os.environ["LACLAUGPT_MAX_ROWS"])
            if resolved_limit < 0:
                raise ValueError("LACLAUGPT_MAX_ROWS must be >= 0")
            limit_source = "environment"
        else:
            resolved_limit = 0
            limit_source = "default"
    except ValueError as exc:
        parser.error(str(exc))

    available = countries()
    if selected_country is not None:
        if available and selected_country not in available:
            parser.error(
                f"country {selected_country!r} is not available under LACLAUGPT_EP24_INPUT_ROOT; "
                f"available={available}"
            )
        selected = [selected_country]
    else:
        selected = available

    LOG.info(
        "runtime_selection step=%d country=%s limit=%d selection_source.country=%s "
        "selection_source.limit=%s",
        args.step,
        selected_country or "<all>",
        resolved_limit,
        country_source,
        limit_source,
    )
    total = 0
    for country in selected:
        total += run_country(
            country,
            step=args.step,
            script=args.script,
            limit=resolved_limit,
            retry_errors=args.retry_errors,
            force=args.force,
            dry_run=args.dry_run,
            requeue_failed_results=args.requeue_failed_results,
        )
    LOG.info("step=%d countries=%d processed_rows=%d", args.step, len(selected), total)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
