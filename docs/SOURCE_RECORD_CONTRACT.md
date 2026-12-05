# Universal MongoDB source-record contract (issue #438)

**Issue:** https://github.com/TomiToivio/LaclauGPT-Multimodal-Analysis/issues/438
**Status:** storage-level contract definition; adoption coordinated separately.

This document defines the single source-record contract shared across the
LaclauGPT family (Collection, multimodal analysis, discourse analysis and
visualization). The contract lives in [`source_record.py`](../source_record.py);
this page is the human-readable spec, the audit summary and the adoption plan.

> This is a **storage** contract, not a decision about the standalone
> module's input/API format (issue #436). It adds no RAG, codebooks or
> ontology cleaning to core analysis modules.

## 1. Universal storage architecture

| Store | Role |
| --- | --- |
| MongoDB | collected and analyzed data, distributed across authorized machines/projects |
| Redis | settings, task queues, messages, transient coordination |
| CSC Allas | multimodal files (video, audio, images, documents); MongoDB stores references only, never media blobs |

Respect project-specific permissions, especially EP24. No sensitive source
records, credentials, signed media URLs or research notes in public
repositories, logs or demos.

## 2. Minimum required fields

Except for exempt digital-ethnography collections (section 4), every source
record must contain all keys below. Values may be null when not applicable;
facts are never invented. Additional fields are always permitted (analysis
outputs, extra source metadata).

| Field | Meaning / rule |
| --- | --- |
| `source_url` | Unique, stable URL of the original source; the unique identifier within LaclauGPT. Nonempty. Never an expiring media URL. |
| `source_project` | Current project ID, e.g. `EP24`, `AI26`, `FI27`. |
| `source_id` | Identifier assigned by the original source, kept as a **string** (large numeric-looking IDs preserved). |
| `source_type` | `web`, `rss`, or platform/service such as `arxiv`, `tiktok`, `instagram`, `x`, `bluesky`, `mastodon`, `eduskunta`. Extensible. |
| `source_title` | Title of page or post, if applicable. |
| `source_text` | Main source text (TikTok: post description when no other main text). Preserve original language and line breaks. |
| `source_date` | Publication date of the source; if unavailable, insertion date. UTC. Do not confuse author/account creation date with post creation date. |
| `source_multimodal_url` | Source download URL of the attached media file, if present. May expire quickly. |
| `source_multimodal_allas` | CSC Allas object/file path of the successfully downloaded media. |
| `source_multimodal_downloaded` | Boolean: `false` when an available attachment still needs downloading; `true` only after successful upload to Allas and verification. No attachment → `null` (not applicable). |
| `source_author_name` | Author's display name. |
| `source_author_username` | Author's platform username/handle. |
| `source_author_description` | Author's profile description. |
| `source_json` | Entire available original source JSON as a nested document, not a reduced subset. |
| `source_added_date` | First-insert UTC date/time; unchanged on update. |
| `source_updated_date` | UTC date/time of latest update. |
| `source_researcher_note` | Human note explaining why the material is collected (selection rationale, anonymization flags). Preserved across ingestion and updates. |

### Time handling

- Consistent UTC date/time; original timestamp representations preserved in
  `source_json`.
- `source_added_date` is immutable after first insert.
- `source_updated_date` refreshes on every update.
- `source_date` uses the post-level creation time, not account metadata; Unix
  seconds are converted to UTC (`_to_utc`).

### Example mapping (TikTok)

| TikTok source path | MongoDB field | Example |
| --- | --- | --- |
| `itemStruct.id` | `source_id` | `7712212817457188118` (string) |
| `itemStruct.desc` | `source_text` | `SEND THEM BACK.` |
| `itemStruct.createTime` | `source_date` | Unix seconds → UTC |
| `itemStruct.video.downloadAddr` | `source_multimodal_url` | JSON-escaped URL decoded; retained in restricted record, not public logs |
| `itemStruct.author.nickname` | `source_author_name` | Sebastian Tynkkynen |
| `itemStruct.author.uniqueId` | `source_author_username` | sebastiantynkkynen |
| `itemStruct.author.signature` | `source_author_description` | plain text |

Rules: verify the scraped post ID matches the actual source URL; never
combine data from different posts; preserve the **entire** raw JSON in
`source_json`; never commit raw payloads or expiring signed URLs to the
public repository; never hardcode example data in production.

## 3. Enforcement

- **Validators:** `source_record_validator()` returns a MongoDB `$jsonSchema`
  validator (key presence + nullable types + `additionalProperties: true`).
  Apply it only to non-exempt collections.
- **Unique index:** `ensure_source_record_index()` creates
  `source_url_unique_nonempty` — unique on `source_url` with a partial filter
  so only nonempty string URLs are indexed (ethnography records without
  `source_url` are not forced into uniqueness).
- **Idempotent ingestion:** `upsert_source_record()` keys on `source_url`;
  re-inserting never duplicates, never changes `source_added_date`, never
  replaces a researcher note with null, and never erases analysis outputs.
- **Additive analysis:** `patch_analysis_fields()` writes only the named
  fields (`$set`), preserving every other source and analysis field.
- **Prompt selection:** `prompt_key_for_project()` maps project ID →
  prompt-selection key. No RAG/codebook/ontology logic enters core modules
  through the storage layer.
- **Duplicate audit:** `duplicate_source_urls()` performs a server-side
  `$group` audit before claiming global uniqueness.

## 4. Exception: digital-ethnography collections (EP24 and similar)

EP24 material was collected **manually** with mobile screen recording, not
with the LaclauGPT Data Collection module, and its recordings have no
metadata extracted from the original platform. The same exemption applies to
other digital-ethnography collections gathered the same way.

- These recordings may be processed without the mandatory source-record
  fields, original platform URLs/IDs, extracted source JSON, or the automated
  media-download workflow.
- Existing recordings, available metadata and researcher notes are preserved.
  Missing metadata is **never** invented, scraped retrospectively or
  backfilled merely to satisfy the standard contract.
- Project-specific access and privacy requirements still apply; the exception
  does not authorize changes to existing analysis pipelines or storage of
  sensitive data in public repositories.

`is_ethnography_exempt(collection_name=..., record=...)` recognizes exempt
stores (e.g. `laclaugpt_ep2024_reprocess_*`, `spectaclePosts`, manual
recording rows with `source_recording`/`allas_filename` and no raw platform
JSON). Validators and unique-index enforcement must skip exempt collections.

## 5. Multimedia download workflow

- Initially support a single image, video, document or audio attachment per
  source (a coordinated array representation is deferred; see issue).
- A frequent cron job runs `process_pending_media()` while scrapers are
  active: records with a media URL and `source_multimodal_downloaded != true`
  are downloaded almost immediately, before signed URLs expire, uploaded to
  CSC Allas, verified, and only then marked with `source_multimodal_allas`
  and `source_multimodal_downloaded=true`.
- Failures (network errors, expired URLs, empty downloads) stay retryable;
  success is never falsely marked.
- Inject `download`/`upload_to_allas` callables; real implementations come
  from private configuration (e.g. `LACLAUGPT_ALLAS_FETCH_COMMAND`).

## 6. Live-store audit summary (2026-12-05, read-only)

Sampled the shared `spectacleScraper` MongoDB (86.50.228.141) server-side,
without full-document scans.

- **257 collections.** Source-record-shaped stores include `ai26__records`
  (24,347), `brazil26__records` (2,853), `laclaugpt_scraper_url_collection`
  (1,000), `laclaugpt_gds_agi_scraper_x_incoming` (2,232), plus platform
  stores (`reddit` 100,184, `mastodon` 6,812, `bluesky_posts` 45).
- **Modern records** (`ai26__records`, `brazil26__records`) already carry
  `schema_version`, `source_url`, `source_native_ids`, `raw_capture`,
  `source{14}`, `content{9}`, `intermediate`, `evidence`, `analysis`,
  `human_readable`, `provenance`, `review`, `legacy`, `project_id`,
  `collection_id`, `arena`, `handoff` — the four-layer canonical
  record shape (see `LaclauGPT-Data-Collection/schemas/`).
- **Legacy flat stores** (`laclaugpt_scraper_url_collection`) carry
  `source_url`, `source_text`, `source_author`, `source_type`,
  `source_language`, `source_json` (as a **string**), `added_date`,
  `updated_date`, `preprocessed/processed/postprocessed` flags.
- **Compatibility gaps identified:**
  1. `source_json` is a JSON *string* in legacy stores, a nested *document*
     in new ones — normalization must parse the string form.
  2. Timestamp names differ (`added_date`/`updated_date` vs
     `source_added_date`/`source_updated_date`; `source_published` vs
     `source_date`).
  3. Author shape differs (`source_author` string vs
     `source_author_name`/`source_author_username`/`source_author_description`).
  4. `mastodon`/`bluesky_posts`/`spectaclePosts` have no `source_url`; they
     use platform-native IDs and are either exempt (ethnography) or need a
     deterministic `urn:laclaugpt:<platform>:<document_id>` fallback at the
     Collection boundary.
  5. `ai26__records` requires an aggregation index or collection scan to
     audit 24k records; the bounded duplicates run timed out at 30 s without
     an index and returned no evidence of duplicates on the smaller stores
     (`brazil26__records`, `laclaugpt_scraper_url_collection`,
     `laclaugpt_gds_agi_scraper_x_incoming` — 0 duplicate `source_url`
     groups in each).

### Backfill plan (additive only)

1. Never delete, overwrite or move existing research records; never change
   legacy contracts without review.
2. Additively map legacy fields on read/normalization (`source_author` →
   `source_author_name`; parse `source_json`; alias timestamps).
3. Introduce the validator/index only on **new** source collections and on
   stores whose duplicate audit is clean, with Tomi's sign-off per store.
4. Keep EP24 reprocess/ethnography collections untouched (exempt).

## 7. Adoption coordination

Adoption is intentionally coordinated, not forced in this change:

- **LaclauGPT-Data-Collection:** emit the 17 keys on ingestion (source_json
  nested), canonicalize `source_url`, run `duplicate_source_urls()` before
  enabling the unique index.
- **LaclauGPT-Data-Analysis:** append analysis outputs via
  `patch_analysis_fields()`; select prompts by `prompt_key_for_project()`.
- **LaclauGPT-Multimodal-Analysis (this repo):** `source_record.py` is the
  canonical definition; the standalone module's input format remains issue
  #436's decision.
- **LaclauGPT-Data-Visualization:** read the contract fields, not legacy
  flat names; keep researcher notes private.
- **Umbrella LaclauGPT meta-repo:** CANONICAL_DATA_CONTRACT.md remains the
  project-wide spec; this module implements its MongoDB adapter surface.

Tests (`tests/test_source_record_contract.py`) focus on: required fields,
missing values, URL deduplication, timestamp mapping, raw JSON preservation,
additive updates, the ethnography exemption and the Allas download workflow
(success, failure, expired/skipped) — all against synthetic fixtures; no live
MongoDB/Redis/Allas required in CI.