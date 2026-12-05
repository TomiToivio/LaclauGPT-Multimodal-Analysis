# Multimodal Analysis input format v1

Issue [#438](https://github.com/TomiToivio/LaclauGPT-Multimodal-Analysis/issues/438), standalone module [#436](https://github.com/TomiToivio/LaclauGPT-Multimodal-Analysis/issues/436).

**One item, one readable JSON object.** This is the incoming handoff format, not a universal database schema, a result format or a new analysis pipeline. Clean at the module boundary. Keep original data in authorized source storage. The existing five-step CLI and EP24 Roihu pipeline remain unchanged. The accompanying [JSON Schema](input.schema.json) defines the shape for future adapters; no runtime validation or migration is enabled here.

## Fields

| Field | Meaning |
|---|---|
| `source_text` | Original main text, caption or supplied transcript excerpt as a string; preserve Unicode and line breaks. |
| `attachments` | List of media references, each with `type` (video, audio, image or pdf) and `ref` (authorized local path or durable storage/URL reference). |
| `source_project` | Project ID when provided by the caller or authorized project configuration. Required for selecting a MongoDB project namespace, not for standalone analysis. |
| `source_type` | Actual known platform or source service (e.g. tiktok, rss, x). Not inferred from file type. |
| `source_url` | Original stable source locator when known, never an expiring media URL. |
| `source_id` | Native source ID as a string, when known. |
| `record_id` | Existing local/import identifier when available; not a platform ID. |
| `metadata` | Small object of relevant available source/context metadata, e.g. title, language, author, publication date, recording or collection context. |
| `source_researcher_note` | Optional human-authored note, distinct from source content and model results. |

**Only usable content is mandatory:** nonblank main text, one or more attachments, or both. Every other field is optional. Do not send nulls or empty placeholders; omit absent fields. Metadata alone or notes alone are not analytical source content. No mandatory URL, author, platform ID or publication date. Use only actual dates, preferably ISO 8601 UTC for known timestamps, and distinguish collection/recording dates from publication. Do not invent dates.

The attachment array is necessary because one post may have several images or different media kinds. The referenced bytes do not belong in the JSON record. Text files may be read into source_text. Relative paths resolve against the input document's directory; reference resolution and permission checks happen before the existing step calls. An Allas reference is not permission to transmit it to a cloud model.

## Synthetic examples

### Collected TikTok post

```json
{
  "source_project": "FI27",
  "source_type": "tiktok",
  "source_url": "https://example.org/post/123",
  "source_id": "123",
  "source_text": "Synthetic caption.\nSecond line.",
  "attachments": [
    {
      "type": "video",
      "ref": "s3://example-bucket/123.mp4"
    }
  ],
  "metadata": {
    "author_username": "example_actor",
    "published_at": "2026-12-05T12:00:00Z"
  }
}
```

### Metadata-free digital ethnography video

```json
{
  "source_project": "EP24",
  "record_id": "synthetic-clip-001",
  "attachments": [
    {
      "type": "video",
      "ref": "s3://example-private-bucket/clip-001.mp4"
    }
  ]
}
```

### Text-only RSS article

```json
{
  "source_project": "AI26",
  "source_type": "rss",
  "source_url": "https://example.org/article",
  "source_text": "Synthetic article text.",
  "metadata": {
    "title": "Example article",
    "language": "en"
  }
}
```

### External data with multiple attachments

```json
{
  "record_id": "external-42",
  "source_text": "Imported transcript excerpt.",
  "attachments": [
    {
      "type": "pdf",
      "ref": "./report.pdf"
    },
    {
      "type": "image",
      "ref": "./figure.png"
    }
  ],
  "source_researcher_note": "Synthetic selection rationale."
}
```

## Incoming mapping

| Input | Mapping |
|---|---|
| Existing flat collection record | Keep source_project, source_type, source_url, source_id, source_text and researcher note if present. Map source_multimodal_allas into attachments with the known media type (prefer verified durable storage); otherwise use an authorized available media reference. Map useful title, author fields and publication date into metadata. |
| Nested canonical collection record | Map project_id, source_url, known source-native ID, source.platform/source_type and content.text; map content.media_references/file_references into typed attachments after resolving their actual types. Select relevant source/content metadata only, not whole raw_capture, source or content objects. |
| EP24 researcher-feed CSV | Keep existing original CSV unchanged. For a future authorized adapter, map video_id to record_id (qualify by country/recording if necessary), allas_filename to video attachment reference without reconstructing the path, project from trusted configuration, and actual known source_type if available. Preserve country, source_recording, sequence_number, video_duration and relevant researcher annotations (including entities/themes/preferences when supplied) as clearly labelled metadata; preserve researcher_note separately. Never manufacture source_url or source_id. The established EP24 compatibility pipeline still uses its full original cumulative CSV. |
| External file or collector | Read supplied text as source_text, map attachments by known type, retain meaningful provided metadata and existing local record identifier if available. Do not assume a platform or project. |

Use an explicit projection: only the fields above plus selected meaningful metadata. Do not wrap the full raw JSON in metadata; no download flags, retries, model scratch, embeddings, duplicate representations or analysis results. Preserve original evidence and full provenance in authorized original storage; the handoff should retain enough identity/context to trace back when such information exists. Never silently drop research annotations needed to interpret the source. Keep metadata human-readable and distinguish researcher-provided annotations from observed source facts.

## Fit with existing steps

Step 1 already accepts main text, arbitrary JSON metadata, video/audio/PDF/image files. Translate source_text to its main-text argument, relevant metadata and human note to separately labelled readable context, and resolve supported attachments to authorized files for the existing interface. Images pass through for the later frame step. Steps 2–5 and their prompts are unchanged. This document does not wire MongoDB or change any CLI flags. Metadata-free inputs contain no invented platform context; do not send private EP24 material to Qwen Cloud. Existing EP24 scroll rules and legacy-compatible field retention remain in force.

## MongoDB collection naming

New collections: `laclaugpt_<project_id>_<source_type>_<module>`.

- `laclaugpt_fi27_tiktok_data_collection`
- `laclaugpt_ai26_x_data_analysis`
- `laclaugpt_ai26_rss_data_visualization`
- `laclaugpt_ep24_unknown_data_analysis` (illustrative routing label when platform is unknown; not a claim about the source or a migration target).

Use lowercase identifiers and underscores; the module is data_collection, data_analysis or data_visualization. Require the project ID from trusted configuration for persistence; do not infer it from the content. Use the actual known source type, or the neutral routing label unknown while leaving source_type absent in the record. A namespace is not access control. MongoDB stores records, Redis coordinates work and Allas stores media bytes.

Module-local processing status/ready/exported bookkeeping from #436 is not input content and belongs in the persistence layer, not this envelope. Do not rename or migrate existing collections. A future importer must establish stable record identity and idempotent transfer before database writes; no universal uniqueness enforcement now.

## Scope

This defines only the incoming format. No collector overhaul, universal 17-field contract enforcement, download scheduling, output projection, database migration, new analytical methods or production changes. The existing format and API of the EP24 pipeline and the immutable legacy branch remain unaffected.

## Source importer and semantic profile v1 (#445)

From the repository root, using authorized local storage and an explicit project:

```bash
python social_semiotics/import_sources.py --csv data/finland.csv --project EP24 --country FI --limit 5 --output data/finland-normalized.json --jsonld-output data/finland-graph.jsonld
python social_semiotics/import_sources.py --mongo-collection laclaugpt_fi27_tiktok_data_collection --project FI27 --limit 5 --output data/fi27-normalized.json
```

MongoDB requires pymongo and explicitly configured environment variables
`LACLAUGPT_MONGODB_URI` and `LACLAUGPT_MONGODB_DB`. Use a read-only account
and a collection dedicated to the selected project. The importer never writes to
MongoDB or changes processing state. It collapses identical records within the
sample and rejects conflicting duplicates. Output files are create-only in the
ignored data/ directory; choose a fresh filename for another run. Protect that
directory with the same access controls as original records.

The optional local JSON-LD projection is deliberately small:

| Canonical input | Semantic term |
|---|---|
| Source item | PROV Entity and Schema.org CreativeWork; SocialMediaPosting only for known social platforms; EP24 recording is VideoObject, not a post |
| Project and native ID | DCTerms isPartOf, identifier |
| Platform, original locator | DCTerms source, Schema.org url |
| Main text, title, language | Schema.org text, name, inLanguage |
| Actual publication/creation date | Schema.org datePublished/dateCreated (never source_date or collected_at) |
| Typed attachment | Schema.org associatedMedia with VideoObject, AudioObject, ImageObject or MediaObject |

Other recording metadata, researcher annotations, notes and storage references
remain in the canonical JSON, not in the graph projection. No private media
paths are emitted as graph links. The graph still contains source text and
possibly sensitive source URLs: never publish it automatically. All graph IDs
are deterministic local SHA-256 URNs based on project, source type and local ID
or stable original URL. These are provisional until shared identity rules in
LaclauGPT #163 are approved; they are not anonymization. No cross-project entity
resolution or remote context is used.

For preprocessing, take an individual normalized record, pass source_text as
`--text` and relevant metadata plus separately labelled researcher note in a
JSON file via `--metadata`. Resolve its attachments to an authorized local
directory first, then pass that directory via `--input`. For text-only input,
use an empty attachment directory. The existing Step 1 and later steps are
unchanged; no media is fetched or uploaded by this importer. Existing CSV,
SQLite and MongoDB analysis storage remain unchanged.
