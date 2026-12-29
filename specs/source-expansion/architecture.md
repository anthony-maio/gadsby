# Frozen source expansion design

Keep the implementation in one module with small helpers. Share the importer's
row validation, source terms, sample construction, and union-find behavior
through a narrow supported internal interface if needed. Avoid duplicating
provenance or importing an expanding list of private functions. The old importer
must keep its public behavior and existing tests.

## Processing order

1. Validate parameters, materialize inputs without changing them, and check
   upstream split and duplicate IDs. Validate frozen schema and isolation.
2. Index upstream rows by text ID. Resolve frozen provenance fragments with
   URL parsing, requiring exactly one value per identity field. Match each
   frozen record to its row and requested revision. Reconstruct importer-owned
   content for comparison while preserving the frozen group, split, and any
   additional JSON fields. This validation does not apply new word limits.
3. Extract UTF-8 source and text hashes independently. Join all usable source
   aliases across the complete pool. A bad text score or excluded word count
   cannot prevent a valid source identity/hash relationship from being joined.
4. Canonicalize each component by its smallest source hash. Gather frozen group
   IDs and roles from matched records. Reject multiple frozen group IDs or
   roles; otherwise retain its frozen group ID. Fresh IDs use the existing
   `editlens-group-<canonical-source-hash>` format.
5. Assign fresh roles for every component before row eligibility. Then validate
   new rows, rank eligible fresh components, and select the bounded subset.
   Frozen component additions inherit their existing role. Construct only rows
   that will be emitted, explicitly setting both `split` and `original_split`
   to the assigned role; never retain the constructor's `train` defaults for
   another role. Then combine them with deep copies of frozen records.
6. Sort records by ID, validate isolation, compare every frozen canonical record,
   and build the deterministically ordered manifest and digests.

## Deterministic policy

Use canonical JSON encoded as UTF-8 with sorted keys, compact separators,
`ensure_ascii=False`, and `allow_nan=False` for digests. Frozen collection
digests serialize the records sorted by ID. Never normalize text or whitespace.

Policy `source_expansion_hash_v1` hashes the canonical JSON array
`["source-expansion-role-v1", seed, canonical_source_hash]`. Interpret the SHA256
hex digest as an integer modulo 10: 0-5 -> train, 6 -> validation,
7 -> calibration, 8 -> mining, 9 -> test. This makes the role independent of
length bounds, selection cap, and other wholly separate components. The same
component's canonical hash changing in a future pool requires another explicit
manifest; frozen bindings still take precedence.

Rank eligible fresh components by the SHA256 of the canonical JSON array
`["source-expansion-selection-v1", seed, canonical_source_hash]`, breaking any
tie by canonical source hash. Take the first `max_new_groups`. Existing frozen
components consume no new-group slots. This ordering is a selection policy,
not a claim of random corpus prevalence.

## Manifest contract

Return these top-level fields; nested tables use the field names below:

- `schema_version`: 1; `kind`: `editlens_frozen_source_expansion`.
- `revision`, `seed`, `min_words`, `max_words`, `max_new_groups`.
- `assignment_policy`: `source_expansion_hash_v1`;
  `selection_policy`: `source_expansion_selection_v1`;
  `digest_policy`: `canonical_json_sha256_v1`.
- `frozen_sha256`: digest of the complete frozen records sorted by ID.
- `components`: sorted by `canonical_source_sha256`, with
  `canonical_source_sha256`, `group_id`, `split`, `frozen`, `selected`,
  `source_sha256s` (sorted unique hashes), and `aliases` (sorted unique objects
  containing `source` and `source_id`). `selected` marks selected fresh
  components or retained frozen components, including frozen-only output.
- `rows`: sorted inventory bindings with `text_id`, `source`,
  `upstream_source_id`, `source_sha256`, `text_sha256`, `group_id`, and `split`.
  Unavailable or invalid values are null. Keep every input row; missing IDs
  sort by canonical binding bytes. Hash text whenever it is a UTF-8 string,
  independently of source validity. Never include raw passages in the manifest.
- `rejections`: deterministic objects containing `text_id` and `reason` for
  new-row eligibility failures. Frozen rows are retained and do not become
  rejections because of the expansion length limits.
- `counts`: `input_rows`, `frozen_rows`, `frozen_groups`, `eligible_new_rows`,
  `rejected_new_rows`, `unselected_new_rows`, `added_rows_in_frozen_groups`,
  `added_rows_in_new_groups`, `selected_new_groups`, `combined_rows`,
  `combined_groups`, `split_row_counts`, and `split_group_counts`. Count all
  five roles even when zero. The identity is input rows = frozen rows +
  eligible new rows + rejected new rows; eligible new rows = unselected new
  rows + both added-row counts.
- `manifest_sha256`: digest of the complete manifest with this field omitted.

All values are plain JSON-compatible data. A persisted envelope can add parquet
and pilot file SHA256 values, verified schema and row count, output file hash,
and this manifest digest without pretending the pure function read those files.
Do not overwrite an earlier manifest; changed inputs or policies produce a new
artifact. A changed digest establishes changed content, not source authenticity.

## Error and compatibility rules

Raise `ValueError` with record or component identifiers for frozen integrity,
identity, revision, or grouping conflicts. Ordinary new-row validation failures
remain reportable rejections. Handle malformed source identity fields safely;
an invalid alias is absent rather than an unhashable dictionary key. Unicode
encoding failures must not crash metadata extraction or leak raw passage text.
Reject raw ASCII control characters in frozen source URIs before parsing;
URL-parser cleanup must not make a tampered provenance field look valid.
The metadata binding also distinguishes malformed passage values whose ordinary
UTF-8 text hash is unavailable, without exposing those values in the manifest.

No schema change, new training admission policy, quality threshold, or CLI
framework is required. Existing weak span labels retain their existing meaning.
