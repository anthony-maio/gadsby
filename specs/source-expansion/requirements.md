# Frozen source expansion requirements

The 500-group pilot already has assignments. Increasing the import limit runs
split assignment again, so the existing importer cannot establish preservation.
This utility prepares a larger local research inventory while keeping every
frozen sample unchanged. It makes no quality, fidelity, or training decision.

## Public contract

```python
expand_editlens_rows(
    rows, *, frozen_samples, revision, seed=17,
    min_words=50, max_words=160, max_new_groups=1200,
) -> tuple[list[dict], dict]
```

Implement this in `data_pipeline/expansion.py`. Inputs are sequences of mappings.
Return the combined samples and a JSON-compatible manifest. Do not mutate either
input. Require `type(value) is int` for `seed`, `min_words`, `max_words`, and
`max_new_groups`; reject `None`, floats, NaN, infinities, strings, and booleans
with `ValueError`. The seed may be any integer. Require positive ordered word
bounds and a finite nonnegative new-group cap; zero is valid and `None` never
means unbounded. Invalid bounds, negative caps, and unpinned revisions raise
`ValueError`.

## Required behavior

1. Accept only upstream `train` rows at one immutable 40-character revision.
   Reject duplicate upstream text IDs and any nontrain upstream row, including
   rows that would otherwise fail the length screen. Internal `validation`,
   `calibration`, `mining`, and `test` roles remain available. They are reserved
   roles within the upstream training pool, not imported external heldout data.
2. Validate the frozen collection with the existing schema and isolation checks.
   Every frozen record must resolve uniquely to an upstream row using its ID and
   encoded provenance identity. Check exact text, reference text, source hash,
   metadata, revision, source URI, weak spans, and importer provenance fields.
   The frozen `sample.source_id` must equal `editlens-source-<source_sha256>`.
   This is separate from the upstream `(source, source_id)` identity encoded
   in the provenance URI; validate both namespaces against the matched row.
   Require the retained source terms, research lane, and original upstream train
   origin. Preserve additional JSON metadata. Reject missing or changed matches,
   conflicting identity claims, and frozen split/original_split disagreement.
3. Preserve each complete frozen JSON record, including ID, group ID, split,
   original_split, terms, spans, and any additional metadata. Compare canonical
   JSON bytes by ID. New length limits never remove frozen records. The output
   contains every frozen record exactly once and returns independent copies.
4. Build transitive components over the whole supplied upstream pool before
   screening. Equal source-text SHA256 values and equal `(source, source_id)`
   identities join components. Usable aliases from malformed, rejected, and
   length-excluded rows still join components. An alias needs nonempty UTF-8
   source identity fields and source text; bad unrelated fields cannot erase it.
5. Bind each component containing frozen samples to its frozen group ID and
   split. A newly discovered smaller hash cannot rename that frozen group.
   Any component containing multiple frozen group IDs raises `ValueError`, even
   when their splits agree. Conflicting old splits also raise `ValueError`.
   Do not repair, merge, or quarantine frozen records silently.
6. Assign every wholly new alias component a deterministic internal role before
   length or quality selection. The mapping depends on the recorded seed and
   component identity, not upstream iteration order or which variants pass.
   Use the existing five roles and 60/10/10/10/10 target proportions. Exact
   quotas are unnecessary. Preserve assignments for excluded components in the
   manifest so later inspection cannot choose a role by choosing good text.
7. Select at most `max_new_groups` wholly new components that have eligible
   rows, using a deterministic seed-based ordering. This cap excludes frozen
   components. Add all eligible, previously absent rows in frozen components
   regardless of the cap, inheriting their frozen group and split. Keep all
   eligible variants in selected new groups. Reuse importer validation, span
   labeling, and provenance construction for newly emitted records.
   Set both `split` and `original_split` on every new record to its component's
   assigned role, including additions to frozen components.
8. Produce identical combined records and manifest for permutations of either
   input sequence. Sort outputs by sample ID; this changes collection order,
   never the bytes represented by an individual frozen dictionary. Rejection
   diagnostics and all manifest collections also have deterministic ordering.
9. Record all usable source hashes, upstream identity aliases, component
   bindings, text IDs, and exact UTF-8 text hashes, including usable metadata
   from excluded rows. Text hashes identify row content; equality alone does not
   silently introduce a new grouping rule. Report input, frozen, eligible,
   rejected, excluded, added, combined, and per-role row/group counts. Distinguish
   added rows in frozen groups from rows in newly selected groups.
10. Validate combined isolation before returning. Supply versioned assignment,
    selection, and digest policies, the revision and parameters, frozen-record
    digest, and a manifest digest. Manifest immutability means a reproducible,
    content-addressed snapshot for persistence, not a mutable file updated in
    place. The pure function cannot verify a parquet file hash; the inventory
    caller separately records the actual input artifact hashes and schema.

## Acceptance and boundaries

CPU fixtures must cover preservation, aliases, conflicts, ordering, filtering,
provenance failures, limits, and counts. The local inventory check must establish
the actual parquet revision, hash, schema, and row count, then verify that all
1,331 pilot records and 500 group assignments survive exactly. The reported
59,991 upstream rows are an expectation to verify, not a hard-coded API rule.

This is grouping and preparation work permitted before fidelity qualification.
It does not qualify the failed fidelity screen, inspect writing quality, create
actor records, admit training examples, launch a model, download a corpus, or
change the existing pilot, benchmarks, or heldout labels.
