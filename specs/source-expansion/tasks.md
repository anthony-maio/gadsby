# Frozen source expansion tasks

1. Write independent CPU fixture tests against the public API and manifest
   contract. First demonstrate that naive larger imports change assignments,
   then require exact preservation from expansion. Cover all five frozen roles,
   out-of-bounds frozen rows, extra metadata, input immutability, reversed and
   shuffled inputs, and zero and positive new-group limits. Add new rows to each
   reserved role and require both `split` and `original_split` to inherit it.
2. Add adversarial grouping fixtures: same source identity with different source
   hashes; different identities sharing a source hash; transitive bridges on
   malformed and length-excluded rows; a newly smaller canonical hash; new rows
   in old groups; conflicting old splits; and two old group IDs with the same
   role. Require failures to leave input collections unchanged.
3. Cover validation and reporting: missing or changed frozen rows, upstream
   revision/URI/identity disagreement, stripped terms, changed spans, duplicate
   IDs, external upstream splits, nonfinite scores, malformed identities,
   unencodable strings, valid text hashes despite invalid source metadata,
   complete alias inventory, role assignment before filtering, count identities,
   digest recomputation, and selected fresh-group bounds. Independently tamper
   with frozen `sample.source_id` and the upstream source identity in its URI;
   require both to fail. Reject `None`, floats, NaN, infinities, strings, and
   booleans for every integer parameter, plus negative caps and invalid bounds.
4. Implement `data_pipeline/expansion.py` using the smallest shared importer
   helpers needed. Preserve existing importer behavior. Run the new fixture
   tests together with importer, preparation, and schema tests; address failures
   before inventory work.
5. Verify the local parquet and pilot without printing source passages. Record
   actual file hashes, pinned revision evidence, schema and row count. Expand
   with the default 50-160-word bounds and 1,200 fresh-group cap. Verify all
   1,331 old records by canonical JSON bytes and all 500 old group assignments;
   verify output isolation and full alias binding consistency. Record measured
   counts instead of assuming how many groups or rows will survive.
6. Persist a separate content-addressed manifest and inventory report through
   the existing local workflow, with inputs and output hashes. Leave the pilot
   and evaluation artifacts unchanged. Report the utility and verification
   results as source preparation; fidelity qualification and actor admission
   remain separate work.

The independent test writer and implementer own their assigned code files.
This specification owns only these three documents. Coordinate any interface
changes before writing competing expectations into tests and implementation.

## Completion evidence, November 13, 2026

Tasks 1-6 are complete locally. Independent regressions covered URI control
characters, malformed-passage fingerprints, and blank source aliases. The
focused suite passes 131 tests; the full suite passes 400. The new module and
test file pass Ruff. The independent implementation review approves full-pool
expansion, which subsequently verified the pinned 59,991-row parquet and all
1,331 frozen records/500 group assignments. The resulting pool has 3,486 rows
and 1,700 groups. See `audit/editor-v0.2/source-expansion.json` for hashes and
counts. Quality selection and training admission have not occurred.
