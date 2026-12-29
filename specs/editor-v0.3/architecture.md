# Editor v0.3 architecture

The smallest production change is the already planned inverse-admission module
with an explicit construction variant, plus admission checks in the existing
actor boundary. Keep source expansion separate. Do not replace the trainer or
build a workflow engine. Interfaces below are proposed unless marked existing.

## Existing interfaces and the gap

`data_pipeline.expansion.expand_editlens_rows(rows, *, frozen_samples, revision,
seed=17, min_words=50, max_words=160, max_new_groups=1200)` returns combined
samples and its manifest. It preserves all frozen samples but makes no quality
decision. Use its full-pool `components`, `rows`, and alias bindings to reserve
roles. Do not rerun `import_editlens_rows` with a larger group cap.

`actor.data.build_actor_records(samples, *, split="train", lane="baseline")`
currently creates SFT/DPO/GRPO collections. Its literal-containment fallback
does not establish factual preservation or quality. It cannot admit this
candidate. `actor.train.train_sft(model, tokenizer, records, config, output_dir)`
already validates provenance and train roles before creating the TRL trainer,
rejects token overflow without truncation, trains completion-only SFT, saves
adapter and merged weights, and verifies reload. It does not yet verify a
trusted fidelity/quality bundle. That is the narrow missing boundary.

## Artifact hashing and preparation

Text hashes cover exact UTF-8 bytes. File hashes cover file bytes. V0.3 JSON
object digests use sorted compact JSON, `ensure_ascii=True`, `allow_nan=False`.
Source-expansion object digests retain their own `canonical_json_sha256_v1`
policy with `ensure_ascii=False`; never recompute them using the v0.3 rule.
The existing `expanded_review_queue_v03_1` canonical object digests likewise
use `ensure_ascii=False`. Preserve those declared digests and bind their
persisted file hashes separately; their pretty-printed file encoding is not
the canonical object encoding. No review queue is regenerated for this spec.
Bind both the expansion manifest's self-digest and its persisted file SHA256.
All revisions are immutable commits; numeric report values must be finite.

Persist immutable, bundle-local files for upstream inventory, combined samples,
expansion manifest, reference index, role reservation, review queues, reviews,
claim ledgers, construction attempts, selected candidates, and budget/work
receipts. The preparation manifest binds each file by path and SHA256 and
records `protocol=editor-v0.3`, `state=prepared`, counts, seed, code revision,
source revision/terms, and excluded/conflicting groups. Raw passages stay in
ignored data/run artifacts; public reports contain counts, hashes, and reasons.

The role manifest maps every reserved group to its unchanged internal split
and one purpose: `sft`, `natural_calibration`, `natural_heldout`,
`editor_evaluation`, or `development`. Bind its reservation version, pilot-group
inventory hash, selection policy/seed, exact counts, and prior-exposure record.
Natural calibration selects only new, nonpilot `calibration` groups; natural
heldout selects only new, nonpilot `validation` groups. Exclude all 500 pilot
groups and groups used to choose verifier behavior from both natural panels.
Retain the frozen queue's lexical source-stratified order and validation groups
before review; they are unavailable to development. Any validation development
remainder must be disjoint. Reserve `test` entirely for editor evaluation,
whose selected panel still needs at least 40 groups. Preserve original split
names and bind the exact preparation reservation rather than accepting an
interchangeable role map. Freeze enough natural-panel groups to supply each
panel without reuse. Bind controlled-panel inventories by hash without exposing
fresh text to policy development. Unreserved groups retain their split and
cannot enter training unless their split is train and a later versioned
reservation includes them before quality selection.

Queue order retains frozen policy `expanded_review_queue_v03_1`: first eligible
row by lexical group ID and row ID, then round-robin over lexically sorted
source strata, skipping exhausted strata. Natural queues select one eligible
edited variant/group initially. This is the recorded deterministic workload
order, not a random prevalence sample. Keep the existing selected IDs and
their order; later protocol documentation cannot reshuffle a reviewed queue.
Existing pilot reviews retain their IDs and revision history. A new ledger
counts cumulative work rather than treating each manifest as a fresh allowance.

## Proposed admission API

```python
# data_pipeline/inverse.py; retains the planned v0.1 module boundary
build_human_reference_index(upstream_rows, *, revision) -> dict
load_admission_context(manifest_path, *, expected_sha256: str) -> dict
build_inverse_records(candidates, *, admission_context, lane="research"
                      ) -> tuple[list[dict], dict]
validate_inverse_record(record, *, admission_context) -> None
validate_editor_training(records, *, config, admission_context) -> None
```

The reference-index manifest separately binds actual upstream file and expansion
hashes. Index entries bind exact target bytes, human row ID, source identity,
source hash, group, revision, and provenance. Duplicate ambiguous references
are errors. Expansion implements the previously proposed split-extension work;
do not also implement `extend_frozen_splits` with competing assignment rules.

The candidate schema has `schema_version=3`, `protocol=editor-v0.3`, `id`,
`kind` (`natural_inverse_v3` or `constructed_input_v3`), `group_id`,
`input`, `target`, `input_sha256`, `target_sha256`, `human_reference_id`,
`review_ids={input_need,target_quality,paired}`, and `admission_status`.
Natural candidates additionally identify `input_sample_id`. Constructed
candidates identify `construction_attempt_id` and `claim_ledger_id`.
Preparation status is always `not_evaluated`; an accepted flag is never trusted.

Each review records ID, kind, reviewer ID/kind, procedure version, exact text
hashes, decision (`approve`, `reject`, `unresolved`), reasons, blinding/exposure
state, and revision predecessor if any. Input-only review needs only the input
hash; target-only review only the target hash; paired review needs both.
Construction attempts bind the original approved target review, teacher model
revision, prompt/template, generation policy, seed or unsupported reason,
ledger hash, attempt number, raw result hash, and valid/failed outcome. Keep
generator identity separate from independent paired reviewer identity.

`admission-manifest.json` has schema 3, protocol, `tier` (`micro` or
`substantive`), `qualification_status`, source/expansion/reference/role/review/
construction/evidence/selection file paths and hashes, selected IDs, counts,
policy/model-contract/qualification-report hashes, code revision, lane, and
work/budget receipt hashes. Substantive manifests also bind the audit and
pretraining evaluation protocol. There is no circular hash: external config
pins manifest file bytes, while actor rows refer to that digest; the manifest
binds the selected candidate inventory, not final actor rows containing its hash.

The loader rejects missing files, absolute artifact paths, `..`, symlink escape,
duplicate IDs, digest mismatch, unsupported schema/policy, malformed results,
nonfinite values, and incomplete joins. It verifies every source/reference,
role, review, and fidelity lookup against exact content. It checks controlled
and natural qualification summaries from their bound raw results and frozen
labels, rather than accepting a summary string as proof. No model inference
runs during loading. Only the finalized qualification bundle may contain fresh
labels; the development/preparation path never loads that text.

## Actor record and provenance

```python
record = {
    "id": str, "source_id": str, "group_id": str,
    "split": "train", "original_split": "train", "lane": "research",
    "source": str, "target": str, "prompt": str,
    "required_facts": list[str], "provenance": dict,
    "admission_kind": "editor-v0.3",
    "inverse": {
        "kind": "natural_inverse_v3" or "constructed_input_v3",
        "candidate_id": str, "human_reference_id": str,
        "input_sha256": str, "target_sha256": str,
        "evidence_id": str, "admission_manifest_sha256": str,
    },
}
```

`source` is the complete edited input, `target` the exact original human text.
Use the existing prompt verbatim:
`Rewrite this text while preserving all facts: {source}\n`.
`required_facts` retains existing literal-check semantics and is not a claim
ledger. Empty facts do not skip any fidelity or independent review check.

Natural rows retain importer provenance and input-sample bindings. Constructed
rows use the target's source identity/hash/terms and permitted research status,
`transformation_family=constructed_input_v3`, `synthetic=True`, `fixture=False`,
`humanizer_applied=False`, `benchmark_only=False`, and the teacher identity in
`generator_family`. Retain target provenance separately in the bound index
and attach the immutable construction receipt reference. Existing required
provenance fields stay present and pass `validate_training_provenance`.
Do not create fictitious upstream edited rows or train the critic on these
records. The actor schema permits these extra fields without changing sample
span labels or upstream authorship categories.

## Direct training enforcement

Use `config["inverse_admission"]={"path": ..., "sha256": ...}` and
`config["editor_protocol"]="editor-v0.3"`. Extend the existing `_admit` SFT
boundary to load the bundle once and validate all selected rows before trainer
creation. Supplying either marker requires both. Any nonfixture nonidentity
SFT target requires an evidence-bound path even if both markers are removed;
ordinary changed targets must fail rather than fall through to lexical checks.
V0.3 mode rejects unmarked rows, inserted identity copies, mixed protocols,
omitted/extra selected IDs, reordered semantics, target/input substitutions,
forged acceptance, altered roles, and borrowed evidence from another candidate.
Exact row order is frozen in the selection artifact and reused by training.

Keep explicit fixture smoke and ordinary identity compatibility routes, while
ensuring neither can count toward editor admission. Update `build_actor_records`
so real changed targets require explicit evidence or fail; preserve its fixture
behavior and identity route. DPO and GRPO behavior stays unchanged.

`validate_editor_training` checks tier minima/maxima, per-group counts, exact
mix, `screened_micro`/`qualified_research`, settings, and substantive audit/
evaluation binding. The micro cap is 20 updates. For substantive SFT, retain
`max_steps<=500` and add `num_train_epochs=3` to SFT arguments with a wrapper
that computes the allowed optimizer updates from actual dataloader batches and
accumulation under the pinned TRL version. Because positive `max_steps` can
override epoch settings, epoch count alone does not enforce the pass ceiling.
Freeze and test partial-batch behavior; record examples actually consumed and
stop before exceeding three passes. Do not silently round up an extra pass.

The substantive runner starts from a clean load of the untouched pinned base,
then creates a fresh LoRA adapter, optimizer, and scheduler. Its initialization
manifest records `initialization_kind=untouched_base_fresh_adapter`, base model
ID/revision, tokenizer revision, exact base configuration and weight-file
hashes, fresh adapter configuration/seed and initial fingerprints, and absence
of resumed optimizer/scheduler state. Verify the loaded base tensors against
the trusted untouched artifact before attaching LoRA. The existing
`gadsby_model_origin` metadata survives trained checkpoints, so it cannot prove
untouched initialization by itself. Reject micro adapter/merged checkpoints
and optimizer/scheduler state as initial inputs, even when their origin string
matches. Bind the initialization manifest into the candidate run manifest and
training report. The micro retains its own independent engineering receipt.
A documented recovery may resume this candidate's verified checkpoint with
cumulative update/pass accounting; it cannot reset counters or inherit micro
training.

Keep the existing `train_sft` signature. Record adapter fingerprints before
and after, finite/nonzero gradients, CUDA peak allocation/reservation, elapsed
time, effective batch/updates/examples seen, dependencies, origin, and bundle
hashes alongside its existing saved/reloaded checkpoint report. A step that
changes no trainable parameter fails the engineering run.

## Verifier and evaluation boundaries

The fidelity module is implemented only after the selected experimental policy
qualifies. Reproduce its frozen development behavior without retuning against
fresh heldout. Behavior-changing ports need qualification of their changed
policy. Preserve original NLI nonpasses when the selected policy adds a guard;
no larger model verdict silently overrides baseline failures. The bundle binds
whatever separately frozen verifier protocol actually passed, including joint
token limits, exact parser, raw directional outputs, and unsupported behavior.

For the micro, build only the admission boundary and its runner. Substantive
work then adds the v0.1 `actor/evaluation.py` API and thin generation/scoring/
blinding tools. Freeze evaluation input/policy/base artifacts before training;
bind actual candidate checkpoint hashes afterward in a generation manifest.
This avoids pretending an untrained checkpoint already has a known hash.
Group-disjoint natural evaluation, all-attempt denominators, and human-review
pending status remain explicit, even if the training mix is mostly constructed.
