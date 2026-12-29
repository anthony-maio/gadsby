# Editor v0.1 architecture

Keep this as a small addition to the existing packages: one fidelity module,
one inverse-pair module, one evaluation module, and thin command-line tools.
Existing source/provenance validation and actual TRL training stay in use.
Do not build an orchestration framework or connect this gate to GRPO rewards.

## Artifact and model contracts

Text hashes are SHA256 over exact UTF-8 bytes without normalization. JSON-object
hashes use `json.dumps(value, sort_keys=True, separators=(",", ":"),
ensure_ascii=True, allow_nan=False).encode("utf-8")`. Artifact hashes use file
bytes. Hash fields are lowercase 64-character hex; revisions are immutable
40-character commits. IDs are unique. Reports reject nonfinite values; an
unavailable measurement is `null` plus a reason.

The actor is `Qwen/Qwen3-1.7B` at
`70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, rank 32, alpha 64, dropout 0,
all-linear LoRA. Load base and candidate sequentially when needed for memory.
No local model above the nominal 2B class is introduced.

The first NLI policy selects one of these verified candidates:

| Model and revision | Label IDs | Joint token limit |
| --- | --- | --- |
| `cross-encoder/nli-deberta-v3-base@6c749ce3425cd33b46d187e45b92bbf96ee12ec7` | 0 contradiction, 1 entailment, 2 neutral | 512 |
| `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli@6f5cf0a2b59cabb106aca4c287eed12e357e90eb` | 0 entailment, 1 neutral, 2 contradiction | 512 |

The initial calibration candidate is MoritzLaurer: the nine-case development
preflight in `audit/nli-development-preflight.json` found a changed-direction
case missed by the cross-encoder. That probe is development evidence, not
qualification. Selecting the other candidate still requires calibration data.

The model loader compares the saved `id2label` and the pinned contract, then
runs known entailment/contradiction controls. A mismatch fails preflight. Score
both `(input, target)` and `(target, input)` with special tokens included and
`truncation=False`. If either length exceeds 512, return `unsupported` before
model inference. No chunking or long-passage claim belongs to this version.

## Fidelity API

```python
# actor/fidelity.py
extract_anchors(text: str, *, policy: Mapping) -> dict
score_fidelity(pairs: Sequence[Mapping], *, tokenizer, model,
               policy: Mapping, batch_size: int = 8) -> list[dict]
fit_fidelity_policy(calibration_rows: Sequence[Mapping], *,
                    model_contract: Mapping, policy: Mapping) -> dict
summarize_fidelity(rows: Sequence[Mapping], *, bootstrap_seed: int = 17) -> dict
```

The model contract contains `id`, `revision`, `tokenizer_revision`, `id2label`,
`joint_max_tokens`, `license`, and the model/tokenizer config-file hashes.
The policy also stores the selected thresholds, anchor version/config hash,
calibration manifest hash, and selection method/version.

Each input pair contains `id`, `group_id`, `input`, and `target`. The output
preserves their IDs and order. Malformed arguments raise `ValueError`; a valid
but unsupported pair has an explicit result. Batch sizes must be positive.
Model/tokenizer injection permits CPU fixture tests without downloads.

`anchors-v1` defaults to high-precision numeric/date checks. Normalize supported
signed digit numbers, thousands/decimal formatting, percentages, and an explicit
English number-word grammar, including `twelve` versus `12`. Normalize supported
ISO/common month-name dates first and exclude their character spans from number
extraction, so equivalent date formatting does not double-count components.
Compare canonical numeric/date multisets symmetrically. Freeze the exact
patterns, supported grammar, normalization rules, and their SHA256 in the policy.

Capitalized words and negation tokens are diagnostics by default; neither is a
complete name/scope extractor. Sentence-start capitalization and equivalent
negation can change during valid paraphrase. NLI screens these claims, including
same-token changes in relationships. Do not infer name aliases, convert units,
or claim untested numeric/date coverage. Optional stricter anchor modes must be
declared and compared on calibration before the policy freezes; report their
false rejections. Empty anchors never bypass NLI. A short real-model feasibility
check must establish useful positive acceptance before implementing admission
and cloud runners around this gate.

The policy requires `entailment >= entailment_min` and `contradiction <=
contradiction_max` in both directions, plus matching anchors. Fit only on the
calibration role using the finite grid `entailment_min=[0.7,0.8,0.9]` and
`contradiction_max=[0.05,0.1,0.2]`. Of policies meeting R3 on calibration,
choose greatest positive acceptance, then lowest harmful acceptance, then
higher entailment threshold, then lower contradiction threshold, then lexical
model ID. If none qualifies, write failure with no selected policy. Freeze the
chosen policy before scoring fidelity-heldout data. A heldout failure cannot
trigger selection of the runner-up on that same panel.

```python
fidelity_result = {
    "schema_version": 1, "id": str, "group_id": str,
    "input_sha256": str, "target_sha256": str,
    "policy_sha256": str, "model_contract_sha256": str,
    "token_lengths": {"forward": int, "reverse": int},
    "anchors": {"input": dict, "target": dict, "mismatches": list},
    "nli": {"forward": dict | None, "reverse": dict | None},
    "status": "pass" | "reject" | "unsupported", "reasons": list[str],
}
# Each NLI dict contains finite entailment/neutral/contradiction probabilities.
# Their sum must be 1 within 1e-5. Missing scores cannot pass.
```

Benchmark JSONL adds `role`, `family`, `origin`, `expected`, and
`label_evidence={method, reviewer_kind, reference, rationale}`. Roles are
`fidelity_calibration` and `fidelity_heldout`; `expected` is `preserved`,
`changed`, or `unresolved`. Origin distinguishes `controlled`, `natural`, and
`identity_control`. Labels and role assignment precede scoring; benchmark
manifests include file hashes and the source-group inventory. Calibration and
summary APIs consume benchmark rows joined with fidelity results by exact ID
and matching text/group hashes; missing, duplicate, or extra scores fail.
Count every
nonpassing positive as a rejection, and report unsupported negatives separately
so a gate that rejects everything cannot pass the positive-acceptance floor.

## Inverse pairs and trusted admission

```python
# data_pipeline/inverse.py
build_human_reference_index(upstream_rows: Sequence[Mapping], *,
                            revision: str) -> dict
extend_frozen_splits(samples: Sequence[Mapping], *, frozen_manifest: Mapping,
                     seed: int = 17) -> tuple[list[dict], dict]
build_inverse_records(samples: Sequence[Mapping], *,
                      admission_context: Mapping, lane: str = "research"
                      ) -> tuple[list[dict], dict]
load_admission_context(manifest_path: PathLike, *, expected_sha256: str) -> dict
validate_inverse_record(record: Mapping, *, admission_context: Mapping) -> None
```

The human-reference index is built from the same pinned upstream train file,
including rows filtered out by actor length rules. Each entry binds the source
hash to exact human text, upstream human row ID, source identity, source group,
revision, and source terms. Conflicting records are errors. The index manifest
hashes the raw upstream file and every imported sample artifact. The split
manifest preserves source identities, hashes, alias components, old group IDs,
old assignments, and `original_split`. New groups are assigned deterministically
before scoring or training. Check all records for aliases before length filters.

`admission-manifest.json` contains `schema_version`, `lane`, `dataset_revision`,
`code_revision`, the source/split/reference-index hashes, policy/model-contract
hashes, calibration and heldout report hashes, evidence JSONL hash, qualification
status, selection seed, and input/accepted/rejected counts with reason counts.
It references bundle-local relative paths only; reject absolute paths, `..`,
symlink escapes, duplicate IDs, missing artifacts, or digest mismatches.
Qualification is `screened_micro`, `qualified_research`, or `fail`.
`screened_micro` permits only a declared micro configuration with at most 20
updates and one variant per source group. Substantive training requires
`qualified_research`; a row cannot override it. Hashes provide binding,
not proof that an unreviewed label is true.

The loader validates the manifest hash against the independently selected
training configuration, loads and verifies every referenced artifact once, and
builds lookup maps. Builders and trainers compare row content with those maps;
they do not trust copied `status` fields. Store admitted and rejected records
separately and retain each rejection reason.

```python
inverse_record = {
    # Existing actor fields retain their present meanings.
    "id": str, "source_id": str, "group_id": str,
    "split": "train", "original_split": "train", "lane": "research",
    "source": str, "target": str, "prompt": str,
    "required_facts": list[str], "provenance": dict,
    "admission_kind": "inverse-edit-v1",
    "inverse": {
        "input_sample_id": str, "human_reference_id": str,
        "input_sha256": str, "target_sha256": str,
        "evidence_id": str, "admission_manifest_sha256": str,
    },
}
```

`source` is the edited input; `target` is the authenticated human source. Both
provenance records must be permitted in the research lane. Preserve original
source terms; do not replace them with the NLI model license. The prompt remains
`Rewrite this text while preserving all facts: {source}\n` for both SFT and
evaluation. This version uses the existing plain prompt, not a new chat template.

The ordinary `build_actor_records` path keeps fixtures and identity controls.
For real changed targets it uses the explicit reviewed pathway or fails; it
cannot substitute `reference_text` on lexical containment alone. `train_sft`
loads `config["inverse_admission"]={path, sha256}` and revalidates every real
nonidentity target before model/trainer construction. In inverse mode every
record needs `admission_kind`; dropping it, swapping a target, editing a hash,
or changing a pair to identity fails. Smoke fixtures retain their explicit
existing allowance. Existing DPO/GRPO interfaces and rewards remain unchanged.

## Training and evaluation tools

```text
python -m tools.qualify_editor_data prepare --config CONFIG --output RUN
python -m tools.qualify_editor_data calibrate --config CONFIG --output RUN
python -m tools.qualify_editor_data qualify --config CONFIG --output RUN
python -m tools.qualify_editor_data admit --config CONFIG --output RUN
python -m tools.run_editor_sft --config CONFIG --output RUN
python -m tools.evaluate_editor generate --config CONFIG --output RUN
python -m tools.evaluate_editor score --config CONFIG --output RUN
python -m tools.evaluate_editor blind --config CONFIG --output RUN
python -m tools.evaluate_editor summarize --config CONFIG --output RUN
```

Each command validates dependencies and writes a finite JSON status even on
failure; nonzero status identifies failure or an unmet gate. Do not overwrite
frozen artifacts. `prepare` may expose examples/labels for review but cannot
automatically invent natural ground-truth labels. Configurations name immutable
input artifacts and hashes; no command discovers a newer policy implicitly.

`run_editor_sft` wraps the existing `actor.train.train_sft`, computes the
three-pass/update cap from admitted counts and effective batch size, verifies
the intended trainable adapter parameters changed, and saves/reloads the final
checkpoint. Record actual loss, steps, examples seen, parameter fingerprints,
model/tokenizer origins, prompt hash, dependency lock hash, dataset/admission
hashes, elapsed time, and GPU memory. Loss improvement alone is not promotion.

```python
# actor/evaluation.py
validate_editor_benchmark(rows: Sequence[Mapping], *, manifest: Mapping) -> None
summarize_editor_outputs(rows: Sequence[Mapping], *, manifest: Mapping) -> dict
build_blinded_packet(rows: Sequence[Mapping], *, seed: int = 17
                     ) -> tuple[list[dict], list[dict]]
```

Generation fixes `do_sample=False`, one beam, and `max_new_tokens=384`; require
prompt plus completion budget to fit the actor limit. Never shorten an input.
Save token IDs, decoded raw output, EOS/budget status, model ID, prompt ID,
input/output hashes, time, and peak memory. Add an `unchanged_input` row for each
prompt with the exact input as output; its generation latency/memory are `null`
with reason `no generation`. EOS ends completion; token budget
exhaustion is a failure even when the partial text looks fluent. Score input
versus output with the frozen gate, without requiring a reference in the prompt.

The immutable pretraining benchmark manifest binds input JSONL, source-role
inventory, generation settings, untouched base revision, policy, and thresholds.
After training and recovery, a separate generation manifest binds that protocol
hash, the actual checkpoint file hashes, training report, and loaded model
origins before generating outputs. A checkpoint that does not yet exist cannot
be part of the pretraining manifest. Prompt IDs must match exactly
between base, candidate, and unchanged-input baseline; duplicate/missing outputs
fail summarization.
Evaluation never filters prompts based on candidate behavior.

The result stores per-prompt data, paired aggregate/family metrics, bootstrap
seed and 2,000 source-group resamples, exact denominator/interval conventions,
automatic gate reasons, and `human_review_status`. Bootstrap resamples source
groups with all their variants, never rows independently. A single-group family
has an unavailable interval with a reason. For copy rate, compare casefolded
whitespace-normalized text; separately retain exact-copy counts. Edit distance
is character Levenshtein distance divided by the larger string length.

The blinded packet has primary `candidate_vs_input` comparisons and secondary
`candidate_vs_base` comparisons, with source text and outputs A/B. Input-only
need-for-editing labels have their own manifest, frozen before output review;
without those labels the primary writing endpoint stays pending. The packet
omits model names, scores, and reference targets. Its key maps randomized A/B
identities per prompt/comparison and is saved separately. The final manifest
binds protocol, generation, packet, key, label, and supplied judgment hashes.
Pending human review is neither a pass nor a failure. The final status follows R6.
