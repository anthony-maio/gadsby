# Parsed comparison-report contract

Implement `validate_editor_benchmark(rows, *, manifest) -> None` and
`summarize_editor_outputs(rows, *, manifest) -> dict` in `actor/evaluation.py`.
Pure validation/arithmetic only: no IO, generation, scoring, or real fixtures.
Reject malformed/nonfinite values, duplicates, missing/extra keys/rows with
`ValueError`; never mutate arguments. Preserve exact Unicode text.

## Exact schemas

Hashes are lowercase SHA256. Canonical JSON follows v0.1 architecture
(`sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False`).
Benchmark canonicalization preserves the frozen inventory order when hashing
the complete list; validation requires that same row order.

```text
benchmark row: id,group_id,family,stratum,source
manifest: schema_version,inventory,benchmark_sha256,artifacts,model,generation,
          fidelity_policy_sha256,candidate_checkpoint_sha256
schema_version: integer 1
inventory row: id,group_id,family,stratum,source_sha256
artifacts: benchmark_raw_sha256,outputs_raw_sha256,fidelity_raw_sha256
model: id='Qwen/Qwen3-1.7B',revision='70d244cc86ccca08cf5af4e1e306ecf908b1ad5e',
       tokenizer_revision=same revision
generation: prompt='Rewrite this text while preserving all facts: {source}\n',
            do_sample=false,num_beams=1,batch_size=1,dtype='bfloat16',backend='sdpa',
            max_new_tokens=384,max_total_tokens=1024,seed=17
output row: id,arm,source,output,source_sha256,output_sha256,prompt_tokens,
            completion_token_ids,finish_reason,latency_seconds,peak_memory_bytes,
            measurement_reason,fidelity_supported,fidelity_accepted,
            numeric_date_supported,numeric_date_mismatch,empty_output,
            token_budget_exhausted,generation_failed,unfinished_output
```

IDs/group/stratum/source are nonblank exact strings. Families are
natural_edited,human_control,fact_challenge; require 120 IDs/43 groups/40 per
family/at least 3 strata. Inventory
must exactly match metadata and UTF-8 source hashes; benchmark digest must match.
Artifacts benchmark hash and fidelity-policy hash are required. Output/fidelity
artifact and candidate-checkpoint hashes may be null before existence;
summarization requires all hashes. Parsed flags/hashes cannot authenticate raw
artifacts or prove qualification; the caller must verify actual saved evidence.
This parameter is an assembled parsed view of separate frozen benchmark and
post-training generation bindings, not permission to edit the frozen manifest.
The checkpoint hash identifies its file-inventory manifest, checked by the caller.

Outputs contain exactly 360 unique ID/arm combinations across
unchanged_input,base,candidate. Reconstruct benchmark rows from inventory plus output sources; validate
them and every text hash. All flags are strict Booleans. Generated arms require
nonnegative integer prompt/token IDs, `prompt_tokens+384<=1024`, at most 384
completion IDs, and finish_reason `eos|length|error`; length requires 384 IDs.
EOS requires at least one completion ID; an error may have none.
Derive/check empty=`not output.strip()`, budget=`length`, failed=`error`,
unfinished=`length or error`. Accepted fidelity cannot be unsupported/failed/empty;
mismatch cannot be anchor-unsupported. Measurements are finite nonnegative
numbers (memory integer), excluding bool, or null with nonblank measurement_reason; otherwise
reason=null. Latency values must be representable as finite floats; memory stays integer.
Identity uses exact source output, empty IDs, prompt_tokens=null,
finish_reason=identity, null measurements/reason='no generation', accepted
supported fidelity, and no failure/mismatch flags; anchor support may be false.
All integers exclude bool. Generation follows inventory order; summary joins
may ignore output ordering. Token-ID decoding/tokenizer equality remain caller
checks; this API does not invent decoding or remove special-token text.

## Complete report

Return `manifest,per_prompt,arms,families,strata,intervals,continuation,unmeasured,
human_review_status,writing_improvement_supported`. Canonical per_prompt rows
sort by ID then existing arm order and retain input fields plus diagnostics:
exact_copy; normalized_copy (`' '.join(text.casefold().split())`); character
Levenshtein/max character length (both empty=0); raw character length ratio
output/source; repetition `(word_count-unique_word_count)/word_count` over
casefolded whitespace words (empty=0). No diagnostic adds a veto.
Precisely, retain every output-row field, add group_id/family/stratum, and add
exact_copy,normalized_copy,edit_distance,length_ratio,repetition. Returned
manifest/per-prompt containers must be detached from caller-owned containers.

`arms` extends existing continuation arm counts with exact_copy_count,
normalized_copy_count,mean_edit_distance,mean_length_ratio,mean_repetition,
unfinished_output,latency,memory. Each measurement is `{value,reason,missing}`:
latency mean, memory maximum; missing counts nulls, no measured values means
null/reason='unmeasured', otherwise reason=null. Families/strata map labels to
`{count,groups,arms}` using identical summaries. Continuation delegates unchanged to
`evaluate_continuation`. Acceptance intervals per arm overall/family/stratum use
local Random(17), sorted groups, 2000 whole-group resamples, sampled-row denominator,
indices 49/1949; fewer than 2 groups returns null/reason. `intervals` maps
overall/families/strata to arm `{ci95,reason}` records (reason=null when measured).
`unmeasured` keys source_quality,reference_overlap,critic,generator_overlap remain
explicit `{value:null,reason:'not supplied'}` records, human review='pending',
writing support=false. Full CLI,
raw-artifact authentication, qualified scoring and blinded review remain separate.
