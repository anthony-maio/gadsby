# Finite saved editor generation

Implement the real command `python -m tools.evaluate_editor generate --config
CONFIG --output RUN`. Expose `generate_saved(config_path, output_dir, *,
dependencies=None) -> dict` for invented dependency-injected tests. CLI uses
native dependencies only. No scoring, admission, benchmark selection, network,
download, installation, or actual model/corpus execution belongs to this task.

## Exact input objects

Strict JSON rejects duplicate keys/nonfinite numbers; integers exclude bool.
SHA256 is lowercase64 hex, file hashes cover raw bytes. Config is trusted
external input, not proof of qualification or authority to read actual heldout.

```text
config: schema_version=1,benchmark,protocol,policy,base_initialization,
        candidate_inventory,training_report,limits
each binding except limits/schema_version: {path,sha256}
limits: wall_seconds,case_seconds
candidate inventory: schema_version=1,root,files
file: {path,bytes,sha256}
```

Binding paths are nonempty POSIX relative paths below CONFIG's directory;
inventory root is relative to its manifest directory and entries to that root.
Reject absolute paths, backslashes, colons, empty/dot/dotdot components,
symlinks in any component, duplicate paths, nonregular files, and linkcount!=1.
Bound reads check descriptor/path identity before/after, exact size/hash.
Config/inventory/base manifest<=1MiB each; benchmark/protocol/policy/training
report<=8MiB each. Candidate tree must exactly equal its sorted inventory
(including optional adapter/ and training_report.json), <=128 regular files,
depth<=4, total<=16GiB; weights are safetensors, no Python/pickle weights.
Inventoried README.md model-card files are inert metadata, never executed.
Require config.json, tokenizer.json, tokenizer_config.json and merged root
model.safetensors or complete indexed model shards. Do not load adapter/.
training_report binding must name an inventoried candidate file with same hash.
RUN must not exist or lie within an input model directory. All input paths and
hashes are authenticated before any model constructor; recheck before/after arms.

Benchmark rows and protocol use comparison-report-contract.md schemas; protocol
is the frozen pretraining view (three not-yet-existing output/checkpoint hashes
null). Validate ordered120/43 inventory, source content and canonical digest;
protocol benchmark_raw_sha256 equals benchmark binding; fidelity_policy_sha256
equals policy binding. Policy is authenticated opaque JSON, never executed.
Candidate inventory hash remains a separate post-training binding, not a frozen
manifest mutation. Training report must have stage=sft,mode=train,lane=research,
seed17,steps1..500, reloaded/reload_state_match/parameters_changed/
finite_gradients/nonzero_gradients true, adapter_saved true, and
base_initialization.manifest_sha256 equal base binding. Other report fields are
retained privately, not copied into outputs or treated as admission proof.

## Native execution

Use actor.initialization.authenticate_base_artifacts with base binding before
loading. Require externally_reviewed_base and fixed Qwen3-1.7B revision from
protocol. Its sibling base/ directory follows the initializer's existing closed
manifest. Load tokenizer only there with local_files_only=True,
trust_remote_code=False; use this same tokenizer for both arms. Preencode every
exact plain prompt using add_special_tokens=True,truncation=False; require
prompt_tokens+384<=1024. Encoding/overlength failures stop globally before any
generation; never shorten/filter/reselect rows.

Load untouched base then merged candidate sequentially using native
AutoModelForCausalLM.from_pretrained(local_path,local_files_only=True,
trust_remote_code=False,use_safetensors=True,dtype=torch.bfloat16,
attn_implementation='sdpa'), CUDA, eval, no gradients/adapters/quantization.
Verify actual base tensors/tokenizer with verify_fresh_base_model using its
required training-shaped config (train/research/cuda,seed17,bf16True, fixed
model/base pin, SDPA, r32/alpha64/dropout0/all-linear); this creates no training.
Candidate must be native same model class/config semantics and loaded BF16 CUDA;
its trained tensors are authenticated by its own inventory, not base equality.
Discard/release each arm before loading the next; no concurrent actors.
Use the initializer's existing config-semantic projection. Require candidate
use_cache to be strict False, the known Trainer training mutation, and compare
with the base projection after removing use_cache from both. Additionally ignore
only gadsby_model_origin and require that field and report model_origin equal
'Qwen/Qwen3-1.7B@70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'. No other config
exceptions are permitted; fresh inference GenerationConfig still sets use_cache=True.

Seed17; batch1 greedy inference under torch.inference_mode. Construct a fresh
GenerationConfig from defaults with do_sample=False,num_beams=1,max_new_tokens=384,
use_cache=True and tokenizer-authoritative EOS/pad IDs, ignoring checkpoint
generation_config. Preserve complete prompt prefix; completion<=384 IDs.
Accept EOS only as the final completion ID (none earlier), otherwise require
exactly384 IDs for length. Save all completion IDs including EOS.
decoded_raw=decode(all completion IDs,skip_special_tokens=False,
clean_up_tokenization_spaces=False). output uses identical decoding after
removing exactly one final EOS if present; no strip/normalization or removal of
other special tokens. EOS/pad and decode rule are recorded in bindings.
Require tokenizer EOS/pad to be nonnegative integer IDs.

## Immutable outputs and failure semantics

RUN mode0700; exclusive mode0600 files: attempt.json,bindings.json,
raw-generations.jsonl,status.json. attempt precedes model construction; bindings
precedes the first generation and commits config/input/model/policy/training
hashes, protocol, verified base receipt and exact native load/decode settings.
Raw row schema is exactly id,arm,source,source_sha256,output,output_sha256,
decoded_raw,prompt_tokens,completion_token_ids,finish_reason,empty_output,
token_budget_exhausted,generation_failed,unfinished_output,latency_seconds,
peak_memory_bytes,measurement_reason,error_class. No fidelity/anchor flags.

Write120 base rows then120 candidate rows in frozen order, then120 identity
rows. Identity output/decoded_raw=source, tokens=[],prompt_tokens=null,
finish_reason=identity, measurements=null/reason='no generation', error_class=null.
Derived flags match report contract. Per-case generation/decode exceptions keep
known prompt count and any recovered IDs, finish=error, failed/unfinished=true,
static exception class only; unrecovered text='', missing measurements require
reason. Continue remaining cases without retry. CUDA synchronize around timing;
reset/read peak allocated memory per case; values finite/nonnegative.
Malformed native sequences retain recovered raw IDs even when over384; these
error rows cannot be copied into the scored <=384-ID schema. A future scorer
must reject or prospectively reconcile that contract violation, never truncate.

wall_seconds is integer1..14400; case_seconds integer1..120 and<=wall_seconds.
Check deadlines before/after loading, validation, generation and intermediate
publication. Check once immediately before final durable status publication,
which commits the run; return that same committed status without a later
competing deadline failure. Native stopping criteria also check during generation.
These are cooperative
bounds, not hard preemption of a stalled native call. A per-case deadline
produces an error row; an expired global deadline stops the run. Global timeout,
load/integrity/serialization/output failure stops globally, preserves partials,
writes finite status and returns nonzero. Partial runs are never complete or
scored. Cap raw output32MiB, bindings8MiB, attempt/status1MiB each; fsync files
and directory. On complete360 rows, recheck inputs and output commitment, then
status='GENERATED_UNSCORED', return0 even with recorded per-case failures.
Status exposes aggregate counts/hashes/static failure stage/class only, always
scoring_status='not_run',human_review_status='pending',writing_improvement_supported=false.
Bindings/status declare runtime_kind='native' only for default dependencies;
injected dependencies use runtime_kind='injected_test' and
native_verification=false, never fabricated native tensor-verification claims.
No overwrite/resume/automatic retry. Unexpected pre-RUN failure returns finite
generic stdout status/nonzero without creating input paths. Hardkill cannot
promise a final status; preserved attempt/partials remain incomplete.

Tests inject model/tokenizer/load/verification/clock/measurement doubles; verify
actual generation/orchestration and immutable bytes, not just a pure facade.
Production dependencies use native Transformers and existing initializer.
External pins authenticate supplied bytes, not their provenance or scientific
qualification. No source-only test creates actual native generation evidence.

## Exact injected dependency surface

When supplied, dependencies is an object with these methods (no extra CLI
runtime option); otherwise construct the native implementation:

```text
authenticate_base(path, *, expected_sha256) -> base_context
load_tokenizer(root) -> tokenizer
load_model(root) -> model
verify_base(model,tokenizer, *, base_context,config) -> receipt
verify_candidate(model, *, base_context,training_report) -> None
clock() -> finite monotonic seconds
measure_start() -> opaque handle
measure_end(handle) -> (finite_seconds, nonnegative_integer_peak_bytes)
release(model) -> None
```

Path/root arguments are Path objects. Authentication, loading and verification
signatures mirror the requirements above; injected receipts are never native
proof. Core orchestration still authenticates all its bound raw files.
Tokenizer doubles implement encode(prompt,add_special_tokens=True,
truncation=False)->list[int], decode(ids,skip_special_tokens=False,
clean_up_tokenization_spaces=False)->str, and integer eos_token_id/pad_token_id.
Model doubles expose device and generate(input_ids=...,attention_mask=...,
generation_config=...,stopping_criteria=...)->one-row torch integer tensor.
Core creates those tensors and fresh GenerationConfig, checks returned prompt
prefix, slices completions, derives flags and writes artifacts. Doubles may use
CPU tensors; native verification requires CUDA. release is called in finally
for every successfully loaded model, and core drops its reference before the
next load. Native measurement methods synchronize CUDA/reset/read peak memory;
injected methods supply invented measurements explicitly labeled as tests.
