# Two-helper architecture

This is a bounded local integrity check, not a model runner. Native torch, safetensors, Transformers model/tokenizer classes and their implementations are trusted dependencies. The external reviewer/caller owns the expected manifest digest and source approval; the helper owns parsing, joins and exact state comparison. No manifest-supplied code is imported.

## Common encoding and bounds

C(value) is UTF-8 JSON with sorted keys, compact separators, ensure_ascii=True and allow_nan=False, without a trailing newline. SHA means lowercase SHA256 hex. Manifest and asset hashes cover exact stored bytes, without normalizing whitespace or adding/removing LF. Semantic hashes use C. Reject duplicate JSON keys, nonfinite JSON numbers, bool where an integer is required, unknown schema keys and unsupported enum values. Text identifiers are nonempty strings; hashes are exactly 64 lowercase hex characters; revisions are exactly 40 lowercase hex characters. A public model ID/revision is a declared identity, not proof of upstream origin.

The manifest is at most 1 MiB. Its fixed asset root is manifest_path.parent/base. The selected directory is a reviewed immutable local bundle, not an arbitrary cache traversal. At most 64 declared regular files, 16 weight shards, 16,384 stored tensors, rank 8 per tensor and 16 GiB total asset bytes are supported. Each weight file is <=8 GiB, each config/tokenizer JSON or Jinja file <=32 MiB, and all nonweight assets together <=64 MiB. Dimensions are integers >=0; products and actual byte lengths must agree with dtype width. At least one nonempty floating tensor is required. Reject symlinks, absolute/drive paths, dot/dot-dot components, duplicate paths and resolution outside base. Only declared permitted assets may occur under base; no recursive provenance discovery. The manifest itself lives outside base.

File hashes/lengths and parsed contents must come from the same bounded local files; reject unstable size/stat identity during a read. Reauthenticate before loaded-state verification and after its comparisons. This is ordinary local-file integrity checking, not a new OS sandbox or a claim to defeat malicious native code/concurrent filesystem administrators.

## Manifest: exact schema 1

The top level has exactly:

```text
kind, schema_version, purpose, base, tokenizer, load_policy, files, tensors, aliases
```

- kind = sft_base_initialization_manifest_v1; schema_version is integer 1.
- purpose = invented_cpu_fixture or externally_reviewed_base. Neither means official upstream verified. Both describe a base snapshot; no micro, merged, adapter or resume source kind is accepted.
- base has exactly model_id, revision, model_class, config_class, config_semantics_sha256. Classes are exact module-qualified native Transformers names, never import targets. For externally_reviewed_base the ID/revision must be Qwen/Qwen3-1.7B / 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e. Invented fixtures may name their reviewed tiny native model/revision honestly.
- tokenizer has exactly model_id, revision, tokenizer_class, semantics_sha256. Its ID/revision equals base's. The class is an exact module-qualified native fast Transformers tokenizer class.
- load_policy has exactly floating_dtype_conversion and attention. Conversion is none, bfloat16_to_float32, or float32_to_bfloat16_exact. attention is eager or sdpa; it is a comparison declaration, not permission to change a training default.
- files is a nonempty list of exact {path, role, bytes, sha256} records. Paths are relative to base; bytes is a positive integer. Roles are model_config, generation_config, weights, weight_index or tokenizer. Sort order is lexical path order; duplicates refuse.
- tensors is a nonempty object keyed by exact safetensors tensor names. Each value has exactly file, shape, dtype, sha256. file names a declared weights asset; shape is the dimension list; dtype is float32, bfloat16, int64 or bool. Every actual stored tensor appears exactly once, with the declared dtype/shape/digest; no unknown stored tensor is ignored.
- aliases is an object mapping loaded-state alias names to canonical stored tensor names. No self-edge, chain, cycle or dangling target is permitted. An alias may also be stored; if so, its authenticated source values/shape/dtype must equal its canonical tensor. No arbitrary omitted loaded key is tolerated.

Allowed asset paths are finite:

| Role | Permitted paths and cardinality |
| --- | --- |
| model_config | config.json, exactly one |
| generation_config | generation_config.json, zero or one |
| weights | model.safetensors alone, or 1-16 model-NNNNN-of-NNNNN.safetensors shards |
| weight_index | model.safetensors.index.json, exactly one only for sharded weights |
| tokenizer | tokenizer.json and tokenizer_config.json required; special_tokens_map.json, added_tokens.json, vocab.json, merges.txt and chat_template.jinja optional |

There must be exactly one weight layout. Index JSON has exactly metadata and weight_map; metadata has exactly total_size, an integer equal to summed stored tensor byte lengths. weight_map's exact key-to-file mapping equals the safetensors contents and manifest table; no orphan, duplicate, undeclared or unused shard/tensor is accepted. Shard numbers/counts form the complete declared sequence. Single-file weights have no index. Safetensors metadata may be absent or exactly {format: pt}; arbitrary metadata is not trusted as provenance. No .bin/pickle, adapter_model file, optimizer/scheduler file, custom Python or undeclared cache file is allowed.

## Tensor and semantic identity

For a tensor, its canonical hash is SHA(C({dtype: declared_dtype, shape: dimensions}) + bytes([0]) + raw_bytes), with exactly one NUL separator byte. raw_bytes are the dense logical tensor in contiguous row-major order, represented on CPU, little-endian; dtype width is 4/2/8/1 bytes respectively. Require little-endian host representation and finite floating values. View bfloat16 as bytes rather than converting through NumPy floating types. Tensor names are bound by the manifest table/index, not embedded a second time in this digest.

Authenticate the stored tensor table before comparing a loaded model. The loaded state_dict key set must equal stored names union alias names. For each loaded key, compare its exact shape, dtype and values to the authenticated source tensor, after only the declared conversion. none preserves dtype/bytes. bfloat16_to_float32 is permitted only for floating tensors and preserves every value. float32_to_bfloat16_exact requires conversion and float32 roundtrip equality for every finite source value; a single lossy value refuses. Nonfloating tensors never change dtype. The loaded model's floating dtype must match the declared conversion result; no implicit casting or allclose is permitted. Require the loaded canonical tensor digest to equal the expected converted tensor digest as well, preserving exact bytes including signed zero. Compare one tensor at a time, not by loading a second full-size model.

Explicit aliases must refer to exactly the same loaded dense storage region, shape, dtype and offset as their canonical tensor. Every duplicate loaded storage-region group must be accounted for by that alias relation; equal values in distinct storage do not establish a tie. Separate canonical source entries which are aliases follow the same relation. This supports a checkpoint storing only the canonical name or also storing its identical alias, without silently dropping keys.

authenticate_base_artifacts authenticates config.json's raw bytes and requires a JSON object under the common parsing rules and bounds. It validates the manifest schema and joins but does not expand native configuration defaults or verify config_semantics_sha256 against a native config object. Its returned context is authenticated artifact data, not a loaded-model verification receipt.

verify_fresh_base_model first reauthenticates the files/context, then matches the supplied model and model.config to the exact trusted native model/config classes declared in the manifest, rejecting nonnative/proxy wrappers. Only after that match does it expand the authenticated config.json defaults through that supplied native config class's from_dict(...).to_dict(). Manifest class strings remain comparison data; neither API uses them for imports, class resolution or a model factory. This constructs a configuration object only, never a model or tokenizer.

Model configuration identity is SHA(C(model.config.to_dict() after removing only these top-level runtime/provenance fields: _name_or_path, _commit_hash, transformers_version, dtype, torch_dtype, _attn_implementation_internal, _attn_implementation_autoset)). The second helper applies the same projection to the expanded authenticated config and requires both digests to equal base.config_semantics_sha256 before issuing any receipt. All other configuration fields remain bound. Dtype is bound by the tensor policy; effective model.config._attn_implementation must equal load_policy.attention. File authentication still repeats after the supplied-object comparisons. No arbitrary model method replacement is a supported threat model.

Tokenizer semantic projection has exactly:

```text
class, backend, vocab, added_vocab, special_tokens_map,
bos_token_id, eos_token_id, pad_token_id, unk_token_id,
additional_special_tokens_ids, model_max_length, padding_side,
truncation_side, chat_template
```

class is the exact native class. backend is parsed JSON from backend_tokenizer.to_str(); vocab and added_vocab are get_vocab()/get_added_vocab() mappings; special_tokens_map is the native JSON-compatible string/list mapping. IDs are native integers or null, additional IDs are an ordered integer list. model_max_length is a positive integer; sides are left/right; chat_template is null, a string or a string-to-string mapping. SHA(C(this projection)) must equal tokenizer.semantics_sha256. Backend JSON binds normalizer/pretokenizer/decoder, postprocessor and AddedToken behavior, not only vocabulary IDs. The helper compares the supplied trusted native fast tokenizer and its declared class/assets; it does not create another tokenizer, apply a chat template or tokenize a passage. The external manifest reviewer must establish that this semantic digest derives from the pinned tokenizer assets; the helper does not turn an arbitrary caller-selected digest into official provenance.

## Context and reauthentication

The first helper returns exactly:

```text
kind = sft_base_artifact_context_v1
schema_version = 1
manifest_path = canonical absolute local manifest path
manifest_sha256 = external expected raw-file digest
artifact_root = canonical absolute .../base path
manifest = validated manifest object
```

There is no status/PASS field or mutable approval token. verify_fresh_base_model requires this exact plain-data schema. config.initialization is exactly {path, sha256}, names the same canonical manifest and independently pins the same digest. The helper reruns authenticate_base_artifacts with that path/digest and requires exact context equality, then repeats file authentication after comparing the supplied objects. A context with a PASS flag, a hash-only assertion, missing files, changed content or changed joins refuses. An exactly reconstructed context for genuinely matching externally pinned assets is valid: trust comes from reauthentication and external pin authority, not Python object identity, a secret registry, or an unforgeable in-process dictionary.

Both helpers return new plain data without mutating inputs. Failure raises ValueError, TypeError or OSError and returns no receipt. No partial success receipt is written; neither helper writes files.

## Configuration and fresh-state checks

config is the full caller training configuration, not a filtered subset. Required keys are mode, lane, device, seed, model, initialization, bf16 and peft. mode is train/smoke; lane baseline/research; device cpu/cuda; seed integer >=0; model is exactly {id, revision} matching the manifest. invented_cpu_fixture requires mode=smoke/device=cpu. externally_reviewed_base keeps the exact Qwen identity above. bf16 is bool; optional fp16 must be false. The floating tensor result is bfloat16 if bf16=true, float32 otherwise. attention is optional attn_implementation, default sdpa, and must equal the manifest/loaded model policy.

Allowed additional keys are max_steps, learning_rate, max_length, per_device_train_batch_size, gradient_accumulation_steps, gradient_checkpointing, local_files_only, training_limits, model_origin, editor_protocol and inverse_admission. They retain their existing declared meanings; this helper does not validate/admit training data, approve step counts or load inverse evidence. Reject other keys. Reject checkpoint, resume, resume_from_checkpoint, adapter_path, adapter_checkpoint, peft_checkpoint, optimizer, optimizer_state, optimizer_state_dict, scheduler, scheduler_state, scheduler_state_dict, load_in_4bit, load_in_8bit, quantization_config and device_map even when null/false. Do not accept hidden caller-supplied optimizer/scheduler objects.

peft is exactly {r:32, lora_alpha:64, lora_dropout:0.0, target_modules:all-linear}, optionally task_type:CAUSAL_LM. This binds the intended later fresh adapter; the helper does not construct it. Reject an actual PeftModel, nonempty model.peft_config, true _hf_peft_config_loaded, quantized state, true is_loaded_in_4bit/is_loaded_in_8bit, a nonnull hf_quantizer or model.config.quantization_config. Native merged/micro weights with any difference fail exact tensor comparison. Erased history with identical trusted bytes cannot be inferred; externally reviewed source provenance and later runner lineage remain necessary. Matching metadata alone never substitutes for tensor checks.

## Pre-adapter receipt: exact schema 1

The second helper returns exactly kind=sft_base_integrity_receipt_v1, schema_version=1, initialization_kind=base_verified_before_adapter, manifest_sha256, purpose, base_model_id, base_revision, model_class, tokenizer_class, config_semantics_sha256, tokenizer_semantics_sha256, file_count, stored_tensor_count, loaded_tensor_count, alias_count, floating_dtype_conversion, and these literal booleans: artifact_bindings_verified=true, loaded_tensor_identity_verified=true, preexisting_adapter_absent=true, resume_inputs_absent=true, official_upstream_provenance_verified=false, fresh_adapter_created=false, optimizer_created=false, scheduler_created=false, data_admission_authorized=false, training_authorized=false. Counts are exact nonnegative integers; hashes/identities equal the authenticated context.

This is not yet the editor-v0.3 untouched_base_fresh_adapter manifest. Later reviewed integration must independently bind an official upstream snapshot/revision/file proof, create fresh LoRA/optimizer/scheduler state, capture initial adapter fingerprints and actual seed/settings, and join this receipt into the candidate run/report. An externally reviewed invented fixture can pass this integrity contract without proving official upstream origin or actual Qwen initialization. The helpers cannot establish invisible historical training or optimizer state outside the objects/config supplied to them.
