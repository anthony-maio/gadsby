# Scoped tasks and gates

All work below is prospective. This contract supplies no implementation, executed test or actual artifact/model result.

1. Review these three exact documents independently against editor-v0.3 R6 and the existing f7f4faf SFT patch. Settle the finite manifest/config/context/receipt schema, native class/tokenizer semantics, tensor hashing, tied aliases, lossless conversion and explicit upstream trust limit before tests or implementation. No official base digest, model receipt or future PASS is invented.
2. Independently write only tests/test_sft_initialization.py in the isolated worktree. Its first baseline is honest RED because actor/initialization.py is absent. Use tiny real CPU tensors, native tiny Transformers model/config and fast tokenizer objects, and invented local safetensors/tokenizer/config files. No real Qwen artifact, passages, sealed heldout, generation, optimizer step, network, GPU or credentials. Do not fake a validator/hash/loaded state to obtain a positive result.
3. Implement only actor/initialization.py to satisfy the accepted contract and independent tests. Keep imports/loading lazy where practical. Do not add a model loader, tokenizer loader, adapter, trainer, optimizer, scheduler, CLI, receipt writer, security sandbox or generic provenance framework. The existing loader/fresh-state production join is explicitly later work.
4. Run the focused command from the isolated checkout with the project test environment:

   ```text
   python -B -m pytest -q tests/test_sft_initialization.py
   ```

   Record actual interpreter/dependency identity, command, test count and status. No result is claimed before execution. Preserve the initial module-missing RED result separately from implementation GREEN.
5. Independent review verifies requirements, exact write scope, no admission/training/upstream overclaim, and a clean diff outside the two owned files. Check the f7f4faf actor/train.py and its existing SFT tests remain byte-exact. Broaden CPU regression checks only if implementation changes a shared source/dependency or focused failures justify it; this node has no existing trainer edits.

## Finite required case matrix

- Honest tiny bundle and native objects authenticate under the two independent manifest pins; return exact context and nontraining receipt schemas without mutation or file writes.
- Invalid/extra/missing/duplicate/nonfinite schema fields; bad bool-as-count/hash/revision; unsupported dtype/conversion/class/purpose; bounds and empty weights all refuse.
- Modified config, tokenizer asset, weight shard or index refuses despite matching model_origin; extra/omitted tensor/shard and inconsistent total_size/index map refuse.
- Path escape, absolute path, symlink, undeclared asset and optimizer/adapter/pickle artifact refuse. Failure precedes any counting future loader/adapter/trainer hook; the helpers themselves create none.
- Exact loaded tensor match passes. A one-value change with the same class/config/origin, wrong dtype/shape/key, nonfinite value, sparse/meta/quantized state or incompatible model configuration refuses.
- Both permitted lossless casts and no-conversion work exactly; an inexact float32 -> bfloat16 value refuses. Nonfloating dtype changes refuse.
- Declared tied aliases pass only with matching source and loaded storage-region identity. Missing/extra alias, untied equal values, changed alias, cycles/chains and undeclared duplicate storage groups refuse.
- Native tokenizer semantics match; altered vocabulary/added-token attributes, normalization/postprocessing, special token IDs/map, limits/sides or chat template refuses even if names/origin match.
- Caller-made PASS/hash-only/stale context and config-pin mismatch refuse. A correctly reconstructed context for unchanged genuinely pinned invented artifacts can pass, with official_upstream_provenance_verified=false and all creation/admission/training flags false.
- Existing adapter metadata/wrapper, micro/merged changed tensors, resume/checkpoint/optimizer/scheduler keys including null, quantization flags and unsupported config fields refuse. No rule claims to infer erased history from byte-identical state.

Use parameterization to keep this finite and readable. Tests prove actual semantic branches, not assertions that mirror implementation. Positive fixtures are plainly invented, never published as official model or data approval.

## Later integration boundary

After separate helper review, a future narrow caller may authenticate assets before existing cli/main.py::_train loads a model and verify the loaded base before train_sft constructs SFTTrainer/PEFT. Keep the existing signatures and BF16/LoRA defaults. Later integration must preserve fixture compatibility and DPO/GRPO, bind genuine official base evidence, prohibit resumed substantive initialization and record actual fresh adapter/optimizer/scheduler state. That work requires its own scope and data gates; this preparation does not change main, qualify fidelity, admit pairs, consume evaluation or train the candidate.
