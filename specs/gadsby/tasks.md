# Gadsby execution tasks

This graph starts with a runnable local slice and then spends cloud compute on
experiments whose inputs and measurements are already inspectable. File owners
must preserve work outside their assigned scope. The architecture document is
the public contract; change it before changing a boundary another task consumes.

| Task | Owner and files | Depends on | Exit evidence |
| --- | --- | --- | --- |
| T0 | Coordinator: `pyproject.toml`, dependency lock, environment scripts | none | Python 3.12 imports, pip check, CUDA operation, TRL construction |
| T1 | Test author: `tests/` only | contracts | Tests fail for absent behavior before implementation |
| T2 | Data implementer: `data_pipeline/` only | T1 | 200 records, licenses, source/group splits, target derivation, mining checks |
| T3 | Critic implementer: `critic/` only | T1, T2 schema | Four heads, windows, losses, real update, reload, prediction |
| T4 | Actor implementer: `actor/` only | T1, T2 schema, T3 inference contract | Actual TRL SFT/DPO/GRPO steps and reward guards |
| T5 | Integrator: `cli/`, `configs/`, `examples/`, smoke report | T2-T4 | One complete smoke command and score/rewrite artifacts |
| T6 | Coordinator: `tools/` Colab lifecycle and `docs/` runbook | T0, T5 | Recovery, retrieval, cost measurement, runtime release |
| T7 | Experiment operator: baseline pretrained pilot artifacts | T6 | Critic validation, pretrained reward profile, stage comparison |
| T8 | Experiment operator: research runs and evaluation artifacts | T7 | Larger training/mining and independent quality evidence |

T2-T4 can be developed independently once tests and contracts exist. T4 tests
use fixed callback outputs until T3 supplies the trained critic. T5 must connect
the actual critic to the actor reward before the smoke is complete. Do not add
tests that simply assert an implementation constant; test behavior at boundaries.

## Execution status, November 13, 2026

Commit 35cd659 records the working local slice, independent tests, installed
wheel, pinned local pretrained compatibility probes, research importer and
bounded cloud pilot scripts. T0-T5 pass their engineering checks: 224 tests,
the standalone 200-record smoke, four actual optimizer updates/reloads, isolated
humanizer gradients, Unicode window stitching, and installed console commands.
The pretrained 1.7B actor LoRA probe and ModernBERT probe also pass. Actor quality
training and detector generalization are separate from these engineering gates.

T6 and the first critic/reward-profile portion of T7 are complete. The
source-grouped A100 pilot used 1,331 records; checkpoints were retrieved and
verified before runtime termination. The full resident reward profile completed
locally. The measured limitations and remaining gates are recorded in
`docs/milestone-2026-11-13.md`. Original external benchmarks remain untouched.

T8 remains open. FineWeb acquisition and source-rights review, forward synthesis,
positive humanizer examples, independent inverse-pair fidelity admission, larger
mining/retraining, real actor preference tuning, and external blinded evaluation
are not completed by the initial pilot. Decoder critic LoRA/merge support is
also deferred; the optional decoder profile currently uses full AdamW on Colab.

## T0-T5: local executable slice

The initial environment is `/home/anthony/.venvs/gadsby` in Debian WSL2. The
coordinator's installation candidate is Python 3.12 with torch 2.9.1,
transformers 5.23.0, trl 1.18.0, peft 0.21.3, accelerate 1.15.0, and datasets 5.2.0.
The coordinator confirmed trainer imports and `pip check` during specification
writing. Trainer construction and execution remain separate checks. Keep vLLM
out of this environment. Resolve a lock from actual installed metadata.

Implement `configs/smoke.yaml`, `configs/local.yaml`, and `configs/colab.yaml`.
Smoke defaults to CPU for portable verification; allow `device: cuda` in a
separate config. Use tiny random encoder and causal models with a local fast
tokenizer. The pretrained configurations identify model revisions and lane.
The local primary critic is ModernBERT; Qwen3-1.7B is the initial actor. The
Qwen3.5-2B text path is a separate Colab compatibility experiment.

Run from the workspace after activating the project environment:

```bash
python -m pip check
python -m pytest tests/test_data_pipeline.py tests/test_critic.py tests/test_actor.py -q
python -m cli.main smoke --config configs/smoke.yaml --output runs/smoke
python -m pytest tests/test_cli.py -q
python -m cli.main score --checkpoint runs/smoke/critic --text-file examples/input.txt --output runs/smoke-score
python -m cli.main rewrite --checkpoint runs/smoke/grpo --critic runs/smoke/critic --text-file examples/input.txt --output runs/smoke-rewrite
```

Required test behavior:

- Reject invalid licenses, benchmark training, duplicate IDs, overlapping spans,
  split leakage including source-hash aliases, and malformed scores. Each actor
  trainer must reject direct-call admission bypasses and records marked fixture
  outside explicit smoke mode. Validate deterministic 120/20/20/20/20 fixture
  counts and source hashes.
- Test non-ASCII code points and combining sequences as Python string offsets;
  verify masked ambiguous tokens, matching scalar confidence masks, unlabeled
  inference pooling, and every covered boundary's normalization.
- Check head shapes, each loss, exact isolated humanizer gradient disconnection,
  and finite nonzero probe gradients after clearing every gradient.
- Compare left/right padded pooling, verify Repeat2 first-copy masks, and reject
  sequences exceeding the decoder position budget.
- Train the critic, reload it, and compare predictions in eval mode within
  floating-point tolerance. Prove optimizer steps changed intended parameters.
- Execute SFT, DPO, and GRPO through TRL on valid examples. Confirm frozen
  references/reward models and a group of six completions. Report group reward
  variation and prove an actual policy parameter change; all-equal rewards cannot
  pass the policy-update gate merely because gradients exist. The smoke may use
  8-32 output tokens; label that timing as tiny-model evidence.
- Exercise empty output, repetition, Unicode noise, changed required facts,
  contradictions, omissions, nonfinite callbacks, and callback length mismatch.
  Prove every hard failure ranks below an admitted high-NLL completion and
  invalid failure-reward settings are rejected.
  Reward attacks use controlled fidelity fixtures; the trained tiny critic is
  used for style scoring in the integrated smoke.
- Parse the JSON outputs, inspect the HTML heatmap, and verify HTML escaping.
  Random-model rewrites are expected to be poor and must be labeled accordingly.

`runs/smoke/manifest.json` is the acceptance record. A failed stage leaves an
explicit failure record and nonzero process status. Successful earlier artifacts
remain available; an orchestrator must not manufacture success for a later stage.

## T6: cloud lifecycle and budget

The existing 2,072.97 compute units are the total authorized ceiling. These are
per-task planning caps, not predicted costs or a requirement to spend unused
units. Reallocate inside that ceiling as evidence changes, record the reason,
and never buy more units or call paid inference APIs. Measure the assigned
hardware and rate; selector names do not prove a GPU's memory or cost.

The canonical per-task allocations are in
[`docs/roadmap-budget.md`](../../docs/roadmap-budget.md): 20 preflight, 250 data,
300 critic/calibration, 200 ablations, 250 mining/retraining, 250 SFT, 150 DPO,
250 GRPO/reward work, 150 evaluation, and 252.97 reserve. They total 2,072.97.
Keep that document as the single budget ledger instead of maintaining divergent
allocations in specifications.

The lifecycle wrapper records pre/post usage, runtime ID, hardware, timestamps,
task cap, measured consumption, checkpoints, and retrieval status. Stop training
before a task cap is exhausted, checkpoint first, and release the runtime in a
finally handler after outputs are retrieved or recovery is attempted. A watchdog
must stop an abandoned allocation. Do not place tokens or private credentials in
uploaded archives, logs, notebooks, or checkpoints.

The audit verified these CLI forms; the wrapper must check installed help for
upload, command execution, and download arguments before composing a full job:

```bash
colab --auth oauth2 usage
colab --auth oauth2 new -s gadsby-preflight --gpu A100 --high-mem
colab --auth oauth2 status -s gadsby-preflight
colab --auth oauth2 exec -s gadsby-preflight -f tools/audit_environment.py
colab --auth oauth2 stop -s gadsby-preflight
```

After upload and installation, execute the same smoke command on Colab and
retrieve its manifest/checkpoints before training a pretrained pilot. Record
actual available VRAM, sustained throughput, and full-stack G=6 memory. A100,
G4, and other selectors remain options governed by observed availability and
cost, rather than assumed capabilities.

## T7-T8: pretrained experiments and research lane

1. Build source groups and separate generator/transformation families before
   generating variants. Inspect a stratified sample and retain rejection reasons.
   Ordinary human rewrites, OCR artifacts, and natural spelling variation are
   controls. Keep inaccessible references disabled and external tests untouched.
2. Train and evaluate ModernBERT with the four-head contract. Compare the mixed
   head, pooling, and humanizer gradient behavior as named ablations. A decoder
   critic uses Repeat2 and its own memory/quality measurements.
3. Freeze a validated critic. Run pretrained SFT, then DPO from that checkpoint,
   then GRPO from the DPO checkpoint. Preserve the untouched actor for comparison.
   Compare each added stage on the same independent prompts and judgments.
4. Profile G=6 with realistic source/completion lengths and the full frozen reward
   stack, including chunked fidelity and masked reference NLL. Report cold and
   warm timings plus peak memory; calibrate the .88 semantic gate on real valid
   rewrites and factual attacks before treating it as a quality gate.
5. Build a separate 100k mining pool when the pilot establishes usable throughput
   and critic behavior. Mine and review false positives, then retrain from the
   original backbone with augmented data. Preserve calibration/final test.
6. Evaluate the four actor stages with blinded writing/fidelity review and
   independent detectors. Report confidence intervals and length/register/family
   breakdowns. Restricted benchmark metrics identify the research lane and terms.

No smoke result completes T7 or T8. Stop or revise a stage when independent
quality/fidelity measurements do not improve, even if the training critic score
falls. Final reports distinguish executed checks, measured outcomes, and pending
experiments, including unavailable benchmark access or missing human judgments.
