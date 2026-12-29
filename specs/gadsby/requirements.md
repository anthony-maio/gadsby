# Gadsby requirements

Gadsby must run an inspectable path from source records through a trained critic,
an editing actor, and a rewrite with a character heatmap. The first 200-record
run establishes that this path works. Detection quality and better writing need
pretrained experiments and independent evaluation after that run.

## Scope and evidence

- R1: Deliver working data, critic, SFT, DPO, GRPO, mining, scoring, and rewrite
  commands. Each trainer must perform a finite backward pass and optimizer step,
  save a checkpoint, and reload it. A placeholder result is a failure.
- R2: The default smoke uses exactly 200 synthetic records, a local tokenizer,
  tiny random Transformers models, and no remote inference or model download.
  Its GRPO group size is 6, with 8-32 new tokens per completion. Reports identify
  random weights and synthetic labels. They make no detector-quality claim.
- R3: Use PyTorch, Transformers, PEFT, and TRL first. SFT, DPO, and GRPO wrappers
  must exercise the installed TRL trainers. Unsloth and vLLM are optional later
  experiments, each with its own compatibility and memory check.
- R4: Use isolated Python 3.12 environments. Lock working versions only after
  imports, trainer construction, and smoke execution pass. Record package
  versions, seeds, hardware, data hashes, and model revisions with each run.

## Data and boundaries

- R5: Every record has source and near-duplicate group IDs, a license record,
  transformation provenance, character spans, label confidence, and label
  method. Unicode offsets use Python string indices, never UTF-8 byte offsets.
- R6: Split source/near-duplicate groups before making variants. Train,
  validation, calibration, mining, and final test are separate. An original or
  variant crossing those boundaries fails validation. Ambiguous tokens are
  masked; an edit location alone cannot establish authorship.
  Identical source hashes cannot cross groups or splits under different IDs.
- R7: Maintain a reusable baseline from owned, public-domain, or explicitly
  compatible licensed training passages. Preserve attribution requirements.
  Independently written code does not change a passage or model's license.
- R8: The user's noncommercial research lane can use access-authorized restricted
  resources under their actual terms. Keep its inputs, checkpoints, and results
  under separate paths and manifests. External validation/test datasets remain
  evaluation-only. Gated access must succeed before use; available benchmark
  rows must never become replacement training data. No public release is in scope.
- R9: `provenance.fixture` identifies smoke-only engineering data independently
  of `provenance.synthetic`. Real generated training examples remain eligible
  under normal license and provenance rules. Fixtures have controlled provenance.
  Real weak labels retain
  uncertainty; crawl dates and lexical matching are evidence features, not proof
  of human authorship. A pre-generator web pool must validate crawl timestamps
  before `2022-11-01T00:00:00Z` and retain crawl IDs and URLs.

## Critic and actor behavior

- R10: The default critic has 15 segment buckets, 3 token classes, 2 mixed
  classes, and 4 humanizer classes. The humanizer probe uses detached features.
  Token provenance is human/assisted/generated, weighted 0/.5/1 for AI fraction;
  humanization is a separate transformation flag. Mixed targets use more than
  15% non-dominant known characters, with this approximation disclosed.
  An isolated probe loss must leave backbone gradients absent or exactly zero,
  while producing finite nonzero probe gradients.
- R11: Pooling excludes padding and special tokens. Decoder windows use Repeat2
  and supervise only the second copy. Decoder pooling selects the final valid
  supervised content position under either padding side. Overlap averaging is
  normalized and gives each covered boundary character positive weight.
- R12: Actor SFT targets must be recoverable from the supplied source or explicit
  facts. DPO candidates share the same instruction and required facts; a critic
  score alone cannot determine the preference. Reject truncation that drops
  required source content or a supervised target.
  Actor records retain their split and full provenance. Every trainer independently
  enforces train-split, configured lane, benchmark exclusion, license admission,
  and explicit smoke mode for records marked `fixture=True`.
- R13: GRPO receives one scalar per completion. Freeze and evaluate all reward
  models. Reject empty, malformed, severely repeated, or incomplete rewrites.
  A hard fidelity failure overrides every style bonus. Log each reward component.
  Clip admitted rewards to `[-1,1]`, retain the unclipped value, and require a
  finite failure reward below -1 (default -2), so invalid output is always worse.
- R14: The style component is `1 - max(window_expected_ai_fraction)`, where the
  expectation uses the 15 bucket centers. This is not a calibrated document
  authorship probability. Fidelity uses aligned chunks and explicit facts; a
  single truncated embedding cannot verify a long source.
  The scalar reward also subtracts `.25 * humanizer_probability` and
  `.05 * max(0, mean_nll - 5.0)` by default, subject to the hard fidelity gate.
- R15: Mining selects errors from the mining pool only. Retraining on admitted
  mined records starts from the specified initial backbone revision and fresh
  heads/optimizer. Mining never consumes calibration or final-test examples.

## Acceptance and larger runs

- R16: Automated checks cover provenance, split isolation, masked/Unicode span
  mapping, both padding sides, Repeat2, overlap normalization, gradient isolation,
  checkpoint reload, all trainer steps, and reward failures for empty/repeated/
  noisy/contradictory/incomplete output. The CLI produces JSON plus HTML heatmaps
  with escaped source text.
- R17: A pretrained pilot trains and evaluates the critic before using it as an
  actor reward. Compare untouched actor, SFT, SFT+DPO, and SFT+DPO+GRPO with the
  same held-out prompts, independent detector results, and blinded fidelity and
  writing judgments. Report unavailable checks as unavailable.
- R18: Fit calibration and thresholds on calibration/validation data only, then
  freeze them. Evaluate binary modes by label name, the three-class task,
  per-class F1, confusion matrices, FPR/FNR, fraction MAE/rank correlation, span
  localization, and calibration. Break out length, register, and source family.
  A 200-record smoke does not estimate a one-in-ten-thousand false-positive rate.
- R19: Realistic G=6 profiling includes the actor, critic, chunked semantic model,
  and reference LM, realistic completion lengths, cold/warm latency, and peak
  device memory. The tiny G=6 run does not satisfy this requirement.
- R20: The existing 2,072.97 Colab compute units are authorized for this project.
  Use per-task ceilings and measured rates, persist recoverable outputs, and stop
  allocated runtimes after retrieval or failure. No new unit purchase, paid API
  use, or publication is authorized. The 100k mining run follows the smoke and
  pretrained pilot; it is a separate execution milestone.
