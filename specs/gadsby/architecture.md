# Gadsby architecture and contracts

Top-level Python packages are `data_pipeline`, `critic`, `actor`, and `cli`.
Configuration lives in YAML under `configs`. Paths passed to library functions
accept `str | pathlib.Path`. JSON reports use finite numeric values; missing
measurements are `null` with an explanation, never fabricated zeroes.

## Shared record schema

`data_pipeline.schema` owns JSON-compatible records. Public functions accept
`Mapping[str, Any]` and return fresh `dict` objects unless stated otherwise.
The version-one sample schema is:

```python
sample = {
    "schema_version": 1,
    "id": str, "source_id": str, "group_id": str,
    "split": "train" | "validation" | "calibration" | "mining" | "test",
    "text": str, "reference_text": str | None,
    "spans": [{"start": int, "end": int,
               "label": "human" | "assisted" | "generated" | "unknown",
               "confidence": float, "method": str}],
    "provenance": {
        "source_uri": str, "source_license": str,
        "source_terms": list[str], "owner_permission": str | None,
        "training_allowed": bool, "benchmark_only": bool,
        "lane": "baseline" | "research",
        "source_sha256": str, "crawl_timestamp": str | None,
        "crawl_id": str | None, "generator_family": str | None,
        "transformation_family": str, "synthetic": bool, "fixture": bool,
        "humanizer_applied": bool,
    },
    "required_facts": list[str],
}
```

Spans are ordered, non-overlapping, half-open Python character intervals within
`text`; gaps and `unknown` spans are unsupervised. Confidence is in `[0, 1]`.
The source hash is the UTF-8 SHA256 of the original source passage. IDs are unique.
Each source has one group; each group has one split. Baseline training requires
an explicitly allowed license and `training_allowed=True`, and all training
rejects `benchmark_only=True`. Preserve source license and lane downstream.
Baseline license identifiers are `CC0-1.0`, `public-domain-us`, `Apache-2.0`,
`MIT`, `CC-BY-4.0`, and `owned`; `owned` requires a nonempty `owner_permission`
record of explicit permission. Research additionally admits `CC-BY-NC-SA-4.0`
only in the research lane. Empty or `All Rights Reserved` licenses are rejected.
Record borrowed-source terms separately in `source_terms`; they do not disappear
when a transformation is generated. `synthetic` marks generated content, while
`fixture` marks artificial engineering-test data. Real synthetic training records
are permitted under the ordinary provenance/license rules. Only `fixture=True`
requires explicit smoke mode. The 200-record smoke sets `fixture=True`.
`assert_split_isolation` also rejects identical `source_sha256` values assigned
to different groups or splits, even when their source IDs differ. Normal training
accepts only `split="train"`. Future mined-data admission requires an audited
operation retaining `original_split`; silently relabeling mining data is invalid.
That admission API is deferred to the mining/retraining stage.

Token IDs are `human=0`, `assisted=1`, `generated=2`; `-100` means ignore.
The document humanizer IDs are `human=0`, `generated=1`, `humanized=2`, `mixed=3`.
Humanized is a transformation status, never a token provenance class.
Eligible known characters belong to non-unknown spans with confidence >= .5.
Token and scalar supervision use this same eligibility rule. Samples with no
eligible known characters have all targets ignored. Otherwise the humanizer target
is 2 when `provenance.humanizer_applied=True`, 0 for entirely human text, 1 for
entirely generated text, and 3 for any assisted content or provenance mixture.
The mixed target is 1 when more than 15% of known characters belong to classes
other than the dominant class, otherwise 0. This is an explicit character-count
approximation, not a claim to reproduce a token-based reference threshold.
The AI fraction is `(0.5 * assisted_chars + generated_chars) / known_chars`.
The 15 centers are `i / 14`, for `i=0..14`; the
target bucket is `min(14, floor(fraction * 14 + 0.5))`.

```python
# data_pipeline/schema.py
validate_sample(sample: Mapping[str, Any]) -> None
validate_training_sample(sample: Mapping[str, Any], *, lane: str) -> None
assert_split_isolation(samples: Sequence[Mapping[str, Any]]) -> None
read_jsonl(path: PathLike) -> list[dict]
write_jsonl(samples: Sequence[Mapping[str, Any]], path: PathLike) -> None

# data_pipeline/prepare.py
assign_splits(samples: Sequence[Mapping[str, Any]], *, seed: int = 17,
              ratios: Mapping[str, float] | None = None) -> list[dict]
derive_targets(sample: Mapping[str, Any]) -> dict

# data_pipeline/fixtures.py
make_smoke_samples(n: int = 200, *, seed: int = 17) -> list[dict]

# data_pipeline/mining.py
mine_false_positives(samples: Sequence[Mapping[str, Any]],
                     scores: Mapping[str, float], *, threshold: float = 0.5,
                     limit: int = 100) -> list[dict]
```

Validation raises `ValueError` with the record ID and reason. `assign_splits`
uses deterministic seeded group shuffling and largest-remainder allocation;
default ratios are train .60, validation .10, calibration .10, mining .10,
test .10. It rejects conflicting source/group relationships. Assign originals
before transformation and inherit their splits. `derive_targets` returns
`ai_fraction`, `segment_label`, `mixed_label`, and `humanizer_label`; unknown-only
fractions are `None`. The 200-record fixture contains 40 independent source
groups with five controlled variants each, yielding 120/20/20/20/20 records.
It includes Unicode, human rewrites, controlled splices, and ambiguous spans.
Mining accepts only `mining` split records with known all-human labels, rejects
out-of-range/nonfinite scores, sorts by descending score then ID, and returns
copies with `mining_score`. Admission for retraining is a separate reviewed step.

## Critic contracts

`critic.windows.Window` is a dataclass with `sample_id: str`, `input_ids:
list[int]`, `attention_mask: list[int]`, `offsets: list[tuple[int,int]]`,
`special_tokens_mask: list[int]`, `supervision_mask: list[bool]`, `token_labels:
list[int]`, and scalar `segment_label`, `mixed_label`, `humanizer_label` integers.
Offsets always address the original text, including the second Repeat2 copy.
Special tokens and padding use `(0, 0)` and are not supervised.

```python
# critic/windows.py
make_windows(sample: Mapping[str, Any], tokenizer, *, window_size: int = 128,
             stride: int = 64, repeat2: bool = False) -> list[Window]
collate_windows(windows: Sequence[Window], pad_token_id: int, *,
                padding_side: str = "right") -> dict[str, torch.Tensor]
stitch_probabilities(windows: Sequence[Window],
                     token_probabilities: Sequence[torch.Tensor],
                     text_length: int) -> tuple[torch.Tensor, torch.Tensor]

# critic/model.py
class GadsbyCritic(torch.nn.Module):
    def __init__(self, backbone, hidden_size: int, pooling: str = "mean"): ...
    def forward(self, input_ids, attention_mask, special_tokens_mask=None,
                supervision_mask=None) -> dict[str, torch.Tensor]: ...

critic_loss(outputs: Mapping[str, torch.Tensor], token_labels,
            segment_labels, mixed_labels, humanizer_labels,
            weights: Mapping[str, float] | None = None) -> dict[str, torch.Tensor]

# critic/train.py
train_critic(model: GadsbyCritic, tokenizer, samples: Sequence[Mapping[str, Any]],
             config: Mapping[str, Any], output_dir: PathLike) -> dict
load_critic(checkpoint_dir: PathLike, *, device: str = "cpu") -> tuple

# critic/inference.py
predict_text(model: GadsbyCritic, tokenizer, text: str, *, window_size: int = 128,
             stride: int = 64, repeat2: bool = False, device: str = "cpu") -> dict
```

`window_size` includes tokenizer special tokens in one copy; `stride` is the
source-content advance, in tokens, and must be positive and no greater than
content capacity. Tokenize once without truncation, retain fast-tokenizer
offsets, then make overlapping windows. A token gets a class only when its
entire nonempty offset lies in known spans of one class at confidence >= .5;
cross-class or ambiguous tokens receive `-100`. Window segment/mixed/probe
targets use eligible known source characters covered by that window, counted
once; if none remain, all three scalar labels are `-100`.
For Repeat2 concatenate two identical encoded windows; only second-copy content
positions have `supervision_mask=True`; all first-copy token labels are `-100`.
Decoder position limits must fit both. `supervision_mask` identifies content
positions eligible for representation pooling and prediction, independently of
label validity. An ambiguous or unlabeled content token can have mask `True`
and label `-100`; inference must pool unlabeled text successfully. Ordinary
encoder content positions have mask `True` regardless of label confidence.

Collation returns `input_ids`, `attention_mask`, `special_tokens_mask`,
`supervision_mask`, `token_labels`, `segment_labels`, `mixed_labels`, and
`humanizer_labels`. Padding labels are `-100`. Mean pooling uses attention AND
NOT special AND supervision masks; `last` pooling selects the greatest valid
position, independent of padding side. Empty pooled rows raise `ValueError`.
Forward outputs `token_logits[B,L,3]`, `segment_logits[B,15]`,
`mixed_logits[B,2]`, `humanizer_logits[B,4]`; only the probe reads `pooled.detach()`.
Loss returns scalar tensors named `total`, `token`, `segment`, `mixed`,
`humanizer`. Defaults weight all four equally; an all-ignored head contributes a
finite differentiable zero. Weights are finite and nonnegative.
`train_critic` independently validates every input before trainer construction:
train split, the lane required by `config["lane"]`, training permission, source
license admission, and benchmark exclusion. Records with `provenance.fixture=True` require
`config["mode"] == "smoke"`, as at each actor trainer boundary.

Stitching returns character probabilities `[text_length,3]` and observation
counts `[text_length]`. Average supervised token observations uniformly over
each character, including overlapping windows; ignore the first Repeat2 copy.
Uncovered characters have probability zeros and count zero, never a silently
invented human label. Every non-whitespace content character must be covered
for a successful CLI score. Prediction returns `text`, `spans` (start/end,
label, three probabilities), `window_ai_fractions`, `max_window_ai_fraction`,
`coverage_fraction`, `humanizer_probability`, and
`score_definition="expected_ai_fraction_v1"`. Humanizer probability is the
maximum class-2 softmax probability across windows and is in `[0,1]`.
An empty text is rejected. Probabilities are raw model outputs until a separately
fitted calibrator exists. `load_critic` returns `(model, tokenizer, metadata)`.

## Actor and reward contracts

```python
# actor/data.py
build_actor_records(samples: Sequence[Mapping[str, Any]], *, split: str = "train",
                    lane: str = "baseline") -> dict[str, list[dict]]

# actor/rewards.py
@dataclass
class RewardConfig:
    min_length_ratio: float = 0.6
    max_length_ratio: float = 1.8
    min_fidelity: float = 0.88
    repetition_limit: float = 0.5
    style_weight: float = 1.0
    humanizer_weight: float = 0.25
    nll_weight: float = 0.05
    max_mean_nll: float = 5.0
    failure_reward: float = -2.0

class RewriteReward:
    def __init__(self, critic_fn, fidelity_fn, nll_fn,
                 config: RewardConfig | None = None): ...
    def score(self, sources: Sequence[str], completions: Sequence[str],
              required_facts: Sequence[Sequence[str]] | None = None) -> list[dict]: ...

# actor/train.py
train_sft(model, tokenizer, records: Sequence[Mapping[str, Any]],
          config: Mapping[str, Any], output_dir: PathLike) -> dict
train_dpo(model, tokenizer, records: Sequence[Mapping[str, Any]],
          config: Mapping[str, Any], output_dir: PathLike,
          reference_model=None) -> dict
train_grpo(model, tokenizer, records: Sequence[Mapping[str, Any]],
           reward: RewriteReward, config: Mapping[str, Any],
           output_dir: PathLike) -> dict
```

Actor records share `id`, `prompt`, `source`, `required_facts`, `lane`,
`source_id`, `group_id`, `split`, and the full unmodified `provenance` mapping.
SFT adds `target`; DPO adds `chosen`, `rejected`, `preference_method`;
GRPO needs no target. Builder returns `{"sft": [...], "dpo": [...], "grpo": [...]}`.
Use `reference_text` only when recoverable from `text`; required facts must be
present in every admitted candidate. Smoke preferences use controlled
meaning-preserving repetitions versus clean text and record that rule.
Real preference quality needs independent review. Exclude benchmark records.
Each of `train_sft`, `train_dpo`, and `train_grpo` independently validates every
input before constructing a trainer: `split == "train"`, record and provenance
lanes equal required `config["lane"]`, `benchmark_only == False`,
`training_allowed == True`, and the source license is admitted by the same
lane-specific policy as `validate_training_sample`. Missing or conflicting
metadata raises `ValueError`; callers cannot bypass admission by skipping the
builder. Fixture records (`provenance.fixture == True`) additionally
require explicit `config["mode"] == "smoke"`; normal training defaults to
`mode="train"` and rejects fixtures. `synthetic=True` alone does not restrict
training mode. Preserve admission metadata in run manifests.

Reward callbacks have exact signatures `critic_fn(texts: list[str]) -> list[dict]`
(each contains `window_ai_fractions: list[float]` and
`humanizer_probability: float` in `[0,1]`),
`fidelity_fn(sources: list[str], outputs: list[str]) -> list[float]`, and
`nll_fn(outputs: list[str]) -> list[float]`. Callbacks preserve order. Lengths and
all numeric outputs are checked; failure is explicit rather than a silent zip.
Empty/malformed outputs fail before callbacks. Each scored result contains
`reward`, `unclipped_reward`, `style`, `humanizer_probability`, `fidelity`, `mean_nll`,
`length_ratio`, `repetition`,
`facts_ok`, `hard_fail`, and `reasons: list[str]`. Word-length ratio uses
`str.split()` counts. Repetition is repeated 3-gram occurrences beyond the first
divided by all 3-gram occurrences (zero when fewer than three words). Required
facts use whitespace-normalized casefold substring checks in the smoke only;
this baseline is not semantic verification. Invalid Unicode replacement/control
noise, empty text, length/repetition violations, missing facts, nonfinite metrics,
or fidelity below threshold produce exactly `failure_reward`.
Validate `failure_reward` at construction: it must be finite and strictly below
-1. The default is -2.0. Hard failures bypass accepted-reward clipping and log
`unclipped_reward=None` when the formula was not evaluated.
Reward weights and `max_mean_nll` must be finite and nonnegative. A nonfinite
formula result is a hard failure with `unclipped_reward=None` and a logged reason.

For admitted outputs, `style = 1 - max(window_ai_fractions)` and
`unclipped_reward = style_weight * style - humanizer_weight * humanizer_probability
- nll_weight * max(0, mean_nll - max_mean_nll)`.
An admitted completion receives `reward = min(1, max(-1, unclipped_reward))`.
Log the finite unclipped value as well. Thus every hard failure scores strictly
below every admitted completion, including one with very high finite NLL.
Fraction, humanizer, and fidelity outputs must be in `[0,1]`; NLL must be
nonnegative. Pretrained
fidelity must score aligned chunks inside the semantic model's token limit and
check explicit facts. Each reward model stays frozen in eval/inference mode;
reference NLL averages valid completion token losses only. Log fixture callback
scores as synthetic. GRPO groups contain six completions per prompt and use
sequence-level rewards; this contract does not claim token-level credit.

All training results include `stage`, `steps`, `initial_loss`, `final_loss`,
`finite_gradients`, `parameters_changed`, `checkpoint_dir`, `reloaded`, `seed`,
`data_ids`, and `model_origin` (`random` or pinned pretrained revision).
GRPO adds `group_size`, `completion_count`, `group_reward_std`,
`all_groups_equal`, and separate reward-component logs. Report an all-equal
reward group explicitly. A successful GRPO update check needs at least one
nonconstant reward group and an observed parameter change; finite gradients
alone do not establish that policy learning happened. Controlled smoke reward
fixtures or relaxed smoke-only length settings must be identified in the report,
and reward guard tests still run with the documented default configuration.
Configurations require `max_steps`, `learning_rate`, `max_length`, `seed`,
`device`, `lane`; `mode` defaults to `train`. GRPO also requires
`num_generations`, `max_new_tokens` and compatible
batch/accumulation values. Reject overlength pairs rather than silently
truncating. DPO reference and reward parameters must never be optimized.

## Commands and artifact boundaries

`cli.main.main(argv: Sequence[str] | None = None) -> int` owns argparse routing.
`cli.smoke.run_smoke(config: Mapping[str, Any], output_dir: PathLike) -> dict`
owns orchestration and invokes the public functions above.

```bash
python -m cli.main prepare --config configs/smoke.yaml --output runs/smoke/data.jsonl
python -m cli.main smoke --config configs/smoke.yaml --output runs/smoke
python -m cli.main score --checkpoint runs/smoke/critic --text-file examples/input.txt --output runs/score
python -m cli.main rewrite --checkpoint runs/smoke/grpo --critic runs/smoke/critic --text-file examples/input.txt --output runs/rewrite
python -m cli.main mine --data runs/smoke/data.jsonl --scores runs/smoke/mining-scores.json --output runs/smoke/mined.jsonl
```

The smoke manifest identifies exactly 200 records, split counts, provenance
validation, critic/actor checkpoints, trainer results, reload comparisons, reward
attack results, G=6 timing/memory, and evidence limitations. Score/rewrite write
`result.json` and escaped `heatmap.html`; rewrites include source and output
scores and fidelity results. Model output is untrusted HTML. Training commands
`train-critic`, `train-sft`, `train-dpo`, and `train-grpo` accept `--config`,
`--data`, `--output`, and optional `--checkpoint` for a prior stage.
Baseline artifacts live under `runs/baseline/`, research artifacts under
`runs/research/`; smoke artifacts are synthetic and separately labeled.

Minimum smoke manifest keys are `status` (`"passed"` or `"failed"`),
`sample_count` (integer), `split_counts` (split-to-count mapping), `stages`
(stage-to-result mapping), `gradient_isolation` (result mapping), `reload_checks`
(stage-to-result mapping), `reward_attacks` (list of result mappings),
`grpo_profile` (measurement mapping), and `limitations` (list of strings).
