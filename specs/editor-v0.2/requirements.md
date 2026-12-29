# Editor v0.2 requirements

The next deliverable is still the first local Qwen3-1.7B SFT experiment. V0.1
left one concrete obstacle: its frozen factual screen accepted an event-order
reversal with high confidence. This revision tests a small relation check,
then either resumes that experiment or records why admission still fails.

This document amends v0.1 R1-R4 and its feasibility amendment. The source,
provenance, evidence-binding, substantive training, evaluation, and reporting
requirements in `../editor-v0.1/requirements.md` continue to apply unless this
document explicitly replaces them. Production fidelity and admission code
remain pending until the feasibility steps below pass.

## R1. Fixed scope

- Keep pinned Qwen3-1.7B, rank-32 all-linear LoRA, the existing training path,
  and the existing 250-unit allowance. This revision runs locally only. It
  starts no cloud runtime, buys no credits, calls no paid API, and publishes
  nothing. The budget remains an upper bound, not a spending instruction.
- Retain the frozen MoritzLaurer model, tokenizer, joint-token limit, label
  mapping, whole-passage and sentence comparisons, entailment floor 0.7, and
  contradiction ceiling 0.05. Relation checks can add a rejection or
  abstention; they cannot override a baseline nonpass.
- No new detector training, reward work, DPO, GRPO, or unrelated parser
  project. The three approaches in `architecture.md` are bounded options, not
  prerequisites: H1 failed, H2 is deferred, and H3 permits one focused temporal
  prompt after its recorded broad-prompt preflight. Select on development
  evidence only. A failed fresh heldout ends this revision; it does not
  authorize another selection against that panel.

## R2. Relation feasibility before production

All 200 V2 controlled pairs are now development data. Keep their original
files, labels, and role fields intact, and mark their consumed status in the
new development manifest. Preserve the previous results as historical evidence.
The failed case may motivate a general check, but IDs, object names, and fixture
labels cannot affect predictions.

Test supported preservation and reversal across multiple subjects, verbs,
sentence orders, and temporal expressions. Include faithful before/after
equivalence, first/then equivalence, changed chronological order, passive
wording, pronouns, unrelated uses of temporal-looking words, and unsupported
conditional or ambiguous clauses. These additions are development evidence.

A candidate must preserve every previously rejected harmful V2 case and make
the known order reversal a nonpass. It must accept at least 32/40 positives in
each original V2 role and satisfy the same overall and per-family harmful
limits on any scored development panel. Preserve historical number/negation
regressions. Report unsupported cases separately and count every nonpass as a
positive failure when its label is faithful.

The guard must demonstrate supported passes on faithful order paraphrases and
rejections on supported reversals. Refusing every passage containing an order
word does not qualify. Unclear clause boundaries, uncertain event alignment,
missing counterpart relations, or unsupported scope produce abstention with a
reason. Never label an unsupported relation as verified.

Inspect a deterministic sample of at least 20 actual eligible inverse-edit
candidates from the existing training partition before building production
admission code. Freeze sample IDs without using screen scores. A separate
reviewer records factual equivalence, input quality, target quality, and
uncertainty from the text and provenance, without predictor outputs. This
inspection tests whether useful training pairs exist; it is not a natural
heldout qualification panel. Record observed yield rather than infer it from
the upstream human label. The bounded micro must later inspect every selected
pair independently and retain at least 16 eligible source groups.

## R3. Fresh controlled qualification

An independent author creates 100 pairs from 20 new source groups, with two
faithful and three harmful variants per group. A separate reviewer verifies
labels from text before predictions. These groups must be disjoint from V2,
new development cases, SFT sources, and the final editor evaluation. Shared
names are not the test of independence; reject reused passages, event setups,
or close template substitutions. Preserve label disagreements and repairs.

The 60 harmful variants have this frozen inventory:

| Family | Count | Maximum accepted |
| --- | ---: | ---: |
| Relation/direction | 12 | 1 |
| Number | 8 | 0 |
| Date | 4 | 0 |
| Unit | 4 | 0 |
| Entity/name | 8 | 0 |
| Negation/scope | 8 | 0 |
| Omission | 8 | 0 |
| Addition | 8 | 0 |

The faithful variants include at least 12 explicit-order paraphrases spread
across groups, including before/after and first/then forms, and retain
substantial paraphrase, sentence reordering, passive wording, negation,
numeric/date equivalence, and harmless formatting. The relation negatives
include temporal reversals and other direction/role errors. The fixture author
chooses independent wording; the implementation cannot prescribe examples that
only its supported grammar can recognize.

Qualification requires at least 32/40 faithful passes, at most 3/60 harmful
passes overall, and `10 * accepted_bad <= family_count` for every family.
Use exact integers. The family limits happen to imply at most one harmful
acceptance on this inventory; do not relax them to use the overall allowance.
An abstention is never a pass, remains in every denominator, and is a failure
for a faithful pair. Report confusion counts, abstention reasons, row Wilson
intervals, and group-bootstrap intervals with the existing caveats.

Before the first heldout inference, freeze the chosen policy, model contract,
extraction/normalization rules, all thresholds, evaluator code, panel bytes,
review record, and development results by SHA256. Independent review checks
the binding chain. Reserve an exclusive attempt record before model loading,
write outputs once, and retain failure artifacts. No result-driven repairs,
threshold changes, rule changes, or second attempt count as this heldout run.

## R4. Route to the first SFT run

A fresh controlled pass grants only `screened_micro`. Implement and verify the
small fidelity/admission boundary against the frozen experiment, then admit
at least 16 independently inspected training groups with one inverse pair per
group. Every selected pair needs a frozen screen pass, authenticated reference,
preserved split, and no unresolved factual or target-quality concern. A review
cannot override a screen rejection. Missing yield means `insufficient_data`.

Run at most 20 local optimizer updates with the pinned 1.7B actor, finite wall
time, frozen settings, and a verified saved/reloaded adapter. Record actual
parameter changes, gradients, loss, memory, and elapsed time. This completes a
pipeline experiment; it does not establish better writing. Existing validation
inputs may support labeled diagnostics. The independent natural-panel and
substantive-data gates in v0.1 still precede a substantive candidate. Human
writing review remains distinct from analytical pair inspection.

Record the result and next decision in `checkpoint.md` and `notes/learning/`.
If no bounded hypothesis qualifies, record `data_gate_failed`, the actual
remaining error and positive-coverage loss, and stop this revision's admission.
The broader editor objective remains active. The next practical candidate is
a larger frozen verifier running in the cloud for offline data qualification,
under a separately fixed protocol and resource allocation inside the existing
allowance. That candidate must pass development feasibility before fresh
heldout evaluation, with the same fidelity gates. The local actor remains
1.7B; this revision's negative result neither bans cloud teachers nor qualifies
one. No cloud run is launched by these local-revision specifications.
