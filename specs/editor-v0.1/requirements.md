# Editor v0.1 requirements

This milestone qualifies real inverse-edit data, trains a bounded Qwen3-1.7B
SFT candidate, and compares it with the untouched base. A candidate can fail.
The deliverable is the checkpoint and the evidence for its disposition, or a
specific gate failure explaining why training could not proceed. Better writing
is a research result to measure, not an acceptance criterion to manufacture.

The starting evidence is in `docs/milestone-2026-11-13.md`: the engineering
system passes 296 tests, the edited-span validation result misses its majority
baseline, and BGE similarity accepted changed numbers and negation. This
milestone therefore edits whole short passages without critic span guidance.

## R1. Scope and resources

- Use the existing TRL SFT path and pinned Qwen3-1.7B with rank-32 all-linear
  LoRA. No DPO, GRPO, critic retraining, larger local actor, or new framework.
- Start with English passages whose input and target each contain 50-160
  whitespace-delimited words. Token limits apply separately and take precedence.
  Reject overlength examples explicitly; do not truncate factual evidence.
- Use at most 250 units for this cycle: 25 for data/fidelity, 200 for SFT, and
  25 for evaluation, inside the existing phase allocations. The canonical
  balance and reallocation record remain `docs/roadmap-budget.md`.
- Cloud runs need finite step/time limits, a measured accelerator/rate/balance,
  recoverable outputs, verified downloads, and runtime release. No purchases,
  publication, or paid external APIs. Preserve the research lane and source terms.

## R2. Source and split admission

Use only the upstream EditLens training corpus. Keep every assignment in the
frozen 500-group pilot, including source-hash aliases. The first micro run may
use only its existing 801 training records. Expansion can use the locally
available upstream pool after a separate frozen split manifest exists. A new
alias bridge joining conflicting old splits is an error, never a reason to
reshuffle or relabel old groups. External benchmark/test files remain untouched.

An inverse pair is `input = ai_edited.text`, `target = source_text`. The target
must match an upstream `human_written.text` byte for byte, and its UTF-8 SHA256
must match the source hash and an authenticated human-reference index entry.
Both records must share the admitted source group. An upstream human label is
provenance, not independent proof of quality. Preserve its exact origin.

Reject generated-only rows, missing/ambiguous references, byte-identical or
whitespace/case-only pairs, fixtures outside smoke mode, unsupported lengths,
cross-split aliases, unpermitted sources, and failed or missing fidelity evidence.
Identity examples may be reported as controls; they cannot inflate inverse-pair
counts or stand in for rejected pairs. Admission never creates preferences.

## R3. Fidelity qualification

The first implementation combines high-precision numeric/date anchors with
frozen bidirectional NLI. NLI screens names, negation/scope, and other claims;
name/negation token extraction is diagnostic by default because equivalent
phrasing can change those tokens. Both entailment directions must pass; either
contradiction direction can reject. These are fallible checks whose coverage
must be measured. BGE and the critic cannot override a rejection.

Before scoring heldout pairs, freeze the NLI model revision, verified label
mapping, tokenizer revision, maximum joint length, anchor-policy version, and
thresholds chosen using calibration only. The verified model candidates and
their different label orders are in `audit/fidelity-model-candidates.json`.
Use one model for the first run. Model comparison uses calibration only.

The calibration and fidelity-heldout panels each need at least 40 positives,
60 negatives, and 20 independent source groups. They are group-disjoint from
each other, SFT data, and the final editor test. Per panel, the predeclared
negative counts are 12 number changes, eight entity/name changes, eight negation
changes, eight omissions, eight additions, eight relation/direction changes,
four date changes, and four unit changes. Positives include substantial
paraphrases, sentence reordering,
active/passive changes, preserved negation, and harmless punctuation/formatting;
at least half are nontrivial nonidentity edits. Report identity controls apart.

For substantive data qualification, add a separate panel of at least 20
independently inspected, naturally occurring EditLens candidates per role, with
at least five preserved and five changed-meaning labels. Record label evidence
and reviewer kind. Analytical inspection is permitted and must be described accurately;
human review is not implied. If a label is uncertain, exclude it from scored
ground truth and report it as unresolved. Model scores cannot supply their own
labels. Freeze natural-panel labels before observing that panel's predictions.

The predeclared screening gate requires, on both calibration and heldout:

- Harmful-pair false acceptance at most 5% overall and at most 10% per negative
  family, with valid-paraphrase acceptance at least 80%.
- For substantive qualification, zero observed harmful acceptance in each
  natural panel and at least 80% acceptance of its positive cases. Report
  denominators and uncertainty; this small sample does not establish a 5%
  population false-acceptance rate.
- No accepted historical number/negation regression; no unsupported, overlength,
  empty, nonfinite, or malformed inference result treated as a pass.

Report confusion counts, abstention/unsupported counts, Wilson 95% intervals,
and source-group bootstrap intervals. These are empirical screening criteria,
not population guarantees. Passing only the controlled suite grants
`screened_micro` status for the bounded research micro; it does not establish
accuracy on natural edits. Passing the natural panels additionally grants
`qualified_research`. Human annotation is not required to run the micro, and
human writing review remains a separate later decision. If no configuration
passes the controlled gate, stop admission and record the failure.
Revising the gate requires a new version and a fresh heldout panel.

## R4. Evidence-bound SFT admission

Every admitted pair needs separately saved evidence tied to the exact input,
target, upstream revision, human-reference index, split manifest, policy, model,
thresholds, and qualification report. Training verifies those artifacts against
hashes supplied in its trusted configuration. A row's `accepted: true` flag or
its own substitute target is insufficient. Direct `train_sft` calls enforce the
same admission rule. No empty required-fact list can disable fidelity checks.

Select at most one edited variant per source group for the micro run. A minimum
of 16 admissible groups supports a bounded 20-update micro run. This tests loss,
gradients, checkpoint recovery, memory, and pipeline behavior; it establishes no
writing improvement. If fewer groups qualify, report insufficient data. Natural
panels, corpus expansion, and the full editor test need not precede this micro.
Any micro diagnostics use existing validation inputs and are labeled as such.

Before a substantive candidate run, require `qualified_research` status and
at least 200 admitted pairs from 100 source groups, at most four variants per
group, and an inspected sample of
30 admitted pairs with no unresolved factual change. Record input and human
reference writing quality separately from factual equivalence; a human-source
label alone does not establish a better target. Record selection before
training. An insufficient yield may trigger bounded expansion of the upstream
train pool, preserving frozen assignments. It cannot lower the fidelity bar.

Train one declared candidate for at most 500 optimizer updates and three passes
over admitted examples, using whichever bound is reached first. Freeze the
exact update count, optimizer settings, prompt, tokenizer, and generation policy
before starting. The final completed checkpoint is the candidate; do not pick
checkpoints using the test set. A technical recovery rerun must be recorded.

## R5. Base-versus-candidate evaluation

Freeze at least 120 prompts from at least 40 heldout source groups before
substantive candidate training: 40 natural edited inputs, 40 already-human
writing controls, and 40
fact-bearing challenge inputs. Keep whole source groups together. Include at
least three available source/register strata and report their counts; do not
invent unavailable genres or unseen-generator results. Report generator-family
overlap and any genuinely unseen family separately.

Generate once per model with the same pinned tokenizer, prompt, greedy decoding,
token budget, and input order. Use the untouched base and the final adapter,
and include unchanged input as a third baseline; save raw outputs before
scoring. Measure factual rejection/unsupported rates, anchor changes, copying,
normalized edit distance, length ratio, repetition,
empty/unfinished output, latency, and peak memory. Reference overlap and critic
scores are diagnostics, not writing-quality judgments. Score all attempts;
failed generations cannot disappear from the denominator.

Automatic continuation requires at least 90% candidate fidelity acceptance,
no more than a five-percentage-point loss against base, and a source-group
bootstrap upper 95% bound of at most ten points for excess candidate failures.
Require zero supported numeric/date anchor mismatches and zero frozen-gate
rejections or unsupported results in the challenge family, plus no empty or
token-budget-exhausted output. These observations are not counts of actual
factual errors; those require independent judgments. Name/negation diagnostics
alone cannot establish a violation. Copy rates are diagnostic; they are not
a veto without independently established need for editing. Human controls need
no changes when already good;
copying those inputs is an appropriate outcome. Report family breakdowns even
when aggregates pass. These thresholds authorize further restricted research,
not a better-writing claim. Failing them rejects the candidate for continuation
under this protocol.

Create blinded A/B packets with independently randomized output order and a
separate hidden key. The primary writing endpoint is candidate versus unchanged
input on an independently labeled needs-editing subset. Freeze input-only
need-for-editing labels before reviewers see outputs; if those labels are
missing, the endpoint remains pending. Candidate versus base is secondary.
Reviewers score fact preservation, clarity, specificity, and overall preference,
with ties and no-improvement allowed. Keep source/reference quality distinct
from output quality and report already-good human controls separately.

Human review may remain explicitly pending. Only completed human judgments can
support a writing-improvement claim: require primary paired win rate (ties
count one-half) with a source-group bootstrap lower 95% bound above 0.5, and no
observed increase in factual errors against unchanged input. Save judgments,
disagreements, and the secondary base comparison. A base-model win alone cannot
show that editing improves the input.

## R6. Outcome and evidence

The final manifest records `data_gate_failed`, `insufficient_data`,
`training_failed`, `candidate_rejected`, `candidate_ready_for_review`, or
`candidate_supported_by_review`, with reasons and pending work. A saved adapter
alone is not completion. A negative result is a valid research outcome when
the attempted stages, stopping gate, spending, artifacts, and limits are clear.
All reports retain raw counts, hashes, source terms, and unrun stages.
