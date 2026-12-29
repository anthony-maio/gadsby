# Editor v0.3 requirements

November 13, 2026. This protocol prepares expanded natural inverse pairs and
constructed inputs for one local Qwen3-1.7B SFT candidate. It does not admit
data, qualify a verifier, or report a completed training run. The pilot-only
route did not produce 16 quality pairs. We need a larger source pool and better
inputs without losing the factual checks that made the earlier result useful.

## R1. What this version changes

This version replaces the pilot-only micro restriction in v0.1 R2/R4 and v0.2
R4. An expanded or constructed-input micro may use frozen upstream training
groups. It replaces the natural-only admission representation with the two
explicit kinds in `architecture.md`. Targets remain exact upstream human
passages; target repair, identity copies, and mechanical controls cannot count
as useful editing pairs. The bounded selection rules in
`../../docs/inverse-data-strategy-v02.md` become operational here. Its references
to a future expanded-data v0.2 protocol are implemented by this v0.3 revision.

V0.1 R3/R5/R6 and v0.2's fresh controlled qualification requirements remain in
force except where this document explicitly states otherwise. The v0.2
local-only experiment remains a completed development route, not a ban on a
separately frozen cloud verifier experiment. Qwen3-14B development is pending
and has no qualification status. Do not port a guessed verifier behavior into
production while the selected experiment is still unsettled.

Keep the actor at `Qwen/Qwen3-1.7B`, revision
`70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, rank-32 all-linear LoRA, alpha 64,
dropout 0, using `actor.train.train_sft`. No DPO, GRPO, critic retraining, larger
local actor, new corpus, or paid external API belongs to this candidate.

## R2. Preparation is available; admission is conditional

Inventory, source expansion, role reservation, review queues, target review,
claim ledgers, and bounded input construction may proceed before qualification.
Their outputs are candidates with `admission_status=not_evaluated`; this state
cannot be passed to training as permission. Analytical review may approve
research quality judgments, with its reviewer kind stated accurately.

| State | Evidence needed | What it permits |
| --- | --- | --- |
| `prepared` | Frozen provenance, roles, queues, and review artifacts | Further preparation and independent review |
| `screened_micro` | Frozen controlled calibration/development and fresh controlled heldout pass, production parity, exact pair screen and independent quality review | One micro with at least 16 useful groups, one pair/group, at most 20 updates |
| `qualified_research` | Controlled qualification plus independent natural calibration and heldout panels passing v0.1 R3 | Substantive assembly and, after R6, candidate SFT |
| `fail` | Missing or failed qualification, integrity, or admission evidence | Preserve reasons; no training through this route |

`prepared` is a preparation state, not a fidelity qualification tier. No review,
generation success, or supply of clean targets overrides a failed screen.
Passing the micro establishes engineering behavior only. Human writing review
is not required for that engineering result or for a labeled research candidate.

## R3. Source, roles, and targets

Use the already downloaded upstream EditLens train pool; verify the reported
59,991 rows, pinned revision, schema, and file SHA256. Invoke
`data_pipeline.expansion.expand_editlens_rows` with the complete pool and all
1,331 frozen pilot records, preserving all 500 groups and complete frozen
records. Use seed 17, 50-160 word bounds, and at most 1,200 new groups. Keep
full-pool aliases, including rejected-row aliases. Conflicting frozen bindings
are errors; do not relabel or quietly discard old groups.

Freeze the expansion manifest and a versioned role reservation before quality
selection. Training uses only `train`. Natural fidelity calibration uses new,
nonpilot `calibration` groups; natural fidelity heldout uses a frozen subset of
new, nonpilot `validation` groups. Exclude all 500 pilot groups from both natural
qualification panels and exclude any group already used to choose verifier
behavior. Reserve those validation qualification groups from development;
only a disjoint remainder may support development diagnostics. Reserve `test`
entirely for editor evaluation. Preserve `mining` without repurposing it and
retain original split names. The reservation records prior exposure; a split
name alone does not establish independence. The controlled panels have their
independent group inventory. Check all group IDs, source hashes, aliases, exact
texts, and documented near-duplicate exclusions across roles. An insufficient
role pool is a recorded shortage, not permission to move groups.

An authenticated human-reference index comes from the complete pinned upstream
train file, including references excluded from actor length selection. Each
target must match a `human_written.text` byte for byte, share its source group,
and retain its upstream row ID, source identity, source hash, and terms. No
normalization or target repair is allowed. The label establishes upstream
provenance, not independent human authorship, writing quality, or external truth.
Inputs and targets each have 50-160 whitespace-delimited words. Existing actor
and frozen verifier token limits also apply without truncation.

## R4. Bounded review and construction

Freeze queues before scores. Use deterministic source-stratified round-robin
selection, stable lexical group/row ordering within available strata, and a
recorded exhaustion rule, retaining `expanded_review_queue_v03_1`. Review input
need and target quality separately before paired
judgments where practical; hide upstream authorship labels during quality
review. Freeze these judgments before fidelity scores. Record deviations from
blinding, exact text hashes, reviewer kind, reasons, uncertainties, and revisions.

| Work | Ceiling and continuation rule |
| --- | --- |
| Pilot completion | Existing 27 reviews and three focused rechecks are retained; no replacement pool disguised as pilot success |
| Expanded natural first variants | 300 groups in batches of 100; up to 300 more only when the most recent 100 yields at least 20 quality-approved, screen-passing groups |
| Further natural variants | At most one further variant per approved natural group; at most 200 extra reviews |
| Target-only review | At most 400 passages in batches of 100; stop at 120 approved target groups or exhaustion |
| Construction | At most two attempts per approved target, at most 240 total; count failed/malformed attempts, no automatic retry allowance |
| Mechanical controls | At most 16, reported separately and excluded from useful-pair and group minima |
| Final audit | 30 admitted pairs, selected before inspection across the actual source/construction mix |

Before qualification, natural extension yield remains unknown: review may
continue through the initial 300, while construction preparation proceeds.
Do not call an unqualified screen pass a faithful pair to unlock the extension.
Stop each queue when its objective is met or its ceiling is reached. Preserve
actual work counts and elapsed time after every batch, including reused review
artifacts, so a revision cannot reset the allowance.

Approve a target only when it is clear, coherent, and natural for its register,
without visible accidental spelling, encoding, grammar, or attribution defects.
Intentional colloquial language and fragments can be sound writing. Name a
concrete editing problem in the input. Paired review must find improvement of
that problem and preservation of every substantive claim, relationship, and
qualification. Uncertainty excludes the pair from this first dataset. More
personal wording or an upstream human label cannot substitute for improvement.

Construction starts with the approved exact target and a frozen claim ledger.
The ledger records actors, actions, objects, quantities, units, dates, negation,
modality, attribution, chronology, and quotations where present. A bounded
teacher may introduce one or two named problems such as repetitive explanation,
needless abstraction, awkward ordering, or generic transitions. Preserve all
claims, including implication, causal direction, reference resolution, and
meaningful emphasis. The independent reviewer compares the complete texts;
an empty or incomplete ledger never disables preservation checking. The
teacher's self-assessment is not paired review or fidelity evidence.

Record teacher revision, prompt and generation settings, attempt ID, supported
seed or explicit unsupported-seed reason, original target provenance, ledger,
and exact input hash. These inputs use `constructed_input_v3`, never natural
`ai_edited` provenance. Preserve noncommercial source terms on derived data and
checkpoints. The teacher model's license does not replace the source license.

## R5. Qualification and independence

Retain the failed historical screen and the consumed V2 panel as development
evidence. The fresh reviewed controlled panel has 100 pairs from 20 groups and
SHA256 `74816ac0bb0f23bbb8ee31f587474ee7241bcb66b33d32e2e9c73a9700eef766`.
It is unscored at this protocol's preparation. Implementers must not inspect
its text to choose policies. Independent review and hash binding precede its
one exclusive attempt; reserve the attempt before model loading. A failed or
interrupted attempt remains recorded. Any technical recovery requires a written
decision and cannot be presented as an untouched panel after predictions exist.

Freeze the selected verifier, tokenizer, prompt/parser if applicable, baseline
NLI composition, unsupported behavior, limits, thresholds, software, and
development reports before heldout inference. A cloud verifier must first pass
the unchanged development regressions and controlled acceptance requirements.
The v0.2 fresh inventory requires at least 32/40 faithful passes, at most 3/60
harmful passes overall, and `10 * accepted_bad <= family_count` in every family.
It permits at most one of 12 relation negatives and zero in every other family.
Abstentions remain in denominators and count as failures on faithful examples.

Substantive admission additionally requires natural calibration and natural
heldout panels, each with at least 20 independently inspected natural candidates
and at least five preserved and five changed labels. Unresolved labels remain
reported outside scored ground truth. Labels freeze before predictions; no
teacher-generated corruption replaces these natural panels. Require zero
observed harmful acceptance and at least 80% faithful acceptance on each.
Report confusion counts, abstentions, Wilson 95% and source-group bootstrap
intervals. These small panels do not establish population safety guarantees.

## R6. One candidate and its evaluation

The micro requires at least 16 admitted useful pairs from distinct training
groups, with every pair independently inspected and screened. It may combine
natural and constructed inputs and needs no arbitrary minimum natural share.
Freeze one pair/group, settings, finite time cap, and at most 20 updates. Record
loss, finite/nonzero gradients, changed adapter parameters, memory, elapsed
time, and verified checkpoint reload. Continue toward the substantive candidate
only after the remaining data and qualification requirements pass.

Substantive SFT requires `qualified_research`, at least 200 useful pairs from
100 groups, at most four pairs/group, and the fixed 30-pair audit with no
unresolved factual change or target defect. Seek 40 natural pairs from 40 groups
and three available source/register strata. These are composition targets,
not reasons to admit weak examples or veto otherwise useful research. A shortfall
requires an explicit construction-heavy designation and exact mix/coverage
report. Insufficient total pairs/groups stops training. A failed audit pauses
assembly for correction and a recorded new audit; do not replace individual
failed audit rows until a clean sample appears.

Freeze at least 120 evaluation prompts from 40 heldout groups before substantive
training: 40 natural edited inputs, 40 already-human controls, and 40
fact-bearing challenges, with at least three available strata. Keep unchanged
input and untouched base as baselines. Input-only editing-need labels freeze
before output review. No training selection or checkpoint selection uses this
panel. Preserve natural evaluation even for a construction-heavy candidate.

Start substantive SFT from the untouched pinned Qwen3-1.7B base with a fresh
LoRA adapter and fresh optimizer state. The micro is a separate engineering
artifact; its adapter, merged weights, optimizer, and scheduler state cannot
initialize the candidate. Bind the actual base weight files and initialization
receipt in the run manifest; pinned origin metadata alone is insufficient.
Freeze one candidate's optimizer settings and update count, capped by 500
optimizer updates and three data passes, whichever comes first. These counts
start at the candidate's fresh initialization. Use the final completed
checkpoint, not the best heldout checkpoint. A technical recovery
is recorded as such. Candidate evaluation follows v0.1 R5 and its architecture:
same plain prompt/tokenizer, greedy decoding, 384 completion-token budget,
all attempts retained, factual/anchor/copy/edit/latency/memory diagnostics,
source-group intervals, and blinded candidate/input and candidate/base packets.

Automatic continuation requires at least 90% candidate fidelity acceptance,
at most five percentage points below base, and an upper 95% group-bootstrap
bound of at most ten points for excess failures. Require zero supported
numeric/date mismatches, zero challenge rejections or unsupported results,
and no empty or token-budget-exhausted output. Failure rejects continuation;
passing permits further research, not a better-writing claim. Only completed
independent human judgments support the latter: primary candidate/input paired
win rate, ties one-half, lower 95% group-bootstrap bound above 0.5, with no
observed increase in factual errors against unchanged input.

## R7. Resources and result

Use the existing 250-unit cycle allowance: 25 data/fidelity, 200 SFT, 25
evaluation. Cloud construction and verifier work share the data allowance.
The 2,072.97-unit project authorization is historical authorization, not a
current balance. Freeze measured rate, finite time/attempt/spend caps, output
recovery, and runtime release before each launch. A phase reallocation needs
written rationale and updated accounting within existing authorization; it
does not create a new user-permission gate. No launch follows from these files.

Retain exact stopping causes: failed fidelity, insufficient quality targets,
insufficient useful pairs/groups, work ceiling, phase allowance, or technical
failure. Use v0.1 outcome statuses and distinguish `candidate_ready_for_review`
from `candidate_supported_by_review`. Preparation complete does not mean editor
complete. Record evidence and pending work in checkpoint and learning notes;
no qualification, training, or human-review success is asserted by this spec.
