# Editor v0.2 tasks

This revision is a bounded attempt to unblock the local 1.7B micro. A failed
qualification is a useful result, but it leaves actor training pending. These
tasks preserve v0.1 artifacts and existing source assignments.

| Task | Scope | Dependency | Exit evidence |
| --- | --- | --- | --- |
| V2-0 | Freeze this protocol and a development manifest | Existing feasibility report | V2 marked consumed; fixed hypotheses, thresholds, gates, resources, and roles |
| V2-1 | Experimental relation probes in `audit/editor-v0.2/` | V2-0 | H1 failure preserved, H2 deferred, broad H3 failure preserved, one focused temporal H3 candidate; useful supported positive coverage; no existing harmful regression |
| V2-2 | Independently inspect 20 actual inverse candidates | V2-0; original train partition | Stable sample IDs, authenticated references, score-blind factual and target-quality judgments, unresolved cases, observed yield |
| V2-3 | Independently author and separately review new heldout | V2-0 | 100 pairs, 20 disjoint groups, 40 faithful, fixed 60-harmful inventory; reviewed labels and hashes |
| V2-4 | Freeze and review selected experiment | V2-1 and V2-3 | Policy/script/model/fixture/review hash chain; exact integer gates; no score exposure to author/reviewer |
| V2-5 | One-shot heldout qualification | V2-4 | Exclusive attempt before model loading; immutable complete report; all rows and abstentions counted |
| V2-6 | Narrow production fidelity/admission implementation | V2-2 and a V2-5 pass | Boundary tests, frozen-behavior parity, authenticated references, split isolation, trusted evidence validation at direct training entry |
| V2-7 | Select and independently inspect micro pairs | V2-6 | At least 16 accepted source groups, one pair/group, no unresolved factual/target concern, frozen selection and training settings |
| V2-8 | Local Qwen3-1.7B micro | V2-7 | At most 20 updates, finite cap, actual adapter changes, loss/gradient/memory receipt, saved and reloaded checkpoint |
| V2-9 | Record outcome and next step | Each completed gate or failure | Checkpoint, learning note, counts, hashes, limits, unrun work, budget/resource record |

Independent authors and reviewers have separate responsibilities. A reviewer
can inspect text and provenance, but not derive ground truth from predictor
outputs. Development implementers do not inspect fresh heldout examples before
the policy freezes. Record reviewer kind accurately; analytical review does
not imply completed human writing judgments. File owners preserve other edits.

## Development tests that matter

Exercise equivalent before/after forms, first/then, initial subordinate
clauses, faithful sentence reordering, supported reversed order, equal nouns
with different actions, unique versus ambiguous event alignment, negated and
conditional scope, repeated events, missing counterpart relations, and words
such as `first` used without a chronological assertion. A positive explicit
order example must actually pass, not merely avoid a hard rejection.

Use new event domains and wording for development variants; preserve the
consumed press case as one regression. Test that fixture metadata cannot
affect predictions. Unit tests should exercise public statuses and reasons,
not mirror a particular regular expression.

Check malformed/empty/overlength input, no truncation, model label ordering,
nonfinite probabilities, missing results, and one-to-one output cardinality.
Verify every family threshold with integer arithmetic, especially one false
acceptance out of eight failing and one out of twelve passing. Verify that
abstaining on a faithful pair lowers faithful acceptance. A label-blind panel
inventory check must fail before any scoring if counts or groups are wrong.

## Stop rules and handoff

H2 implementation is not a prerequisite for H3. Run one focused temporal H3
prompt after the recorded broad-prompt failure. If it fails development, close
this local revision without building a semantic parser or searching more
prompts. Stop this revision after a failed fresh heldout. A reproducible
technical failure retains its reserved
attempt and needs a separately documented recovery decision; do not silently
erase or retry it. Neither failure authorizes threshold relaxation or fixture
repairs based on scores. Production implementation waits for feasibility.

The broader editor objective continues after this bounded negative result.
Prepare a separate fixed experiment for a larger frozen cloud verifier doing
offline data qualification, with explicit resource limits inside the existing
allowance. Establish development feasibility before fresh heldout use, retain
all qualification gates, and keep the trained local actor at 1.7B. This is a
new research approach, not permission to rescore a consumed panel as heldout
or to mark the editor goal complete. No cloud runtime starts under v0.2.

If actual inverse inspection finds too little suitable data, report yield and
`insufficient_data`. Do not substitute identity targets, move validation groups
into training, or lower the positive-acceptance requirement. Bounded corpus
expansion remains subject to v0.1's frozen alias-aware assignment rules and
does not turn failed qualification into permission to train.

After a controlled pass, verify only what the micro needs before proceeding:
focused CPU boundary tests, relevant existing actor/data tests, a smoke that
proves admission and actual trainer behavior, and the integrated suite once.
Then run the admitted local micro. The earlier compatibility update is not
this run's memory or quality evidence. No checkpoint selection uses heldout
scores. Substantive SFT, final paired evaluation, and human review follow the
unchanged later gates; do not describe them as completed by this micro.
