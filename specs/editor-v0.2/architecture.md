# Editor v0.2 architecture

Keep the current whole-and-sentence NLI screen and add one small relation
guard. The baseline already rejects 59/60 harmful heldout examples. Its missed
order reversal has entailment above 0.97, so moving a threshold is a poor
response to the observed failure. The question is whether isolating the
relation gives the existing model enough signal, or whether explicit order
needs a conservative structural check.

The following are development approaches, not claims that a new guard works.
H1 has failed its preflight. H2 is deferred because semantic event alignment
could grow into a parser project. H3 gets one focused temporal prompt after
its recorded broad-prompt probe. H2 is not a dependency of H3. Preserve every
probe and qualify useful coverage before adding production modules.

## H1. Focused relation entailment

Find clauses expressing explicit order in either passage and retain their
event participants and original text spans. Pair relation-bearing clauses only
when their events can be aligned unambiguously; use the same frozen model and
0.7/0.05 thresholds in both directions on these shorter comparisons. Include
each side's relevant clause as a hypothesis against the opposite passage.
The whole-and-sentence checks still run. This tests a change in evidence
granularity without adding a second model or threshold search.

When a detected relation has no reliable counterpart, abstain. Do not compare
every possible clause and accept whichever yields the best score: that can
match a different event or hide a missing condition. If focused comparisons
still accept development reversals, H1 fails and is retained as a result.

The development preflight in
`../../audit/editor-v0.2/relation-development-preflight.json` already found
this failure: both tested NLI models accept the isolated causative order
reversal. MoritzLaurer's minimum entailment is about 0.920 and maximum
contradiction about 0.022. H1 therefore does not qualify as the sole revision.
Its success on a simpler explicit reversal does not repair that failure.

## H2. Explicit chronological edges

Status: deferred on complexity. Do not build this parser before testing H3.
The outline below records the requirements a future structural guard would
need to meet; it does not assign implementation work in this revision.

Extract a small, documented grammar into `(earlier_event, later_event)` edges.
Supported forms may include `A before B`, `B after A`, initial before/after
clauses, and explicit `A first, then B`. Clause placement is not chronology:
`After A, B` has the same order as `B after A`. Preserve the text spans and
scope of the events. Do not convert every `then`, `first`, `when`, or `once`
into a temporal edge.

Event alignment is a separate decision from order. Strip the temporal
connective and compare event propositions, retaining subject, predicate,
object, negation, and conditions. First use only documented deterministic
normalization. A fixed local NLI event-equivalence check may supplement it
using the same bidirectional 0.7/0.05 rule. Require a unique one-to-one match;
ambiguous matches abstain. Do not use a fixture-specific synonym list or
assume matching nouns prove matching events. Unsupported coreference, nested
scope, conditional order, and incomplete clauses abstain when a potentially
relevant order construction was detected.

Compare mapped edge sets in both directions. The same aligned events with
opposite edges reject. Missing, extra, ambiguous, or partially parsed edges
abstain. Equal supported edge sets pass the relation component. No detected
order construction yields `not_applicable`, not `verified`; the baseline
still determines acceptance and the report states this coverage limit.

The first grammar should stay small enough to inspect in one sitting. Its
supported faithful and reversed development pairs must include event wording
and domains beyond the consumed press example. The marker inventory identifies
scope needing inspection; marker presence alone never rejects a pair.

## H3. Frozen local actor as a relation verifier

Test the already pinned, untouched Qwen3-1.7B as a narrowly prompted relation
verifier. The broad factual-verdict preflight in
`../../audit/editor-v0.2/qwen-relation-development-preflight.json` abstains on
the consumed reversal because its two directions disagree, but it also rejects
a faithful before/after equivalence. It does not qualify. The next and final
local H3 candidate uses one focused temporal-only prompt with explicit
normalization instructions: `A before B` and `B after A` express the same
order. This revision is informed by development evidence only.

This is inference with the existing local actor, not new detector training.
Detect potential temporal constructions in either passage using a fixed
marker inventory, then present the complete pair in both source/target orders.
Freeze the focused prompt, chat template, deterministic generation policy,
output token budget, model revision, and exact output contract before the
probe. No further prompt search belongs to this revision.

The required output is one exact verdict: `SAME`, `DIFFERENT`, or `UNKNOWN`,
with its meaning restricted to the temporal relationships. The prompt must
retain participants and conditions, distinguish chronology from clause
placement, and choose `UNKNOWN` for ambiguous scope or event alignment.
Invalid, truncated, empty, disagreeing, or unknown responses abstain; never
infer a verdict from a free-form explanation. Two `SAME` verdicts pass the
relation check; two `DIFFERENT` verdicts reject. Optional spans and event
descriptions may help diagnose development errors, but they are not a required
production schema. Do not add unreliable structured extraction as another
gate. Scores or self-reported confidence cannot establish correctness.

Include supported faithful temporal paraphrases, supported reversals, and
ambiguous/conditional examples in the development preflight. Evaluate the
combined gate on all consumed V2 cases before fresh qualification. The same
model may later be trained as the editor; the verifier always remains a
separate frozen base checkpoint. This shared origin limits independence and
must appear in the report. If focused H3 fails, close this local feasibility
revision and preserve its evidence. Continue the broader goal by designing
one bounded cloud-only larger frozen verifier experiment for offline data
qualification. Freeze that new protocol and establish development feasibility
before fresh heldout scoring; keep the gates and local 1.7B actor unchanged.

## Result contract

An experimental relation result records `status`, `reason`, the input hashes,
marker-policy hash, model/prompt/generation-policy hashes, raw directional
outputs, parsed verdicts, and token lengths. H2, if pursued in another
revision, additionally records spans, events, edges, and alignment evidence.
Status is one of `pass`, `reject`, `abstain`, or `not_applicable`. Empty or
malformed passages and overlength/nonfinite inference remain unsupported
baseline results. No detected marker yields `not_applicable`; it does not
establish that a passage contains no temporal relation.

```text
baseline nonpass -> final nonpass
baseline pass + relation reject -> final reject
baseline pass + relation abstain -> final unsupported
baseline pass + relation pass -> final pass
baseline pass + relation not_applicable -> final pass, order not verified
```

Neither the guard nor its input schema receives labels, split names, category
names, fixture IDs, or reason strings. IDs are attached to results outside the
prediction boundary. Event canonicalization retains the evidence needed to
inspect errors; it never silently drops facts to improve alignment.

The new frozen policy binds the existing NLI policy and the chosen guard,
including marker detection, prompt/output contract or extraction rules as
applicable, comparisons, thresholds, unsupported behavior, software revision,
and development report hashes. The
one-shot runner keeps v0.1's exclusive attempt/output behavior but validates
the new family inventory and exact integer gates before inference. Its report
separates baseline outcomes, guard outcomes, combined outcomes, and supported
relation coverage so that rejection by abstention is visible.

## Production boundary after feasibility

The experimental implementation belongs in `audit/editor-v0.2/` until fresh
qualification and actual-pair inspection pass. Port only the selected guard
into the planned fidelity module. Reproduce its frozen result byte/content
semantics against the development fixtures without rescoring fresh heldout
to choose implementation behavior. A behavior-changing port needs new
qualification; it cannot inherit a stale result.

Reuse v0.1's authenticated human-reference index, immutable split assignments,
trusted manifest hashes, direct `train_sft` admission checks, and micro tier.
Do not build final evaluation machinery just to run the first 20-update micro.
Production work starts with the narrow tests and evidence-bound admission
needed for that run. Larger training and evaluation remain conditional work.
