# Pure continuation decision preparation

Implement `actor.evaluation.evaluate_continuation(benchmark, outputs)` before
the candidate exists, using invented metadata only. This is the arithmetic
component of R5 evaluation. It does not authorize heldout access, generation,
fidelity scoring, training, promotion, or a writing-improvement claim. The full
generation/scoring/blinding orchestration remains a separate deliverable.

The current frozen collection stays at 120 inputs in 43 groups, with 40 each
of natural edited text, human controls and fact-bearing challenges. Preserve
at least three source/register strata and all three arms: unchanged input,
untouched base and candidate. Failed attempts require explicit records and
remain in denominators. Duplicate, missing or extra records fail validation.

This pure helper receives benchmark metadata and complete scored-attempt
flags, not text or a model. Future orchestration must independently authenticate
the frozen inputs, model/checkpoint artifacts, raw generations, qualified
fidelity evidence and their exact joins before using its result. Boolean flags
alone cannot establish those external prerequisites.

Reproduce the existing automatic gates without choosing thresholds from an
evaluation result: at least 90 percent candidate fidelity acceptance, no more
than five percentage points below base, upper 95 percent group-bootstrap
bound at most ten points for excess candidate failures, zero supported
numeric/date mismatches, zero challenge rejection/unsupported, and zero
candidate empty or token-budget-exhausted outputs. Report generation failures;
do not add a new zero-failure threshold outside the existing gates.

Use sorted group IDs, a local `random.Random(17)`, 2,000 calls to `choices`
sampling 43 groups with replacement, all rows of each selected group, and
the actual sampled-row denominator. Quantile indices are 49 and 1,949 in
the sorted 2,000 values. Never resample individual rows or mutate global RNG.
All returned data are aggregate counts, intervals and reasons. Human review
remains pending and writing-improvement support remains false.

Verification uses `tests/test_editor_continuation_gate.py` with fabricated
metadata. Separate test writing, implementation and source review precede use.
No real final-evaluation body or label may be opened for this implementation.
