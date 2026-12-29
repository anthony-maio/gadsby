# Fidelity feasibility amendment

November 13, 2026. This amends the E0 experiment, not the production admission
contract or the factual standards for an actor candidate.

Whole-passage bidirectional entailment accepted 23 of 60 deliberately changed
calibration passages at entailment >= 0.9 and contradiction <= 0.05. Numeric
and date anchors cannot resolve the observed omissions, additions, and changed
relationships. The nine-case development preflight was too small to expose
this behavior. Preserve both reports.

The next bounded hypothesis is claim coverage. Split each passage into
sentences with a recorded deterministic rule. Ask whether the complete input
supports every target sentence, and whether the complete target supports every
input sentence. Require all sentence checks and both whole-passage checks to
meet the selected thresholds. Reject unsupported lengths without truncation.
This remains a fallible NLI screen; sentence boundaries are not guaranteed to
separate every claim, and abbreviated names and cross-sentence references can
make the split unreliable.

Use the same pinned MoritzLaurer model and the existing threshold grid, fitting
only on calibration. Numeric/date/name/negation extraction is diagnostic in
this feasibility probe. No deterministic extractor is claimed to have been
implemented or qualified. A useful result here would justify implementing and
independently testing this revised screen before any inverse-pair admission.
The existing production trainer and reward function remain unchanged.

The first controlled fixture failed independent label review: some intended
faithful paraphrases added unsupported details. Keep that file and its results.
A separate v2 fixture repairs labels through source-based wording review by a
reviewer who has not read predictor outputs. Preserve sources, IDs, groups,
splits, labels, and deliberate negative cases. Record every changed ID and the
new file hash. Rerun calibration on v2 before selecting a policy. The heldout
panel has not been scored and must remain unscored until policy selection is
frozen.

Freeze the fixture hash, model revision and label mapping, sentence-split rule,
thresholds, raw calibration hashes, and experiment script hash before the one
heldout run. The existing controlled acceptance criteria still apply: at least
32 of 40 faithful pairs pass; at most three of 60 harmful pairs pass overall;
and the per-family limits allow at most one of 12 number errors and zero in
each other family. Report exact counts and uncertainty. A failed heldout result
does not authorize trying another threshold on the same panel.

This experiment can end with a measured rejection of the proposed screen.
Even a pass is controlled-screen evidence only. Production implementation,
natural-pair inspection, training admission, and writing evaluation remain
separate gates.
