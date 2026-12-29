# Editor v0.1 implementation tasks

Status, November 13, 2026: the protocol passed design review and E0 completed a
bounded factual-screen feasibility experiment. The revised screen passed its
calibration criterion but failed the frozen heldout relationship-family limit
(1/8 harmful changes accepted). E1-E8 production work and all actor training
remain pending. See `fidelity-feasibility-amendment.md` and
`../../docs/fidelity-feasibility-2026-11-13.md`. This is a recorded research
failure, not completion of the editor objective.

These tasks implement the contracts in `requirements.md` and `architecture.md`.
File owners preserve work outside their assigned scope. Tests establish public
behavior before implementation; the tools reuse those APIs. A contract change
is recorded here before another owner implements against it.

## Ownership and order

| Task | Write ownership | Dependencies | Exit evidence |
| --- | --- | --- | --- |
| E0: freeze protocol | Coordinator: `configs/editor-v0.1.yaml`, `docs/roadmap-budget.md`, `audit/editor-v0.1/` protocol/model records | specs | Verified model contracts, small real-model feasibility report, allowed inputs, roles, caps, hashes, and thresholds |
| E1: boundary tests | Test owner: `tests/test_fidelity.py`, `tests/test_inverse.py`, `tests/test_editor_evaluation.py`, new fixtures under `tests/fixtures/editor/` | E0 | Grouped CPU tests demonstrate absent behavior and rejection paths |
| E2: fidelity | Fidelity owner: `actor/fidelity.py` only | E1 | Deterministic checks, bidirectional scores, calibration, complete reports |
| E3: inverse admission | Data owner: `data_pipeline/inverse.py`, `actor/data.py`, `actor/train.py` only | E1; E2 result contract | Authenticated targets, frozen split extension, evidence-bound direct-call admission |
| E4: evaluation | Evaluation owner: `actor/evaluation.py` only | E1 | Paired metrics, grouped uncertainty, disposition, blinded packets |
| E5: thin runners | Integration owner: `tools/qualify_editor_data.py`, `tools/run_editor_sft.py`, `tools/evaluate_editor.py`, `configs/editor-v0.1.yaml` after E0 handoff | E2-E4 | Offline smoke through tools, explicit failures, artifact hash chain |
| E6: qualify data | Operator: new `data/research/editor-v0.1/`, `runs/editor-v0.1/qualification/`, `audit/editor-v0.1/` artifacts only | E5 | Frozen calibration policy, heldout report, declared qualification tier, accepted/rejected pair manifests |
| E7: bounded SFT | Operator: `runs/editor-v0.1/micro/`, `runs/editor-v0.1/candidate/`, lifecycle audit only | E6 tier permits run | Real 1.7B updates, recovered candidate, verified reload, resource record |
| E8: paired outcome | Operator: `runs/editor-v0.1/evaluation/`, `docs/editor-v0.1-result.md`, lifecycle audit only | E7; frozen test manifest from E0/E6 | Raw outputs, full metrics, disposition, blinded packet, pending-review statement |

E2-E4 have separate write scopes. E3 consumes the fidelity result contract,
not its model loader. E5 takes configuration ownership only after E0 freezes
the first config. Test ownership does not silently transfer to implementers.
Existing tests stay under their original owner; proposed regressions belong
in the new files until integration. No task edits critic or reward behavior.

## E1: test fixtures by boundary

Use small injected tokenizers/models for deterministic tests, plus the existing
tiny actual TRL SFT fixture for training-boundary behavior. Downloaded models
and GPU execution belong to experiment evidence, not default unit tests.

| Fixture group | Required behavior |
| --- | --- |
| Anchors and claims | Changed digits/dates reject; word/digit and date formatting equivalents pass. Names, explicit/scope negation, added/omitted claims reject under supplied incompatible NLI results; valid substantial paraphrases and preserved negation pass under compatible scores. Sentence-initial capitalization does not become a default hard failure. Swapping equal-count names/roles is caught by the directional scorer, not credited to token multisets. |
| NLI adapter | Different model label orders, both premise directions, logits-to-probabilities, known controls, exact token boundary, overlength in either direction, empty text, nonfinite/missing probabilities, callback cardinality mismatch. No truncation and no one-way-only pass. |
| Calibration | Heldout labels cannot enter fitting; ties resolve deterministically; no eligible threshold yields explicit failure; all-reject fails the positive floor; counts and uncertainty match small hand-checkable examples. |
| Reference/provenance | Authentic human row and exact source hash required; target swap, missing human row, conflicting reference, generated-only row, research terms, disallowed lane/license, benchmark flag, and fixtures outside smoke mode. Empty required facts still invoke fidelity. |
| Split extension | Existing 500-group assignments survive reordered/expanded input; hash/identity aliases bridge transitively; conflicting old splits fail; malformed/length-filtered rows still constrain aliases; no calibration/test-to-train relabeling. |
| Evidence binding | Missing manifest, tampered source/target/policy/model/index/evidence hash, wrong threshold version, forged accepted flag, duplicate IDs, bundle path traversal, escaped symlink, qualification failure, micro tier used for substantive training, stale selection, and direct `train_sft` admission bypass all fail before trainer construction. |
| Actor compatibility | Ordinary identity controls and explicit smoke fixtures still work; real changed targets require inverse evidence; inverse mode rejects identity fallback or omitted admission kind; actual tiny TRL SFT updates/reloads valid admitted records. |
| Evaluation | Matched prompt IDs for all three baselines, protocol frozen before training and checkpoint bound before generation, failed/missing/duplicate generations, empty output, EOS versus budget cutoff, diagnostic copying without penalizing unchanged good human controls, per-family regression hidden by totals, grouped bootstrap, ties, missing needs-editing labels keeping the primary endpoint pending, and deterministic blinded A/B order/key separation. |

The first separate real-model panel is `tests/fixtures/editor_fidelity_cases.jsonl`:
200 pairs across 40 source groups, with 40 positives and 60 negatives in each
role. Preserve its fixed labels and role assignments when calibrating. Default
unit fixtures may be shorter; real admission still follows the passage limits.

These controlled fixtures verify behavior. Their success cannot substitute for
E6's real model and real candidate qualification. Keep new tests focused on
failure boundaries and public contracts, not private helper names or constants.

## E0/E6: frozen inputs and qualification

1. Record the upstream file/revision/hash and the pilot sample hash. Build the
   human-reference index and preserve the original source/group assignments.
   Create separate source roles for fidelity calibration, fidelity heldout,
   SFT training, validation diagnostics, and final editor testing. Existing
   assignments constrain role selection; choosing a role cannot move a group.
2. Assemble the controlled fidelity panels with both positives and negatives.
   Prepare separate natural candidate review records for substantive admission;
   they need not delay the micro. Record unresolved labels rather than infer
   them from the scorer. Preserve evidence of who/what performed each review.
3. Compare eligible NLI candidates on calibration, freeze one policy, then run
   fidelity heldout once. Report the known BGE number/negation failures alongside
   the new results as regressions. Freeze a `screened_micro` admission manifest
   if the controlled gate passes, then add natural-panel evidence for
   `qualified_research`. Human writing judgments can remain pending.
4. Admit only eligible edited training rows. Save every rejection reason and
   yield by source/generator/length. Record inspected examples and selection
   hashes. If the pilot cannot supply 16 groups, do not manufacture a micro run.
5. For expansion, freeze new alias-aware group assignments before scoring and
   preserve old assignments. Complete natural-panel qualification and reach
   the substantive minimum without using the final test or weakening checks.
   Freeze the editor test manifest before substantive SFT; the micro can run
   earlier on the original training partition under its screened tier.

## E7: finite training runs

Run the admitted micro first on the pinned 1.7B actor. Verify nonzero finite
gradients on intended adapter parameters, actual parameter change, finite loss,
and saved-checkpoint reload. Profile the declared context lengths; the earlier
short compatibility measurement is not a promise about this run's memory.

Then run the single substantive candidate with a predeclared finite cap, at
most 500 updates/three data passes, within the SFT allocation. Prefer the
existing Colab lifecycle and verified transfer helpers. Checkpoint and release
the runtime on normal completion or failure; retain the failure record. A
technical recovery may resume/rerun with a written reason, seed, and new run ID.
Do not use the test set to choose learning rates, prompts, or checkpoints.

## E8: outcome and review

Generate paired base/candidate outputs and unchanged-input controls for the
frozen benchmark. Preserve raw results before scoring; compute every denominator
from the frozen prompt list.
Apply the declared automatic criteria, report each failure family, and build
the blinded packet even when the candidate is rejected if outputs are usable.
Write one result document with the candidate identity, data yield, exact costs,
measured behavior, disposition, and remaining human review.

Required verification is the new CPU suite, existing actor/data/CLI tests,
complete repository tests once after integration, one offline end-to-end smoke,
and the real-model qualification/training/evaluation receipts. Broaden tests
only for a new change or unresolved failure. An engineering pass does not
convert pending human review into demonstrated writing superiority.

## Decisions resolved before their dependent run

- E0/E6: choose the NLI candidate empirically on calibration and write its
  pinned model/tokenizer contract and anchor policy. Confirm positive acceptance
  before building the admission/runners around it. Model cards alone do not
  establish useful factual discrimination.
- E6: freeze the actual natural-panel labels, reviewer kinds, source roles,
  source/register counts, and any unseen generator family. Missing evidence is
  reported; it cannot be filled with a claim that review occurred.
- E7: set actual batch/accumulation, learning rate, context limit, finite step
  count, device, and wall-time cap from data yield and the memory preflight.
- E8: freeze input-only needs-editing labels before output review, then obtain
  actual primary candidate-versus-input judgments after blinded pairs exist.
  Until then, report `candidate_ready_for_review` at best, never writing superiority.
