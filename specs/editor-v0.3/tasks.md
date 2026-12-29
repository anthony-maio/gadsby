# Editor v0.3 tasks

This is a versioned preparation and implementation plan. None of the tasks
below is marked complete merely because the protocol exists. Preserve other
contributors' files and all historical experiment artifacts.

## Work that can proceed now

| Task | Boundary | Done evidence |
| --- | --- | --- |
| P1 | Inventory and source expansion only | Exact upstream revision/file/schema/count; 1,331 records and 500 pilot groups unchanged; <=1,200 new groups; deterministic manifest |
| P2 | Human index, role reservation, deterministic queues | Byte-exact human references; train-only selection; new nonpilot calibration/validation groups for natural calibration/heldout, all test reserved for editor evaluation; pilot exclusion, versioned reservation and exposure record; frozen inventories and cumulative work ledger |
| P3 | Bounded natural and target review | Separate need/target/pair decisions with reviewer kind, hashes, reasons and unresolved cases; 300/600 and 400 ceilings enforced |
| P4 | Claim ledgers and construction preparation | Exact approved targets; <=2 attempts/target and <=240 attempts total; independent review; explicit constructed provenance |
| P5 | Budgeted verifier/teacher experiment planning | Fixed development protocol, measured resource plan, cumulative spending, finite caps and recovery; no qualification claim |

P4 generation itself follows its finite resource plan, not a blanket instruction
to launch now. A generator result remains a candidate. P3 cannot unlock the
second 300 natural groups until the last batch has 20 independently approved,
qualified-screen-passing pairs. P1/P2 should use existing modules and small
artifact scripts; no trainer or qualification framework is needed to review
targets. The current 14B development work remains a separate pending experiment.

## Conditional implementation and experiment

| Task | Dependency | Scope and completion evidence |
| --- | --- | --- |
| Q1 | Frozen verifier development success | One reviewed, hash-bound fresh controlled attempt; exact v0.2 integer gates; all outputs and unsupported cases retained |
| I1 | Q1 pass plus actual useful candidate review | `data_pipeline/inverse.py`, selected fidelity behavior, narrow actor data/train admission changes; no new trainer |
| I2 | I1 | Independent boundary tests and parity on frozen development cases; direct train entry cannot bypass evidence; fixture compatibility retained |
| M1 | I2 and >=16 admitted useful groups | Frozen one-pair/group manifest/settings; <=20 local 1.7B updates; real parameter/gradient/loss/memory/reload receipt |
| Q2 | P2 plus frozen independent natural labels | Natural calibration and heldout gates pass; controlled evidence remains valid; `qualified_research` |
| A1 | Q2 and bounded P3/P4 outputs | >=200 useful pairs/100 groups, <=4/group, exact mix, fixed 30-pair audit; documented construction-heavy status if applicable |
| E1 | P2; before substantive training | Frozen 120-prompt/40-group natural/control/challenge evaluation; need labels and all generation settings |
| T1 | M1, A1, E1 | One local SFT candidate initialized from verified untouched pinned base with fresh adapter/optimizer/scheduler; separate micro receipt; <=500 updates and <=3 passes; final checkpoint saved/reloaded; no test-based selection |
| E2 | T1 | Base/candidate/unchanged-input outputs and full diagnostics; continuation decision; blinded packets and accurate human-review status |
| R1 | Each milestone or stop | Checkpoint, learning note, hashes/counts/resource accounting, concrete limitation and next action |

Q2 may proceed alongside M1. Natural qualification and final evaluation are
not prerequisites for the bounded engineering micro. Production fidelity and
admission implementation wait for Q1; preparation does not wait for it.

## Executable checks and proposed commands

Run checks from the repository root in the existing isolated environment. On
this Windows workspace the Linux checkout is `/mnt/d/Development/gadsby` and
the Python executable is `/home/anthony/.venvs/gadsby/bin/python`. These current
commands exercise preparation compatibility without reading fresh fixture text:

```powershell
wsl --cd /mnt/d/Development/gadsby /home/anthony/.venvs/gadsby/bin/python -m pytest -q tests/test_source_expansion.py tests/test_editlens.py tests/test_data_pipeline.py
wsl --cd /mnt/d/Development/gadsby /home/anthony/.venvs/gadsby/bin/python -m pytest -q tests/test_actor.py
```

The following modules and tests are implementation deliverables, not commands
claimed to exist today. Each tool accepts a JSON config naming immutable
inputs/hashes and an output directory; it fails on an existing frozen output,
an unbound dependency, or unmet gate. `prepare` never admits records or launches
models. `admit` verifies saved results and reviews without inference. Future
`qualify` runs only under the separately frozen one-shot verifier protocol.

```text
python -m tools.qualify_editor_data prepare --config runs/editor-v03/config/preparation.json --output runs/editor-v03/prepared
python -m pytest -q tests/test_editor_admission.py tests/test_actor.py
python -m tools.qualify_editor_data admit --config runs/editor-v03/config/micro-admission.json --output runs/editor-v03/micro-admitted
python -m tools.run_editor_sft --config runs/editor-v03/config/micro.json --output runs/editor-v03/micro
python -m tools.qualify_editor_data admit --config runs/editor-v03/config/substantive-admission.json --output runs/editor-v03/substantive-admitted
python -m tools.run_editor_sft --config runs/editor-v03/config/candidate.json --output runs/editor-v03/candidate
python -m tools.evaluate_editor generate --config runs/editor-v03/config/evaluation.json --output runs/editor-v03/generated
python -m tools.evaluate_editor score --config runs/editor-v03/config/scoring.json --output runs/editor-v03/scored
python -m tools.evaluate_editor blind --config runs/editor-v03/config/blinding.json --output runs/editor-v03/blinded
python -m tools.evaluate_editor summarize --config runs/editor-v03/config/summary.json --output runs/editor-v03/result
```

Each command writes a finite JSON status receipt with actual counts, input
hashes, output hashes, missing gates, and unrun work. Gate or technical failures
return nonzero. Use separate immutable output paths for a documented recovery;
do not overwrite a failed attempt. Run relevant focused tests during changes,
then `python -m pytest -q` once before the admitted micro. The complete suite
may inventory fixture metadata but cannot expose fresh heldout text to policy
development or score it outside its reserved attempt.

## Public acceptance tests to write

Test valid natural and constructed pairs through the same direct SFT boundary.
Mutate one field at a time: target bytes, input bytes, reference ID, group,
original split, source terms, review revision, construction receipt, qualification
result, policy hash, selected IDs, or manifest digest. Each mismatch fails
before trainer construction. Missing markers must not reopen the ordinary
changed-target path. A row-level accepted flag and an empty required-facts list
cannot bypass evidence. Reject identity/control substitution in editor mode.

Test source-expansion digest-policy separation, safe artifact resolution,
duplicate/missing result joins, reviewer/source exposure metadata, full-pool
reference resolution, alias overlap across reserved roles, and cumulative
queue ceilings. Reject pilot groups in either natural qualification panel,
natural heldout mapped to test, and reserved validation qualification groups
reused for development. Reject a reservation that omits its version or prior
exposure record, or includes groups already used to choose verifier behavior.
Verify 15 groups fail micro, 16 one-pair groups pass its data
minimum, a seventeenth update is allowed but a twenty-first is not, and controlled
qualification cannot admit substantive SFT. Test 199 pairs/100 groups and
200 pairs/99 groups fail; 200/100 can pass with qualified evidence and no
invented natural-share veto. Mechanical controls never contribute to minima.

Test exact controlled family arithmetic and natural-panel denominators using
synthetic test fixtures, not fresh heldout text. Include unsupported faithful
results, forged summaries, missing independent labels, and natural-panel reuse
of SFT or final evaluation groups. Exercise three-pass enforcement with an
uneven last batch and gradient accumulation so positive max_steps cannot silently
run a fourth pass. For evaluation, keep failed generations in denominators,
require all three baselines, and make missing human judgments remain pending.
Test that a micro merged checkpoint retaining the correct pinned origin is
rejected as substantive initialization, along with resumed micro adapter or
optimizer/scheduler state. A verified untouched base with fresh state passes
the initialization check. A documented candidate recovery retains its own
cumulative updates and example exposure rather than resetting those counters.

Completion requires either an evaluated local candidate with its justified
disposition or an explicit remaining blocker with retained evidence. A protocol,
prepared dataset, or engineering micro alone does not complete the editor goal.

## November 14 evidence update

The completed 14B verifier development run j failed both frozen candidate gates.
Q1 remains closed; no fresh qualification panel was opened. P3's first executed
construction pilot reached seven targets, produced two candidates, and left
thirteen unstarted. Blinded paired review preferred the generated input over
the target in both candidates, so this pilot supplies zero useful inverse pairs.
These are retained failed outcomes, not a completed I1 or M1 task.

New-model preflight preparation is documented in
`../../docs/verifier-v04-preflight-decision.md`. A preflight pass alone cannot
unlock Q1, I1 or training. Model/configuration-specific development policy and
fresh qualification bindings still need separate prospective review. All
original scientific thresholds, source reservations and evaluation inputs stay
fixed.

## Controlled Q1 completion

The browser-connected G4 recovery completed the exact controlled screen and
passed independent outcome audit: 40/40 faithful pairs accepted, 0/60 harmful
pairs accepted, 200 supported directional results. Q1 is complete with status
`screened_micro`. See `../../reviews/verifier-browser-g4-outcome-review.md` and
`../../docs/status-2026-11-14.md` for evidence and remaining limits. The earlier
failed allocation remains preserved. I1 still needs an actual useful candidate;
Q2 natural qualification and all actor training remain pending.
