# Natural-stage contract review

Verdict: REQUEST_CHANGES, iteration 1. Two narrow scope/order corrections are needed before independent tests freeze the interface. The proposed two-owner implementation and reuse of native scientific/runtime operators are appropriate.

Reviewed exact inputs:

- requirements.md: `c3dbcf08587371472a235f2598f3ac514cab106b15bea7edde0388afe9c4918f`
- architecture.md: `191da39858dff787d0712f9e930418e930f67a3abbf16c1968581dc696870772`
- tasks.md: `80ccae995dee1e6324c9db1aeee3270e45120de2ea4b320111fe6df35330df71`

## Findings

1. P2, architecture.md, Launch and direct natural SCORE: remove the five prior settlements from the SCORE private-journal reader description. Actual P6/issue_score.py::read_journal permits exactly five records under the current G0-derived issuance directory (receipt.json, final-grant.json, receipt-claim.json, final-claim.json, final-result.json) and three under the current reservation consumer (operation.json, binding.json, settlement.json). Its scope is exactly eight, including final verified rereads. The five earlier accounting settlements belong to preparation/preflight and native controller cumulative accounting. Current successful settlement is separately authenticated and joined by the SCORE graph; controlled predecessor metadata is handled through native Graph. Preserve that separation in the contract and tests. Do not widen the protected private-journal allowlist or use a variable prior count to replace its fixed eight records.

2. P2, requirements 4/9/10 and architecture.md, Factual reviews and materialization / DRAFT: resolve identity creation before native review subjects are frozen. The specified order materializes native selection/independence/roles/exclusions/tokenizer/eligibility artifacts before DRAFT, and requires genuine factual reviews before materialization/private copy. But DRAFT alone creates the current attempt and reservation IDs. Native gates.py HEADER requires attempt_id in those outer artifacts, and fresh_roles_v1 binds reservation_id; their projection review subjects therefore cannot be finalized before those IDs exist. State one consistent ordering using the existing phases. For example, after authorized finite metadata inspection, let DRAFT reserve IDs and publish proposals/subjects without natural body materialization or private copying; then genuine factual reviews permit materialize, and genuine decision review permits FINISH. If a different order is intended, specify how pre-DRAFT subjects bind the final identities without placeholders, later relabeling or producer approvals. Update the enumerated phase sequence and fixture expectations together. The prekey proof wording must likewise refer only to records that exist at each boundary; the eight receipt/final/consumer records are required for post-run SCORE, not before the first G0 exists.

## Supported scope

The native owner source supports ordinary natural parent verification, distinct current/predecessor identities, the signed remote controlled aggregate summary, unchanged 40/80 stage contracts and direct SCORE. The contract retains the actual native controlled report and settlement as machine ancestry; the public aggregate and Root judgment provide no substitute. Keeping current natural-package paths separate from retained parent execution-package paths avoids an actual binding collision.

c80 authority with all replay anchors None uses the ordinary native adapter/Graph routes and retains local_inventory. It does not require W3 or a new replay registry. The closed-past and current-natural wrapper guards remain necessary before first reads, independently of disabled replay anchors. Historical proof bodies stay local through native historical_dependencies exclusion, with only the existing signed aggregate parent summary reaching remote inference.

The frozen natural source references, split/order/composition requirements, external genuine factual reviews, finite preauthorized read/copy table, parent-first checks and non-exposure rules preserve the intended boundary. Actual paths, hashes, byte/count budgets and review edges still have to be resolved and reviewed; these candidate documents establish no actual factual PASS or natural readiness. Freeze the concrete synthetic table key sets/phase enums and API input/return shapes before test writing rather than leaving fixtures to invent them. That is interface specification within the proposed two owners, not a new scientific schema.

The source/templates remain immutable, no old Qwen preparation main is adopted, no native validators/readers/context are replaced, and no third controlled inference is proposed. Resource accounting retains five actual priors, current full reserves and fresh read-only observations. The natural metrics, late replay-before-label boundary, exclusive report markers and no automatic retry are preserved. Admission and training remain outside this contract.

## Evidence and limits

Compared with natural-stage-next-steps.md SHA256 `8833c722c657c4add192fab2d9387479971582acab7f4973842378ed67aa193b` and actual public native gates HEADER/FIELDS/review projection, controlled parent/completion and settlement paths; the current corrected SCORE journal allowlist/reread sequence; existing package DRAFT identity/projection construction; and c80 ordinary/None route. No new operator exists to review or execute. I read no private panel, report row, heldout, case/label/output, key, runtime/state body or resource API. No copy, test, model, network or allocation action occurred. This review writes only contract-review.md. Root remains the separate contract judge.
