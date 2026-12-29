# Original native transport credential integration

Prepare a pure `tools.native_credential_transport.derive_transport` function.
It accepts only the exact reviewed original transport and credential-helper
bytes and returns new Python source. It performs no filesystem, import,
credential, network or provider operations. Historical sources stay unchanged.

The new source may add a pinned helper to `REVIEWED_HELPERS`, add a local
`cached_credential_operations` factory, and replace the two Operations
constructor expressions in `ColabProvider.allocate` and `watchdog`. Each
instance receives its own session. Every other original AST node must remain
unchanged, including authority, ownership, rates, budgets, cleanup, watchdog
process isolation and native execution behavior. No global Operations patch
or changed model/prompt/parser/backend is included.

Tests use the actual derived constructor expressions with fabricated adapters
and credentials, plus structural equality of all unaffected code. They do not
claim a full allocation/watchdog integration or provider recovery. A future
materialized runtime still needs its complete authenticated source closure,
authority and fresh evidence. No source-only test creates native grants.

The current250-CU cap remains binding. This preparation launches nothing,
changes no budget or phase ceiling, and revives no retired capacity branch.
