# Blinded comparison source preparation

Add the v0.1 `build_blinded_packet(rows, seed=17)` API to `actor/evaluation.py`.
Implementation and tests use fabricated text only. The frozen final inputs,
output generation, needs-editing labels and actual review remain unopened.

Accept exactly120 records in43 groups, with exact fields id, group_id, source,
base and candidate. Preserve all strings byte-for-byte at the Unicode text
level, including empty failed-generation outputs. Produce240 comparisons:
candidate versus unchanged input and candidate versus base for every record.
Randomize each A/B orientation independently and shuffle packet order using a
local seeded RNG. Canonical input-ID order makes reordered input tables
equivalent without selecting or dropping any input.

Each packet row contains only opaque review_id, source, A and B. The separate
key binds review_id to original id/group, comparison and A/B arm identities.
No model identity, score, reference target, need-for-editing label, raw source
ID or group ID crosses into the packet. The key contains no passage text.
Reject extra input fields rather than copying potentially revealing metadata.
These restrictions apply to metadata; source and generated text are preserved
without redacting words that happen to name a model or contain an identifier.

Future review orchestration must keep the key private and send primary and
secondary comparisons to separate review contexts. A shared candidate text
across both comparisons could otherwise expose its identity by matching text.
This API prepares packets; it does not authenticate future generation evidence,
secure a reviewer channel, establish input-only labels, supply human judgments,
or support a writing-improvement claim. Those remain separate deliverables.

Validate seed/schema/cardinality, preserve failed attempts, avoid global RNG
mutation, and make no filesystem, network, model or provider calls. Tests cover
round-trip recovery through the separate key and absence of excluded metadata.
