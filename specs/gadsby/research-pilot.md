# First pretrained research pilot

The local actor default is Qwen3-1.7B, with 0.6B for engineering pilots. Models
above the nominal 2B class are cloud experiments. The 9B Ollama probe was unloaded
and is not a local dependency.

## Data adapter contract

`data_pipeline.editlens.import_editlens_rows(rows, *, revision, max_groups=None,
seed=17, min_words=50, max_words=800) -> (samples, report)` accepts rows from the
original EditLens train split only. Reject the whole call if any supplied row
declares another split. Require a 40-character immutable repository revision.
The input fields are text_id, text, text_type, model, source, source_id,
source_text, split, cosine_score, and soft_ngrams_score. Require nonempty source
text and recognized text_type. Invalid rows are reported, not silently repaired.

Select groups deterministically before splitting. Group aliases connected by
either original source identity (source category plus source_id) or the SHA256
of source_text belong together. Duplicate text_id values must be rejected.
When max_groups limits the import, retain all eligible variants of each chosen
group. Use the shared assign_splits function and verify source isolation.

Return the shared schema with research lane, CC-BY-NC-SA-4.0, fixture=False,
benchmark_only=False, exact source hash, upstream revision, and source terms.
Store the upstream train split as editlens.upstream_split. Set original_split to
the assigned internal split so the existing admission guard can reject later
relabeling of held-out records. These fields have distinct meanings. Do not
claim an original creation date or a pre-2022 crawl.
Keep the supplied cosine and soft-ngram scores as named metadata. Neither is
the Gadsby weighted provenance fraction. Humanizer positives are absent and the
report must say so.

Human-written text has a full human span; generated text a full generated span.
For edited text, `data_pipeline.alignment.weak_edit_spans(reference, text)` aligns
Unicode word/punctuation tokens and returns ordered character spans covering the
output. Exact matched content receives human; additions/replacements assisted.
Whitespace takes the surrounding edit region's label. Use confidence .6 and a
method explicitly identifying weak lexical alignment for edited text. This is
an edit-operation proxy, not ground-truth token authorship. Unchanged output is
all human; a completely replaced output is all assisted. Deletions have no
output token to label. Empty output returns an empty span list.

## Pilot execution and evaluation

After the full engineering smoke passes, import at least 500 source groups from
the original training split, with group-disjoint train/validation/calibration/
mining/test partitions. Internal held-out partitions do not replace the untouched
external benchmark. Train pinned ModernBERT-large with finite stage1 and stage2
steps, initially at 512 tokens/stride256 with BF16, gradient checkpointing and
explicit batch/accumulation settings. Run an actual single-step pretrained
compatibility check before allocating a longer cloud job.

Report before/after human versus generated discrimination on internal validation
and score distributions by source category and length. Fit any threshold only on
calibration, then freeze it before the internal test. Report counts, AUROC when
both classes exist, confusion counts, and confidence intervals for FPR. Report
edited examples separately as weak-label diagnostics. Token agreement with
alignment labels measures proxy fit; it does not establish token attribution.

Keep the humanizer term disabled for any real actor reward until positive
humanizer training data and held-out checks exist. The full four-head path is
still exercised by the synthetic smoke. No real DPO preference may be inferred
from detector scores alone. Real inverse SFT requires recorded independent
fidelity evidence; identity-pair fallback does not count as inverse-edit SFT.

Use an A100 only after upload inputs are complete. The first pilot allowance is
50 units within the existing 300-unit critic allocation, with a two-hour hard
runtime limit. Record balance before/after, assigned GPU, wall time, steps,
memory, artifacts, retrieval, and termination. Save checkpoints on the remote
machine and retrieve them before releasing it. Failures preserve a status log.
