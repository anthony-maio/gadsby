# Interim SFT admission boundary

The full evidence-bound inverse-edit admission path is unfinished. Literal
fact containment does not establish that a changed target preserves meaning.
Until that path exists, `_admit` must reject SFT configs containing either
`editor_protocol` or `inverse_admission`, regardless of their values, and all
nonfixture SFT rows whose target differs from source even without those keys.
Row-level acceptance claims cannot authorize training.

Run the existing provenance and text checks before the new rejection. Keep
unmarked fixture smoke and ordinary exact-identity compatibility. Neither
counts as admitted editor data. Preserve DPO, GRPO, and the generic builder.
The builder can still emit changed SFT rows, but the training boundary must
reject them. Do not replace them with identity rows.

Done when fabricated tests prove rejection before trainer construction or
model/tokenizer access within `train_sft`, and existing initialization checks
still exercise actual base validation through unmarked smoke fixtures:

```
python -B -m pytest -q -p no:cacheprovider tests/test_sft_unverified_targets.py tests/test_sft_initialization_boundary.py tests/test_sft_initialization.py tests/test_sft_training_limits.py tests/test_sft_completion.py
```

This change neither qualifies data nor creates a positive admission route.
It does not prevent a caller from constructing a model before calling
`train_sft`. The full candidate and evaluation goal remains incomplete.
