# Gadsby

Gadsby (`Gadsby-Gemma4 v1.1`) is an Apache-2.0 local Markdown AI-slop linter and neuro-symbolic prose editor built on `google/gemma-4-E4B-it` (`8B` total parameters, `~4.5B` active per token). It strips human-audible LLM prose tells without dumbing down vocabulary or breaking Markdown links, fenced code blocks, tables, and images.

Interactive before-and-after examples and ablation details are live at [gadsby.making-minds.ai](https://gadsby.making-minds.ai).

## Why Gadsby Targets Prose Craft Instead of AI Detectors

In controlled evaluations across four local neural AI detectors (`Ouroboros 1.7B`, `Smaug E4B`, `EditLens RoBERTa-large`, and `Desklib v1.01`), optimizing a small language model directly for detector evasion collapsed `>=8`-character vocabulary by `37%`, whereas `30/30` pre-2021 published human passages passed detectors at higher lexical complexity (`25.6%`). Gadsby drops detector gaming and optimizes strictly for verifiable editorial craft:

1. **Deterministic Slop & Syntax Linting (`gadsby lint`):** Audits Markdown files in milliseconds on CPU using 55 MIT-licensed rules from [`jv-k/deslopper`](https://github.com/jv-k/deslopper) combined with syntactic checks for trailing `, <verb>ing` participial tack-ons (`arXiv:2612.41139`), ASCII `--` dashes, and structural template walls.
2. **Lossless Markdown Masking:** Shields fenced code blocks (`[[CODE_BLOCK_k]]`), standalone images, Markdown tables, and raw HTML embeds (`[[ASSET_BLOCK_k]]`), and replaces long query-string URLs with short `u.gadsby/k` tokens prior to generation.
3. **Dual Rank-16 LoRA Modes (`adapter_sft` + `adapter_dpo`):**
   - `--mode auto` / `--mode aggressive`: Routes zero-tell sections to `0.0%`-churn passthrough, dissolves LLM slide-deck templates and bold-bullet walls into unified paragraphs via 3-way on-policy `adapter_dpo`, and cleans cohesive essays in `~230`-word windows.
   - `--mode surgical`: Paragraph-level copy-editor for structured newsletters and documentation. Passes zero-tell paragraphs through byte-for-byte untouched, detaches and preserves intentional callout labels (`**Detail:**`, `**ELI5:**`, `**Research Impact:**`, `**Product Impact:**`, `**Source:**`), and edits only the individual paragraphs that contain a flagged tell or trailing `-ing` clause.
4. **Paragraph-Window `DeBERTa-v3` NLI Gate:** Scores candidate rewrites for bidirectional entailment, zero contradiction, and numeric/acronym anchor recall (`MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`).

## Held-Out Benchmark (`n=18` Unseen Sections Across 5 Held-Out Articles)

Pairwise craft preferences were evaluated strictly blindly on 36 randomized A/B pairs by Gemini critics (not human raters). The table below reports the **actual released Apache-2.0 weights** (`anthonym21/gadsby-gemma4-v1`) alongside the earlier unmasked and research checkpoints:

| Configuration | 100% URLs Intact | Remaining Tells (`err`/`warn`) | No-Harm Clean Churn | Blind Gemini Win vs. Original | Blind Gemini Win vs. Untuned `-it` |
|---|---:|---:|---:|---:|---:|
| Original Held-Out Drafts | 18/18 | 74 (27/47) | n/a | n/a | n/a |
| Untuned `google/gemma-4-E4B-it` (greedy) | 14/18 | 39 (13/26) | 33.2% | n/a (50% robotic staccato) | n/a |
| `Gadsby-Gemma4 v1` (research checkpoint, unmasked) | 15/18 | 7 (0/7) | 38.2% | 9W-0T-9L (50.0%) | 13W-1T-4L (75.0%) |
| `Gadsby-Gemma4 v1.1` (research checkpoint, masked) | 18/18 | 12 (0/12) | 0.0% | 16W-0T-2L (88.9%) | 17W-0T-1L (94.4%) |
| **`Gadsby-Gemma4 v1.1` (Released Apache-2.0 Weights)** | 18/18 | 19 (6/13) | 10.75% | 13W-2T-3L (77.8%, 6 clear / 7 slight) | 16W-0T-2L (88.9%, 16/16 clear) |

*Note: On the released Apache-2.0 weights, all 6 remaining error tells come from a single section where the strict accept-or-keep-original safety gate retained the original verbatim (`0` error tells across all 16 edited sections, `0.9648` mean `DeBERTa-v3` NLI). Because the 18 held-out sections span 5 articles and harness iterations were developed against this set, treat these numbers as development-held-out rather than a large fresh external benchmark.*

## Quickstart

### 1. Lightweight Install & CPU Audit (`<100ms`, no GPU or PyTorch required)

```bash
# Minimal CLI install for `gadsby lint` and `--backend ollama` / `openai-compat`
pip install .

# Audit Markdown files (add --recursive for subdirectories, --fail-on-slop for CI)
gadsby lint path/to/posts/ --recursive --fail-on-slop --top 10 --json lint-report.json
```

### 2. Repair Markdown via Ollama or LM Studio / `llama.cpp`

```bash
# Generate an Ollama Modelfile for a local Gadsby-Gemma4 GGUF
gadsby modelfile --gguf ./gadsby-gemma4-e4b-q4_k_m.gguf -o Modelfile
ollama create gadsby -f Modelfile

# Aggressive / auto mode (dissolves LLM templates into flowing prose)
gadsby deslop draft.md -o draft.clean.md --backend ollama --report-html review.html

# Surgical mode (preserves structured newsletter / callout labels verbatim)
gadsby deslop newsletter.md -o newsletter.clean.md --mode surgical --backend ollama

# OpenAI-compatible local server (LM Studio :1234/v1 or llama-server :8080/v1)
gadsby deslop draft.md -o draft.clean.md --backend openai-compat --api-base http://127.0.0.1:1234/v1
```

### 3. Native BF16 CUDA Dual-LoRA + `DeBERTa-v3` NLI (`~10 GB` VRAM)

```bash
gadsby deslop path/to/posts/ -o path/to/repaired/ \
  --backend cuda \
  --hf-repo anthonym21/gadsby-gemma4-v1 \
  --sort-worst --limit 10 \
  --report-json path/to/repaired/report.json \
  --report-html path/to/repaired/review.html
```

## Repository Layout & Verification

- `cli/deslop.py`, `cli/backends.py`, `cli/main.py`: Production linter, lossless Markdown AST masker, dual-adapter router (`auto` / `aggressive` / `surgical`), `DeBERTa-v3` NLI scorer, and Ollama / OpenAI-compatible HTTP client.
- `cli/_deslopper/`: Vendored MIT `jv-k/deslopper` deterministic prose rule engine.
- `docs/huggingface/MODEL_CARD.md` & `tools/stage_hf_release.py`: Hugging Face model card (`0.00` slop/1kW) and strict Apache-2.0 training-provenance gate.
- `tools/build_apache2_masked_sft.py` & `tools/train_apache2_clean.py`: Clean-room BF16 consumer-GPU (`10.73 GB` peak VRAM) Rank-16 LoRA SFT + 3-way on-policy DPO training scripts.
- `critic/`, `actor/`, `data_pipeline/`: Provenance-audited span critic and training smoke harness (`python -m pytest -q`).

## License & Attribution

Apache-2.0 License. Built on `google/gemma-4-E4B-it` (Apache-2.0) and MIT-licensed rules from [`jv-k/deslopper`](https://github.com/jv-k/deslopper). Clean-room public LoRA weights are trained exclusively on deduplicated first-party public practitioner prose (`0` non-commercial rows and `0` private corpus rows).
