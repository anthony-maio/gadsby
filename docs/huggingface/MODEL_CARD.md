---
license: apache-2.0
base_model: google/gemma-4-E4B-it
library_name: peft
pipeline_tag: text-generation
language:
  - en
tags:
  - gemma-4
  - lora
  - gguf
  - ollama
  - dpo
  - prose-editing
  - markdown
  - writing
  - deslopper
---

# Gadsby-Gemma4 v1.1 (Dual Rank-16 LoRA & Quantized GGUF for High-Craft Markdown Prose Editing)

Gadsby-Gemma4 is a dual-adapter Rank-16 LoRA and quantized `Q4_K_M` GGUF package built on `google/gemma-4-E4B-it` (`8B` total parameters, `~4.5B` active per token, `262K` vocabulary) that rewrites AI-assisted Markdown drafts into direct, zero-tell adult practitioner prose while keeping every factual claim, epistemic hedge, code block, table, image, and hyperlink intact. Interactive before-and-after examples and ablation details live at [gadsby.making-minds.ai](https://gadsby.making-minds.ai) and source code lives at [github.com/anthony-maio/gadsby](https://github.com/anthony-maio/gadsby).

## Why Gadsby Optimizes for Prose Craft Instead of AI Detectors

Most "humanizer" models optimize against black-box or open-weight neural AI detectors. In controlled experiments across four neural detectors (`Ouroboros 1.7B`, `Smaug E4B`, `EditLens RoBERTa-large`, and `Desklib v1.01`), we found that optimizing directly for detector evasion forces small language models into severe lexical register collapse (`-37%` words of eight or more characters) or raw web-crawl artifacts, whereas genuine pre-2021 published human prose passes those same detectors effortlessly (`30/30` classified Human) at *higher* lexical complexity.

Gadsby drops detector gaming completely. Instead, it targets documented human-audible AI tells:
- **Lexical and structural slop (`55` rules from MIT `jv-k/deslopper`):** promotional intensifiers, brochure clichés, negation-pivot slogans (`"No hype. No filler. Just the signal."`), decorative em-dashes, and slide-deck `**Bold:**` bullet walls.
- **Syntactic tics (Kasa et al., `arXiv:2612.41139`):** trailing `, <verb>ing` participial tack-ons, monotonous sentence openings, and metronomic sentence lengths.
- **Register and epistemic discipline:** zero vocabulary dumbing-down and strict preservation of scientific or empirical hedges (*"may"*, *"often"*, *"suggests"*, *"roughly"*).

## Architecture: Dual LoRA Adapters + Lossless Markdown Masking + NLI Verification

Out-of-the-box `google/gemma-4-E4B-it` leaves roughly half of AI slop tells behind and fractures sentences into robotic telegraphic fragments on `50%` (`9/18`) of held-out sections when instructed to remove slop. Gadsby pairs two complementary Rank-16 LoRA checkpoints (`34.88M` trainable parameters each, targeting `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) over a single shared BF16 base model (`9.95 GB` total VRAM on a 16 GB consumer GPU when offloading frozen per-layer token embeddings to system RAM):

1. **`adapter_sft/` (4-Epoch Rank-16 LoRA SFT):** Trained on `131` deduplicated, URL-and-code-masked first-party public technical prose sections across `39` posts (`0` non-commercial rows, `0` private rows). Acts as a minimal-touch surgical editor.
2. **`adapter_dpo/` (2-Epoch 3-Way On-Policy DPO, `beta=0.22`):** Trained on `94` clean-room Apache-2.0 preference pairs against three rejected distributions: (`36`) raw AI-slop drafts, (`38`) on-policy `adapter_sft` outputs that left residual tells behind, and (`20`) untuned `google/gemma-4-E4B-it` staccato/slop outputs. Acts as a structural prose editor that dissolves `**Detail:** / **ELI5:** / **Impact:**` templates and `- **Bold:**` lists into cohesive paragraphs.
3. **`v1.1` Inference Pipeline (`cli/deslop.py`):**
   - **Lossless Artifact Masking:** CommonMark nested fenced code blocks, Markdown tables, standalone images, HTML embeds, reference-link definitions, indented code blocks, and inline/relative/bare URLs are masked prior to generation and restored afterward.
   - **Structure-Aware Auto-Router & Strict Accept-or-Keep-Original Gate:**
     - `--mode auto` / `--mode aggressive`: Clean zero-tell sections pass untouched (`0.0%` churn). Slide-deck template and bullet-wall sections route to `adapter_dpo` (`structural_aggressive`), while cohesive multi-paragraph essays split into `~230`-word windows (`cohesive_surgical`). Any candidate that is empty, truncated, drops a link/code block, or fails NLI/anchor fidelity is rejected in favor of keeping the original text verbatim.
     - `--mode surgical`: Paragraph-level copy-editor for structured newsletters and documentation. Passes zero-tell paragraphs and indented blocks through byte-for-byte untouched, detaches and preserves intentional bold callout labels (`**Detail:**`, `**ELI5:**`, `**Research Impact:**`, `**Product Impact:**`, `**Source:**`), and edits only the individual paragraphs containing a flagged tell or trailing `-ing` clause.
   - **Paragraph-Window `DeBERTa-v3` NLI Selection (`--backend cuda`):** Scores candidates on forward proposition recall, lexical-window contradiction (`MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`), and numeric/acronym anchor retention. (HTTP `--backend ollama` and `--backend openai-compat` run deterministic anchor-recall gating without `DeBERTa-v3` NLI and report `fidelity_mode: "anchor_only"`.)

## Included Files in This Repository

- `adapter_dpo/` & `adapter_sft/`: Native BF16 PEFT Rank-16 LoRA adapters (`139.6 MB` each) for dual-adapter hot-swapping in `GadsbyEngine` (`--backend cuda`).
- `gadsby-gemma4-e4b-q4_k_m.gguf` & `Modelfile`: Merged `adapter_dpo` (`Q4_K_M` GGUF) for Ollama, LM Studio, and `llama.cpp` general/aggressive editing.
- `gadsby-gemma4-e4b-surgical-q4_k_m.gguf` & `Modelfile.surgical`: Merged `adapter_sft` (`Q4_K_M` GGUF) for minimal-touch surgical editing.
- `gadsby_router_config.json`: Routing thresholds and provenance metadata.

## Held-Out Benchmark (`n=18` Unseen Sections Across 5 Held-Out Articles)

All evaluations ran on 18 post-level held-out high-slop Markdown sections across 5 unseen technical essays (`74` original `deslopper` tells, `19` participial `-ing` clauses, and `58` unique URLs) plus 4 unseen zero-tell sections for no-harm testing. Pairwise craft preferences were judged strictly blindly on 36 randomized A/B pairs by Gemini critics (not human raters). The bottom row reports the **exact released Apache-2.0 weights** in this repository (`adapter_sft` SHA-256 `d18b0625...`, `adapter_dpo` SHA-256 `cb9ae8d2...`), separated clearly from the earlier research checkpoint:

| Model / Mode | 0-Tell Sections | 100% URLs Intact | Remaining Tells (`err`/`warn`) | Remaining `-ing` | Mean Edit % | Avg Word Len | No-Harm Churn | Blind Gemini Win vs Original | Blind Gemini Win vs Untuned `-it` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original Held-Out Drafts | 0/18 | 18/18 | 74 (27/47) | 19 | n/a | 5.247 | n/a | n/a | n/a |
| Untuned `google/gemma-4-E4B-it` (greedy) | 2/18 | 14/18 | 39 (13/26) | 20 | 40.9% | 5.468 | 33.2% | n/a | n/a |
| `Gadsby-Gemma4 v1` (research checkpoint, raw DPO) | 9/18 | 15/18 | 7 (0/7) | 3 | 51.6% | 5.439 | 38.2% | 9W-0T-9L (18/18 adult) | 13W-1T-4L |
| `Gadsby-Gemma4 v1.1` (research checkpoint, masked) | 8/18 | 18/18 | 12 (0/12) | 5 | 37.2% | 5.347 | 0.0% | 16W-0T-2L (18/18 adult) | 17W-0T-1L |
| **`Gadsby-Gemma4 v1.1` (Released Apache-2.0 Weights)** | 11/18 | 18/18 | 19 (6/13) | 6 | 33.4% | 5.728 | 10.75% | 13W-2T-3L (77.8%, 6 clear / 7 slight) | 16W-0T-2L (88.9%, 16/16 clear) |

*Note: On the released Apache-2.0 weights, all 6 remaining error tells belong to one section where the strict accept-or-keep-original safety gate kept the original verbatim (`0` error tells across all 16 edited sections, `0.9648` mean `DeBERTa-v3` NLI). Because the 18 sections come from 5 articles and harness iterations were developed against this set, treat this table as development-held-out rather than a large fresh external benchmark.*

## Quickstart

### 1. CLI (`gadsby lint` & `gadsby deslop`)

```bash
# Fast (<1s CPU) audit of a single Markdown file or an entire folder
gadsby lint path/to/posts/ --top 10

# Repair a single Markdown article using Hugging Face dual-LoRA adapters on CUDA
gadsby deslop draft.md -o draft.clean.md --hf-repo anthonym21/gadsby-gemma4-v1 \
  --report-html review.html

# Preserve structured newsletter callouts (**Detail:** / **ELI5:** / **Impact:**) in surgical mode
gadsby deslop newsletter.md -o newsletter.clean.md --mode surgical --hf-repo anthonym21/gadsby-gemma4-v1

# Batch-repair the top 10 worst offenders in a folder with one GPU model load
gadsby deslop path/to/posts/ -o path/to/repaired/ --hf-repo anthonym21/gadsby-gemma4-v1 \
  --sort-worst --limit 10 --report-json batch_report.json --report-html batch_review.html

# Or run the lossless Markdown harness against local Ollama / LM Studio using the included GGUF
ollama create gadsby -f Modelfile
ollama create gadsby-surgical -f Modelfile.surgical
gadsby deslop draft.md -o draft.clean.md --backend ollama --ollama-model gadsby --ollama-surgical-model gadsby-surgical
gadsby deslop draft.md -o draft.clean.md --backend openai-compat --api-base http://127.0.0.1:1234/v1
```

### 2. Python (`GadsbyEngine`)

```python
from pathlib import Path
from cli.deslop import GadsbyEngine

engine = GadsbyEngine(hf_repo="anthonym21/gadsby-gemma4-v1", device="cuda")
report = engine.rewrite_document(Path("draft.md").read_text(encoding="utf-8"), mode="auto")
Path("draft.clean.md").write_text(report["repaired_markdown"], encoding="utf-8")
print(report["before"]["deslopper_total"], "->", report["after"]["deslopper_total"])
```

## Limitations & Operational Notes

- **Domain focus:** Trained primarily on technical engineering essays, investigative technology journalism, and first-person practitioner prose. Highly experimental poetry or dialogue-heavy screenplay formats should use `--mode surgical` or manual review.
- **4.5B-active capacity boundary:** While `DeBERTa-v3` NLI filtering eliminated `3` of `4` factual-loss drifts observed in raw `v1` DPO (`4/18 -> 1/18`), complex multi-variable operational tradeoffs still warrant human review via `--report-html`.
- **Parenthetical multi-citation semicolons:** Academic parenthetical citations separated by semicolons such as `([Source A](...); [Source B](...))` count toward raw `deslopper` semicolon warnings when left intact by surgical chunks.

## License & Attribution

- **Base Model:** `google/gemma-4-E4B-it` under the Apache-2.0 License.
- **Linter Ruleset:** Integrates MIT-licensed rule definitions from [`jv-k/deslopper`](https://github.com/jv-k/deslopper) alongside syntactic diagnostics informed by Kasa et al. (`arXiv:2612.41139`).
- **Gadsby Code, Pipeline & Weights:** Apache-2.0 License. Trained cleanly on `131` deduplicated, first-party public practitioner sections (`0` noncommercial `EditLens` rows and `0` private rows across both SFT and 3-way DPO).
