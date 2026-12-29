# I Audited 183,000 Words of My Own Substack for AI Slop, Then Built an 8B Local Editor to Fix It

*Why optimizing against AI text detectors collapsed vocabulary by 37%, and how pairing Apache-2.0 Gemma 4 E4B LoRA weights with lossless Markdown masking beat untuned Gemma 4 16-to-2 and my published drafts 13-to-3 (with 2 fallback ties) in blind Gemini review.*

---

Over the past year I published 82 articles totaling 183,109 words on this Substack. Some I wrote sentence by sentence at 2 a.m. after staring at CUDA traces all day. Others started as rough notes or research packets that an LLM helped expand under deadline pressure.

You can hear the difference within three paragraphs.

When an instruction-tuned model drafts or "polishes" technical prose, it leaves fingerprints everywhere: slide-deck `- **Bold label:**` bullet walls, decorative em-dashes, promotional intensifiers, negation-pivot slogans, and trailing `, <verb>ing` participial clauses bolted onto the back of every third sentence. Readers do not need a neural classifier to spot those habits. Anyone who reads technical writing for a living hears them immediately and starts skimming.

Last week I ran [`jv-k/deslopper`](https://github.com/jv-k/deslopper) (55 deterministic prose rules covering lexical and structural AI tells) alongside a syntactic check for trailing participial clauses ([Kasa et al., arXiv:2612.41139](https://arxiv.org/abs/2612.41139)) across all 82 posts in my archive.

The split inside my own corpus was brutal:
- Across the full 82-post archive, the linter flagged **992 `deslopper` tells and 195 trailing `-ing` tack-ons**.
- My worst AI-assisted offender (*Your Model Doesn't Need to Re-Read*) hit **32.17 slop tells per 1,000 words** (23 tells in 715 words).
- My hand-written Parameter Golf postmortem (*Sixty Thousand Kernels*, 1,483 words) scored **0 `deslopper` tells and 0 trailing `-ing` clauses (0.00 slop/1kW)**.

That contrast gave me a concrete engineering target. Could I train a small, local, open-weight model on a single 16 GB consumer GPU to repair my worst AI-assisted Markdown drafts into clean practitioner prose without breaking a single citation link, code block, or benchmark number?

The result is **Gadsby** (`Gadsby-Gemma4 v1.1`), released today under Apache-2.0:
- Live examples and ablations: [gadsby.making-minds.ai](https://gadsby.making-minds.ai)
- Dual LoRA weights and quantized `Q4_K_M` GGUFs: [huggingface.co/anthonym21/gadsby-gemma4-v1](https://huggingface.co/anthonym21/gadsby-gemma4-v1)
- CLI and neuro-symbolic harness (`gadsby lint` / `gadsby deslop`): [github.com/anthony-maio/gadsby](https://github.com/anthony-maio/gadsby)

Getting there required throwing away our original objective halfway through the project.

---

## 1. The Negative Result: Optimizing Against AI Detectors Wrecks Prose

Gadsby originally started as a study of neural AI text detectors. Before touching my Substack archive, we ran four open-weight detectors locally (`Ouroboros 1.7B`, `Smaug E4B`, `EditLens RoBERTa-large`, and `Desklib v1.01`) across 45 multi-genre passages: 15 frontier LLM drafts and 30 pre-2021 published human baselines.

Two empirical facts broke the standard "AI humanizer" premise:

1. **Authentic human writing passes detectors at higher complexity, not lower complexity.** All `30/30` pre-2021 human passages scored `Human` on `Ouroboros` (`0.0%` AI) and `Smaug` (`0.2%` to `3.3%` AI) while carrying **25.6% words of eight or more characters**, higher than the AI originals (`19.6%`).
2. **Optimizing a small model against detector scores causes catastrophic register collapse.** When we trained a `Qwen3-1.7B` LoRA model against detector reward signals (`sft17b_v2`), it successfully pushed `Smaug` down from `96.0%` AI to `7.3%` AI on held-out passages. It accomplished that by amputating `>=8`-character vocabulary by **37%** (`19.6% -> 11.7%`).

Here is what a detector-evading "humanizer" actually sounds like on a held-out passage:

> **Original Claude Sonnet 4 Draft (`98.6%` Smaug AI, `25.6%` words `>=8` chars):**
> *"When I arrived without knowing about their updated policy, the staff member politely informed me of the guidelines and offered a complimentary mask. Throughout my stay, I noticed they consistently applied the rules fairly to all guests without being confrontational."*
>
> **Detector-Optimized `1.7B` LoRA (`7.3%` Smaug AI, `13.3%` words `>=8` chars):**
> *"When I arrived without knowing about the new policy the staff member who took my reservation was very nice and told me about the rules and gave me a free mask. They all applied the rules fairly to everyone and were not confrontational. It was nice that they handled the situation so well."*

The detector cheered. Every human reader winced. In randomized blind A/B audits, a frontier critic rejected `sft17b_v2` on `5/5` calibration pairs for elementary register collapse.

We then ran the inverse test: what happens if you strip `100%` of human-audible lexical and syntactic slop (`0.0` `deslopper` tells, `0.07` trailing `-ing` clauses) while keeping full adult vocabulary (`19.4%` words `>=8` chars) and zero peeking at any detector? Blind craft judges preferred the deslopped rewrites on **80% to 100%** of passages, yet the four neural detectors still scored them `83%` to `95%` AI.

Neural detectors do not measure writing quality. They measure token-transition surprisal geometry relative to modern autoregressive decoders (fittingly, inspecting `Smaug-AI-Text-Detector-E4B`'s `config.json` revealed its own backbone is `google/gemma-4-E4B-it`). Chasing a detector score forces a small model to flatten vocabulary or inject web-crawl noise. We threw the detector reward in the trash and optimized strictly for prose craft and factual fidelity.

---

## 2. Fitting Native BF16 `Gemma-4-E4B` Training Into `10.73 GB` of VRAM

For the editor backbone, we chose `google/gemma-4-E4B-it` (`8B` total parameters, `~4.5B` active parameters per token, `262,144` vocabulary, Apache-2.0). Out of the box, Gemma 4 sounds noticeably less sterile than most small instruct checkpoints, and its 128K context window handles full-length Markdown sections comfortably.

Training it locally in full BF16 precision on a 16 GB RTX 4080 inside WSL2 (`15 GiB` system RAM ceiling) took three pieces of memory surgery:

1. **Direct meta-device streaming:** `google/gemma-4-E4B-it` ships as a `15.99 GB` safetensors file that includes vision/audio towers and a `5.64 GB` per-layer token embedding table (`embed_tokens_per_layer`, `262144 x 42 x 256`). Calling `from_pretrained` naively triggers host-RAM and WDDM paging spikes. Instead, we instantiate text-only `Gemma4ForCausalLM` on PyTorch's `"meta"` device and stream only the language-model transformer layers (`9.29 GB`) directly to `"cuda"`.
2. **CPU Per-Layer Embedding (`PLE`) offload:** Because `embed_tokens_per_layer` is frozen during LoRA training, keeping those `5.64 GB` in pinned CPU memory and transferring only the indexed `(B, T, 42, 256)` slice per forward pass saves `5.64 GB` of VRAM at negligible latency cost.
3. **Detached 64-token chunked `lm_head` backward bridge:** With a `262,144` vocabulary, materializing a full-sequence `(B, T, 262144)` FP32 logit tensor for cross-entropy or DPO log-probabilities eats `~3.6 GB` of autograd memory. Computing loss and `grad_hidden` in detached 64-token chunks held peak BF16 Rank-16 LoRA training (`34.88M` trainable parameters across `q, k, v, o, gate, up, down`) at **`10.73 GB` VRAM**.

We trained two complementary clean-room Apache-2.0 adapters on 131 deduplicated, URL-and-code-masked sections from 39 public posts (strictly holding out 5 unseen articles for evaluation):

- **`adapter_sft` (4 epochs):** Learns surgical restraint (`0.3%` word churn on already-clean prose, versus `33.2%` unprompted word churn on untuned `gemma-4-E4B-it`).
- **`adapter_dpo` (2 epochs, 3-way on-policy DPO, `beta=0.22`):** Trained simultaneously against three rejected distributions: (1) raw AI-slop templates, (2) on-policy `adapter_sft` outputs that left residual tells behind, and (3) untuned `gemma-4-E4B-it` outputs, which shattered sentences into robotic telegraphic staccato on **50% (`9/18`)** of held-out sections.

---

## 3. Why Weights Alone Tied `9-9`, and How the Neuro-Symbolic `v1.1` Harness Changed the Scoreboard

When we ran raw `Gadsby-Gemma4 v1` (`adapter_dpo`, best-of-4 lint) on 18 strictly held-out worst-offender sections across 5 unseen Substack articles (`74` tells, `19` trailing `-ing` clauses, `58` unique URLs) and sent 36 randomized A/B pairs to a blind frontier Gemini judge, we got a split verdict:

- Against untuned `gemma-4-E4B-it`, `v1` won **`13W-1T-4L` (`75.0%`)** with `18/18` adult register.
- On standard-length template sections, `v1` beat my published Substack originals **`9/10` (`90%`)**.
- Across all 18 held-out sections, however, `v1` tied the originals **`9W-0T-9L` (`50.0%`)**.

Inspecting the 9 losses exposed two purely structural failure modes that weights alone should never have been asked to solve:
1. **Query-string URL budget exhaustion:** Several investigative sections carried 9 to 12 legal, government, and UTM-tagged URLs (`5,428` raw URL characters across the 18 sections). Generating long query strings token by token ate the generation cap and caused mid-link truncations on 3 sections.
2. **Over-rewriting cohesive analytical essays:** Applying aggressive whole-section DPO to an already well-structured 650-word policy argument (*America Tried to Contain China's AI*) introduced unnecessary paraphrasing drift when only two sentences actually had ASCII `--` dashes.

Without retraining a single weight, we wrapped the dual adapters in the **`v1.1` neuro-symbolic Markdown harness** (`cli/deslop.py`):

1. **Lossless AST Shield:** Replaces fenced code blocks with `[[CODE_BLOCK_k]]`, standalone images, Markdown tables, and HTML embeds with `[[ASSET_BLOCK_k]]`, and every hyperlink target with a short `u.gadsby/k` placeholder prior to generation, plus deterministic anchor-link reattachment on output.
2. **Structure-Aware Dual-Adapter Routing (`auto` vs. `surgical`):**
   - Zero-tell sections take `passthrough` (`0.0%` word churn).
   - Slide-deck template walls route to `adapter_dpo` (`structural_aggressive`).
   - Cohesive multi-paragraph essays split into `~230`-word windows where zero-tell paragraphs pass untouched and localized tells route through `adapter_sft` (`cohesive_surgical`).
   - Structured newsletters where callout headers are intentional (`--mode surgical`) detach bold prefixes (`**Detail:**`, `**ELI5:**`, `**Research Impact:**`, `**Product Impact:**`) before editing individual dirty paragraphs and reattach them verbatim afterward.
3. **Paragraph-Window `DeBERTa-v3` NLI Gate:** Validates every candidate rewrite for bidirectional proposition entailment, lexical-window contradiction (`MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`), and numeric/acronym anchor recall.

Re-running the 36-pair blind Gemini evaluation with the `v1.1` harness moved the scoreboard dramatically across both the research checkpoint and the clean-room Apache-2.0 release weights:

| Configuration | 100% URLs Intact | Remaining Tells (`err`/`warn`) | No-Harm Clean Churn | Blind Gemini Win vs. Original | Blind Gemini Win vs. Untuned `-it` |
|---|---:|---:|---:|---:|---:|
| Original Held-Out Substack Drafts | 18/18 | 74 (27/47) | n/a | n/a | n/a |
| Untuned `google/gemma-4-E4B-it` (greedy) | 14/18 | 39 (13/26) | 33.2% | n/a (50% staccato) | n/a |
| `Gadsby-Gemma4 v1` (research checkpoint, unmasked) | 15/18 | 7 (0/7) | 38.2% | 9W-0T-9L (50.0%) | 13W-1T-4L (75.0%) |
| `Gadsby-Gemma4 v1.1` (research checkpoint, masked) | 18/18 | 12 (0/12) | 0.0% | 16W-0T-2L (88.9%) | 17W-0T-1L (94.4%) |
| **`Gadsby-Gemma4 v1.1` (Released Apache-2.0 Weights)** | 18/18 | 19 (6/13) | 10.75% | 13W-2T-3L (77.8%) | 16W-0T-2L (88.9%) |

Every single one of the 58 held-out URLs survived byte-for-byte (`18/18`) on the released Apache-2.0 weights. Eleven of 18 sections hit zero tells, all 6 remaining error tells came from one section where the strict accept-or-keep-original safety gate retained the original verbatim (`0` error tells across all 16 edited sections), mean `DeBERTa-v3` NLI fidelity reached `0.9648`, and blind Gemini critics preferred the released Apache-2.0 weights `16W-0T-2L` (`88.9%`, all 16 clear wins) over untuned `gemma-4-E4B-it` and `13W-2T-3L` (`77.8%`, 6 clear and 7 slight wins plus 2 identical-fallback ties) over my published originals. Because these 18 sections span 5 articles and harness iterations were developed against this split, treat them as development-held-out numbers rather than a large fresh external benchmark.

---

## 4. Side-by-Side: What Gadsby Does to Real Substack Slop

### Case A: Dissolving a Bold-Bullet Slide Deck (`--mode auto`)

From a held-out section of *Integrating AI Evals*:

**Before (`6` tells + bold-bullet wall + trailing `-ing`):**
> To keep costs under control, we apply smart live sampling techniques within your LLMOps platform (e.g., [Opik](https://www.comet.com/site/?utm_source=newsletter&utm_medium=partner&utm_campaign=paul)). You rarely want to evaluate 100% of production traffic with an LLM judge. Instead, you use:
> - **Random sampling:** Evaluate a fixed percentage of all traces (e.g., 5-10%) to get an unbiased baseline of overall quality.
> - **Stratified sampling:** Divide traces into meaningful subgroups (by feature, user segment, query type) and sample from each proportionally, ensuring no critical category is overlooked.
> - **Signal-based sampling:** Prioritize traces that show suspicious signals. These include long exchanges, repeated questions, user frustration indicators, low confidence scores, or anomalous latency/cost spikes.

**After `Gadsby-Gemma4 v1.1` (`0` tells, `0` `-ing`, UTM link preserved, blind judge win):**
> Keep costs under control by applying live sampling inside your LLMOps platform (e.g., [Opik](https://www.comet.com/site/?utm_source=newsletter&utm_medium=partner&utm_campaign=paul)). You rarely want to run an LLM judge on 100% of production traffic. Instead, mix three sampling strategies. Random sampling evaluates a fixed percentage of all traces (say, 5-10%) for an unbiased baseline of overall quality. Stratified sampling splits traces into subgroups by feature, user segment, or query type and samples from each proportionally so no critical category slips through. Signal-based sampling prioritizes traces with suspicious signals: long exchanges, repeated questions, thumbs-down or drop-off events, low confidence scores, and latency or cost spikes.

### Case B: Defeating Untuned Small-Model Staccato

When you ask an untuned 4B–8B instruct model to "remove AI clichés," it routinely chops prose into Dick-and-Jane fragments and drops Markdown hyperlinks. On a held-out section of *Ten Agents Destroyed Production*:

**Untuned `google/gemma-4-E4B-it` (dropped hyperlink + robotic staccato):**
> A February 2026 Cambridge/MIT study examined the full index of AI agents. It found four agents publish agent-specific safety documentation. Four. Not four percent. Four agents total. Safety documentation defines what an organization expects an agent to do and not do. It details tested boundaries and failure modes.

**`Gadsby-Gemma4 v1.1` (`0` tells, citation link + inline `rm -rf ~/` and `terraform destroy` code preserved):**
> [A February 2026 Cambridge/MIT study](https://harperfoley.com/blog/ai-agents-destroyed-production-zero-postmortems) examined their full index of AI agents and found that four of them publish agent-specific safety documentation. Four agents total. Four is not four percent. Safety documentation tells an organization what its agent will and won't do, what boundaries have been tested, and what the failure modes are. Without it, every deployment is a first deployment.

### Case C: Format-Preserving Surgical Mode on This Week's *The Checkpoint* (`--mode surgical`)

Not every bold label is accidental slop. In my weekly newsletter *The Checkpoint*, `**Detail:**`, `**ELI5:**`, `**Research Impact:**`, `**Product Impact:**`, and `**Source:**` are the deliberate structure of the publication.

Running `gadsby deslop --mode surgical` on this week's December 28, 2026 issue (`1,745` words with `21` tells, `4` participial `-ing` clauses, `21` hyperlinks, and `2` signed CloudFront figures) finished in three minutes. Twenty-two already-clean paragraphs passed through byte-for-byte untouched (`0.0%` churn) and kept every dry punchline (*"Good luck finding the kid."*, *"Ticket closed."*, *"I'd like to see the other two hours, 59 minutes and change."*) verbatim. All `## 1.` to `## 6.` headings, callout labels, and `23/23` URLs and figures survived intact. Total word edit across the entire issue was `6.6%` (`0.9458` mean `DeBERTa-v3` NLI fidelity), touching only the five paragraphs that had actual intensifiers or participial tack-ons plus normalizing `**Source:**` separators.

### Case D: Batch Repair Across My 10 Worst Offenders (`19,199` Words)

We also ran the batch harness across the top 10 highest-slop posts in my archive (`19,199` prose words total). The runner used `--mode surgical` on the three *Checkpoint* newsletter issues and `--mode auto` on the seven standalone technical essays. Across all 10 articles, total `deslopper` tells fell from `369` to `72` (`-80.5%`), error-tier tells fell from `178` to `12` (`-93.3%`, with four standalone essays reduced to a single residual warning), trailing `-ing` clauses dropped by `60.0%` (`40 -> 16`), all `63 / 63` (`100.0%`) hyperlinks survived verbatim, and mean `DeBERTa-v3` NLI fidelity held at `0.9198`.

| # | Post | Mode | Tells (Before -> After) | Error Tells | URLs Kept | Edit % | Mean NLI |
|---:|---|---|---:|---:|---:|---:|---:|
| 1 | `your-model-doesnt-need-to-re-read.md` | `auto` | 23 -> 1 | 13 -> 0 | 4/4 | 49.3% | 0.8304 |
| 2 | `the-checkpoint-friday-march-13th.md` | `surgical` | 56 -> 14 | 35 -> 4 | 11/11 | 16.3% | 0.8683 |
| 3 | `coda-gqa-l-how-we-compressed-the.md` | `auto` | 38 -> 1 | 0 -> 0 | 5/5 | 42.9% | 0.9239 |
| 4 | `the-checkpoint-mar-21-2026.md` | `surgical` | 74 -> 17 | 53 -> 5 | 15/15 | 14.9% | 0.9819 |
| 5 | `how-to-actually-code-with-agents.md` | `auto` | 77 -> 18 | 48 -> 0 | 0/0 | 39.0% | 0.8818 |
| 6 | `the-map-is-not-the-territory.md` | `auto` | 30 -> 7 | 10 -> 1 | 1/1 | 32.0% | 0.9010 |
| 7 | `the-8020-lie-why-80-of-agentic-ai.md` | `auto` | 20 -> 1 | 7 -> 0 | 6/6 | 33.2% | 0.9462 |
| 8 | `getting-started-with-nemoclaw-on.md` | `auto` | 12 -> 4 | 8 -> 2 | 7/7 | 34.7% | 0.9711 |
| 9 | `the-checkpoint-march-5-2026.md` | `surgical` | 23 -> 8 | 0 -> 0 | 14/14 | 8.9% | 0.9633 |
| 10 | `from-we-need-ai-to-we-ship-ai.md` | `auto` | 16 -> 1 | 4 -> 0 | 0/0 | 36.0% | 0.9301 |

---

## 5. Run It Locally (Ollama, LM Studio, or CUDA)

You do not need a local PyTorch/CUDA training setup to use Gadsby's Markdown shield, linter, and HTML diff viewer. The CLI wraps local Ollama (`127.0.0.1:11434`) and any OpenAI-compatible GGUF server (`LM Studio`, `llama-server`) over zero-dependency HTTP alongside native BF16 dual-LoRA CUDA inference:

```bash
# 1. Fast CPU-only slop audit (<100ms, no GPU)
gadsby lint ./posts --top 10

# 2. Local Ollama using the quantized Q4_K_M GGUFs from Hugging Face
ollama create gadsby -f Modelfile
ollama create gadsby-surgical -f Modelfile.surgical

# Aggressive / auto mode for essays
gadsby deslop draft.md -o draft.clean.md \
  --backend ollama --ollama-model gadsby \
  --ollama-surgical-model gadsby-surgical \
  --report-html review.html

# Surgical format-preserving mode for structured newsletters & docs
gadsby deslop checkpoint.md -o checkpoint.clean.md \
  --mode surgical --backend ollama --ollama-model gadsby-surgical

# 3. Native BF16 Dual-LoRA + DeBERTa-v3 NLI on CUDA (~10 GB VRAM)
gadsby deslop ./posts -o ./repaired \
  --backend cuda --hf-repo anthonym21/gadsby-gemma4-v1 \
  --sort-worst --limit 10 --report-html ./repaired/review.html
```

Everything is Apache-2.0 licensed and available now:
- Live comparisons and ablations: [gadsby.making-minds.ai](https://gadsby.making-minds.ai)
- Weights and GGUFs: [huggingface.co/anthonym21/gadsby-gemma4-v1](https://huggingface.co/anthonym21/gadsby-gemma4-v1)
- Source and CLI: [github.com/anthony-maio/gadsby](https://github.com/anthony-maio/gadsby)

*(Author prose audited with `gadsby lint`: 0 `deslopper` tells and 0 trailing `-ing` clauses outside quoted "Before" specimens.)*
