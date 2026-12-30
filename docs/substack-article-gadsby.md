# Stop Optimizing Against AI Detectors

*I tried to train a model to beat AI detectors, watched it wreck my vocabulary by 37%, and built an Apache-2.0 Gemma 4 E4B prose editor instead.*

---

Over the past year I published 82 articles totaling 183,109 words on this Substack. Some I wrote sentence by sentence at 2 a.m. after staring at CUDA traces all day. Others started as rough notes or research packets that an LLM helped expand under deadline pressure, and you can tell which is which within three paragraphs.

When an instruction-tuned model drafts or "polishes" technical prose, it leaves the same habits everywhere: slide-deck `- **Bold label:**` bullet walls, decorative em-dashes, promotional intensifiers, negation-pivot slogans, and trailing `, <verb>ing` participial clauses bolted onto the back of every third sentence. You do not need a neural classifier to spot that cadence. Anyone who reads technical writing for a living hears it immediately and starts skimming.

Last week I ran [`jv-k/deslopper`](https://github.com/jv-k/deslopper) (55 deterministic prose rules covering lexical and structural AI tells) alongside a syntactic check for trailing participial clauses ([Kasa et al., arXiv:2612.41139](https://arxiv.org/abs/2612.41139)) across all 82 posts in my archive. Across the full corpus, the linter flagged 992 `deslopper` tells and 195 trailing `-ing` tack-ons. My worst AI-assisted offender (*Your Model Doesn't Need to Re-Read*) hit 32.17 tells per 1,000 words (23 tells in 715 words). My hand-written Parameter Golf postmortem (*Sixty Thousand Kernels*, 1,483 words) scored 0 `deslopper` tells and 0 trailing `-ing` clauses (`0.00` slop/1kW).

That split gave me a concrete engineering target: train a small, local, open-weight model on a single 16 GB consumer GPU to repair my worst AI-assisted Markdown drafts into direct technical prose without breaking a single citation link, code block, or benchmark number.

The result is **Gadsby** (`Gadsby-Gemma4 v1.1`), released today under Apache-2.0:
- Live before/after repairs and ablations: [gadsby.making-minds.ai](https://gadsby.making-minds.ai)
- Dual LoRA weights and quantized `Q4_K_M` GGUFs: [huggingface.co/anthonym21/gadsby-gemma4-v1](https://huggingface.co/anthonym21/gadsby-gemma4-v1)
- Lightweight CLI & CPU linter (`pip install gadsby`): [pypi.org/project/gadsby](https://pypi.org/project/gadsby/)
- Source code and neuro-symbolic harness: [github.com/anthony-maio/gadsby](https://github.com/anthony-maio/gadsby)

Getting there meant throwing away my original objective halfway through the project.

---

## 1. Detector Training Collapses Register

My initial experiment started as a study of neural AI text detectors. Before touching my Substack archive, I ran four open-weight detectors locally (`Ouroboros 1.7B`, `Smaug E4B`, `EditLens RoBERTa-large`, and `Desklib v1.01`) across 45 multi-genre passages: 15 frontier LLM drafts and 30 pre-2021 published human baselines.

Two empirical facts broke the standard "AI humanizer" premise. First, authentic human writing passes detectors at higher lexical complexity rather than lower complexity. All 30 pre-2021 human passages scored `Human` on `Ouroboros` (`0.0%` AI) and `Smaug` (`0.2%` to `3.3%` AI) while carrying 25.6% words of eight or more characters, higher than the AI originals at 19.6%. Second, training a small model against detector reward signals causes catastrophic register collapse. When I trained a `Qwen3-1.7B` LoRA model against detector reward signals (`sft17b_v2`), it pushed `Smaug` down from 96.0% AI to 7.3% AI on held-out passages by amputating `>=8`-character vocabulary by 37% (from 19.6% to 11.7%).

Take a held-out customer service review. The original Claude Sonnet 4 draft scored 98.6% AI on `Smaug` and held 25.6% words `>=8` chars. The detector-optimized `1.7B` LoRA scored 7.3% AI on `Smaug` and held only 13.3% words `>=8` chars:

> **Original Claude Sonnet 4 Draft (98.6% Smaug AI, 25.6% words `>=8` chars):**
> *"When I arrived without knowing about their updated policy, the staff member politely informed me of the guidelines and offered a complimentary mask. Throughout my stay, I noticed they consistently applied the rules fairly to all guests without being confrontational."*
>
> **Detector-Optimized `1.7B` LoRA (7.3% Smaug AI, 13.3% words `>=8` chars):**
> *"When I arrived without knowing about the new policy the staff member who took my reservation was very nice and told me about the rules and gave me a free mask. They all applied the rules fairly to everyone and were not confrontational. It was nice that they handled the situation so well."*

In randomized blind A/B audits, a frontier critic rejected `sft17b_v2` on 5 out of 5 calibration pairs for elementary register collapse, and I stopped grading the pairs myself because every single comparison was adult prose against kindergarten writing.

I ran the inverse test next. I stripped 100% of human-audible lexical and syntactic slop (0.0 `deslopper` tells and 0.07 trailing `-ing` clauses) while keeping full adult vocabulary (19.4% words `>=8` chars) and zero peeking at any detector. Blind craft judges preferred the deslopped rewrites on 80% to 100% of passages, yet the four neural detectors still scored them 83% to 95% AI.

Neural detectors measure token-transition surprisal geometry relative to modern autoregressive decoders rather than writing quality. Inspecting `Smaug-AI-Text-Detector-E4B`'s `config.json` confirmed its backbone is `google/gemma-4-E4B-it`. Chasing a detector score forces a small model to flatten vocabulary or inject web-crawl noise. I threw the detector reward in the trash and optimized strictly for prose craft and factual fidelity instead.

---

## 2. Fitting Native BF16 `Gemma-4-E4B` Training Inside `10.73 GB` of VRAM

I chose `google/gemma-4-E4B-it` as the editor backbone. At 8B total parameters with about 4.5B active parameters per token and a 262,144 vocabulary, Gemma 4 sounds less sterile out of the box than most small instruct checkpoints, and its 128K context window handles full-length Markdown sections without issue.

Training it locally in full BF16 precision on a 16 GB RTX 4080 inside WSL2 (which caps at 15 GiB of system RAM) took three pieces of memory surgery. The `google/gemma-4-E4B-it` safetensors file is 15.99 GB and includes vision and audio towers alongside a 5.64 GB per-layer token embedding table (`embed_tokens_per_layer`, `262144 x 42 x 256`). Calling `from_pretrained` naively triggers host-RAM and WDDM paging spikes. Instead, I instantiate text-only `Gemma4ForCausalLM` on PyTorch's `"meta"` device and stream only the language-model transformer layers (`9.29 GB`) directly to `"cuda"`.

I also offload the frozen `embed_tokens_per_layer` to pinned CPU memory. Because those 5.64 GB stay frozen during LoRA training, transferring only the indexed `(B, T, 42, 256)` slice per forward pass saves 5.64 GB of VRAM with negligible latency cost. Finally, materializing a full-sequence `(B, T, 262144)` FP32 logit tensor for cross-entropy or DPO log-probabilities eats about 3.6 GB of autograd memory. Computing loss and `grad_hidden` in detached 64-token chunks held peak BF16 Rank-16 LoRA training (`34.88M` trainable parameters across `q, k, v, o, gate, up, down`) at **`10.73 GB` VRAM**.

I trained two clean-room Apache-2.0 adapters on 131 deduplicated, URL-and-code-masked sections from 39 public posts and held out 5 unseen articles for evaluation. First, `adapter_sft` trained for 4 epochs learned surgical restraint: on already-clean prose, it produced only 0.3% word churn compared to 33.2% unprompted word churn on untuned `gemma-4-E4B-it`. Second, `adapter_dpo` trained for 2 epochs with 3-way on-policy DPO (`beta=0.22`) against three rejected distributions: raw AI-slop templates, residual-tell outputs from on-policy `adapter_sft`, and untuned `gemma-4-E4B-it` outputs that shattered sentences into robotic telegraphic staccato on **50% (`9/18`)** of held-out sections.

---

## 3. Why Weights Alone Tied `9-9`, and How the Neuro-Symbolic `v1.1` Harness Changed the Scoreboard

Blind frontier Gemini judges split the verdict when I ran raw `Gadsby-Gemma4 v1` (`adapter_dpo`, best-of-4 lint) against 18 strictly held-out worst-offender sections across 5 unseen Substack articles (`74` tells, `19` trailing `-ing` clauses, `58` unique URLs). Against untuned `gemma-4-E4B-it`, `v1` won `13W-1T-4L` (`75.0%`) with `18/18` adult register. On standard-length template sections, `v1` beat my published Substack originals `9/10` (`90%`). Across all 18 held-out sections, however, `v1` tied the originals `9W-0T-9L` (`50.0%`).

Inspecting those 9 losses exposed two structural failure modes that weights alone should never have been asked to solve. First, long investigative sections carried 9 to 12 legal, government, and UTM-tagged URLs, totaling `5,428` raw URL characters across the 18 sections. Generating long query strings token by token burned through the generation cap and truncated links in 3 sections. Second, applying aggressive whole-section DPO to an already cohesive 650-word policy argument (*America Tried to Contain China's AI*) introduced unnecessary paraphrasing drift even when only two sentences used ASCII `--` dashes.

Without retraining a single weight, I wrapped the dual adapters inside the **`v1.1` neuro-symbolic Markdown harness** (`cli/deslop.py`). The harness replaces fenced code blocks with `[[CODE_BLOCK_k]]` and standalone images, Markdown tables, HTML embeds, and blockquotes with `[[ASSET_BLOCK_k]]`. Before generation, it turns every hyperlink target into a short `u.gadsby/k` placeholder and reattaches deterministic anchor links on output. Structure-aware routing steers zero-tell sections straight to `passthrough` (`0.0%` word churn), sends slide-deck template walls to `adapter_dpo` (`structural_aggressive`), and splits cohesive multi-paragraph essays into `~230`-word windows where zero-tell paragraphs pass untouched and localized tells route through `adapter_sft` (`cohesive_surgical`). When newsletter callout headers are intentional (`--mode surgical`), the harness detaches bold prefixes like `**Detail:**`, `**ELI5:**`, `**Research Impact:**`, and `**Product Impact:**`, edits individual dirty paragraphs, and reattaches the prefixes verbatim afterward. A paragraph-window `DeBERTa-v3` NLI gate validates every candidate rewrite for bidirectional proposition entailment, lexical-window contradiction (`MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`), and numeric and acronym anchor recall.

Rerunning the 36-pair blind Gemini evaluation with the `v1.1` harness moved the scoreboard sharply across both the research checkpoint and the clean-room Apache-2.0 release weights. Every one of the 58 held-out URLs survived byte-for-byte (`18/18`) on the released Apache-2.0 weights. Eleven of 18 sections hit zero tells, and all 6 remaining error tells came from one section where the strict accept-or-keep-original safety gate retained the original verbatim (`0` error tells across all 16 edited sections). Mean `DeBERTa-v3` NLI fidelity reached `0.9648`. Blind Gemini critics preferred the released Apache-2.0 weights `16W-0T-2L` (`88.9%`, all 16 clear wins) over untuned `gemma-4-E4B-it` and `13W-2T-3L` (`77.8%`, 6 clear and 7 slight wins plus 2 identical-fallback ties) over my published originals. Because those 18 sections span 5 articles and harness iterations were developed against this split, treat them as development-held-out numbers rather than a large fresh external benchmark.

| Configuration | 100% URLs Intact | Remaining Tells (`err`/`warn`) | No-Harm Clean Churn | Blind Gemini Win vs. Original | Blind Gemini Win vs. Untuned `-it` |
|---|---:|---:|---:|---:|---:|
| Original Held-Out Substack Drafts | 18/18 | 74 (27/47) | n/a | n/a | n/a |
| Untuned `google/gemma-4-E4B-it` (greedy) | 14/18 | 39 (13/26) | 33.2% | n/a (50% staccato) | n/a |
| `Gadsby-Gemma4 v1` (research checkpoint, unmasked) | 15/18 | 7 (0/7) | 38.2% | 9W-0T-9L (50.0%) | 13W-1T-4L (75.0%) |
| `Gadsby-Gemma4 v1.1` (research checkpoint, masked) | 18/18 | 12 (0/12) | 0.0% | 16W-0T-2L (88.9%) | 17W-0T-1L (94.4%) |
| **`Gadsby-Gemma4 v1.1` (Released Apache-2.0 Weights)** | 18/18 | 19 (6/13) | 10.75% | 13W-2T-3L (77.8%) | 16W-0T-2L (88.9%) |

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

### Case B: Untuned Small Models Chop Prose and Drop Hyperlinks

Ask an untuned 4B-8B instruct model to "remove AI cliches" and it routinely chops prose into staccato fragments while dropping Markdown hyperlinks. On a held-out section of *Ten Agents Destroyed Production*, untuned `google/gemma-4-E4B-it` dropped the citation and chopped the prose into robotic fragments:

> A February 2026 Cambridge/MIT study examined the full index of AI agents. It found four agents publish agent-specific safety documentation. Four. Not four percent. Four agents total. Safety documentation defines what an organization expects an agent to do and not do. It details tested boundaries and failure modes.

Pass that same text through `Gadsby-Gemma4 v1.1` and the citation and inline code stay intact:

> [A February 2026 Cambridge/MIT study](https://harperfoley.com/blog/ai-agents-destroyed-production-zero-postmortems) examined their full index of AI agents and found that four of them publish agent-specific safety documentation. Four agents total. Four is not four percent. Safety documentation tells an organization what its agent will and won't do, what boundaries have been tested, and what the failure modes are. Without it, every deployment is a first deployment.

### Case C: Format-Preserving Surgical Mode on This Week's *The Checkpoint* (`--mode surgical`)

Some bold labels are deliberate structure. In my weekly newsletter *The Checkpoint*, `**Detail:**`, `**ELI5:**`, `**Research Impact:**`, `**Product Impact:**`, and `**Source:**` structure the publication.

Running `gadsby deslop --mode surgical` on this week's December 28, 2026 issue (`1,745` words with `21` tells, `4` participial `-ing` clauses, `21` hyperlinks, and `2` signed CloudFront figures) finished in three minutes. Twenty-two already-clean paragraphs passed through byte-for-byte untouched (`0.0%` churn) and kept every dry punchline verbatim, from *"Good luck finding the kid."* to *"Ticket closed."* and *"I'd like to see the other two hours, 59 minutes and change."* All `## 1.` through `## 6.` headings, callout labels, and `23/23` URLs and figures survived intact. Total word edit across the entire issue landed at `6.6%` (`0.9458` mean `DeBERTa-v3` NLI fidelity) and touched only the five paragraphs that had actual intensifiers or participial tack-ons plus normalizing `**Source:**` separators.

### Case D: Batch Repair Across My 10 Worst Offenders (`19,199` Words)

Running the batch harness across the top 10 highest-slop posts in my archive (`19,199` prose words total) used `--mode surgical` on the three *Checkpoint* newsletter issues and `--mode auto` on the seven standalone technical essays. Across all 10 articles, total `deslopper` tells dropped from `369` to `72` (`-80.5%`), error-tier tells fell from `178` to `12` (`-93.3%`, with four standalone essays reduced to a single residual warning), trailing `-ing` clauses fell by `60.0%` (`40 -> 16`), and all `63 / 63` (`100.0%`) hyperlinks survived verbatim while mean `DeBERTa-v3` NLI fidelity held at `0.9198`.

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

`pip install gadsby` installs the lightweight CLI and CPU-only linter (`pyyaml` only, no GPU required). To run `gadsby deslop` rewrites, pair the CLI with the Apache-2.0 GGUFs (via local Ollama `127.0.0.1:11434`, LM Studio, or `llama-server`) or `pip install "gadsby[cuda]"` with the dual-LoRA adapters on Hugging Face:

```bash
# 0. Install the CLI + CPU linter (pyyaml only)
pip install gadsby

# 1. Fast CPU-only slop audit (<100ms, no GPU)
gadsby lint ./posts --top 10

# 2. Download the Q4_K_M GGUFs + Modelfiles from huggingface.co/anthonym21/gadsby-gemma4-v1
#    and register them with Ollama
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
- PyPI CLI (`pip install gadsby`): [pypi.org/project/gadsby](https://pypi.org/project/gadsby/)
- Source code: [github.com/anthony-maio/gadsby](https://github.com/anthony-maio/gadsby)

*Dogfooding note: I ran the first draft of this post through Gadsby itself. It dissolved every numbered bold-lead list in Sections 1 through 3 into clean paragraphs, and also immediately exposed a real edge case: before today's patch, the AST shield masked code fences, tables, images, and URLs, but not Markdown blockquotes (`>`), so Gadsby dutifully "repaired" the quoted Before specimen in Case A. Blockquotes are now shielded verbatim in `v1.1.1`.*
