# Gadsby Research Notes, Paper Outline & `gadsby.making-minds.ai` Blueprint

Preserved research record covering the empirical findings, negative results, memory engineering, held-out ablations, self-hosting architecture, and portfolio showcase plan for **Gadsby** (`gadsby.making-minds.ai`).

---

## 1. Core Research Narrative (Paper & Flagship Substack Article)

### Working Title Ideas
1. *The Humanizer Paradox: Why Optimizing Against AI Detectors Wrecks Prose, and How We Trained an 8B Local Editor Instead*
2. *Gadsby: Neuro-Symbolic Markdown Deslopping Without Register Collapse*

### Empirical Arc (Four Controlled Phases)

#### Phase 1: The Detector-Optimization Paradox (Negative Result Worth Publishing)
- **Setup:** Tested four neural AI detectors locally (`Ouroboros 1.7B`, `Smaug-AI-Text-Detector-E4B`, `EditLens RoBERTa-large`, and `Desklib v1.01`) across `15` frozen multi-genre AI passages (`reviews`, `journalism`, `expository science`, `fiction`), `30` high-craft pre-2021 human baselines (`15` out-of-sample pre-2021 published prose + `15` `EditLens` high-craft human), detector-optimized `Qwen3-1.7B` LoRA (`sft17b_v2`), base-model few-shot recasting (`google/gemma-4-E4B`), and frontier high-craft deslopping.
- **Finding 1A (Pre-2021 Human Prose Passes at *Higher* Complexity):** All `30/30` authentic pre-2021 high-craft human passages scored `Human` (`0.0%` Ouroboros AI, `0.2%–3.3%` Smaug AI) despite **higher** lexical complexity (`25.6%` words `>=8` chars) than AI drafts.
- **Finding 1B (Detector Optimization Collapses Register):** Optimizing a small model directly against detector rewards (`sft17b_v2`) collapsed `>=8`-character vocabulary by **`-37%`**, flagged `52/56` times on a deterministic anti-dumbing-down guardrail and `5/5 (100%)` as elementary in strictly blind Gemini audits. Base-model few-shot recasting (`gemma-4-E4B` base) achieved partial detector flips only when injecting raw web-crawl header artifacts (`"10/10."`, `"5 Star Hotel..."`).
- **Finding 1C (Backbone Discovery):** Inspecting `abacusai/Smaug-AI-Text-Detector-E4B`'s `config.json` revealed `"base_model": "google/gemma-4-E4B-it"`.
- **Finding 1D (Decoupling Craft from Surprisal Geometry):** Removing `100%` of human-audible lexical and syntactic slop (`deslopper` + Kasa et al. `arXiv:2612.41139` rules) won **`80%–100%`** blind craft preference over original AI prose while still scoring `83%–95%` AI on neural detectors (`results/deslopper-pilot-1227/RESULTS.md`). Neural detectors score token-transition surprisal geometry rather than editorial quality.

#### Phase 2: Bilingual Signal Inside an Author's Own Corpus (`anthonymaio.substack.com`)
- Ingested all **82 published Substack articles (`183,109` prose words)** and audited every paragraph with 55 `jv-k/deslopper` rules (`recommended` + `aggressive` presets) plus syntactic forensics (`[a-z]{3,}ing` trailing participials, sentence-length `rhythm_cv`, opening diversity, nominalization density).
- Discovered a sharp internal split: older AI-assisted posts carried **`992` `deslopper` tells + `195` trailing `-ing` clauses** (peaking at `36.71` slop/1kw on `#1` offender `your-model-doesnt-need-to-re-read`), whereas pure hand-written posts like *Sixty Thousand Kernels* (`1,483` words) carried **`0` `deslopper` tells and `0` trailing `-ing` clauses (`0.00` slop/1kw)** (`results/substack-pilot-1227/LEADERBOARD.md`).
- **Epistemic Hedge Rule:** Blind audits revealed that stripping promotional hype (*"about to change the RAG paradigm"*) improves technical credibility, whereas hardening scientific or empirical hedges (*"often"*, *"may"*, *"suggests"*, *"roughly"*) harms accuracy and must be prohibited in training targets.

#### Phase 3: Consumer-GPU Memory Engineering (`Gemma-4-E4B` BF16 Training in `10.73 GB` VRAM)
- `google/gemma-4-E4B-it` (`8B` total / `~4.5B` active parameters, `262,144` vocabulary) ships as a `15.99 GB` safetensors checkpoint where `5.64 GB` is the sparse per-layer token embedding table `embed_tokens_per_layer` (`262144 x 42 x 256`) and layers `24..41` share KV projections.
- To train native BF16 Rank-16 LoRA (`34.88M` trainable params) on a `16 GB` RTX 4080 inside a `15 GiB` RAM WSL limit with zero quantization and zero PCIe WDDM thrashing:
  1. Initialized text-only `Gemma4ForCausalLM` on `"meta"` device and streamed transformer layer weights (`9.29 GB`) straight from `safe_open` to `"cuda"`.
  2. Kept frozen `embed_tokens_per_layer` (`5.64 GB`) in CPU RAM via `_CpuPLEWrapper`.
  3. Replaced full-sequence `(B, T, 262144)` fp32 logit materialization (`~3.6 GB` autograd retention) with a **detached 64-token chunked `lm_head` backward bridge** for both SFT cross-entropy and DPO sequence log-probabilities, holding peak training VRAM at **`10.73 GB`** (`~1.8s–2.1s/step`).

#### Phase 4: Why Weights Alone Aren't Enough (`v1` -> `v1.1` Held-Out Ablation)
- Evaluated on **18 strictly held-out Worst-Offender sections across 5 unseen Substack articles** (`74` tells, `19` trailing `-ing` clauses, `58` unique URLs) + **4 unseen `0`-tell no-harm sections**:
  - **Untuned `google/gemma-4-E4B-it`:** Only `3/18` zero-tell clean (`best-of-4`), dropped URLs on `4/18` sections, churned `33.2%` of words on already-clean prose, and shattered sentences into robotic telegraphic staccato on **`9/18` (`50%`)** sections.
  - **`Gadsby-Gemma4 SFT` (Rank-16 LoRA):** Mastered surgical restraint (`0.3%` churn on clean prose) and eliminated `100%` of error tells (`27 -> 0`), but left structural templates (`**Detail:** / **ELI5:**`) partially intact (`15.5%` mean edit).
  - **`Gadsby-Gemma4 v1` (SFT + 3-Way On-Policy DPO):** Cut total tells by `90.5%` (`74 -> 7`), scored `18/18` adult register (`0/18` staccato/dumbed-down), beat untuned `-it` `13W–1T–4L`, and won `9/10` (`90%`) on standard-length template sections—but finished `9W–0T–9L` overall vs. Original because long investigative essays with 8–12 query-string URLs hit token truncation or over-rewrote already-cohesive analytical prose.
  - **`Gadsby-Gemma4 v1.1` (Lossless URL/Code/Table Masking + Structure-Aware Dual-Adapter Router + Paragraph-Window `DeBERTa-v3` NLI):** Without retraining, lifted URL preservation to **`18/18` (`100%`)**, dropped no-harm churn to **`0.0%`**, cut blind `factual_loss` from `4/18 -> 1/18`, and jumped blind preference to **`16W–0T–2L` (`88.9%`) vs. Original** and **`17W–0T–1L` (`94.4%`) vs. Untuned `gemma-4-E4B-it`** (`results/gadsby-gemma4-v1/RESULTS.md`).

---

## 2. `gadsby.making-minds.ai` Portfolio Page Blueprint

Designed to sit alongside `mnemos.making-minds.ai` and `cartograph.making-minds.ai`:

1. **Hero Section:**
   - **Tagline:** *Gadsby — Local Neuro-Symbolic Prose Editor & Markdown Slop Linter.*
   - **Subhead:** *Turns LLM brochure drafts into crisp, zero-tell practitioner Markdown without dumbing down vocabulary or breaking code fences, tables, and citations. Built on `Gemma-4-E4B`, Apache-2.0 licensed, runs locally in `<10 GB` VRAM or via Ollama.*
   - **Primary CTAs:** `Try Interactive Before/After` · `GitHub & CLI` · `Hugging Face Weights` · `Read the Paper / Study`
2. **Interactive Before / After Showcase Widget (Top Fold):**
   -Post selector tabs curated from your real Substack repairs (*Neural DB / Re-Read*, *The Map Is Not the Territory*, *The 80/20 Lie*, *The Checkpoint*, *Ten Agents Destroyed Production*).
   - Toggle pills highlighting removed tells in red on the left (`negation-pivot`, `em-dash`, `bold-bullet wall`, `trailing -ing`) vs. cohesive repaired Markdown + live telemetry badges (`Tells: 20 -> 1`, `URLs: 6/6`, `NLI Fidelity: 0.92`, `Register: Adult`).
3. **"Why Gadsby Doesn't Game AI Detectors" Visual Card:**
   - Side-by-side 3-card comparison on the same paragraph:
     1. *Raw Frontier LLM Draft* (brochure clichés + trailing `-ing`),
     2. *Detector-Optimized "Humanizer"* (`0%` detector score, kindergarten vocabulary collapse `-37%`),
     3. *Gadsby-Gemma4 v1.1* (`77.8%` blind Gemini critic win rate vs. original and `88.9%` vs. untuned `-it` on released Apache-2.0 weights; full technical register preserved).
4. **Architecture Strip (3-Stage Diagram):**
   - `1. Lossless Markdown AST Masker (URLs, Code, Tables, Images)` -> `2. Structure-Aware Dual LoRA Router (Passthrough / Surgical SFT / Aggressive 3-Way DPO)` -> `3. Deslopper + DeBERTa-v3 NLI Verifier`.
5. **3-Tab "Run Locally in 60 Seconds" Quickstart:**
   - **Tab A — Ollama (Easiest, Mac/Windows/Linux, Zero Python Setup Beyond CLI):**
     ```bash
     ollama pull anthonymaio/gadsby
     uvx gadsby deslop post.md --backend ollama --report-html review.html
     ```
   - **Tab B — LM Studio / `llama.cpp` Server (OpenAI-Compatible Local Server):**
     ```bash
     uvx gadsby deslop post.md --backend openai-compat --api-base http://localhost:1234/v1
     ```
   - **Tab C — Native CUDA Dual-LoRA + DeBERTa-v3 NLI (Peak Fidelity on 16 GB+ GPU):**
     ```bash
     gadsby deslop posts/ -o repaired/ --hf-repo anthonymaio/gadsby-gemma4-v1 --sort-worst --limit 10
     ```

---

## 3. Key Artifacts Index in This Repository

- **Detector & Register Study (`15`-Passage Multi-Genre Pilot):** `research/detector-study/results/deslopper-pilot-1227/{RESULTS.md,review.html}`
- **82-Post Substack Slop Leaderboard & 2-Post Taste-Lock Showcase:** `research/detector-study/results/substack-pilot-1227/{LEADERBOARD.md,RESULTS.md,review.html}`
- **Held-Out `v1` vs. `v1.1` Ablation Report & 4-Way Interactive Viewer:** `research/detector-study/results/gadsby-gemma4-v1/{RESULTS.md,review.html}`
- **Production CLI & Multi-Backend Engine:** `cli/deslop.py`, `cli/backends.py`, `cli/main.py`
- **Hugging Face Model Card (`0.00` slop/1kw) & Provenance Staging Tool:** `docs/huggingface/MODEL_CARD.md`, `tools/stage_hf_release.py`
- **Clean-Room Apache-2.0 Training Scripts:** `tools/build_apache2_masked_sft.py`, `tools/train_apache2_clean.py`
