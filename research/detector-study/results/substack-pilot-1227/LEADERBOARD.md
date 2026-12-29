# `anthonymaio.substack.com` — 82-Post Slop Forensics & Leaderboard

- **Posts analyzed:** `82` (`73` substantive prose essays `>=350` words; **`183,109`** prose words excluding code blocks)
- **Total deterministic `deslopper` tells found:** **`992`** + **`195`** trailing `-ing` participial tack-ons
- **Whole-post splits:** `{'frozen_eval_holdout': 12, 'voice_reference_clean': 10, 'train_rewrite_pool': 50, 'short_or_media_skip': 9, 'taste_lock_showcase': 1}`

## 1. Corpus-Wide Top Slop Tells Across All 82 Posts

| Rank | Tell (`jv-k/deslopper`) | Total Hits Across Archive |
|---:|---|---:|
| 1 | `em-dash` | **204** |
| 2 | `semicolon` | **188** |
| 3 | `vague-intensifier` | **81** |
| 4 | `bold-bullet-lead` | **80** |
| 5 | `filler-verb` | **72** |
| 6 | `strong-intensifier` | **54** |
| 7 | `negation-pivot` | **44** |
| 8 | `marketing-adjective` | **39** |
| 9 | `abstract-metaphor` | **37** |
| 10 | `unicode-arrow` | **25** |
| 11 | `negative-listing` | **18** |
| 12 | `mic-drop` | **17** |
| 13 | `importance-flag` | **14** |
| 14 | `claude-figurative` | **14** |
| 15 | `trailing-participle` | **10** |
| 16 | `overreach` | **8** |
| 17 | `false-suspense` | **8** |
| 18 | `emphasis-crutch` | **7** |

## 2. Top 15 Worst Slop Offenders (Prime Candidates for Before/After Repair)

| Rank | Date | Title | Prose Words | Tells (`err`/`warn`) | Trailing `-ing` | **Slop Score / 1kw** | Split | Top Tells |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | 2026-03-14 | [Your Model Doesn’t Need to Re-Read the Document](https://anthonymaio.substack.com/p/your-model-doesnt-need-to-re-read) | 790 | **23** (13/10) | **1** | **36.71** | `train_rewrite_pool` | `em-dash`(13), `bold-bullet-lead`(3), `semicolon`(1), `abstract-metaphor`(1) |
| 2 | 2026-03-21 | [The Checkpoint: Mar 21, 2026](https://anthonymaio.substack.com/p/the-checkpoint-mar-21-2026) | 3,174 | **74** (53/21) | **0** | **27.8** | `frozen_eval_holdout` | `em-dash`(53), `abstract-metaphor`(7), `semicolon`(5), `strong-intensifier`(2) |
| 3 | 2026-03-13 | [The Checkpoint: Friday, March 13th, 2026](https://anthonymaio.substack.com/p/the-checkpoint-friday-march-13th) | 2,272 | **56** (35/21) | **0** | **27.07** | `train_rewrite_pool` | `em-dash`(35), `vague-intensifier`(6), `semicolon`(4), `boldface-overuse`(3) |
| 4 | 2026-03-10 | [How to Actually Code With Agents](https://anthonymaio.substack.com/p/how-to-actually-code-with-agents) | 3,588 | **73** (47/26) | **7** | **26.63** | `train_rewrite_pool` | `em-dash`(47), `unicode-arrow`(7), `vague-intensifier`(3), `false-suspense`(2) |
| 5 | 2026-02-28 | [CoDA-GQA-L: How We Compressed the KV Cache 9.5x on Mistral-7B With Only 23.5% Perplexity Overhead](https://anthonymaio.substack.com/p/coda-gqa-l-how-we-compressed-the) | 1,754 | **38** (0/38) | **2** | **25.91** | `train_rewrite_pool` | `bold-bullet-lead`(27), `semicolon`(5), `unicode-arrow`(2), `business-jargon`(1) |
| 6 | 2026-02-24 | [The Map Is Not the Territory](https://anthonymaio.substack.com/p/the-map-is-not-the-territory) | 2,025 | **30** (10/20) | **3** | **18.05** | `taste_lock_showcase` | `em-dash`(10), `bold-bullet-lead`(5), `semicolon`(3), `marketing-adjective`(2) |
| 7 | 2026-03-17 | [Getting Started with NemoClaw on Windows (WSL2)](https://anthonymaio.substack.com/p/getting-started-with-nemoclaw-on) | 869 | **10** (7/3) | **0** | **14.38** | `train_rewrite_pool` | `em-dash`(7), `bold-bullet-lead`(1), `filler-verb`(1), `mic-drop`(1) |
| 8 | 2026-03-11 | [Your Agent Has Amnesia](https://anthonymaio.substack.com/p/your-agent-has-amnesia) | 3,691 | **39** (0/39) | **1** | **13.51** | `train_rewrite_pool` | `bold-bullet-lead`(12), `unicode-arrow`(9), `filler-verb`(5), `strong-intensifier`(4) |
| 9 | 2026-03-12 | [The Recursive Developer](https://anthonymaio.substack.com/p/the-recursive-developer) | 4,414 | **36** (3/33) | **7** | **11.36** | `train_rewrite_pool` | `abstract-metaphor`(12), `unicode-arrow`(5), `negation-pivot`(4), `em-dash`(3) |
| 10 | 2026-03-05 | [The Checkpoint - March 5, 2026](https://anthonymaio.substack.com/p/the-checkpoint-march-5-2026) | 2,645 | **23** (0/23) | **8** | **11.3** | `frozen_eval_holdout` | `semicolon`(8), `marketing-adjective`(3), `strong-intensifier`(3), `abstract-metaphor`(2) |
| 11 | 2026-03-09 | [Agentic Development Workflows](https://anthonymaio.substack.com/p/agentic-development-workflows) | 2,037 | **15** (0/15) | **4** | **10.53** | `train_rewrite_pool` | `abstract-metaphor`(3), `filler-verb`(3), `semicolon`(2), `marketing-adjective`(2) |
| 12 | 2026-04-02 | [Project Capybara: What the Claude Mythos Leak Actually Tells Us](https://anthonymaio.substack.com/p/project-capybara-what-the-claude) | 1,596 | **14** (0/14) | **4** | **9.99** | `train_rewrite_pool` | `vague-intensifier`(7), `marketing-adjective`(4), `filler-verb`(1), `abstract-metaphor`(1) |
| 13 | 2026-07-29 | [The Cheapest Model Is the Most Expensive Way to Run Hermes](https://anthonymaio.substack.com/p/the-cheapest-model-is-the-most-expensive) | 1,675 | **14** (0/14) | **0** | **8.93** | `train_rewrite_pool` | `bold-bullet-lead`(8), `semicolon`(3), `abstract-metaphor`(1), `invented-concept-label`(1) |
| 14 | 2026-03-25 | [Live Blogging the OpenAI Parameter Golf Challenge](https://anthonymaio.substack.com/p/live-blogging-the-openai-parameter) | 1,496 | **10** (3/7) | **1** | **8.52** | `frozen_eval_holdout` | `strong-intensifier`(3), `em-dash`(3), `narrative-pivot`(1), `marketing-adjective`(1) |
| 15 | 2026-02-26 | [AI Product Engineering: Why Surface Level-Safety Won’t Scale](https://anthonymaio.substack.com/p/ai-product-engineering-why-surface) | 1,946 | **12** (6/6) | **2** | **8.4** | `train_rewrite_pool` | `em-dash`(6), `marketing-adjective`(2), `vague-intensifier`(1), `rhetorical-self-answer`(1) |

## 3. Top 10 Cleanest Authentic Voice Posts (Target Voice Reference Tier)

| Rank | Date | Title | Prose Words | Tells | Trailing `-ing` | **Slop Score / 1kw** | WordLen / `>=8ch%` |
|---:|---|---|---:|---:|---:|---:|---:|
| 1 | 2026-03-25 | [Sixty Thousand Kernels](https://anthonymaio.substack.com/p/sixty-thousand-kernels) | 1,483 | 0 | 0 | **0.0** | 4.797 / 16.51% |
| 2 | 2026-04-05 | [Return to the Competition](https://anthonymaio.substack.com/p/return-to-the-competition) | 1,998 | 0 | 1 | **0.55** | 4.784 / 15.22% |
| 3 | 2026-10-26 | [Uncensored AI: How Abliteration Works in 5 Minutes](https://anthonymaio.substack.com/p/uncensored-ai-how-abliteration-works) | 662 | 2 | 0 | **1.21** | 4.392 / 10.41% |
| 4 | 2026-06-03 | [Why it’s Time to Build On Chinese Models](https://anthonymaio.substack.com/p/why-its-time-to-build-on-chinese) | 2,380 | 4 | 1 | **1.49** | 4.626 / 13.11% |
| 5 | 2026-03-26 | [OpenAI’s Parameter Golf Challenge Day 6: The Pod Lottery](https://anthonymaio.substack.com/p/openais-parameter-golf-challenge) | 1,645 | 2 | 0 | **1.52** | 4.923 / 17.15% |
| 6 | 2026-03-30 | [The Checkpoint: Mar 30, 2026](https://anthonymaio.substack.com/p/the-checkpoint-mar-30-2026) | 1,655 | 3 | 0 | **1.75** | 4.529 / 7.84% |
| 7 | 2026-07-15 | [America Built a Cage Around the Melting Pot](https://anthonymaio.substack.com/p/america-built-a-cage-around-the-melting) | 3,912 | 7 | 2 | **1.93** | 4.54 / 12.47% |
| 8 | 2026-04-23 | [GPT-5.5, through the eyes of people actually using it](https://anthonymaio.substack.com/p/gpt-55-through-the-eyes-of-people) | 1,182 | 1 | 1 | **1.99** | 4.907 / 17.11% |
| 9 | 2026-03-05 | [Structure-Aware Tokenization for JSON](https://anthonymaio.substack.com/p/structure-aware-tokenization-for) | 1,212 | 2 | 0 | **2.06** | 4.77 / 14.37% |
| 10 | 2026-09-23 | [Honest About Uncertainty: I Tried to Rebuild Jev’s RLCD From a Blog Post](https://anthonymaio.substack.com/p/honest-about-uncertainty-i-tried) | 4,292 | 11 | 1 | **2.07** | 4.531 / 12.51% |
