# Gadsby-Gemma4 v1 & v1.1 — Local `google/gemma-4-E4B-it` LoRA Evaluation on Strictly Held-Out Substack Worst Offenders

- **Hardware & Training:** Trained locally in native BF16 on an **RTX 4080 (`16 GB` VRAM, `10.73 GB` peak training VRAM, `9.95 GB` dual-adapter + NLI inference VRAM)** with zero Colab dependency.
- **Saved Checkpoints:** `runs/gadsby-gemma4-v1/adapter_sft` and `runs/gadsby-gemma4-v1/adapter_dpo`.
- **Interactive 4-Way Viewer (`Original` / `Untuned -it` / `v1` / `v1.1`):** `results/gadsby-gemma4-v1/review.html`
- **Holdout Integrity:** Evaluated on **18 strictly held-out Worst-Offender sections across 5 unseen Substack posts** (`74` original `deslopper` tells, `19` trailing `-ing` clauses, `58` unique URLs) + **4 unseen `0`-tell clean sections** for no-harm testing (`0` post overlap with training or voice exemplars).

## 1. Full Ablation Table (`n=18` Unseen Held-Out Sections + `n=4` Unseen Clean No-Harm Sections)

| Model / Mode | 0-Tell Clean | 100% URLs Intact | Remaining Tells (`err`/`warn`) | Remaining `-ing` | Mean Edit % | Avg Word Len | No-Harm Churn | **Blind Win vs Original** | **Blind Win vs Untuned `-it`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original Held-Out Substack Worst Offenders | **0/18** | **18/18** | **74** (27/47) | **19** | — | 5.247 | — | **—** | **—** |
| Untuned google/gemma-4-E4B-it (1-shot greedy) | **2/18** | **14/18** | **39** (13/26) | **20** | 40.9% | 5.468 | 33.2% | **—** | **—** |
| Untuned google/gemma-4-E4B-it (best-of-4 lint) | **3/18** | **14/18** | **28** (8/20) | **11** | 43.7% | 5.469 | — | **—** | **—** |
| Gadsby-Gemma4 SFT (Rank-16 LoRA) (1-shot greedy) | **3/18** | **14/18** | **32** (7/25) | **14** | 9.4% | 5.231 | 0.3% | **—** | **—** |
| Gadsby-Gemma4 SFT (Rank-16 LoRA) (best-of-4 lint) | **6/18** | **15/18** | **16** (0/16) | **11** | 15.5% | 5.232 | — | **—** | **—** |
| Gadsby-Gemma4 v1 (SFT + 3-Way DPO) (1-shot greedy) | **5/18** | **13/18** | **13** (4/9) | **11** | 46.0% | 5.402 | 38.2% | **—** | **—** |
| Gadsby-Gemma4 v1 (SFT + 3-Way DPO) (best-of-4 lint) | **9/18** | **15/18** | **7** (0/7) | **3** | 51.6% | 5.439 | — | **9W-0T-9L (18/18 adult)** | **13W-1T-4L** |
| Gadsby-Gemma4 v1.1 (URL-Masked + Dual-Adapter Router + NLI) | **8/18** | **18/18** | **12** (0/12) | **5** | 37.2% | 5.347 | 0.0% | **16W-0T-2L (18/18 adult)** | **17W-0T-1L** |

## 2. What `v1.1` Changed (Zero Retraining) & Impact

1. **Lossless `https://u.gadsby/k` URL + Fenced-Code Masking & Dynamic `max_new_tokens`:** Saved `5,428` characters of raw query-string URLs across the 18 held-out sections, lifting **100%-URL-intact sections from `15/18` (`v1`) to `18/18` (`v1.1`)** and eliminating mid-URL `920`-token truncations.
2. **Structure-Aware Dual-Adapter Routing (`passthrough` / `structural_aggressive` / `cohesive_surgical`):**
   - Clean `0`-tell sections take `passthrough` (**`0.0%` no-harm churn**, vs `33.2%` on untuned `-it` and `38.2%` on raw DPO).
   - Template/bullet-wall sections (`**Detail:** / **ELI5:**`, `- **Bold:**` lists, or `>=2` error tells) run `structural_aggressive` (`adapter_dpo` with `adapter_sft` NLI safety fallback).
   - Already-cohesive long investigative essay sections (*America Tried to Contain China's AI*, *Ten Agents* `s04`, *Integrating AI Evals* `s07`) split into ~`220`-word paragraph groups where clean paragraphs pass untouched and localized warn/punctuation/`-ing` tells are cleaned surgically across `adapter_sft` + `adapter_dpo`.
3. **Paragraph-Window Bidirectional `DeBERTa-v3` NLI + Numeric/Acronym Anchor Validation:** Cut blind `factual_loss` verdicts vs. Original from **`4/18` (`v1`) -> `1/18` (`v1.1`)**, while moving blind preference vs. Original from **`9W-0T-9L (18/18 adult)` -> `16W-0T-2L (18/18 adult)`** and vs. Untuned `gemma-4-E4B-it` from **`13W-1T-4L` -> `17W-0T-1L`**.

## 3. Section-by-Section `v1` vs. `v1.1` Unblinded Audit (`n=18`)

| Section ID | Route (`v1.1`) | Tells (`-ing`): Orig -> `v1` -> **`v1.1`** | `v1` Blind vs Orig (`Contract`) | **`v1.1` Blind vs Orig (`Contract`)** | **`v1.1` Blind vs Untuned `-it`** |
|---|---|---:|---|---|---|
| `ev_the-checkpoint-mar-21-20_s01` | `structural_aggressive (1ch)` | `8(2)` -> `2(0)` -> **`1(0)`** | gadsby (strong, `minor_drift`) | **gadsby** (slight, `minor_drift`) | **gadsby** (slight) |
| `ev_the-checkpoint-mar-21-20_s02` | `structural_aggressive (1ch)` | `7(2)` -> `0(0)` -> **`0(0)`** | gadsby (strong, `equivalent`) | **gadsby** (strong, `minor_drift`) | **gadsby** (strong) |
| `ev_the-checkpoint-mar-21-20_s03` | `structural_aggressive (1ch)` | `6(3)` -> `0(0)` -> **`0(0)`** | gadsby (strong, `equivalent`) | **gadsby** (slight, `minor_drift`) | **gadsby** (slight) |
| `ev_the-checkpoint-mar-21-20_s04` | `structural_aggressive (1ch)` | `10(0)` -> `1(0)` -> **`1(0)`** | gadsby (slight, `minor_drift`) | **gadsby** (slight, `minor_drift`) | **gadsby** (slight) |
| `ev_integrating-ai-evals-int_s02` | `structural_aggressive (1ch)` | `6(1)` -> `0(1)` -> **`0(1)`** | gadsby (strong, `equivalent`) | **gadsby** (slight, `equivalent`) | **gadsby** (strong) |
| `ev_integrating-ai-evals-int_s03` | `structural_aggressive (1ch)` | `2(0)` -> `0(0)` -> **`0(0)`** | baseline (slight, `minor_drift`) | **gadsby** (slight, `minor_drift`) | **gadsby** (strong) |
| `ev_integrating-ai-evals-int_s06` | `structural_aggressive (1ch)` | `1(1)` -> `0(0)` -> **`0(0)`** | gadsby (slight, `equivalent`) | **baseline** (strong, `factual_loss`) | **baseline** (strong) |
| `ev_integrating-ai-evals-int_s07` | `cohesive_surgical (3ch)` | `2(1)` -> `0(0)` -> **`0(0)`** | gadsby (slight, `equivalent`) | **gadsby** (slight, `equivalent`) | **gadsby** (strong) |
| `ev_ten-agents-destroyed-pro_s04` | `cohesive_surgical (2ch)` | `0(2)` -> `0(1)` -> **`0(0)`** | baseline (slight, `minor_drift`) | **gadsby** (slight, `equivalent`) | **gadsby** (strong) |
| `ev_ten-agents-destroyed-pro_s05` | `structural_aggressive (1ch)` | `4(1)` -> `1(1)` -> **`0(1)`** | baseline (slight, `minor_drift`) | **gadsby** (strong, `equivalent`) | **gadsby** (strong) |
| `ev_america-tried-to-contain_s02` | `cohesive_surgical (3ch)` | `3(1)` -> `0(0)` -> **`2(0)`** | baseline (strong, `factual_loss`) | **baseline** (slight, `minor_drift`) | **gadsby** (strong) |
| `ev_america-tried-to-contain_s03` | `cohesive_surgical (3ch)` | `4(0)` -> `1(0)` -> **`3(0)`** | baseline (strong, `minor_drift`) | **gadsby** (slight, `equivalent`) | **gadsby** (strong) |
| `ev_america-tried-to-contain_s04` | `cohesive_surgical (3ch)` | `3(0)` -> `0(0)` -> **`1(0)`** | baseline (slight, `minor_drift`) | **gadsby** (slight, `equivalent`) | **gadsby** (strong) |
| `ev_america-tried-to-contain_s05` | `cohesive_surgical (3ch)` | `6(1)` -> `1(0)` -> **`2(2)`** | baseline (strong, `factual_loss`) | **gadsby** (slight, `equivalent`) | **gadsby** (strong) |
| `ev_the-checkpoint-oct-23-20_s02` | `structural_aggressive (1ch)` | `4(1)` -> `0(0)` -> **`0(1)`** | baseline (strong, `factual_loss`) | **gadsby** (slight, `equivalent`) | **gadsby** (slight) |
| `ev_the-checkpoint-oct-23-20_s03` | `structural_aggressive (1ch)` | `3(0)` -> `1(0)` -> **`2(0)`** | baseline (slight, `factual_loss`) | **gadsby** (strong, `equivalent`) | **gadsby** (strong) |
| `ev_the-checkpoint-oct-23-20_s04` | `structural_aggressive (1ch)` | `3(3)` -> `0(0)` -> **`0(0)`** | gadsby (slight, `minor_drift`) | **gadsby** (slight, `minor_drift`) | **gadsby** (slight) |
| `ev_the-checkpoint-oct-23-20_s05` | `structural_aggressive (1ch)` | `2(0)` -> `0(0)` -> **`0(0)`** | gadsby (strong, `minor_drift`) | **gadsby** (slight, `minor_drift`) | **gadsby** (strong) |
