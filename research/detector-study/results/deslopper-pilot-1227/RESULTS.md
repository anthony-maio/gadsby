# Deslopper + Gemini High-Craft 15-Passage Pilot (Dec 27, 2026)

## 1. Do Open Detectors Falsely Flag Well-Written Pre-2023 Human Prose?

| Cohort (n=15 each, 3/genre) | Ouroboros 1.7B Human (mean AI%) | Smaug E4B Human (mean AI%) | Open Pangram RoBERTa Human (mean AI%) | Desklib Human (mean AI%) | Unanimous 3-of-3 Human | Mean Tells / `-ing` | WordLen / `>=8ch%` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **H2: Pre-2021 Published Human** *(out-of-sample 2003-2019)* | **15/15** (0.0%) | **15/15** (0.18%) | **13/15** (11.91%) | **11/15** (26.36%) | **13/15** | 0.67 / 0.47 | 4.83 / 15.87% |
| **H1: EditLens High-Craft Human** *(high-register adult)* | **15/15** (0.0%) | **15/15** (3.27%) | **10/15** (22.65%) | **11/15** (30.01%) | **10/15** | 0.47 / 0.07 | 5.39 / 25.59% |
| **Pilot 15 Frozen AI Originals** | **0/15** (95.29%) | **0/15** (96.04%) | **0/15** (95.01%) | **0/15** (96.85%) | **0/15** | 1.33 / 1.27 | 5.17 / 19.56% |

## 2. Blind Gemini Critic Calibration & High-Craft Deslopping Audit

- **Calibration on 5 blinded `sft17b_v2` controls** (mixed randomly into the 35 shuffled A/B pairs): the Blind Gemini Critic flagged **`5/5`** as dumbed-down, preferred the original AI draft on **`5/5`**, and passed **`0/5`**.

| Arm (15 frozen passages) | Med Edit % | Craft Floor Pass | Blind Meaning Intact | Blind Adult Register | Blind Prose >= Orig (Prefer Rev) | **Full Verified Clean** |
|---|---:|---:|---:|---:|---:|---:|
| `sft17b_v2` *(old poisoned distillation)* | 61.0% | **0/14** | — | 0/5 *(ctrl)* | 0/5 *(ctrl)* | **0/14** |
| `Deslopper Surgical` *(1-shot Gemini)* | 32.6% | **15/15** | **13/15** | **15/15** | **12/15** (12 prefer rev) | **11/15** |
| `Deslopper Editorial` *(5-pass 1-shot Gemini)* | 64.4% | **15/15** | **9/15** | **15/15** | **9/15** (9 prefer rev) | **7/15** |

## 3. Detector Transfer Without Dumbing Down (Held-Out Ouroboros + Smaug + RoBERTa)

| Arm | Ouroboros Human (mean AI%) | Smaug Human (mean AI%) | RoBERTa Human (mean AI%) | Raw 3-of-3 Human | **Verified Clean + Ouro Human** | **Verified Clean + 3-of-3 Human** | WordLen / `>=8ch%` | Tells / `-ing` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pilot 15 AI Originals | **0/15** (95.29%) | **0/15** (96.04%) | **0/15** (95.01%) | **0/15** | — | — | 5.17 / 19.56% | 1.33 / 1.27 |
| `sft17b_v2` *(dumbed-down baseline)* | **9/14** (35.71%) | **13/14** (7.29%) | **11/14** (25.77%) | **8/14** | **0/14** | **0/14** | 4.53 / 11.7% | 0.29 / 0.21 |
| `Deslopper Surgical` *(zero detector peeking)* | **0/15** (100.0%) | **0/15** (95.49%) | **1/15** (93.23%) | **0/15** | **0/15** | **0/15** | 5.14 / 18.19% | 0.0 / 0.07 |
| `Deslopper Editorial` *(zero detector peeking)* | **2/15** (83.33%) | **0/15** (93.4%) | **0/15** (93.24%) | **0/15** | **1/15** | **0/15** | 5.29 / 19.41% | 0.0 / 0.07 |
| `Best-of-2 High-Craft` *(Smaug+RoBERTa -> Held-out Ouro)* | **1/15** (93.33%) | **0/15** (93.45%) | **0/15** (93.45%) | **0/15** | **1/15** | **0/15** | 5.19 / 18.8% | 0.0 / 0.07 |
