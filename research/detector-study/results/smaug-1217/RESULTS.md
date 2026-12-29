# Can Smaug find the one sentence we changed?

December 17, 2026

Smaug E4B labeled all 32 original passages and all 32 edited versions Human. It flagged zero characters in the edited passages. It called all eight fully generated controls AI.

The less obvious result came from the scores before the final label. The changed sentence scored higher than its original in 29 of 32 pairs. So did 204 of the 256 sentences we left alone. A higher score tells us very little about which sentence changed unless we account for what happened to the rest of the passage.

## What the scores picked up

| Measure | Result |
| --- | ---: |
| Changed sentence ranked first after the edit | 10/32 |
| Already first in the original among those 10 | 5/10 |
| Same highest-ranked sentence before and after | 23/32 |
| Changed sentence ranked in the top three | 22/32 |
| Changed sentence had the largest positive increase | 11/32 |
| Increase exceeded the median change elsewhere in the passage | 25/32 |
| Median score change on replaced sentences | +0.000361 |
| Median score change on untouched sentences | +0.000137 |

The sentence score is the mean of the calibrated probabilities of AI-assisted or AI-generated over tokens whose midpoints fall in that sentence. The scores are on a 0 to 1 scale. The paired comparisons use both versions. They are exploratory diagnostics and require a reference draft. Sentences in the same passage share context and cannot be treated as independent observations.

Uniform random selection would give 4.47 first choices and 13.40 top-three hits in expectation. Always choosing the middle sentence gets 13/32. The middle three get 27/32. Our [earlier probe](../open-probe/RESULTS.md) deliberately chose the nearest eligible interior sentence to the middle. That makes a position-only baseline unusually strong. These results do not establish reliable localization.

## How I'd use this in post-training

For the Qwen3-1.7B LoRA experiment, use exact edit boundaries and reviewed replacements. Give the model the paragraph with a marked span and ask for a replacement or KEEP. Include unchanged controls and protect factual claims. Split by original document and keep all 32 pairs out of training.

I would keep Smaug frozen as an independent measurement. The next test should vary the position and size of edits on new passages. Compare the same editor with known locations, Smaug's highest-ranked sentence and a random length-matched location. Score factual fidelity, reader preference and unnecessary edits on the unchanged controls. A higher probability that a sentence was edited tells us nothing about whether a proposed replacement is better.

## Run and verification

- The [pinned Smaug E4B release](https://huggingface.co/abacusai/Smaug-AI-Text-Detector-E4B/tree/b8060e1fef0bf5241991cd0a4dccdfd3a4820dd9) ran on a high-memory Colab Tesla T4 via the CLI. The two large embedding tables stayed in host RAM. Selected rows moved to the GPU for scaling. The script checked both lookups against the original modules on sample IDs. It used BF16 without weight quantization. Peak allocated GPU memory was 7.91 GiB.
- Only shuffled texts were supplied as model inputs. The [input builder](../../scripts/smaug_inputs.py) validated the source hashes and added four Claude and four Qwen drafts as positive controls. All 72 texts were processed without truncation or short-input warnings.
- I used the released [inference code](https://huggingface.co/abacusai/Smaug-AI-Text-Detector-E4B/blob/b8060e1fef0bf5241991cd0a4dccdfd3a4820dd9/modeling_detector.py) and preserved its first-token handling. The tokenizer did not add a beginning-of-sequence token. The scorer uses the first token for context and returns scores starting with the second token. All targets were interior sentences.
- I mapped the original sentence boundaries into Smaug's normalized text and verified all 32 target strings were unique. Three offsets changed. The 32 replacements contained 4,200 normalized characters. Twelve targets occupied at most 10% of the text, so the document rule alone could have concealed a localized detection. The returned segments confirmed no flags anywhere.
- The downloaded score hash matches the recorded server hash. Colab confirmed termination and zero active assignments. No editor training ran.

[Pair-level results](pairs.csv) use zero-based target indices and one-based ranks. [Detailed scores](scores.jsonl), [run metadata](metadata.json), [setup](../../scripts/smaug_setup.py) and [inference](../../scripts/smaug_colab.py) are saved with the experiment. To verify the counts from the repository root, run `python research/detector-study/scripts/summarize_smaug.py` in the project environment.
