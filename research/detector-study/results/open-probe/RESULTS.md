# Can an open classifier help train Gadsby?

December 17, 2026

I'd keep Ouroboros and Pangram's RoBERTa around for document review. When they agreed, their label matched Pangram 4.1 on 174 of 200 rewrites. They disagreed with each other on the remaining 74. Teaching Gadsby which sentence to edit is a different problem. On the 32 passages where we knew which sentence changed, Ouroboros ranked that sentence first zero times.

## What we ran

Four local classifiers saw the same 598 records each. The RTX 4080 ran the three PyTorch models and the CPU ran the quantized ONNX model. The original Pangram 4.1 results were already on disk. No ZeroGPT results were available for this comparison.

| Model and scoring rule | Human originals correct / 60 | Generated originals correct / 200 | Matched Pangram 4.1 on rewrites / 274 | Average agreement across 82 sources |
| --- | ---: | ---: | ---: | ---: |
| [Ouroboros 1.7B](https://huggingface.co/Jour/ouroboros-detector), released document verdict | 56 | 195 | 218 (79.6%) | 80.1% |
| [Open Pangram RoBERTa](https://huggingface.co/pangram/editlens_roberta-large), four buckets grouped into three | 57 | 196 | 197 (71.9%) | 72.4% |
| [Desklib](https://huggingface.co/desklib/ai-text-detector-v1.01), binary at 0.5 | 49 | 197 | 167 (60.9%) | 63.4% |
| [Voi 380M](https://huggingface.co/VoightKampffLabs/voi-slop-detect-380M), quantized, shipped three bands | 55 | 176 | 127 (46.4%) | 48.1% |

**The rewrite column measures agreement with another classifier.** Every rewrite came from a generated draft. Pangram labeled 165 AI, 102 Human and 7 Mixed. The majority label alone would match 60.2%. Desklib cannot predict Mixed. I mapped RoBERTa's most likely bucket 0 to Human, 1 and 2 to Mixed and 3 to AI. Voi's intermediate band denotes AI editing. These categories have different definitions. No cut points were fitted on these examples. Exact agreement under these choices is a screening measure, and a poor match can reflect calibration as well as model differences.

The [initial comparison](../step0_human_ai.jsonl) contributes 60 human and 60 generated excerpts from EditLens. The other 140 originals are 20 [Claude](../fresh_claude_scored.jsonl), 20 [Qwen](../fresh_qwen_scored.jsonl) and 100 [held-out drafts](../step2/heldout_inputs_scored.jsonl). Pangram got all 260 right. Some corpora may overlap the detectors' training data. The local EditLens validation split was built from upstream training data, so this is a development probe.

I joined the [DPO outputs](../step3/dpo_rewrites.jsonl) to [cached scores](../step3/pangram.jsonl) by rewrite ID on the held-out split. Only outputs that passed the earlier quality screens were scored. The 279 rows reduced to 274 distinct texts, including eight exact copies of originals. Removing those gives 210/266, 189/266, 159/266 and 120/266 matches respectively in table order. Multiple outputs share a source. The final column weights each source equally.

Three or more matching votes gave 160/182 agreement. Unanimity gave 69/72, but 61 of those 72 votes were AI, leaving only 11 unanimous Human predictions. Selecting only easy cases inflates agreement and narrows coverage. Do not turn this into a claim of 96% accuracy.

## Can the detector find one changed sentence?

I took original and AI-edited versions from the [local validation split](../../../../data/research/editlens-expanded-v02/samples.jsonl). Each of 32 human texts served as its own control. I replaced one interior sentence using the corresponding sentence from its AI-edited version. The rule required at least 80 original words, equal sentence counts, 8 to 40 replacement words and at least 0.5 word similarity. It favored the nearest eligible sentence to the middle. Everything outside the replacement stayed identical. Sentence boundaries were estimated with punctuation. The replaced interval is known, though the new sentence can retain many of the author's words. No one independently reviewed semantic alignment.

- Ouroboros returned no nonhuman span on 31 changed passages or on any unchanged control. In the one positive case it flagged 1,367 characters for a 117-character replacement. The model's [published decoder](https://github.com/Jourdelune/ouroboros-detector/blob/9088b72e33ee989b078d45fbc42c631978a8efcf/src/ouroboros/infer/postprocess.py) merges short segments.
- I also averaged the token probabilities for AI-assisted plus AI-generated within each sentence before sentence voting and merging. The top sentence matched 0/32. A uniform random choice would average 4.47/32. Always picking the middle gets 13/32 because of how the examples were constructed. This is a small, biased diagnostic.
- Among pairs that fit both sides in the context window, a change increased Voi's score on 22/28, RoBERTa's on 20/28, Desklib's on 20/32 and Ouroboros's decoded fraction on 1/32. A score increase can be tiny. The first two models each truncated four pairs at 512 tokens. No model truncated the 260 originals or 274 rewrites.

## Where I'd spend the next Colab session

1. Build training examples from reviewed revisions, retaining the exact replacement boundaries and unchanged controls. Split by original document before making variants. Reserve the examples above for evaluation. Randomize location in the new examples.
2. Train a ModernBERT selector on the known revision spans. Separately give Qwen3-1.7B the full paragraph and the correct marked span. Train a LoRA adapter to emit the replacement or KEEP. Apply the patch in code. Use the same inputs with an untuned model as a baseline.
3. Compare known locations, predicted locations and length-matched random locations. Count exact preservation outside the interval, edits to clean controls, unsupported changes, blind preference and localization accuracy. Report detector agreement separately. A model that ranks provenance well can still prefer the rewrite that invented a quote.
4. Score a frozen set with a second span detector such as [Smaug E4B](https://huggingface.co/abacusai/Smaug-AI-Text-Detector-E4B) on Colab. Validate its normalized offsets against the source first. Keep the next editor run small until known-span edits show a benefit.

The [Open Pangram release](https://www.pangram.com/blog/introducing-open-pangram) reports three-way macro-F1 of 89.5% for its [3B adapter](https://huggingface.co/pangram/editlens_Llama-3.2-3B) and 88.1% for RoBERTa versus 92.0% for Pangram 3.2 on its in-domain benchmark with validation calibration. The 3B adapter requires Meta's Llama 3.2 3B base, which returned HTTP 403 for this account. The Open Pangram checkpoints carry CC BY-NC-SA 4.0 terms. Keep this experiment in the project's noncommercial research area.

## Reproduction

Use the project's WSL Python 3.12 environment. The run used PyTorch 2.9.1+cu128, Transformers 5.23.0, tokenizers 0.23.3, NumPy 2.5.4 and ONNX Runtime 1.32.0. Model IDs and commit revisions are pinned in [open_detector_probe.py](../../scripts/open_detector_probe.py). The four JSONL files contain text hashes, IDs, labels and scores. The [sentence file](sentences.jsonl) stores positions and scores before voting.

From the repository root, verify the saved runs and print the counts without loading any classifier.

```bash
python research/detector-study/scripts/summarize_open_probe.py
```

For fresh inference, place the pinned model snapshots in the standard Hugging Face cache, or pass a snapshot directory ending in its commit hash with --snapshot. Use the [pinned Ouroboros source](https://github.com/Jourdelune/ouroboros-detector/tree/9088b72e33ee989b078d45fbc42c631978a8efcf) on PYTHONPATH. Voi needs its quantized ONNX graph and companion data file. The original runs are preserved by default.

```bash
for model in ouroboros roberta desklib voi
do
    python research/detector-study/scripts/open_detector_probe.py "$model" --out runs/open-probe-repeat
done
```

The [sentence diagnostic](../../scripts/probe_sentence_ranks.py) expects the standard Ouroboros cache and writes the sentence file only when absent.
