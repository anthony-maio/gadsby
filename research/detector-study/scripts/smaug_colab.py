"""Run the model and preserve both the public verdict and the pre-vote scores."""

import hashlib
import importlib
import json
import os
import re
from pathlib import Path
from unittest.mock import patch

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

import numpy as np
import torch
import transformers
from smaug_setup import MODEL, REV, verify
from transformers import AutoModel, AutoTokenizer


class RowLookup(torch.nn.Module):
    """Keep the two large embedding tables on the host and scale selected rows on GPU."""

    def __init__(self, embedding):
        super().__init__()
        # Only the rows for this batch cross the bus. Keep the full table off the GPU.
        self.lookup = embedding.weight.detach().cpu().index_select
        self.register_buffer("scale", embedding.embed_scale.to(embedding.weight.dtype))

    def forward(self, ids):
        rows = self.lookup(0, ids.flatten().cpu()).to(ids.device)
        return rows.view(*ids.shape, -1) * self.scale


def score(model, tokenizer, scorer, raw):
    text = scorer.norm_text(raw)
    parts = [
        scorer.norm_text(m.group())
        for m in re.finditer(r"\S.*?(?:[.!?]+(?=\s|$)|\Z)", raw, re.DOTALL)
    ]
    if " ".join(parts) != text:
        raise ValueError("Sentence alignment failed")
    # Record the very same token scores used for the official verdict.
    outputs = []
    original = model._token_probs

    def capture(*args, **kwargs):
        scores = original(*args, **kwargs)
        outputs.append(scores)
        return scores

    with patch.object(model, "_token_probs", capture):
        public = model.analyze(raw, tokenizer, batch_size=2)
    [(prob, prior, offsets)] = outputs
    prep = scorer.prepare({"probs": prob, "segp": prior, "offsets": offsets}, text)
    decoded = scorer.decode_prepared([prep], model.config.scoring_params, with_marginals=True)[0]
    assert public.pop("text_scored") == text
    assert public["verdict"] == decoded["verdict"] and len(prob) == public["tokens"]
    assert not public["truncated"] and not public["short"]
    # The shipped scorer reserves the first token even if it is a word.
    encoded = tokenizer(text, return_offsets_mapping=True)
    public["first_is_bos"] = encoded["input_ids"][0] == tokenizer.bos_token_id
    assert offsets == encoded["offset_mapping"][1:]
    assert len(prob) == len(offsets)
    start = 0
    scores = []
    mid = np.mean(offsets, axis=1)
    for part in parts:
        end = start + len(part)
        mask = (mid >= start) & (mid < end)
        assert mask.any() and text[start:end] == part
        posterior = decoded["marginals"][mask].astype(np.float64)
        scores.append(
            {
                "interval": [start, end],
                "nonhuman": float(posterior[:, 1:].sum(1).mean()),
                "assisted": float(posterior[:, 1].mean()),
                "unadjusted": float(prob[mask, 1:].sum(1).mean()),
            }
        )
        start = end + 1
    assert start == len(text) + 1
    public.update(
        sha256=hashlib.sha256(raw.encode()).hexdigest(),
        chars=len(text),
        normalized_sha256=hashlib.sha256(text.encode()).hexdigest(),
        sentences=scores,
    )
    return public


def main():
    verify()
    inputs = Path("inputs.jsonl")
    h = hashlib.sha256(inputs.read_bytes()).hexdigest()
    assert h == "5bab912e8686da4f6bed3fe745381f783aae870776718619d168e72ccaed6f23"
    tokenizer = AutoTokenizer.from_pretrained(
        "./smaug", local_files_only=True, trust_remote_code=True
    )
    model = AutoModel.from_pretrained(
        "./smaug", trust_remote_code=True, local_files_only=True, dtype=torch.bfloat16
    ).eval()
    for attr in ("embed_tokens", "embed_tokens_per_layer"):
        original = getattr(model.encoder, attr)
        replacement = RowLookup(original).cuda()
        ids = torch.tensor([[0, 2, 11, 128, 1873, 18990]])
        with torch.no_grad():
            assert torch.equal(original(ids), replacement(ids.cuda()).cpu())
        setattr(model.encoder, attr, replacement)
        del original
    model = model.cuda()
    scorer = importlib.import_module(type(model).__module__.rsplit(".", 1)[0] + ".scoring")
    meta = {
        "model": MODEL,
        "revision": REV,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "device": torch.cuda.get_device_name(),
        "inputs": h,
        "dtype": str(model.dtype),
    }
    print(meta, flush=True)
    with torch.inference_mode(), Path("scores.partial").open("w") as out:
        for i, line in enumerate(inputs.read_text().splitlines(), 1):
            result = score(model, tokenizer, scorer, json.loads(line))
            out.write(json.dumps(result, allow_nan=False) + "\n")
            if i % 8 == 0:
                print("Completed", i, flush=True)
    assert i == 72
    Path("scores.partial").replace("scores.jsonl")
    meta["scores"] = hashlib.sha256(Path("scores.jsonl").read_bytes()).hexdigest()
    meta["peak_gpu_bytes"] = torch.cuda.max_memory_allocated()
    Path("metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("DONE", meta, flush=True)


if __name__ == "__main__":
    main()
