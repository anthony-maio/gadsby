"""Score three marked spans and their full passage in one Smaug analysis."""

import argparse
import hashlib
import importlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from smaug_setup import REV, verify


def _interval(scoring, raw, text, interval):
    left, right = interval
    if not 0 <= left < right <= len(raw):
        raise ValueError(f"Invalid raw interval {interval}")
    parts = [scoring.norm_text(v) for v in (raw[:left], raw[left:right], raw[right:])]
    if not parts[1] or " ".join(s for s in parts if s) != text:
        raise ValueError(f"Failed to align marked text at {interval}")
    start = len(parts[0]) + int(bool(parts[0]))
    return start, start + len(parts[1])


def _mean(values):
    score = float(values.mean())
    if not 0 <= score <= 1:
        raise ValueError(f"Invalid mean nonhuman marginal {score}")
    return score


def _result(scoring, raw, intervals, response, offsets, decoded):
    if decoded["verdict"] != response["verdict"]:
        raise ValueError("Smaug verdict changed when decoding marginals")
    mid = np.mean(offsets, axis=1)
    nonhuman = decoded["marginals"][:, 1:].astype(np.float64).sum(axis=1)
    scores, flagged = [], []
    for interval in intervals:
        a, b = _interval(scoring, raw, response["text_scored"], interval)
        mask = (mid >= a) & (mid < b)
        if not mask.any():
            raise ValueError(f"No scored token in normalized interval {(a, b)}")
        scores.append(_mean(nonhuman[mask]))
        flagged.append(
            any(
                s["label"] != "human" and min(s["end"], b) > max(s["start"], a)
                for s in response["segments"]
            )
        )
    return {
        "sha256": hashlib.sha256(raw.encode("utf8")).hexdigest(),
        "verdict": response["verdict"],
        "revision": REV,
        "short": response["short"],
        "truncated": response["truncated"],
        "scores": scores,
        "flagged": flagged,
        "document_score": _mean(nonhuman),
        "share": response["share"],
        "segments": response["segments"],
    }


def smaug(cpu_tables=False):
    import torch
    from transformers import AutoModel, AutoTokenizer

    verify()
    opts = {"local_files_only": True, "trust_remote_code": True}
    tokenizer = AutoTokenizer.from_pretrained("./smaug", **opts)
    model = AutoModel.from_pretrained("./smaug", dtype=torch.bfloat16, **opts)
    if cpu_tables:
        # Move only the selected rows to the GPU before applying the Gemma scale.
        class Lookup(torch.nn.Module):
            def __init__(self, layer):
                super().__init__()
                assert type(layer).__name__ == "Gemma4TextScaledWordEmbedding"
                self.table = layer.weight.detach().cpu()
                self.register_buffer("scale", layer.embed_scale.to(self.table.dtype))

            def forward(self, ids):
                return (
                    torch.nn.functional.embedding(ids.cpu(), self.table).to(ids.device) * self.scale
                )

        for name in ("embed_tokens", "embed_tokens_per_layer"):
            setattr(model.encoder, name, Lookup(getattr(model.encoder, name)))
    model = model.cuda().eval()
    scoring = importlib.import_module(type(model).__module__.rsplit(".", 1)[0] + ".scoring")

    @torch.inference_mode()
    def predict(raw, intervals):
        if len(intervals) != 3:
            raise ValueError("Expected three marked intervals")
        cache = []
        original = model._token_probs

        def capture(*args, **kwargs):
            values = original(*args, **kwargs)
            cache.append(values)
            return values

        with patch.object(model, "_token_probs", capture):
            response = model.analyze(raw, tokenizer, batch_size=2)
        if response["truncated"] or response["short"]:
            raise ValueError("Smaug requires a complete, non-short passage")
        [(prob, priors, offsets)] = cache
        prep = scoring.prepare(
            {"probs": prob, "segp": priors, "offsets": offsets}, response["text_scored"]
        )
        [decoded] = scoring.decode_prepared(
            [prep], model.config.scoring_params, with_marginals=True
        )
        return _result(scoring, raw, intervals, response, offsets, decoded)

    return predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("docs", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--cpu-tables", action="store_true")
    args = parser.parse_args()
    predict = smaug(cpu_tables=args.cpu_tables)
    count = 0
    with args.docs.open(encoding="utf8") as docs, args.out.open("x", encoding="utf8") as out:
        for count, line in enumerate(docs, 1):
            row = json.loads(line)
            result = predict(row["text"], row["intervals"])
            out.write(json.dumps(result, allow_nan=False) + "\n")
            if count % 16 == 0:
                out.flush()
                print("Scored", count, flush=True)
    with args.out.open("rb") as out:
        print("DONE", count, hashlib.file_digest(out, "sha256").hexdigest(), flush=True)


if __name__ == "__main__":
    main()
