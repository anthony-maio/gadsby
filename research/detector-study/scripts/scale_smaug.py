"""Batch Smaug E4B inference for fixed sentence intervals in complete passages."""

import hashlib
import importlib
import random
from itertools import groupby
from unittest.mock import patch

import numpy as np
import torch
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


def _marked(offsets, decoded, start, end):
    mid = np.mean(offsets, axis=1)
    mask = (mid >= start) & (mid < end)
    if not mask.any():
        raise ValueError(f"No scored token in normalized interval {(start, end)}")
    values = decoded["marginals"][mask].astype(np.float64)
    score = float(values[:, 1:].sum(1).mean())
    if not np.isfinite(score):
        raise ValueError("Non-finite Smaug score")
    return score


class BatchSmaug:
    """Score rows in input order. Larger calls fill more equal-length batches."""

    def __init__(self):
        from transformers import AutoModel, AutoTokenizer

        verify()
        opts = {"local_files_only": True, "trust_remote_code": True}
        self.tokenizer = AutoTokenizer.from_pretrained("./smaug", **opts)
        self.model = (
            AutoModel.from_pretrained("./smaug", dtype=torch.bfloat16, **opts).cuda().eval()
        )
        module = type(self.model).__module__
        self.scoring = importlib.import_module(module.rsplit(".", 1)[0] + ".scoring")
        self.labels = importlib.import_module(module).LABELS
        # Same triangular projection of window share probabilities as _token_probs.
        f = torch.linspace(0, 1, self.model.config.num_share_buckets, device=self.model.device)
        self.projection = torch.stack(
            [
                (1 - 2 * f).clamp_min(0),
                (1 - 2 * (f - 0.5).abs()).clamp_min(0),
                (2 * f - 1).clamp_min(0),
            ],
            dim=1,
        )

    def _forward(self, ids):
        # A single Smaug window reserves token 0 and reads labels from copy 2.
        x = torch.tensor(ids, dtype=torch.long, device=self.model.device)
        seq = torch.cat([x, x[:, 1:]], dim=1)
        heads = self.model(input_ids=seq, attention_mask=torch.ones_like(seq))
        tokens = torch.softmax(heads.token_logits[:, x.shape[1] :].float(), -1)
        # Use the stock single-window matrix shape to keep float32 rounding consistent.
        shares = torch.softmax(heads.window_logits.float(), -1)
        p = torch.cat([row @ self.projection for row in shares.split(1)])
        priors = p / p.sum(dim=1, keepdim=True)
        return tokens.cpu().numpy(), priors.cpu().numpy()

    def _prepare(self, tokens, priors, offsets, text):
        data = {"probs": tokens, "segp": np.broadcast_to(priors, tokens.shape), "offsets": offsets}
        return self.scoring.prepare(data, text)

    def _result(self, row, text, offsets, decoded):
        raw = row["text"]
        a, b = _interval(self.scoring, raw, text, row["interval"])
        segments = []
        for seg in decoded["segments"]:
            start, end = max(0, seg["char_start"]), min(len(text), seg["char_end"])
            if end > start:
                segments.append(
                    {
                        "start": start,
                        "end": end,
                        "label": self.labels[seg["label"]],
                        "confidence": round(seg["confidence"], 3),
                    }
                )
        if segments:
            segments[0]["start"] = 0
            segments[-1]["end"] = len(text)
        words = len(text.split())
        return {
            "sha256": hashlib.sha256(raw.encode()).hexdigest(),
            "verdict": decoded["verdict"],
            "share": {label: round(decoded["f_" + key], 4) for key, label in self.labels.items()},
            "segments": segments,
            "words": words,
            "tokens": len(offsets),
            "short": words < 50,
            "truncated": len(offsets) >= self.model.config.max_tokens,
            "marked_score": _marked(offsets, decoded, a, b),
            "marked_interval": [a, b],
            "revision": REV,
            "marked_flagged": any(
                seg["label"] != "human" and min(seg["end"], b) > max(seg["start"], a)
                for seg in segments
            ),
        }

    @torch.inference_mode()
    def score(self, rows, batch_size=16):
        """Score {'text': passage, 'interval': [start, end]} rows without padding."""
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        rows = list(rows)
        result = []
        for i in range(0, len(rows), 4096):
            result.extend(self._score_block(rows[i : i + 4096], batch_size))
        return result

    def _score_block(self, rows, batch_size):
        texts = [self.scoring.norm_text(row["text"]) for row in rows]
        encoded = self.tokenizer(texts, return_offsets_mapping=True)
        ids = encoded["input_ids"]
        offsets = [e[1:] for e in encoded["offset_mapping"]]
        cfg = self.model.config
        if any(len(x) < 2 for x in ids):
            raise ValueError("Empty Smaug input")
        preps = [None] * len(rows)

        def length(i):
            return len(ids[i])

        for size, group in groupby(sorted(range(len(rows)), key=length), key=length):
            if size > cfg.window_tokens:
                # Smaug averages overlapping windows, including a final aligned window.
                for j in group:
                    tok, pri, offsets[j] = self.model._token_probs(texts[j], self.tokenizer, 2)
                    preps[j] = self._prepare(tok, pri, offsets[j], texts[j])
                continue
            indices = list(group)
            # Bound total tokens per forward pass, including the second copy.
            width = min(batch_size, max(1, 8192 // (2 * size - 1)))
            pos = 0
            while pos < len(indices):
                chunk = indices[pos : pos + width]
                try:
                    tokens, priors = self._forward([ids[j] for j in chunk])
                except torch.cuda.OutOfMemoryError:
                    if len(chunk) == 1:
                        raise
                    width = len(chunk) // 2
                    continue
                for j, tok, pri in zip(chunk, tokens, priors, strict=True):
                    preps[j] = self._prepare(tok, pri, offsets[j], texts[j])
                pos += len(chunk)
        # Keep long documents separate so the CPU decoder pads only similar lengths.
        order = sorted(range(len(rows)), key=lambda i: len(offsets[i]))
        out = [None] * len(rows)
        for i in range(0, len(order), 256):
            js = order[i : i + 256]
            dec = self.scoring.decode_prepared(
                [preps[j] for j in js], cfg.scoring_params, with_marginals=True
            )
            for j, decoded in zip(js, dec, strict=True):
                out[j] = self._result(rows[j], texts[j], offsets[j], decoded)
        return out

    @torch.inference_mode()
    def validate(self, rows, batch_size=16, n=12, seed=1217, scores=None):
        """Spot check against official analyze() on the same weights. Deltas are in points."""
        rows = list(rows)
        if scores is None:
            scores = self.score(rows, batch_size)
        if len(scores) != len(rows) or not rows or n < 1:
            raise ValueError("Expected matching nonempty inputs and outputs and a positive sample")
        sample = random.Random(seed).sample(range(len(rows)), min(len(rows), n))
        errors = []
        verdicts = flags = 0
        cached = []
        original = self.model._token_probs

        def capture(*args, **kwargs):
            values = original(*args, **kwargs)
            cached.append(values)
            return values

        for i in sample:
            cached.clear()
            raw, pred = rows[i]["text"], scores[i]
            with patch.object(self.model, "_token_probs", capture):
                gold = self.model.analyze(raw, self.tokenizer, batch_size=2)
            [(tokens, prior, offsets)] = cached
            text = gold["text_scored"]
            a, b = _interval(self.scoring, raw, text, rows[i]["interval"])
            prep = self._prepare(tokens, prior, offsets, text)
            [decoded] = self.scoring.decode_prepared(
                [prep], self.model.config.scoring_params, with_marginals=True
            )
            if (
                pred["sha256"] != hashlib.sha256(raw.encode()).hexdigest()
                or pred["marked_interval"] != [a, b]
                or any(pred[k] != gold[k] for k in ("words", "tokens", "truncated", "short"))
            ):
                raise ValueError(f"Input or token alignment mismatch for row {i}")
            flag = any(
                s["label"] != "human" and min(s["end"], b) > max(s["start"], a)
                for s in gold["segments"]
            )
            flags += int(flag != pred["marked_flagged"])
            verdicts += int(gold["verdict"] != pred["verdict"])
            errors.append(100 * abs(pred["marked_score"] - _marked(offsets, decoded, a, b)))
        return {
            "checked": len(sample),
            "verdict_mismatches": verdicts,
            "flag_mismatches": flags,
            "max_abs_error_pp": max(errors),
            "mean_abs_error_pp": float(np.mean(errors)),
            "at_least_0.1_pp": sum(err >= 0.1 for err in errors),
        }
