"""Prioritize rewrites for review using offline, bidirectional sentence entailment.

Usage: python scale_nli.py INPUT.jsonl OUTPUT.jsonl
Forward tests before -> after. Reverse tests after -> before. Neither score
judges writing quality or replaces a contextual review.
"""

import argparse
import json
import math
import os
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
REVISION = "6f5cf0a2b59cabb106aca4c287eed12e357e90eb"
CHUNK = 4096
TOKEN_BUDGET = 8192
MAX_SEQUENCES = 128


def read_rows(path):
    rows = []
    ids = set()
    with path.open(encoding="utf-8-sig") as file:
        for line_number, line in enumerate(file, 1):
            row = json.loads(line)
            if not isinstance(row, dict) or any(
                not isinstance(row.get(k), str) or not row[k].strip()
                for k in ("id", "before", "after")
            ):
                raise ValueError(f"Expected nonempty id, before and after on line {line_number}")
            if row["id"] in ids:
                raise ValueError(f"Duplicate id on line {line_number}")
            ids.add(row["id"])
            rows.append((row["id"], row["before"], row["after"]))
    if not rows:
        raise ValueError("No sentence pairs supplied")
    return rows


@torch.inference_mode()
def score(rows, tokenizer, model):
    # Interleave the two directions, bucket by actual token count, then restore input order.
    texts = [s for _, before, after in rows for s in (before, after)]
    encoded = tokenizer(
        texts,
        [texts[i ^ 1] for i in range(len(texts))],
        truncation=False,
        return_attention_mask=False,
        return_token_type_ids=False,
    )["input_ids"]
    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]), reverse=True)
    longest = order[0]
    if len(encoded[longest]) > model.config.max_position_embeddings:
        raise ValueError(f"Token limit exceeded for {rows[longest // 2][0]!r}, refusing truncation")

    start = 0
    scores = []
    while start < len(order):
        width = (len(encoded[order[start]]) + 7) // 8 * 8
        indices = order[start : start + min(MAX_SEQUENCES, TOKEN_BUDGET // width)]
        ids = torch.full((len(indices), width), tokenizer.pad_token_id, dtype=torch.long)
        masks = torch.zeros_like(ids)
        for j, idx in enumerate(indices):
            seq = encoded[idx]
            ids[j, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            masks[j, : len(seq)] = 1
        logits = model(input_ids=ids.cuda(), attention_mask=masks.cuda()).logits
        scores.append(logits.float().softmax(dim=-1)[:, 0])
        start += len(indices)
    values = [None] * len(encoded)
    for index, value in zip(order, torch.cat(scores).tolist(), strict=True):
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"Invalid entailment for {rows[index // 2][0]!r}")
        values[index] = value
    return [
        {"id": row[0], "forward": values[2 * i], "reverse": values[2 * i + 1]}
        for i, row in enumerate(rows)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    rows = read_rows(args.input)
    if not torch.cuda.is_available():
        raise RuntimeError("This offline scorer requires CUDA")
    options = {"revision": REVISION, "local_files_only": True, "trust_remote_code": False}
    tokenizer = AutoTokenizer.from_pretrained(MODEL, **options)
    model = (
        AutoModelForSequenceClassification.from_pretrained(MODEL, dtype=torch.float32, **options)
        .eval()
        .cuda()
    )
    if model.config.id2label[0].lower() != "entailment" or model.config.type_vocab_size != 0:
        raise ValueError("Unexpected NLI model configuration")
    print(MODEL, REVISION, torch.cuda.get_device_name(), len(rows), "pairs", flush=True)
    started = time.monotonic()
    results = []
    with torch.autocast("cuda", dtype=torch.float16):
        for offset in range(0, len(rows), CHUNK):
            results.extend(score(rows[offset : offset + CHUNK], tokenizer, model))
            elapsed = time.monotonic() - started
            print(
                f"{len(results)} pairs in {elapsed:.2f}s, {len(results) / elapsed:.1f}/s",
                flush=True,
            )
    with args.output.open("x", encoding="utf-8", newline="\n") as out:
        for result in results:
            out.write(json.dumps(result, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
