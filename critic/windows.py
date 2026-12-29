"""One-pass tokenization, provenance alignment, and character observations."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

TOKEN_LABELS = {"human": 0, "assisted": 1, "generated": 2}


@dataclass
class Window:
    sample_id: str
    input_ids: list[int]
    attention_mask: list[int]
    offsets: list[tuple[int, int]]
    special_tokens_mask: list[int]
    supervision_mask: list[bool]
    token_labels: list[int]
    segment_label: int
    mixed_label: int
    humanizer_label: int


def _token_label(start, end, spans):
    if end <= start:
        return -100
    cursor, label = start, None
    for span in spans:
        if span["end"] <= cursor:
            continue
        if span["start"] > cursor:
            return -100
        current = TOKEN_LABELS[span["label"]]
        if label is not None and current != label:
            return -100
        label = current
        cursor = min(end, span["end"])
        if cursor == end:
            return label
    return -100


def _scalar_labels(offsets, spans, humanizer_applied):
    # Merge overlapping offsets, including byte-level tokens sharing a character.
    intervals = []
    for start, end in sorted(set(offsets)):
        if end <= start:
            continue
        if intervals and start <= intervals[-1][1]:
            intervals[-1] = (intervals[-1][0], max(end, intervals[-1][1]))
        else:
            intervals.append((start, end))
    counts = [0, 0, 0]
    for start, end in intervals:
        for span in spans:
            overlap = max(0, min(end, span["end"]) - max(start, span["start"]))
            counts[TOKEN_LABELS[span["label"]]] += overlap
    known = sum(counts)
    if known == 0:
        return -100, -100, -100
    fraction = (0.5 * counts[1] + counts[2]) / known
    segment = min(14, math.floor(fraction * 14 + 0.5))
    mixed = int((known - max(counts)) / known > 0.15)
    humanizer = (2 if humanizer_applied else 0 if counts[0] == known
                 else 1 if counts[2] == known else 3)
    return segment, mixed, humanizer


def make_windows(sample: Mapping[str, Any], tokenizer, *, window_size: int = 128,
                 stride: int = 64, repeat2: bool = False) -> list[Window]:
    """Tokenize source text once, then post-process slices with tokenizer specials."""
    if not getattr(tokenizer, "is_fast", False):
        raise ValueError("Character alignment requires a fast tokenizer")
    if not isinstance(window_size, int) or isinstance(window_size, bool) or window_size <= 0:
        raise ValueError("window_size must be a positive integer")
    capacity = window_size - tokenizer.num_special_tokens_to_add(pair=False)
    if (not isinstance(stride, int) or isinstance(stride, bool)
            or stride <= 0 or stride > capacity):
        raise ValueError("stride must be positive and no greater than content capacity")
    text = sample.get("text")
    if not isinstance(text, str) or not text:
        raise ValueError(f"{sample.get('id', 'input')}: text must be nonempty")
    encoding = tokenizer(text, add_special_tokens=False, truncation=False, padding=False,
                         return_offsets_mapping=True).encodings[0]
    if not encoding.ids:
        raise ValueError(f"{sample.get('id', 'input')}: text has no tokenizable content")
    encoding.truncate(capacity, stride=capacity - stride, direction="right")
    chunks = [encoding, *encoding.overflowing]
    spans = [s for s in sample.get("spans", [])
             if s["label"] in TOKEN_LABELS and s["confidence"] >= 0.5]
    spans.sort(key=lambda span: span["start"])
    windows = []
    for chunk in chunks:
        processed = tokenizer.backend_tokenizer.post_process(chunk, add_special_tokens=True)
        ids = list(processed.ids)
        attention = list(processed.attention_mask)
        special = list(processed.special_tokens_mask)
        offsets = [(0, 0) if flag else tuple(offset)
                   for flag, offset in zip(special, processed.offsets, strict=True)]
        selected = [bool(att and not flag and end > start)
                    for att, flag, (start, end) in zip(attention, special, offsets, strict=True)]
        if not any(selected):
            raise ValueError(f"{sample.get('id', 'input')}: window has no valid content")
        if any(start < 0 or end > len(text) for start, end in offsets):
            raise ValueError("Tokenizer returned offsets outside the original source")
        labels = [_token_label(start, end, spans) if take else -100
                  for (start, end), take in zip(offsets, selected, strict=True)]
        scalars = _scalar_labels([offset for offset, take in zip(offsets, selected, strict=True)
                                  if take], spans,
                                 sample.get("provenance", {}).get("humanizer_applied", False))
        if repeat2:
            ids, attention, offsets, special = ids * 2, attention * 2, offsets * 2, special * 2
            selected = [False] * len(selected) + selected
            labels = [-100] * len(labels) + labels
        windows.append(Window(str(sample.get("id", "input")), ids, attention, offsets,
                              special, selected, labels, *scalars))
    return windows


def collate_windows(windows: Sequence[Window], pad_token_id: int, *,
                    padding_side: str = "right") -> dict[str, torch.Tensor]:
    if not windows:
        raise ValueError("Cannot collate an empty window batch")
    if padding_side not in {"left", "right"}:
        raise ValueError("padding_side must be 'left' or 'right'")
    if pad_token_id is None:
        raise ValueError("Tokenizer needs a pad_token_id")
    length = max(len(w.input_ids) for w in windows)
    result = {}
    for name, pad in {"input_ids": pad_token_id, "attention_mask": 0,
                      "special_tokens_mask": 1, "supervision_mask": False,
                      "token_labels": -100}.items():
        rows = []
        for window in windows:
            values = list(getattr(window, name))
            if len(values) != len(window.input_ids):
                raise ValueError("Window token fields must have equal lengths")
            padding = [pad] * (length - len(values))
            rows.append(padding + values if padding_side == "left" else values + padding)
        result[name] = torch.tensor(rows, dtype=torch.bool if name == "supervision_mask"
                                    else torch.long)
    for name in ("segment", "mixed", "humanizer"):
        result[f"{name}_labels"] = torch.tensor(
            [getattr(w, f"{name}_label") for w in windows], dtype=torch.long)
    return result


def stitch_probabilities(windows: Sequence[Window], token_probabilities: Sequence[torch.Tensor],
                         text_length: int) -> tuple[torch.Tensor, torch.Tensor]:
    if not isinstance(text_length, int) or text_length < 0:
        raise ValueError("text_length must be a nonnegative integer")
    if len(windows) != len(token_probabilities):
        raise ValueError("Each window needs one token probability tensor")
    sums = torch.zeros((text_length, 3), dtype=torch.float32)
    counts = torch.zeros(text_length, dtype=torch.long)
    for window, probabilities in zip(windows, token_probabilities, strict=True):
        probabilities = torch.as_tensor(probabilities).detach().to(device="cpu", dtype=torch.float32)
        if probabilities.shape != (len(window.input_ids), 3):
            raise ValueError("Token probabilities must have shape [window_length, 3]")
        if (not torch.isfinite(probabilities).all() or (probabilities < 0).any()
                or (probabilities > 1).any()
                or not torch.allclose(probabilities.sum(-1), torch.ones(len(probabilities)),
                                      atol=1e-5, rtol=1e-5)):
            raise ValueError("Token probabilities must be finite normalized probabilities")
        for offset, take, special, attention, probability in zip(
            window.offsets, window.supervision_mask, window.special_tokens_mask,
            window.attention_mask, probabilities, strict=True,
        ):
            start, end = offset
            if not take or special or not attention or end <= start:
                continue
            if start < 0 or end > text_length:
                raise ValueError("Window offset lies outside the requested text")
            sums[start:end] += probability
            counts[start:end] += 1
    covered = counts > 0
    sums[covered] /= counts[covered].unsqueeze(-1)
    return sums, counts
