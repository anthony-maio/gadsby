"""Assign source groups to splits and derive character-weighted supervision."""

from __future__ import annotations

import copy
import math
import random
from collections.abc import Mapping, Sequence
from typing import Any

from .schema import SPLITS, TOKEN_LABELS, _assert_isolation, assert_split_isolation, validate_sample

DEFAULT_RATIOS = dict(zip(SPLITS, (0.6, 0.1, 0.1, 0.1, 0.1), strict=True))


def assign_splits(
    samples: Sequence[Mapping[str, Any]], *, seed: int = 17,
    ratios: Mapping[str, float] | None = None,
) -> list[dict]:
    """Shuffle whole groups and allocate them with deterministic remainder ties."""
    _assert_isolation(samples, check_splits=False)
    if type(seed) is not int:
        raise ValueError("split seed must be an integer")
    ratios = DEFAULT_RATIOS if ratios is None else ratios
    if not isinstance(ratios, Mapping) or not ratios or any(key not in SPLITS for key in ratios):
        raise ValueError("ratios must map recognized splits to finite nonnegative weights")
    weights = [ratios.get(split, 0.0) for split in SPLITS]
    if any(isinstance(value, bool) or not isinstance(value, (int, float))
           or not 0 <= value <= 1 or not math.isfinite(value) for value in weights):
        raise ValueError("split ratios must be finite and nonnegative")
    if not math.isclose(sum(weights), 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("split ratios must sum to 1")
    groups = sorted({sample["group_id"] for sample in samples})
    random.Random(seed).shuffle(groups)
    quotas = [len(groups) * weight / sum(weights) for weight in weights]
    sizes = [math.floor(quota) for quota in quotas]
    order = sorted(range(len(SPLITS)), key=lambda i: (-(quotas[i] - sizes[i]), i))
    for index in order[:len(groups) - sum(sizes)]:
        sizes[index] += 1
    group_splits = {}
    offset = 0
    for split, size in zip(SPLITS, sizes, strict=True):
        for group in groups[offset:offset + size]:
            group_splits[group] = split
        offset += size
    result = []
    for sample in samples:
        copied = copy.deepcopy(dict(sample))
        copied["split"] = group_splits[copied["group_id"]]
        result.append(copied)
    assert_split_isolation(result)
    return result


def derive_targets(sample: Mapping[str, Any]) -> dict:
    """Count eligible source characters once; unknown or weak spans are ignored."""
    validate_sample(sample)
    counts = dict.fromkeys(TOKEN_LABELS, 0)
    for span in sample["spans"]:
        if span["label"] in counts and span["confidence"] >= 0.5:
            counts[span["label"]] += span["end"] - span["start"]
    total = sum(counts.values())
    if not total:
        return {
            "ai_fraction": None, "segment_label": -100,
            "mixed_label": -100, "humanizer_label": -100,
        }
    fraction = (0.5 * counts["assisted"] + counts["generated"]) / total
    if sample["provenance"]["humanizer_applied"]:
        humanizer = 2
    elif counts["human"] == total:
        humanizer = 0
    elif counts["generated"] == total:
        humanizer = 1
    else:
        humanizer = 3
    return {
        "ai_fraction": fraction,
        "segment_label": min(14, math.floor(fraction * 14 + 0.5)),
        "mixed_label": int((total - max(counts.values())) * 100 > total * 15),
        "humanizer_label": humanizer,
    }
