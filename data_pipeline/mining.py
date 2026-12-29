"""Rank false positives while retaining their held-out mining status."""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from typing import Any

from .schema import assert_split_isolation


def _valid_score(value: Any) -> bool:
    return (not isinstance(value, bool) and isinstance(value, (int, float))
            and 0 <= value <= 1 and math.isfinite(value))


def mine_false_positives(
    samples: Sequence[Mapping[str, Any]], scores: Mapping[str, float], *,
    threshold: float = 0.5, limit: int = 100,
) -> list[dict]:
    """Require fully known human examples; mining never grants training admission."""
    if not _valid_score(threshold):
        raise ValueError("mining threshold must be finite and in [0, 1]")
    if type(limit) is not int or limit < 0:
        raise ValueError("mining limit must be a nonnegative integer")
    if not isinstance(scores, Mapping):
        # Validation errors use ValueError throughout the public data API.
        raise ValueError("scores must map record IDs to probabilities")  # noqa: TRY004
    for sample_id, score in scores.items():
        if not isinstance(sample_id, str) or not _valid_score(score):
            raise ValueError(f"record {sample_id}: mining score must be finite and in [0, 1]")
    assert_split_isolation(samples)
    selected = []
    for sample in samples:
        sample_id = sample["id"]
        if sample["split"] != "mining":
            raise ValueError(f"record {sample_id}: false-positive mining requires the mining split")
        if sample.get("original_split", "mining") != "mining":
            raise ValueError(f"record {sample_id}: records from another split cannot enter mining")
        if sample["provenance"]["benchmark_only"]:
            raise ValueError(f"record {sample_id}: benchmark-only records cannot enter mining")
        end = 0
        for span in sample["spans"]:
            if span["start"] != end or span["label"] != "human" or span["confidence"] < 0.5:
                raise ValueError(f"record {sample_id}: mining requires known all-human text")
            end = span["end"]
        if not end or end != len(sample["text"]):
            raise ValueError(f"record {sample_id}: mining requires known all-human text")
        if sample_id not in scores:
            raise ValueError(f"record {sample_id}: mining score is missing")
        if scores[sample_id] >= threshold:
            record = copy.deepcopy(dict(sample))
            record["mining_score"] = float(scores[sample_id])
            selected.append(record)
    return sorted(selected, key=lambda record: (-record["mining_score"], record["id"]))[:limit]
