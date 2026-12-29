"""Import pinned EditLens training rows into an isolated research dataset."""

from __future__ import annotations

import hashlib
import math
import random
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any
from urllib.parse import urlencode

from .alignment import ALIGNMENT_METHOD, weak_edit_spans
from .prepare import assign_splits
from .schema import SPLITS, assert_split_isolation, validate_sample

_TEXT_TYPES = {"human_written", "ai_generated", "ai_edited"}
_SOURCE_TERMS = (
    "Upstream EditLens distribution: CC-BY-NC-SA-4.0; noncommercial research only.",
    ("Original source rights and terms remain applicable; the upstream dataset license "
     "does not replace them."),
    "Edited spans are weak lexical edit-operation proxies, not verified token authorship.",
)


def _nonempty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _source_hash(row: Mapping[str, Any]) -> str | None:
    if not all(_nonempty_string(row.get(key)) for key in ("source", "source_id", "source_text")):
        return None
    try:
        return hashlib.sha256(row["source_text"].encode("utf-8")).hexdigest()
    except UnicodeEncodeError:
        return None


def _row_problem(row: Mapping[str, Any], *, min_words: int, max_words: int) -> str | None:
    for key in ("text_id", "text", "model", "source", "source_id", "source_text"):
        if not _nonempty_string(row.get(key)):
            return f"{key} must be a nonempty string"
        try:
            row[key].encode("utf-8")
        except UnicodeEncodeError:
            return f"{key} is not valid UTF-8 text"
    if not isinstance(row.get("text_type"), str) or row["text_type"] not in _TEXT_TYPES:
        return "text_type must be human_written, ai_generated, or ai_edited"
    count = len(row["text"].split())
    if not min_words <= count <= max_words:
        return f"text word count {count} is outside [{min_words}, {max_words}]"
    for key in ("cosine_score", "soft_ngrams_score"):
        score = row.get(key)
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            return f"{key} must be a finite number"
        try:
            if not math.isfinite(score):
                return f"{key} must be a finite number"
        except OverflowError:
            return f"{key} is outside the supported numeric range"
    return None


class _SourceGroups:
    """Join source hashes transitively through upstream source identities."""

    def __init__(self) -> None:
        self.parents: dict[str, str] = {}
        self.identities: dict[tuple[str, str], str] = {}

    def find(self, digest: str) -> str:
        root = digest
        while self.parents[root] != root:
            root = self.parents[root]
        while digest != root:
            parent = self.parents[digest]
            self.parents[digest] = root
            digest = parent
        return root

    def add(self, row: Mapping[str, Any], digest: str) -> None:
        self.parents.setdefault(digest, digest)
        identity = (row["source"], row["source_id"])
        existing = self.identities.setdefault(identity, digest)
        first, second = sorted((self.find(existing), self.find(digest)))
        self.parents[second] = first


def _make_sample(row: Mapping[str, Any], *, revision: str, digest: str, group: str) -> dict:
    text_type = row["text_type"]
    if text_type == "ai_edited":
        spans = weak_edit_spans(row["source_text"], row["text"])
    else:
        spans = [{
            "start": 0, "end": len(row["text"]),
            "label": "human" if text_type == "human_written" else "generated",
            "confidence": 1.0, "method": "upstream_document_label_v1",
        }]
    upstream_identity = urlencode({
        "text_id": row["text_id"], "source": row["source"], "source_id": row["source_id"]
    })
    return {
        "schema_version": 1,
        "id": f"editlens-{row['text_id']}",
        "source_id": f"editlens-source-{digest}",
        "group_id": f"editlens-group-{group}",
        "split": "train",
        "original_split": "train",
        "text": row["text"],
        "reference_text": row["source_text"],
        "spans": spans,
        "required_facts": [],
        "provenance": {
            "source_uri": (
                "https://huggingface.co/datasets/pangram/editlens_iclr/blob/"
                f"{revision}/data/train-00000-of-00001.parquet#{upstream_identity}"
            ),
            "source_license": "CC-BY-NC-SA-4.0",
            "source_terms": list(_SOURCE_TERMS),
            "owner_permission": None,
            "training_allowed": True,
            "benchmark_only": False,
            "lane": "research",
            "source_sha256": digest,
            "crawl_timestamp": None,
            "crawl_id": None,
            "generator_family": None if text_type == "human_written" else row["model"],
            "transformation_family": text_type,
            "synthetic": text_type != "human_written",
            "fixture": False,
            "humanizer_applied": False,
        },
        "editlens": {"revision": revision, "upstream_split": "train"} | {
            key: row[key] for key in (
                "text_type", "model", "source", "cosine_score", "soft_ngrams_score"
            )
        },
    }


def import_editlens_rows(
    rows: Sequence[Mapping[str, Any]], *, revision: str, max_groups: int | None = None,
    seed: int = 17, min_words: int = 50, max_words: int = 800,
) -> tuple[list[dict], dict]:
    """Validate original train rows, sample connected groups, then assign splits.

    Invalid rows are reported. Valid source aliases in those rows still constrain
    groups, so filtering cannot separate an alias bridge into different splits.
    Sampling exclusions are counted separately from malformed/rejected rows.
    """
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
        raise ValueError("EditLens revision must be an immutable 40-character commit hash")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    if max_groups is not None and (type(max_groups) is not int or max_groups < 1):
        raise ValueError("max_groups must be a positive integer or None")
    if type(min_words) is not int or type(max_words) is not int or not 1 <= min_words <= max_words:
        raise ValueError("word bounds must be positive integers with min_words <= max_words")
    rows = list(rows)
    seen = set()
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping) or row.get("split") != "train":
            raise ValueError(f"row {index}: only the original EditLens train split is allowed")
        text_id = row.get("text_id")
        if isinstance(text_id, str):
            if text_id in seen:
                raise ValueError(f"duplicate upstream text_id: {text_id}")
            seen.add(text_id)

    aliases = _SourceGroups()
    eligible: list[tuple[Mapping[str, Any], str]] = []
    rejections = []
    for row in rows:
        digest = _source_hash(row)
        if digest is not None:
            aliases.add(row, digest)
        reason = _row_problem(row, min_words=min_words, max_words=max_words)
        if reason is not None:
            text_id = row.get("text_id")
            rejections.append({
                "text_id": text_id if isinstance(text_id, str) else None, "reason": reason
            })
        else:
            # Every eligible row passed the same source identity checks above.
            if digest is None:
                raise ValueError(f"record {row['text_id']}: valid row has no source hash")
            eligible.append((row, digest))

    groups = sorted({aliases.find(digest) for _, digest in eligible})
    random.Random(seed).shuffle(groups)
    selected_groups = set(groups if max_groups is None else groups[:max_groups])
    selected = []
    for row, digest in eligible:
        group = aliases.find(digest)
        if group in selected_groups:
            sample = _make_sample(row, revision=revision, digest=digest, group=group)
            validate_sample(sample)
            selected.append(sample)
    samples = assign_splits(selected, seed=seed)
    for sample in samples:
        sample["original_split"] = sample["split"]
    assert_split_isolation(samples)
    counts = Counter(sample["split"] for sample in samples)
    report = {
        "input_rows": len(rows),
        "accepted_rows": len(samples),
        "rejected_rows": len(rejections),
        "eligible_rows": len(eligible),
        "unselected_rows": len(eligible) - len(samples),
        "eligible_groups": len(groups),
        "groups": len(selected_groups),
        "split_counts": {split: counts[split] for split in SPLITS},
        "rejections": rejections,
        "humanizer_positive_count": 0,
        "label_semantics": ALIGNMENT_METHOD,
    }
    return samples, report
