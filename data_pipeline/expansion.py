"""Expand pinned EditLens sources while preserving a frozen split assignment."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from typing import Any
from urllib.parse import parse_qsl, urlsplit

from .editlens import _make_sample, _row_problem, _SourceGroups
from .schema import SPLITS, assert_split_isolation, validate_sample


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _text(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return None
    return value


def _text_hash(value: Any) -> str | None:
    text = _text(value)
    return None if text is None else hashlib.sha256(text.encode("utf-8")).hexdigest()


def _metadata(value: Any) -> Any:
    """Represent malformed metadata deterministically without exposing its contents."""
    if isinstance(value, str):
        if _text(value) is None:
            return {"invalid_utf8_sha256": hashlib.sha256(
                value.encode("utf-8", errors="surrogatepass")).hexdigest()}
        return value
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else {"nonfinite": str(value)}
    if isinstance(value, Mapping):
        pairs = [[_metadata(key), _metadata(child)] for key, child in value.items()]
        return {"mapping": sorted(pairs, key=_canonical)}
    if isinstance(value, (list, tuple)):
        return [_metadata(child) for child in value]
    return {"unsupported_type": type(value).__name__}


def _contains(actual: Any, expected: Any) -> bool:
    """Compare required fields while allowing retained extension metadata."""
    if isinstance(expected, dict):
        return isinstance(actual, Mapping) and all(
            key in actual and _contains(actual[key], value) for key, value in expected.items())
    if isinstance(expected, list):
        return isinstance(actual, list) and len(actual) == len(expected) and all(
            _contains(left, right) for left, right in zip(actual, expected, strict=True))
    return type(actual) is type(expected) and actual == expected


def _check_frozen(sample: Mapping[str, Any], row: Mapping[str, Any], revision: str) -> None:
    identifier = sample["id"]
    reason = _row_problem(row, min_words=1, max_words=max(1, len(str(row.get("text")).split())))
    if reason:
        raise ValueError(f"record {identifier}: frozen upstream row is invalid: {reason}")
    digest = _text_hash(row["source_text"])
    expected = _make_sample(row, revision=revision, digest=digest, group=digest)
    expected["group_id"] = sample["group_id"]
    expected["split"] = expected["original_split"] = sample["split"]
    source_uri = sample["provenance"]["source_uri"]
    # URL parsing silently strips some control characters before comparison.
    if re.search(r"[\x00-\x20\x7f]", source_uri):
        raise ValueError(f"record {identifier}: frozen source URI contains raw whitespace or controls")
    actual_uri = urlsplit(source_uri)
    expected_uri = urlsplit(expected["provenance"]["source_uri"])
    identity = parse_qsl(actual_uri.fragment, keep_blank_values=True)
    if (actual_uri._replace(fragment="") != expected_uri._replace(fragment="")
            or len(identity) != 3 or dict(identity) != dict(parse_qsl(expected_uri.fragment))):
        raise ValueError(f"record {identifier}: frozen source URI does not match pinned upstream")
    expected["provenance"]["source_uri"] = sample["provenance"]["source_uri"]
    if not _contains(sample, expected):
        raise ValueError(f"record {identifier}: frozen fields do not match pinned upstream")


def expand_editlens_rows(
    rows: Sequence[Mapping[str, Any]], *, frozen_samples: Sequence[Mapping[str, Any]],
    revision: str, seed: int = 17, min_words: int = 50, max_words: int = 160,
    max_new_groups: int = 1200,
) -> tuple[list[dict], dict]:
    """Inventory all upstream train rows, retain frozen records, and add whole sources.

    Source aliases constrain components before row screening. Frozen components
    retain their group and role; fresh roles and bounded selection use independent
    hash policies. The manifest binds every row without including passage text.
    """
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
        raise ValueError("EditLens revision must be an immutable 40-character commit hash")
    for name, value in (("seed", seed), ("min_words", min_words),
                        ("max_words", max_words), ("max_new_groups", max_new_groups)):
        if type(value) is not int:
            raise ValueError(f"{name} must be an integer")
    if not 1 <= min_words <= max_words or max_new_groups < 0:
        raise ValueError("word bounds must be positive and ordered; group cap must be nonnegative")

    rows = list(rows)
    upstream = {}
    aliases = _SourceGroups()
    inventory = []
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping) or row.get("split") != "train":
            raise ValueError(f"row {index}: only the original EditLens train split is allowed")
        text_id = row.get("text_id")
        if isinstance(text_id, str):
            if text_id in upstream:
                raise ValueError(f"duplicate upstream text_id: {text_id}")
            upstream[text_id] = row
        source_hash = _text_hash(row.get("source_text"))
        source, source_id = _text(row.get("source")), _text(row.get("source_id"))
        if source_hash is not None and row["source_text"].strip():
            aliases.parents.setdefault(source_hash, source_hash)
            if source and source.strip() and source_id and source_id.strip():
                aliases.add(row, source_hash)
        inventory.append({
            "text_id": _text(text_id), "source": source, "upstream_source_id": source_id,
            "source_sha256": source_hash, "text_sha256": _text_hash(row.get("text")),
            "metadata_sha256": _digest(_metadata({
                # Invalid passages have no UTF-8 hash, so bind their safe
                # representation here without including raw text in the manifest.
                key: value for key, value in row.items()
                if key not in ("text", "source_text") or _text(value) is None
            })),
        })

    frozen = []
    frozen_ids = set()
    locks = {}
    for sample in frozen_samples:
        validate_sample(sample)
        identifier = sample["id"]
        try:
            _canonical(sample)
        except (TypeError, ValueError, UnicodeEncodeError) as exc:
            raise ValueError(f"record {identifier}: frozen record is not canonical JSON") from exc
        if identifier in frozen_ids:
            raise ValueError(f"record {identifier}: duplicate frozen id")
        frozen_ids.add(identifier)
        text_id = identifier.removeprefix("editlens-")
        if not identifier.startswith("editlens-") or text_id not in upstream:
            raise ValueError(f"record {identifier}: no matching upstream row")
        row = upstream[text_id]
        _check_frozen(sample, row, revision)
        component = aliases.find(_text_hash(row["source_text"]))
        lock = (sample["group_id"], sample["split"])
        if component in locks and locks[component] != lock:
            raise ValueError(f"record {identifier}: source component merges frozen groups or roles")
        locks[component] = lock
        frozen.append(copy.deepcopy(dict(sample)))
    frozen.sort(key=lambda sample: sample["id"])
    assert_split_isolation(frozen)

    components = {}
    for source_hash in sorted(aliases.parents):
        canonical = aliases.find(source_hash)
        if canonical not in components:
            bucket = int(_digest(["source-expansion-role-v1", seed, canonical]), 16) % 10
            role = "train" if bucket < 6 else SPLITS[bucket - 5]
            group, role = locks.get(canonical, (f"editlens-group-{canonical}", role))
            components[canonical] = {
                "canonical_source_sha256": canonical, "source_sha256s": [], "aliases": [],
                "group_id": group, "split": role, "frozen": canonical in locks,
                "selected": canonical in locks,
            }
        components[canonical]["source_sha256s"].append(source_hash)
    for (source, source_id), source_hash in sorted(aliases.identities.items()):
        components[aliases.find(source_hash)]["aliases"].append({
            "source": source, "source_id": source_id,
        })

    eligible = []
    rejections = []
    for row, binding in zip(rows, inventory, strict=True):
        digest = binding["source_sha256"]
        component = components[aliases.find(digest)] if digest in aliases.parents else None
        binding["group_id"] = component["group_id"] if component else None
        binding["split"] = component["split"] if component else None
        identifier = f"editlens-{binding['text_id']}" if binding["text_id"] is not None else None
        if identifier in frozen_ids:
            binding["status"] = "frozen"
            continue
        reason = _row_problem(row, min_words=min_words, max_words=max_words)
        if reason:
            binding["status"] = "rejected"
            rejections.append({"text_id": binding["text_id"], "reason": reason,
                               "metadata_sha256": binding["metadata_sha256"]})
        else:
            eligible.append((row, binding, component))

    fresh = {component["canonical_source_sha256"] for _, _, component in eligible
             if not component["frozen"]}
    selected = sorted(fresh, key=lambda digest: (
        _digest(["source-expansion-selection-v1", seed, digest]), digest))[:max_new_groups]
    for digest in selected:
        components[digest]["selected"] = True

    samples = list(frozen)
    added_frozen = added_new = unselected = 0
    for row, binding, component in eligible:
        if not component["selected"]:
            binding["status"] = "unselected"
            unselected += 1
            continue
        binding["status"] = "added"
        sample = _make_sample(row, revision=revision, digest=binding["source_sha256"],
                              group=component["canonical_source_sha256"])
        sample["group_id"] = component["group_id"]
        sample["split"] = sample["original_split"] = component["split"]
        samples.append(copy.deepcopy(sample))
        if component["frozen"]:
            added_frozen += 1
        else:
            added_new += 1
    samples.sort(key=lambda sample: sample["id"])
    assert_split_isolation(samples)

    counts = {
        "input_rows": len(rows), "frozen_rows": len(frozen),
        "frozen_groups": len({sample["group_id"] for sample in frozen}),
        "eligible_new_rows": len(eligible), "rejected_new_rows": len(rejections),
        "unselected_new_rows": unselected, "added_rows_in_frozen_groups": added_frozen,
        "added_rows_in_new_groups": added_new, "selected_new_groups": len(selected),
        "combined_rows": len(samples), "combined_groups": len({s["group_id"] for s in samples}),
        "split_row_counts": {role: sum(s["split"] == role for s in samples) for role in SPLITS},
        "split_group_counts": {role: len({s["group_id"] for s in samples if s["split"] == role})
                               for role in SPLITS},
    }
    manifest = {
        "schema_version": 1, "kind": "editlens_frozen_source_expansion", "revision": revision,
        "seed": seed, "min_words": min_words, "max_words": max_words,
        "max_new_groups": max_new_groups, "assignment_policy": "source_expansion_hash_v1",
        "selection_policy": "source_expansion_selection_v1", "digest_policy": "canonical_json_sha256_v1",
        "frozen_sha256": _digest(frozen), "counts": counts,
        "components": [components[key] for key in sorted(components)],
        "rows": sorted(inventory, key=lambda item: (item["text_id"] or "", _canonical(item))),
        "rejections": sorted(rejections, key=lambda item: (item["text_id"] or "", _canonical(item))),
    }
    manifest["manifest_sha256"] = _digest(manifest)
    return samples, manifest
