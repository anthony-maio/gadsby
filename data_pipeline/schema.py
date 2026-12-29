"""Validate sample structure and enforce provenance at training boundaries."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

PathLike = str | Path
SPLITS = ("train", "validation", "calibration", "mining", "test")
TOKEN_LABELS = {"human": 0, "assisted": 1, "generated": 2}
BASELINE_LICENSES = frozenset(
    {"CC0-1.0", "public-domain-us", "Apache-2.0", "MIT", "CC-BY-4.0", "owned"}
)
RESEARCH_LICENSES = BASELINE_LICENSES | {"CC-BY-NC-SA-4.0"}


def _fail(sample_id: str, reason: str) -> None:
    raise ValueError(f"record {sample_id}: {reason}")


def _record_id(sample: Any) -> str:
    return str(sample.get("id", "<missing-id>")) if isinstance(sample, Mapping) else "<missing-id>"


def _string(value: Any, sample_id: str, field: str, *, empty: bool = False) -> None:
    if not isinstance(value, str) or (not empty and not value.strip()):
        _fail(sample_id, f"{field} must be {'a' if empty else 'a nonempty'} string")


def _json_value(value: Any, sample_id: str, field: str = "record") -> None:
    """Reject non-JSON values and nonfinite numbers, including extra metadata."""
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            _fail(sample_id, f"{field} contains a nonfinite number")
        return
    if isinstance(value, Mapping):
        for key, child in value.items():
            if not isinstance(key, str):
                _fail(sample_id, f"{field} has a non-string key")
            _json_value(child, sample_id, f"{field}.{key}")
        return
    if isinstance(value, list):
        for index, child in enumerate(value):
            _json_value(child, sample_id, f"{field}[{index}]")
        return
    _fail(sample_id, f"{field} is not JSON-compatible")


def _strings(value: Any, sample_id: str, field: str) -> None:
    if not isinstance(value, list):
        _fail(sample_id, f"{field} must be a list of strings")
    for item in value:
        _string(item, sample_id, field)


def _validate_provenance(provenance: Any, sample_id: str) -> None:
    if not isinstance(provenance, Mapping):
        _fail(sample_id, "provenance must be a mapping")
    for field in ("source_uri", "source_license", "transformation_family"):
        _string(provenance.get(field), sample_id, f"provenance.{field}")
    _strings(provenance.get("source_terms"), sample_id, "provenance.source_terms")
    for field in ("owner_permission", "crawl_timestamp", "crawl_id", "generator_family"):
        if field not in provenance:
            _fail(sample_id, f"provenance.{field} is required")
        if provenance[field] is not None:
            _string(provenance[field], sample_id, f"provenance.{field}")
    for field in (
        "training_allowed", "benchmark_only", "synthetic", "fixture", "humanizer_applied"
    ):
        if not isinstance(provenance.get(field), bool):
            _fail(sample_id, f"provenance.{field} must be a boolean")
    if provenance.get("lane") not in ("baseline", "research"):
        _fail(sample_id, "provenance.lane must be baseline or research")
    source_hash = provenance.get("source_sha256")
    if not isinstance(source_hash, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", source_hash):
        _fail(sample_id, "provenance.source_sha256 must be a SHA256 hex digest")
    _json_value(provenance, sample_id, "provenance")


def validate_sample(sample: Mapping[str, Any]) -> None:
    """Validate one record without inferring authorship or source permissions."""
    sample_id = _record_id(sample)
    if not isinstance(sample, Mapping):
        _fail(sample_id, "sample must be a mapping")
    if type(sample.get("schema_version")) is not int or sample["schema_version"] != 1:
        _fail(sample_id, "schema_version must be 1")
    for field in ("id", "source_id", "group_id"):
        _string(sample.get(field), sample_id, field)
    if sample.get("split") not in SPLITS:
        _fail(sample_id, f"split must be one of {SPLITS}")
    _string(sample.get("text"), sample_id, "text", empty=True)
    if "reference_text" not in sample:
        _fail(sample_id, "reference_text is required")
    if sample["reference_text"] is not None:
        _string(sample["reference_text"], sample_id, "reference_text", empty=True)
    spans = sample.get("spans")
    if not isinstance(spans, list):
        _fail(sample_id, "spans must be a list")
    previous_end = 0
    for index, span in enumerate(spans):
        if not isinstance(span, Mapping):
            _fail(sample_id, f"span {index} must be a mapping")
        start, end = span.get("start"), span.get("end")
        if type(start) is not int or type(end) is not int:
            _fail(sample_id, f"span {index} offsets must be integers")
        if not 0 <= start < end <= len(sample["text"]):
            _fail(sample_id, f"span {index} must be a nonempty interval within text")
        if start < previous_end:
            _fail(sample_id, f"span {index} overlaps or is out of order")
        previous_end = end
        if span.get("label") not in (*TOKEN_LABELS, "unknown"):
            _fail(sample_id, f"span {index} has an invalid provenance label")
        confidence = span.get("confidence")
        if (isinstance(confidence, bool) or not isinstance(confidence, (int, float))
                or not 0 <= confidence <= 1 or not math.isfinite(confidence)):
            _fail(sample_id, f"span {index} confidence must be finite and in [0, 1]")
        _string(span.get("method"), sample_id, f"span {index} method")
    _validate_provenance(sample.get("provenance"), sample_id)
    _strings(sample.get("required_facts"), sample_id, "required_facts")
    if "original_split" in sample and sample["original_split"] not in SPLITS:
        _fail(sample_id, "original_split must be a recognized split")
    _json_value(sample, sample_id)


def validate_training_provenance(
    provenance: Mapping[str, Any], *, lane: str, sample_id: str = "<unknown>"
) -> None:
    """Shared admission policy for sample records and downstream actor records."""
    _validate_provenance(provenance, sample_id)
    if lane not in ("baseline", "research"):
        _fail(sample_id, "requested training lane must be baseline or research")
    if provenance["lane"] != lane:
        _fail(sample_id, f"provenance lane does not match requested {lane} lane")
    if not provenance["training_allowed"]:
        _fail(sample_id, "source is not permitted for training")
    if provenance["benchmark_only"]:
        _fail(sample_id, "benchmark-only records cannot enter training")
    allowed = BASELINE_LICENSES if lane == "baseline" else RESEARCH_LICENSES
    if provenance["source_license"] not in allowed:
        _fail(sample_id, f"source license is not admitted in the {lane} lane")
    if provenance["source_license"] == "owned" and not provenance["owner_permission"]:
        _fail(sample_id, "owned sources require an explicit owner_permission record")


def validate_training_sample(sample: Mapping[str, Any], *, lane: str) -> None:
    """Admit train records only; fixture mode is checked by each trainer."""
    validate_sample(sample)
    sample_id = sample["id"]
    if sample["split"] != "train":
        _fail(sample_id, "training accepts only the train split")
    if sample.get("original_split", "train") != "train":
        _fail(sample_id, "held-out data cannot be silently relabeled for training")
    validate_training_provenance(sample["provenance"], lane=lane, sample_id=sample_id)


def _assert_isolation(samples: Sequence[Mapping[str, Any]], *, check_splits: bool) -> None:
    ids: set[str] = set()
    sources: dict[str, tuple[str, str]] = {}
    groups: dict[str, str] = {}
    hashes: dict[str, tuple[str, str]] = {}
    for sample in samples:
        validate_sample(sample)
        sample_id = sample["id"]
        group, split = sample["group_id"], sample["split"]
        source, digest = sample["source_id"], sample["provenance"]["source_sha256"].lower()
        if sample_id in ids:
            _fail(sample_id, "duplicate record id")
        ids.add(sample_id)
        if source in sources and sources[source] != (group, digest):
            _fail(sample_id, "one source has conflicting groups or original-source hashes")
        sources[source] = (group, digest)
        if check_splits and group in groups and groups[group] != split:
            _fail(sample_id, "one group appears in multiple splits")
        groups[group] = split
        if digest in hashes:
            other_group, other_split = hashes[digest]
            if other_group != group or (check_splits and other_split != split):
                _fail(sample_id, "duplicate source hash appears in different groups or splits")
        hashes[digest] = (group, split)


def assert_split_isolation(samples: Sequence[Mapping[str, Any]]) -> None:
    """Reject duplicate IDs and source or duplicate-hash leakage across groups."""
    _assert_isolation(samples, check_splits=True)


def read_jsonl(path: PathLike) -> list[dict]:
    """Read and validate records; malformed lines include their file location."""
    records = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                validate_sample(record)
            except (ValueError, TypeError) as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
            records.append(record)
    assert_split_isolation(records)
    return records


def write_jsonl(samples: Sequence[Mapping[str, Any]], path: PathLike) -> None:
    """Validate the complete collection before replacing the destination."""
    assert_split_isolation(samples)
    payload = "".join(
        json.dumps(dict(sample), ensure_ascii=False, allow_nan=False) + "\n" for sample in samples
    )
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(payload, encoding="utf-8")
