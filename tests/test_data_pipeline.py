import copy
import math
from collections import Counter

import pytest

from data_pipeline.fixtures import make_smoke_samples
from data_pipeline.mining import mine_false_positives
from data_pipeline.prepare import assign_splits, derive_targets
from data_pipeline.schema import (
    assert_split_isolation,
    read_jsonl,
    validate_sample,
    validate_training_sample,
    write_jsonl,
)


def test_smoke_is_deterministic_and_isolates_forty_five_variant_groups():
    samples = make_smoke_samples(200, seed=17)
    assert samples == make_smoke_samples(200, seed=17)
    assert len(samples) == len({s["id"] for s in samples}) == 200
    assert Counter(Counter(s["group_id"] for s in samples).values()) == {5: 40}
    assert Counter(s["split"] for s in samples) == {
        "train": 120, "validation": 20, "calibration": 20, "mining": 20, "test": 20,
    }
    for sample in samples:
        validate_sample(sample)
        assert sample["provenance"]["fixture"] is True
    assert_split_isolation(samples)
    assert any(any(ord(c) > 127 for c in s["text"]) for s in samples)
    assert any(s["provenance"]["humanizer_applied"] for s in samples)
    assert any(len({span["label"] for span in s["spans"]}) > 1 for s in samples)
    assert any(span["label"] == "unknown" or span["confidence"] < 0.5
               for s in samples for span in s["spans"])


def test_split_assignment_is_pure_seeded_and_uses_largest_remainder(sample_factory):
    samples = [sample_factory(text=f"source {i}", id=f"id-{i}", source_id=f"src-{i}",
                              group_id=f"group-{i}") for i in range(7)]
    before = copy.deepcopy(samples)
    split = assign_splits(samples, seed=17)
    assert split == assign_splits(samples, seed=17)
    assert samples == before
    counts = Counter(s["split"] for s in split)
    assert counts["train"] == 4
    assert sorted(counts[name] for name in ("validation", "calibration", "mining", "test")) == [0, 1, 1, 1]
    assert {s["id"] for s in split} == {s["id"] for s in samples}


@pytest.mark.parametrize("change", [
    lambda s: s.update(schema_version=99),
    lambda s: s["spans"][0].update(start=-1),
    lambda s: s["spans"][0].update(end=len(s["text"]) + 1),
    lambda s: s["spans"].append(dict(s["spans"][0])),
    lambda s: s["spans"][0].update(label="humanized"),
    lambda s: s["spans"][0].update(confidence=float("nan")),
    lambda s: s["provenance"].pop("source_license"),
    lambda s: s["provenance"].update(source_sha256="not-a-hash"),
])
def test_schema_rejects_malformed_records_with_id(sample_factory, change):
    sample = sample_factory()
    change(sample)
    with pytest.raises(ValueError, match=sample["id"]):
        validate_sample(sample)


@pytest.mark.parametrize("change", [
    lambda s: s.update(split="test"),
    lambda s: s.update(split="mining", original_split="mining"),
    lambda s: s["provenance"].update(training_allowed=False),
    lambda s: s["provenance"].update(benchmark_only=True),
    lambda s: s["provenance"].update(source_license="All Rights Reserved"),
    lambda s: s["provenance"].update(source_license=""),
    lambda s: s["provenance"].update(lane="research"),
    lambda s: s["provenance"].update(source_license="owned", owner_permission=None),
])
def test_training_admission_cannot_be_bypassed(sample_factory, change):
    sample = sample_factory()
    change(sample)
    with pytest.raises(ValueError, match=sample["id"]):
        validate_training_sample(sample, lane="baseline")


def test_research_license_stays_in_research_lane(sample_factory):
    sample = sample_factory()
    sample["provenance"].update(source_license="CC-BY-NC-SA-4.0", lane="research")
    validate_training_sample(sample, lane="research")
    with pytest.raises(ValueError):
        validate_training_sample(sample, lane="baseline")


@pytest.mark.parametrize("change", [
    lambda s: s.update(group_id="another-group"),
    lambda s: s.update(split="test"),
    lambda s: s.update(source_id="another-source", group_id="another-group"),
    lambda s: s.update(source_id="another-source", group_id="another-group", split="test"),
])
def test_source_and_duplicate_hash_isolation(sample_factory, change):
    first = sample_factory()
    second = copy.deepcopy(first)
    second["id"] = "sample-2"
    change(second)
    with pytest.raises(ValueError):
        assert_split_isolation([first, second])


def test_duplicate_record_ids_are_rejected(sample_factory):
    first = sample_factory()
    second = copy.deepcopy(first)
    with pytest.raises(ValueError):
        assert_split_isolation([first, second])


def test_assign_splits_rejects_one_source_in_conflicting_groups(sample_factory):
    a = sample_factory()
    b = sample_factory(id="sample-2", group_id="different-group")
    with pytest.raises(ValueError):
        assign_splits([a, b])


@pytest.mark.parametrize("label,fraction,bucket,humanizer", [
    ("human", 0.0, 0, 0), ("assisted", 0.5, 7, 3), ("generated", 1.0, 14, 1),
])
def test_fraction_weights_and_document_labels(sample_factory, label, fraction, bucket, humanizer):
    sample = sample_factory(text="abcdefghij", label=label)
    assert derive_targets(sample) == {
        "ai_fraction": fraction, "segment_label": bucket,
        "mixed_label": 0, "humanizer_label": humanizer,
    }


def test_confidence_threshold_applies_to_scalar_targets(sample_factory):
    sample = sample_factory(text="abcdefghij", spans=[
        {"start": 0, "end": 8, "label": "generated", "confidence": 0.49, "method": "weak"},
        {"start": 8, "end": 10, "label": "human", "confidence": 0.5, "method": "known"},
    ])
    assert derive_targets(sample) == {
        "ai_fraction": 0.0, "segment_label": 0, "mixed_label": 0, "humanizer_label": 0,
    }


@pytest.mark.parametrize("label,confidence", [("unknown", 1.0), ("human", 0.49)])
def test_no_eligible_characters_ignores_all_targets(sample_factory, label, confidence):
    targets = derive_targets(sample_factory(label=label, confidence=confidence))
    assert targets == {
        "ai_fraction": None, "segment_label": -100,
        "mixed_label": -100, "humanizer_label": -100,
    }


@pytest.mark.parametrize("minority,mixed", [(3, 0), (4, 1)])
def test_mixed_threshold_is_strictly_more_than_fifteen_percent(sample_factory, minority, mixed):
    sample = sample_factory(text="a" * 20, spans=[
        {"start": 0, "end": 20-minority, "label": "human", "confidence": 1.0, "method": "known"},
        {"start": 20-minority, "end": 20, "label": "generated", "confidence": 1.0, "method": "known"},
    ])
    targets = derive_targets(sample)
    assert targets["mixed_label"] == mixed
    assert targets["ai_fraction"] == pytest.approx(minority / 20)
    assert targets["humanizer_label"] == 3
    sample["provenance"]["humanizer_applied"] = True
    assert derive_targets(sample)["humanizer_label"] == 2


def test_jsonl_round_trip_preserves_unicode_and_provenance(tmp_path, sample_factory):
    samples = [sample_factory(text="caf\u00e9 \U0001f642 na\u00efve")]
    path = tmp_path / "records.jsonl"
    write_jsonl(samples, path)
    assert read_jsonl(path) == samples


def test_mining_is_held_out_human_only_and_deterministically_ranked(sample_factory):
    samples = [sample_factory(id=name, split="mining") for name in ("b", "a", "c")]
    before = copy.deepcopy(samples)
    mined = mine_false_positives(samples, {"b": 0.8, "a": 0.8, "c": 0.2}, threshold=0.5, limit=2)
    assert [s["id"] for s in mined] == ["a", "b"]
    assert all(s["mining_score"] == 0.8 and s["split"] == "mining" for s in mined)
    assert samples == before
    mined[0]["provenance"]["lane"] = "changed"
    assert samples == before


@pytest.mark.parametrize("score", [-0.1, 1.1, math.nan, math.inf])
def test_mining_rejects_invalid_scores(sample_factory, score):
    sample = sample_factory(split="mining")
    with pytest.raises(ValueError):
        mine_false_positives([sample], {sample["id"]: score})


@pytest.mark.parametrize("split", ["train", "validation", "calibration", "test"])
def test_mining_rejects_other_splits(sample_factory, split):
    sample = sample_factory(split=split)
    with pytest.raises(ValueError):
        mine_false_positives([sample], {sample["id"]: 0.9})


@pytest.mark.parametrize("label,confidence", [("assisted", 1.0), ("generated", 1.0),
                                              ("unknown", 1.0), ("human", 0.49)])
def test_mining_only_admits_known_human_examples(sample_factory, label, confidence):
    sample = sample_factory(split="mining", label=label, confidence=confidence)
    try:
        mined = mine_false_positives([sample], {sample["id"]: 0.9})
    except ValueError:
        return
    assert mined == []


def test_mining_rejects_duplicate_source_hashes_assigned_to_different_groups(sample_factory):
    first = sample_factory(split="mining")
    duplicate = sample_factory(split="mining", id="other-id", source_id="other-source", group_id="other-group")
    assert first["provenance"]["source_sha256"] == duplicate["provenance"]["source_sha256"]
    with pytest.raises(ValueError):
        mine_false_positives([first, duplicate], {first["id"]: 0.8, duplicate["id"]: 0.9})


@pytest.mark.parametrize("original_split", ["train", "validation", "calibration", "test"])
def test_mining_rejects_relabeling_a_different_internal_partition(sample_factory, original_split):
    sample = sample_factory(split="mining", original_split=original_split)
    with pytest.raises(ValueError):
        mine_false_positives([sample], {sample["id"]: 0.9})


def test_mining_accepts_preserved_internal_split_with_upstream_train_metadata(sample_factory):
    sample = sample_factory(split="mining", original_split="mining", editlens={"upstream_split": "train"})
    mined = mine_false_positives([sample], {sample["id"]: 0.9})
    assert len(mined) == 1 and mined[0]["id"] == sample["id"]
