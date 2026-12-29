import copy
import hashlib
from collections import Counter

import pytest

from data_pipeline.alignment import weak_edit_spans
from data_pipeline.editlens import import_editlens_rows
from data_pipeline.schema import assert_split_isolation, validate_sample


REVISION = "1234567890abcdef1234567890abcdef12345678"


def row(text_id="row-1", text_type="human_written", **changes):
    original = "Alice keeps twelve green books in the library."
    result = {
        "text_id": text_id, "text": original, "text_type": text_type,
        "model": "original" if text_type == "human_written" else "fixture-generator",
        "source": "books", "source_id": "original-1", "source_text": original,
        "split": "train", "cosine_score": 0.932, "soft_ngrams_score": 0.713,
    }
    result.update(changes)
    return result


def labels_by_character(text, spans):
    cursor = 0
    labels = []
    for span in spans:
        assert span["start"] == cursor
        assert span["start"] < span["end"] <= len(text)
        assert span["label"] in {"human", "assisted"}
        assert span["confidence"] == 0.6
        assert "weak" in span["method"].lower() and "lexical" in span["method"].lower()
        labels.extend([span["label"]] * (span["end"] - span["start"]))
        cursor = span["end"]
    assert cursor == len(text)
    return labels


@pytest.mark.parametrize("reference,text,label", [
    ("alpha beta", "alpha beta", "human"),
    ("alpha beta", "gamma delta", "assisted"),
    ("alpha green beta", "alpha beta", "human"),
])
def test_alignment_handles_identity_replacement_and_deletion(reference, text, label):
    spans = weak_edit_spans(reference, text)
    assert set(labels_by_character(text, spans)) == {label}


def test_empty_alignment_has_no_output_spans():
    assert weak_edit_spans("alpha beta", "") == []


def test_insertions_are_assisted_while_surviving_tokens_stay_human():
    text = "alpha bright beta"
    labels = labels_by_character(text, weak_edit_spans("alpha beta", text))
    for fragment, expected in [("alpha", "human"), ("bright", "assisted"), ("beta", "human")]:
        start = text.index(fragment)
        assert set(labels[start:start + len(fragment)]) == {expected}


def test_alignment_uses_unicode_character_offsets_and_punctuation_tokens():
    source = "caf\u00e9, \U0001f642 beta."
    text = "caf\u00e9, bright \U0001f642 beta!"
    labels = labels_by_character(text, weak_edit_spans(source, text))
    for fragment in ("caf\u00e9", ",", "\U0001f642", "beta"):
        start = text.index(fragment)
        assert set(labels[start:start + len(fragment)]) == {"human"}
    for fragment in ("bright", "!"):
        start = text.index(fragment)
        assert set(labels[start:start + len(fragment)]) == {"assisted"}


def test_import_preserves_research_provenance_and_upstream_scores():
    rows = [
        row("human", "human_written"),
        row("generated", "ai_generated", text="Alice keeps twelve books in a green library."),
        row("edited", "ai_edited", text="Alice carefully keeps twelve green books in the library."),
    ]
    original = copy.deepcopy(rows)
    samples, report = import_editlens_rows(rows, revision=REVISION, min_words=1)
    assert rows == original
    assert len(samples) == 3
    assert report["input_rows"] == report["accepted_rows"] == 3
    assert report["rejected_rows"] == 0 and report["rejections"] == []
    assert report["groups"] == 1
    assert report["humanizer_positive_count"] == 0
    assert report["label_semantics"] == "weak_lexical_alignment_v1"
    originals = {item["text_type"]: item for item in rows}
    for sample in samples:
        validate_sample(sample)
        metadata = sample["editlens"]
        upstream = originals[metadata["text_type"]]
        assert sample["text"] == upstream["text"]
        assert sample["reference_text"] == upstream["source_text"]
        assert sample["original_split"] == sample["split"]
        assert metadata == {name: upstream[name] for name in (
            "text_type", "model", "source", "cosine_score", "soft_ngrams_score"
        )} | {"revision": REVISION, "upstream_split": "train"}
        provenance = sample["provenance"]
        assert provenance["lane"] == "research"
        assert provenance["source_license"] == "CC-BY-NC-SA-4.0"
        assert provenance["fixture"] is False and provenance["benchmark_only"] is False
        assert provenance["humanizer_applied"] is False
        assert provenance["source_sha256"] == hashlib.sha256(upstream["source_text"].encode("utf-8")).hexdigest()
        assert REVISION in provenance["source_uri"]
        assert provenance["crawl_timestamp"] is None and provenance["crawl_id"] is None
        terms = " ".join(provenance["source_terms"]).lower()
        assert "cc-by-nc-sa-4.0" in terms
        assert any(word in terms for word in ("upstream", "original source", "source rights"))
        expected = {"human_written": "human", "ai_generated": "generated"}.get(metadata["text_type"])
        if expected:
            assert sample["spans"][0]["start"] == 0 and sample["spans"][-1]["end"] == len(sample["text"])
            assert {span["label"] for span in sample["spans"]} == {expected}
        else:
            labels_by_character(sample["text"], sample["spans"])
            assert {span["label"] for span in sample["spans"]} == {"human", "assisted"}
    assert_split_isolation(samples)


@pytest.mark.parametrize("revision", ["main", "", "abc123", "z" * 40, "a" * 39, "a" * 41])
def test_import_requires_an_immutable_revision(revision):
    with pytest.raises(ValueError):
        import_editlens_rows([row()], revision=revision, min_words=1)


@pytest.mark.parametrize("split", ["test", "validation", "calibration", "mining"])
def test_any_nontrain_upstream_row_rejects_the_whole_import(split):
    with pytest.raises(ValueError):
        import_editlens_rows([row(), row("bad-split", split=split)], revision=REVISION, min_words=1)


def test_duplicate_upstream_ids_reject_the_whole_import():
    with pytest.raises(ValueError):
        import_editlens_rows([row(), row(text="A different generated passage.", text_type="ai_generated")],
                             revision=REVISION, min_words=1)


@pytest.mark.parametrize("changes", [
    {"source_text": ""}, {"source_text": None}, {"text": ""},
    {"text_type": "unknown-type"}, {"text": "one"}, {"text": "word " * 21},
])
def test_invalid_rows_are_reported_without_repair(changes):
    samples, report = import_editlens_rows([row(), row("bad-row", **changes)], revision=REVISION,
                                          min_words=2, max_words=20)
    assert len(samples) == report["accepted_rows"] == 1
    assert report["input_rows"] == 2 and report["rejected_rows"] == 1
    assert len(report["rejections"]) == 1
    assert report["rejections"][0]["text_id"] == "bad-row"
    assert isinstance(report["rejections"][0]["reason"], str) and report["rejections"][0]["reason"]


def test_source_identity_and_source_hash_aliases_form_transitive_groups():
    rows = [
        row("a", source="news", source_id="A", source_text="first original passage", text="first human variant"),
        row("b", source="news", source_id="A", source_text="second original passage", text="second human variant"),
        row("c", source="books", source_id="C", source_text="second original passage", text="third human variant"),
        row("d", source="books", source_id="D", source_text="independent passage", text="fourth human variant"),
    ]
    samples, report = import_editlens_rows(rows, revision=REVISION, min_words=1)
    by_text = {sample["text"]: sample for sample in samples}
    linked = [by_text[item["text"]] for item in rows[:3]]
    assert len({sample["group_id"] for sample in linked}) == 1
    assert len({sample["split"] for sample in linked}) == 1
    assert by_text[rows[3]["text"]]["group_id"] != linked[0]["group_id"]
    assert report["groups"] == 2
    assert_split_isolation(samples)


def make_groups(count):
    rows = []
    for group in range(count):
        source = f"original passage number {group} with several words"
        for variant, text_type in enumerate(("human_written", "ai_generated", "ai_edited")):
            rows.append(row(f"{group}-{variant}", text_type, source_id=f"source-{group}",
                            source_text=source, text=source + f" variant {variant}"))
    return rows


def test_group_selection_is_deterministic_and_retains_every_eligible_variant():
    rows = make_groups(12)
    samples, report = import_editlens_rows(rows, revision=REVISION, max_groups=5, seed=17, min_words=1)
    repeated, repeated_report = import_editlens_rows(rows, revision=REVISION, max_groups=5, seed=17, min_words=1)
    assert samples == repeated and report == repeated_report
    assert len(samples) == 15 and report["groups"] == 5
    assert Counter(Counter(sample["group_id"] for sample in samples).values()) == {3: 5}
    assert_split_isolation(samples)


def test_import_splits_source_groups_before_variants():
    samples, report = import_editlens_rows(make_groups(40), revision=REVISION, min_words=1)
    assert len(samples) == 120 and report["groups"] == 40
    assert report["split_counts"] == {
        "train": 72, "validation": 12, "calibration": 12, "mining": 12, "test": 12,
    }
    assert Counter(sample["split"] for sample in samples) == report["split_counts"]
    assert all(sample["original_split"] == sample["split"] for sample in samples)
    assert all(sample["editlens"]["upstream_split"] == "train" for sample in samples)
    assert_split_isolation(samples)
