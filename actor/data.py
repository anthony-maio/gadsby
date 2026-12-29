"""Build rewrite records without discarding source admission evidence."""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from typing import Any

from data_pipeline.schema import validate_sample, validate_training_sample


def normalize_fact(text: str) -> str:
    return " ".join(text.split()).casefold()


def facts_present(text: str, facts: Sequence[str]) -> bool:
    normalized = normalize_fact(text)
    return all(normalize_fact(fact) in normalized for fact in facts)


def build_actor_records(
    samples: Sequence[Mapping[str, Any]], *, split: str = "train", lane: str = "baseline"
) -> dict[str, list[dict]]:
    """Use recoverable targets; artificial preference rules apply only to fixtures.

    A real preference requires an explicit ``preference`` mapping with ``chosen``,
    ``rejected``, ``method``, and a nonempty ``review_evidence`` reference. This
    records the review claim; callers remain responsible for checking its evidence.
    """
    if split != "train":
        raise ValueError("actor data admission accepts only the train split")
    result = {"sft": [], "dpo": [], "grpo": []}
    for sample in samples:
        validate_sample(sample)
        if sample["split"] != split or sample["provenance"]["benchmark_only"]:
            continue
        validate_training_sample(sample, lane=lane)
        source = sample["text"]
        facts = sample["required_facts"]
        if not source.strip() or not facts_present(source, facts):
            raise ValueError(f"record {sample['id']}: source is empty or lacks required facts")
        shared = {
            key: copy.deepcopy(sample[key])
            for key in ("id", "source_id", "group_id", "split", "required_facts", "provenance")
        }
        if "original_split" in sample:
            shared["original_split"] = sample["original_split"]
        shared.update(
            source=source,
            lane=lane,
            prompt=f"Rewrite this text while preserving all facts: {source}\n",
        )
        reference = sample["reference_text"]
        # Literal recovery is deliberately conservative. Lexical overlap alone
        # cannot establish that a reference preserved the source's meaning.
        target = source
        if (
            reference
            and normalize_fact(reference) in normalize_fact(source)
            and facts_present(reference, facts)
        ):
            target = reference
        result["sft"].append(copy.deepcopy(shared) | {"target": target})
        result["grpo"].append(copy.deepcopy(shared))
        if sample["provenance"]["fixture"]:
            pair = {
                "chosen": target,
                "rejected": f"{target} {target}",
                "preference_method": "controlled-meaning-preserving-repetition",
            }
        else:
            preference = sample.get("preference")
            if preference is None:
                continue
            if not isinstance(preference, Mapping):
                raise ValueError(f"record {sample['id']}: preference must be a mapping")
            fields = ("chosen", "rejected", "method", "review_evidence")
            if any(
                not isinstance(preference.get(k), str) or not preference[k].strip() for k in fields
            ):
                raise ValueError(f"record {sample['id']}: real preference needs review evidence")
            pair = {
                "chosen": preference["chosen"],
                "rejected": preference["rejected"],
                "preference_method": preference["method"],
                "review_evidence": preference["review_evidence"],
            }
        if pair["chosen"] == pair["rejected"] or not all(
            facts_present(pair[key], facts) for key in ("chosen", "rejected")
        ):
            raise ValueError(
                f"record {sample['id']}: invalid preference candidates or missing facts"
            )
        result["dpo"].append(copy.deepcopy(shared) | pair)
    return result
